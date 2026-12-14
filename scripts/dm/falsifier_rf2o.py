"""F4-RF2O falsifier (GEO-LOOP Phase 1, directive 4.1).

2-DoF robust range-flow odometry from 16-ray H1 scans + exact course.
lambda_prior tuned on TRAIN only (dagger_triloop cache); evaluated on held-out
dump traces (MAP01/23/31 + v2). Gate label: moved_less(17,32) from pose
(evaluate.py semantics: skip windows with enemy/first).
"""
import argparse
import glob
import json
import os

import numpy as np

from doomagent.dm.proximity import bearing_offsets

PHI = np.deg2rad(bearing_offsets().astype(np.float64))  # left->right, +left of heading
WIN, DIST = 17, 32.0


def derotate(d_prev, dyaw_deg, sign=+1):
    """Sample prev scan at current bearings: prev_rel = phi + sign*dyaw (deg->rad)."""
    shift = sign * np.deg2rad(dyaw_deg)
    src = PHI + shift
    out = np.interp(PHI, PHI, d_prev, left=np.nan, right=np.nan)  # placeholder shape
    # interp over prev bearing axis (PHI ascending? offsets descend left->right: reverse)
    xp = PHI[::-1]
    fp = d_prev[::-1]
    out = np.interp(src, xp, fp, left=np.nan, right=np.nan)
    return out


def rf2o_step(d_prev, d_cur, conf_cur, dyaw_deg, v_cmd, lam, sign=+1, iters=5, c=0.10):
    """One transition -> (v_fwd, v_left) per step. NaN-safe masking per directive."""
    dp = derotate(d_prev, dyaw_deg, sign)
    R = d_cur.astype(np.float64)
    valid = np.isfinite(dp)
    valid &= conf_cur >= 0.5
    valid &= R < 950.0
    valid &= np.abs(R - dp) <= 0.35 * np.minimum(R, np.where(np.isfinite(dp), dp, R))
    jump = np.abs(np.roll(R, -1) - np.roll(R, 1))
    valid &= jump <= 0.35 * R
    if valid.sum() < 4:
        return np.asarray(v_cmd, dtype=np.float64), int(valid.sum())
    Rt = R - dp
    dphi = np.gradient(np.where(np.isfinite(dp), dp, R), PHI)
    ratio = dphi / np.maximum(R, 1.0)
    A = np.stack([(np.cos(PHI) + ratio * np.sin(PHI)) / R,
                  (np.sin(PHI) - ratio * np.cos(PHI)) / R], axis=1)
    b = -Rt / R
    A, b = A[valid], b[valid]
    v = np.asarray(v_cmd, dtype=np.float64).copy()
    for _ in range(iters):
        r = A @ v - b
        w = 1.0 / (1.0 + (r / c) ** 2)
        Aw = A * w[:, None]
        M = A.T @ Aw + lam * np.eye(2)
        rhs = Aw.T @ b + lam * v_cmd
        try:
            v = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            break
    return v, int(valid.sum())


def ego_velocities(pose, executed):
    """v_cmd per move class fit on train: mean ego-frame velocity (fwd,left) per move id."""
    yaw = np.deg2rad(pose[:, 2])
    d = np.diff(pose[:, :2], axis=0)
    cf, sf = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    vf = d[:, 0] * cf + d[:, 1] * sf
    vl = -d[:, 0] * sf + d[:, 1] * cf
    vc = np.zeros((9, 2))
    mv = executed[:-1, 0].astype(int)
    for m in range(9):
        sel = mv == m
        if sel.any():
            vc[m] = [np.median(vf[sel]), np.median(vl[sel])]
    return vc


def wrap180(a):
    return (a + 180) % 360 - 180


def disp17_series(depth, conf, pose, executed, first, vels_by_move, lam, sign=+1):
    T = len(depth)
    v = np.zeros((T, 2))
    dyaw = wrap180(np.diff(pose[:, 2], prepend=pose[0, 2]))
    for t in range(1, T):
        vc = vels_by_move[int(executed[t - 1, 0])] if not first[t] else np.zeros(2)
        if first[t]:
            v[t] = 0.0
        else:
            v[t], _ = rf2o_step(depth[t - 1], depth[t], conf[t], dyaw[t], vc, lam, sign)
    # integrate in window-start ego frame using exact course (pose yaw)
    yaw = np.deg2rad(pose[:, 2])
    # velocity at step t is in frame t; rotate to frame t-16 by dyaw sum
    disp = np.full(T, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(np.deg2rad(wrap180(np.diff(pose[:, 2]))))])
    for t in range(WIN - 1, T):
        if first[t - WIN + 1:t + 1].any():
            continue
        rel = csum[t - WIN + 1:t + 1] - csum[t - WIN + 1]
        # step s velocity expressed in frame t needs rotation by -(yaw_s - yaw_start_cum)
        # approx: rotate each v[s] by (csum diff) to start frame
        tot = np.array([0.0, 0.0])
        for k, s in enumerate(range(t - WIN + 1, t + 1)):
            a = rel[k]
            ca, sa = np.cos(a), np.sin(a)
            tot += np.array([ca * v[s, 0] - sa * v[s, 1], sa * v[s, 0] + ca * v[s, 1]])
        disp[t] = np.hypot(tot[0], tot[1])
    return disp


def gate_labels(pose, enemy, first):
    T = len(pose)
    lab = np.full(T, -1)
    for t in range(WIN - 1, T):
        if enemy[t - WIN + 1:t + 1].any() or first[t - WIN + 1:t + 1].any():
            continue
        d = np.hypot(pose[t, 0] - pose[t - WIN + 1, 0], pose[t, 1] - pose[t - WIN + 1, 1])
        lab[t] = int(d < DIST)
    return lab


def metrics(pred, true):
    tp = int(((pred == 1) & (true == 1)).sum()); fp = int(((pred == 1) & (true == 0)).sum())
    fn = int(((pred == 0) & (true == 1)).sum()); tn = int(((pred == 0) & (true == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(precision=round(prec, 4), recall=round(rec, 4), fp_rate=round(fp / max(fp + tn, 1), 4),
                tp=tp, fp=fp, fn=fn, tn=tn, n_pos=int((true == 1).sum()))


def load_train_episodes(limit):
    eps = []
    for f in sorted(glob.glob('data/dm/dagger_triloop/*.npz'))[:limit]:
        name = os.path.basename(f)
        cf = f'data/dm_cache_triloop_fp16/dagger_triloop/{name}'
        if not os.path.exists(cf):
            continue
        e, c = np.load(f), np.load(cf)
        conf = 1 / (1 + np.exp(-c['prox_conf'].astype(np.float32)))  # cache = raw logit
        eps.append(dict(name=name, depth=c['prox_depth'].astype(np.float64), conf=conf.astype(np.float64),
                        pose=e['pose'].astype(np.float64), executed=e['executed'],
                        first=e['first'].astype(bool), enemy=e['bot_visible'].astype(bool),
                        map=name.split('_')[2] if '_' in name else '?'))
    return eps


def load_dump_episodes(trace_dir):
    eps = []
    for f in sorted(glob.glob(os.path.join(trace_dir, '*.npz'))):
        d = np.load(f)
        name = os.path.basename(f)[:-4]
        eps.append(dict(name=name, depth=d['prox_depth'].astype(np.float64),
                        conf=d['prox_conf'].astype(np.float64), pose=d['pose'].astype(np.float64),
                        executed=d['executed_action'], first=d['life_reset'].astype(bool),
                        enemy=d['enemy_any'].astype(bool), map=name.rsplit('_', 1)[0]))
    return eps


def evaluate(eps, vels, lam, sign, thresh=32.0):
    P, Y = [], []
    per = {}
    for ep in eps:
        disp = disp17_series(ep['depth'], ep['conf'], ep['pose'], ep['executed'], ep['first'], vels, lam, sign)
        lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
        ok = lab >= 0
        pred = (disp < thresh).astype(int)
        P.append(pred[ok]); Y.append(lab[ok])
        per.setdefault(ep['map'], []).append((pred[ok], lab[ok]))
    P = np.concatenate(P) if P else np.array([])
    Y = np.concatenate(Y) if Y else np.array([])
    out = dict(overall=metrics(P, Y))
    for m, lst in sorted(per.items()):
        out[m] = metrics(np.concatenate([a for a, _ in lst]), np.concatenate([b for _, b in lst]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace-dir', default='data/dm_traces_geoloop')
    ap.add_argument('--train-limit', type=int, default=24)
    ap.add_argument('--lams', default='0.001,0.003,0.01,0.03,0.1,0.3,1.0')
    ap.add_argument('--out', default='reports/dm/geoloop_f4rf2o.json')
    a = ap.parse_args()
    train = load_train_episodes(a.train_limit)
    print(f'train eps={len(train)}', flush=True)
    # convention sanity: de-rotated alignment both signs on pure-rotation steps
    errs = {}
    for sgn in (+1, -1):
        es = []
        for ep in train[:8]:
            dyaw = wrap180(np.diff(ep['pose'][:, 2]))
            pure = np.abs(dyaw) > 5
            for t in np.where(pure)[0][:50]:
                dp = derotate(ep['depth'][t], dyaw[t], sgn)
                m = np.isfinite(dp)
                if m.sum() > 4:
                    es.append(np.median(np.abs(np.log(np.maximum(dp[m], 1)) - np.log(np.maximum(ep['depth'][t + 1][m], 1)))))
        errs[sgn] = float(np.median(es)) if es else 9.9
    sign = +1 if errs[+1] <= errs[-1] else -1
    print(f'derotate sign: +1 err={errs[+1]:.4f} -1 err={errs[-1]:.4f} -> sign={sign:+d}', flush=True)
    # v_cmd by move class: pooled median ego velocity per move over all train eps
    yaw_all, mv_all = [], []
    for ep in train:
        yaw = np.deg2rad(ep['pose'][:, 2])
        d = np.diff(ep['pose'][:, :2], axis=0)
        cf, sf = np.cos(yaw[:-1]), np.sin(yaw[:-1])
        yaw_all.append(np.stack([d[:, 0] * cf + d[:, 1] * sf, -d[:, 0] * sf + d[:, 1] * cf], axis=1))
        okm = ~ep['first'][1:]
        mv_all.append(np.where(okm, ep['executed'][:-1, 0].astype(int), -1))
    V = np.concatenate(yaw_all); M = np.concatenate(mv_all)
    vels = np.array([np.median(V[M == m], axis=0) if (M == m).any() else [0.0, 0.0] for m in range(9)])
    print('v_cmd by move:\n', np.round(vels, 2), flush=True)
    best = None
    for lam in [float(x) for x in a.lams.split(',')]:
        r = evaluate(train, vels, lam, sign)
        f1 = 2 * r['overall']['precision'] * r['overall']['recall'] / max(r['overall']['precision'] + r['overall']['recall'], 1e-9)
        print(f'lam={lam}: train P={r["overall"]["precision"]} R={r["overall"]["recall"]} F1={f1:.4f}', flush=True)
        if best is None or f1 > best[0]:
            best = (f1, lam)
    lam = best[1]
    print(f'chosen lam={lam} (train F1={best[0]:.4f})', flush=True)
    dump_eps = load_dump_episodes(a.trace_dir)
    res = dict(sign=sign, derotate_err={str(k): v for k, v in errs.items()}, lam=lam,
               v_cmd=vels.tolist(), train=evaluate(train, vels, lam, sign))
    if dump_eps:
        res['heldout'] = evaluate(dump_eps, vels, lam, sign)
        # per-anatomy recall inside heldout maps
        ana = {}
        for ep in dump_eps:
            if ep['map'] not in ('map23', 'map31'):
                continue
            disp = disp17_series(ep['depth'], ep['conf'], ep['pose'], ep['executed'], ep['first'], vels, lam, sign)
            lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
            pred = (disp < DIST).astype(int)
            mv, fr, tn = ep['executed'][:, 0].astype(int), ep['executed'][:, 2].astype(int), ep['executed'][:, 1].astype(int)
            for t in range(WIN - 1, len(lab)):
                if lab[t] != 1:
                    continue
                w_mv, w_fr, w_tn = mv[t - WIN + 1:t + 1], fr[t - WIN + 1:t + 1], tn[t - WIN + 1:t + 1]
                if ep['map'] == 'map23' and (w_mv == 0).mean() > 0.8 and (w_tn != 0).mean() > 0.5:
                    k = 'map23_stay_spin'
                elif ep['map'] == 'map31' and np.isin(w_mv, [3, 4]).mean() > 0.8 and w_fr.mean() > 0.8:
                    k = 'map31_strafe_fire'
                elif ep['map'] == 'map31' and (w_mv != 0).mean() > 0.8 and w_fr.mean() <= 0.8:
                    k = 'map31_wall_press'
                else:
                    continue
                ana.setdefault(k, []).append(int(pred[t] == 1))
        res['anatomy_recall'] = {k: dict(recall=round(float(np.mean(v)), 4), n=len(v)) for k, v in ana.items()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: res[k] for k in res if k != 'v_cmd'}, indent=1)[:3000], flush=True)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
