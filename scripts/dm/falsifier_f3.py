"""F3a/F3b falsifiers (GEO-LOOP Phase 1, directive 4.3).

F3b (goal-free exits): MLP [SE2_pano32, gap_diffs, recency16x16] -> 32 bin
exit probabilities; labels from GT raycast pano (depth>=192 & neighbors>=128).
Fit on dagger_triloop (train maps), eval on dump (MAP01/23/31 + v2).
F3a (goal-cond detour): MLP [SE2_pano32, gap_diffs, body_min3, cos/sin euc_goal]
-> 9-class geodesic move (NavGrid A* first-step, dagger train maps only:
dump traces carry no goal labels - recorded deviation). Fit/eval split by map
inside dagger; Euclid baseline = move dir closest to euc_goal.
"""
import argparse
import glob
import json
import os
import pickle
import sys

sys.path.insert(0, 'scripts/dm')
import numpy as np
import torch
import torch.nn as nn

from falsifier_rf2o import load_train_episodes, load_dump_episodes, wrap180
from falsifier_f2_pgeo import pano_se2, rf2o_velocities, gt_pano, clear_by_move, BIN_C, U, MOVE_DIR
from doomagent.dm.nav import NavGrid, walls_from_sectors

VELS = np.array([[0, 0], [27.6, 0], [-19.6, 1.8], [-0.3, 15.4], [-0.3, -13.3],
                 [27.0, 13.7], [27.7, -11.3], [0, 0], [0, 0]], dtype=np.float64)
for cand in ('reports/dm/geoloop_f4rf2o.json', 'reports/dm/geoloop_f4rf2o_partial.json'):
    if os.path.exists(cand):
        VELS = np.asarray(json.load(open(cand))['v_cmd'], dtype=np.float64)
        break


def recency_grid(pose, first):
    """(T,16,16) allocentric age window around pose cell (cell=32u), age/100 clipped."""
    T = len(pose)
    last = {}
    out = np.zeros((T, 16, 16), np.float32)
    life_start = 0
    for t in range(T):
        if first[t]:
            last = {}
        i, j = int(pose[t, 1] // 32), int(pose[t, 0] // 32)
        for di in range(-8, 8):
            for dj in range(-8, 8):
                lt = last.get((i + di, j + dj), -10**9)
                out[t, di + 8, dj + 8] = min((t - lt) / 100.0, 1.0) if lt > -10**8 else 1.0
        last[(i, j)] = t
    return out


def build_features(ep, walls, stride=4):
    v = rf2o_velocities(ep, VELS, 0.0001)
    _yaw = np.deg2rad(ep['pose'][:, 2])
    _cf, _sf = np.cos(_yaw), np.sin(_yaw)
    _cum = np.cumsum(np.stack([v[:, 0] * _cf - v[:, 1] * _sf, v[:, 0] * _sf + v[:, 1] * _cf], axis=1), axis=0)
    rec = recency_grid(ep['pose'], ep['first'])
    idx_all = list(range(15, len(ep['pose']), stride))
    idx = []
    Xb, X3, GT = [], [], []
    for t in idx_all:
        if ep['first'][t-15:t+1].any():
            continue
        idx.append(t)
        ps = pano_se2(ep, v, t, cum=_cum, yaw=_yaw)
        psf = np.where(np.isfinite(ps), ps, 1024.0)
        logp = np.log1p(psf) / np.log1p(1024.0)
        gaps = np.diff(np.concatenate([logp, logp[:1]]))
        body = clear_by_move(psf) / 1024.0
        Xb.append(np.concatenate([logp, gaps, rec[t].ravel()]))
        X3.append(np.concatenate([logp, gaps, body]))
        GT.append(gt_pano(walls, ep['pose'][t]))
    return idx, np.array(Xb, np.float32), np.array(X3, np.float32), np.array(GT)


def train_mlp(X, Y, task, epochs=60, seed=0):
    torch.manual_seed(seed)
    din = X.shape[1]
    dout = Y.shape[1] if task == 'multi' else int(Y.max()) + 1
    net = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, dout))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(X); Yt = torch.tensor(Y.astype(np.float32) if task == 'multi' else Y.astype(np.int64))
    lossf = nn.BCEWithLogitsLoss() if task == 'multi' else nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            b = perm[i:i+512]
            opt.zero_grad()
            loss = lossf(net(Xt[b]), Yt[b])
            loss.backward(); opt.step()
    return net


def exit_labels(gt):
    lab = (gt >= 192.0).astype(np.float32)
    nbr = np.roll(gt, 1, axis=1) >= 128.0
    nbr2 = np.roll(gt, -1, axis=1) >= 128.0
    return lab * nbr * nbr2


def auc_macro(y, p):
    from doomagent.dm.evaluate import summarize  # placeholder import guard
    return None


def rank_auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    # Mann-Whitney with tie handling via ranks
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    sr = np.concatenate([pos, neg])
    ss = np.sort(sr)
    i = 0
    rmap = ranks.copy()
    sorted_ranks = ranks[order]
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            avg = sorted_ranks[i:j+1].mean()
            sorted_ranks[i:j+1] = avg
        i = j + 1
    ranks[order] = sorted_ranks
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace-dir', default='data/dm_traces_geoloop')
    ap.add_argument('--sectors-dump', default='data/dm_h1/sectors_v2')
    ap.add_argument('--sectors-train', default='data/dm_h1/sectors')
    ap.add_argument('--train-limit', type=int, default=40)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--out', default='reports/dm/geoloop_f3.json')
    a = ap.parse_args()

    def load_walls(d, m):
        p = os.path.join(d, f'{m}.pkl')
        return walls_from_sectors(pickle.load(open(p, 'rb'))) if os.path.exists(p) else None

    # ---------- F3b ----------
    train_eps = load_train_episodes(a.train_limit)
    dump_eps = load_dump_episodes(a.trace_dir)
    print(f'train eps={len(train_eps)} dump eps={len(dump_eps)}', flush=True)
    Xtr, Ytr = [], []
    for ep in train_eps:
        w = load_walls(a.sectors_train, ep['map'])
        if w is None:
            continue
        _, Xb, _, GT = build_features(ep, w, a.stride)
        if len(Xb):
            Xtr.append(Xb); Ytr.append(exit_labels(GT))
    Xtr = np.concatenate(Xtr); Ytr = np.concatenate(Ytr)
    print(f'F3b train X={Xtr.shape} pos_rate={Ytr.mean():.3f}', flush=True)
    net_b = train_mlp(Xtr, Ytr, 'multi')
    net_b.eval()
    res = {}
    all_y, all_p = [], []
    top3_hits, top3_n = 0, 0
    with torch.no_grad():
        for ep in dump_eps:
            w = load_walls(a.sectors_dump, ep['map'])
            if w is None:
                continue
            idx, Xb, _, GT = build_features(ep, w, a.stride)
            if not len(Xb):
                continue
            P = torch.sigmoid(net_b(torch.tensor(Xb))).numpy()
            Y = exit_labels(GT)
            all_y.append(Y); all_p.append(P)
            for k, t in enumerate(idx):
                mv = int(ep['executed'][t, 0])
                if mv == 0:
                    continue
                mb = int(((MOVE_DIR[mv] + 180) % 360) // (360 / 32))
                top3 = np.argsort(-P[k])[:3]
                top3_hits += int(mb in top3); top3_n += 1
    Y = np.concatenate(all_y); P = np.concatenate(all_p)
    aucs = [rank_auc(Y[:, b], P[:, b]) for b in range(32)]
    res['f3b'] = dict(macro_auc=round(float(np.nanmean(aucs)), 4),
                      pooled_auc=round(rank_auc(Y.ravel(), P.ravel()), 4),
                      top3_hit=round(top3_hits / max(top3_n, 1), 4), top3_n=top3_n)
    print('F3b', res['f3b'], flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)  # checkpoint F3b before F3a

    # ---------- F3a (dagger only, map split) ----------
    maps = sorted(set(ep['map'] for ep in train_eps))
    fit_maps, ev_maps = maps[:int(len(maps) * 0.7)], maps[int(len(maps) * 0.7):]
    print(f'F3a fit maps={fit_maps} eval={ev_maps}', flush=True)
    nav_cache = {}
    def geo_label(ep, t, goal_xy):
        m = ep['map']
        if m not in nav_cache:
            secs = pickle.load(open(os.path.join(a.sectors_train, f'{m}.pkl'), 'rb'))
            nav_cache[m] = NavGrid(secs)
        nav = nav_cache[m]
        path = nav.path(tuple(ep['pose'][t, :2]), tuple(goal_xy))
        if len(path) < 2:
            return 0
        wp = path[min(3, len(path) - 1)]
        dx, dy = wp[0] - ep['pose'][t, 0], wp[1] - ep['pose'][t, 1]
        yaw = np.deg2rad(ep['pose'][t, 2])
        fwd = dx * np.cos(yaw) + dy * np.sin(yaw)
        left = -dx * np.sin(yaw) + dy * np.cos(yaw)
        if np.hypot(fwd, left) < 16:
            return 0
        ang = np.degrees(np.arctan2(left, fwd))
        return int(np.argmin(np.abs((MOVE_DIR[1:] - ang + 180) % 360 - 180))) + 1

    # dagger goals: reload raw files aligned with load_train_episodes order
    import glob as _g
    dagger_files = sorted(_g.glob('data/dm/dagger_triloop/*.npz'))[:a.train_limit]
    Xf, Yf, Xe, Ye, EUf, EUe = [], [], [], [], [], []
    for f, ep in zip(dagger_files, train_eps):
        w = load_walls(a.sectors_train, ep['map'])
        if w is None:
            continue
        goal = np.load(f)['goal'].astype(np.float64)
        idx, _, X3, _ = build_features(ep, w, a.stride)
        for k, t in enumerate(idx):
            g = goal[t]
            if not (np.isfinite(g).all() and np.isfinite(ep['pose'][t]).all()):
                continue
            dx, dy = g[0] - ep['pose'][t, 0], g[1] - ep['pose'][t, 1]
            yaw = np.deg2rad(ep['pose'][t, 2])
            fwd = dx * np.cos(yaw) + dy * np.sin(yaw)
            left = -dx * np.sin(yaw) + dy * np.cos(yaw)
            n = np.hypot(fwd, left) + 1e-9
            cs = np.array([fwd / n, left / n], np.float32)
            feat = np.concatenate([X3[k], cs])
            y = geo_label(ep, t, g)
            euc = int(np.argmin(np.abs((MOVE_DIR[1:] - np.degrees(np.arctan2(left, fwd)) + 180) % 360 - 180))) + 1 \
                if np.hypot(fwd, left) >= 16 else 0
            if ep['map'] in fit_maps:
                Xf.append(feat); Yf.append(y)
            else:
                Xe.append(feat); Ye.append(y); EUe.append(euc)
    Xf, Yf, Xe, Ye, EUe = map(np.array, (Xf, Yf, Xe, Ye, EUe))
    print(f'F3a fit={len(Xf)} eval={len(Xe)}', flush=True)
    net_a = train_mlp(Xf, Yf, 'cls')
    net_a.eval()
    with torch.no_grad():
        pred = net_a(torch.tensor(Xe)).argmax(-1).numpy()
    acc = float((pred == Ye).mean()) if len(Ye) else 0.0
    acc_euc = float((EUe == Ye).mean()) if len(Ye) else 0.0
    det = Ye != EUe
    acc_det = float((pred[det] == Ye[det]).mean()) if det.any() else 0.0
    acc_euc_det = float((EUe[det] == Ye[det]).mean()) if det.any() else 0.0
    res['f3a'] = dict(mlp_acc=round(acc, 4), euclid_acc=round(acc_euc, 4),
                      mlp_detour_acc=round(acc_det, 4), euclid_detour_acc=round(acc_euc_det, 4),
                      n_eval=len(Ye), n_detour=int(det.sum()),
                      note='dagger map-split only; dump traces carry no goal labels')
    print('F3a', res['f3a'], flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
