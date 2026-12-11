"""Relocalization-corrected integration falsifier.

Same MLP odometry as diag_map_integration (trained on 2/3 dagger episodes), integrated
open-loop on held-out episodes WITH keyframe relocalization snaps:
- keyframes every 10 steps: (estimated pose, standardized h_s1 feature, true pose)
- correction attempt every >=50 steps: candidates >200 steps old within 600u estimated
  radius; snap if best feature distance < threshold (median true-revisit distance on train eps)
- variants: realistic snap to keyframe ESTIMATED pose vs oracle snap to its TRUE pose.
Metrics: per-life drift @100/@300/end + visited IoU @32/@128 vs true trajectory.
"""
import glob
import json
import os

import numpy as np
import torch

from diag_map_integration import integrate, load_ep, train_mlp, transitions, visited_iou

CACHE = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1'
GAP, RADIUS, COOLDOWN = 200, 600.0, 50


def integrate_corrected(pred_delta, pose_true, first, feats, thr, mode):
    T = len(pose_true)
    ang_true = np.deg2rad(pose_true[:, 2] % 360.0)
    est = np.zeros((T, 3))
    est[0] = [pose_true[0, 0], pose_true[0, 1], ang_true[0]]
    keyframes = []  # (t, est_pose, feat, true_pose)
    last_corr = -10 ** 9
    for t in range(T - 1):
        if first[t + 1]:
            est[t + 1] = [pose_true[t + 1, 0], pose_true[t + 1, 1], ang_true[t + 1]]
            keyframes = []
            last_corr = -10 ** 9
            continue
        dx, dy, da = pred_delta[t]
        c, s = np.cos(est[t, 2]), np.sin(est[t, 2])
        est[t + 1, 0] = est[t, 0] + c * dx - s * dy
        est[t + 1, 1] = est[t, 1] + s * dx + c * dy
        est[t + 1, 2] = est[t, 2] + da
        nt = t + 1
        if nt % 10 == 0:
            true_kf = np.array([pose_true[nt, 0], pose_true[nt, 1], ang_true[nt]])
            keyframes.append((nt, est[nt].copy(), feats[nt], true_kf))
        if nt - last_corr >= COOLDOWN and keyframes:
            cand = [(tk, ek, fk, tk_true) for (tk, ek, fk, tk_true) in keyframes
                    if nt - tk > GAP and np.hypot(*(est[nt, :2] - ek[:2])) < RADIUS]
            if cand:
                dists = [float(np.linalg.norm(feats[nt] - fk)) for (_, _, fk, _) in cand]
                j = int(np.argmin(dists))
                if dists[j] < thr:
                    tk, ek, fk, tk_true = cand[j]
                    est[nt] = ek.copy() if mode == 'realistic' else tk_true.copy()
                    last_corr = nt
    # drift stats per life (same accounting as diag_map_integration.integrate)
    drifts = {}
    life_start = 0
    for t in range(T):
        if first[t] and t > 0:
            life_start = t
        age = t - life_start
        err = float(np.hypot(*(est[t, :2] - pose_true[t, :2])))
        for mark in (100, 300):
            if age == mark:
                drifts.setdefault(mark, []).append(err)
        if t == T - 1 or (t + 1 < T and first[t + 1]):
            drifts.setdefault('end', []).append(err)
    return est, drifts


def main():
    torch.set_num_threads(4)
    eps = []
    for cp in sorted(glob.glob(os.path.join(CACHE, 'ep_*.npz'))):
        h, pose, act, first = load_ep(cp)
        X, y, ok = transitions(h, pose, act, first)
        eps.append(dict(h=h, pose=pose, act=act, first=first, X=X, y=y, ok=ok))
    test_idx = [i for i in range(len(eps)) if i % 3 == 2]
    train_idx = [i for i in range(len(eps)) if i % 3 != 2]
    Xtr = np.concatenate([eps[i]['X'][eps[i]['ok']] for i in train_idx])
    Ytr = np.concatenate([eps[i]['y'][eps[i]['ok']] for i in train_idx])
    net, mu, sd, ym, ys = train_mlp(Xtr, Ytr)

    # standardization stats for keyframe features + distance threshold from train revisits
    hall = np.concatenate([eps[i]['h'] for i in train_idx]).astype(np.float32)
    fmu, fsd = hall.mean(0), hall.std(0).clip(min=1e-6)
    rng = np.random.default_rng(0)
    pos_dists = []
    for i in train_idx:
        ep = eps[i]
        F = (ep['h'].astype(np.float32) - fmu) / fsd
        pose, first = ep['pose'], ep['first']
        life = np.cumsum(first) - first
        for a in range(0, len(pose) - GAP, 37):
            cand = np.arange(a + GAP, len(pose))
            cand = cand[life[cand] == life[a]]
            if len(cand) == 0:
                continue
            d = np.hypot(*(pose[cand, :2] - pose[a, :2]).T)
            hits = cand[d < 32.0]
            if len(hits):
                j = int(rng.choice(hits))
                pos_dists.append(float(np.linalg.norm(F[j] - F[a])))
    thr = float(np.median(pos_dists)) if pos_dists else 1e9
    print(f'threshold (median revisit feat dist) = {thr:.2f} from {len(pos_dists)} train pairs', flush=True)

    def predict(X_):
        with torch.no_grad():
            Xn = torch.from_numpy(((X_ - mu) / sd).astype(np.float32))
            return (net(Xn).numpy() * ys + ym).astype(np.float64)

    agg = {'realistic': {}, 'oracle': {}}
    ious = {'realistic': [], 'oracle': []}
    ious128 = {'realistic': [], 'oracle': []}
    for i in test_idx:
        ep = eps[i]
        pred = predict(ep['X'])
        feats = (ep['h'].astype(np.float32) - fmu) / fsd
        for mode in ('realistic', 'oracle'):
            est, drifts = integrate_corrected(pred, ep['pose'], ep['first'], feats, thr, mode)
            ious[mode].append(visited_iou(est[:, :2], ep['pose'][:, :2]))
            ious128[mode].append(visited_iou(est[:, :2], ep['pose'][:, :2], cell=128.0))
            for k, v in drifts.items():
                agg[mode].setdefault(k, []).extend(v)
    out = dict(n_test_eps=len(test_idx), threshold=round(thr, 2),
               variants={name: dict(
                   drift100_med=round(float(np.median(agg[name].get(100, [np.nan]))), 1),
                   drift300_med=round(float(np.median(agg[name].get(300, [np.nan]))), 1),
                   drift_end_med=round(float(np.median(agg[name].get('end', [np.nan]))), 1),
                   visited_iou=round(float(np.mean(ious[name])), 4),
                   visited_iou128=round(float(np.mean(ious128[name])), 4)) for name in agg},
               note='oracle snap uses keyframe TRUE pose (upper bound); realistic snaps to its estimated pose')
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs('reports/dm', exist_ok=True)
    json.dump(out, open('reports/dm/diag_map_corrected.json', 'w'), indent=2)
    print('saved reports/dm/diag_map_corrected.json', flush=True)


if __name__ == '__main__':
    main()
