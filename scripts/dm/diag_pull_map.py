"""Offline map-memory falsifier: does an allocentric descriptor map built from predicted
odometry predict corridors (egomap) better than the current frame alone?

For each dagger episode (per life, reset at respawn):
- integrate MLP odometry (h_s1 pairs + action, trained on ep%3!=2) -> estimated poses;
- map = running-mean z48 descriptor per 32u cell (grid anchored at life-start true pose),
  written online at the ESTIMATED cell;
- at each sampled step, read 3x3 neighborhood descriptors around the estimated cell
  (past writes only, read before write) -> Ridge -> egomap8 (8x8 pooled walkable).
Compare per-cell AUC (front half vs back half) for inputs: direct z48 | map-read | z48+map-read.
Grouped CV by episode (ep%3). CPU only.
"""
import glob
import json
import os

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from diag_map_integration import load_ep, train_mlp, transitions

CELL = 32.0
GS = 64  # grid cells per axis (covers +-1024u around life start; clamped)


def build_reads(ep, est_xy, feat48):
    """Online map build per life; returns read features (T, 9*48) sampled BEFORE write at t."""
    pose = ep['pose']
    first = ep['first']
    T = len(pose)
    reads = np.zeros((T, 9 * feat48.shape[1]), dtype=np.float32)
    life_start_idx = 0
    origin = est_xy[0].copy()
    grid = np.zeros((GS, GS, feat48.shape[1]), dtype=np.float32)
    counts = np.zeros((GS, GS), dtype=np.float32)

    def cell_of(xy):
        c = np.floor((xy - origin) / CELL).astype(int) + GS // 2
        return int(np.clip(c[1], 0, GS - 1)), int(np.clip(c[0], 0, GS - 1))  # row=y, col=x

    for t in range(T):
        if first[t] and t > 0:
            grid[:] = 0
            counts[:] = 0
            origin = est_xy[t].copy()
            life_start_idx = t
        cy, cx = cell_of(est_xy[t])
        patch = np.zeros((9, feat48.shape[1]), dtype=np.float32)
        k = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < GS and 0 <= xx < GS and counts[yy, xx] > 0:
                    patch[k] = grid[yy, xx]
                k += 1
        reads[t] = patch.reshape(-1)
        # write current descriptor (running mean) at estimated cell
        counts[cy, cx] += 1.0
        n = counts[cy, cx]
        grid[cy, cx] += (feat48[t] - grid[cy, cx]) / n
    return reads


def integrate_ep(ep, pred_delta):
    pose = ep['pose']
    first = ep['first']
    T = len(pose)
    ang_true = np.deg2rad(pose[:, 2] % 360.0)
    est = np.zeros((T, 3))
    est[0] = [pose[0, 0], pose[0, 1], ang_true[0]]
    for t in range(T - 1):
        if first[t + 1]:
            est[t + 1] = [pose[t + 1, 0], pose[t + 1, 1], ang_true[t + 1]]
            continue
        dx, dy, da = pred_delta[t]
        c, s = np.cos(est[t, 2]), np.sin(est[t, 2])
        est[t + 1, 0] = est[t, 0] + c * dx - s * dy
        est[t + 1, 1] = est[t, 1] + s * dx + c * dy
        est[t + 1, 2] = est[t, 2] + da
    return est


def auc_by_half(y_true_bin, pred, labels8):
    out = {}
    lab = labels8.reshape(8, 8)
    for name, mask in [('front', lab < 4), ('back', lab >= 4), ('all', np.ones_like(lab, dtype=bool))]:
        aucs = []
        cells = np.where(mask.reshape(-1))[0]
        for c in cells:
            if len(np.unique(y_true_bin[:, c])) > 1:
                aucs.append(float(roc_auc_score(y_true_bin[:, c], pred[:, c])))
        out[name] = round(float(np.mean(aucs)), 4) if aucs else None
    return out


def main():
    torch.set_num_threads(4)
    eps = []
    for cp in sorted(glob.glob('E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1/ep_*.npz')):
        h, pose, act, first = load_ep(cp)
        X, y, ok = transitions(h, pose, act, first)
        with np.load(cp) as c:
            z0 = np.asarray(c['z0'], dtype=np.float32)
        z48 = z0.mean(axis=1).reshape(len(z0), -1)
        z = np.load(os.path.join('data/dm/dagger_v1', os.path.basename(cp)))
        ego = np.asarray(z['egomap'], dtype=np.float32) if 'egomap' in z.files else None
        eps.append(dict(h=h, pose=pose, act=act, first=first, X=X, y=y, ok=ok, z48=z48, egomap=ego))
    test_idx = [i for i in range(len(eps)) if i % 3 == 2]
    train_idx = [i for i in range(len(eps)) if i % 3 != 2]
    Xtr = np.concatenate([eps[i]['X'][eps[i]['ok']] for i in train_idx])
    Ytr = np.concatenate([eps[i]['y'][eps[i]['ok']] for i in train_idx])
    net, mu, sd, ym, ys = train_mlp(Xtr, Ytr)

    def predict(X_):
        with torch.no_grad():
            Xn = torch.from_numpy(((X_ - mu) / sd).astype(np.float32))
            return (net(Xn).numpy() * ys + ym).astype(np.float64)

    # collect per-step datasets for all episodes (reads built online with estimated poses)
    data = {}
    for name in ('direct', 'map', 'both'):
        data[name] = ([], [], [])
    for ei, ep in enumerate(eps):
        if ep['egomap'] is None:
            continue
        pred = predict(ep['X'])
        est = integrate_ep(ep, pred)
        reads = build_reads(ep, est[:, :2], ep['z48'])
        ego8 = ep['egomap'].reshape(len(ep['pose']), 8, 2, 8, 2).mean(axis=(2, 4)).reshape(len(ep['pose']), 64)
        sel = np.arange(0, len(ep['pose']), 4)
        for name, X_ in [('direct', ep['z48'][sel]), ('map', reads[sel]),
                         ('both', np.concatenate([ep['z48'][sel], reads[sel]], 1))]:
            data[name][0].append(X_)
            data[name][1].append(ego8[sel])
            data[name][2].append(np.full(len(sel), ei))
    labels8 = np.arange(64).reshape(8, 8) // 8  # row index per cell (0=top/front?)
    results = {}
    for name in ('direct', 'map', 'both'):
        X = np.concatenate(data[name][0]); Y = np.concatenate(data[name][1]); EP = np.concatenate(data[name][2])
        Yb = (Y >= 0.5).astype(int)
        folds = EP % 3
        aucs_all, aucs_front, aucs_back = [], [], []
        for f in range(3):
            tr, te = folds != f, folds == f
            sc = StandardScaler().fit(X[tr])
            reg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), Y[tr])
            pred = reg.predict(sc.transform(X[te]))
            r = auc_by_half(Yb[te], pred, labels8)
            aucs_all.append(r['all']); aucs_front.append(r['front']); aucs_back.append(r['back'])
        results[name] = dict(all=round(float(np.mean(aucs_all)), 4),
                             front=round(float(np.mean(aucs_front)), 4),
                             back=round(float(np.mean(aucs_back)), 4))
        print(name, results[name], flush=True)
    out = dict(results=results, n_test_eps=len(test_idx),
               note='egomap rows 0-3 treated as front half (assumed); map reads use estimated poses only')
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs('reports/dm', exist_ok=True)
    json.dump(out, open('reports/dm/diag_pull_map.json', 'w'), indent=2)
    print('saved reports/dm/diag_pull_map.json', flush=True)


if __name__ == '__main__':
    main()
