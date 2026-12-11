"""F1b: odometry learnability from richer features (h_s1 pairs, pooled Z0 pairs) with Ridge + MLP.
Targets: agent-frame ego-motion (dx, dy, dangle). Episode-grouped CV (ep%3), CPU torch MLP.
"""
import glob
import json
import os

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

CACHE = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1'
DATA = 'data/dm/dagger_v1'


def load_all():
    Xh, Xz, Xa, Y, EP = [], [], [], [], []
    for ei, cp in enumerate(sorted(glob.glob(os.path.join(CACHE, 'ep_*.npz')))):
        with np.load(cp) as c:
            z0 = np.asarray(c['z0'], dtype=np.float32)
            h = np.asarray(c['h_s1'], dtype=np.float32)
        z = np.load(os.path.join(DATA, os.path.basename(cp)))
        pose = np.asarray(z['pose'], dtype=np.float64)
        T = len(pose)
        ang = np.deg2rad(pose[:, 2] % 360.0)  # recorded pose angle is DEGREES in [0,360)
        dxy = pose[1:, :2] - pose[:-1, :2]
        dang = np.angle(np.exp(1j * (ang[1:] - ang[:-1])))
        cs, sn = np.cos(ang[:-1]), np.sin(ang[:-1])
        y = np.stack([cs * dxy[:, 0] + sn * dxy[:, 1], -sn * dxy[:, 0] + cs * dxy[:, 1], dang], 1)
        z48 = z0.mean(axis=1).reshape(T, -1)
        first = np.asarray(z['first'], dtype=bool)
        ok = ~first[1:]  # exclude respawn teleports: pose jump is not ego-motion
        sel_all = np.arange(0, T - 1, 2)
        sel = sel_all[ok[sel_all]]
        Xh.append(np.concatenate([h[:-1], h[1:]], 1)[sel])
        Xz.append(np.concatenate([z48[:-1], z48[1:]], 1)[sel])
        act = np.asarray(z['executed'], dtype=np.int64)  # act[t] drives pose t -> t+1
        a_oh = np.zeros((T, 24), dtype=np.float32)
        a_oh[np.arange(T), act[:, 0]] = 1.0
        a_oh[np.arange(T), 9 + act[:, 1]] = 1.0
        Xa.append(a_oh[:-1][sel])
        Y.append(y[sel])
        EP.append(np.full(len(sel), ei))
    return (np.concatenate(Xh), np.concatenate(Xz), np.concatenate(Xa), np.concatenate(Y), np.concatenate(EP))


def ridge_cv(X, Y, folds):
    r2s = []
    for f in range(3):
        tr, te = folds != f, folds == f
        sc = StandardScaler().fit(X[tr])
        reg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), Y[tr])
        r2s.append(r2_score(Y[te], reg.predict(sc.transform(X[te])), multioutput='raw_values'))
    return np.mean(r2s, axis=0)


def mlp_cv(X, Y, folds, seed=0):
    torch.manual_seed(seed)
    r2s = []
    Xn = X.astype(np.float32)
    Yn = Y.astype(np.float32)
    ym, ys = Yn.mean(0), Yn.std(0).clip(min=1e-6)
    for f in range(3):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        sc = StandardScaler().fit(Xn[tr])
        Xtr = torch.from_numpy(sc.transform(Xn[tr]).astype(np.float32))
        Ytr = torch.from_numpy((Yn[tr] - ym) / ys)
        Xte = torch.from_numpy(sc.transform(Xn[te]).astype(np.float32))
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.SiLU(),
                                  torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.MSELoss()
        g = torch.Generator().manual_seed(seed + f)
        for epoch in range(12):
            perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(perm), 512):
                idx = perm[i:i + 512]
                opt.zero_grad()
                loss = lossf(net(Xtr[idx]), Ytr[idx])
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = net(Xte).numpy() * ys + ym
        r2s.append(r2_score(Yn[te], pred, multioutput='raw_values'))
    return np.mean(r2s, axis=0)


def main():
    torch.set_num_threads(4)
    Xh, Xz, Xa, Y, EP = load_all()
    folds = EP % 3
    out = {}
    for name, X in [('h_pair', Xh), ('z48_pair', Xz), ('h+z48', np.concatenate([Xh, Xz], 1)),
                    ('act_only', Xa), ('h+act', np.concatenate([Xh, Xa], 1)),
                    ('h+z48+act', np.concatenate([Xh, Xz, Xa], 1))]:
        r = ridge_cv(X, Y, folds)
        out[f'ridge_{name}'] = [round(float(v), 4) for v in r]
        print(f'ridge {name}: dx/dy/dang R2 = {out[f"ridge_{name}"]}', flush=True)
    for name, X in [('h_pair', Xh), ('h+act', np.concatenate([Xh, Xa], 1)),
                    ('h+z48+act', np.concatenate([Xh, Xz, Xa], 1))]:
        r = mlp_cv(X, Y, folds)
        out[f'mlp_{name}'] = [round(float(v), 4) for v in r]
        print(f'mlp {name}: dx/dy/dang R2 = {out[f"mlp_{name}"]}', flush=True)
    out['note'] = 'agent-frame ego-motion R2 per dimension (dx, dy, dangle); grouped CV ep%3'
    json.dump(out, open('reports/dm/probe_odometry2.json', 'w'), indent=2)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    main()
