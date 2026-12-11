"""F1/F2 probes for MapLoop direction (user reframe: pathfinding/memory over anti-stuck):

F1 odometry: from cached Z0[t-1], Z0[t] (channel-pooled spatial maps) predict ego-motion
   (agent-frame dx/dy/dangle) -- grouped-by-episode CV Ridge R2.
F2 corridors: from Z0[t] predict egomap walkable crop (recorded teacher-nav egomap, pooled 2x2 -> 8x8)
   -- per-cell AUC averaged. CPU only, uses dagger cache npz + recorded pose/egomap.
"""
import glob
import json
import os

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

CACHE = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1'
DATA = 'data/dm/dagger_v1'


def pool48(z0):
    return z0.astype(np.float32).mean(axis=1).reshape(len(z0), -1)  # (T,48) channel-mean 6x8


def main():
    Xs, Y_ego, Y_world, EP = [], [], [], []
    Xe, Ye, EPE = [], [], []
    for ei, cp in enumerate(sorted(glob.glob(os.path.join(CACHE, 'ep_*.npz')))):
        npz = np.load(os.path.join(DATA, os.path.basename(cp)))
        pose = np.asarray(npz['pose'], dtype=np.float64)
        with np.load(cp) as c:
            z48 = pool48(np.asarray(c['z0']))
        T = len(pose)
        if T < 3 or 'egomap' not in npz.files:
            continue
        ang = pose[:, 2]
        dxy = pose[1:, :2] - pose[:-1, :2]
        dang = np.angle(np.exp(1j * (ang[1:] - ang[:-1])))
        cs, sn = np.cos(ang[:-1]), np.sin(ang[:-1])
        ego_dx = cs * dxy[:, 0] + sn * dxy[:, 1]
        ego_dy = -sn * dxy[:, 0] + cs * dxy[:, 1]
        feat = np.concatenate([z48[:-1], z48[1:]], axis=1)
        sel = np.arange(0, len(feat), 2)
        Xs.append(feat[sel])
        Y_ego.append(np.stack([ego_dx[sel], ego_dy[sel], dang[sel]], 1))
        Y_world.append(np.stack([dxy[sel, 0], dxy[sel, 1], dang[sel]], 1))
        EP.append(np.full(len(sel), ei))
        ego = np.asarray(npz['egomap']).astype(np.float32)  # (T,16,16)
        ego8 = ego.reshape(T, 8, 2, 8, 2).mean(axis=(2, 4)).reshape(T, 64)
        sel2 = np.arange(0, T, 4)
        Xe.append(z48[sel2])
        Ye.append(ego8[sel2])
        EPE.append(np.full(len(sel2), ei))
    X = np.concatenate(Xs); Ye_ = np.concatenate(Y_ego); Yw = np.concatenate(Y_world); EP = np.concatenate(EP)
    Xe = np.concatenate(Xe); Yeg = np.concatenate(Ye); EPE = np.concatenate(EPE)
    folds = EP % 3
    efolds = EPE % 3

    def ridge_cv(X_, Y_, folds_):
        r2s = []
        for f in range(3):
            tr, te = folds_ != f, folds_ == f
            sc = StandardScaler().fit(X_[tr])
            reg = Ridge(alpha=10.0).fit(sc.transform(X_[tr]), Y_[tr])
            r2s.append(r2_score(Y_[te], reg.predict(sc.transform(X_[te])), multioutput='variance_weighted'))
        return round(float(np.mean(r2s)), 4)

    ego_r2 = ridge_cv(X, Ye_, folds)
    world_r2 = ridge_cv(X, Yw, folds)
    aucs = []
    for f in range(3):
        tr, te = efolds != f, efolds == f
        sc = StandardScaler().fit(Xe[tr])
        reg = Ridge(alpha=10.0).fit(sc.transform(Xe[tr]), Yeg[tr])
        pred = reg.predict(sc.transform(Xe[te]))
        cell_aucs = []
        ybin = (Yeg[te] >= 0.5).astype(int)
        for c in range(Yeg.shape[1]):
            if len(np.unique(ybin[:, c])) > 1:
                cell_aucs.append(float(roc_auc_score(ybin[:, c], pred[:, c])))
        aucs.append(float(np.mean(cell_aucs)))
    out = dict(odometry_agentframe_r2=ego_r2, odometry_worldframe_r2=world_r2,
               egomap_cell_auc=round(float(np.mean(aucs)), 4),
               n_odom=int(len(X)), n_egomap=int(len(Xe)),
               note='F1/F2 probes on dagger cache (PPO-best student rollouts)')
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs('reports/dm', exist_ok=True)
    json.dump(out, open('reports/dm/probe_odometry_egomap.json', 'w'), indent=2)
    print('saved reports/dm/probe_odometry_egomap.json', flush=True)


if __name__ == '__main__':
    main()
