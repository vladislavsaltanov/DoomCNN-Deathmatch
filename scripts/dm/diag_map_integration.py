"""M2 offline falsifier: can predicted odometry build a usable allocentric map?

Trains the probe-MLP odometry (h_s1 pairs + executed action -> agent-frame delta) on 2/3 of
dagger episodes, integrates it OPEN-LOOP on held-out episodes (reset only at respawns, where
true spawn pose is used as the life anchor), and measures:
- per-life position drift at +100/+300/end-of-life steps and heading drift,
- visited-cell IoU (32-unit grid) between estimated and true trajectories.
Action-only odometry ablation included. CPU only (cached h_s1/z0 + recorded pose).
"""
import glob
import json
import os

import numpy as np
import torch

CACHE = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1'
DATA = 'data/dm/dagger_v1'
CELL = 32.0


def load_ep(cp):
    with np.load(cp) as c:
        h = np.asarray(c['h_s1'], dtype=np.float32)
    z = np.load(os.path.join(DATA, os.path.basename(cp)))
    pose = np.asarray(z['pose'], dtype=np.float64)
    act = np.asarray(z['executed'], dtype=np.int64)
    first = np.asarray(z['first'], dtype=bool)
    return h, pose, act, first


def transitions(h, pose, act, first):
    """Features/targets per transition t (pose[t]->pose[t+1]); respawn transitions excluded."""
    ang = np.deg2rad(pose[:, 2] % 360.0)
    dxy = pose[1:, :2] - pose[:-1, :2]
    dang = np.angle(np.exp(1j * (ang[1:] - ang[:-1])))
    cs, sn = np.cos(ang[:-1]), np.sin(ang[:-1])
    y = np.stack([cs * dxy[:, 0] + sn * dxy[:, 1], -sn * dxy[:, 0] + cs * dxy[:, 1], dang], 1).astype(np.float32)
    T = len(pose)
    a_oh = np.zeros((T, 24), dtype=np.float32)
    a_oh[np.arange(T), act[:, 0]] = 1.0
    a_oh[np.arange(T), 9 + act[:, 1]] = 1.0
    X = np.concatenate([h[:-1], h[1:], a_oh[:-1]], 1)
    ok = ~first[1:]
    return X, y, ok


def train_mlp(Xtr, Ytr, seed=0, epochs=10):
    torch.manual_seed(seed)
    ym, ys = Ytr.mean(0), Ytr.std(0).clip(min=1e-6)
    mu, sd = Xtr.mean(0), Xtr.std(0).clip(min=1e-6)
    Xn = ((Xtr - mu) / sd).astype(np.float32)
    Yn = ((Ytr - ym) / ys).astype(np.float32)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(Xn)
    Yt = torch.from_numpy(Yn)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
    return net, mu, sd, ym, ys


def integrate(pred_delta, pose_true, first):
    """Open-loop integration per life (reset to true pose at each life start).

    pred_delta: (T-1,3) agent-frame deltas for transitions 0..T-2.
    Returns est poses (T,3) [x,y,heading_rad] and per-life drift stats."""
    T = len(pose_true)
    est = np.zeros((T, 3))
    ang_true = np.deg2rad(pose_true[:, 2] % 360.0)
    est[0] = [pose_true[0, 0], pose_true[0, 1], ang_true[0]]
    for t in range(T - 1):
        if first[t + 1]:
            est[t + 1] = [pose_true[t + 1, 0], pose_true[t + 1, 1], ang_true[t + 1]]
            continue
        dx, dy, da = pred_delta[t]
        c, s = np.cos(est[t, 2]), np.sin(est[t, 2])
        est[t + 1, 0] = est[t, 0] + c * dx - s * dy
        est[t + 1, 1] = est[t, 1] + s * dx + c * dy
        est[t + 1, 2] = est[t, 2] + da
    # drift within lives: steps since life start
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


def visited_iou(est_xy, true_xy, cell=CELL):
    def cells(xy):
        return set(map(tuple, np.floor(xy / cell).astype(int).tolist()))
    a, b = cells(est_xy), cells(true_xy)
    return len(a & b) / max(len(a | b), 1)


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
    # action-only ablation: zero the h blocks at inference (model trained with h present would
    # degrade unfairly; instead train a second head on action features only)
    act_dim = 24
    net_a, mu_a, sd_a, ym_a, ys_a = train_mlp(Xtr[:, -act_dim:], Ytr, seed=1)

    def predict(net_, mu_, sd_, ym_, ys_, X_):
        with torch.no_grad():
            Xn = torch.from_numpy(((X_ - mu_) / sd_).astype(np.float32))
            return (net_(Xn).numpy() * ys_ + ym_).astype(np.float64)

    agg = {'mlp': {}, 'act_only': {}}
    ious = {'mlp': [], 'act_only': []}
    ious128 = {'mlp': [], 'act_only': []}
    for i in test_idx:
        ep = eps[i]
        for name, (net_, mu_, sd_, ym_, ys_, Xin) in {
            'mlp': (net, mu, sd, ym, ys, ep['X']),
            'act_only': (net_a, mu_a, sd_a, ym_a, ys_a, ep['X'][:, -act_dim:]),
        }.items():
            pred = predict(net_, mu_, sd_, ym_, ys_, Xin)
            est, drifts = integrate(pred, ep['pose'], ep['first'])
            ious[name].append(visited_iou(est[:, :2], ep['pose'][:, :2]))
            ious128[name].append(visited_iou(est[:, :2], ep['pose'][:, :2], cell=128.0))
            for k, v in drifts.items():
                agg[name].setdefault(k, []).extend(v)
    out = dict(n_test_eps=len(test_idx), cell_units=CELL,
               variants={name: dict(
                   drift100_med=round(float(np.median(agg[name].get(100, [np.nan]))), 1),
                   drift300_med=round(float(np.median(agg[name].get(300, [np.nan]))), 1),
                   drift_end_med=round(float(np.median(agg[name].get('end', [np.nan]))), 1),
                   visited_iou=round(float(np.mean(ious[name])), 4),
                   visited_iou128=round(float(np.mean(ious128[name])), 4)) for name in agg})
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs('reports/dm', exist_ok=True)
    json.dump(out, open('reports/dm/diag_map_integration.json', 'w'), indent=2)
    print('saved reports/dm/diag_map_integration.json', flush=True)


if __name__ == '__main__':
    main()
