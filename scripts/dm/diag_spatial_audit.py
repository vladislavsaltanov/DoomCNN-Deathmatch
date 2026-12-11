"""Step-0 audit (Minimax plan): existing spatial heads on held-out DAgger folds.

(a) Existing aux depth head of 401k (Linear on h_s1, sigmoid) vs recorded depth targets:
    8-quantile-bin accuracy (bins from train folds) + MAE/correlation. Also a refit linear
    probe on h_s1 (feature ceiling). Bars: existing >=0.65 keeps depth-channel alive; <0.50 kills.
(b) Per-cell walkability probe on Z0 grid cells (96ch/cell -> egomap8 cell logit), grouped
    folds; compare AUC vs historical channel-mean baseline 0.652. Bar >=0.70.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import glob
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.corticalloop_s3 import load_cached_episode, load_episode_labels
from doomagent.dm.model import load_model

torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA, CACHE = 'data/dm/dagger_v1', 'data/dm_cache_cl_fp16/dagger_v1'
items = []
for p in sorted(glob.glob(os.path.join(DATA, 'ep_*.npz'))):
    items.append({'npz': p, 'cache': os.path.join(CACHE, os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

model = load_model('runs/dm/stage4_v1_ppo2/best.pt', map_location='cpu').to(dev).eval()
print('aux sizes', AUX_SIZES, 'aux_on', model.aux_on, flush=True)
aux_w = model.aux.weight.detach()
aux_b = model.aux.bias.detach()
offsets = {}
o = 0
for k, v in AUX_SIZES.items():
    offsets[k] = (o, o + v)
    o += v
d0, d1 = offsets['depth']
print('depth slice', d0, d1, flush=True)

Htr, Dtr, Hte, Dte = [], [], [], []
Ztr, Ytr, Zte, Yte = [], [], [], []
for ei, it in enumerate(items):
    ep = load_cached_episode(it)
    lbl = load_episode_labels(it)
    with np.load(it['npz']) as z:
        depth = np.asarray(z['depth'], dtype=np.float32) / 255.0   # (T,8,16)
    h = np.asarray(ep['h_s1'], dtype=np.float32)
    z0 = np.asarray(ep['z0'], dtype=np.float32)                    # (T,96,6,8)
    ego8 = np.asarray(lbl['egomap8'], dtype=np.float32)            # (T,64) 8x8 pooled
    ego_ok = np.asarray(lbl['egomap_ok'], dtype=bool)
    T = min(len(h), len(depth), len(ego8))
    h, depth, z0, ego8, ego_ok = h[:T], depth[:T], z0[:T], ego8[:T], ego_ok[:T]
    if ei % 3 == 2:
        Hte.append(h); Dte.append(depth)
        Zte.append(z0); Yte.append((ego8, ego_ok))
    else:
        Htr.append(h); Dtr.append(depth)
        Ztr.append(z0); Ytr.append((ego8, ego_ok))

Htr = torch.from_numpy(np.concatenate(Htr)).to(dev)
Hte = torch.from_numpy(np.concatenate(Hte)).to(dev)
Dtr = np.concatenate(Dtr).reshape(len(Htr), -1)
Dte = np.concatenate(Dte).reshape(len(Hte), -1)
print('steps train', len(Htr), 'held', len(Hte), flush=True)

with torch.no_grad():
    pred_tr = torch.sigmoid(F.linear(Htr, aux_w, aux_b))[:, d0:d1].cpu().numpy()
    pred_te = torch.sigmoid(F.linear(Hte, aux_w, aux_b))[:, d0:d1].cpu().numpy()

# 8 quantile bins from train targets
edges = np.quantile(Dtr, np.linspace(0, 1, 9)[1:-1])
def binacc(P, Y):
    pb = np.digitize(P, edges)
    yb = np.digitize(Y, edges)
    return float((pb == yb).mean())

res = dict(
    depth_existing=dict(
        bin8_acc_held=binacc(pred_te, Dte),
        bin8_acc_train=binacc(pred_tr, Dtr),
        mae_held=float(np.abs(pred_te - Dte).mean()),
        mae_train=float(np.abs(pred_tr - Dtr).mean()),
        corr_held=float(np.corrcoef(pred_te.ravel(), Dte.ravel())[0, 1]),
    )
)

# refit linear probe on h_s1 (feature ceiling), ridge via closed-form on GPU
def ridge_fit(X, Y, lam=10.0):
    Xb = torch.cat([X, torch.ones(len(X), 1, device=X.device)], dim=1)
    A = Xb.T @ Xb + lam * torch.eye(Xb.shape[1], device=X.device)
    A[-1, -1] -= lam
    W = torch.linalg.solve(A, Xb.T @ torch.from_numpy(Y).to(X.device).float())
    return W

Ytr_t = torch.from_numpy(Dtr).to(dev)
W = ridge_fit(Htr, Dtr)
with torch.no_grad():
    Xb = torch.cat([Hte, torch.ones(len(Hte), 1, device=dev)], dim=1)
    pr = (Xb @ W).clamp(0, 1).cpu().numpy()
res['depth_refit_probe'] = dict(bin8_acc_held=binacc(pr, Dte),
                                mae_held=float(np.abs(pr - Dte).mean()),
                                corr_held=float(np.corrcoef(pr.ravel(), Dte.ravel())[0, 1]))

# (b) per-cell walkability probe on Z0 cells: cell (6x8 grid) -> egomap 8x8 pooled has different layout;
#     use pooled alignment: average z0 cells per egomap cell via 2x2-ish mapping is messy; instead probe
#     walkability from whole-grid flattened features reduced per-cell: use each z0 cell to predict the
#     egomap cell at same normalized position (nearest of 8x8 from 6x8 grid centers).
def collect(Zlist, Ylist):
    Xs, ys = [], []
    for z0, (ego8, ego_ok) in zip(Zlist, Ylist):
        T = len(z0)
        # z0 (T,96,6,8) -> cells (T*48,96); egomap (T,8,8)
        ego = ego8.reshape(T, 8, 8)
        ok = ego_ok[:, None, None].repeat(8, 2).repeat(8, 2)[:T, :8, :8] if False else np.broadcast_to(ego_ok[:, None, None], (T, 8, 8))
        # map 6x8 cells to 8x8 egomap cells by nearest center
        rows = np.clip((np.arange(6) * 8 / 6).astype(int), 0, 7)
        cols = np.clip((np.arange(8) * 8 / 8).astype(int), 0, 7)
        cell_y = ego[:, rows][:, :, cols].reshape(-1)
        cell_ok = ok[:, rows][:, :, cols].reshape(-1)
        Xs.append(z0.transpose(0, 2, 3, 1).reshape(-1, 96)[cell_ok])
        ys.append((cell_y[cell_ok] >= 0.5).astype(int))
    return np.concatenate(Xs), np.concatenate(ys)

Xtr_c, ytr_c = collect(Ztr, Ytr)
Xte_c, yte_c = collect(Zte, Yte)
print('cells train', len(Xtr_c), 'held', len(Xte_c), 'walkable rate held', float(yte_c.mean()), flush=True)
clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
clf.fit(Xtr_c, ytr_c)
p_te = clf.predict_proba(Xte_c)[:, 1]
auc_cell = float(roc_auc_score(yte_c, p_te)) if len(np.unique(yte_c)) > 1 else None
res['walkability_percell_z0'] = dict(auc_held=auc_cell, n_cells_held=int(len(yte_c)),
                                    baseline_channel_mean=0.652)

# reference: h_s1 linear probe for walkability (whole-frame -> mean egomap logit per cell is not per-cell;
# use h_s1 -> egomap8 multi-output ridge for AUC comparison)
Etr = np.concatenate([y[0] for y in Ytr]).astype(np.float32)
Ete = np.concatenate([y[0] for y in Yte]).astype(np.float32)
W2 = ridge_fit(Htr, Etr)
with torch.no_grad():
    Xb = torch.cat([Hte, torch.ones(len(Hte), 1, device=dev)], dim=1)
    pe = (Xb @ W2).cpu().numpy()
aucs = []
for c in range(64):
    yb = (Ete[:, c] >= 0.5).astype(int)
    if len(np.unique(yb)) > 1:
        aucs.append(float(roc_auc_score(yb, pe[:, c])))
res['walkability_hs1_ridge'] = dict(auc_held_mean=float(np.mean(aucs)) if aucs else None)

res['bars'] = dict(depth_existing_ge065=bool(res['depth_existing']['bin8_acc_held'] >= 0.65),
                   depth_existing_lt050_kill=bool(res['depth_existing']['bin8_acc_held'] < 0.50),
                   walkability_ge070=bool(auc_cell is not None and auc_cell >= 0.70))
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open('reports/dm/diag_spatial_audit.json', 'w'), indent=2)
print('saved reports/dm/diag_spatial_audit.json', flush=True)
