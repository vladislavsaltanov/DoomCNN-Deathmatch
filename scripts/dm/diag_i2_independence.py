"""I2 independence falsifier (Minimax scheme precondition): vision vs proximity sources.

Same protocol for both heads on walkability 8x8 (held folds):
  A: ridge from h_s1 (whole frame) -> egomap8
  B: per-cell logistic from Z0 cells (96ch/cell) -> mapped egomap cell
  fusion: 2-param logistic on [logitA, logitB] (train-fit)
  residual correlation between A and B errors on held cells.
Bars: B >= A+0.05 AUC; fusion >= max(A,B)+0.05; residual corr < 0.5.
Secondary: depth MAE (label units) per-cell ridge from Z0 vs h_s1 ridge.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import glob
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from doomagent.dm.corticalloop_s3 import load_cached_episode, load_episode_labels

torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA, CACHE = 'data/dm/dagger_v1', 'data/dm_cache_cl_fp16/dagger_v1'
items = []
for p in sorted(glob.glob(os.path.join(DATA, 'ep_*.npz'))):
    items.append({'npz': p, 'cache': os.path.join(CACHE, os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

ROWS = np.clip((np.arange(6) * 8 / 6).astype(int), 0, 7)   # 6 z0-rows -> 8 egomap rows
COLS = np.arange(8)

def ridge_fit(X, Y, lam=10.0, dev_=None):
    Xb = torch.cat([X, torch.ones(len(X), 1, device=X.device)], dim=1)
    A = Xb.T @ Xb + lam * torch.eye(Xb.shape[1], device=X.device)
    A[-1, -1] -= lam
    return torch.linalg.solve(A, Xb.T @ torch.from_numpy(Y).to(X.device).float())

data = {'tr': [], 'te': []}
for ei, it in enumerate(items):
    ep = load_cached_episode(it)
    lbl = load_episode_labels(it)
    with np.load(it['npz']) as z:
        depth = np.asarray(z['depth'], dtype=np.float32) / 255.0   # (T,8,16)
    h = np.asarray(ep['h_s1'], dtype=np.float32)
    z0 = np.asarray(ep['z0'], dtype=np.float32)
    ego8 = np.asarray(lbl['egomap8'], dtype=np.float32)
    ego_ok = np.asarray(lbl['egomap_ok'], dtype=bool)
    T = min(len(h), len(depth), len(ego8))
    fold = 'te' if ei % 3 == 2 else 'tr'
    data[fold].append((h[:T], z0[:T], ego8[:T], ego_ok[:T], depth[:T]))

def concat(key_idx, fold):
    return np.concatenate([d[key_idx] for d in data[fold]])

Htr = torch.from_numpy(concat(0, 'tr')).to(dev); Hte = torch.from_numpy(concat(0, 'te')).to(dev)
Etr = concat(2, 'tr'); Ete = concat(2, 'te')
Otr = concat(3, 'tr'); Ote = concat(3, 'te')
print('frames train', len(Htr), 'held', len(Hte), flush=True)

# Head A: h_s1 ridge -> egomap8
W = ridge_fit(Htr, Etr)
with torch.no_grad():
    Xb = torch.cat([Hte, torch.ones(len(Hte), 1, device=dev)], dim=1)
    PA = (Xb @ W).cpu().numpy()                       # (T,64)
    Xb_tr = torch.cat([Htr, torch.ones(len(Htr), 1, device=dev)], dim=1)
    PA_tr = (Xb_tr @ W).cpu().numpy()

def cells_of(Zlist, fold):
    Xs, ys, oks = [], [], []
    for z0 in Zlist:
        T = len(z0)
        Xs.append(z0.transpose(0, 2, 3, 1).reshape(-1, 96))
    return np.concatenate(Xs)

Ztr_all = [d[1] for d in data['tr']]; Zte_all = [d[1] for d in data['te']]

def mapped_targets(E, O):
    T = len(E)
    ego = E.reshape(T, 8, 8)
    ok = np.broadcast_to(O[:, None, None], (T, 8, 8))
    cy = ego[:, ROWS][:, :, COLS].reshape(-1)
    co = ok[:, ROWS][:, :, COLS].reshape(-1)
    return cy, co

def mapped_A(PA_):
    T = len(PA_)
    return PA_.reshape(T, 8, 8)[:, ROWS][:, :, COLS].reshape(-1)

ytr_m, oktr = mapped_targets(Etr, Otr)
yte_m, okte = mapped_targets(Ete, Ote)
Xtr_c = cells_of(Ztr_all, 'tr'); Xte_c = cells_of(Zte_all, 'te')
assert len(Xtr_c) == len(ytr_m) and len(Xte_c) == len(yte_m), (len(Xtr_c), len(ytr_m))

clfB = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
clfB.fit(Xtr_c[oktr], (ytr_m[oktr] >= 0.5).astype(int))
PB_te = clfB.predict_proba(Xte_c)[:, 1]
PB_tr = clfB.predict_proba(Xtr_c)[:, 1]

A_te = mapped_A(PA); A_tr = mapped_A(PA_tr)
ybin_te = (yte_m >= 0.5).astype(int)

def auc(p, m):
    return float(roc_auc_score(ybin_te[m], p[m])) if len(np.unique(ybin_te[m])) > 1 else None

aucA = auc(A_te, okte); aucB = auc(PB_te, okte)

# fusion: logistic on logits of A,B fit on train cells
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

Ftr = np.stack([logit(np.clip(A_tr, 0, 1)), logit(PB_tr)], axis=1)
Fte = np.stack([logit(np.clip(A_te, 0, 1)), logit(PB_te)], axis=1)
clfF = LogisticRegression(C=1.0, max_iter=1000)
clfF.fit(Ftr[oktr], (ytr_m[oktr] >= 0.5).astype(int))
PF_te = clfF.predict_proba(Fte)[:, 1]
aucF = auc(PF_te, okte)

resid_corr = float(np.corrcoef((A_te - yte_m)[okte], (PB_te - yte_m)[okte])[0, 1])

# secondary: depth per-cell MAE (label units): A from h_s1 ridge to depth cells pooled to 6x8; B per-cell ridge on Z0
Dtr = concat(4, 'tr'); Dte = concat(4, 'te')          # (T,8,16)
def depth_cells(D):
    T = len(D)
    d = D.reshape(T, 8, 16)
    # pool to 6x8: rows 8->6 nearest, cols 16->8 mean pairs
    rows = np.clip((np.arange(6) * 8 / 6).astype(int), 0, 7)
    return d[:, rows][:, :, :].reshape(T, 6, 16).reshape(T, 6, 8, 2).mean(-1).reshape(-1)
yDtr = depth_cells(Dtr); yDte = depth_cells(Dte)
WD = ridge_fit(Htr, Dtr.reshape(len(Dtr), -1))
with torch.no_grad():
    Xb = torch.cat([Hte, torch.ones(len(Hte), 1, device=dev)], dim=1)
    PD_A = (Xb @ WD).cpu().numpy()                     # (T,128) 8x16
    PD_A_cells = PD_A.reshape(-1, 8, 16)[:, ROWS][:, :, :].reshape(-1, 6, 8, 2).mean(-1).reshape(-1)
# per-cell ridge Z0 -> depth cell value
Xb_tr = torch.cat([torch.from_numpy(Xtr_c).to(dev), torch.ones(len(Xtr_c), 1, device=dev)], dim=1)
WDb = ridge_fit(torch.from_numpy(Xtr_c).to(dev), yDtr)
with torch.no_grad():
    Xb_te = torch.cat([torch.from_numpy(Xte_c).to(dev), torch.ones(len(Xte_c), 1, device=dev)], dim=1)
    PD_B = (Xb_te @ WDb).clamp(0, 1).cpu().numpy().ravel()
maeA = float(np.abs(PD_A_cells - yDte).mean())
maeB = float(np.abs(PD_B[:len(yDte)] - yDte).mean()) if len(PD_B) >= len(yDte) else None

report = dict(
    walkability=dict(auc_A_hs1=aucA, auc_B_z0cell=aucB, auc_fusion=aucF,
                     resid_corr=resid_corr, n_cells_held=int(okte.sum())),
    depth_mae=dict(A_hs1=maeA, B_z0cell=maeB),
    bars=dict(B_ge_A_plus05=bool(aucB is not None and aucA is not None and aucB >= aucA + 0.05),
              fusion_ge_max_plus05=bool(aucF is not None and max(aucA, aucB) is not None and aucF >= max(aucA, aucB) + 0.05),
              resid_corr_lt05=bool(resid_corr < 0.5)),
)
print(json.dumps(report, indent=1), flush=True)
json.dump(report, open('reports/dm/diag_i2_independence.json', 'w'), indent=2)
print('saved reports/dm/diag_i2_independence.json', flush=True)
