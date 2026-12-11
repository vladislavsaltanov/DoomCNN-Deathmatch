"""Fine-place revival falsifier (preregistered kill, 1-day budget).

Hypothesis: place identity exists at <64u scale (not 200-350u). Train a spatial-grid
descriptor (per-cell channel mixing, layout preserved, NO global spatial pool) with
positives = same 64u cell (heading<45deg, gap>30, same life), hard negatives =
adjacent 64u cells (Chebyshev 1-2) or 200-350u ring. Then cluster held-out embeddings
into 128u nodes (leader clustering) and measure purity + edge validity.
Bars (primary = grid encoder): held-out balanced acc >= 0.75 (train-calibrated thr),
purity128 >= 0.80, edge validity >= 0.70. Frozen h_s1 is the baseline descriptor.
Episodes split by ep_idx%3: train !=2, held ==2.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from doomagent.dm.corticalloop_s3 import load_cached_episode

rng = np.random.default_rng(0)
torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA = 'data/dm/dagger_v1'
CACHE = 'data/dm_cache_cl_fp16/dagger_v1'
items = []
for p in sorted(glob.glob(os.path.join(DATA, 'ep_*.npz'))):
    items.append({'npz': p, 'cache': os.path.join(CACHE, os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

eps = []
for it in items:
    ep = load_cached_episode(it)
    with np.load(it['npz']) as z:
        pose = np.asarray(z['pose'], dtype=np.float64)
    T = len(pose)
    z0 = np.asarray(ep['z0'], dtype=np.float32)          # (T,96,6,8)
    m0 = np.asarray(ep['m0'], dtype=np.float32)          # (T,32,6,8)
    zg = z0.reshape(T, 24, 4, 6, 8).mean(axis=2)         # (T,24,6,8) channel-group mean
    mg = m0.reshape(T, 8, 4, 6, 8).mean(axis=2)          # (T,8,6,8)
    X = np.concatenate([zg, mg], axis=1).reshape(T, -1).astype(np.float16)  # (T,1536)
    h = np.asarray(ep['h_s1'], dtype=np.float32)
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)
    reset = np.asarray(ep['respawn'], dtype=bool) | np.asarray(ep['match_first'], dtype=bool)
    cell64 = np.floor(pose[:, :2] / 64.0).astype(np.int64)
    eps.append(dict(X=X, h=h, pose=pose, head=np.deg2rad(pose[:, 2] % 360.0),
                    reset=reset, life=np.cumsum(reset) - reset, cell64=cell64, T=T))
print('episodes', len(eps), 'grid feat dim', eps[0]['X'].shape[1], flush=True)

train_idx = [i for i in range(len(eps)) if i % 3 != 2]
held_idx = [i for i in range(len(eps)) if i % 3 == 2]


def masks(e, t1):
    d = np.hypot(*(e['pose'][:, :2] - e['pose'][t1, :2]).T)
    dh = np.abs(np.angle(np.exp(1j * (e['head'] - e['head'][t1]))))
    cheb = np.max(np.abs(e['cell64'] - e['cell64'][t1]), axis=1)
    gap = np.abs(np.arange(e['T']) - t1)
    same_life = e['life'] == e['life'][t1]
    pos = (cheb == 0) & (dh < np.deg2rad(45)) & (gap > 30) & same_life
    hard = (((cheb >= 1) & (cheb <= 2)) | ((d >= 200) & (d <= 350))) & (dh < np.deg2rad(90)) & same_life
    return pos, hard


def sample_triplet(idxs):
    for _ in range(60):
        ei = int(rng.choice(idxs)); e = eps[ei]
        t1 = int(rng.integers(e['T']))
        pos, hard = masks(e, t1)
        if pos.any() and hard.any():
            return ei, t1, int(rng.choice(np.where(pos)[0])), int(rng.choice(np.where(hard)[0]))
    return None


class GridEnc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = torch.nn.Linear(32, 16)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(16 * 48, 512), torch.nn.SiLU(),
                                       torch.nn.Linear(512, 128))

    def forward(self, x):  # x (B,1536) = (32ch,6,8) flattened channel-major
        B = x.shape[0]
        g = x.view(B, 32, 48).transpose(1, 2)          # (B,48,32) per-cell
        g = self.cell(g).reshape(B, -1)                # (B,768) layout preserved
        return F.normalize(self.mlp(g), dim=-1)


enc = GridEnc().to(dev)
opt = torch.optim.AdamW(enc.parameters(), lr=1e-3, weight_decay=1e-4)
BS, STEPS = 128, 600
t0 = time.time()
for step in range(STEPS):
    trips = [t for t in (sample_triplet(train_idx) for _ in range(BS)) if t is not None]
    if len(trips) < 32:
        continue
    A = torch.from_numpy(np.stack([eps[ei]['X'][t1] for ei, t1, _, _ in trips])).to(dev).float()
    P = torch.from_numpy(np.stack([eps[ei]['X'][t2] for ei, _, t2, _ in trips])).to(dev).float()
    H = torch.from_numpy(np.stack([eps[ei]['X'][t3] for ei, _, _, t3 in trips])).to(dev).float()
    za, zp, zh = enc(A), enc(P), enc(H)
    cand = torch.cat([zp, zh], dim=0)                       # (2B,128): pos first B, hard next B
    logits = za @ cand.T / 0.1
    labels = torch.arange(len(trips), device=dev)
    loss = F.cross_entropy(logits, labels)
    opt.zero_grad(); loss.backward(); opt.step()
    if (step + 1) % 200 == 0:
        print('train batch', step + 1, 'loss', round(float(loss.detach()), 4),
              'elapsed', round(time.time() - t0, 1), flush=True)

enc.eval()
for e in eps:
    with torch.no_grad():
        e['gdesc'] = enc(torch.from_numpy(np.asarray(e['X'], dtype=np.float32)).to(dev)).cpu().numpy()


def pair_scores(desc_key, idxs, n_per=3000):
    pos_s, neg_s = [], []
    tries = 0
    while len(pos_s) < n_per and tries < n_per * 20:
        tries += 1
        ei = int(rng.choice(idxs)); e = eps[ei]
        t1 = int(rng.integers(e['T']))
        pos, hard = masks(e, t1)
        if pos.any():
            t2 = int(rng.choice(np.where(pos)[0]))
            pos_s.append(float(e[desc_key][t1] @ e[desc_key][t2]))
        if hard.any():
            t3 = int(rng.choice(np.where(hard)[0]))
            neg_s.append(float(e[desc_key][t1] @ e[desc_key][t3]))
    return np.array(pos_s), np.array(neg_s)


def balacc_at(pos_s, neg_s):
    best_thr, best = 0.0, -1
    for thr in np.arange(-0.2, 0.98, 0.01):
        bal = 0.5 * ((pos_s >= thr).mean() + (neg_s < thr).mean())
        if bal > best:
            best, best_thr = float(bal), float(thr)
    return best_thr, best


def auc_of(pos_s, neg_s):
    y = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
    s = np.concatenate([pos_s, neg_s])
    return float(roc_auc_score(y, s))


results = {}
for name, key in [('grid', 'gdesc'), ('hs1', 'h')]:
    tr_pos, tr_neg = pair_scores(key, train_idx, 2000)
    thr_tr, bal_tr = balacc_at(tr_pos, tr_neg)
    he_pos, he_neg = pair_scores(key, held_idx, 3000)
    bal_he_at_thr = 0.5 * ((he_pos >= thr_tr).mean() + (he_neg < thr_tr).mean())
    thr_he, bal_he_best = balacc_at(he_pos, he_neg)
    # retrieval precision on held-out: NN among steps >200 earlier (same episode, any life)
    hits64 = hits128 = tot = 0
    for ei in held_idx:
        e = eps[ei]
        D = e[key]
        cell128 = np.floor(e['pose'][:, :2] / 128.0).astype(np.int64)
        for t in range(200, e['T'], 8):
            pool = np.arange(0, t - 200, 2)
            if len(pool) == 0:
                continue
            sims = D[pool] @ D[t]
            nn = int(pool[int(np.argmax(sims))])
            tot += 1
            hits64 += int(np.hypot(*(e['pose'][nn, :2] - e['pose'][t, :2])) < 64 + 32)  # within ~1 cell tolerance diagonal
            hits64 += 0  # placeholder kept explicit below via exact<64 recompute
            hits128 += int(np.array_equal(cell128[nn], cell128[t]))
    # exact <64 recompute (vectorized per episode is fine to redo cheaply)
    hits64_exact = 0
    for ei in held_idx:
        e = eps[ei]; D = e[key]
        for t in range(200, e['T'], 8):
            pool = np.arange(0, t - 200, 2)
            if len(pool) == 0:
                continue
            nn = int(pool[int(np.argmax(D[pool] @ D[t]))])
            hits64_exact += int(np.hypot(*(e['pose'][nn, :2] - e['pose'][t, :2])) < 64)
    results[name] = dict(thr_train=thr_tr, balacc_train=bal_tr,
                         balacc_held_at_train_thr=float(bal_he_at_thr),
                         balacc_held_best=float(bal_he_best), thr_held=thr_he,
                         auc_held=auc_of(he_pos, he_neg),
                         retrieval_tot=tot, retrieval_same128_rate=hits128 / max(tot, 1),
                         retrieval_within64_rate=hits64_exact / max(tot, 1),
                         _thr_for_clustering=thr_tr)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[name].items()}, flush=True)


def cluster_eval(desc_key, thr):
    purity_num = purity_den = 0
    edge_tot = edge_ok = 0
    n_clusters_all = []
    for ei in held_idx:
        e = eps[ei]; D = e[desc_key]
        cents = []
        assign = np.full(e['T'], -1, dtype=np.int64)
        for t in range(e['T']):
            z = D[t]
            if cents:
                C = np.stack(cents)
                sims = C @ z
                j = int(np.argmax(sims))
                if sims[j] >= thr:
                    assign[t] = j
                    cents[j] = cents[j] * 0.98 + z * 0.02
                    cents[j] /= max(np.linalg.norm(cents[j]), 1e-9)
                    continue
            if len(cents) < 1024:
                cents.append(z.copy())
                assign[t] = len(cents) - 1
            else:
                assign[t] = j
        n_clusters_all.append(len(cents))
        cell128 = np.floor(e['pose'][:, :2] / 128.0).astype(np.int64)
        maj = {}
        for j in range(len(cents)):
            m = assign == j
            if m.sum() == 0:
                continue
            cells, counts = np.unique(cell128[m], axis=0, return_counts=True)
            k = int(np.argmax(counts))
            maj[j] = tuple(cells[k])
            purity_num += int(counts[k]); purity_den += int(m.sum())
        # smoothed assignment (trailing mode window 5) -> transitions -> edge validity
        sm = assign.copy()
        for t in range(4, e['T']):
            w = assign[t - 4:t + 1]
            sm[t] = int(np.bincount(w[w >= 0]).argmax()) if (w >= 0).any() else -1
        stats = {}
        last_j = -1
        for t in range(e['T']):
            j = int(sm[t])
            if j >= 0 and last_j >= 0 and j != last_j:
                key = (last_j, j)
                tgt = maj.get(j)
                if tgt is not None:
                    ac = tuple(cell128[t])
                    ok = int(max(abs(ac[0] - tgt[0]), abs(ac[1] - tgt[1])) <= 1)
                    a_, b_ = stats.get(key, (0, 0))
                    stats[key] = (a_ + 1, b_ + ok)
            if j >= 0:
                last_j = j
        for a_, b_ in stats.values():
            if a_ >= 3:
                edge_tot += a_; edge_ok += b_
    return dict(purity128=purity_num / max(purity_den, 1),
                edge_validity=edge_ok / max(edge_tot, 1), n_edge_trav_ge3=edge_tot,
                median_clusters=float(np.median(n_clusters_all)))


for name, key in [('grid', 'gdesc'), ('hs1', 'h')]:
    ce = cluster_eval(key, results[name]['_thr_for_clustering'])
    results[name].update(ce)
    print('cluster', name, ce, flush=True)

primary = results['grid']
report = dict(descriptor='grid per-cell 32->16 flatten768 -> MLP128 (no spatial pool); baseline frozen h_s1',
              results=results,
              pass_bars=dict(balacc_held_at_train_thr_ge75=bool(primary['balacc_held_at_train_thr'] >= 0.75),
                             purity128_ge80=bool(primary['purity128'] >= 0.80),
                             edge_validity_ge70=bool(primary['edge_validity'] >= 0.70)))
print(json.dumps(report, indent=1, default=float), flush=True)
json.dump(report, open('reports/dm/diag_fineplace_falsifier.json', 'w'), indent=2, default=float)
print('saved reports/dm/diag_fineplace_falsifier.json', flush=True)
