"""Tier-1 arxiv-scan falsifier: frozen DINOv2 place descriptors vs preregistered bars.

Descriptor = AnyLoc-style GeM pooling over DINOv2 ViT-B/14 patch tokens (primary),
CLS token (secondary/exploratory). Same protocol as diag_fineplace2: positives =
same 64u cell (gap>30, same life, ANY heading), hard negatives = adjacent 64u cells
(Chebyshev 1-2) or 200-350u ring. Held fold ep%3==2. Bars (primary descriptor):
balacc>=0.75 held-out @train-threshold, purity128>=0.80, edge validity>=0.70.
Pass => place info exists in pixels, S1 substrate is the bottleneck (future sensor
program). Fail => question closed at sensor level. Offline only, no live screens.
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

rng = np.random.default_rng(0)
torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA = 'data/dm/dagger_v1'

model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', verbose=False).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def dino_embed(frames_u8):
    """frames (B,240,320) uint8 gray -> (gem_desc, cls) L2-normalized numpy."""
    x = torch.from_numpy(np.asarray(frames_u8)).to(dev).float() / 255.0
    x = x.unsqueeze(1).repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    x = (x - MEAN) / STD
    with torch.no_grad():
        out = model.forward_features(x)
    cls = out['x_norm_clstoken']
    patch = out['x_norm_patchtokens']                       # (B,256,768) for 224/14=16
    gem = patch.clamp_min(1e-6).pow(3).mean(dim=1).pow(1.0 / 3.0)
    gem = F.normalize(gem, dim=-1)
    cls = F.normalize(cls, dim=-1)
    return gem.cpu().numpy().astype(np.float32), cls.cpu().numpy().astype(np.float32)


eps = []
t0 = time.time()
npz_files = sorted(glob.glob(os.path.join(DATA, 'ep_*.npz')))
for fi, p in enumerate(npz_files):
    fr = np.load(p.replace('.npz', '.frames.npy'))
    with np.load(p) as z:
        pose = np.asarray(z['pose'], dtype=np.float64)
        reset = np.asarray(z['first'], dtype=bool)
    T = len(pose)
    from doomagent.dm.corticalloop_s3 import load_cached_episode
    ep = load_cached_episode({'npz': p, 'cache': os.path.join('data/dm_cache_cl_fp16/dagger_v1', os.path.basename(p)),
                              'dir': 'dagger_v1', 'weight': 1.0})
    reset = np.asarray(ep['respawn'], dtype=bool) | np.asarray(ep['match_first'], dtype=bool)
    gems, clss = [], []
    for s in range(0, T, 128):
        g, c = dino_embed(np.asarray(fr[s:s + 128]))
        gems.append(g); clss.append(c)
    cell64 = np.floor(pose[:, :2] / 64.0).astype(np.int64)
    eps.append(dict(gem=np.concatenate(gems), cls=np.concatenate(clss), pose=pose,
                    head=np.deg2rad(pose[:, 2] % 360.0), reset=reset,
                    life=np.cumsum(reset) - reset, cell64=cell64, T=T))
    if (fi + 1) % 10 == 0:
        print('embedded', fi + 1, 'eps elapsed', round(time.time() - t0, 1), flush=True)
print('embeddings done', round(time.time() - t0, 1), 's', flush=True)

train_idx = [i for i in range(len(eps)) if i % 3 != 2]
held_idx = [i for i in range(len(eps)) if i % 3 == 2]


def masks(e, t1):
    d = np.hypot(*(e['pose'][:, :2] - e['pose'][t1, :2]).T)
    cheb = np.max(np.abs(e['cell64'] - e['cell64'][t1]), axis=1)
    gap = np.abs(np.arange(e['T']) - t1)
    same_life = e['life'] == e['life'][t1]
    pos = (cheb == 0) & (gap > 30) & same_life
    hard = (((cheb >= 1) & (cheb <= 2)) | ((d >= 200) & (d <= 350))) & same_life
    return pos, hard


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
        sm = assign.copy()
        for t in range(4, e['T']):
            w = assign[t - 4:t + 1]
            sm[t] = int(np.bincount(w[w >= 0]).argmax()) if (w >= 0).any() else -1
        stats = {}
        last_j = -1
        for t in range(e['T']):
            j = int(sm[t])
            if j >= 0 and last_j >= 0 and j != last_j:
                tgt = maj.get(j)
                if tgt is not None:
                    ac = tuple(cell128[t])
                    ok = int(max(abs(ac[0] - tgt[0]), abs(ac[1] - tgt[1])) <= 1)
                    a_, b_ = stats.get((last_j, j), (0, 0))
                    stats[(last_j, j)] = (a_ + 1, b_ + ok)
            if j >= 0:
                last_j = j
        for a_, b_ in stats.values():
            if a_ >= 3:
                edge_tot += a_; edge_ok += b_
    return dict(purity128=purity_num / max(purity_den, 1),
                edge_validity=edge_ok / max(edge_tot, 1), n_edge_trav_ge3=edge_tot,
                median_clusters=float(np.median(n_clusters_all)))


results = {}
for name, key in [('gem', 'gem'), ('cls', 'cls')]:
    tr_pos, tr_neg = pair_scores(key, train_idx, 2000)
    thr_tr, bal_tr = balacc_at(tr_pos, tr_neg)
    he_pos, he_neg = pair_scores(key, held_idx, 3000)
    bal_he_at_thr = 0.5 * ((he_pos >= thr_tr).mean() + (he_neg < thr_tr).mean())
    thr_he, bal_he_best = balacc_at(he_pos, he_neg)
    hits64 = hits128 = tot = 0
    for ei in held_idx:
        e = eps[ei]; D = e[key]
        cell128 = np.floor(e['pose'][:, :2] / 128.0).astype(np.int64)
        for t in range(200, e['T'], 8):
            pool = np.arange(0, t - 200, 2)
            if len(pool) == 0:
                continue
            nn = int(pool[int(np.argmax(D[pool] @ D[t]))])
            tot += 1
            hits64 += int(np.hypot(*(e['pose'][nn, :2] - e['pose'][t, :2])) < 64)
            hits128 += int(np.array_equal(cell128[nn], cell128[t]))
    y = np.concatenate([np.ones(len(he_pos)), np.zeros(len(he_neg))])
    s = np.concatenate([he_pos, he_neg])
    results[name] = dict(thr_train=thr_tr, balacc_train=bal_tr,
                         balacc_held_at_train_thr=float(bal_he_at_thr),
                         balacc_held_best=float(bal_he_best), thr_held=thr_he,
                         auc_held=float(roc_auc_score(y, s)),
                         retrieval_tot=tot, retrieval_same128_rate=hits128 / max(tot, 1),
                         retrieval_within64_rate=hits64 / max(tot, 1),
                         _thr_for_clustering=thr_tr)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[name].items()}, flush=True)

for name, key in [('gem', 'gem'), ('cls', 'cls')]:
    ce = cluster_eval(key, results[name]['_thr_for_clustering'])
    results[name].update(ce)
    print('cluster', name, ce, flush=True)

primary = results['gem']
report = dict(descriptor='frozen DINOv2 ViT-B/14 via torch.hub; primary=GeM(p=3) patch tokens (AnyLoc-style), secondary=CLS',
              note='Tier-1 arxiv scan falsifier; bars unchanged; offline only',
              results=results,
              pass_bars=dict(balacc_held_at_train_thr_ge75=bool(primary['balacc_held_at_train_thr'] >= 0.75),
                             purity128_ge80=bool(primary['purity128'] >= 0.80),
                             edge_validity_ge70=bool(primary['edge_validity'] >= 0.70)))
print(json.dumps(report, indent=1, default=float), flush=True)
json.dump(report, open('reports/dm/diag_dino_falsifier.json', 'w'), indent=2, default=float)
print('saved reports/dm/diag_dino_falsifier.json', flush=True)
