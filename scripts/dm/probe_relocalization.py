"""Place-recognition probe: can Z0/h_s1 features recognize a revisited place after >200 steps?

Same-life pairs from dagger cache (student rollouts):
  positives: pose distance <32u and time gap >200 steps (split by heading diff <45deg vs >=45deg)
  negatives: pose distance >256u and time gap >200 steps (matched gap sampling)
Metrics: AUC of feature distance (z48 mean, z48 mean+max, h_s1) per strata;
retrieval Recall@1/@5: for anchors with >=1 true revisit, rank of best true match
among >200-step same-life candidates by distance.
"""
import glob
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

CACHE = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1'
DATA = 'data/dm/dagger_v1'
GAP = 200
POS_DIST = 32.0
NEG_DIST = 256.0
rng = np.random.default_rng(0)


def feats(z0, h):
    zmean = z0.astype(np.float32).mean(axis=1).reshape(len(z0), -1)
    zmax = z0.astype(np.float32).max(axis=1).reshape(len(z0), -1)
    return {'z48': zmean, 'z48max': np.concatenate([zmean, zmax], 1), 'h': h.astype(np.float32)}


def main():
    F = {'z48': [], 'z48max': [], 'h': []}
    pairs = []  # (is_pos, heading_aligned)
    recall = {k: [] for k in F}  # per anchor: (rank_of_first_true, n_candidates) -> aggregated later
    recall_hits = {k: [0, 0, 0] for k in F}  # hits@1, hits@5, anchors
    for cp in sorted(glob.glob(os.path.join(CACHE, 'ep_*.npz'))):
        with np.load(cp) as c:
            z0 = np.asarray(c['z0'])
            h = np.asarray(c['h_s1'])
        z = np.load(os.path.join(DATA, os.path.basename(cp)))
        pose = np.asarray(z['pose'], dtype=np.float64)
        first = np.asarray(z['first'], dtype=bool)
        fdict = feats(z0, h)
        T = len(pose)
        life = np.cumsum(first) - first  # segment id per step (first at t starts new life at t)
        # precompute normalized features per type for cosine-ish euclidean on standardized dims
        norm = {}
        for k, X in fdict.items():
            mu, sd = X.mean(0), X.std(0).clip(min=1e-6)
            norm[k] = (X - mu) / sd
        anchors = np.arange(0, T - GAP, 7)
        for i in anchors:
            js = np.arange(i + GAP, T)
            js = js[life[js] == life[i]]
            if len(js) < 5:
                continue
            dpose = np.hypot(*(pose[js, :2] - pose[i, :2]).T)
            dhead = np.abs(np.angle(np.exp(1j * np.deg2rad(pose[js, 2] - pose[i, 2]))))
            pos_mask = dpose < POS_DIST
            neg_mask = dpose > NEG_DIST
            if pos_mask.any():
                # retrieval: rank candidates by distance per feature type
                cand = js[::max(1, len(js) // 200)][:200]
                dcand = np.hypot(*(pose[cand, :2] - pose[i, :2]).T)
                true_in_cand = dcand < POS_DIST
                if true_in_cand.any():
                    for k in F:
                        dists = np.linalg.norm(norm[k][cand] - norm[k][i], axis=1)
                        order = np.argsort(dists)
                        rank = int(np.where(true_in_cand[order])[0][0]) + 1
                        recall_hits[k][2] += 1
                        recall_hits[k][0] += int(rank == 1)
                        recall_hits[k][1] += int(rank <= 5)
                chosen_pos = js[pos_mask]
                pick = rng.choice(chosen_pos, size=min(2, len(chosen_pos)), replace=False)
                for j in pick:
                    aligned = bool(dhead[list(js).index(j)] < np.deg2rad(45.0)) if False else bool(
                        abs(np.angle(np.exp(1j * np.deg2rad(pose[j, 2] - pose[i, 2])))) < np.deg2rad(45.0))
                    pairs.append((1, aligned))
                    for k in F:
                        F[k].append((float(np.linalg.norm(norm[k][j] - norm[k][i])), len(pairs) - 1))
            if neg_mask.any():
                chosen_neg = js[neg_mask]
                pick = rng.choice(chosen_neg, size=min(2, len(chosen_neg)), replace=False)
                for j in pick:
                    aligned = bool(abs(np.angle(np.exp(1j * np.deg2rad(pose[j, 2] - pose[i, 2])))) < np.deg2rad(45.0))
                    pairs.append((0, aligned))
                    for k in F:
                        F[k].append((float(np.linalg.norm(norm[k][j] - norm[k][i])), len(pairs) - 1))
    labels = np.array([p[0] for p in pairs])
    aligned_arr = np.array([p[1] for p in pairs])
    out = dict(n_pairs=int(len(pairs)), n_pos=int(labels.sum()),
               heading_aligned_frac=round(float(aligned_arr.mean()), 3) if len(aligned_arr) else None)
    for k in F:
        d = np.zeros(len(pairs))
        for dist, pid in F[k]:
            d[pid] = dist
        out[f'auc_{k}'] = round(float(roc_auc_score(labels, -d)), 4) if len(np.unique(labels)) > 1 else None
        m = aligned_arr
        out[f'auc_{k}_aligned'] = round(float(roc_auc_score(labels[m], -d[m])), 4) if len(np.unique(labels[m])) > 1 else None
        h1, h5, na = recall_hits[k]
        out[f'recall_{k}'] = dict(anchors=int(na), r1=round(h1 / max(na, 1), 4), r5=round(h5 / max(na, 1), 4))
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs('reports/dm', exist_ok=True)
    json.dump(out, open('reports/dm/probe_relocalization.json', 'w'), indent=2)
    print('saved reports/dm/probe_relocalization.json', flush=True)


if __name__ == '__main__':
    main()
