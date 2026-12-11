"""BG-MAP falsifier v2: sticky node builder on frozen h_s1 descriptors (probe-proven features).

No descriptor training, no roll search (h_s1 is not rollable; heading comes from exact
action integration, verified per-step). Metrics: F0 nodes@300, F1 purity (coarse+fine),
F2 edge validity, F3 retrieval node-match (<300u/<64u), F6-lite retrieval direction,
F8-lite donor-shuffle ablation. Patch/VI stages only if these pass.
"""
import os

import glob
import json

import numpy as np

from doomagent.dm.actions import TURN_DEG
from doomagent.dm.corticalloop_s3 import load_cached_episode

rng = np.random.default_rng(0)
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
        executed = np.asarray(z['executed'], dtype=np.int64)
    h = np.asarray(ep['h_s1'], dtype=np.float32)
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)
    reset = np.asarray(ep['respawn'], dtype=bool) | np.asarray(ep['match_first'], dtype=bool)
    eps.append(dict(desc=h, pose=pose, head=np.deg2rad(pose[:, 2] % 360.0), executed=executed,
                    reset=reset, life=np.cumsum(reset) - reset, T=len(pose)))

# heading per-step exactness (action-integrated yaw)
dyaw_all, cmd_all = [], []
for e in eps:
    yaw = e['head']
    dyaw = np.angle(np.exp(1j * (yaw[1:] - yaw[:-1])))
    cmd = np.deg2rad(np.asarray([TURN_DEG[t] for t in e['executed'][:-1, 1]], dtype=np.float64))
    m = ~e['reset'][1:]
    dyaw_all.append(dyaw[m]); cmd_all.append(cmd[m])
dyaw_all = np.concatenate(dyaw_all); cmd_all = np.concatenate(cmd_all)
perr = np.abs(np.angle(np.exp(1j * (dyaw_all - cmd_all))))
heading_check = dict(per_step_median_abs_err_deg=float(np.rad2deg(np.median(perr))),
                     frac_steps_below_1deg=float((perr < np.deg2rad(1)).mean()))
print('heading per-step:', heading_check, flush=True)

# calibration on h_s1 cosines
def sample_pos():
    for _ in range(50):
        ei = int(rng.integers(len(eps))); e = eps[ei]
        t1 = int(rng.integers(e['T']))
        d = np.hypot(*(e['pose'][:, :2] - e['pose'][t1, :2]).T)
        dh = np.abs(np.angle(np.exp(1j * (e['head'] - e['head'][t1]))))
        cand = np.where((d < 200) & (dh < np.deg2rad(30)) & (np.abs(np.arange(e['T']) - t1) > 100)
                        & (e['life'] == e['life'][t1]))[0]
        if len(cand):
            return ei, t1, int(rng.choice(cand))
    return None


pos_cos, neg_cos = [], []
for _ in range(3000):
    p = sample_pos()
    if p:
        ei, t1, t2 = p
        pos_cos.append(float(eps[ei]['desc'][t1] @ eps[ei]['desc'][t2]))
for _ in range(3000):
    ei = int(rng.integers(len(eps))); e = eps[ei]
    t1, t2 = rng.integers(e['T'], size=2)
    if np.hypot(*(e['pose'][t1, :2] - e['pose'][t2, :2])) > 500:
        neg_cos.append(float(e['desc'][t1] @ e['desc'][t2]))
pos_cos = np.array(pos_cos); neg_cos = np.array(neg_cos)
best_thr, best_bal = 0.5, -1
for thr in np.arange(-0.2, 0.98, 0.01):
    bal = 0.5 * ((pos_cos >= thr).mean() + (neg_cos < thr).mean())
    if bal > best_bal:
        best_bal, best_thr = float(bal), float(thr)
THR_MATCH, THR_ALLOC = best_thr, max(best_thr - 0.15, -0.2)
print('calibration thr_match', round(THR_MATCH, 3), 'bal_acc', round(best_bal, 3),
      'pos_p10', round(float(np.quantile(pos_cos, 0.1)), 3),
      'neg_p99', round(float(np.quantile(neg_cos, 0.99)), 3), flush=True)

MAXN = 64
DIM = eps[0]['desc'].shape[1]

def build_episode(e):
    D = np.zeros((MAXN, DIM), dtype=np.float32)
    nnodes = 0
    visits = np.zeros(MAXN); last = np.full(MAXN, -10**9)
    assign = np.full(e['T'], -1, dtype=np.int64)
    cur = -1; challenger = -1; streak = 0; low_streak = 0; last_alloc = -100
    switches = []
    for t in range(e['T']):
        z = e['desc'][t]
        if nnodes:
            sims = D[:nnodes] @ z
            top1 = int(np.argmax(sims))
        else:
            sims = None; top1 = -1
        if cur < 0:
            if nnodes and sims[top1] >= THR_MATCH:
                cur = top1
            elif t - last_alloc >= 5:
                cur = nnodes; D[cur] = z; nnodes += 1; last_alloc = t
        else:
            sim_cur = float(sims[cur])
            if top1 != cur and sims[top1] > sim_cur + 0.08:
                if challenger == top1:
                    streak += 1
                else:
                    challenger = top1; streak = 1
                if streak >= 3:
                    switches.append((t, cur, top1))
                    cur = top1; challenger = -1; streak = 0; low_streak = 0
            else:
                challenger = -1; streak = 0
            if sim_cur < THR_ALLOC:
                low_streak += 1
            else:
                low_streak = 0
            if low_streak >= 5 and t - last_alloc >= 5:
                if nnodes < MAXN:
                    new = nnodes; nnodes += 1
                else:
                    util = np.sqrt(visits) * (t - last)
                    new = int(np.argmin(util))
                D[new] = z; visits[new] = 1; last[new] = t
                switches.append((t, cur, new)); cur = new; last_alloc = t; low_streak = 0
        if cur >= 0:
            visits[cur] += 1; last[cur] = t
            assign[t] = cur
    return assign, nnodes, switches


for e in eps:
    e['assign'], e['nnodes'], e['switches'] = build_episode(e)

n300 = [len(set(e['assign'][:300].tolist()) - {-1}) for e in eps]
F0 = dict(median_nodes_at_300=float(np.median(n300)), p10=float(np.quantile(n300, 0.1)), p90=float(np.quantile(n300, 0.9)))

node_meds, fine_num, fine_den = [], 0, 0
for e in eps:
    for j in range(e['nnodes']):
        m = e['assign'] == j
        if m.sum() >= 5:
            pts = e['pose'][m, :2]
            cen = pts.mean(0)
            d = np.hypot(*(pts - cen).T)
            node_meds.append(float(np.median(d)))
            fine_num += int((d < 64).sum()); fine_den += int(m.sum())
node_meds = np.array(node_meds) if node_meds else np.array([np.nan])
F1 = dict(n_nodes_ge5=int(len(node_meds)), median_spread_u=float(np.median(node_meds)),
          frac_nodes_le350=float((node_meds <= 350).mean()),
          frac_assign_within64u=fine_num / max(fine_den, 1))

edge_stats = {}
for e in eps:
    cents = {j: e['pose'][e['assign'] == j, :2].mean(0) for j in range(e['nnodes']) if (e['assign'] == j).any()}
    for (t, frm, to) in e['switches']:
        win = e['executed'][max(0, t - 12):t, 0]
        if len(win) == 0 or to not in cents:
            continue
        mode = int(np.bincount(win, minlength=9).argmax())
        d = float(np.hypot(*(e['pose'][t, :2] - cents[to])))
        a_, b_ = edge_stats.get((frm, to, mode), (0, 0))
        edge_stats[(frm, to, mode)] = (a_ + 1, b_ + int(d <= 350))
edge_tot = sum(a_ for a_, _ in edge_stats.values() if a_ >= 3)
edge_ok = sum(b_ for a_, b_ in edge_stats.values() if a_ >= 3)
F2 = dict(validity_weighted=edge_ok / max(edge_tot, 1), n_edge_traversals_ge3=edge_tot)

def retrieval_eval(radius):
    ok = tot = 0
    for e in eps:
        T = e['T']
        for t in range(200, T, 8):
            cand = np.where((np.hypot(*(e['pose'][:, :2] - e['pose'][t, :2]).T) < radius)
                            & (np.arange(T) < t - 200) & (e['life'] == e['life'][t])
                            & (np.abs(np.angle(np.exp(1j * (e['head'] - e['head'][t])))) < np.deg2rad(45)))[0]
            if len(cand):
                tot += 1
                ok += int(e['assign'][t] == e['assign'][int(cand[-1])])
    return ok / max(tot, 1), tot


r300, n300r = retrieval_eval(300)
r64, n64r = retrieval_eval(64)
F3 = dict(retrieval_node_match_300u=r300, n_300u=n300r, retrieval_node_match_64u=r64, n_64u=n64r)

def sector_of(dxy, heading):
    ang = np.angle(np.exp(1j * (np.arctan2(dxy[1], dxy[0]) - heading)))
    return int(((ang + np.pi) / (np.pi / 4)) % 8)

def direction_eval(donor_perm=None):
    ok = tot = 0
    sectors_now = []
    for ei, e in enumerate(eps):
        asg = e['assign']
        T = e['T']
        for t in range(205, T - 5, 4):
            j = int(asg[t])
            if j < 0:
                continue
            src = j if donor_perm is None else int(donor_perm[ei][j])
            past = np.where((asg == src) & (np.arange(T) < t - 200) & (e['life'] == e['life'][t])
                            & (np.abs(np.angle(np.exp(1j * (e['head'] - e['head'][t])))) < np.deg2rad(45)))[0]
            if len(past) == 0:
                continue
            tp = int(past[-1])
            d_mem = sector_of(e['pose'][min(tp + 5, T - 1), :2] - e['pose'][max(tp - 5, 0), :2], e['head'][tp])
            d_now = sector_of(e['pose'][t + 5, :2] - e['pose'][t - 5, :2], e['head'][t])
            sectors_now.append(d_now)
            tot += 1; ok += int(d_mem == d_now)
    maj = float(np.bincount(sectors_now, minlength=8).max() / max(len(sectors_now), 1)) if sectors_now else None
    return ok / max(tot, 1), tot, maj


f6_acc, f6_n, f6_maj = direction_eval()
perms = [np.random.default_rng(1).permutation(max(e['nnodes'], 1)) for e in eps]
f8_acc, _n, _m = direction_eval(perms)
F6 = dict(retrieval_direction_acc=f6_acc, n=f6_n, majority_baseline=f6_maj, donor_shuffled_acc=f8_acc)

report = dict(descriptor='frozen h_s1 L2 (384d), no training',
              thresholds=dict(thr_match=THR_MATCH, thr_alloc=THR_ALLOC, calib_bal_acc=best_bal),
              heading_action_integration=heading_check,
              F0=F0, F1=F1, F2=F2, F3=F3, F6=F6,
              pass_bars=dict(F0_8_48=bool(8 <= F0['median_nodes_at_300'] <= 48),
                             F1_coarse=bool(F1['median_spread_u'] <= 250 and F1['frac_nodes_le350'] >= 0.8),
                             F2_ge85=bool(F2['validity_weighted'] >= 0.85),
                             F6_ge60_and_plus15=bool(f6_acc >= 0.60 and f6_maj is not None and f6_acc >= f6_maj + 0.15)))
print(json.dumps(report, indent=1), flush=True)
json.dump(report, open('reports/dm/diag_bgmap_falsifier2.json', 'w'), indent=2)
print('saved reports/dm/diag_bgmap_falsifier2.json', flush=True)
