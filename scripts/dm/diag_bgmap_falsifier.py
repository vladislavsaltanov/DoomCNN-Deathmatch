"""BG-MAP corrected offline falsifiers (no loop integration).

Pipeline: colpool features from cache -> contrastive descriptor (Stage-0 style) ->
sticky node assignment builder (corrected conf/stickiness) -> F0/F1/F2/F3/F3b/F6-lite/F8-lite.
Patch decoder / VI / FiLM overlay are NOT evaluated here (queued only if these pass).
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.actions import TURN_DEG
from doomagent.dm.corticalloop_s3 import load_cached_episode

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='reports/dm/diag_bgmap_falsifier.json')
ap.add_argument('--pairs', type=int, default=800)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
rng = np.random.default_rng(a.seed)

DATA = 'data/dm/dagger_v1'
CACHE = 'data/dm_cache_cl_fp16/dagger_v1'
items = []
for p in sorted(glob.glob(os.path.join(DATA, 'ep_*.npz'))):
    items.append({'npz': p, 'cache': os.path.join(CACHE, os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})
print('episodes', len(items), flush=True)

# ---------- load per-episode arrays + colpool features ----------
eps = []
for it in items:
    ep = load_cached_episode(it)
    with np.load(it['npz']) as z:
        pose = np.asarray(z['pose'], dtype=np.float64)
        executed = np.asarray(z['executed'], dtype=np.int64)
    T = len(pose)
    z0 = torch.from_numpy(np.asarray(ep['z0'], dtype=np.float32)).to(dev)
    m0 = torch.from_numpy(np.asarray(ep['m0'], dtype=np.float32)).to(dev)
    with torch.no_grad():
        zc = z0.mean(dim=1).reshape(T, -1)   # (T, 96*8) colpool over rows -> (96,8) flatten
        mc = m0.mean(dim=1).reshape(T, -1)   # (T, 32*8)
    pa = np.asarray(ep['prev_action'], dtype=np.int64)
    oh = np.zeros((T, 24), dtype=np.float32)
    oh[np.arange(T), pa[:, 0].clip(0, 8)] = 1.0
    oh[np.arange(T), 9 + pa[:, 1].clip(0, 14)] = 1.0
    X = torch.cat([zc.cpu(), mc.cpu(), torch.from_numpy(oh)], dim=1)
    reset = np.asarray(ep['respawn'], dtype=bool) | np.asarray(ep['match_first'], dtype=bool)
    life = np.cumsum(reset) - reset
    eps.append(dict(X=X, pose=pose, head=np.deg2rad(pose[:, 2] % 360.0), executed=executed,
                    reset=reset, life=life, T=T, z0=z0.cpu(), m0=m0.cpu()))
print('features loaded', flush=True)

# ---------- heading integration exactness (executed turns vs true yaw) ----------
yaw_errs = []
for e in eps:
    th = np.deg2rad(np.asarray([TURN_DEG[t] for t in e['executed'][:, 1]], dtype=np.float64))
    csum = np.concatenate([[0.0], np.cumsum(th[:-1])]) if e['T'] > 1 else np.zeros(e['T'])
    # yaw at step t = yaw0_of_life + sum of turns of steps < t within life
    err = np.angle(np.exp(1j * ((e['head'] - e['head'][0]) - (csum - np.maximum.accumulate(
        np.where(e['reset'], csum, -1e18))))))
    # simpler per-life: recompute segments
    starts = np.where(e['reset'])[0]
    bounds = list(starts) + [e['T']]
    for i in range(len(bounds) - 1):
        s0, s1 = bounds[i], bounds[i + 1]
        if s1 - s0 < 2:
            continue
        rel_true = np.angle(np.exp(1j * (e['head'][s0:s1] - e['head'][s0])))
        rel_int = np.concatenate([[0.0], np.cumsum(th[s0:s1 - 1])])
        yaw_errs.append(np.abs(np.angle(np.exp(1j * (rel_true - rel_int))))[-1])
yaw_errs = np.array(yaw_errs)
heading_check = dict(n_lives=int(len(yaw_errs)),
                     end_of_life_abs_err_deg_med=float(np.rad2deg(np.median(yaw_errs))),
                     end_of_life_abs_err_deg_p90=float(np.rad2deg(np.quantile(yaw_errs, 0.9))))
print('heading action-integration:', heading_check, flush=True)

# ---------- contrastive descriptor training ----------
ENC = torch.nn.Sequential(torch.nn.Linear(eps[0]['X'].shape[1], 256), torch.nn.SiLU(),
                          torch.nn.Linear(256, 128)).to(dev)


def embed(Xt):
    h = ENC(Xt.to(dev).float())
    return F.normalize(h, dim=-1)


def sample_pair():
    for _ in range(50):
        ei = int(rng.integers(len(eps)))
        e = eps[ei]
        t1 = int(rng.integers(e['T']))
        d = np.hypot(*(e['pose'][:, :2] - e['pose'][t1, :2]).T)
        dh = np.abs(np.angle(np.exp(1j * (e['head'] - e['head'][t1]))))
        cand = np.where((d < 200) & (dh < np.deg2rad(30)) & (np.abs(np.arange(e['T']) - t1) > 100)
                        & (e['life'] == e['life'][t1]))[0]
        if len(cand):
            return ei, t1, int(rng.choice(cand))
    return None


opt = torch.optim.AdamW(ENC.parameters(), lr=1e-3, weight_decay=1e-4)
BS = 256
t0 = time.time()
for step in range(a.pairs):
    pairs = [p for p in (sample_pair() for _ in range(BS)) if p is not None]
    if len(pairs) < 32:
        continue
    A = torch.stack([eps[ei]['X'][t1] for ei, t1, _ in pairs]).to(dev)
    P = torch.stack([eps[ei]['X'][t2] for ei, _, t2 in pairs]).to(dev)
    za, zp = embed(A), embed(P)
    logits = za @ zp.T / 0.1
    labels = torch.arange(len(pairs), device=dev)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    opt.zero_grad(); loss.backward(); opt.step()
    if (step + 1) % 200 == 0:
        print('pair-batch', step + 1, 'loss', round(float(loss), 4), 'elapsed', round(time.time() - t0, 1), flush=True)

ENC.eval()
for e in eps:
    with torch.no_grad():
        e['desc'] = embed(e['X']).cpu().numpy().astype(np.float32)

# calibration: cos distributions pos vs neg -> match threshold (best balanced acc)
pos_cos, neg_cos = [], []
for _ in range(3000):
    p = sample_pair()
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
for thr in np.arange(0.0, 0.95, 0.01):
    bal = 0.5 * ((pos_cos >= thr).mean() + (neg_cos < thr).mean())
    if bal > best_bal:
        best_bal, best_thr = float(bal), float(thr)
THR_MATCH = best_thr
THR_ALLOC = max(THR_MATCH - 0.15, 0.0)
print('calibration thr_match', round(THR_MATCH, 3), 'thr_alloc', round(THR_ALLOC, 3),
      'pos_cos_p10', round(float(np.quantile(pos_cos, 0.1)), 3),
      'neg_cos_p99', round(float(np.quantile(neg_cos, 0.99)), 3), flush=True)

# ---------- heading search accuracy on revisit pairs (F3b-lite) ----------
def rolled_desc(z0_t, m0_t, shift_cells):
    # z0_t/m0_t: (96,6,8)/(32,6,8) single step -> descriptor of horizontally shifted view
    outs = []
    B = z0_t.shape[0]
    theta = torch.eye(2, 3, device=dev).repeat(B, 1, 1)
    theta[:, 0, 2] = 2.0 * shift_cells / 8.0
    grid = F.affine_grid(theta, size=(B, z0_t.shape[1], 6, 8), align_corners=False)
    zr = F.grid_sample(z0_t.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    mr = F.grid_sample(m0_t.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    zc = zr.mean(dim=1).reshape(B, -1)
    mc = mr.mean(dim=1).reshape(B, -1)
    return zc, mc


search_events = []
for ei, e in enumerate(eps):
    if len(search_events) >= 1500:
        break
    for t in range(200, e['T'], 37):
        cand = np.where((np.hypot(*(e['pose'][:, :2] - e['pose'][t, :2]).T) < 300)
                        & (np.arange(e['T']) < t - 200) & (e['life'] == e['life'][t]))[0]
        if len(cand):
            search_events.append((ei, t, int(cand[-1])))
            if len(search_events) >= 1500:
                break
shifts_deg = np.arange(-45, 46, 5)
errs_plus, errs_minus = [], []
with torch.no_grad():
    for k in range(0, len(search_events), 64):
        batch = search_events[k:k + 64]
        z0s = torch.stack([eps[ei]['z0'][t] for ei, t, _ in batch]).to(dev)
        m0s = torch.stack([eps[ei]['m0'][t] for ei, _, _ in batch]).to(dev)
        past_desc = torch.stack([torch.from_numpy(eps[ei]['desc'][t2]) for ei, _, t2 in batch]).to(dev)
        zero_oh = torch.stack([eps[ei]['X'][t, -24:] for ei, t, _ in batch]).to(dev)
        scores = []
        for sd in shifts_deg:
            zc, mc = rolled_desc(z0s, m0s, float(sd) / 11.25)
            d = embed(torch.cat([zc, mc, zero_oh], dim=1))
            scores.append((d * past_desc).sum(-1))
        S = torch.stack(scores, dim=1)
        best = shifts_deg[S.argmax(dim=1).cpu().numpy()]
        for (ei, t, t2), b in zip(batch, best):
            true_dh = float(np.angle(np.exp(1j * (eps[ei]['head'][t2] - eps[ei]['head'][t]))))
            cand_plus = np.deg2rad(b)
            errs_plus.append(abs(float(np.angle(np.exp(1j * (cand_plus - true_dh))))))
            errs_minus.append(abs(float(np.angle(np.exp(1j * (-cand_plus - true_dh))))))
ep_med = float(np.rad2deg(np.median(errs_plus))); em_med = float(np.rad2deg(np.median(errs_minus)))
heading_search = dict(n_events=len(search_events),
                      median_abs_err_deg_plus=float(ep_med), median_abs_err_deg_minus=float(em_med),
                      chosen_sign='plus' if ep_med <= em_med else 'minus')
print('heading search:', heading_search, flush=True)

# ---------- sticky node builder ----------
MAXN = 64
def build_episode(e):
    D = np.zeros((MAXN, 128), dtype=np.float32)
    nnodes = 0
    visits = np.zeros(MAXN); last = np.full(MAXN, -10**9)
    assign = np.full(e['T'], -1, dtype=np.int64)
    cur = -1; challenger = -1; streak = 0; low_streak = 0; last_alloc = -100
    switches = []  # (t, from_node, to_node)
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
                visits[cur] = 1; last[cur] = t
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
                    assign[t] = cur
                    continue
                D[new] = z; visits[new] = 1; last[new] = t
                switches.append((t, cur, new)); cur = new; last_alloc = t; low_streak = 0
        if cur >= 0:
            visits[cur] += 1; last[cur] = t
            assign[t] = cur
    return assign, nnodes, switches


all_assign = []
for e in eps:
    asg, nn_, sw = build_episode(e)
    e['assign'] = asg; e['nnodes'] = nn_; e['switches'] = sw
    all_assign.append(asg)

# F0: nodes by step 300 (median; distinct ids seen in first 300 steps)
n300 = []
for e in eps:
    seen = set(e['assign'][:300].tolist()) - {-1}
    n300.append(len(seen))
F0 = dict(median_nodes_at_300=float(np.median(n300)), p10=float(np.quantile(n300, 0.1)), p90=float(np.quantile(n300, 0.9)))

# F1: purity coarse + fine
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

# F2: edge validity (target centroid from all assignments; mode move over preceding <=12 steps)
edge_tot, edge_ok = 0, 0
edge_stats = {}
for e in eps:
    cents = {}
    for j in range(e['nnodes']):
        m = e['assign'] == j
        if m.any():
            cents[j] = e['pose'][m, :2].mean(0)
    for (t, frm, to) in e['switches']:
        win = e['executed'][max(0, t - 12):t, 0]
        if len(win) == 0 or to not in cents:
            continue
        mode = int(np.bincount(win, minlength=9).argmax())
        key = (frm, to, mode)
        d = float(np.hypot(*(e['pose'][t, :2] - cents[to])))
        a_, b_ = edge_stats.get(key, (0, 0))
        edge_stats[key] = (a_ + 1, b_ + int(d <= 350))
for (a_, b_) in edge_stats.values():
    if a_ >= 3:
        edge_tot += a_; edge_ok += b_
F2 = dict(validity_weighted=edge_ok / max(edge_tot, 1), n_edge_traversals_ge3=edge_tot)

# F3: retrieval correctness at <300u and <64u (compare builder node at t vs most recent past visit pose-near)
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

# F6-lite + F8-lite: retrieval direction in aligned revisit windows
def sector_of(dxy, heading):
    ang = np.angle(np.exp(1j * (np.arctan2(dxy[1], dxy[0]) - heading)))
    return int(((ang + np.pi) / (np.pi / 4)) % 8)

def direction_eval(assign_override=None):
    ok = tot = 0
    sectors_now = []
    for ei, e in enumerate(eps):
        asg = e['assign'] if assign_override is None else assign_override[ei]
        T = e['T']
        for t in range(205, T - 5, 4):
            j = asg[t]
            if j < 0:
                continue
            past = np.where((asg == j) & (np.arange(T) < t - 200) & (e['life'] == e['life'][t])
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
shuffled = []
for e in eps:
    perm = np.random.default_rng(1).permutation(max(e['nnodes'], 1))
    shuffled.append(np.where(e['assign'] >= 0, perm[np.clip(e['assign'], 0, None)], -1))
f8_acc, _n2, _m2 = direction_eval(shuffled)
F6 = dict(retrieval_direction_acc=f6_acc, n=f6_n, majority_baseline=f6_maj,
          shuffled_acc=f8_acc)

report = dict(thresholds=dict(thr_match=THR_MATCH, thr_alloc=THR_ALLOC),
              heading_action_integration=heading_check,
              heading_search=heading_search,
              F0=F0, F1=F1, F2=F2, F3=F3, F6=F6,
              pass_bars=dict(F0_8_48=bool(8 <= F0['median_nodes_at_300'] <= 48),
                             F1_coarse=bool(F1['median_spread_u'] <= 250 and F1['frac_nodes_le350'] >= 0.8),
                             F2_ge85=bool(F2['validity_weighted'] >= 0.85),
                             F6_ge60_and_plus15=bool(f6_acc >= 0.60 and f6_maj is not None and f6_acc >= f6_maj + 0.15)))
print(json.dumps(report, indent=1), flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(report, open(a.out, 'w'), indent=2)
print('saved', a.out, flush=True)
