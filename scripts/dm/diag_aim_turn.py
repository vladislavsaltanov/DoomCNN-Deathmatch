"""Aim-turn falsifier (preregistered offline gate before any live patch).

Frozen 401k features on DAgger states; only the TURN head is retrained (fire untouched).
Variants: current parent turn logits; refit turn head (teacher CE, all steps);
refit weighted x5 in hit windows; concat MLP [h_s1, move_emb, p_pre]; p_pre-residual
on current logits; centering relabel (target turn centers enemy_x bin) on bot-visible steps.
Gate (held fold ep%3==2): turn agreement in hit windows (hit event within [t, t+3])
>= parent + 1.5pp AND overall turn agreement >= parent - 0.5pp AND stuck-window
turn agreement >= parent - 1pp. Fire recall is identical by construction (fire head
untouched) and is verified as the isolation check.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, TURN_DEG
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode
from doomagent.dm.model import load_model

torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mv_n, tn_n = HEAD_SIZES[0], HEAD_SIZES[1]
items = []
for p in sorted(glob.glob('data/dm/dagger_v1/ep_*.npz')):
    items.append({'npz': p, 'cache': os.path.join('data/dm_cache_cl_fp16/dagger_v1', os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

model = load_model('runs/dm/stage4_v1_ppo2/best.pt', map_location='cpu').to(dev).eval()

Hs, Ps, ME, YT, YF, BOT, EX, HITW, STUCK, FOLD = [], [], [], [], [], [], [], [], [], []
with torch.no_grad():
    for ei, it in enumerate(items):
        ep = load_cached_episode(it)
        with np.load(it['npz']) as z:
            counters = np.asarray(z['counters'], dtype=np.float64)
            botv = np.asarray(z['bot_visible'], dtype=bool)
            ex = np.asarray(z['enemy_x'], dtype=np.int64)
        hit_ev = np.zeros(len(counters), dtype=bool)
        hit_ev[1:] = np.diff(counters[:, 2]) > 0
        hit_win = np.zeros(len(counters), dtype=bool)
        for d in range(4):
            hit_win[:len(counters) - d] |= hit_ev[d:] if d else hit_ev
        act = np.asarray(ep['action'])
        h_all = np.asarray(ep['h_s1'], dtype=np.float32)
        st = model.init_state(1, device=dev)
        for s in range(0, len(ep['z0']), 32):
            ch = _pad_chunk(ep, s, 32, is_chunk0=(s == 0))
            valid = np.asarray(ch['valid'], dtype=bool)
            if not valid.any():
                continue
            t = lambda k: torch.from_numpy(np.asarray(ch[k]))[None].to(dev)
            p_pre, st, _d, _dm, _dt, _aux = model.encode_s2_from_cache(
                t('z0'), t('m0'), state=st, prev_actions=t('prev_action'),
                first=t('respawn'), match_first=t('match_first'), num_loops=4, collect_diag=False)
            st = st.detach()
            gidx = s + np.where(valid)[0]
            move_emb = model.move_embed(torch.from_numpy(act[gidx, 0]).to(dev))
            Hs.append(h_all[gidx]); Ps.append(p_pre[0, valid].float().cpu().numpy())
            ME.append(move_emb.cpu().numpy())
            YT.append(act[gidx, 1]); YF.append(act[gidx, 2])
            BOT.append(botv[gidx]); EX.append(ex[gidx]); HITW.append(hit_win[gidx])
            STUCK.append(np.asarray(ch['pos_stuck'])[valid])
            FOLD.append(np.full(len(gidx), ei % 3, dtype=np.int64))

H = torch.from_numpy(np.concatenate(Hs)).to(dev)
P = torch.from_numpy(np.concatenate(Ps)).to(dev)
ME = torch.from_numpy(np.concatenate(ME)).to(dev)
yT = torch.from_numpy(np.concatenate(YT)).long().to(dev)
yF = torch.from_numpy(np.concatenate(YF)).long().to(dev)
bot_t = torch.from_numpy(np.concatenate(BOT)).to(dev)
ex_np = np.concatenate(EX)
hitw = torch.from_numpy(np.concatenate(HITW)).to(dev)
stuck = torch.from_numpy(np.concatenate(STUCK).astype(bool)).to(dev)
fold = np.concatenate(FOLD)
tr = torch.from_numpy(fold != 2).to(dev)
te = torch.from_numpy(fold == 2).to(dev)

# centering relabel targets: enemy bin -> desired turn degrees -> nearest TURN_DEG index
turn_vals = np.array(TURN_DEG)
desired = np.clip((3.5 - ex_np.astype(np.float64)) * (90.0 / 8.0), -40, 40)
relabel = np.argmin(np.abs(desired[:, None] - turn_vals[None, :]), axis=1)
relabel_t = torch.from_numpy(relabel).long().to(dev)
print('steps', len(H), 'hit-window rate', float(hitw.float().mean()),
      'bot-visible rate', float(bot_t.float().mean()), flush=True)

with torch.no_grad():
    # parent turn logits with teacher-move conditioning (same protocol as combat falsifier)
    base_turn = []
    idx_all = torch.arange(len(H), device=dev)
    for i in range(0, len(H), 4096):
        b = idx_all[i:i + 4096]
        # recompute via heads: head_turn([h, move_emb]) + w_nav turn delta from p_pre
        lg_t = model.head_turn(torch.cat([H[b], ME[b]], dim=-1))
        p_chunk = P[b]
        delta = model.w_nav(p_chunk)[:, tn_n:] if False else model.w_nav(p_chunk)[:, mv_n:]
        base_turn.append(lg_t + delta)
    base_turn = torch.cat(base_turn)
    base_fire = model.head_fire(H)


def metrics(lT):
    pT = lT[te].argmax(-1)
    yt = yT[te]
    hw = hitw[te]; stk = stuck[te]
    pF = base_fire[te].argmax(-1)
    return dict(
        turn_agree=float((pT == yt).float().mean()),
        turn_agree_hitwin=float((pT[hw] == yt[hw]).float().mean()) if hw.any() else None,
        n_hitwin=int(hw.sum()),
        turn_agree_stuckwin=float((pT[stk] == yt[stk]).float().mean()) if stk.any() else None,
        fire_recall_on_teacher=float(((pF == 1) & (yF[te] == 1)).sum() / max(int((yF[te] == 1).sum()), 1)),
    )


def train(make_logits, params, target, weight=None, epochs=6, lr=1e-3, mask=None):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    idx = torch.where(tr if mask is None else (tr & mask))[0]
    for _ in range(epochs):
        perm = idx[torch.randperm(len(idx), device=dev)]
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = F.cross_entropy(make_logits(b), target[b], reduction='none')
            if weight is not None:
                loss = loss * weight[b]
                loss = loss.sum() / weight[b].sum().clamp_min(1.0)
            else:
                loss = loss.mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return make_logits(torch.arange(len(H), device=dev))


t0 = time.time()
report = {'current': metrics(base_turn)}
print('current', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['current'].items()}, flush=True)
HM = torch.cat([H, ME], dim=-1)

# refit turn head (same architecture)
rh = torch.nn.Linear(HM.shape[1], tn_n).to(dev)
lg = train(lambda b: rh(HM[b]), list(rh.parameters()), yT)
report['refit_turn'] = metrics(lg)
print('refit_turn', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['refit_turn'].items()}, flush=True)

# refit weighted x5 in hit windows
rh2 = torch.nn.Linear(HM.shape[1], tn_n).to(dev)
w_hit = (1.0 + 4.0 * hitw.float())
lg = train(lambda b: rh2(HM[b]), list(rh2.parameters()), yT, weight=w_hit)
report['refit_hitweighted'] = metrics(lg)
print('refit_hitweighted', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['refit_hitweighted'].items()}, flush=True)

# centering relabel on bot-visible steps
rh3 = torch.nn.Linear(HM.shape[1], tn_n).to(dev)
lg = train(lambda b: rh3(HM[b]), list(rh3.parameters()), relabel_t, mask=bot_t)
report['centering_relabel'] = metrics(lg)
print('centering_relabel', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['centering_relabel'].items()}, flush=True)

# concat MLP [h, move_emb, p_pre] (turn only)
trunk = torch.nn.Sequential(torch.nn.Linear(HM.shape[1] + P.shape[1], 128), torch.nn.SiLU()).to(dev)
ch = torch.nn.Linear(128, tn_n).to(dev)
HMP = torch.cat([HM, P], dim=-1)
lg = train(lambda b: ch(trunk(HMP[b])), list(trunk.parameters()) + list(ch.parameters()), yT)
report['concat_turn'] = metrics(lg)
print('concat_turn', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['concat_turn'].items()}, flush=True)

# p_pre residual on current turn logits (zero-init)
res = torch.nn.Linear(P.shape[1], tn_n).to(dev)
torch.nn.init.zeros_(res.weight); torch.nn.init.zeros_(res.bias)
lg = train(lambda b: base_turn[b] + res(P[b]), list(res.parameters()), yT, lr=3e-3)
report['residual_ppre'] = metrics(lg)
print('residual_ppre', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['residual_ppre'].items()}, flush=True)

cur = report['current']
best_name, best = None, None
for nm in ('refit_turn', 'refit_hitweighted', 'centering_relabel', 'concat_turn', 'residual_ppre'):
    r = report[nm]
    if best is None or r['turn_agree_hitwin'] > best['turn_agree_hitwin']:
        best_name, best = nm, r
report['pass'] = bool(best['turn_agree_hitwin'] >= cur['turn_agree_hitwin'] + 0.015
                      and best['turn_agree'] >= cur['turn_agree'] - 0.005
                      and (best['turn_agree_stuckwin'] is None or cur['turn_agree_stuckwin'] is None
                           or best['turn_agree_stuckwin'] >= cur['turn_agree_stuckwin'] - 0.01))
report['best_variant'] = best_name
report['elapsed_s'] = round(time.time() - t0, 1)
print(json.dumps({'pass': report['pass'], 'best_variant': best_name}, indent=1), flush=True)
json.dump(report, open('reports/dm/diag_aim_turn.json', 'w'), indent=2)
print('saved reports/dm/diag_aim_turn.json', flush=True)
