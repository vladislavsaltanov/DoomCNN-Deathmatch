"""Combat-head falsifier (P1 remainder): can fire/weapon heads beat the frozen 401k heads?

Features are extracted once from the frozen 401k trunk (h_s1 from cache, p_pre via
sequential encode_s2_from_cache over DAgger chunks). Variants trained on ep folds !=2,
evaluated on held fold ep%3==2 against teacher labels:
  current  - loaded head_fire/head_weapon as-is
  refit    - fresh Linear(384->2) heads on h_s1 only
  concat   - shared MLP on [h_s1, p_pre] -> fire/weapon
  residual - current logits + zero-init Linear(p_pre->2) per head (P1 combat residual)
Pass (preregistered): best variant balanced-acc(fire) >= current + 0.02 AND F1(fire)
>= current AND weapon agreement >= current - 0.005. Else ceiling is in the features.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score

from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode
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
print('tracker_on (expect False)', model.tracker_on, flush=True)

Hs, Ps, YF, YW, HIT, FOLD = [], [], [], [], [], []
with torch.no_grad():
    for ei, it in enumerate(items):
        ep = load_cached_episode(it)
        with np.load(it['npz']) as z:
            counters = np.asarray(z['counters'], dtype=np.float64)
        hit_ev = np.zeros(len(counters), dtype=bool)
        hit_ev[1:] = np.diff(counters[:, 2]) > 0
        st = model.init_state(1, device=dev)
        act = np.asarray(ep['action'])
        h_all = np.asarray(ep['h_s1'], dtype=np.float32)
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
            Hs.append(h_all[gidx]); Ps.append(p_pre[0, valid].float().cpu().numpy())
            YF.append(act[gidx, 2]); YW.append(act[gidx, 3]); HIT.append(hit_ev[gidx])
            FOLD.append(np.full(len(gidx), ei % 3, dtype=np.int64))
H = torch.from_numpy(np.concatenate(Hs)).to(dev)
P = torch.from_numpy(np.concatenate(Ps)).to(dev)
yF = torch.from_numpy(np.concatenate(YF)).long().to(dev)
yW = torch.from_numpy(np.concatenate(YW)).long().to(dev)
hit = torch.from_numpy(np.concatenate(HIT)).to(dev)
fold = np.concatenate(FOLD)
print('steps', len(H), 'teacher fire rate', float(yF.float().mean()),
      'weapon-next rate', float(yW.float().mean()), 'hit-event rate', float(hit.float().mean()), flush=True)

with torch.no_grad():
    baseF = model.head_fire(H)
    baseW = model.head_weapon(H)

tr = torch.from_numpy(fold != 2).to(dev)
te = torch.from_numpy(fold == 2).to(dev)


def metrics(lF, lW):
    pF = lF[te].argmax(-1); pW = lW[te].argmax(-1)
    yf, yw = yF[te], yW[te]
    return dict(
        fire_balacc=float(balanced_accuracy_score(yf.cpu(), pF.cpu())),
        fire_f1=float(f1_score(yf.cpu(), pF.cpu(), zero_division=0)),
        fire_agree=float((pF == yf).float().mean()),
        fire_recall_on_teacher=0.0 if int((yf == 1).sum()) == 0 else float(((pF == 1) & (yf == 1)).sum() / (yf == 1).sum()),
        weapon_agree=float((pW == yw).float().mean()),
        hit_event_fire_recall=float((pF[hit[te]] == 1).float().mean()) if hit[te].any() else None,
        n_te=int(te.sum()),
    )


def train_model(make_logits, params, epochs=6, lr=1e-3):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    idx = torch.where(tr)[0]
    for ep in range(epochs):
        perm = idx[torch.randperm(len(idx), device=dev)]
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            lF, lW = make_logits(b)
            loss = F.cross_entropy(lF, yF[b]) + F.cross_entropy(lW, yW[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return make_logits(torch.arange(len(H), device=dev))


t0 = time.time()
report = {'current': metrics(baseF, baseW)}
print('current', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['current'].items()}, flush=True)

# refit linear heads on h_s1
rf = torch.nn.Linear(H.shape[1], 2).to(dev); rw = torch.nn.Linear(H.shape[1], 2).to(dev)
lF, lW = train_model(lambda b: (rf(H[b]), rw(H[b])), list(rf.parameters()) + list(rw.parameters()))
report['refit_h'] = metrics(lF, lW)
print('refit_h', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['refit_h'].items()}, flush=True)

# concat MLP on [h_s1, p_pre] (shared trunk)
trunk = torch.nn.Sequential(torch.nn.Linear(H.shape[1] + P.shape[1], 128), torch.nn.SiLU()).to(dev)
cf = torch.nn.Linear(128, 2).to(dev); cw = torch.nn.Linear(128, 2).to(dev)
HP = torch.cat([H, P], dim=-1)
lF, lW = train_model(lambda b: (cf(trunk(HP[b])), cw(trunk(HP[b]))),
                     list(trunk.parameters()) + list(cf.parameters()) + list(cw.parameters()))
report['concat_hp'] = metrics(lF, lW)
print('concat_hp', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['concat_hp'].items()}, flush=True)

# p_pre residual on frozen current logits (zero-init)
resF = torch.nn.Linear(P.shape[1], 2).to(dev); resW = torch.nn.Linear(P.shape[1], 2).to(dev)
torch.nn.init.zeros_(resF.weight); torch.nn.init.zeros_(resF.bias)
torch.nn.init.zeros_(resW.weight); torch.nn.init.zeros_(resW.bias)
lF, lW = train_model(lambda b: (baseF[b] + resF(P[b]), baseW[b] + resW(P[b])),
                     list(resF.parameters()) + list(resW.parameters()), lr=3e-3)
report['residual_ppre'] = metrics(lF, lW)
print('residual_ppre', {k: round(v, 4) if isinstance(v, float) else v for k, v in report['residual_ppre'].items()}, flush=True)

cur = report['current']
best_name, best = None, None
for nm in ('refit_h', 'concat_hp', 'residual_ppre'):
    r = report[nm]
    if best is None or r['fire_balacc'] > best['fire_balacc']:
        best_name, best = nm, r
report['pass'] = bool(best['fire_balacc'] >= cur['fire_balacc'] + 0.02
                      and best['fire_f1'] >= cur['fire_f1']
                      and best['weapon_agree'] >= cur['weapon_agree'] - 0.005)
report['best_variant'] = best_name
report['elapsed_s'] = round(time.time() - t0, 1)
print(json.dumps({'pass': report['pass'], 'best_variant': best_name}, indent=1), flush=True)
json.dump(report, open('reports/dm/diag_combat_heads.json', 'w'), indent=2)
print('saved reports/dm/diag_combat_heads.json', flush=True)
