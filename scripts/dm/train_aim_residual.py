"""Train aim-turn residual (Linear(p_pre->15), zero-init) on all DAgger folds.

Parent 401k frozen; features extracted exactly as in diag_aim_turn (teacher-move
conditioning); loss = CE(teacher turn) on base turn logits + residual. Saves a full
checkpoint with only aim_res.* changed (verified), aim_on=True.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode
from doomagent.dm.model import load_model, save_model

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='runs/dm/stage4_v1_ppo2/best.pt')
ap.add_argument('--out', default='runs/dm/aim_residual.pt')
ap.add_argument('--epochs', type=int, default=6)
ap.add_argument('--lr', type=float, default=3e-3)
a = ap.parse_args()

torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mv_n = HEAD_SIZES[0]
items = []
for p in sorted(glob.glob('data/dm/dagger_v1/ep_*.npz')):
    items.append({'npz': p, 'cache': os.path.join('data/dm_cache_cl_fp16/dagger_v1', os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

model = load_model(a.ckpt, map_location='cpu').to(dev).eval()
assert model.aim_on is False
parent_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

Hs, Ps, YM, YT = [], [], [], []
with torch.no_grad():
    for it in items:
        ep = load_cached_episode(it)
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
            Hs.append(h_all[gidx]); Ps.append(p_pre[0, valid].float().cpu().numpy())
            YM.append(act[gidx, 0]); YT.append(act[gidx, 1])

H = torch.from_numpy(np.concatenate(Hs)).to(dev)
P = torch.from_numpy(np.concatenate(Ps)).to(dev)
yM = torch.from_numpy(np.concatenate(YM)).long().to(dev)
yT = torch.from_numpy(np.concatenate(YT)).long().to(dev)
print('steps', len(H), flush=True)

with torch.no_grad():
    base_parts = []
    for i in range(0, len(H), 4096):
        b = slice(i, i + 4096)
        lg_t = model.head_turn(torch.cat([H[b], model.move_embed(yM[b])], dim=-1))
        delta_turn = model.w_nav(P[b])[:, mv_n:]
        base_parts.append(lg_t + delta_turn)
    base_turn = torch.cat(base_parts)

res = torch.nn.Linear(P.shape[1], HEAD_SIZES[1]).to(dev)
torch.nn.init.zeros_(res.weight); torch.nn.init.zeros_(res.bias)
opt = torch.optim.AdamW(res.parameters(), lr=a.lr, weight_decay=1e-4)
idx = torch.arange(len(H), device=dev)
for epoch in range(a.epochs):
    perm = idx[torch.randperm(len(idx), device=dev)]
    tot = 0.0; agree = 0
    for i in range(0, len(perm), 512):
        b = perm[i:i + 512]
        logits = base_turn[b] + res(P[b])
        loss = F.cross_entropy(logits, yT[b])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss.detach()); agree += int((logits.argmax(-1) == yT[b]).sum())
    print('epoch', epoch + 1, 'loss_sum', round(tot, 3), 'train_agree', round(agree / len(H), 4), flush=True)

with torch.no_grad():
    patched_agree = float(((base_turn + res(P)).argmax(-1) == yT).float().mean())
    base_agree = float((base_turn.argmax(-1) == yT).float().mean())
print('train turn agree parent', round(base_agree, 4), 'patched', round(patched_agree, 4), flush=True)

model.aim_on = True
with torch.no_grad():
    model.aim_res.weight.copy_(res.weight); model.aim_res.bias.copy_(res.bias)
new_state = model.state_dict()
changed = [k for k in new_state if k not in parent_state or not torch.equal(new_state[k].cpu(), parent_state[k])]
print('changed_tensors', changed, flush=True)
assert set(changed) == {'aim_res.weight', 'aim_res.bias'}, changed

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
save_model(model.cpu(), a.out)
m2 = load_model(a.out, map_location='cpu')
assert m2.aim_on is True and torch.equal(m2.aim_res.weight, res.weight.cpu())
print('saved', a.out, 'reload_ok', True, flush=True)
json.dump(dict(changed=changed, out=a.out, parent=a.ckpt,
               train_agree_parent=base_agree, train_agree_patched=patched_agree),
          open('reports/dm/aim_residual_info.json', 'w'), indent=2)
