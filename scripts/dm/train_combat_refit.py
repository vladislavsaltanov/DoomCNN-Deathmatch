"""Refit fire/weapon linear heads on all DAgger folds; parent frozen except the two heads.

Same recipe as diag_combat_heads refit_h variant, but trained on all 46 episodes and
saved as a full checkpoint (only head_fire/head_weapon weights replaced)."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.corticalloop_s3 import load_cached_episode
from doomagent.dm.model import load_model, save_model

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='runs/dm/stage4_v1_ppo2/best.pt')
ap.add_argument('--out', default='runs/dm/combat_refit.pt')
ap.add_argument('--epochs', type=int, default=6)
ap.add_argument('--lr', type=float, default=1e-3)
a = ap.parse_args()

torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
items = []
for p in sorted(glob.glob('data/dm/dagger_v1/ep_*.npz')):
    items.append({'npz': p, 'cache': os.path.join('data/dm_cache_cl_fp16/dagger_v1', os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

Hs, YF, YW = [], [], []
for it in items:
    ep = load_cached_episode(it)
    Hs.append(np.asarray(ep['h_s1'], dtype=np.float32))
    act = np.asarray(ep['action'])
    YF.append(act[:, 2]); YW.append(act[:, 3])
H = torch.from_numpy(np.concatenate(Hs)).to(dev)
yF = torch.from_numpy(np.concatenate(YF)).long().to(dev)
yW = torch.from_numpy(np.concatenate(YW)).long().to(dev)
print('steps', len(H), 'fire rate', float(yF.float().mean()), 'weapon-next rate', float(yW.float().mean()), flush=True)

model = load_model(a.ckpt, map_location='cpu').to(dev).eval()
parent_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

rf = torch.nn.Linear(H.shape[1], 2).to(dev)
rw = torch.nn.Linear(H.shape[1], 2).to(dev)
opt = torch.optim.AdamW(list(rf.parameters()) + list(rw.parameters()), lr=a.lr, weight_decay=1e-4)
idx = torch.arange(len(H), device=dev)
for epoch in range(a.epochs):
    perm = idx[torch.randperm(len(idx), device=dev)]
    tot = 0.0
    for i in range(0, len(perm), 512):
        b = perm[i:i + 512]
        loss = F.cross_entropy(rf(H[b]), yF[b]) + F.cross_entropy(rw(H[b]), yW[b])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss.detach())
    print('epoch', epoch + 1, 'loss_sum', round(tot, 3), flush=True)

with torch.no_grad():
    model.head_fire.weight.copy_(rf.weight); model.head_fire.bias.copy_(rf.bias)
    model.head_weapon.weight.copy_(rw.weight); model.head_weapon.bias.copy_(rw.bias)

new_state = model.state_dict()
changed = [k for k in new_state if not torch.equal(new_state[k].cpu(), parent_state[k])]
print('changed_tensors', changed, flush=True)
for k in changed:
    print(k, 'diff_norm', float((new_state[k].cpu() - parent_state[k]).norm()), flush=True)
assert set(changed) == {'head_fire.weight', 'head_fire.bias', 'head_weapon.weight', 'head_weapon.bias'}

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
save_model(model.cpu(), a.out)
m2 = load_model(a.out, map_location='cpu')
assert torch.equal(m2.head_fire.weight, rf.weight.cpu())
print('saved', a.out, 'reload_ok', True, flush=True)
json.dump(dict(changed=changed, out=a.out, parent=a.ckpt), open('reports/dm/combat_refit_info.json', 'w'), indent=2)
