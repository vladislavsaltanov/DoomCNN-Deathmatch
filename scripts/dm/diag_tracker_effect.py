"""Measure the tracker residual's behavioral effect on DAgger states (final snapshot).

Same encode (p_pre, h_s1, teacher move conditioning); decode twice: with tracker deltas
vs with deltas zeroed. Reports argmax flip rates (move/turn), delta magnitudes, and the
same split by gate-open windows (sigmoid(trk_stuck)>0.5 and sigmoid(trk_bot)<0.5).
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json

import numpy as np
import torch

from doomagent.dm.corticalloop import HEAD_SIZES
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode
from doomagent.dm.model import load_model

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='runs/dm/stage4_v1_ppo2_tracker/ppo/step_00251k.pt')
ap.add_argument('--out', default='reports/dm/diag_tracker_effect_251k.json')
a = ap.parse_args()

torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_model(a.ckpt, map_location='cpu').to(dev).eval()
print('tracker_on', model.tracker_on, 'trk_res_norm', float(model.trk_res.weight.norm()), flush=True)

items = []
for p in sorted(glob.glob('data/dm/dagger_v1/ep_*.npz')):
    items.append({'npz': p, 'cache': os.path.join('data/dm_cache_cl_fp16/dagger_v1', os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})

stats = dict(n=0, flip_move=0, flip_turn=0, gate_open=0, flip_move_open=0, flip_turn_open=0)
dm_max, dt_max = [], []
with torch.no_grad():
    for it in items:
        ep = load_cached_episode(it)
        st = model.init_state(1, device=dev)
        for s in range(0, len(ep['z0']), 32):
            ch = _pad_chunk(ep, s, 32, is_chunk0=(s == 0))
            valid = np.asarray(ch['valid'], dtype=bool)
            if not valid.any():
                continue
            t = lambda k: torch.from_numpy(np.asarray(ch[k]))[None].to(dev)
            p_pre, st, _d, dm, dt, aux = model.encode_s2_from_cache(
                t('z0'), t('m0'), state=st, prev_actions=t('prev_action'),
                first=t('respawn'), match_first=t('match_first'), num_loops=4, collect_diag=False)
            st = st.detach()
            lg_on = model.decode_logits(t('h_s1'), p_pre=p_pre,
                                         move_actions=torch.from_numpy(np.asarray(ch['action']))[None, :, 0].to(dev).long(),
                                         trk_dmove=dm, trk_dturn=dt)[0]
            lg_off = model.decode_logits(t('h_s1'), p_pre=p_pre,
                                          move_actions=torch.from_numpy(np.asarray(ch['action']))[None, :, 0].to(dev).long())[0]
            mv = HEAD_SIZES[0]
            flip_m = lg_on[:, :mv].argmax(-1) != lg_off[:, :mv].argmax(-1)
            flip_t = lg_on[:, mv:mv + HEAD_SIZES[1]].argmax(-1) != lg_off[:, mv:mv + HEAD_SIZES[1]].argmax(-1)
            gate_open = (torch.sigmoid(aux['trk_stuck'][0]) > 0.5) & (torch.sigmoid(aux['trk_bot'][0]) < 0.5)
            v = torch.from_numpy(valid).to(dev)
            stats['n'] += int(v.sum())
            stats['flip_move'] += int((flip_m & v).sum())
            stats['flip_turn'] += int((flip_t & v).sum())
            stats['gate_open'] += int((gate_open & v).sum())
            stats['flip_move_open'] += int((flip_m & gate_open & v).sum())
            stats['flip_turn_open'] += int((flip_t & gate_open & v).sum())
            dm_max.append(dm[0][valid].abs().max(dim=-1).values.cpu().numpy())
            dt_max.append(dt[0][valid].abs().max(dim=-1).values.cpu().numpy())

n = max(stats['n'], 1)
go = max(stats['gate_open'], 1)
out = dict(ckpt=a.ckpt, n=stats['n'],
           flip_move_rate=stats['flip_move'] / n, flip_turn_rate=stats['flip_turn'] / n,
           gate_open_rate=stats['gate_open'] / n,
           flip_move_rate_gateopen=stats['flip_move_open'] / go,
           flip_turn_rate_gateopen=stats['flip_turn_open'] / go,
           dm_max_mean=float(np.concatenate(dm_max).mean()), dm_max_p99=float(np.quantile(np.concatenate(dm_max), 0.99)),
           dt_max_mean=float(np.concatenate(dt_max).mean()), dt_max_p99=float(np.quantile(np.concatenate(dt_max), 0.99)))
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open(a.out, 'w'), indent=2)
print('saved', a.out, flush=True)
