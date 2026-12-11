"""Plateau diagnostics for tracker stage-2 PPO: is the policy immobile or converged?

1) Log blocks (25k): prior_kl (to anchor), kl, entropies, pg, clipfrac, reward, step_stuck.
2) Snapshot-to-snapshot policy movement: mean |dlogit| per head + move-KL between
   consecutive snapshots (ppo_init + step_00026k..00251k) on fixed DAgger chunks.
   Parent weights are frozen in this run, so fire/weapon deltas are zero by construction;
   movement is measured on move/turn (the only trainable policy path is trk_res).
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import glob
import json

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode
from doomagent.dm.model import load_model

LOG = 'runs/dm/stage4_v1_ppo2_tracker/ppo/log.jsonl'
rows = [json.loads(l) for l in open(LOG, encoding='utf-8', errors='ignore') if l.strip()]
upd = [r for r in rows if r.get('kind') == 'update']


def avg(rs, k):
    v = [float(r[k]) for r in rs if r.get(k) is not None]
    return float(np.mean(v)) if v else None


blocks = []
bounds = list(range(0, 250001, 25000)) + [251904]
for i in range(len(bounds) - 1):
    rs = [r for r in upd if bounds[i] < r.get('step', 0) <= bounds[i + 1]]
    if rs:
        blocks.append(dict(step_lo=bounds[i], step_hi=bounds[i + 1], n=len(rs),
                           prior_kl=avg(rs, 'prior_kl'), kl=avg(rs, 'kl'), pg=avg(rs, 'pg'),
                           ent_move=avg(rs, 'ent_move'), ent_turn=avg(rs, 'ent_turn'),
                           reward=avg(rs, 'reward'), step_stuck=avg(rs, 'step_stuck')))

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
snap_paths = ['runs/dm/stage4_v1_ppo2_tracker/ppo_init.pt'] + \
             sorted(glob.glob('runs/dm/stage4_v1_ppo2_tracker/ppo/step_*.pt'))
items = []
for p in sorted(glob.glob('data/dm/dagger_v1/ep_*.npz'))[:4]:
    items.append({'npz': p, 'cache': os.path.join('data/dm_cache_cl_fp16/dagger_v1', os.path.basename(p)),
                  'dir': 'dagger_v1', 'weight': 1.0})
eps = [load_cached_episode(it) for it in items]

all_logits = []
names = []
for path in snap_paths:
    m = load_model(path, map_location='cpu').to(dev).eval()
    per_ep = []
    with torch.no_grad():
        for ep in eps:
            st = m.init_state(1, device=dev)
            h_all = np.asarray(ep['h_s1'], dtype=np.float32)
            lg_all = np.zeros((len(ep['z0']), sum(HEAD_SIZES)), dtype=np.float32)
            for s in range(0, len(ep['z0']), 32):
                ch = _pad_chunk(ep, s, 32, is_chunk0=(s == 0))
                valid = np.asarray(ch['valid'], dtype=bool)
                t = lambda k: torch.from_numpy(np.asarray(ch[k]))[None].to(dev)
                p_pre, st, _d, dm, dt, _aux = m.encode_s2_from_cache(
                    t('z0'), t('m0'), state=st, prev_actions=t('prev_action'),
                    first=t('respawn'), match_first=t('match_first'), num_loops=4, collect_diag=False)
                st = st.detach()
                lg = m.decode_logits(t('h_s1'), p_pre=p_pre, trk_dmove=dm, trk_dturn=dt)[0]
                idx = s + np.where(valid)[0]
                lg_all[idx] = lg[valid].cpu().numpy()
            per_ep.append(lg_all)
    all_logits.append(np.concatenate(per_ep))
    names.append(os.path.basename(path))
    print('encoded', names[-1], flush=True)

mv = HEAD_SIZES[0]
pairs = []
for i in range(len(all_logits) - 1):
    a, b = all_logits[i], all_logits[i + 1]
    pa = torch.softmax(torch.from_numpy(a[:, :mv]), dim=-1)
    pb = torch.softmax(torch.from_numpy(b[:, :mv]), dim=-1)
    kl_move = float((pa * (pa.clamp_min(1e-12).log() - pb.clamp_min(1e-12).log())).sum(-1).mean())
    pairs.append(dict(pair=f'{names[i]}->{names[i + 1]}',
                      dlogit_move=float(np.abs(a[:, :mv] - b[:, :mv]).mean()),
                      dlogit_turn=float(np.abs(a[:, mv:mv + HEAD_SIZES[1]] - b[:, mv:mv + HEAD_SIZES[1]]).mean()),
                      dlogit_fire=float(np.abs(a[:, mv + HEAD_SIZES[1]:mv + HEAD_SIZES[1] + HEAD_SIZES[2]] -
                                               b[:, mv + HEAD_SIZES[1]:mv + HEAD_SIZES[1] + HEAD_SIZES[2]]).mean()),
                      kl_move_prev_to_curr=kl_move))

report = dict(log_blocks=blocks, snapshot_pairs=pairs,
              init_vs_final_dlogit_move=float(np.abs(all_logits[0][:, :mv] - all_logits[-1][:, :mv]).mean()),
              snapshots=names)
print(json.dumps({'blocks_head': blocks[:2], 'blocks_tail': blocks[-3:], 'pairs_tail': pairs[-3:],
                  'init_vs_final_dlogit_move': report['init_vs_final_dlogit_move']}, indent=1, default=float), flush=True)
json.dump(report, open('reports/dm/diag_plateau_tracker.json', 'w'), indent=2, default=float)
print('saved reports/dm/diag_plateau_tracker.json', flush=True)
