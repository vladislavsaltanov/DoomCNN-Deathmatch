"""F-B diagnostic: do the 8 slots of a checkpoint already propose diverse actions?

On DAgger student states (best-policy rollouts, teacher labels): per-slot readout
p_slot = readout_proj(out_norm(slot)), nav logits = S1(h_s1, teacher move) + w_nav(p_slot).
Reports per-slot teacher agreement (move+turn), winner-slot distribution (argmin CE),
and pairwise slot action diversity. GPU encode via dagger cache, CPU analysis.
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
from doomagent.dm.config import DM
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode, load_episode_labels
from doomagent.dm.model import load_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/dm/stage4_v1_ppo/best.pt')
    ap.add_argument('--data-dir', default='data/dm/dagger_v1')
    ap.add_argument('--cache-dir', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1')
    ap.add_argument('--max-eps', type=int, default=12)
    ap.add_argument('--out', default='reports/dm/slot_diversity_best.json')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, DM).to(dev).eval()
    items = [{'npz': p, 'cache': os.path.join(args.cache_dir, os.path.basename(p)),
              'dir': 'dagger_v1', 'weight': 1.0}
             for p in sorted(glob.glob(os.path.join(args.data_dir, 'ep_*.npz')))]
    m_num, t_num = HEAD_SIZES[0], HEAD_SIZES[1]
    agree = np.zeros(8); winner_counts = np.zeros(8); n_steps = 0
    move_disagree = 0; move_total = 0; any_slot_match = 0
    ce_sum = np.zeros(8)
    for it in items[:args.max_eps]:
        ep = load_cached_episode(it)
        lbl = load_episode_labels(it)
        T = len(ep['action'])
        st = model.init_state(1, device=dev)
        for s in range(0, T, 32):
            ch = _pad_chunk(ep, s, 32, is_chunk0=(s == 0))
            z0 = torch.from_numpy(ch['z0'][None]).to(dev)
            m0 = torch.from_numpy(ch['m0'][None]).to(dev)
            pa = torch.from_numpy(ch['prev_action'][None]).to(dev)
            rsp = torch.from_numpy(ch['respawn'][None]).to(dev)
            mf = torch.from_numpy(ch['match_first'][None]).to(dev)
            p_pre, st, _ = model.encode_s2_from_cache(z0, m0, state=st, prev_actions=pa,
                                                      first=rsp, match_first=mf, num_loops=4, collect_diag=False)
            st = st.detach()
            slots = model.last_slots[0]  # (32,8,128)
            h = torch.from_numpy(ch['h_s1'][None]).to(dev)  # (1,32,384)
            act = torch.from_numpy(ch['action'][None]).to(dev)
            # per-slot plan + full nav logits per slot
            p_slot = model.loop.readout_proj(model.loop.out_norm(slots))  # (32,8,128)
            s1_m = model.head_move(h)
            s1_t = model.head_turn(torch.cat([h, model.move_embed(act[..., 0])], dim=-1))
            s1_nav = torch.cat([s1_m, s1_t], dim=-1)  # (1,32,24) temp=1 eval config
            delta = model.w_nav(p_slot)  # (32,8,24)
            logits = s1_nav[0].unsqueeze(1) + delta  # (32,8,24)
            vm = ch['valid']
            lg = logits[vm]
            a = act[0, vm]
            pred_m = lg[..., :m_num].argmax(-1)
            pred_t = lg[..., m_num:m_num + t_num].argmax(-1)
            match = (pred_m == a[:, 0:1]) & (pred_t == a[:, 1:2])  # (n,8)
            agree += match.float().sum(0).cpu().numpy()
            ce_m = F.cross_entropy(lg[..., :m_num].permute(1, 0, 2).reshape(-1, m_num),
                                   a[:, 0].repeat(8), reduction='none').view(8, -1).T
            ce_t = F.cross_entropy(lg[..., m_num:m_num + t_num].permute(1, 0, 2).reshape(-1, t_num),
                                   a[:, 1].repeat(8), reduction='none').view(8, -1).T
            ce = ce_m + ce_t  # (n,8)
            ce_sum += ce.cpu().numpy().sum(0)
            winner_counts += torch.bincount(ce.argmin(dim=1), minlength=8).cpu().numpy()
            any_slot_match += int(match.any(dim=1).sum())
            move_disagree += int((pred_m.max(dim=1).values != pred_m.min(dim=1).values).sum())
            move_total += int(lg.shape[0])
            n_steps += int(lg.shape[0])
    pooled_agree = None
    out = dict(ckpt=args.ckpt, n_steps=n_steps,
               per_slot_agree=[round(float(x / max(n_steps, 1)), 4) for x in agree],
               per_slot_ce_mean=[round(float(x / max(n_steps, 1)), 4) for x in ce_sum],
               winner_dist=[round(float(x / max(n_steps, 1)), 4) for x in winner_counts],
               winner_entropy=round(float(-(winner_counts / max(n_steps, 1) * np.log((winner_counts / max(n_steps, 1)).clip(min=1e-12))).sum()), 3),
               any_slot_matches_teacher=round(any_slot_match / max(n_steps, 1), 4),
               move_disagreement_rate=round(move_disagree / max(move_total, 1), 4))
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print('saved', args.out, flush=True)


if __name__ == '__main__':
    main()
