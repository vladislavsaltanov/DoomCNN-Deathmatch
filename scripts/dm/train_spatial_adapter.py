"""Train a safe spatial adapter (SpatialMapMemory + w_map) on top of a frozen CorticalLoop.

Base policy (602k/H2-S1 + S2 + heads + tracker + aim_res) is frozen; only map_mem and
zero-initialized w_map train. p_pre = base_p_pre + w_map(map_feat): at init the policy is
bit-identical to base, then the map learns to shift move/turn logits (p_pre -> w_nav) while
fire/weapon stay on frozen h_s1 heads (Invariant 3). Teacher actions + egomap/goal are aux
targets only; eval sees only own prox scans + actions.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_triloop_bc import CACHE_ROOT, SRC_ROOT, discover_items, iter_groups  # noqa: E402

from doomagent.dm.config import DM  # noqa: E402
from doomagent.dm.corticalloop import D_LOOP  # noqa: E402
from doomagent.dm.corticalloop_s3 import preload_labels  # noqa: E402
from doomagent.dm.model import load_model  # noqa: E402
from doomagent.dm.spatial_memory import SpatialMapMemory  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='runs/dm/triloop_ppo/step_00602k.pt')
    ap.add_argument('--map-init', default='runs/dm/spatial_memory/last.pt')
    ap.add_argument('--extra-cache-root', default='data/dm_cache_scaling_fp16=data/dm_scaling')
    ap.add_argument('--exclude-ds', default='h2_round0')
    ap.add_argument('--limit', type=int, default=660)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seg-len', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--map-w', type=float, default=0.25)
    ap.add_argument('--goal-w', type=float, default=0.05)
    ap.add_argument('--search-w', type=float, default=1.0, help='extra loss weight for non-combat modes')
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--out', default='runs/dm/spatial_adapter/last.pt')
    ap.add_argument('--report', default='reports/dm/spatial_adapter_offline.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    roots = [(CACHE_ROOT, SRC_ROOT)]
    for pair in args.extra_cache_root.split(','):
        if '=' in pair:
            c, s = pair.split('=', 1)
            roots.append((c.strip(), s.strip()))
    items = discover_items(roots)
    if args.exclude_ds:
        ex = {s.strip() for s in args.exclude_ds.split(',') if s.strip()}
        items = [it for it in items if it['ds'] not in ex]
    rng = np.random.default_rng(123)
    items = [items[i] for i in rng.permutation(len(items))]
    if args.limit:
        items = items[:args.limit]
    held, train = [], []
    for i, it in enumerate(items):
        (held if i % 10 == 9 else train).append(it)
    print(f'items {len(items)} train {len(train)} held {len(held)}', flush=True)
    label_cache = preload_labels(items)

    base = load_model(args.base, DM).to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    map_mem = SpatialMapMemory(hidden=32, d_loop=D_LOOP).to(dev)
    if args.map_init and os.path.exists(args.map_init):
        sm = torch.load(args.map_init, map_location='cpu')
        map_mem.load_state_dict(sm['state'] if 'state' in sm else sm)
        print(f'map-init {args.map_init}', flush=True)
    w_map = torch.nn.Linear(D_LOOP, D_LOOP, bias=False).to(dev)
    torch.nn.init.zeros_(w_map.weight)
    params = list(map_mem.parameters()) + list(w_map.parameters())
    print(f'adapter params {sum(p.numel() for p in params)}', flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    t0 = time.time()

    @torch.no_grad()
    def held_ce(adapted):
        map_mem.eval()
        tot = dict(move=0.0, turn=0.0, bce=0.0, n=0.0)
        if not held:
            return dict(move=0.0, turn=0.0, nav=0.0, bce=0.0)
        for g0 in range(0, len(held), args.bs):
            grp = held[g0:g0 + args.bs]
            st_b = None
            map_st = None
            for b in iter_groups(grp, len(grp), args.seg_len, 9999 + g0, label_cache):
                B = b['z0'].shape[0]
                if b['reset_group'] or st_b is None:
                    st_b = base.init_state(B, device=dev)
                    map_st = None
                z0, m0 = b['z0'].to(dev), b['m0'].to(dev)
                h_s1 = b['h_s1'].to(dev).float()
                prox_d, prox_c = b['prox_depth'].to(dev), b['prox_conf'].to(dev)
                pa, first, mf = b['prev_action'].to(dev), b['respawn'].to(dev), b['match_first'].to(dev)
                lr_ = first | mf
                base_p, st_next, *_ = base.encode_s2_from_cache(
                    z0, m0, state=st_b, prev_actions=pa, first=first, match_first=mf,
                    collect_diag=False, prox=(prox_d, prox_c))
                if adapted:
                    mp = map_mem.forward_seq(prox_d, prox_c, pa, lr_, state=map_st)
                    map_st = mp['state']
                    p = base_p + w_map(mp['feat'].float())
                    eg = b['egomap16'].to(dev).float()
                    vv = b['valid'].to(dev).float()
                    bce = F.binary_cross_entropy_with_logits(mp['map_logits'].float(), eg, reduction='none').mean((2, 3))
                    tot['bce'] += float((bce * vv).sum())
                else:
                    p = base_p
                td, tt, ema, zm, _ = base.tracker_delta(p, z0, pa, st_b, lr_)
                st_next.trk_ema, st_next.trk_prev_zm = ema, zm
                st_b = st_next.detach()
                tgt, valid, mode = b['action'].to(dev).long(), b['valid'].to(dev).float(), b['mode'].to(dev).long()
                tgt_ok = (tgt[..., 1] >= 0) & (tgt[..., 1] < 15)
                lg = base.decode_logits(h_s1, p_pre=p, zero_plan=False, trk_dmove=td, trk_dturn=tt,
                                        move_actions=tgt[..., 0].clamp(0, 8))
                ce_m = F.cross_entropy(lg[..., :9].reshape(-1, 9), tgt[..., 0].clamp(0, 8).reshape(-1), reduction='none')
                ce_t = F.cross_entropy(lg[..., 9:24].reshape(-1, 15), tgt[..., 1].clamp(0, 14).reshape(-1), reduction='none')
                w = valid.reshape(-1) * tgt_ok.reshape(-1).float()
                tot['move'] += float((ce_m * w).sum())
                tot['turn'] += float((ce_t * w).sum())
                tot['n'] += float(w.sum())
            map_mem.train()
        n = max(tot['n'], 1.0)
        return dict(move=tot['move'] / n, turn=tot['turn'] / n, nav=(tot['move'] + tot['turn']) / n,
                    bce=tot['bce'] / n)

    for ep in range(args.epochs):
        map_mem.train()
        rng = np.random.default_rng(ep)
        order = rng.permutation(len(train))
        st_base = None
        map_state = None
        step = 0
        sums = dict(nav=0.0, bce=0.0, goal=0.0, move=0.0, turn=0.0)
        for g0 in range(0, len(order), args.bs):
            grp = [train[i] for i in order[g0:g0 + args.bs]]
            for b in iter_groups(grp, len(grp), args.seg_len, 1000 + ep * 100 + g0, label_cache):
                if args.max_steps and step >= args.max_steps:
                    break
                B = b['z0'].shape[0]
                if b['reset_group'] or st_base is None:
                    st_base = base.init_state(B, device=dev)
                    map_state = None
                z0 = b['z0'].to(dev)
                m0 = b['m0'].to(dev)
                h_s1 = b['h_s1'].to(dev).float()
                prox_d = b['prox_depth'].to(dev)
                prox_c = b['prox_conf'].to(dev)
                pa = b['prev_action'].to(dev)
                first = b['respawn'].to(dev)
                mf = b['match_first'].to(dev)
                life_reset = first | mf
                with torch.no_grad():
                    st_before = st_base
                    base_p, st_base_next, *_ = base.encode_s2_from_cache(
                        z0, m0, state=st_before, prev_actions=pa, first=first, match_first=mf,
                        collect_diag=False, prox=(prox_d, prox_c))
                mp = map_mem.forward_seq(prox_d, prox_c, pa, life_reset, state=map_state)
                map_state = mp['state'].detach()
                p_new = base_p.detach() + w_map(mp['feat'].float())
                trk_dm, trk_dt, trk_ema_new, trk_zm_new, _ = base.tracker_delta(p_new, z0, pa, st_before, life_reset)
                st_base_next.trk_ema = trk_ema_new.detach()
                st_base_next.trk_prev_zm = trk_zm_new.detach()
                st_base = st_base_next.detach() if hasattr(st_base_next, 'detach') else st_base_next
                tgt = b['action'].to(dev).long()
                valid = b['valid'].to(dev).float()
                mode = b['mode'].to(dev).long()
                lg = base.decode_logits(h_s1, p_pre=p_new, zero_plan=False, trk_dmove=trk_dm, trk_dturn=trk_dt,
                                        move_actions=tgt[..., 0])
                ce_m = F.cross_entropy(lg[..., :9].reshape(-1, 9), tgt[..., 0].reshape(-1),
                                       reduction='none', label_smoothing=0.02)
                ce_t = F.cross_entropy(lg[..., 9:24].reshape(-1, 15), tgt[..., 1].reshape(-1),
                                       reduction='none', label_smoothing=0.02)
                w = valid * (1.0 + args.search_w * (mode != 0).float())
                wf = w.reshape(-1)
                nav = ((ce_m + ce_t) * wf).sum() / wf.sum().clamp_min(1.0)
                eg = b['egomap16'].to(dev).float()
                bce_map = F.binary_cross_entropy_with_logits(mp['map_logits'].float(), eg, reduction='none')
                bce = (bce_map.mean(dim=(2, 3)) * valid).sum() / valid.sum().clamp_min(1.0)
                gm = (b['goal_ok'].to(dev) & b['valid'].to(dev)).float()
                ge = F.smooth_l1_loss(mp['goal'].float(), b['goal_sc'].to(dev).float(), reduction='none').sum(-1)
                gl = (ge * gm).sum() / gm.sum().clamp_min(1.0)
                loss = nav + args.map_w * bce + args.goal_w * gl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                step += 1
                sums['nav'] += float(nav.detach())
                sums['bce'] += float(bce.detach())
                sums['goal'] += float(gl.detach())
                sums['move'] += float((ce_m * wf).sum().detach() / wf.sum().clamp_min(1.0))
                sums['turn'] += float((ce_t * wf).sum().detach() / wf.sum().clamp_min(1.0))
                if step % 50 == 0:
                    print(f'ep{ep} {g0}/{len(order)} step{step} nav={sums["nav"]/step:.3f} '
                          f'move={sums["move"]/step:.3f} turn={sums["turn"]/step:.3f} '
                          f'bce={sums["bce"]/step:.3f} t={time.time()-t0:.0f}s', flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
            if args.max_steps and step >= args.max_steps:
                break
        print(f'epoch {ep} steps {step} ' + ' '.join(f'{k}={v/max(step,1):.4f}' for k, v in sums.items()) +
              f' t={time.time()-t0:.0f}s', flush=True)
        base_held = held_ce(False)
        adapted_held = held_ce(True)
        map_mem.train()
        print(f'epoch {ep} held base {base_held} adapted {adapted_held} t={time.time()-t0:.0f}s', flush=True)
        sd = {k: v.detach().cpu() for k, v in base.state_dict().items()}
        sd.update({'map_mem.' + k: v.detach().cpu() for k, v in map_mem.state_dict().items()})
        sd['w_map.weight'] = w_map.weight.detach().cpu()
        torch.save(dict(state=sd, memory=True, config=vars(args), epoch=ep), args.out)
        with open(args.report, 'w') as fh:
            json.dump(dict(config=vars(args), epoch=ep, train={k: v / max(step, 1) for k, v in sums.items()},
                           held_base=base_held, held_adapted=adapted_held,
                           step=step, seconds=time.time() - t0), fh, indent=1)
    print('saved', args.out, args.report, flush=True)


if __name__ == '__main__':
    main()
