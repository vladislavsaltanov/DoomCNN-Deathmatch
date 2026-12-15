"""Stage A TRILOOP BC on rebuilt cache: frozen H2+H1 tracts, train loop/memory/
tokenizer/heads (Stage3 loss v1 recipe) + walkability heads per pass with small
divergence regularizer. Offline bars: held bc_nav + fusion AUC definitions (audit).
-> runs/dm/triloop_bc/last.pt, reports/dm/TRILOOP_stageA_offline.json"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop, D_LOOP
from doomagent.dm.corticalloop_s3 import (Stage3Config, Stage3Heads, compute_stage3_loss,
                                          load_cached_episode, load_episode_labels, preload_labels)
from doomagent.dm.corticalloop_s3 import _pad_chunk as s3_pad_chunk

CACHE_ROOT = 'data/dm_cache_triloop_fp16'
SRC_ROOT = 'data/dm'
H2_CKPT = 'runs/dm/h2_vision/last.pt'
H1_CKPT = 'runs/dm/h1_proximity/last.pt'


def discover_items(roots=None):
    items = []
    roots = roots or [(CACHE_ROOT, SRC_ROOT)]
    for croot, sroot in roots:
        for cache_p in sorted(glob.glob(os.path.join(croot, '*', 'ep_*.npz'))):
            ds = os.path.basename(os.path.dirname(cache_p))
            src = os.path.join(sroot, ds, os.path.basename(cache_p))
            if os.path.exists(src):
                items.append(dict(npz=src, cache=cache_p, weight=1.0, ds=ds))
    return items


ROUTE_ROOT = 'data/dm_route_labels'


def load_full(item, label_cache=None):
    ep = load_cached_episode(item, label_cache=label_cache)
    with np.load(item['cache']) as c:
        ep['prox_depth'] = np.asarray(c['prox_depth'], dtype=np.float32)
        ep['prox_conf'] = np.asarray(c['prox_conf'], dtype=np.float32)
    with np.load(item['npz']) as s:
        ep['egomap16'] = (np.asarray(s['egomap'], dtype=np.float32) if 'egomap' in s.files
                          else np.zeros((len(ep['action']), 16, 16), np.float32))
    ds = os.path.basename(os.path.dirname(item['cache']))
    rp = os.path.join(ROUTE_ROOT, ds, os.path.basename(item['cache']) + '.npy')  # labels saved as <ep>.npz.npy
    T = len(ep['action'])
    if os.path.exists(rp):
        rl = np.load(rp)
        ep['route_dir'] = rl[:, 0].astype(np.int64)
        ep['route_dist'] = rl[:, 1].astype(np.int64)
    else:
        ep['route_dir'] = np.full(T, -1, np.int64)
        ep['route_dist'] = np.full(T, -1, np.int64)
    return ep


def pad_chunk(ep, start, seg_len, is_chunk0):
    out = s3_pad_chunk(ep, start, seg_len, is_chunk0)
    T = len(ep['action'])
    out['prox_depth'] = np.zeros((seg_len, 16), np.float32)
    out['prox_conf'] = np.zeros((seg_len, 16), np.float32)
    out['route_dir'] = np.full((seg_len,), -1, np.int64)
    out['route_dist'] = np.full((seg_len,), -1, np.int64)
    out['mode'] = np.zeros((seg_len,), np.int64)
    out['goal_sc'] = np.zeros((seg_len, 3), np.float32)
    out['goal_ok'] = np.zeros((seg_len,), bool)
    out['egomap16'] = np.zeros((seg_len, 16, 16), np.float32)
    n = max(0, min(start + seg_len, T) - start)
    if n > 0:
        out['prox_depth'][:n] = ep['prox_depth'][start:start + n]
        out['prox_conf'][:n] = ep['prox_conf'][start:start + n]
        out['route_dir'][:n] = ep['route_dir'][start:start + n]
        out['route_dist'][:n] = ep['route_dist'][start:start + n]
        out['mode'][:n] = ep.get('mode', np.zeros(T, np.int64))[start:start + n]
        out['goal_sc'][:n] = ep.get('goal_sc', np.zeros((T, 3), np.float32))[start:start + n]
        out['goal_ok'][:n] = ep.get('goal_ok', np.zeros(T, bool))[start:start + n]
        out['egomap16'][:n] = ep.get('egomap16', np.zeros((T, 16, 16), np.float32))[start:start + n]
    return out


def iter_groups(items, batch_size, seg_len, seed, label_cache):
    rng = np.random.default_rng(seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    for g0 in range(0, len(order), batch_size):
        grp = order[g0:g0 + batch_size]
        while len(grp) < batch_size:
            grp.append(grp[-1])
        eps = [load_full(items[i], label_cache) for i in grp]
        n_chunks = max(1, max(-(-len(ep['action']) // seg_len) for ep in eps))
        for c in range(n_chunks):
            chunks = [pad_chunk(ep, c * seg_len, seg_len, c == 0) for ep in eps]
            batch = {k: torch.from_numpy(np.stack([ch[k] for ch in chunks], 0)) for k in chunks[0]}
            batch['reset_group'] = (c == 0)
            yield batch


class WalkHeads(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.h = torch.nn.ModuleList([torch.nn.Linear(D_LOOP, 64) for _ in range(3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--div-w', type=float, default=0.1)
    ap.add_argument('--branch-drop-p', type=float, default=0.25)
    ap.add_argument('--init-from-full', default='', help='full triloop ckpt to continue from (DAgger fine-tune)')
    ap.add_argument('--stuck-weight', type=float, default=1.0, help='extra loss weight multiplier on pos_stuck steps')
    ap.add_argument('--stk-eps', type=float, default=None, help='calibrated stuck-counter delta threshold')
    ap.add_argument('--route-w', type=float, default=0.0, help='R1 route-loss weight (dir CE + 0.5 dist CE)')
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--exclude-ds', default='', help='comma list of cache dirs to exclude (e.g. h2_round0)')
    ap.add_argument('--extra-cache-root', default='', help='comma list cache_root=src_root pairs, e.g. data/dm_cache_scaling_fp16=data/dm_scaling')
    ap.add_argument('--unfreeze-heads', action='store_true', help='BC: unfreeze head_move/move_embed/head_turn/head_fire/head_weapon')
    ap.add_argument('--bc-heads-w', type=float, default=0.0, help='BC loss weight on policy-head CE')
    ap.add_argument('--bc-mode-w', action='store_true', help='per-mode head loss weights (search/combat)')
    ap.add_argument('--fire-cw', type=float, default=1.8, help='class weight for fire=1 in head CE')
    ap.add_argument('--weapon-cw', type=float, default=8.0, help='class weight for weapon=1 in head CE')
    ap.add_argument('--aux-mode-w', type=float, default=0.0, help='aux mode-CE weight on p_pre (training-only head)')
    ap.add_argument('--aux-goal-w', type=float, default=0.0, help='aux goal-dir/dist SmoothL1 weight on p_pre (training-only head)')
    ap.add_argument('--spatial-map', action='store_true', help='enable SpatialMapMemory + VIN planner (direction 2)')
    ap.add_argument('--spatial-map-init', default='', help='initialize map_mem from standalone SpatialMapMemory checkpoint')
    ap.add_argument('--spatial-map-w', type=float, default=0.25, help='aux egomap16 BCE weight on map_mem readout')
    ap.add_argument('--spatial-goal-w', type=float, default=0.05, help='aux goal SmoothL1 weight on map_mem readout')
    ap.add_argument('--out', default='runs/dm/triloop_bc')
    ap.add_argument('--report', default='reports/dm/TRILOOP_stageA_offline.json')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    roots = [(CACHE_ROOT, SRC_ROOT)]
    if args.extra_cache_root:
        for pair in args.extra_cache_root.split(','):
            if '=' in pair:
                c, s = pair.split('=', 1)
                roots.append((c.strip(), s.strip()))
    items = discover_items(roots)
    if args.exclude_ds:
        _ex = {s.strip() for s in args.exclude_ds.split(',') if s.strip()}
        items = [it for it in items if it['ds'] not in _ex]
        print(f'excluded ds {_ex}: {len(items)} eps left', flush=True)
    held_items, train_items = [], []
    by_ds = {}
    for it in items:
        by_ds.setdefault(it['ds'], []).append(it)
    for ds, lst in by_ds.items():
        for i, it in enumerate(lst):
            (held_items if i % 10 == 9 else train_items).append(it)
    print(f'train eps {len(train_items)} held eps {len(held_items)}', flush=True)
    label_cache = preload_labels(train_items + held_items)

    if args.init_from_full:
        from doomagent.dm.model import load_model
        model = load_model(args.init_from_full, DM)
        print(f'init-from-full {args.init_from_full} (fuse proj padded by load shim)', flush=True)
    else:
        model = CorticalLoop(DM, aux=True, loop_variant='triloop', spatial_map_on=args.spatial_map)
        h2 = torch.load(H2_CKPT, map_location='cpu')
        miss, unexp = model.load_state_dict(h2['state'], strict=False)
        assert not unexp
        model.proximity.load_state_dict(torch.load(H1_CKPT, map_location='cpu')['state'], strict=True)
    if args.spatial_map and args.spatial_map_init:
        sm = torch.load(args.spatial_map_init, map_location='cpu')
        sm_state = sm['state'] if 'state' in sm else sm
        model.map_mem.load_state_dict(sm_state)
        print(f'spatial_map_init {args.spatial_map_init}', flush=True)
    if args.stk_eps is not None:
        model.loop.stk_eps.fill_(float(args.stk_eps))
        print(f'stk_eps set to {args.stk_eps}', flush=True)
    model = model.to(dev)
    model.branch_drop_p = float(args.branch_drop_p)
    frozen = model.freeze_system1()
    if args.unfreeze_heads:
        for nm in ('head_move', 'move_embed', 'head_turn', 'head_fire', 'head_weapon'):
            mod = getattr(model, nm, None)
            if mod is not None:
                mod.requires_grad_(True)
        print('unfroze action heads for BC', flush=True)
    if args.bc_heads_w > 0:
        model.route_off = True  # BC head CE: no route conditioning path
    for p in model.proximity.parameters():
        p.requires_grad = False
    heads = Stage3Heads(d_loop=D_LOOP).to(dev)
    walk = WalkHeads().to(dev)
    mode_head = torch.nn.Linear(D_LOOP, 5).to(dev) if args.aux_mode_w > 0 else None
    goal_head = torch.nn.Linear(D_LOOP, 3).to(dev) if args.aux_goal_w > 0 else None
    extra = []
    if mode_head is not None:
        extra += list(mode_head.parameters())
    if goal_head is not None:
        extra += list(goal_head.parameters())
    params = [p for p in list(model.parameters()) + list(heads.parameters()) + list(walk.parameters()) + extra
              if p.requires_grad]
    print(f'trainable {sum(p.numel() for p in params)/1e6:.2f}M frozenS1={len(frozen)}', flush=True)
    cfg = Stage3Config(memory_forcing=True, epochs=args.epochs, batch_size=args.bs, lr=args.lr,
                       plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0,
                       egomap_w=0.25, seed=0)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=cfg.weight_decay)
    est_steps = max(100, args.epochs * (len(train_items) // args.bs) * (-(-1050 // cfg.seg_len)) // cfg.grad_accum)
    warmup = max(10, est_steps // 20)

    def _lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(est_steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    s1_rng = torch.Generator(device=dev).manual_seed(202)
    t0 = time.time()

    def walk_loss(readouts, batch, keep_v, keep_p):
        # readouts (B,T,3,D) = [vision, prox, fused]; egomap8 targets; masked BCE per branch.
        # Branch-dropout-aware (minimax audit): dropped rows excluded from that branch's
        # loss; hinge compares passes only on rows where BOTH branches were kept.
        # Hinge: penalize only if fused is WORSE than best single branch.
        tgt = batch['egomap8'].float()
        m = (batch['egomap_ok'] & batch['valid']).float()
        B, T = m.shape
        keeps = [keep_v.view(B, T).float(), keep_p.view(B, T).float(), torch.ones_like(m)]
        losses, row_losses = [], []
        for k in range(3):
            lg = walk.h[k](readouts[:, :, k])
            per = F.binary_cross_entropy_with_logits(lg, tgt, reduction='none').mean(dim=-1)  # (B,T)
            row_losses.append(per)
            mk = m * keeps[k]
            losses.append((per * mk).sum() / mk.sum().clamp_min(1.0))
        both = m * keeps[0] * keeps[1]
        hl = [(row_losses[k] * both).sum() / both.sum().clamp_min(1.0) for k in range(3)]
        hinge = torch.relu(hl[2] - torch.minimum(hl[0], hl[1]))
        return sum(losses) / 3.0 + args.div_w * hinge, float(hinge.detach())

    for ep in range(args.epochs):
        model.train(); heads.train(); walk.train()
        sums, steps = {}, 0
        st = None
        opt.zero_grad(set_to_none=True)
        for b in iter_groups(train_items, args.bs, cfg.seg_len, cfg.seed + ep, label_cache):
            if b['reset_group'] or st is None:
                st = model.init_state(args.bs, device=dev)
            else:
                st = st.detach()
            z0 = b['z0'].to(dev); m0 = b['m0'].to(dev); h_s1 = b['h_s1'].to(dev)
            b_dev = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()
                     if k not in ('z0', 'm0', 'h_s1', 'reset_group', 'prox_depth', 'prox_conf')}
            prox = (b['prox_depth'].to(dev), b['prox_conf'].to(dev))
            p_pre, st, *_ = model.encode_s2_from_cache(
                z0, m0, state=st, prev_actions=b_dev['prev_action'], first=b_dev['respawn'],
                match_first=b_dev['match_first'], collect_diag=False, prox=prox)
            st = st.detach()
            if args.stuck_weight != 1.0 and 'pos_stuck' in b_dev:
                b_dev['sample_weight'] = b_dev['sample_weight'] * (
                    1.0 + (args.stuck_weight - 1.0) * b_dev['pos_stuck'].float())
            loss, met = compute_stage3_loss(model, heads, h_s1, p_pre, b_dev, cfg, rng=s1_rng)
            if args.bc_heads_w > 0:
                lg_h = model.decode_logits(h_s1.float(), p_pre=p_pre, zero_plan=False)
                tgt = b_dev['action'].long()
                w_h = b_dev['sample_weight'].float() * b_dev['valid'].float()
                if args.stuck_weight != 1.0 and 'pos_stuck' in b_dev:
                    w_h = w_h * (1.0 + (args.stuck_weight - 1.0) * b_dev['pos_stuck'].float())
                ce_m = F.cross_entropy(lg_h[..., :9].reshape(-1, 9), tgt[..., 0].reshape(-1),
                                       reduction='none', label_smoothing=0.02)
                ce_t = F.cross_entropy(lg_h[..., 9:24].reshape(-1, 15), tgt[..., 1].reshape(-1),
                                       reduction='none', label_smoothing=0.02)
                fw = torch.tensor([1.0, float(args.fire_cw)], device=dev, dtype=torch.float32)
                ww = torch.tensor([1.0, float(args.weapon_cw)], device=dev, dtype=torch.float32)
                ce_f = F.cross_entropy(lg_h[..., 24:26].reshape(-1, 2), tgt[..., 2].reshape(-1),
                                       weight=fw, reduction='none')
                ce_w = F.cross_entropy(lg_h[..., 26:28].reshape(-1, 2), tgt[..., 3].reshape(-1),
                                       weight=ww, reduction='none')
                if args.bc_mode_w:
                    m = b_dev.get('mode')
                    if m is not None:
                        m = m.long()
                        combat = (m == 0)
                        search = (m == 1) | (m == 2) | (m == 3) | (m == 4)
                        w_f_m = torch.where(combat, torch.tensor(1.0, device=dev),
                                            torch.tensor(0.05, device=dev))
                        w_w_m = torch.where(combat, torch.tensor(0.5, device=dev),
                                            torch.tensor(1.5, device=dev))
                        w_mt_m = torch.where(combat, torch.tensor(0.7, device=dev),
                                             torch.where(search, torch.tensor(1.2, device=dev),
                                                         torch.tensor(1.0, device=dev)))
                    else:
                        w_f_m = w_w_m = torch.ones_like(w_h)
                        w_mt_m = torch.ones_like(w_h)
                else:
                    w_f_m = w_w_m = torch.ones_like(w_h)
                    w_mt_m = torch.ones_like(w_h)
                wf = w_h.reshape(-1)
                w_mt_f, w_f_f, w_w_f = w_mt_m.reshape(-1), w_f_m.reshape(-1), w_w_m.reshape(-1)
                num = (w_mt_f * (ce_m + ce_t) + w_f_f * ce_f + w_w_f * ce_w) * wf
                den = (2.0 * w_mt_f + w_f_f + w_w_f) * wf
                hl = num.sum() / den.sum().clamp_min(1.0)
                loss = loss + args.bc_heads_w * hl
                met['bc_heads'] = float(hl.detach())
            if mode_head is not None:
                ml = mode_head(p_pre.float())
                mce = F.cross_entropy(ml.reshape(-1, 5), b_dev['mode'].long().reshape(-1),
                                      reduction='none', label_smoothing=0.05).view_as(b_dev['valid'].float())
                vm = b_dev['valid'].float()
                al = (mce * vm).sum() / vm.sum().clamp_min(1.0)
                loss = loss + args.aux_mode_w * al
                met['aux_mode'] = float(al.detach())
            if goal_head is not None:
                gl = goal_head(p_pre.float())
                gm = (b_dev['goal_ok'] & b_dev['valid']).float()
                ge = F.smooth_l1_loss(gl, b_dev['goal_sc'].float(), reduction='none').sum(-1)
                ag = (ge * gm).sum() / gm.sum().clamp_min(1.0)
                loss = loss + args.aux_goal_w * ag
                met['aux_goal'] = float(ag.detach())
            if args.spatial_map and model.last_map_logits is not None:
                vm = b_dev['valid'].float()
                smap = F.binary_cross_entropy_with_logits(
                    model.last_map_logits.float(), b_dev['egomap16'].float(), reduction='none')
                smap = (smap.mean(dim=(2, 3)) * vm).sum() / vm.sum().clamp_min(1.0)
                sgm = (b_dev['goal_ok'] & b_dev['valid']).float()
                sge = (F.smooth_l1_loss(model.last_map_goal.float(), b_dev['goal_sc'].float(),
                                        reduction='none').sum(-1) * sgm).sum() / sgm.sum().clamp_min(1.0)
                loss = loss + args.spatial_map_w * smap + args.spatial_goal_w * sge
                met['map_bce'] = float(smap.detach())
                met['map_goal'] = float(sge.detach())
            _kv, _kp = model.loop._last_branch_mask
            wl, divv = walk_loss(model.last_p_pre_all, b_dev, _kv, _kp)
            loss = loss + wl
            if args.route_w > 0:
                _dl, _tl = model.route_logits(p_pre)
                _vm = b_dev['valid'] & (b_dev['route_dir'] >= 0)
                _ce_d = F.cross_entropy(_dl.reshape(-1, 16), b_dev['route_dir'].clamp(0, 15).reshape(-1),
                                        reduction='none').view_as(b_dev['valid'].float())
                _ce_t = F.cross_entropy(_tl.reshape(-1, 4), b_dev['route_dist'].clamp(0, 3).reshape(-1),
                                        reduction='none').view_as(b_dev['valid'].float())
                _mf = _vm.float()
                _rloss = ((_ce_d * _mf).sum() / _mf.sum().clamp_min(1.0)
                          + 0.5 * (_ce_t * _mf).sum() / _mf.sum().clamp_min(1.0))
                loss = loss + args.route_w * _rloss
                met['route'] = float(_rloss.detach())
            (loss / float(cfg.grad_accum)).backward()
            steps += 1
            for k, v in met.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            sums['walk'] = sums.get('walk', 0.0) + float(wl.detach())
            sums['hinge'] = sums.get('hinge', 0.0) + divv
            if steps % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if args.max_steps and steps >= args.max_steps:
                break
            if steps % 200 == 0:
                print(f"ep{ep} step{steps} bc_nav={met.get('bc_nav', float('nan')):.3f} "
                      f"walk={float(wl.detach()):.3f} div={divv:.4f} t={time.time()-t0:.0f}s", flush=True)
        if steps % cfg.grad_accum:
            torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        print(f"epoch {ep} " + ' '.join(f'{k}={v/max(steps,1):.3f}' for k, v in
              sorted(sums.items()) if k in ('bc_nav', 'bc_heads', 'aux_mode', 'aux_goal', 'walk', 'hinge', 'bc', 'ttt',
                                            'map_bce', 'map_goal')) +
              f" steps={steps} t={time.time()-t0:.0f}s", flush=True)
        torch.save(dict(state=model.state_dict(), memory=True, walk_heads=walk.state_dict(),
                        config=vars(args), epoch=ep), os.path.join(args.out, 'last.pt'))
        if args.max_steps:
            break

    # ---- offline bars on held items ----
    model.eval(); walk.eval(); heads.eval()
    bc_vals, walk_data = [], {k: ([], []) for k in ('p1', 'p2', 'p3', 'fusion12', 'prox_off_p3', 'vision_off_p3')}
    with torch.no_grad():
        for it in held_items:
            epd = load_full(it, label_cache)
            T = len(epd['action'])
            for mode in ('full', 'prox_off', 'vision_off'):
                st = model.init_state(1, device=dev)
                for s in range(0, T, 128):
                    e = min(s + 128, T)
                    ch = pad_chunk(epd, s, 128, s == 0)
                    bt = {k: torch.from_numpy(v[None]).to(dev) for k, v in ch.items()}
                    prox = (bt['prox_depth'], bt['prox_conf'])
                    p_pre, st, *_ = model.encode_s2_from_cache(
                        bt['z0'], bt['m0'], state=st, prev_actions=bt['prev_action'],
                        first=bt['respawn'], match_first=bt['match_first'], collect_diag=False,
                        prox=prox,
                        branch_off=('prox' if mode == 'prox_off' else
                                    'vision' if mode == 'vision_off' else None))
                    st = st.detach()
                    if mode == 'full':
                        ro = model.last_p_pre_all  # (1,Tc,3,D)
                        tgt = bt['egomap8'][0]; ok = (bt['egomap_ok'][0] & bt['valid'][0]).cpu().numpy()
                        pr = [torch.sigmoid(walk.h[k](ro[0, :, k])).cpu().numpy() for k in range(3)]
                        for name, arr in (('p1', pr[0]), ('p2', pr[1]), ('p3', pr[2]),
                                          ('fusion12', 0.5 * (pr[0] + pr[1]))):
                            walk_data[name][0].append(arr[ok]); walk_data[name][1].append(tgt.cpu().numpy()[ok])
                        if s == 0:
                            b_dev = {k: v for k, v in bt.items() if k not in ('prox_depth', 'prox_conf')}
                            _, met = compute_stage3_loss(model, heads, bt['h_s1'], p_pre, b_dev, cfg, rng=s1_rng)
                            if 'bc_nav' in met:
                                bc_vals.append(float(met['bc_nav']))
                    elif mode == 'prox_off':
                        ro = model.last_p_pre_all
                        tgt = bt['egomap8'][0]; ok = (bt['egomap_ok'][0] & bt['valid'][0]).cpu().numpy()
                        walk_data['prox_off_p3'][0].append(
                            torch.sigmoid(walk.h[2](ro[0, :, 2])).cpu().numpy()[ok])
                        walk_data['prox_off_p3'][1].append(tgt.cpu().numpy()[ok])
                    else:
                        ro = model.last_p_pre_all
                        tgt = bt['egomap8'][0]; ok = (bt['egomap_ok'][0] & bt['valid'][0]).cpu().numpy()
                        walk_data['vision_off_p3'][0].append(
                            torch.sigmoid(walk.h[2](ro[0, :, 2])).cpu().numpy()[ok])
                        walk_data['vision_off_p3'][1].append(tgt.cpu().numpy()[ok])

    def auc_of(name):
        p = np.concatenate(walk_data[name][0]).ravel()
        y = (np.concatenate(walk_data[name][1]).ravel() >= 0.5).astype(int)  # pooled fractions -> cells
        return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None

    aucs = {k: auc_of(k) for k in walk_data}
    fusion_gain_audit = None
    if aucs['p3'] is not None and aucs['prox_off_p3'] is not None and aucs['vision_off_p3'] is not None:
        fusion_gain_audit = aucs['p3'] - max(aucs['prox_off_p3'], aucs['vision_off_p3'])
    fusion_gain_plantext = None
    if aucs['fusion12'] is not None:
        fusion_gain_plantext = aucs['fusion12'] - max(aucs['p1'], aucs['p2'])
    report = dict(config=vars(args), held_bc_nav_firstchunk=float(np.mean(bc_vals)) if bc_vals else None,
                  bc_nav_ref_v1=1.95, walk_aucs=aucs,
                  fusion_gain_audit_def=fusion_gain_audit, fusion_gain_plantext_def=fusion_gain_plantext,
                  bars=dict(bc_nav_within_005=(abs((float(np.mean(bc_vals)) if bc_vals else 99) - 1.95) <= 0.05
                                                if bc_vals else None),
                            fusion_audit_ge_005=(fusion_gain_audit is not None and fusion_gain_audit >= 0.05)))
    with open(args.report, 'w') as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
