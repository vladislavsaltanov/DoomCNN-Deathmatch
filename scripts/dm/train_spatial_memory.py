"""Offline prototype/trainer for SpatialMapMemory on cached TRILOOP episodes.

Uses existing cache (prox_depth/prox_conf) + source labels (egomap/goal/executed/first/pose),
no re-recording. Reports AUC for the centre 16x16 (comparable to the 16x16 model / WalkHeads),
plus the extended outer ring when --map-n > 16 (labels regenerated from NavGrid with
--egomap-nav), split by current-FOV visibility, plus goal-direction error.
"""
import argparse
import glob
import json
import os
import pickle
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from doomagent.dm.nav import NavGrid
from doomagent.dm.spatial import MAP_CELL, MAP_N, egomap_seq
from doomagent.dm.spatial_memory import SpatialMapMemory

CACHE_ROOT = 'data/dm_cache_scaling_fp16'
SRC_ROOT = 'data/dm_scaling'
SECTORS = 'data/dm_h1/sectors'
_NAV = {}


def _nav_for_variant(variant):
    mm = re.search(r'map(\d+)', str(variant).lower())
    if not mm:
        return None
    gk = 'map' + mm.group(1)
    if gk not in _NAV:
        p = os.path.join(SECTORS, gk + '.pkl')
        if not os.path.exists(p):
            return None
        with open(p, 'rb') as fh:
            _NAV[gk] = NavGrid(pickle.load(fh))
    return _NAV[gk]


def discover_items(cache_root, src_root, limit=0, datasets=''):
    keep = {d.strip() for d in datasets.split(',') if d.strip()}
    items = []
    for p in sorted(glob.glob(os.path.join(cache_root, '*', 'ep_*.npz'))):
        ds = os.path.basename(os.path.dirname(p))
        if keep and ds not in keep:
            continue
        src = os.path.join(src_root, ds, os.path.basename(p))
        if os.path.exists(src):
            items.append(dict(cache=p, npz=src, ds=ds))
    if limit:
        items = items[:limit]
    return items


def load_ep(item, map_n=MAP_N, cell=MAP_CELL, egomap_from_nav=False):
    z = np.load(item['cache'])
    depth = np.asarray(z['prox_depth'], dtype=np.float32)
    conf = np.asarray(z['prox_conf'], dtype=np.float32)
    z.close()
    with np.load(item['npz'], allow_pickle=False) as s:
        actions = np.asarray(s['actions'], dtype=np.int64)
        executed = np.asarray(s['executed'], dtype=np.int64) if 'executed' in s.files else actions
        first = np.asarray(s['first'], dtype=bool)
        pose = np.asarray(s['pose'], dtype=np.float64)
        goal = np.asarray(s['goal'], dtype=np.float64) if 'goal' in s.files else np.full((len(pose), 2), np.nan)
        T = len(first)
        if egomap_from_nav:
            variant = str(s['variant']) if 'variant' in s.files else ''
            nav = _nav_for_variant(variant)
            ego = (egomap_seq(nav, pose, map_n, cell).astype(np.float32) if nav is not None
                   else np.zeros((T, map_n, map_n), np.float32))
        else:
            ego = (np.asarray(s['egomap'], dtype=np.float32) if 'egomap' in s.files
                   else np.zeros((T, map_n, map_n), np.float32))
    prev_action = np.zeros_like(executed)
    if T > 1:
        prev_action[1:] = executed[:-1]
    ang = np.deg2rad(pose[:, 2] % 360.0)
    gdx, gdy = goal[:, 0] - pose[:, 0], goal[:, 1] - pose[:, 1]
    gfwd = gdx * np.cos(ang) + gdy * np.sin(ang)
    gleft = -gdx * np.sin(ang) + gdy * np.cos(ang)
    gdist = np.hypot(gfwd, gleft)
    gok = np.isfinite(goal).all(1) & (gdist > 1.0)
    gerr = np.degrees(np.arctan2(gleft, gfwd))
    gsc = np.stack([np.sin(np.deg2rad(gerr)), np.cos(np.deg2rad(gerr)), np.log1p(gdist)], 1).astype(np.float32)
    gsc[~gok] = 0.0
    return dict(depth=depth, conf=conf, prev_action=prev_action, first=first,
                egomap=ego, goal_sc=gsc, goal_ok=gok)


def iter_chunks(eps, seg_len, map_n=MAP_N):
    n_chunks = max(-(-len(ep['first']) // seg_len) for ep in eps)
    for c in range(n_chunks):
        s0 = c * seg_len
        B = len(eps)
        depth = np.zeros((B, seg_len, 16), np.float32)
        conf = np.zeros((B, seg_len, 16), np.float32)
        pa = np.zeros((B, seg_len, 4), np.int64)
        rst = np.zeros((B, seg_len), bool)
        ego = np.zeros((B, seg_len, map_n, map_n), np.float32)
        gsc = np.zeros((B, seg_len, 3), np.float32)
        gok = np.zeros((B, seg_len), bool)
        valid = np.zeros((B, seg_len), bool)
        for i, ep in enumerate(eps):
            T = len(ep['first'])
            n = max(0, min(s0 + seg_len, T) - s0)
            if n <= 0:
                continue
            sl = slice(s0, s0 + n)
            depth[i, :n] = ep['depth'][sl]
            conf[i, :n] = ep['conf'][sl]
            pa[i, :n] = ep['prev_action'][sl]
            rst[i, :n] = ep['first'][sl]
            rst[i, 0] = True  # start of every segment resets the map (matches no cross-chunk state)
            ego[i, :n] = ep['egomap'][sl]
            gsc[i, :n] = ep['goal_sc'][sl]
            gok[i, :n] = ep['goal_ok'][sl]
            valid[i, :n] = True
        yield dict(depth=torch.from_numpy(depth), conf=torch.from_numpy(conf), prev_action=torch.from_numpy(pa),
                   reset=torch.from_numpy(rst), egomap=torch.from_numpy(ego), goal_sc=torch.from_numpy(gsc),
                   goal_ok=torch.from_numpy(gok), valid=torch.from_numpy(valid))


@torch.no_grad()
def evaluate(model, items, dev, max_eps=40, map_n=MAP_N, cell=MAP_CELL, egomap_from_nav=False):
    model.eval()
    all_lg, all_y = [], []
    goal_err, goal_cos = [], []
    infov = model.in_fov.cpu().numpy()
    behind = np.zeros((map_n, map_n), bool)
    behind[map_n // 2:, :] = True
    for it in items[:max_eps]:
        ep = load_ep(it, map_n, cell, egomap_from_nav)
        d = torch.from_numpy(ep['depth'])[None].to(dev)
        c = torch.from_numpy(ep['conf'])[None].to(dev)
        pa = torch.from_numpy(ep['prev_action'])[None].to(dev)
        rst = torch.from_numpy(ep['first'])[None].to(dev)
        out = model.forward_seq(d, c, pa, rst)
        lg = out['map_logits'][0].float().cpu().numpy()
        all_lg.append(lg)
        all_y.append(ep['egomap'])
        g = out['goal'][0].float().cpu().numpy()
        ok = ep['goal_ok']
        if ok.any():
            gp = g[ok]
            gt = ep['goal_sc'][ok]
            # compare direction vectors only (sin/cos), ignore log-distance scale in cos
            vp = gp[:, :2] / np.maximum(np.linalg.norm(gp[:, :2], axis=1, keepdims=True), 1e-6)
            vt = gt[:, :2] / np.maximum(np.linalg.norm(gt[:, :2], axis=1, keepdims=True), 1e-6)
            goal_cos.append(float((vp * vt).sum(1).mean()))
            goal_err.append(float(np.degrees(np.arccos(np.clip((vp * vt).sum(1), -1, 1))).mean()))
    y = np.concatenate(all_y)  # (T_total, map_n, map_n)
    lg_all = np.concatenate(all_lg)
    s = 1.0 / (1.0 + np.exp(-lg_all)).astype(np.float32)
    T_tot, n = y.shape[0], y.shape[1]
    infov_b = np.broadcast_to(infov[None], (T_tot, n, n))
    behind_b = np.broadcast_to(behind[None], (T_tot, n, n))
    center = np.zeros((n, n), bool)
    if n <= 16:
        center[:] = True
    else:
        h = n // 2
        center[h - 8:h + 8, h - 8:h + 8] = True
    c_b = np.broadcast_to(center[None], (T_tot, n, n))
    masks = {
        'all': c_b,
        'infov': c_b & infov_b,
        'behind': c_b & behind_b,
        'out_fov': c_b & ~infov_b,
    }
    if not center.all():
        outer = np.broadcast_to((~center)[None], (T_tot, n, n))
        masks.update({
            'outer_all': outer,
            'outer_infov': outer & infov_b,
            'outer_behind': outer & behind_b,
            'outer_out_fov': outer & ~infov_b,
        })
    res = {}
    yb, sb = y.reshape(-1), s.reshape(-1)
    for name, m in masks.items():
        mm = m.reshape(-1)
        if yb[mm].min() == yb[mm].max():
            continue
        res[name] = round(float(roc_auc_score(yb[mm], sb[mm])), 4)
    # pooled 8x8 target over the centre 16x16 (same definition as the 16x16 model)
    h = n // 2
    yc = y[:, h - 8:h + 8, h - 8:h + 8] if n > 16 else y
    lc = lg_all[:, h - 8:h + 8, h - 8:h + 8] if n > 16 else lg_all
    y8 = (yc.reshape(-1, 8, 2, 8, 2).mean(axis=(2, 4)) > 0.5).astype(np.float32).reshape(-1)
    if y8.min() != y8.max():
        s8 = lc.reshape(-1, 8, 2, 8, 2).mean(axis=(2, 4)).reshape(-1)
        res['pooled8x8'] = round(float(roc_auc_score(y8, s8)), 4)
    if goal_cos:
        res['goal_cos'] = round(float(np.mean(goal_cos)), 4)
        res['goal_err_deg'] = round(float(np.mean(goal_err)), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seg-len', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--map-n', type=int, default=MAP_N)
    ap.add_argument('--cell', type=float, default=MAP_CELL)
    ap.add_argument('--vin-iters', type=int, default=4)
    ap.add_argument('--datasets', default='', help='comma allowlist of cache dataset names, e.g. obs')
    ap.add_argument('--egomap-nav', action='store_true', help='regenerate egomap labels from NavGrid for --map-n/--cell')
    ap.add_argument('--limit', type=int, default=0, help='limit number of episodes (debug)')
    ap.add_argument('--held-max', type=int, default=40)
    ap.add_argument('--goal-w', type=float, default=0.1)
    ap.add_argument('--max-chunks', type=int, default=0)
    ap.add_argument('--out', default='runs/dm/spatial_memory/last.pt')
    ap.add_argument('--report', default='reports/dm/spatial_memory_offline.json')
    args = ap.parse_args()
    egomap_from_nav = bool(args.egomap_nav or args.map_n != MAP_N or args.cell != MAP_CELL)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.dirname(args.report):
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = discover_items(CACHE_ROOT, SRC_ROOT, args.limit, args.datasets)
    held, train = [], []
    for i, it in enumerate(items):
        (held if i % 10 == 9 else train).append(it)
    print(f'items {len(items)} train {len(train)} held {len(held)} egomap_nav={egomap_from_nav}', flush=True)
    model = SpatialMapMemory(hidden=args.hidden, d_loop=128, vin_iters=args.vin_iters,
                             map_n=args.map_n, cell=args.cell).to(dev)
    print(f'params {sum(p.numel() for p in model.parameters())}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    t0 = time.time()
    for ep_i in range(args.epochs):
        model.train()
        rng = np.random.default_rng(ep_i)
        order = rng.permutation(len(train))
        step = 0
        run = dict(loss=0.0, bce=0.0, goal=0.0)
        for g0 in range(0, len(order), args.bs):
            grp = [train[i] for i in order[g0:g0 + args.bs]]
            eps = [load_ep(it, args.map_n, args.cell, egomap_from_nav) for it in grp]
            for ch in iter_chunks(eps, args.seg_len, args.map_n):
                if args.max_chunks and step >= args.max_chunks:
                    break
                d = ch['depth'].to(dev)
                c = ch['conf'].to(dev)
                pa = ch['prev_action'].to(dev)
                rst = ch['reset'].to(dev)
                out = model.forward_seq(d, c, pa, rst)
                valid = ch['valid'].to(dev).float()
                lg = out['map_logits'].float()
                tgt = ch['egomap'].to(dev).float()
                bce_map = F.binary_cross_entropy_with_logits(lg, tgt, reduction='none')
                bce = (bce_map * valid[:, :, None, None]).sum() / (
                    valid.sum() * args.map_n * args.map_n).clamp_min(1.0)
                g_ok = (ch['goal_ok'].to(dev) & ch['valid'].to(dev)).float()
                g_err = F.smooth_l1_loss(out['goal'].float(), ch['goal_sc'].to(dev).float(), reduction='none').sum(-1)
                gl = (g_err * g_ok).sum() / g_ok.sum().clamp_min(1.0)
                loss = bce + args.goal_w * gl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
                for k, v in (('loss', loss), ('bce', bce), ('goal', gl)):
                    run[k] += float(v.detach())
                if step % 25 == 0:
                    print(f'ep{ep_i} {g0}/{len(order)} step{step} loss={run["loss"]/step:.4f} '
                          f'bce={run["bce"]/step:.4f} t={time.time()-t0:.0f}s', flush=True)
            if args.max_chunks and step >= args.max_chunks:
                break
        metrics = evaluate(model, held, dev, max_eps=args.held_max, map_n=args.map_n,
                           cell=args.cell, egomap_from_nav=egomap_from_nav)
        print(f'epoch {ep_i} steps {step} train_loss {run["loss"]/max(step,1):.4f} held {metrics} '
              f't={time.time()-t0:.0f}s', flush=True)
        torch.save(dict(state=model.state_dict(), hidden=args.hidden, map_n=args.map_n, cell=args.cell,
                        vin_iters=args.vin_iters, epoch=ep_i, metrics=metrics), args.out)
        with open(args.report, 'w') as f:
            json.dump(dict(config=vars(args), epoch=ep_i, held=metrics,
                           train_loss=run['loss'] / max(step, 1), seconds=time.time() - t0), f, indent=1)
    print('saved', args.out, args.report, flush=True)


if __name__ == '__main__':
    main()
