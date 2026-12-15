"""Step 1a (V7 plan): head-only graft on frozen S2.

Trains ONLY head_move/move_embed/head_turn/head_fire/head_weapon on cached h_s1 + d_nav
(d_nav = w_nav(p_pre) from frozen 602k S2, produced by head_probe.py).
Inference-consistent move->turn: a_move = argmax(head_move(h_s1) + d_nav[:9]).
Per-mode weights + class weights per self-council memorandum.
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join('scripts', 'dm'))
from train_triloop_bc import CACHE_ROOT, SRC_ROOT, discover_items  # noqa: E402
from doomagent.dm.config import DM  # noqa: E402
from doomagent.dm.corticalloop_s3 import load_episode_labels  # noqa: E402
from doomagent.dm.model import load_model  # noqa: E402

CKPT = 'runs/dm/triloop_ppo/step_00602k.pt'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--dnav-root', default='data/dm_dnav')
    ap.add_argument('--out', default='runs/dm/triloop_headgraft/last.pt')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seg', type=int, default=256)
    ap.add_argument('--max-eps', type=int, default=0)
    ap.add_argument('--exclude-ds', default='h2_round0')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    roots = [(CACHE_ROOT, SRC_ROOT), ('data/dm_cache_scaling_fp16', 'data/dm_scaling')]
    items = discover_items(roots)
    ex = {s.strip() for s in a.exclude_ds.split(',') if s.strip()}
    items = [it for it in items if it['ds'] not in ex]
    # require d_nav file
    ok = []
    for it in items:
        dn = os.path.join(a.dnav_root, it['ds'], os.path.basename(it['cache']))
        if os.path.exists(dn):
            it['dnav'] = dn
            ok.append(it)
    items = ok
    if a.max_eps:
        items = items[:a.max_eps]
    print(f'head-graft items: {len(items)} episodes with d_nav', flush=True)

    model = load_model(a.ckpt, DM).to(dev).eval()
    model.route_off = True
    model.aim_on = False
    model.tracker_on = False
    # freeze everything except action heads
    for p in model.parameters():
        p.requires_grad_(False)
    for nm in ('head_move', 'move_embed', 'head_turn', 'head_fire', 'head_weapon'):
        mod = getattr(model, nm)
        mod.requires_grad_(True)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = None
    params = [p for p in model.parameters() if p.requires_grad]
    print('trainable params:', sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    fw = torch.tensor([1.0, 1.8], device=dev)
    ww = torch.tensor([1.0, 8.0], device=dev)
    t0 = time.time()
    for ep_i in range(a.epochs):
        model.train()
        order = np.random.default_rng(ep_i).permutation(len(items))
        sums = {}
        n_steps = 0
        for k, idx in enumerate(order):
            it = items[int(idx)]
            with np.load(it['cache']) as c:
                hs = np.asarray(c['h_s1'], dtype=np.float32)
            with np.load(it['dnav']) as dn:
                dnav = np.asarray(dn['d_nav'], dtype=np.float32)
            lbl = load_episode_labels(it)
            T = min(len(hs), len(dnav), len(lbl['action']))
            for s in range(0, T, a.seg):
                e = min(T, s + a.seg)
                h = torch.from_numpy(hs[s:e][None]).to(dev)
                dn = torch.from_numpy(dnav[s:e][None]).to(dev)
                act = torch.from_numpy(lbl['action'][s:e][None]).long().to(dev)
                mode = torch.from_numpy(lbl['mode'][s:e][None]).to(dev)
                w = torch.from_numpy(lbl['sample_weight'][s:e][None].astype(np.float32)).to(dev)
                lg_m = model.head_move(h) + dn[..., :9]
                a_m = lg_m.argmax(-1)
                lg_t = model.head_turn(torch.cat([h, model.move_embed(a_m)], dim=-1)) + dn[..., 9:24]
                lg_f = model.head_fire(h)
                lg_w = model.head_weapon(h)
                ce_m = F.cross_entropy(lg_m.reshape(-1, 9), act[..., 0].reshape(-1),
                                       reduction='none', label_smoothing=0.02)
                ce_t = F.cross_entropy(lg_t.reshape(-1, 15), act[..., 1].reshape(-1),
                                       reduction='none', label_smoothing=0.02)
                ce_f = F.cross_entropy(lg_f.reshape(-1, 2), act[..., 2].reshape(-1),
                                       weight=fw, reduction='none')
                ce_w = F.cross_entropy(lg_w.reshape(-1, 2), act[..., 3].reshape(-1),
                                       weight=ww, reduction='none')
                combat = (mode == 0)
                w_f_m = torch.where(combat, torch.tensor(1.0, device=dev), torch.tensor(0.05, device=dev))
                w_w_m = torch.where(combat, torch.tensor(0.5, device=dev), torch.tensor(1.5, device=dev))
                w_mt_m = torch.where(combat, torch.tensor(0.7, device=dev), torch.tensor(1.2, device=dev))
                wf = w.reshape(-1)
                num = (w_mt_m * (ce_m + ce_t) + w_f_m * ce_f + w_w_m * ce_w).reshape(-1) * wf
                den = (2.0 * w_mt_m + w_f_m + w_w_m).reshape(-1) * wf
                loss = num.sum() / den.sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                n_steps += 1
                acc = dict(loss=float(loss.detach()),
                           move=float((lg_m.argmax(-1) == act[..., 0]).float().mean()),
                           turn=float((lg_t.argmax(-1) == act[..., 1]).float().mean()),
                           fire=float((lg_f.argmax(-1) == act[..., 2]).float().mean()),
                           weapon=float((lg_w.argmax(-1) == act[..., 3]).float().mean()))
                for kk, vv in acc.items():
                    sums[kk] = sums.get(kk, 0.0) + vv
            if (k + 1) % 100 == 0:
                print(f'ep{ep_i} {k+1}/{len(items)} steps={n_steps} '
                      + ' '.join(f'{kk}={vv/max(n_steps,1):.3f}' for kk, vv in sums.items())
                      + f' t={time.time()-t0:.0f}s', flush=True)
        print(f'EPOCH {ep_i} done steps={n_steps} '
              + ' '.join(f'{kk}={vv/max(n_steps,1):.3f}' for kk, vv in sums.items())
              + f' t={time.time()-t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(state=model.state_dict(), memory=True, kind='headgraft', config=vars(a)), a.out)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
