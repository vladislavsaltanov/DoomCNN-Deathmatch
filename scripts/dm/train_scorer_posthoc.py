"""Phase B post-hoc scorer training (Ouro Stage II analog): freeze everything except
score_head / stuck_head / score_stuck_mix of a delib checkpoint, train them on stationary
targets (argmin-CE slots of the FROZEN slot population + pos_stuck BCE) over dagger+orig mix.
Loss reuses compute_stage3_loss with MF/chunk weights zeroed (random heads would poison grad);
selected-plan BC + score CE + balance + stuck BCE are the operative terms.

  python scripts/dm/train_scorer_posthoc.py --init runs/dm/corticalloop_delib/dagger_mem.pt \
      --out runs/dm/corticalloop_delib/dagger_mem_posthoc.pt
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json
import os as _os
import shutil

import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import D_LOOP
from doomagent.dm.corticalloop_s3 import (
    Stage3Config, Stage3Heads, build_s3_splits, compute_stage3_loss, iter_episode_groups, preload_labels,
)
from doomagent.dm.model import load_model, save_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dagger-data', default='data/dm/dagger_v1')
    ap.add_argument('--dagger-cache', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1')
    ap.add_argument('--dagger-weight', type=float, default=2.0)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_items, _ = build_s3_splits()
    dagger_items = []
    for p in sorted(glob.glob(_os.path.join(args.dagger_data, 'ep_*.npz'))):
        cpath = _os.path.join(args.dagger_cache, _os.path.basename(p))
        if not _os.path.exists(cpath):
            raise FileNotFoundError(f'Missing dagger cache file: {cpath}')
        dagger_items.append({'npz': p, 'cache': cpath, 'dir': 'dagger_v1', 'weight': float(args.dagger_weight)})
    mix = dagger_items + train_items
    label_cache = preload_labels(mix)
    print(f'posthoc mix: dagger={len(dagger_items)} orig={len(train_items)}', flush=True)

    model = load_model(args.init, DM, contractive_mode='delib').to(dev)
    assert model.loop.contractive_mode == 'delib'
    model.zero_plan = False
    model.collect_diag = False
    model.every_depth = False
    for p_ in model.parameters():
        p_.requires_grad_(False)
    scorer_params = []
    for sub in (model.loop.score_head, model.loop.stuck_head):
        for p_ in sub.parameters():
            p_.requires_grad_(True)
            scorer_params.append(p_)
    model.loop.score_stuck_mix.requires_grad_(True)
    scorer_params.append(model.loop.score_stuck_mix)
    print(f'trainable scorer params: {sum(p.numel() for p in scorer_params)}', flush=True)

    heads = Stage3Heads(d_loop=D_LOOP).to(dev)
    for p_ in heads.parameters():
        p_.requires_grad_(False)
    cfg = Stage3Config(memory_forcing=False, epochs=args.epochs, seed=args.seed, lr=float(args.lr),
                       plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0,
                       aux_chunk_w=0.0, mf_quad_w=0.0, mf_stuck_w=0.0, mf_lc_w=0.0,
                       contractive_mode='delib', deliberative=True, contract_w=0.0,
                       mem_distill_w=0.0, random_k_max=8)
    opt = torch.optim.AdamW(scorer_params, lr=float(args.lr), weight_decay=0.0)
    rng = torch.Generator(device=dev).manual_seed(args.seed + 202)
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()  # train mode enables delib stash; params are frozen except scorer
        st, sums, steps = None, {}, 0
        for b in iter_episode_groups(mix, batch_size=cfg.batch_size, seg_len=cfg.seg_len,
                                     seed=cfg.seed + ep, label_cache=label_cache):
            if b['reset_group'] or st is None:
                st = model.init_state(cfg.batch_size, device=dev)
            else:
                st = st.detach()
            z0 = b['z0'].to(dev); m0 = b['m0'].to(dev); h_s1 = b['h_s1'].to(dev)
            b_dev = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()
                     if k not in ('z0', 'm0', 'h_s1', 'reset_group')}
            p_pre, st, _ = model.encode_s2_from_cache(
                z0, m0, state=st, prev_actions=b_dev['prev_action'],
                first=b_dev['respawn'], match_first=b_dev['match_first'],
                num_loops=int(cfg.random_k_max), collect_diag=False)
            st = st.detach()
            loss, metrics = compute_stage3_loss(model, heads, h_s1, p_pre, b_dev, cfg, rng=rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer_params, cfg.clip_grad)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v)
        avg = {k: round(v / max(steps, 1), 4) for k, v in sums.items()}
        avg['epoch'] = ep
        avg['mix'] = round(float(model.loop.score_stuck_mix.detach()), 4)
        history.append(avg)
        print(f'[posthoc] {json.dumps(avg)}', flush=True)
    os.makedirs(_os.path.dirname(_os.path.abspath(args.out)), exist_ok=True)
    save_model(model.eval(), args.out)
    print('saved', args.out, 'history:', json.dumps(history), flush=True)


if __name__ == '__main__':
    main()
