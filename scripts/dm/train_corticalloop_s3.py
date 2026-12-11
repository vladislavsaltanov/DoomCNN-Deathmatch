"""Train Stage 3 CorticalLoop System 2 BC (Arm A with memory-forcing vs Arm B without),
evaluate K=1..8 stability + MAP02 holdout linear probes + short live MAP01 sanity eval.
"""
import argparse
from dataclasses import asdict, replace
import json
import math
import os
import shutil
import time

import numpy as np
import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.corticalloop import D_LOOP
from doomagent.dm.corticalloop_s3 import (
    Stage3Config,
    Stage3Heads,
    _weighted_schedule,
    build_s3_splits,
    compute_stage3_loss,
    evaluate_holdout_k_sweep,
    evaluate_linear_probes,
    iter_episode_groups,
    preload_labels,
    tau_at_epoch,
)
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model, save_model
from doomagent.variants import Variant


def _make_cosine_lr(opt: torch.optim.Optimizer, total_steps: int, warmup_frac: float = 0.05):
    warmup = max(1, int(total_steps * warmup_frac))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)


def _write_progress(out_dir: str, payload: dict) -> None:
    """Dashboard sidecar: atomic progress.json next to the checkpoint. Never raises (Windows locking)."""
    try:
        tmp = os.path.join(out_dir, 'progress.json.tmp')
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh)
        os.replace(tmp, os.path.join(out_dir, 'progress.json'))
    except OSError:
        pass


def train_arm(
    arm_name: str,
    init_ckpt: str,
    out_dir: str,
    train_items: list[dict],
    val_items: list[dict],
    cfg: Stage3Config,
    dev: torch.device,
    label_cache: dict[str, dict] | None = None,
) -> dict:
    """[Command] Train one Stage 3 arm (frozen System 1, fp32 System 2) and evaluate on holdout MAP02."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = load_model(init_ckpt, DM, contractive_mode=cfg.contractive_mode).to(dev)
    model.zero_plan = False
    model.collect_diag = False
    model.every_depth = bool(cfg.every_depth)
    model.z_anchor_pull = bool(cfg.z_anchor_pull)
    frozen = model.freeze_system1()
    assert len(frozen) >= 14, f'Unexpected System 1 freeze list: {frozen}'

    heads = Stage3Heads(d_loop=D_LOOP).to(dev)
    params = [p for p in list(model.parameters()) + list(heads.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Estimate optimizer steps accurately across the actual weighted schedule.
    n_sched = len(_weighted_schedule(train_items, cfg.seed + 1))
    est_chunks_per_epoch = (-(-n_sched // cfg.batch_size)) * (-(-1050 // cfg.seg_len))
    est_opt_steps = max(100, (cfg.epochs * est_chunks_per_epoch) // max(cfg.grad_accum, 1))
    sched = _make_cosine_lr(opt, est_opt_steps)

    py_rng = np.random.default_rng(cfg.seed + 101)
    s1_drop_rng = torch.Generator(device=dev).manual_seed(cfg.seed + 202)

    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f'{arm_name}.pt')
    torch.cuda.reset_peak_memory_stats(dev) if dev.type == 'cuda' else None
    t0 = time.perf_counter()
    epoch_logs = []

    def _prog(ep: int, groups_done: int, steps: int) -> None:
        _write_progress(out_dir, dict(arm=arm_name, epoch=ep, epochs=cfg.epochs, group=groups_done, steps=steps,
                                      elapsed_s=round(time.perf_counter() - t0, 1), history=epoch_logs))

    tau0 = float(cfg.softmin_tau)
    for ep in range(1, cfg.epochs + 1):
        if cfg.deliberative:
            cfg.softmin_tau = tau_at_epoch(ep, cfg.epochs, tau0)
        model.train()
        heads.train()
        st = None
        sums: dict[str, float] = {}
        steps = 0
        groups_done = 0
        ep_t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)

        for b in iter_episode_groups(train_items, batch_size=cfg.batch_size, seg_len=cfg.seg_len,
                                     seed=cfg.seed + ep, label_cache=label_cache):
            if b['reset_group'] or st is None:
                st = model.init_state(cfg.batch_size, device=dev)
                groups_done += 1
                _prog(ep, groups_done, steps)  # dashboard live progress every group (cheap sidecar)
                if groups_done % 20 == 0:
                    dt_ep = time.perf_counter() - ep_t0
                    print(f'  [{arm_name}] ep={ep}/{cfg.epochs} group={groups_done} '
                          f'steps={steps} ({dt_ep:.0f}s)', flush=True)
            else:
                st = st.detach()

            z0 = b['z0'].to(dev, non_blocking=False)
            m0 = b['m0'].to(dev, non_blocking=False)
            h_s1 = b['h_s1'].to(dev, non_blocking=False)
            b_dev = {
                k: v.to(dev) if torch.is_tensor(v) else v
                for k, v in b.items()
                if k not in ('z0', 'm0', 'h_s1', 'reset_group')
            }

            # Every-depth: always unroll to random_k_max and supervise all readouts; else Uniform K segment.
            k_loop = int(cfg.random_k_max) if cfg.every_depth else int(py_rng.integers(1, int(cfg.random_k_max) + 1))
            p_pre, st, _ = model.encode_s2_from_cache(
                z0, m0, state=st, prev_actions=b_dev['prev_action'],
                first=b_dev['respawn'], match_first=b_dev['match_first'],
                num_loops=k_loop, collect_diag=False,
            )
            st = st.detach()

            loss, m_dict = compute_stage3_loss(model, heads, h_s1, p_pre, b_dev, cfg, rng=s1_drop_rng)
            (loss / float(cfg.grad_accum)).backward()
            steps += 1

            if steps % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            for k, v in m_dict.items():
                sums[k] = sums.get(k, 0.0) + float(v)

        if steps % cfg.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        avg = {k: round(v / max(steps, 1), 4) for k, v in sums.items()}
        if getattr(model.loop, 'contractive_mode', 'none') != 'none':
            with torch.no_grad():
                if hasattr(model.loop, 'z_anchor_u'):
                    a_c = torch.exp(-torch.nn.functional.softplus(model.loop.z_anchor_u.detach().float()))
                    avg['a_c_min'] = round(float(a_c.min()), 4)
                    avg['a_c_max'] = round(float(a_c.max()), 4)
                if hasattr(model.loop, 'pool_tau'):
                    avg['pool_tau'] = round(float(model.loop.pool_tau.detach().float()), 4)
        if cfg.deliberative:
            avg['softmin_tau'] = round(float(cfg.softmin_tau), 4)
        avg['epoch'] = ep
        avg['steps'] = steps
        avg['w_nav_norm'] = round(float(model.w_nav.weight.detach().norm()), 4)
        epoch_logs.append(avg)
        print(f'[{arm_name}] ep={ep}/{cfg.epochs} {json.dumps(avg)}', flush=True)
        _prog(ep, groups_done, steps)

    # Save clean inference CorticalLoop weights (System 1 intact + trained System 2, zero Stage3Heads bloat).
    save_model(model, ckpt_path)
    max_res_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3) if dev.type == 'cuda' else 0.0

    k_sweep = evaluate_holdout_k_sweep(model, val_items, dev, ks=tuple(range(1, 9)))
    probes = evaluate_linear_probes(model, train_items, val_items, dev)
    return {
        'arm': arm_name,
        'ckpt': ckpt_path,
        'config': asdict(cfg),
        'elapsed_s': round(time.perf_counter() - t0, 1),
        'max_vram_reserved_gb': round(max_res_gb, 3),
        'epochs': epoch_logs,
        'k4': k_sweep['4'],
        'k_sweep': k_sweep,
        'probes': probes,
    }


def live_sanity_eval(
    ckpt_path: str,
    pwad: str = 'data/dm/obsidian_dm_v1.wad',
    matches: int = 12,
    workers: int = 2,
    seed_start: int = 50000,
    modes: tuple[str, ...] = ('baseline', 'zero_plan', 'freeze_memory'),
) -> dict:
    """[Query] Short live eval on OBSIDIAN MAP01 (baseline vs zero_plan vs freeze_memory). Never touches MAP05."""
    cfg = replace(DM, map='map01')
    plan = [(Variant('newmap_map01', pwads=(pwad,), split='newmap', kind='map'),
             tuple(range(seed_start, seed_start + matches)))]
    model = load_model(ckpt_path, cfg)
    state = model.state_dict()
    mem = model.memory

    mode_kwargs = {
        'baseline': dict(zero_plan=False, frozen_memory=False, num_loops=4),
        'zero_plan': dict(zero_plan=True, frozen_memory=False, num_loops=4),
        'freeze_memory': dict(zero_plan=False, frozen_memory=True, num_loops=4),
    }
    out = {}
    for name in modes:
        chooser = DMChooser(state, mem, cfg, keep_diag=True, **mode_kwargs[name])
        res = evaluate_plan(plan, chooser, cfg, workers=workers, trace=False)
        s = summarize(res)
        d = {k: np.concatenate([r['diag'][k] for r in res if len(r.get('diag', {}).get(k, []))])
             for k in ('decision_flip_rate', 'plan_pre_std', 'plan_dc_ratio', 'erank')
             if any(len(r.get('diag', {}).get(k, [])) for r in res)}
        out[name] = {
            'matches': matches,
            'frags': round(float(s['frags']['mean']), 3),
            'frags_ci': [round(float(s['frags']['lo']), 3), round(float(s['frags']['hi']), 3)],
            'kd': round(float(s['kd']['mean']), 3),
            'kd_total': round(float(s['kd_total']), 3),
            'stuck_share': round(float(s['stuck_share']['mean']), 4),
            'hits_per_shot': round(float(s['hits_per_shot']['mean']), 4),
            **{k: round(float(v.mean()), 4) for k, v in d.items()},
        }
        print(f'[MAP01 sanity {name}] {json.dumps(out[name])}', flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default='runs/dm/corticalloop_s1/bc_s1.pt')
    ap.add_argument('--data-root', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm')
    ap.add_argument('--cache-root', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16')
    ap.add_argument('--out-dir', default='runs/dm/corticalloop_s3')
    ap.add_argument('--report', default='reports/dm/corticalloop_s3_ab_report.json')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--sanity-matches', type=int, default=12)
    ap.add_argument('--arms', choices=('a', 'b', 'both'), default='both')
    ap.add_argument('--recipe', choices=('v1', 'v2'), default='v2',
                    help='v1: original VICReg 0.1/0.1/0.02 and no slot-ortho loss (rollback); v2: Stage 3.4 defaults')
    ap.add_argument('--contractive-mode', choices=('none', 'ms_ccl', 'ms_ccl_lite', 'edc', 'delib'), default='none')
    ap.add_argument('--every-depth', action='store_true', help='supervise BC at every unrolled depth (EDC default)')
    ap.add_argument('--no-z-anchor-pull', action='store_true', help='Parcae carry: drop (1-a_c)*Z0 term in training')
    ap.add_argument('--contract-w', type=float, default=None, help='default 0.05 when contractive-mode != none, else 0')
    ap.add_argument('--contract-rho', type=float, default=0.85)
    ap.add_argument('--random-k-max', type=int, default=None, help='default 8 for contractive modes, else 6')
    ap.add_argument('--odo-w', type=float, default=0.0, help='MapLoop M1 odometry aux loss weight')
    ap.add_argument('--egomap-w', type=float, default=0.0, help='MapLoop M1 egomap walkability aux loss weight')
    ap.add_argument('--arm-name', default='')
    ap.add_argument('--skip-sanity', action='store_true')
    args = ap.parse_args()

    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_items, val_items = build_s3_splits(args.data_root, args.cache_root)
    print(f'Stage 3 split: train={len(train_items)} eps, val_map02={len(val_items)} eps', flush=True)
    label_cache = preload_labels(train_items)
    print(f'Preloaded label targets for {len(label_cache)} train episodes.', flush=True)

    if args.contractive_mode != 'none':
        recipe_kw = dict(plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0)  # MS-CCL always on v1 losses
        recipe_label = 'v1+ms_ccl'
    elif args.recipe == 'v1':
        recipe_kw = dict(plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0)
        recipe_label = 'v1'
    else:
        recipe_kw = {}
        recipe_label = 'v2'
    contract_w = (0.05 if args.contractive_mode in ('ms_ccl', 'ms_ccl_lite') else 0.0) \
        if args.contract_w is None else float(args.contract_w)
    contract_kw = dict(contractive_mode=args.contractive_mode, contract_w=contract_w,
                       contract_rho=float(args.contract_rho),
                       odo_w=float(args.odo_w), egomap_w=float(args.egomap_w),
                       every_depth=bool(args.every_depth or args.contractive_mode == 'edc'),
                       deliberative=bool(args.contractive_mode == 'delib'),
                       z_anchor_pull=not args.no_z_anchor_pull,
                       random_k_max=int(args.random_k_max) if args.random_k_max is not None
                       else (8 if args.contractive_mode != 'none' else 6))
    cfg_a = Stage3Config(memory_forcing=True, epochs=args.epochs, seed=0, **recipe_kw, **contract_kw)
    cfg_b = Stage3Config(memory_forcing=False, epochs=args.epochs, seed=0, **recipe_kw, **contract_kw)
    print(f'Stage 3 recipe: {recipe_label} {recipe_kw or "defaults (v2)"} contract={contract_kw}', flush=True)

    arms = []
    if args.arms in ('a', 'both'):
        arms.append((args.arm_name or 'arm_a_mf', cfg_a))
    if args.arms in ('b', 'both'):
        arms.append(('arm_b_nomf', cfg_b))
    trained = [
        train_arm(name, args.init, args.out_dir, train_items, val_items, cfg, dev, label_cache=label_cache)
        for name, cfg in arms
    ]

    # Live sanity eval on OBSIDIAN MAP01 for the better probe arm (default Arm A unless B wins cleanly).
    best_res = max(trained, key=lambda r: r['probes']['lc_auc_p_pre'] or 0.0)
    sanity = {} if args.skip_sanity else live_sanity_eval(best_res['ckpt'], matches=args.sanity_matches)

    report = {
        'train_episodes': len(train_items),
        'val_episodes': len(val_items),
        'best_probe_arm': best_res['arm'],
        **{r['arm']: r for r in trained},
        'map01_sanity_eval': sanity,
    }
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print(f'Saved Stage 3 report -> {args.report}', flush=True)


if __name__ == '__main__':
    main()
