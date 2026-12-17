"""E6: PPO with the teacher's hints from a DAgger student (doomagent.dm.ppo, docs/E6_PPO_проект.md).

    python scripts/dm/dm_ppo.py --init runs/dm/dagger_sp_r2.pt --out runs/dm/ppo_ks
    python scripts/dm/dm_ppo.py --out runs/dm/ppo_scratch --scratch --steps 3000000
    python scripts/dm/dm_ppo.py --init runs/dm/dagger_sp_r2.pt --out runs/dm/ppo_ks --reward stuck=-0.02 --temp 0.8

The env processes re-import this file: torch and the package are imported under the main guard only. A run
restarts from its folder's state.pt.
"""
import argparse

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', help='start model (.pt of dm.train); omit with --scratch')
    ap.add_argument('--out', required=True)
    ap.add_argument('--arch', choices=['dmnet', 'fastloop'], default='dmnet')
    ap.add_argument('--scratch', action='store_true', help='a fresh model, no anchor, no warm-up, lr 2.5e-4')
    ap.add_argument('--reward', action='append', default=[], metavar='PART=W',
                    help='weight of a reward part (dm.rlenv.PARTS: frag, death, damage, ..., region, region_stay)')
    ap.add_argument('--no-eval', action='store_true', help='no val matches (smoke runs)')
    ap.add_argument('--no-map-pose', action='store_true', help='drop absolute map02 pos/heading aux losses and zero critic x,y')
    ap.add_argument('--region-once', action='store_true', help='pay rare-region exploration bonus at most once per match')
    ap.add_argument('--seg-len', type=int, help='override M1 training window length (burn-in = seg_len // 4)')
    ap.add_argument('--plan-gate', action='store_true', help='FastLoop v4: gated plan residual (gate starts near 0)')
    ap.add_argument('--decoupled-plan', action='store_true',
                    help='FastLoop v5: reflex heads + loop residual only on move/turn, stop-grad to the CNN')
    ap.add_argument('--fastloop-v6', action='store_true',
                    help='FastLoopNet v6: 4-frame L1 window + hot/cold fast-weight memory')
    ap.add_argument('--no-plan-bias', action='store_true',
                    help='v6.1: no bias in plan_nav_head and the planner readout (anti-collapse)')
    ap.add_argument('--plan-var-w', type=float, help='v6.1: VICReg variance hinge weight on plan_pre')
    ap.add_argument('--plan-var-gamma', type=float, help='v6.1: variance target std (default 0.75)')
    ap.add_argument('--plan-dc-w', type=float, help='v6.1: DC mean penalty weight on plan_pre')
    ap.add_argument('--xray-every', type=int, help='write xray_latest.* every N updates for the X-Ray server')
    ap.add_argument('--no-cuda-graph', action='store_true', help='disable CorticalLoop T=1 CUDA Graph (eager fallback)')
    ap.add_argument('--freeze-system1', action='store_true', help='CorticalLoop: freeze System 1 in PPO')
    ap.add_argument('--unfreeze-s1', choices=['', 'heads', 'nav_heads', 'heads_aim', 'heads_aim_swa', 'backbone', 'lora'],
                    default='', help='CorticalLoop: partial S1 unfreeze (freezes all else except value_head; '
                                     'heads=5 action heads; nav_heads=move/turn heads only, fire/weapon frozen; '
                                     'lora=LoRA adapters in swa q/v + aim_strip conv)')
    ap.add_argument('--unfreeze-s2', action='store_true', help='with --unfreeze-s1: also train System 2 modules')
    ap.add_argument('--cluster-bonus', type=float, default=0.0,
                    help='count-based cluster novelty reward coef (Just Cluster It / ViZDoom)')
    ap.add_argument('--cluster-k', type=int, default=128, help='max cluster centers for cluster bonus')
    ap.add_argument('--freeze-parent', action='store_true', help='CorticalLoop tracker: train only trk_res + value_head')
    ap.add_argument('--d-fast', type=int, default=None, help='FastLoop memory width (default: from --init or 64)')
    ap.add_argument('--maps', nargs='+', help='train/val map mix (e.g. map02 map03 map04; map05 forbidden)')
    ap.add_argument('--pwad', help='extra WAD file for non-map02 maps in --maps')
    ap.add_argument('--maps-file', help='OBSIDIAN manifest (train maps + pwad + val_ood); overrides --maps/--pwad')
    ap.add_argument('--val-matches', type=int, default=10, help='val matches per map when --maps is set')
    ap.add_argument('--demo', action='append', default=[], metavar='DIR',
                    help="the teacher's recorded matches mixed into the updates as BC (repeatable)")
    num = dict(steps=int, n_envs=int, horizon=int, warmup=int, lr=float, critic_lr=float, ks=float, ks_end=float,
               ks_steps=int, prior=float, prior_end=float, temp=float, warp_p=float, demo_end=float, ent=float,
               clip=float, epochs=int, mb_windows=int, eval_every=int, ckpt_every=int, eval_workers=int, base_share=float,
               gamma=float, seed=int, collector_seed=int, prior_steps=int, lora_r=int,
               weapon_switch_w=float, weak_weapon_w=float, medkit_low_w=float,
               medkit_search_w=float, medkit_high_pen=float, chase_find_w=float, chase_kill_w=float,
               rapid_hit_w=float, hesitate_w=float, dmg_taken_w=float, osc_w=float, turn_smooth_w=float,
               strong_hit_w=float, plan_drop=float, ttt_w=float, num_loops=int, plan_gate_lr_mult=float)
    for k, t in num.items():
        ap.add_argument('--' + k.replace('_', '-'), type=t)
    a = ap.parse_args()
    assert a.init or a.scratch, '--init or --scratch'

    from dataclasses import replace

    from doomagent.dm.config import DM, VAL_SEEDS
    from doomagent.dm.ppo import PPOCfg, map_variants, run
    from doomagent.dm.rlenv import PARTS
    cfg = replace(DM, seg_len=a.seg_len, burn_in=a.seg_len // 4) if a.seg_len else DM
    if a.fastloop_v6:
        a.decoupled_plan = True
    if a.ttt_w is None and a.decoupled_plan:
        a.ttt_w = 0.05
    pc = PPOCfg()
    if a.scratch:
        pc = replace(pc, ks=0.0, ks_end=0.0, prior=0.0, prior_end=0.0, warmup=0, lr=2.5e-4, lr_end=0.1)
    pc = replace(pc, **{k: getattr(a, k) for k in num if getattr(a, k) is not None},
                 demo_dirs=tuple(a.demo), no_map_pose=a.no_map_pose, region_once=a.region_once,
                 no_plan_bias=a.no_plan_bias, cuda_graph=not a.no_cuda_graph, freeze_system1=a.freeze_system1,
                 unfreeze_s1=a.unfreeze_s1, unfreeze_s2=a.unfreeze_s2,
                 cluster_bonus=float(a.cluster_bonus), cluster_k=int(a.cluster_k),
                 freeze_parent=a.freeze_parent,
                 **{k: getattr(a, k) for k in ('plan_var_w', 'plan_var_gamma', 'plan_dc_w', 'xray_every')
                    if getattr(a, k) is not None})
    if a.maps_file:
        import json

        from doomagent.variants import Variant
        md = json.load(open(a.maps_file))
        if 'packs' in md:  # multi-WAD train-only manifest (configs/dm/train_packs.json)
            variants = []
            for pk in md['packs']:
                ds, wad = pk['prefix'], pk['pwad']
                variants += [Variant(f'{ds}_{m.lower()}', pwads=(wad,), split='train', kind='map', doom_map=m.lower())
                             for m in pk['maps']]
            plan_variants = []
        else:
            wad = md['pwad']

            def obs_variants(names):
                return [Variant('obs_' + m.lower(), pwads=(wad,), split='train', kind='map', doom_map=m.lower())
                        for m in names]

            variants = obs_variants(md['maps']['train'])
            plan_variants = obs_variants(md['maps']['val_ood'])
    else:
        variants = map_variants(a.maps, a.pwad) if a.maps else None
        plan_variants = variants
    plan = [] if a.no_eval else ([(v, VAL_SEEDS[:a.val_matches]) for v in plan_variants] if plan_variants else None)
    if plan is not None:
        assert all(v.name != 'newmap_map05' for v, _ in plan), 'map05 is OOD and forbidden in E4 val_plan'
    aliases = {'weapon_pickup': 'weapon'}
    reward = {}
    for x in a.reward:
        k, w = x.split('=')
        k = aliases.get(k, k)
        assert k in PARTS, f'unknown reward part {k!r}'
        reward[k] = float(w)
    print(run(a.out, None if a.scratch else a.init, pc, reward, cfg=cfg, plan=plan, variants=variants,
              arch=a.arch, plan_gate=a.plan_gate, decoupled_plan=a.decoupled_plan, d_fast=a.d_fast,
              fastloop_v6=a.fastloop_v6))
