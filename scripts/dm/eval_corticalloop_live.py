"""Generic live MAP01/MAP02 eval + offline holdout K-sweep for CorticalLoop checkpoints.

Live: --ckpt --ks 1,2,4 --seeds 50000,50001,50012 --mode baseline|zero_plan|freeze_memory
Offline: --offline --ks 1..8 (MAP02 holdout first 4 eps: bc_nav_full_ce, flip(k-1->k),
flip_vs_zero, x/z norms per iter). Never touches cig MAP05 (map01/map02 whitelisted).
Deterministic flags set in main; use --workers 1 for bit-comparable serial numbers.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import shutil

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

MODES = {'baseline': {}, 'zero_plan': dict(zero_plan=True), 'freeze_memory': dict(frozen_memory=True),
         'freeze_hot': dict(freeze_hot=True), 'freeze_cold': dict(freeze_cold=True),
         'zero_l1': dict(zero_l1=True), 'freeze_topdown': dict(freeze_topdown=True),
         'shuffle_slots': dict(shuffle_slots=True), 'recall_once': dict(recall_once=True),
         'zero_aimstrip': dict(zero_aimstrip=True),
         'prox_off': dict(branch_off='prox'), 'vision_off': dict(branch_off='vision'),
         'pass3_off': dict(third_off=True), 'gates_off': dict(gates_off=True),
         'no_aim_trk': dict(zero_aim_res=True, zero_trk_res=True), 'route_off': dict(route_off=True),
         'stay_latch': dict(stay_latch_k=12), 'stay_latch_osc': dict(stay_latch_k=12, osc_latch_k=24),
         'weapon_rule': dict(weapon_rule=True),
         'stay_weapon': dict(stay_latch_k=12, weapon_rule=True),
         'oracle_nav': dict(oracle='nav'), 'oracle_combat': dict(oracle='combat'),
         'oracle_fire': dict(oracle='fire'),
         'oracle_weapon': dict(oracle='weapon'), 'oracle_weapon_nav': dict(oracle='weapon_nav'),
         'oracle_nav_noweapon': dict(oracle='nav_noweapon'),
         'oracle_combat_noweapon': dict(oracle='combat_noweapon'),
         'oracle_search': dict(oracle='search'), 'oracle_chase': dict(oracle='chase'),
         'oracle_blind_nav': dict(oracle='blind_nav')}
_WAD = 'data/dm/obsidian_dm_v1.wad'
WADS = {m: _WAD for m in ('map01', 'map02', 'map17', 'map23', 'map27', 'map31')}
# v2 primary 8 + reserve vault 20 (configs/dm/obsidian_dm_v2.json)
_V2_MAPS = ('map03', 'map04', 'map06', 'map13', 'map14', 'map17', 'map20', 'map24',
            'map01', 'map07', 'map08', 'map09', 'map10', 'map11', 'map12', 'map15', 'map16', 'map18',
            'map19', 'map21', 'map23', 'map25', 'map26', 'map27', 'map28', 'map29', 'map31', 'map32')
WADS.update({f'v2{m}': ('data/dm/obsidian_dm_v2.wad', m) for m in _V2_MAPS})


class DiagChooser(DMChooser):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.archive, self._pp, self._sm, self._g = [], [], [], []

    def _archive_current(self):
        if not self._pp:
            return
        pp = np.stack(self._pp)
        flips = [d.get('decision_flip_rate') for d in self._diag
                 if d.get('decision_flip_rate') is not None]  # triloop branch diag degraded -> None
        gs = [d.get('g_mean') for d in self._diag if d.get('g_mean') is not None]
        sm = np.mean(self._sm, axis=0) if self._sm and len(self._sm[0]) == 8 else None
        self.archive.append(dict(
            steps=len(self._pp),
            p_pre_std_ep=float(pp.std(0).mean()) if len(pp) > 1 else 0.0,
            flip_online=float(np.mean(flips)) if flips else None,
            g_mean=float(np.mean(gs)) if gs else None,
            slot_mass_mean=[round(float(x), 4) for x in sm] if sm is not None else None,
            slot_mass_min_ep=float(sm.min()) if sm is not None else None))

    def reset(self):
        self._archive_current()
        super().reset()
        self._pp, self._sm, self._g = [], [], []

    def __call__(self, obs, priv):
        act = super().__call__(obs, priv)
        m = self.agent.model
        p = getattr(m, 'last_plan_pre', None)
        if p is not None:
            self._pp.append(p.detach().cpu().float().numpy().reshape(-1, p.shape[-1]).copy())
        sm = (getattr(m, 'last_xray', None) or {}).get('slot_mass')
        if sm is not None:
            self._sm.append([float(x) for x in sm])
        return act

    def finish(self):
        self._archive_current()
        self._pp, self._sm, self._g = [], [], []
        return self.archive


def ci95(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return [round(float(v.mean()), 4)] * 2 if len(v) else [None, None]
    se = v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(v.mean() - 1.96 * se), 4), round(float(v.mean() + 1.96 * se), 4)]


def run_live(ckpt, k, seeds, mode, map_name, workers, screen=None):
    from dataclasses import replace
    _w = WADS[map_name]
    _wad, _doom = _w if isinstance(_w, tuple) else (_w, map_name)
    cfg = replace(DM, map=_doom)
    variant = Variant(f'newmap_{map_name}', pwads=(_wad,), split='newmap', kind='map', doom_map=_doom)
    plan = [(variant, tuple(seeds))]
    model = load_model(ckpt, cfg)
    assert model.loop.rms_rescale is False, 'RMS must be OFF for MS-CCL/v1 live gates'
    state, mem = model.state_dict(), model.memory
    if screen:
        screen = dict(screen)
        _eps = screen.pop('stk_eps', None)  # not a chooser kwarg (None crashed DMChooser)
        if _eps is not None:
            import torch as _t
            state = {**state, 'loop.stk_eps': _t.tensor(float(_eps))}
    cmode = getattr(model.loop, 'contractive_mode', 'none')
    del model
    chooser = DiagChooser(state, mem, cfg, keep_diag=True, num_loops=int(k), **MODES[mode], **(screen or {}))
    res = evaluate_plan(plan, chooser, cfg, workers=workers, trace=False)
    arch = chooser.finish() if workers <= 1 else []
    s = summarize(res)
    eps = []
    for i, r in enumerate(res):
        e = dict(seed=r['seed'], frags=r['frags'], stuck_share=round(r['stuck_share'], 4), kd=r.get('kd'))
        if i < len(arch):
            e.update(arch[i])
        eps.append(e)
    out = dict(mode=mode, ckpt=ckpt, map=map_name, K=int(k), contractive_mode=cmode, rms_rescale=False,
               workers=workers, seeds=[int(x) for x in seeds], matches=len(eps),
               frags=s['frags']['mean'], frags_ci=[s['frags']['lo'], s['frags']['hi']],
               stuck_share=s['stuck_share']['mean'], stuck_ci=ci95([e['stuck_share'] for e in eps]),
               hits_per_shot=s['hits_per_shot']['mean'], kd_total=s['kd_total'],
               bad_seeds_ge30=[e['seed'] for e in eps if e['stuck_share'] >= 0.30],
               flip_online_mean=round(float(np.mean([e['flip_online'] for e in eps if e.get('flip_online') is not None])), 4) if eps and any(e.get('flip_online') is not None for e in eps) else None,
               escape_stats=(chooser.escape_stats() if workers <= 1 else None),  # K5 (in-process only)
               g_mean=round(float(np.mean([e['g_mean'] for e in eps if e.get('g_mean') is not None])), 4) if eps and any(e.get('g_mean') is not None for e in eps) else None,
               p_pre_std_ep_mean=round(float(np.mean([e['p_pre_std_ep'] for e in eps if 'p_pre_std_ep' in e])), 4) if eps and any('p_pre_std_ep' in e for e in eps) else None,
               episodes=eps)
    print(f"[live] {mode} K={k} n={len(eps)} frags={out['frags']:.3f} CI={out['frags_ci']} "
          f"stuck={out['stuck_share']:.4f} bad30={out['bad_seeds_ge30']} flip={out['flip_online_mean']} g={out['g_mean']}", flush=True)
    return out


def run_offline(ckpt, ks, n_eps=4, z_anchor_pull=True):
    from doomagent.dm.actions import HEAD_SIZES
    from doomagent.dm.corticalloop import D_LOOP, SWA_DIM
    from doomagent.dm.corticalloop_s3 import build_s3_splits, iter_episode_groups
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(ckpt, DM).to(dev).eval()
    model.z_anchor_pull = bool(z_anchor_pull)
    cmode = getattr(model.loop, 'contractive_mode', 'none')
    _, val_items = build_s3_splits()
    sub = val_items[:n_eps]
    results = {}
    prev_move_turn = None
    with torch.no_grad():
        for k in ks:
            st = model.init_state(4, device=dev)
            p_all, h_all, a_all = [], [], []
            xn_acc, zn_acc, nch = None, None, 0
            for b in iter_episode_groups(sub, batch_size=4, seg_len=32, seed=0, weighted=False):
                if b['reset_group']:
                    st = model.init_state(4, device=dev)
                v = b['valid'].reshape(-1)
                p_pre, st, diag = model.encode_s2_from_cache(
                    b['z0'].to(dev), b['m0'].to(dev), state=st,
                    prev_actions=b['prev_action'].to(dev), first=b['respawn'].to(dev),
                    match_first=b['match_first'].to(dev), num_loops=int(k), collect_diag=True)
                p_all.append(p_pre.reshape(-1, D_LOOP)[v].cpu())
                h_all.append(b['h_s1'].reshape(-1, SWA_DIM)[v].cpu())
                a_all.append(b['action'].reshape(-1, 4)[v].cpu())
                xn, zn = diag['x_norms'], diag['z_norms']
                xn_acc = list(xn) if xn_acc is None else [a + x for a, x in zip(xn_acc, xn)]
                zn_acc = list(zn) if zn_acc is None else [a + x for a, x in zip(zn_acc, zn)]
                nch += 1
            pp, hh, aa = torch.cat(p_all), torch.cat(h_all), torch.cat(a_all)
            lg = model.decode_logits(hh.to(dev), p_pre=pp.to(dev), zero_plan=False).cpu()
            lg0 = model.decode_logits(hh.to(dev), p_pre=pp.to(dev), zero_plan=True).cpu()
            m_num, t_num = HEAD_SIZES[0], HEAD_SIZES[1]
            bc = float(F.cross_entropy(lg[:, :m_num], aa[:, 0]) + F.cross_entropy(lg[:, m_num:m_num + t_num], aa[:, 1]))
            cur_mt = torch.cat([lg[:, :m_num].argmax(-1, keepdim=True), lg[:, m_num:m_num + t_num].argmax(-1, keepdim=True)], dim=1)
            mt0 = torch.cat([lg0[:, :m_num].argmax(-1, keepdim=True), lg0[:, m_num:m_num + t_num].argmax(-1, keepdim=True)], dim=1)
            flip_zero = float((cur_mt != mt0).any(dim=1).float().mean())
            flip_prev = None if prev_move_turn is None else float((cur_mt != prev_move_turn).any(dim=1).float().mean())
            prev_move_turn = cur_mt
            xc = pp - pp.mean(0, keepdim=True)
            sv = torch.linalg.svdvals(xc)
            ev = (sv ** 2); ev = ev / ev.sum().clamp_min(1e-12)
            erank = float(torch.exp(-(ev * ev.clamp_min(1e-12).log()).sum()))
            results[str(k)] = dict(
                bc_nav_full_ce=round(bc, 4), flip_vs_zero=round(flip_zero, 4),
                flip_vs_prev_k=round(flip_prev, 4) if flip_prev is not None else None,
                plan_pre_std=round(float(pp.std(dim=0, unbiased=False).mean()), 4),
                dc_ratio=round(float(pp.mean(0).pow(2).sum() / (pp.pow(2).sum(1).mean() + 1e-8)), 4),
                erank=round(erank, 2),
                x_norms=[round(float(x / nch), 3) for x in xn_acc],
                z_norms=[round(float(x / nch), 3) for x in zn_acc],
                n_steps=int(len(pp)))
            print(f"[offline] K={k} bc={bc:.4f} flip_prev={flip_prev} flip_zero={flip_zero:.4f} "
                  f"x_norms={results[str(k)]['x_norms']} z_last={results[str(k)]['z_norms'][-1]}", flush=True)
    return dict(ckpt=ckpt, contractive_mode=cmode, offline='map02_holdout_first4', ks={str(k): results[str(k)] for k in ks})


def parse_seeds(args):
    if args.seeds:
        return [int(x) for x in args.seeds.split(',') if x.strip()]
    return list(range(args.seed_start, args.seed_start + args.n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--ks', default='4')
    ap.add_argument('--seeds', default='')
    ap.add_argument('--seed-start', type=int, default=50000)
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--mode', choices=tuple(MODES), default='baseline')
    ap.add_argument('--map', choices=tuple(WADS), default='map01')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--no-z-anchor-pull', action='store_true', help='screen: drop (1-a_c)*Z0 term (Parcae carry)')
    ap.add_argument('--x0-reinject', type=float, default=0.0, help='screen: static X0 re-injection weight s')
    ap.add_argument('--retract-target-rms', type=float, default=None, help='screen: X retraction target RMS (nGPT)')
    ap.add_argument('--sample-temp', type=float, default=0.0, help='screen: sample move/turn at temp (0=argmax)')
    ap.add_argument('--sample-all-heads', action='store_true', help='screen: also sample fire/weapon')
    ap.add_argument('--plan-noise-std', type=float, default=0.0, help='screen: gaussian noise std on p_pre (null-perturbation control)')
    ap.add_argument('--escape', action='store_true', help='E2 onboard escape: seeded MOVE replacement while stk_cnt latched')
    ap.add_argument('--stk-eps', type=float, default=None, help='override stuck-counter delta threshold (buffer)')
    ap.add_argument('--escape-thr', type=int, default=8, help='escape latch stk_cnt threshold')
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    assert shutil.disk_usage('.').free >= 8 * (1024 ** 3)  # project drive (E:), not C:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    ks = [int(x) for x in args.ks.split(',')] if ':' not in args.ks else list(range(int(args.ks.split(':')[0]), int(args.ks.split(':')[1]) + 1))
    if args.offline:
        out = run_offline(args.ckpt, ks, z_anchor_pull=not args.no_z_anchor_pull)
    else:
        seeds = parse_seeds(args)
        screen = dict(z_anchor_pull=not args.no_z_anchor_pull, x0_reinject=float(args.x0_reinject),
                      retract_target_rms=args.retract_target_rms, sample_temp=float(args.sample_temp),
                      sample_all_heads=bool(args.sample_all_heads), plan_noise_std=float(args.plan_noise_std),
                      escape=bool(args.escape), stk_eps=args.stk_eps, escape_thr=int(args.escape_thr))
        runs = [run_live(args.ckpt, k, seeds, args.mode, args.map, args.workers, screen=screen) for k in ks]
        for r in runs:
            r['screen'] = screen
        out = runs[0] if len(runs) == 1 else dict(ckpt=args.ckpt, mode=args.mode, map=args.map, runs=runs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    print('saved', args.out, flush=True)


if __name__ == '__main__':
    main()
