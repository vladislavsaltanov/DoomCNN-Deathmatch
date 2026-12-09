"""[Query] Check #1: v1-noRMS 24-match live verification on OBSIDIAN MAP01 (seeds 50000..50023):
baseline (24) + zero_plan (24, shared reference) + freeze_memory (12), with per-episode live traces
(online flip, p_pre std, slot masses). RMS rescale must be OFF. No training. Never touches cig MAP05."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
import shutil
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPT = 'runs/dm/corticalloop_s3/arm_a_mf.pt'
MODES = {
    'baseline': {},
    'zero_plan': dict(zero_plan=True),
    'freeze_memory': dict(frozen_memory=True),
}


class DiagChooser(DMChooser):
    """DMChooser + per-episode archive of p_pre vectors, slot-mass vectors and online flip rate."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.archive, self._pp, self._sm = [], [], []

    def _archive_current(self):
        if not self._pp:
            return
        pp = np.stack(self._pp)
        flips = [d.get('decision_flip_rate') for d in self._diag]
        sm = np.mean(self._sm, axis=0) if self._sm and len(self._sm[0]) == 8 else None
        self.archive.append(dict(
            steps=len(self._pp),
            p_pre_std_ep=float(pp.std(0).mean()) if len(pp) > 1 else 0.0,
            flip_online=float(np.mean(flips)) if flips else None,
            slot_mass_mean=[round(float(x), 4) for x in sm] if sm is not None else None,
            slot_mass_min_ep=float(sm.min()) if sm is not None else None))

    def reset(self):
        self._archive_current()
        super().reset()
        self._pp, self._sm = [], []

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
        self._pp, self._sm = [], []
        return self.archive


def ci95(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return [float(v.mean()) if len(v) else None, float(v.mean()) if len(v) else None]
    se = v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(v.mean() - 1.96 * se), 4), round(float(v.mean() + 1.96 * se), 4)]


def run_mode(mode, seeds):
    cfg = replace(DM, map='map01')
    plan = [(Variant('newmap_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='newmap', kind='map'), tuple(seeds))]
    model = load_model(CKPT, cfg)
    assert model.loop.rms_rescale is False, 'RMS rescale must be OFF for check #1 (v1-noRMS)'
    state, mem = model.state_dict(), model.memory
    del model
    chooser = DiagChooser(state, mem, cfg, keep_diag=True, num_loops=4, **MODES[mode])
    res = evaluate_plan(plan, chooser, cfg, workers=1, trace=False)
    arch = chooser.finish()
    s = summarize(res)
    eps = [dict(seed=r['seed'], frags=r['frags'], stuck_share=round(r['stuck_share'], 4),
                kd=r.get('kd'), **a)
           for r, a in zip(res, arch)]
    sm_all = [e['slot_mass_mean'] for e in eps if e.get('slot_mass_mean')]
    slot_mean = [round(float(x), 4) for x in np.mean(sm_all, axis=0)] if sm_all else None
    n_eff_ent = n_eff_simp = None
    if slot_mean:
        p = np.asarray(slot_mean, dtype=float)
        p = p / p.sum()
        n_eff_ent = round(float(np.exp(-(p * np.log(p.clip(min=1e-12))).sum())), 3)
        n_eff_simp = round(float(1.0 / (p ** 2).sum()), 3)
    out = dict(
        mode=mode, ckpt=CKPT, rms_rescale=False, seeds=[int(x) for x in seeds],
        matches=len(eps),
        frags=s['frags']['mean'], frags_ci=[s['frags']['lo'], s['frags']['hi']],
        stuck_share=s['stuck_share']['mean'],
        stuck_ci=s['stuck_share'].get('lo') is not None and [s['stuck_share']['lo'], s['stuck_share']['hi']] or ci95([e['stuck_share'] for e in eps]),
        hits_per_shot=s['hits_per_shot']['mean'], kd_total=s['kd_total'],
        bad_seeds_ge30=[e['seed'] for e in eps if e['stuck_share'] >= 0.30],
        frac_bad_ge30=round(float(np.mean([e['stuck_share'] >= 0.30 for e in eps])), 4) if eps else None,
        flip_online_mean=round(float(np.mean([e['flip_online'] for e in eps if e['flip_online'] is not None])), 4) if eps else None,
        p_pre_std_ep_mean=round(float(np.mean([e['p_pre_std_ep'] for e in eps])), 4) if eps else None,
        slot_mass_mean_overall=slot_mean,
        slot_n_eff_entropy=n_eff_ent, slot_n_eff_simpson=n_eff_simp,
        episodes=eps)
    print(f"[check1] {mode} n={len(eps)} frags={out['frags']:.3f} CI={out['frags_ci']} stuck={out['stuck_share']:.4f} "
          f"CI={out['stuck_ci']} bad30={out['bad_seeds_ge30']} ({out['frac_bad_ge30']}) "
          f"flip={out['flip_online_mean']} pre_std={out['p_pre_std_ep_mean']} Neff_ent={n_eff_ent} Neff_simp={n_eff_simp} "
          f"slotmass={slot_mean}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=tuple(MODES))
    ap.add_argument('--seed-start', type=int, default=50000)
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    seeds = tuple(range(args.seed_start, args.seed_start + args.n))
    print(f'== check1 {args.mode} seeds {seeds[0]}..{seeds[-1]} (v1 weights, RMS OFF) ==', flush=True)
    out = run_mode(args.mode, seeds)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    print('saved', args.out, flush=True)


if __name__ == '__main__':
    main()
