"""Per-third match dynamics for a FastLoop checkpoint: frags, kills, deaths, shots, stuck_share and the
online-memory diagnostics (w_norm, plan_std, ttt_loss). One row per match third (default 0-350/350-700/700-1050).

    python scripts/dm/dm_fastloop_thirds.py --model runs/dm/fastloop_ppo_v3b/best.pt \
        --pwad .venv/Lib/site-packages/vizdoom/scenarios/cig_with_unknown.wad --doom-map map05 \
        --seeds 50000:50012 --num-loops 4 --workers 4 --out reports/dm/fastloop_v3b_map05_thirds.json
"""
import argparse
import json
import os

import numpy as np

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS, evaluate_plan
from doomagent.dm.model import load_model
from doomagent.evaluate import bootstrap_ci
from doomagent.variants import Variant

THIRDS = (('0-350', 0, 350), ('350-700', 350, 700), ('700-1050', 700, 1050))


def match_thirds(r):
    tr, diag = r['trace'], r['diag']
    n = len(tr['frags'])
    pos = np.stack([tr['px'], tr['py']], 1)
    first = tr['first'].astype(bool)
    enemy = tr['enemy'].astype(bool)
    stuck = np.zeros(n, bool)
    for t in range(STUCK_STEPS, n):
        w = slice(t - STUCK_STEPS + 1, t + 1)
        if enemy[w].any() or first[w].any():
            continue
        stuck[t] = np.hypot(*(pos[t] - pos[t - STUCK_STEPS])) < STUCK_DIST
    # events of step i are read from the traced state after it (i + 1), as evaluate.run_match does
    d_frags = np.diff(tr['frags'])
    deaths = first[1:]
    shots = np.where((tr['weapon'][1:] == tr['weapon'][:-1]) & ~first[1:],
                     np.maximum(tr['ammo'][:-1] - tr['ammo'][1:], 0), 0)
    out = {}
    for name, lo, hi in THIRDS:
        sl, ev = slice(min(lo, n), min(hi, n)), slice(min(lo, max(n - 1, 0)), min(hi, max(n - 1, 0)))
        stats = dict(steps=max(0, sl.stop - sl.start), frags=float(d_frags[ev].sum()),
                     kills=float(np.maximum(d_frags[ev], 0).sum()), deaths=float(deaths[ev].sum()),
                     shots=float(shots[ev].sum()),
                     stuck_share=float(stuck[sl].mean()) if sl.stop > sl.start else None)
        for k in ('w_norm', 'plan_std', 'ttt_loss'):
            stats[k] = float(np.mean(diag[k][sl])) if k in diag and sl.stop > sl.start else None
        out[name] = stats
    return out


def summarize(values):
    m, lo, hi = bootstrap_ci(values)
    return dict(mean=m, lo=lo, hi=hi)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--pwad', action='append', required=True)
    ap.add_argument('--doom-map', required=True)
    ap.add_argument('--seeds', default='50000:50012')
    ap.add_argument('--num-loops', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reset-on-death', action='store_true')
    ap.add_argument('--freeze-memory', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(':'))
    from dataclasses import replace
    cfg = replace(DM, map=a.doom_map)
    variant = Variant('newmap_' + a.doom_map, pwads=tuple(a.pwad), split='newmap', kind='map')
    m = load_model(a.model, cfg)
    chooser = DMChooser(m.state_dict(), m.memory, cfg, num_loops=a.num_loops, keep_diag=True,
                        reset_on_death=a.reset_on_death, frozen_memory=a.freeze_memory)
    results = evaluate_plan([(variant, tuple(range(lo, hi)))], chooser, cfg, workers=a.workers, trace=True)
    per_match = [dict(seed=r['seed'], **match_thirds(r)) for r in results]
    thirds = {name: {k: summarize([pm[name][k] for pm in per_match if pm[name][k] is not None])
                     for k in per_match[0][name]} for name, _, _ in THIRDS}
    out = dict(model=a.model, doom_map=a.doom_map, seeds=a.seeds, num_loops=a.num_loops,
               reset_on_death=a.reset_on_death, freeze_memory=a.freeze_memory,
               thirds=thirds, per_match=per_match)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"{a.doom_map} thirds, {len(results)} matches, K={a.num_loops}")
    print(f"{'third':<10}{'steps':>6}{'frags':>8}{'kills':>8}{'deaths':>8}{'shots':>8}"
          f"{'stuck':>8}{'w_norm':>9}{'plan_std':>10}{'ttt_loss':>10}")
    for name, _, _ in THIRDS:
        s = thirds[name]
        print(f"{name:<10}{s['steps']['mean']:>6.0f}{s['frags']['mean']:>8.2f}{s['kills']['mean']:>8.2f}"
              f"{s['deaths']['mean']:>8.2f}{s['shots']['mean']:>8.1f}{s['stuck_share']['mean']:>8.3f}"
              f"{s['w_norm']['mean']:>9.3f}{s['plan_std']['mean']:>10.3f}{s['ttt_loss']['mean']:>10.4f}")
