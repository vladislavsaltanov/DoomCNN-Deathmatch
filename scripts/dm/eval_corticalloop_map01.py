"""Live 24-match evaluation on OBSIDIAN MAP01 for CorticalLoop Stage 1 (aim + SWA diag)."""
import argparse
import json
import math
import os
from dataclasses import replace

import numpy as np

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant


def _aim_metrics(res: list[dict]) -> dict[str, float]:
    """[Query] Compute crosshair angular error (deg) to nearest visible bot overall and on fire ticks."""
    errs_vis = []
    errs_fire = []
    for r in res:
        tr = r['trace']
        enemy = tr['enemy'].astype(bool)
        if not enemy.any():
            continue
        px = tr['px'][enemy].astype(np.float64)
        py = tr['py'][enemy].astype(np.float64)
        ang = tr['angle'][enemy].astype(np.float64)
        ewx = tr['enemy_wx'][enemy].astype(np.float64)
        ewy = tr['enemy_wy'][enemy].astype(np.float64)
        target_deg = np.degrees(np.arctan2(ewy - py, ewx - px))
        err = np.abs((target_deg - ang + 180.0) % 360.0 - 180.0)
        errs_vis.append(err)
        fire = tr['action'][enemy, 2] > 0
        if fire.any():
            errs_fire.append(err[fire])
    all_vis = np.concatenate(errs_vis) if errs_vis else np.zeros(0, dtype=np.float64)
    all_fire = np.concatenate(errs_fire) if errs_fire else np.zeros(0, dtype=np.float64)
    return {
        'visible_steps': int(len(all_vis)),
        'aim_abs_err_deg_mean': round(float(all_vis.mean()), 3) if len(all_vis) else None,
        'aim_abs_err_deg_p50': round(float(np.median(all_vis)), 3) if len(all_vis) else None,
        'aim_within_5deg_share': round(float((all_vis <= 5.0).mean()), 4) if len(all_vis) else None,
        'aim_within_10deg_share': round(float((all_vis <= 10.0).mean()), 4) if len(all_vis) else None,
        'fire_steps_with_visible_bot': int(len(all_fire)),
        'aim_err_on_fire_deg_mean': round(float(all_fire.mean()), 3) if len(all_fire) else None,
        'aim_on_fire_within_5deg': round(float((all_fire <= 5.0).mean()), 4) if len(all_fire) else None,
    }


def _diag_metrics(res: list[dict]) -> dict[str, float]:
    buckets: dict[str, list[np.ndarray]] = {}
    for r in res:
        for k, arr in r.get('diag', {}).items():
            if len(arr):
                buckets.setdefault(k, []).append(arr)
    out = {}
    for k, parts in buckets.items():
        x = np.concatenate(parts)
        out[k] = {
            'mean': round(float(x.mean()), 6),
            'p50': round(float(np.median(x)), 6),
            'p95': round(float(np.percentile(x, 95)), 6),
            'max': round(float(x.max()), 6),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description='Evaluate CorticalLoop Stage 1 on OBSIDIAN MAP01 (24 matches).')
    ap.add_argument('--model', required=True)
    ap.add_argument('--pwad', default='data/dm/obsidian_dm_v1.wad')
    ap.add_argument('--seeds', default='50000:50024')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='reports/dm/corticalloop_s1_map01_eval.json')
    args = ap.parse_args()

    lo, hi = map(int, args.seeds.split(':'))
    cfg = replace(DM, map='map01')
    plan = [(Variant('newmap_map01', pwads=(args.pwad,), split='newmap', kind='map'), tuple(range(lo, hi)))]

    model = load_model(args.model, cfg)
    chooser = DMChooser(model.state_dict(), model.memory, cfg, keep_diag=True, zero_plan=True)
    res = evaluate_plan(plan, chooser, cfg, workers=args.workers, trace=True)

    summary = summarize(res)
    aim = _aim_metrics(res)
    diag = _diag_metrics(res)
    per_match = [
        {
            'seed': r['seed'],
            'frags': r['frags'],
            'kills': r['kills'],
            'deaths': r['deaths'],
            'suicides': r['suicides'],
            'shots': r['shots'],
            'hits': r['hits'],
            'hits_per_shot': round(float(r['hits_per_shot']), 4),
            'damage': round(float(r['damage']), 1),
            'stuck_share': round(float(r['stuck_share']), 4),
        }
        for r in res
    ]
    report = {
        'model': args.model,
        'map': 'OBSIDIAN MAP01',
        'matches': len(res),
        'seeds': f'{lo}:{hi}',
        'summary': summary,
        'aim': aim,
        'diag': diag,
        'per_match': per_match,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({'summary': summary, 'aim': aim, 'diag': diag}, indent=2), flush=True)


if __name__ == '__main__':
    main()
