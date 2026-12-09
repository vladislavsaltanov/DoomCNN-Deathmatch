"""[Query] Rollback check: original v1 Arm A weights with RMS rescale OFF (default), OBSIDIAN MAP01.
Protocol (user-set): 24 seeds baseline, 24 seeds zero_plan (once, common reference), 12 seeds freeze_memory.
Plus bad-seed share (stuck>=30%), effective slots from the live slot-mass vector, per-episode traces.
Gates: frags>=3.5 and stuck<0.10 (and paired frags diff vs zero_plan > 0). No training. Never cig MAP05."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json
import math
import shutil
from dataclasses import replace

import numpy as np
import torch

from diag_s3_v1_v2 import DiagChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPT = 'runs/dm/corticalloop_s3/arm_a_mf.pt'
MODES = [
    ('baseline', {}, tuple(range(50000, 50024))),
    ('zero_plan', dict(zero_plan=True), tuple(range(50000, 50024))),
    ('freeze_memory', dict(frozen_memory=True), tuple(range(50000, 50012))),
]


def effective_slots(vec):
    p = np.asarray(vec, dtype=float)
    p = p / p.sum()
    return round(float(math.exp(-(p * np.log(np.maximum(p, 1e-12))).sum())), 3)


def main():
    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    cfg = replace(DM, map='map01')
    m = load_model(CKPT, cfg)
    assert not m.loop.rms_rescale, 'RMS rescale must be OFF for this check'
    state, mem = m.state_dict(), m.memory
    del m
    print('rms_rescale off confirmed; ckpt', CKPT, flush=True)
    out = {}
    for name, kw, seeds in MODES:
        plan = [(Variant('newmap_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='newmap', kind='map'), seeds)]
        chooser = DiagChooser(state, mem, cfg, keep_diag=True, num_loops=4, **kw)
        res = evaluate_plan(plan, chooser, cfg, workers=2, trace=False)
        arch = chooser.finish()
        s = summarize(res)
        eps = [dict(seed=r['seed'], frags=r['frags'], stuck_share=round(r['stuck_share'], 4), **a)
               for r, a in zip(res, arch)]
        sm = [e['slot_mass_mean'] for e in eps if e.get('slot_mass_mean')]
        vec = [round(float(x), 4) for x in np.mean(sm, axis=0)] if sm else None
        out[name] = dict(
            matches=len(res), frags=s['frags']['mean'], frags_ci=[s['frags']['lo'], s['frags']['hi']],
            stuck_share=s['stuck_share']['mean'], hits_per_shot=s['hits_per_shot']['mean'], kd_total=s['kd_total'],
            bad_seed_share=round(float(np.mean([e['stuck_share'] >= 0.30 for e in eps])), 4),
            slot_mass_mean=vec, effective_slots=effective_slots(vec) if vec else None,
            flip_online_mean=round(float(np.mean([e['flip_online'] for e in eps if e['flip_online'] is not None])), 4),
            episodes=eps)
        print(f"[check] {name}: frags={out[name]['frags']:.3f} stuck={out[name]['stuck_share']:.4f} "
              f"bad={out[name]['bad_seed_share']} eff_slots={out[name]['effective_slots']} flip={out[name]['flip_online_mean']}", flush=True)
    base = {e['seed']: e for e in out['baseline']['episodes']}
    zero = {e['seed']: e for e in out['zero_plan']['episodes']}
    diffs = [base[s]['frags'] - zero[s]['frags'] for s in sorted(base)]
    paired = dict(mean_frag_diff=round(float(np.mean(diffs)), 4),
                  wins=int(sum(d > 0 for d in diffs)), losses=int(sum(d < 0 for d in diffs)),
                  ties=int(sum(d == 0 for d in diffs)),
                  mean_stuck_diff=round(float(np.mean([base[s]['stuck_share'] - zero[s]['stuck_share'] for s in sorted(base)])), 4))
    gates = dict(frags_ge_3p5=out['baseline']['frags'] >= 3.5, stuck_lt_0p10=out['baseline']['stuck_share'] < 0.10,
                 paired_diff_pos=paired['mean_frag_diff'] > 0)
    gates['passed'] = bool(gates['frags_ge_3p5'] and gates['stuck_lt_0p10'] and gates['paired_diff_pos'])
    report = dict(ckpt=CKPT, rms_rescale=False, modes=out, paired_baseline_vs_zero=paired, gates=gates)
    path = 'reports/dm/corticalloop_s3_v1_noms_check.json'
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print('paired:', json.dumps(paired), flush=True)
    print('gates:', json.dumps(gates), '->', 'GREEN' if gates['passed'] else 'RED', flush=True)
    print('saved', path, flush=True)


if __name__ == '__main__':
    main()
