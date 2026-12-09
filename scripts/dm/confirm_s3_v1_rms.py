"""[Query] Confirm v1 Arm A weights under the current code (RMS rescale): MAP02 offline checks
(k_sweep K=1..8 + linear probes) and OBSIDIAN MAP01 12-match baseline (seeds 50000..50011).
User gates: frags >= 3.5 and stuck_share < 0.10. No training. Never touches cig MAP05."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json
import shutil
from dataclasses import replace

import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.corticalloop_s3 import build_s3_splits, evaluate_holdout_k_sweep, evaluate_linear_probes
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPT = 'runs/dm/corticalloop_s3/arm_a_mf.pt'
SEEDS = tuple(range(50000, 50012))


def main():
    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_items, val_items = build_s3_splits('E:/OtherProjects/DoomCNN/DoomCNN/data/dm',
                                             'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16')
    print('== offline MAP02: k_sweep + probes (v1 weights, current RMS code) ==', flush=True)
    model = load_model(CKPT, DM).to(dev)
    sweep = evaluate_holdout_k_sweep(model, val_items, dev)
    probes = evaluate_linear_probes(model, train_items, val_items, dev)
    del model
    torch.cuda.empty_cache()
    print('k4:', json.dumps(sweep['4']), flush=True)
    print('probes:', json.dumps(probes), flush=True)

    print('== live MAP01 baseline, 12 matches, seeds 50000..50011 ==', flush=True)
    cfg = replace(DM, map='map01')
    plan = [(Variant('newmap_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='newmap', kind='map'), SEEDS)]
    m = load_model(CKPT, cfg)
    chooser = DMChooser(m.state_dict(), m.memory, cfg, keep_diag=False, num_loops=4)
    del m
    res = evaluate_plan(plan, chooser, cfg, workers=2, trace=False)
    s = summarize(res)
    baseline = dict(
        frags=s['frags']['mean'], frags_ci=[s['frags']['lo'], s['frags']['hi']],
        kd=s['kd']['mean'], kd_total=s['kd_total'], stuck_share=s['stuck_share']['mean'],
        hits_per_shot=s['hits_per_shot']['mean'],
        per_seed=[dict(seed=r['seed'], frags=r['frags'], stuck_share=round(r['stuck_share'], 4)) for r in res])
    gates = dict(frags_ge_3p5=baseline['frags'] >= 3.5, stuck_lt_0p10=baseline['stuck_share'] < 0.10)
    gates['passed'] = bool(gates['frags_ge_3p5'] and gates['stuck_lt_0p10'])
    report = dict(ckpt=CKPT, code='current (Stage 3.4 RMS rescale)', k_sweep=sweep, k4=sweep['4'],
                  probes=probes, map01_baseline=baseline, gates=gates)
    path = 'reports/dm/corticalloop_s3_v1_rms_confirm.json'
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print('baseline:', json.dumps({k: baseline[k] for k in ('frags', 'frags_ci', 'kd_total', 'stuck_share', 'hits_per_shot')}), flush=True)
    print('gates:', json.dumps(gates), '->', 'GREEN: Stage 4 plan' if gates['passed'] else 'RED: rollback to v3', flush=True)
    print('saved', path, flush=True)


if __name__ == '__main__':
    main()
