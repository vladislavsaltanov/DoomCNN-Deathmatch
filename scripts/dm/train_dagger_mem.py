"""DAgger-Mem fine-tune: train_arm on dagger episodes (teacher BC labels + student-state MF
losses + e_hot/e_cold distillation vs teacher-forced mem trace) mixed with the original
Stage 3 cache. Init from the selected student checkpoint (v1 or PPO-best).

  python scripts/dm/train_dagger_mem.py --init runs/dm/corticalloop_s3/arm_a_mf.pt \
      --out-dir runs/dm/corticalloop_dagger --report reports/dm/corticalloop_dagger_report.json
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

from doomagent.dm.corticalloop_s3 import Stage3Config, build_s3_splits, preload_labels
from train_corticalloop_s3 import train_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True, help='student checkpoint to fine-tune from')
    ap.add_argument('--dagger-data', default='data/dm/dagger_v1')
    ap.add_argument('--dagger-cache', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1')
    ap.add_argument('--out-dir', default='runs/dm/corticalloop_dagger')
    ap.add_argument('--report', default='reports/dm/corticalloop_dagger_report.json')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--mem-distill-w', type=float, default=0.1,
                    help='external review: e_* are prediction errors; keep small vs BC loss')
    ap.add_argument('--dagger-weight', type=float, default=2.0)
    ap.add_argument('--contractive-mode', default='none', choices=('none', 'ms_ccl', 'ms_ccl_lite', 'edc', 'delib'))
    ap.add_argument('--random-k-max', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_items, val_items = build_s3_splits()
    dagger_items = []
    for p in sorted(glob.glob(_os.path.join(args.dagger_data, 'ep_*.npz'))):
        cpath = _os.path.join(args.dagger_cache, _os.path.basename(p))
        if not _os.path.exists(cpath):
            raise FileNotFoundError(f'Missing dagger cache file: {cpath}')
        dagger_items.append({'npz': p, 'cache': cpath, 'dir': 'dagger_v1', 'weight': float(args.dagger_weight)})
    if not dagger_items:
        raise FileNotFoundError(f'No dagger episodes under {args.dagger_data}')
    mix = dagger_items + train_items
    print(f'dagger items={len(dagger_items)} orig train={len(train_items)} val={len(val_items)}', flush=True)
    label_cache = preload_labels(mix)
    print(f'Preloaded labels for {len(label_cache)} episodes.', flush=True)

    cfg = Stage3Config(
        memory_forcing=True, epochs=args.epochs, seed=args.seed, lr=float(args.lr),
        plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0,
        contractive_mode=args.contractive_mode, contract_w=0.0,
        deliberative=bool(args.contractive_mode == 'delib'),
        mem_distill_w=float(args.mem_distill_w), random_k_max=int(args.random_k_max))
    result = train_arm('dagger_mem', args.init, args.out_dir, mix, val_items, cfg, dev, label_cache=label_cache)
    report = {'init': args.init, 'n_dagger': len(dagger_items), 'n_orig_train': len(train_items),
              'config': vars(cfg), 'dagger_mem': result}
    _os.makedirs(_os.path.dirname(_os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print(f'Saved dagger-mem report -> {args.report}', flush=True)


if __name__ == '__main__':
    main()
