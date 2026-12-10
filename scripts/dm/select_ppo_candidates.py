"""MAP01-24 selection over PPO checkpoints (workers=2 aggregates, per Stage 4 plan).

For each candidate ckpt: live baseline 24 seeds (50000-50023) via eval_corticalloop_live.py
as a subprocess (deterministic flags in its main process), paired frags diff vs the stored
zero_plan reference (reports/dm/check1_zeroplan24.json, NOT rerun). Gates: frags>=3.5, stuck<10%.
Winner then gets serial traces confirmatory separately (workers=1, check_s3_v1_traces pattern).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', required=True, help='comma-separated checkpoint paths')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--seed-start', type=int, default=50000)
    ap.add_argument('--zero-ref', default='reports/dm/check1_zeroplan24.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='ppo_select')
    args = ap.parse_args()

    zero = {e['seed']: e for e in json.load(open(args.zero_ref))['episodes']}
    results = []
    for ckpt in [c.strip() for c in args.ckpts.split(',') if c.strip()]:
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tf:
            out_path = tf.name
        cmd = [sys.executable, 'scripts/dm/eval_corticalloop_live.py', '--ckpt', ckpt, '--ks', '4',
               '--seed-start', str(args.seed_start), '--n', str(args.n), '--mode', 'baseline',
               '--workers', str(args.workers), '--out', out_path]
        print('RUN', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        r = json.load(open(out_path))
        os.unlink(out_path)
        eps = {e['seed']: e for e in r['episodes']}
        common = sorted(set(eps) & set(zero))
        diffs = [eps[s]['frags'] - zero[s]['frags'] for s in common]
        gate = bool(r['frags'] >= 3.5 and r['stuck_share'] < 0.10)
        row = dict(ckpt=ckpt, frags=r['frags'], frags_ci=r.get('frags_ci'), stuck_share=r['stuck_share'],
                   bad_seeds_ge30=r.get('bad_seeds_ge30'), paired_frags_vs_zero=round(float(np.mean(diffs)), 4) if diffs else None,
                   paired_wlt=[int(sum(1 for d in diffs if d > 0)), int(sum(1 for d in diffs if d < 0)), int(sum(1 for d in diffs if d == 0))],
                   gate_pass=gate, episodes=r['episodes'])
        results.append(row)
        print(f"[{row['ckpt']}] frags={row['frags']:.3f} stuck={row['stuck_share']:.4f} "
              f"paired_vs_zero={row['paired_frags_vs_zero']} gate={'PASS' if gate else 'FAIL'}", flush=True)
    results.sort(key=lambda r: (r['gate_pass'], r['frags'], -r['stuck_share']), reverse=True)
    report = dict(tag=args.tag, workers=args.workers, n=args.n, seed_start=args.seed_start,
                  zero_ref=args.zero_ref, candidates=results,
                  winner=results[0]['ckpt'] if results else None)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print('saved', args.out, 'winner:', report['winner'], flush=True)


if __name__ == '__main__':
    main()
