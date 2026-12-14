"""Parallel seed-chunk evaluator: splits --seeds across K parallel workers=1 subprocesses
(K5 per-chunk stats preserved), then merges into one report JSON (same schema as eval_corticalloop_live).
Usage: par_eval.py --ckpt X --mode M --map MP --seed-start S --n N --chunks 3 --out O [--escape]"""
import argparse
import json
import os
import subprocess
import sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--mode', default='baseline')
    ap.add_argument('--map', required=True)
    ap.add_argument('--seed-start', type=int, required=True)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--chunks', type=int, default=3)
    ap.add_argument('--out', required=True)
    ap.add_argument('--escape', action='store_true')
    a = ap.parse_args()
    seeds = list(range(a.seed_start, a.seed_start + a.n))
    parts = [seeds[i::a.chunks] for i in range(a.chunks)]
    procs, tmps = [], []
    for i, ps in enumerate(parts):
        if not ps:
            continue
        tmp = a.out[:-5] + f'.chunk{i}.json'
        tmps.append(tmp)
        if os.path.exists(tmp):
            os.remove(tmp)
        cmd = [sys.executable, os.path.join('scripts', 'dm', 'eval_corticalloop_live.py'),
               '--ckpt', a.ckpt, '--mode', a.mode, '--map', a.map,
               '--seeds', ','.join(map(str, ps)), '--workers', '1', '--out', tmp]
        if a.escape:
            cmd.append('--escape')
        procs.append(subprocess.Popen(cmd))
    rc = [p.wait() for p in procs]
    assert all(r == 0 for r in rc), rc
    runs = [json.load(open(t)) for t in tmps]
    eps = [e for r in runs for e in r['episodes']]
    fr = np.array([e['frags'] for e in eps])
    st = np.array([e['stuck_share'] for e in eps])
    es = dict(latch_count=sum((r.get('escape_stats') or {}).get('latch_count', 0) for r in runs),
              esc_steps=sum((r.get('escape_stats') or {}).get('esc_steps', 0) for r in runs))
    out = dict(runs[0])
    out.update(mode=a.mode, ckpt=a.ckpt, map=a.map, workers=1, chunks=a.chunks,
               seeds=seeds, matches=len(eps),
               frags=float(fr.mean()),
               frags_ci=[float(fr.mean() - 1.96 * fr.std(ddof=1) / np.sqrt(len(fr))),
                          float(fr.mean() + 1.96 * fr.std(ddof=1) / np.sqrt(len(fr)))],
               stuck_share=float(st.mean()),
               bad_seeds_ge30=[e['seed'] for e in eps if e['stuck_share'] >= 0.30],
               escape_stats=es, episodes=eps)
    json.dump(out, open(a.out, 'w'), indent=2)
    for t in tmps:
        os.remove(t)
    print(f"[par_eval] {a.mode} n={len(eps)} frags={out['frags']:.3f} CI={out['frags_ci']} "
          f"bad30={out['bad_seeds_ge30']} esc={es}", flush=True)


if __name__ == '__main__':
    main()
