"""Paired 95% bootstrap intervals (dm_eval per_match, same seeds) of A - B for frags, deaths, items, path, stuck_share.

    python scripts/dm/pair_ci.py --pair f.json::model_nomem g.json::model --pair ...

Every side is FILE::MODEL; the matches are paired by seed. The per-match items, path and stuck_share are written by
dm_eval.py since 2026-11-21, older files only have frags and deaths.
"""
import argparse
import json

from doomagent.evaluate import paired_diff_ci

METRICS = ('frags', 'deaths', 'items', 'path', 'stuck_share')


def side(spec):
    path, model = spec.split('::')
    return {r['seed']: r for r in json.load(open(path))['per_match'][model]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', nargs=2, action='append', required=True, metavar=('A', 'B'))
    ap.add_argument('--metrics', nargs='*', default=list(METRICS))
    a = ap.parse_args()
    for sa, sb in a.pair:
        A, B = side(sa), side(sb)
        seeds = sorted(set(A) & set(B))
        print(f'{sa}  -  {sb}  (n={len(seeds)})')
        for k in a.metrics:
            if any(A[s].get(k) is None or B[s].get(k) is None for s in seeds):
                print(f'  {k:12s} not in the file')
                continue
            m, lo, hi = paired_diff_ci([A[s][k] for s in seeds], [B[s][k] for s in seeds])
            mark = '*' if lo > 0 or hi < 0 else ' '
            print(f'  {k:12s} {m:+10.2f} [{lo:+10.2f}, {hi:+10.2f}] {mark}')
