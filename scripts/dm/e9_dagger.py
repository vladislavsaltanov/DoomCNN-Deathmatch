"""E9: DAgger rounds on a mix of maps for one start model (any recurrent core; the core is read from the model).
Round r: the current model plays MAP02 (dagger_plan, 40 matches), MAP03 and MAP04 (20 each, seeds of the round)
while the teacher labels every step (beta 0.3 in round 1, then 0); then training from that model on R0, R1, the
teacher recordings of MAP03/04 and all rounds so far (3 epochs, lr 1e-4, no val games, the last model is kept),
then the holdout CE on MAP02 / test_map03 / test_map04 / MAP05 (never trained on). Finished steps are skipped,
so the script can be restarted.

    python scripts/dm/e9_dagger.py --tag tanh_w32 --start runs/dm/e9/d1_tanh_h512_w32.pt --seg-len 32
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from dm_runs import R01, finished  # noqa: E402

WAD = 'E:/OtherProjects/DoomCNN/DoomCNN/.venv/Lib/site-packages/vizdoom/scenarios/cig_with_unknown.wad'
NEW_MAPS = ('map03', 'map04')
HOLD = ['map02=data/dm/newmap_map02', 'map03=data/dm/test_map03', 'map04=data/dm/test_map04',
        'map05=data/dm/newmap_map05']


def run(cmd, log):
    print(time.strftime('%H:%M:%S'), ' '.join(str(c) for c in cmd[2:6]), '->', log, flush=True)
    with open(log, 'w') as fh:
        code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if code:
        sys.exit(f'failed ({code}): see {log}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--start', required=True)
    ap.add_argument('--seg-len', type=int, default=32)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--first-round', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--train-extra', default='', help='more arguments of dm.train in rounds, e.g. "--no-map-pose"')
    ap.add_argument('--base-matches', type=int, default=40, help='MAP02 matches per round')
    ap.add_argument('--map-matches', type=int, default=20, help='matches per round on each of MAP03 and MAP04')
    ap.add_argument('--maps-file', help='OBSIDIAN manifest: use maps.train and its pwad instead of MAP03/MAP04')
    ap.add_argument('--workers', type=int, default=8, help='data-collection worker processes')
    ap.add_argument('--data-root', default='data/dm', help='root for the DAgger match dirs (default data/dm)')
    a = ap.parse_args()
    if a.maps_file:
        import json
        md = json.load(open(a.maps_file))
        wad, maps = md['pwad'], [m.lower() for m in md['maps']['train']]
    else:
        wad, maps = WAD, list(NEW_MAPS)
    py = [sys.executable, '-u']
    models, dirs, weights = [a.start], [], {}
    os.makedirs('runs/dm/e9', exist_ok=True)
    for r in range(a.first_round, a.first_round + a.rounds):
        cur, beta = models[-1], '0.3' if r == 1 else '0'
        d02 = f'{a.data_root}/e9_{a.tag}_r{r}_map02'
        if not os.path.exists(os.path.join(d02, 'meta.json')):
            run(py + ['-m', 'doomagent.dm.dagger', '--model', cur, '--out', d02, '--round', str(10 + r),
                      '--per-round', str(a.base_matches), '--beta', beta, '--workers', str(a.workers), '--no-live'],
                d02 + '.out')
        dirs.append(d02)
        weights[d02] = 5.0
        for idx, m in enumerate(maps):
            dm = f'{a.data_root}/e9_{a.tag}_r{r}_{m}'
            lo = 22000 + 1000 * (r - 1) + (0 if m == 'map03' else 500) if not a.maps_file \
                else 22000 + 1000 * (r - 1) + 10 * idx
            if not os.path.exists(os.path.join(dm, 'meta.json')):
                run(py + ['-m', 'doomagent.dm.dagger', '--model', cur, '--out', dm, '--round', str(10 + r),
                          '--beta', beta, '--workers', str(a.workers), '--no-live', '--pwad', wad, '--doom-map', m,
                          '--seeds', f'{lo}:{lo + a.map_matches}'], dm + '.out')
            dirs.append(dm)
            weights[dm] = 10.0
        out = f'runs/dm/e9/e9_{a.tag}_r{r}.pt'
        # maps-file names (MAP03/MAP04) clash with the old cig newmap_* datasets: use only this round's data
        bc_new = [] if a.maps_file else [f'data/dm/newmap_{m}' for m in maps if os.path.isdir(f'data/dm/newmap_{m}')]
        if not finished(out, a.epochs):
            wargs = [x for d, w in {**{b: 6.0 for b in bc_new}, **weights}.items() for x in ('--weight', f'{d}={w}')]
            run(py + ['-m', 'doomagent.dm.train', 'm1', *R01, *bc_new, *dirs, '--out', out, '--epochs',
                      str(a.epochs), '--lr', '1e-4', '--init', cur, '--aux', '1', '--spatial', '1', '--val', 'none',
                      '--no-live', '--workers', '2', '--seg-len', str(a.seg_len)] + a.train_extra.split() + wargs,
                out[:-3] + '.out')
        models.append(out)
        hold = f'reports/dm/e9_memory/e9_{a.tag}_r{r}_holdout.json'
        if a.maps_file:
            print('maps-file run: OBSIDIAN holdout is not a BC dataset, skipping', flush=True)
        elif not os.path.exists(hold):
            run(py + ['scripts/dm/dm_holdout.py', '--models', out, '--data', *HOLD, '--out', hold],
                f'runs/dm/e9/e9_{a.tag}_r{r}_holdout.out')
        print(time.strftime('%H:%M:%S'), f'round {r} done: {out}', flush=True)
    print(time.strftime('%H:%M:%S'), 'finished', models[-1], flush=True)
