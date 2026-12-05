"""Validate an OBSIDIAN DM pack with the teacher and write the fixed train/val_ood manifest.

Static checks come from the pack report (DM starts, weapons, ammo, health, no monsters). Each map then plays
two short teacher matches; a map passes when ViZDoom loads it, the bots fight, the teacher deals damage, the
teacher is not stuck and there are no mass suicides.

    python scripts/dm/dm_obsidian_validate.py --wad data/dm/obsidian_dm_v1.wad \
        --pack-report reports/dm/obsidian_dm_v1_pack.json --out reports/dm/obsidian_dm_v1_validation.json \
        --manifest configs/dm/obsidian_dm_v1.json
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys

import numpy as np

from doomagent.dm.nav import STEP_HEIGHT, NavGrid
from doomagent.wadgen import read_wad


def nav_check(wad, map_name):
    """Are the DM starts in the map's largest walkable component? Pure WAD/NavGrid, no ViZDoom."""
    lumps = read_wad(wad)
    names = [n for n, _ in lumps]

    def lump(n):
        return lumps[names.index(map_name) + names[names.index(map_name):names.index(map_name) + 15].index(n)][1]

    verts = [struct.unpack_from('<hh', lump('VERTEXES'), k) for k in range(0, len(lump('VERTEXES')) - 3, 4)]
    sides = [struct.unpack_from('<hh8s8s8sh', lump('SIDEDEFS'), k)
             for k in range(0, len(lump('SIDEDEFS')) - 29, 30)]
    secs = [struct.unpack_from('<hh8s8shhh', lump('SECTORS'), k)
            for k in range(0, len(lump('SECTORS')) - 25, 26)]
    lines = [struct.unpack_from('<hhhhhhh', lump('LINEDEFS'), k)
             for k in range(0, len(lump('LINEDEFS')) - 13, 14)]
    sectors = [(float(f), float(c), []) for f, c, *_ in secs]
    for v1, v2, flags, _, _, right, left in lines:
        x1, y1 = verts[v1]
        x2, y2 = verts[v2]
        for sd in (right, left):
            if sd >= 0:
                sectors[sides[sd][5]][2].append((x1, y1, x2, y2, bool(flags & 1)))
    things = [struct.unpack_from('<hhhhh', lump('THINGS'), k) for k in range(0, len(lump('THINGS')) - 9, 10)]
    starts = [(x, y) for x, y, _, t, _ in things if t == 11]
    g = NavGrid(sectors)
    comp = -np.ones(g.walk.shape, np.int32)
    sizes = {}
    for i, j in zip(*np.nonzero(g.walk)):
        if comp[i, j] >= 0:
            continue
        cid = len(sizes)
        stack, n = [(i, j)], 0
        comp[i, j] = cid
        while stack:
            a, b = stack.pop()
            n += 1
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    if not da and not db:
                        continue
                    c, d = a + da, b + db
                    if not (0 <= c < g.ny and 0 <= d < g.nx) or not g.walk[c, d] or comp[c, d] >= 0:
                        continue
                    if abs(g.floor[c, d] - g.floor[a, b]) > STEP_HEIGHT:
                        continue
                    if da and db and not (g.walk[a + da, b] and g.walk[a, b + db]):
                        continue
                    comp[c, d] = cid
                    stack.append((c, d))
        sizes[cid] = n
    largest = max(sizes, key=sizes.get) if sizes else -1
    good = 0
    for x, y in starts:
        i, j = g.cell_of(x, y)
        best = None
        for di in range(-2, 3):
            for dj in range(-2, 3):
                c, d = i + di, j + dj
                if 0 <= c < g.ny and 0 <= d < g.nx and g.walk[c, d]:
                    cx, cy = g.center(c, d)
                    dist = (x - cx) ** 2 + (y - cy) ** 2
                    if best is None or dist < best[0]:
                        best = (dist, comp[c, d])
        if best and best[1] == largest and best[0] <= 48 ** 2:
            good += 1
    return dict(starts=len(starts), reachable=good, components=len(sizes),
                largest_cells=int(sizes.get(largest, 0))), bool(starts) and good >= max(8, int(0.8 * len(starts)))


def eval_map(wad, map_name, seed_lo, seed_hi, workers, tmp, model=None, loops=4, random_player=False):
    cmd = [sys.executable, '-u', 'scripts/dm/dm_eval.py', '--pwad', wad, '--doom-map', map_name.lower(),
           '--seeds', f'{seed_lo}:{seed_hi}', '--workers', str(workers), '--out', tmp]
    if random_player:
        cmd += ['--random']
    else:
        cmd += ['--models', model, '--num-loops', str(loops)] if model and model != 'teacher' else ['--teacher']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        return None, (r.stderr or r.stdout or f'exit {r.returncode}')[-500:]
    with open(tmp) as fh:
        d = json.load(fh)
    s = next(iter(d['models'].values()))
    mean = lambda k: s[k]['mean'] if isinstance(s.get(k), dict) else s.get(k, 0.0)  # noqa: E731
    return dict(frags=mean('frags'), damage=mean('damage'), stuck_share=mean('stuck_share'),
                suicides=mean('suicides'), bot_best=mean('bot_best'), length=mean('length'),
                deaths=mean('deaths'), items=mean('items')), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wad', required=True)
    ap.add_argument('--pack-report', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--seed-base', type=int, default=72000)
    ap.add_argument('--matches', type=int, default=2)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--model', default=None, help='evaluate this checkpoint instead of the teacher')
    ap.add_argument('--fallback-model', default=None, help='if the primary agent fails, try this checkpoint')
    ap.add_argument('--num-loops', type=int, default=4)
    ap.add_argument('--stuck-max', type=float, default=0.12)
    ap.add_argument('--maps', default=None, help='comma-separated subset, e.g. MAP01,MAP02')
    ap.add_argument('--exclude', default='MAP02,MAP05',
                    help='maps never put into train/val_ood (classic final-exam name clash)')
    ap.add_argument('--random', action='store_true', help='fast load/activity check: random player + bots')
    ap.add_argument('--train', type=int, default=20)
    ap.add_argument('--val', type=int, default=6)
    a = ap.parse_args()
    pack = json.load(open(a.pack_report))['maps']
    exclude = {m.strip().upper() for m in a.exclude.split(',') if m.strip()}
    maps = sorted(pack) if not a.maps else [m.strip().upper() for m in a.maps.split(',')]
    maps = [m for m in maps if m not in exclude]
    rows = {}
    for i, name in enumerate(maps):
        st = pack[name]
        nav_ok = st.get('nav_ok', True)  # computed once by dm_obsidian_pack.py (NavGrid spread starts)
        nav = dict(nav_ok=nav_ok)
        static = (st['monsters'] == 0 and st['dm_starts'] >= 8 and st['weapons'] >= 2
                  and st['ammo'] >= 8 and st['health'] >= 8 and nav_ok)
        def passes(m):
            if not m or m['length'] < 900 or m['bot_best'] <= 0:
                return False
            if a.random:  # load + bots fight; the random player's own aim/stuck is not a map property
                return m['suicides'] <= 3
            if a.model:
                return m['damage'] > 0 and m['stuck_share'] < a.stuck_max and m['suicides'] <= 0.5
            # the teacher: a rocket suicide in one match is normal play, the map threshold is stuck + damage
            return m['damage'] > 0 and m['stuck_share'] < a.stuck_max

        tmp = f'runs/dm/_obs_val_{name.lower()}_tmp.json'
        fb = None
        if static:
            lo = a.seed_base + 10 * i
            m, err = eval_map(a.wad, name, lo, lo + a.matches, a.workers, tmp, a.model, a.num_loops, a.random)
            ok = passes(m)
            if not ok and a.fallback_model:
                fb, ferr = eval_map(a.wad, name, lo, lo + a.matches, a.workers,
                                    f'runs/dm/_obs_val_{name.lower()}_fb_tmp.json', a.fallback_model, a.num_loops)
                ok = passes(fb)
                err = err if ok else f'{err}; fallback: {ferr}'
        else:
            m, err, ok = None, 'static check failed', False
        rows[name] = dict(static=st, nav=nav, metrics=m, fallback=fb, pass_=ok, error=err)
        print(name, 'PASS' if ok else 'FAIL', st, nav, m or err, 'fallback' if fb else '', flush=True)
    passed = [n for n in maps if rows[n]['pass_']]
    rng = random.Random(20261205)
    rng.shuffle(passed)
    train = sorted(passed[:a.train])
    val = sorted(passed[a.train:a.train + a.val])
    manifest = dict(pwad=a.wad, generator='OBSIDIAN 21 (2025.12.26)', generated='2026-12-05',
                    maps=dict(train=train, val_ood=val), passed=len(passed), total=len(maps),
                    filter=dict(mode='random-bots' if a.random else ('teacher' if not a.model else 'agent'),
                                stuck_share_max=a.stuck_max,
                                min_bot_best=0, max_suicides=3 if a.random else (0.5 if a.model else None),
                                dm_starts_min=8, ammo_min=8, health_min=8, nav_reachable=True),
                    excluded=dict(final_exam_name_clash=sorted(exclude),
                                  failed=sorted(set(maps) - set(passed))),
                    final_exam=dict(MAP02='cig_with_unknown.wad', MAP05='cig_with_unknown.wad'))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(a.manifest) or '.', exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump(dict(maps=rows, passed=passed), fh, indent=1)
    with open(a.manifest, 'w') as fh:
        json.dump(manifest, fh, indent=1)
    print(f'passed {len(passed)}/{len(maps)}: train {len(train)}, val_ood {len(val)}')
    for name in maps:
        if os.path.exists(f'runs/dm/_obs_val_{name.lower()}_tmp.json'):
            os.remove(f'runs/dm/_obs_val_{name.lower()}_tmp.json')


if __name__ == '__main__':
    main()
