"""Turn an OBSIDIAN PWAD into a DM pack: strip monsters, add DM starts at player/weapon/pickup positions.

OBSIDIAN 21 does not place deathmatch starts (type 11) and its health/ammo quota is driven by the monster
battle simulation, so generation keeps monsters and this script removes them afterwards.

    python scripts/dm/dm_obsidian_pack.py --input runs/dm/obsidian.zip --output data/dm/obsidian_dm_v1.wad \
        --report reports/dm/obsidian_dm_v1_pack.json
"""
import argparse
import json
import os
import struct
import zipfile

import numpy as np

from doomagent.dm.nav import STEP_HEIGHT, NavGrid
from doomagent.wadgen import read_wad, write_wad

MONSTERS = {7, 9, 16, 58, 64, 65, 66, 67, 68, 69, 71, 84, 3001, 3002, 3003, 3004, 3005, 3006}
DM_START = 11
FLAGS = 7
MIN_START_DIST = 48.0  # map units between DM starts
MAX_DM_STARTS = 12
MIN_AMMO, MIN_HEALTH = 12, 12  # OBSIDIAN ties its quota to monsters; guarantee a DM supply floor
AMMO_TYPES = (2007, 2008, 2048, 2009, 2010, 2046, 2047, 2049)
HEALTH_TYPES = (2011, 2012)
SPAWN_CANDIDATES = ({1, 2, 3, 4} | set(range(2001, 2011)) | {82, 2046, 2047, 2048, 2049, 2011, 2012, 2014,
                                                              2015, 2016, 2017})
DM_START_TYPES = {
    'player': {1, 2, 3, 4},
    'player_weapons': {1, 2, 3, 4, 82, 2001, 2002, 2003, 2004, 2005, 2006},
    'all': SPAWN_CANDIDATES,
    'pickups': SPAWN_CANDIDATES - {1, 2, 3, 4},  # never spawn in OBSIDIAN's tiny start pad
}
AMMO = {2007, 2008, 2009, 2010, 2046, 2047, 2048, 2049}
HEALTH = {2011, 2012, 2014}
WEAPONS = {82, 2001, 2002, 2003, 2004, 2005, 2006}


def _records(blob):
    return [struct.unpack_from('<hhhhh', blob, k) for k in range(0, len(blob) - 9, 10)]


def nav_floor(lumps, i):
    """Walkable cell centers of the largest connected floor component (NavGrid)."""
    names = [n for n, _ in lumps]
    sub = names[i:i + 15]

    def lump(n):
        return lumps[i + sub.index(n)][1]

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
    g = NavGrid(sectors)
    comp = -np.ones(g.walk.shape, np.int32)
    sizes = {}
    for a, b in zip(*np.nonzero(g.walk)):
        if comp[a, b] >= 0:
            continue
        cid, stack, n = len(sizes), [(a, b)], 0
        comp[a, b] = cid
        while stack:
            c, d = stack.pop()
            n += 1
            for dc in (-1, 0, 1):
                for dd in (-1, 0, 1):
                    e, h = c + dc, d + dd
                    if (not dc and not dd) or not (0 <= e < g.ny and 0 <= h < g.nx) \
                            or not g.walk[e, h] or comp[e, h] >= 0 \
                            or abs(g.floor[e, h] - g.floor[c, d]) > STEP_HEIGHT \
                            or (dc and dd and not (g.walk[c + dc, d] and g.walk[c, d + dd])):
                        continue
                    comp[e, h] = cid
                    stack.append((e, h))
        sizes[cid] = n
    if not sizes:
        return []
    largest = max(sizes, key=sizes.get)
    return [g.center(int(a), int(b)) for a, b in zip(*np.nonzero(comp == largest))]


def choose_spread(cells, k, min_dist):
    # farthest-point sampling: 12 starts spread over the connected floor
    if not cells:
        return []
    chosen = [cells[0]]
    while len(chosen) < k:
        best, best_d = None, -1.0
        for p in cells:
            d = min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in chosen)
            if d > best_d:
                best, best_d = p, d
        if best_d < min_dist ** 2:
            break
        chosen.append(best)
    return chosen


def process_things(blob, start_types, chosen=None, nav_ok=False):
    things = [r for r in _records(blob) if r[3] not in MONSTERS]
    chosen = [(int(round(x)), int(round(y))) for x, y in chosen] if chosen else None
    spots = chosen or [(x, y) for x, y, _, t, _ in things if t in SPAWN_CANDIDATES]
    start_spots = chosen or [(x, y) for x, y, _, t, _ in things if t in start_types]
    counts = {k: sum(r[3] in group for r in things) for k, group in
              (('ammo', AMMO), ('health', HEALTH))}
    for kind, types, need in (('ammo', AMMO_TYPES, MIN_AMMO), ('health', HEALTH_TYPES, MIN_HEALTH)):
        for i in range(max(0, need - counts[kind])):
            x, y = spots[i % len(spots)] if spots else (0, 0)
            things.append((x, y, 0, types[i % len(types)], FLAGS))
    if chosen:
        starts = [tuple(p) for p in chosen[:MAX_DM_STARTS]]
    else:
        starts = []
        for x, y in start_spots:
            if all((x - sx) ** 2 + (y - sy) ** 2 >= MIN_START_DIST ** 2 for sx, sy in starts):
                starts.append((x, y))
            if len(starts) == MAX_DM_STARTS:
                break
    things += [(x, y, 0, DM_START, FLAGS) for x, y in starts]
    types = [r[3] for r in things]
    stats = dict(dm_starts=len(starts), weapons=sum(t in WEAPONS for t in types),
                 ammo=sum(t in AMMO for t in types), health=sum(t in HEALTH for t in types),
                 monsters=sum(t in MONSTERS for t in types), things=len(things), nav_ok=nav_ok)
    return b''.join(struct.pack('<hhhhh', *r) for r in things), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='OBSIDIAN .wad or .zip')
    ap.add_argument('--output', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--dm-starts', choices=sorted(DM_START_TYPES) + ['nav'], default='nav',
                    help='candidate things for DM starts, or nav = spread over the largest NavGrid component')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    if a.input.lower().endswith('.zip'):
        with zipfile.ZipFile(a.input) as z:
            name = next(n for n in z.namelist() if n.lower().endswith('.wad'))
            with z.open(name) as fh:
                raw = fh.read()
            src = f'zip:{name}'
        # read_wad takes a path; the zip member is small enough to write beside the output
        tmp = a.output + '.src.wad'
        with open(tmp, 'wb') as fh:
            fh.write(raw)
        lumps = read_wad(tmp)
        os.remove(tmp)
    else:
        lumps = read_wad(a.input)
        src = a.input
    names = [n for n, _ in lumps]
    maps = {}
    for i, name in enumerate(names):
        if not (name.startswith('MAP') and 'THINGS' in names[i:i + 12]):
            continue
        j = i + names[i:i + 12].index('THINGS')
        chosen, nav_ok = None, False
        if a.dm_starts == 'nav':
            cells = nav_floor(lumps, i)
            chosen = choose_spread(cells, MAX_DM_STARTS, MIN_START_DIST)
            nav_ok = len(chosen) >= 8
            if not nav_ok:
                chosen = None
        new_blob, stats = process_things(lumps[j][1], DM_START_TYPES.get(a.dm_starts, set()), chosen, nav_ok)
        lumps[j] = ('THINGS', new_blob)
        maps[name] = stats
    write_wad(a.output, lumps)
    report = dict(source=src, output=a.output, maps=maps)
    os.makedirs(os.path.dirname(a.report) or '.', exist_ok=True)
    with open(a.report, 'w') as fh:
        json.dump(report, fh, indent=1)
    print(f'{len(maps)} maps -> {a.output}')
    for name, s in maps.items():
        print(name, s)


if __name__ == '__main__':
    main()
