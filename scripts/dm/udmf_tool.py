"""UDMF maps of ViZDoom (cig.wad, cig_with_unknown.wad): the sector under every heavy weapon and a patch that turns a
sector into a damaging floor. Doom-format maps (idgames) are not read here.

    python scripts/dm/udmf_tool.py heavy WAD MAP02
    python scripts/dm/udmf_tool.py patch WAD MAP02 SECTOR SPECIAL FLAT OUT.wad     (special 80 = 20 HP per 32 tics, 512 = 10)
"""
import collections
import sys

from doomagent.dm.variants import map_lumps
from doomagent.wadgen import read_wad, write_wad

HEAVY = {2003: 'rocket launcher', 2004: 'plasma rifle', 2006: 'BFG9000'}


def blocks(t, kind):
    out, name, cur = [], None, None
    for line in t.split(chr(10)):
        s = line.strip()
        if s == '{':
            cur = {}
        elif s == '}':
            if name == kind and cur is not None:
                out.append(cur)
            cur = None
        elif cur is not None and '=' in s:
            k, v = s.split('=', 1)
            cur[k.strip()] = v.strip().rstrip(';').strip().strip(chr(34))
        elif cur is None and s and '=' not in s:
            name = s.split()[0]
    return out


def load(wad, name):
    lumps = map_lumps(read_wad(wad), name.upper())
    return lumps, next(b for n, b in lumps if n == 'TEXTMAP').decode('utf-8')


def sectors_at(x, y, V, L, S):
    inside = collections.defaultdict(bool)
    for l in L:
        a, b = V[int(l['v1'])], V[int(l['v2'])]
        x1, y1, x2, y2 = float(a['x']), float(a['y']), float(b['x']), float(b['y'])
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            for key in ('sidefront', 'sideback'):
                s = int(l.get(key, -1))
                if s >= 0:
                    inside[int(S[s]['sector'])] ^= True
    return [k for k, v in inside.items() if v]


def bbox(k, V, L, S):
    xs, ys = [], []
    for l in L:
        if any(int(l.get(q, -1)) >= 0 and int(S[int(l[q])]['sector']) == k for q in ('sidefront', 'sideback')):
            for v in (V[int(l['v1'])], V[int(l['v2'])]):
                xs.append(float(v['x']))
                ys.append(float(v['y']))
    return min(xs), max(xs), min(ys), max(ys)


def heavy(wad, name):
    lumps, t = load(wad, name)
    V, L, S, SEC = (blocks(t, k) for k in ('vertex', 'linedef', 'sidedef', 'sector'))
    out = []
    for th in blocks(t, 'thing'):
        ty = int(float(th['type']))
        if ty in HEAVY:
            x, y = float(th['x']), float(th['y'])
            ks = sectors_at(x, y, V, L, S)
            out.append((HEAVY[ty], x, y, ks, [(SEC[k].get('special'), SEC[k].get('texturefloor')) for k in ks]))
    return out


def patch(wad, name, sector, special, flat, dst):
    lumps, t = load(wad, name)
    out, hdr, n, inside = [], None, -1, False
    for line in t.split(chr(10)):
        s = line.strip()
        if s == '{':
            if hdr == 'sector':
                n += 1
            inside = hdr == 'sector' and n == sector
        elif s == '}':
            if inside:
                out.append('special = %d;' % special)
            inside = False
        elif s and '=' not in s:
            hdr = s.split()[0]
        if inside and s.startswith('special'):
            continue
        if inside and s.startswith('texturefloor'):
            line = 'texturefloor = %s%s%s;' % (chr(34), flat, chr(34))
        out.append(line)
    text = chr(10).join(out).encode('utf-8')
    write_wad(dst, [(nm, text if nm == 'TEXTMAP' else b) for nm, b in lumps])


if __name__ == '__main__':
    if sys.argv[1] == 'heavy':
        for name, x, y, ks, info in heavy(sys.argv[2], sys.argv[3]):
            print(name, (x, y), 'sector', ks, info)
    elif sys.argv[1] == 'patch':
        patch(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7])