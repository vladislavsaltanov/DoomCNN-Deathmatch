"""How often the teacher and a model stand in the lava pit of MAP02 (sector 0, 20 HP per 32 tics) and how often they
hold the BFG that lies on the island inside it; writes reports/dm/e8_newmap/lava_map02.json.

    python scripts/dm/lava_stats.py runs/dm/e6/ppo_e6c_01001k.pt [matches]
"""
import json
import os
import sys

import vizdoom as vzd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from udmf_tool import bbox, blocks, load, sectors_at  # noqa: E402

if __name__ == '__main__':
    from doomagent.dm.agent import DMChooser
    from doomagent.dm.config import DM
    from doomagent.dm.evaluate import evaluate_plan
    from doomagent.dm.model import load_model
    from doomagent.dm.teacher import DMTeacher
    from doomagent.variants import BASE

    LAVA = 0
    t = load(os.path.join(vzd.scenarios_path, 'cig.wad'), 'MAP02')[1]
    V, L, S = (blocks(t, k) for k in ('vertex', 'linedef', 'sidedef'))
    x0, x1, y0, y1 = bbox(LAVA, V, L, S)

    def in_lava(x, y):
        return x0 <= x <= x1 and y0 <= y <= y1 and LAVA in sectors_at(x, y, V, L, S)

    model = load_model(sys.argv[1], DM)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    plan = [(BASE, tuple(range(50000, 50000 + n)))]
    out = {}
    for name, ch in (('teacher', DMTeacher(DM)), ('model', DMChooser(model.state_dict(), model.memory, DM))):
        steps = lava = entries = drops = lives = bfg = 0
        res = evaluate_plan(plan, ch, DM, workers=4, trace=True)
        for r in res:
            tr, prev, held = r['trace'], False, False
            for i in range(len(tr['px'])):
                if tr['first'][i]:
                    lives, bfg, held = lives + 1, bfg + held, False
                inl = in_lava(tr['px'][i], tr['py'][i])
                steps, lava, entries = steps + 1, lava + inl, entries + (inl and not prev)
                drops += bool(inl and i and tr['health'][i] < tr['health'][i - 1] and not tr['first'][i])
                prev, held = inl, held or tr['weapon'][i] == 7
            lives, bfg = lives + 1, bfg + held
        out[name] = {'matches': len(res), 'steps': steps, 'lava_share': lava / steps, 'entries': entries,
                       'entries_per_match': entries / len(res), 'hp_drops': drops,
                       'hp_drops_per_match': drops / len(res), 'lives': lives, 'lives_with_bfg': bfg}
        print(name, 'steps in lava %.4f' % (lava / steps), 'entries', entries, 'hp drops in lava', drops, 'lives', lives, 'lives with BFG', bfg, flush=True)
    os.makedirs('reports/dm/e8_newmap', exist_ok=True)
    try:
        with open('reports/dm/e8_newmap/lava_map02.json', 'w') as fh:
            json.dump(out, fh, indent=1, default=float)
    except OSError as e:
        print('cannot write lava_map02.json:', e, flush=True)
        raise SystemExit(1) from None
