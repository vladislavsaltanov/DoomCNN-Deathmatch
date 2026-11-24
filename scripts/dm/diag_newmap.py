"""Why a model plays worse on another map: the model plays, and the teacher on every step says what it would do in the
model's state (shadow, as in rlenv.py). Writes reports/dm/e8_newmap/diag_<map>.json.

    python scripts/dm/diag_newmap.py map03 [matches]
"""
import json
import os
import sys
from dataclasses import replace

import numpy as np
import vizdoom as vzd


class Shadow:
    def __init__(self, chooser, teacher, cfg):
        self.c, self.t, self.cfg, self.rows = chooser, teacher, cfg, []

    def reset(self):
        self.c.reset()
        self.t.reset()

    def __call__(self, obs, priv):
        from doomagent.dm.teacher import visible_bots
        a = self.c(obs, priv)
        ta = tuple(int(x) for x in self.t(obs, priv))
        n = len(visible_bots(priv.labels, priv.px, priv.py, self.cfg.width, priv.vis_px, self.cfg.min_vis_px))
        self.rows.append((self.t.mode, n, tuple(int(x) for x in a), ta))
        return a


def summarize_rows(rows):
    from doomagent.dm.actions import TURN_DEG
    out = {}
    n = len(rows)
    ag = np.array([[a[i] == t[i] for i in range(4)] for _, _, a, t in rows], float)
    out['agree'] = dict(zip(('move', 'turn', 'fire', 'weapon'), ag.mean(0).round(3).tolist()))
    modes = {}
    for k, (m, c, a, t) in enumerate(rows):
        modes.setdefault(m, []).append(k)
    out['teacher_modes'] = {m: dict(share=round(len(ix) / n, 3), agree=ag[ix].mean(0).round(3).tolist()) for m, ix in modes.items()}
    vis = np.array([c > 0 for _, c, _, _ in rows])
    out['enemy_visible'] = round(float(vis.mean()), 3)
    mfire = np.array([a[2] for _, _, a, _ in rows])
    tfire = np.array([t[2] for _, _, _, t in rows])
    out['fire_rate_when_visible'] = dict(model=round(float(mfire[vis].mean()), 3) if vis.any() else None, teacher=round(float(tfire[vis].mean()), 3) if vis.any() else None)
    out['blind_fire'] = dict(model=round(float(mfire[~vis].mean()), 3), teacher=round(float(tfire[~vis].mean()), 3))
    mturn = np.array([abs(TURN_DEG[a[1]]) for _, _, a, _ in rows])
    tturn = np.array([abs(TURN_DEG[t[1]]) for _, _, _, t in rows])
    terr = np.array([abs(TURN_DEG[a[1]] - TURN_DEG[t[1]]) for _, _, a, t in rows])
    out['turn_abs_deg'] = dict(model=round(float(mturn.mean()), 2), teacher=round(float(tturn.mean()), 2), err_visible=round(float(terr[vis].mean()), 2) if vis.any() else None, err_novis=round(float(terr[~vis].mean()), 2))
    mmove = np.array([a[0] for _, _, a, _ in rows])
    tmove = np.array([t[0] for _, _, _, t in rows])
    out['move'] = dict(stay_model=round(float((mmove == 0).mean()), 3), stay_teacher=round(float((tmove == 0).mean()), 3), forward_model=round(float(np.isin(mmove, (1, 5, 6)).mean()), 3), forward_teacher=round(float(np.isin(tmove, (1, 5, 6)).mean()), 3))
    out['weapon_press'] = dict(model=round(float(np.mean([a[3] for _, _, a, _ in rows])), 3), teacher=round(float(np.mean([t[3] for _, _, _, t in rows])), 3))
    return out


if __name__ == '__main__':
    from doomagent.dm.agent import DMChooser
    from doomagent.dm.config import DM
    from doomagent.dm.env import DeathmatchEnv
    from doomagent.dm.evaluate import run_match
    from doomagent.dm.model import load_model
    from doomagent.dm.teacher import DMTeacher
    from doomagent.variants import BASE, Variant

    mp = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    cfg = replace(DM, map=mp)
    unk = os.path.join(vzd.scenarios_path, 'cig_with_unknown.wad')
    var = BASE if mp == 'map02' else Variant('newmap_' + mp, pwads=(unk,), split='newmap', kind='map')
    m = load_model('runs/dm/e6/ppo_e6c_01001k.pt', cfg)
    env = DeathmatchEnv(cfg, var)
    seeds = range(50000, 50000 + n)
    sh = Shadow(DMChooser(m.state_dict(), m.memory, cfg), DMTeacher(cfg), cfg)
    keys = ('frags', 'deaths', 'hits_per_shot', 'shots', 'items', 'path', 'stuck_share', 'enemy_share', 'length')
    res = [run_match(env, sh, s) for s in seeds]
    tres = [run_match(env, DMTeacher(cfg), s) for s in seeds]
    avg = lambda rs: {k: round(float(np.mean([r[k] for r in rs])), 3) for k in keys}
    ws = lambda rs: [round(float(np.mean([r['weapon_share'][k] for r in rs])), 3) for k in range(1, 8)]
    out = dict(map=mp, matches=n, model=avg(res), model_weapon_share=ws(res), teacher=avg(tres), teacher_weapon_share=ws(tres), rows=summarize_rows(sh.rows), steps=len(sh.rows))
    env.close()
    os.makedirs('reports/dm/e8_newmap', exist_ok=True)
    json.dump(out, open('reports/dm/e8_newmap/diag_%s.json' % mp, 'w'), indent=1, default=float)
    print('done', mp, flush=True)