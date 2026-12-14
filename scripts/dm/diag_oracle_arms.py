"""Minimax queue No1: teacher funnel calibration + weapon-rule A/B (oracle arms).

--teacher-funnel: DMTeacher rollouts, same funnel instrument as dump_geoloop_traces.
--weapon-rule: student (no_aim_trk, escape ON) + weapon override: if current slot
  is pistol (2) and best_weapon(owned, ammo, dist) != pistol -> weapon switch.
  Paired vs dump baseline frags (same seeds 53000+, mode, instrument).
"""
import argparse
import json
import math
import os
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.agent import DMAgent
from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.model import load_model, split_logits
from doomagent.dm.teacher import DMTeacher
from doomagent.dm.weapons import best_weapon
from doomagent.variants import Variant

WAD = 'data/dm/obsidian_dm_v1.wad'
CKPT = 'runs/dm/triloop_ppo/step_00602k.pt'


def funnel_step(p, act, prev):
    vis = [l for l in p.labels if l.object_name == 'DoomPlayer' and p.vis_px.get(l.object_id, 0) > 0]
    aim_err, min_d = -1.0, -1.0
    if vis:
        ds = [math.hypot(l.x - p.px, l.y - p.py) for l in vis]
        j = int(np.argmin(ds)); min_d = ds[j]
        want = math.degrees(math.atan2(vis[j].y - p.py, vis[j].x - p.px))
        aim_err = abs((want - p.angle + 180) % 360 - 180)
    return dict(vis=len(vis) > 0, aim_err=aim_err, min_d=min_d, weapon=int(p.weapon),
                fire=int(act[2] > 0), hit=int(p.hits > prev[1]), dmg=float(p.damage - prev[0]),
                frags=float(p.frags), deaths=float(p.deaths))


def summarize(rows):
    vis = np.array([r['vis'] for r in rows])
    aim = np.array([r['aim_err'] for r in rows])
    aimed = vis & (aim >= 0) & (aim <= 5.0)
    within14 = vis & (aim >= 0) & (aim <= 14.0)
    return dict(T=len(rows), vis_frac=round(float(vis.mean()), 4),
                aim_frac5=round(float(aimed.sum() / max(vis.sum(), 1)), 4),
                aim_frac14=round(float(within14.sum() / max(vis.sum(), 1)), 4),
                aim_err_med=round(float(np.median(aim[vis])), 2) if vis.any() else None,
                fire_recall_aimed=round(float(np.mean([r['fire'] for r, a in zip(rows, aimed) if a])), 4) if aimed.any() else None,
                hits_per_shot=round(float(sum(r['hit'] for r in rows) / max(sum(r['fire'] for r in rows), 1)), 4),
                weapon_pistol_frac_vis=round(float(np.mean([r['weapon'] == 2 for r, v in zip(rows, vis) if v])), 4) if vis.any() else None,
                frags=rows[-1]['frags'] if rows else 0.0, deaths=rows[-1]['deaths'] if rows else 0.0)


def run_teacher(map_name, seeds):
    cfg = replace(DM, map=map_name)
    var = Variant(f'teach_{map_name}', pwads=(WAD,), split='test', kind='map', doom_map=map_name)
    teacher = DMTeacher(cfg)
    out = []
    for s in seeds:
        env = DeathmatchEnv(cfg, var)
        obs = env.reset(s)
        teacher.reset()
        rows = []; prev = (0.0, 0); done = False
        while not done:
            p = env.privileged()
            act = teacher(obs, p)
            rows.append(funnel_step(p, act, prev))
            prev = (float(p.damage), int(p.hits))
            obs, _, done = env.step(act)
        env.close()
        st = summarize(rows); st['seed'] = s
        out.append(st)
        print(f"[teacher] {map_name} {s} frags={st['frags']} vis={st['vis_frac']} aim14={st['aim_frac14']}", flush=True)
    return out


def run_weapon_rule(map_name, seeds):
    cfg = replace(DM, map=map_name)
    var = Variant(f'wr_{map_name}', pwads=(WAD,), split='test', kind='map', doom_map=map_name)
    model = load_model(CKPT, cfg)
    agent = DMAgent(model, escape=True, zero_aim_res=True, zero_trk_res=True)
    out = []
    for s in seeds:
        env = DeathmatchEnv(cfg, var)
        obs = env.reset(s)
        agent.reset()
        done = False; switches = 0
        while not done:
            p = env.privileged()
            agent._esc_update()
            lg = agent._step(obs.frames, obs.vec, obs.first)[0]
            act = tuple(int(x.argmax()) for x in split_logits(lg))
            # weapon rule (oracle arm): pistol in hand but a better weapon usable -> switch
            if int(p.weapon) == 2:
                dist = 999.0
                vis = [l for l in p.labels if l.object_name == 'DoomPlayer' and p.vis_px.get(l.object_id, 0) > 0]
                if vis:
                    dist = min(math.hypot(l.x - p.px, l.y - p.py) for l in vis)
                bw = best_weapon(p.owned, p.slot_ammo, dist)
                if bw is not None and int(bw) != 2 and act[3] == 0:
                    act = (act[0], act[1], act[2], 1)
                    switches += 1
            act = agent._esc_apply(act)
            if getattr(agent.model, 'arch', 'dmnet') in ('fastloop', 'corticalloop'):
                agent._prev_action = torch.tensor([[act]], device=agent.dev, dtype=torch.long)
            obs, _, done = env.step(act)
        env.close()
        pf = float(p.frags)
        out.append(dict(seed=s, frags=pf, deaths=float(p.deaths), switches=switches))
        print(f"[weapon-rule] {map_name} {s} frags={pf} switches={switches}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher-funnel', action='store_true')
    ap.add_argument('--weapon-rule', action='store_true')
    ap.add_argument('--maps', default='map01,map23,map31')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--seed-start', type=int, default=54000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {}
    if a.teacher_funnel:
        for m in a.maps.split(','):
            seeds = list(range(a.seed_start, a.seed_start + a.n))
            eps = run_teacher(m, seeds)
            agg = {k: (round(float(np.mean([e[k] for e in eps if e[k] is not None])), 4)
                        if any(e[k] is not None for e in eps) else None)
                   for k in ('vis_frac', 'aim_frac5', 'aim_frac14', 'aim_err_med', 'fire_recall_aimed',
                             'hits_per_shot', 'weapon_pistol_frac_vis', 'frags')}
            res[m] = dict(agg=agg, episodes=eps)
            print('[teacher-agg]', m, agg, flush=True)
    if a.weapon_rule:
        base = json.load(open('reports/dm/geoloop_funnel.json'))['_episodes']
        for m in ('map01', 'map23'):
            seeds = list(range(53000, 53024))
            eps = run_weapon_rule(m, seeds)
            bmap = {e['seed']: e['frags'] for e in base[m]}
            d = np.array([e['frags'] - bmap[e['seed']] for e in eps if e['seed'] in bmap])
            res[m + '_weapon_rule'] = dict(
                frags=round(float(np.mean([e['frags'] for e in eps])), 4),
                baseline_frags=round(float(np.mean([bmap[e['seed']] for e in eps])), 4),
                paired_delta=round(float(d.mean()), 4),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                switches_total=int(sum(e['switches'] for e in eps)), episodes=eps)
            print('[weapon-rule-agg]', m, {k: res[m + '_weapon_rule'][k] for k in
                  ('frags', 'baseline_frags', 'paired_delta', 'wins', 'losses', 'ties')}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
