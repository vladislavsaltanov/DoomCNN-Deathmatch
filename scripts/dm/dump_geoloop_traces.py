"""GEO-LOOP Step C: single unified instrumented trace dump.

One rollout pass serving Frag Funnel (Шаг 3.1) + Phase-1 falsifiers
(F4-RF2O scans/pose/actions, F2-SE2 reprojection, F3a/F3b labels offline).
Per-step lightweight .npz (no frames): prox_depth/conf (T,16), pose (T,3)
[x,y,yaw_deg], policy/executed actions (T,4), move_logits (T,9) fp16,
life_reset, esc_latched, stk_cnt + funnel fields (n_vis_bots, min_bot_dist,
aim_err_deg, weapon, health, ammo, damage_dealt, hit_event, frags, deaths).
Sectors (*.pkl per map) dumped from env.privileged() on first episode.

Usage: --out-dir data/dm_traces_geoloop --v2-maps MAP03,MAP07 --v2-wad data/dm/obsidian_dm_v2.wad
"""
import argparse
import math
import os
import pickle
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.agent import DMAgent
from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.model import load_model, split_logits
from doomagent.variants import Variant

CKPT = 'runs/dm/triloop_ppo/step_00602k.pt'
WAD_V1 = 'data/dm/obsidian_dm_v1.wad'
CATS = {'map23': [53001, 53010, 53016, 53019, 53031, 53036, 53037],
        'map31': [53016, 53029, 53035]}


def seed_plan():
    plan = {'map01': sorted(set(range(53000, 53024)) | {53029}),
            'map23': sorted(set(range(53000, 53024)) | set(CATS['map23'])),
            'map31': sorted(set(range(53000, 53024)) | set(CATS['map31']))}
    return plan


def make_agent(model, no_aim_trk):
    agent = DMAgent(model, escape=True, zero_aim_res=no_aim_trk, zero_trk_res=no_aim_trk)
    # record proximity outputs without touching the graph path
    rec = {}
    _fwd = model.proximity.forward

    def wrapped(x):
        po = _fwd(x)
        rec['depth'] = po['depth'].detach().cpu().clone().float().numpy().reshape(-1, 16)
        rec['conf_logit'] = po['conf_logit'].detach().cpu().clone().float().numpy().reshape(-1, 16)
        return po
    model.proximity.forward = wrapped
    return agent, rec


def act_logged(agent, frames, vec, first):
    """DMAgent.act logic (shared esc helpers) + policy logits capture."""
    agent._esc_update()
    lg = agent._step(frames, vec, first)[0]
    pol = tuple(int(x.argmax()) for x in split_logits(lg))
    move_lg = split_logits(lg)[0].detach().cpu().numpy().astype(np.float16)
    exe = agent._esc_apply(pol)
    if getattr(agent.model, 'arch', 'dmnet') in ('fastloop', 'corticalloop'):
        agent._prev_action = torch.tensor([[exe]], device=agent.dev, dtype=torch.long)
    return pol, exe, move_lg


def run_episode(seed, agent, rec, cfg, variant, sectors_dir, map_name):
    env = DeathmatchEnv(cfg, variant)
    obs = env.reset(seed)
    agent.reset()
    # prox_conf = sigmoid(conf_logit) probability (cache convention is RAW logit, see smoke check 4)
    F = {k: [] for k in ('prox_depth', 'prox_conf', 'prox_conf_logit', 'pose', 'policy_action', 'executed_action',
                        'move_logits', 'life_reset', 'esc_latched', 'stk_cnt', 'n_vis_bots', 'enemy_any',
                        'min_bot_dist', 'aim_err_deg', 'weapon', 'health', 'ammo',
                        'damage_dealt', 'hit_event', 'frags', 'deaths')}
    prev_damage, prev_hits = 0.0, 0
    done = False
    while not done:
        p = env.privileged()
        pol, exe, mlg = act_logged(agent, obs.frames, obs.vec, obs.first)
        F['prox_depth'].append(rec['depth'][0])
        _lg = rec['conf_logit'][0]
        F['prox_conf_logit'].append(_lg)
        F['prox_conf'].append(1.0 / (1.0 + np.exp(-_lg)))
        F['pose'].append((p.px, p.py, p.angle))
        F['policy_action'].append(pol); F['executed_action'].append(exe)
        F['move_logits'].append(mlg)
        F['life_reset'].append(bool(obs.first))
        F['esc_latched'].append(bool(agent._esc_latched))
        F['stk_cnt'].append(float(agent.h.stk_cnt[0]) if agent.h is not None
                            and agent.h.stk_cnt is not None else 0.0)
        vis = [l for l in p.labels if l.object_name == 'DoomPlayer' and p.vis_px.get(l.object_id, 0) > 0]
        F['enemy_any'].append(any(l.object_name == 'DoomPlayer' for l in p.labels))
        F['n_vis_bots'].append(len(vis))
        if vis:
            ds = [math.hypot(l.x - p.px, l.y - p.py) for l in vis]
            j = int(np.argmin(ds))
            F['min_bot_dist'].append(ds[j])
            want = math.degrees(math.atan2(vis[j].y - p.py, vis[j].x - p.px))
            F['aim_err_deg'].append(abs((want - p.angle + 180) % 360 - 180))
        else:
            F['min_bot_dist'].append(-1.0); F['aim_err_deg'].append(-1.0)
        F['weapon'].append(int(p.weapon)); F['health'].append(float(p.health))
        F['ammo'].append(float(p.ammo))
        F['damage_dealt'].append(float(p.damage - prev_damage))
        F['hit_event'].append(int(p.hits > prev_hits))
        F['frags'].append(float(p.frags)); F['deaths'].append(float(p.deaths))
        prev_damage, prev_hits = float(p.damage), int(p.hits)
        if sectors_dir and not os.path.exists(os.path.join(sectors_dir, f'{map_name}.pkl')):
            os.makedirs(sectors_dir, exist_ok=True)
            with open(os.path.join(sectors_dir, f'{map_name}.pkl'), 'wb') as fh:
                pickle.dump(p.sectors, fh)
        obs, _, done = env.step(exe)
    env.close()
    out = {}
    for k, v in F.items():
        out[k] = np.asarray(v)
    out['seed'] = np.int64(seed)
    return out


def run_plain(seed, agent, cfg, variant):
    """Reference path: DMAgent.act() (eval_corticalloop_live policy path)."""
    from doomagent.dm.evaluate import stuck_steps
    env = DeathmatchEnv(cfg, variant)
    obs = env.reset(seed)
    agent.reset()
    pos, enemy, first, acts = [], [], [], []
    done = False
    while not done:
        act = agent.act(obs.frames, obs.vec, obs.first)
        p = env.privileged()
        pos.append((p.px, p.py)); enemy.append(any(l.object_name == 'DoomPlayer' for l in p.labels))
        first.append(bool(obs.first)); acts.append(act)
        obs, _, done = env.step(act)
    env.close()
    return dict(acts=np.array(acts), frags=float(p.frags),
                stuck=float(stuck_steps(pos, enemy, first) / max(len(pos), 1)))


def smoke_test(no_aim_trk):
    """4 pre-rollout checks on MAP01 seed 53029. Raises AssertionError on any drift."""
    from doomagent.dm.actions import TURN_DEG
    from doomagent.dm.evaluate import stuck_steps
    cfg = replace(DM, map='map01')
    var = Variant('geoloop_map01', pwads=(WAD_V1,), split='test', kind='map', doom_map='map01')
    model = load_model(CKPT, cfg)
    agent, rec = make_agent(model, no_aim_trk)
    d = run_episode(53029, agent, rec, cfg, var, None, 'map01')
    ref = run_plain(53029, agent, cfg, var)
    # 1) rollout parity vs DMAgent.act path
    assert np.array_equal(d['executed_action'].astype(int), ref['acts'].astype(int)), 'action stream drift'
    assert float(d['frags'][-1]) == ref['frags'], (d['frags'][-1], ref['frags'])
    st = stuck_steps(list(map(tuple, d['pose'][:, :2])), list(d['enemy_any']), list(d['life_reset'])) / len(d['pose'])
    assert abs(st - ref['stuck']) < 1e-9, (st, ref['stuck'])
    print(f'[smoke1 PASS] parity frags={ref["frags"]} stuck={st:.4f} T={len(d["pose"])}', flush=True)
    # 2) prox_conf units: dump prob in [0,1]; raw logit wider
    assert d['prox_conf'].min() >= 0.0 and d['prox_conf'].max() <= 1.0
    assert d['prox_conf_logit'].max() > 1.0 or d['prox_conf_logit'].min() < 0.0
    assert np.allclose(d['prox_conf'], 1 / (1 + np.exp(-d['prox_conf_logit'])), atol=1e-3)
    print('[smoke2 PASS] prox_conf=sigmoid(logit) in [0,1]; logit raw range '
          f'[{d["prox_conf_logit"].min():.2f},{d["prox_conf_logit"].max():.2f}]', flush=True)
    # 3) buffer/alignment: equal lengths; teleports only at life_reset ticks
    T = len(d['pose'])
    assert all(len(v) == T for v in d.values()), 'field length mismatch'
    jumps = np.hypot(np.diff(d['pose'][:, 0]), np.diff(d['pose'][:, 1]))
    tele = np.where(jumps > 100.0)[0]
    assert all(d['life_reset'][t + 1] for t in tele), f'teleport without life_reset at {tele}'
    print(f'[smoke3 PASS] all fields T={T}; teleports={len(tele)} all at life_reset; '
          f'first20 pose/prox recorded pre-step', flush=True)
    # 4) train-cache parity: cache prox_conf is raw logit; yaw sign matches dagger episodes
    import glob
    cf = sorted(glob.glob('data/dm_cache_triloop_fp16/dagger_triloop/*.npz'))[0]
    cc = np.load(cf)['prox_conf'].astype(np.float32)
    assert cc.max() > 1.0 or cc.min() < 0.0, 'cache prox_conf unexpected units (prob?)'
    cache_note = f'cache prox_conf RAW LOGIT range [{cc.min():.2f},{cc.max():.2f}] (sigmoid before 0.5 mask)'
    df = sorted(glob.glob('data/dm/dagger_triloop/*.npz'))[0]
    e = np.load(df)
    dpose, dexe = e['pose'], e['executed']
    dyaw = (dpose[1:, 2] - dpose[:-1, 2] + 180) % 360 - 180
    cmd = np.asarray([TURN_DEG[t] for t in dexe[:-1, 1]], dtype=np.float64)
    ok = np.abs(dyaw) < 170
    err_train = float(np.median(np.abs(dyaw[ok] - cmd[ok])))
    dyaw2 = (d['pose'][1:, 2] - d['pose'][:-1, 2] + 180) % 360 - 180
    cmd2 = np.asarray([TURN_DEG[t] for t in d['executed_action'][:-1, 1].astype(int)], dtype=np.float64)
    ok2 = (~d['life_reset'][1:]) & (np.abs(dyaw2) < 170)
    err_dump = float(np.median(np.abs(dyaw2[ok2] - cmd2[ok2])))
    assert err_train < 1.0 and err_dump < 1.0, (err_train, err_dump)
    print(f'[smoke4 PASS] {cache_note}; yaw median|err| train={err_train:.4f}deg dump={err_dump:.4f}deg '
          '(same TURN_DEG sign convention)', flush=True)
    print('[smoke] ALL 4 CHECKS PASS', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='data/dm_traces_geoloop')
    ap.add_argument('--sectors-dir', default='data/dm_h1/sectors_v2')
    ap.add_argument('--v2-maps', default='', help='comma list e.g. MAP03,MAP07 (uses --v2-wad)')
    ap.add_argument('--v2-wad', default='data/dm/obsidian_dm_v2.wad')
    ap.add_argument('--v2-seeds', type=int, default=8)
    ap.add_argument('--no-aim-trk', action='store_true')
    ap.add_argument('--maps', default='map01,map23,map31')
    ap.add_argument('--limit', type=int, default=0, help='max seeds per map (smoke)')
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--smoke-test', action='store_true', help='run 4 pre-rollout checks on MAP01 53029 and exit')
    a = ap.parse_args()
    if a.smoke_test:
        smoke_test(a.no_aim_trk)
        return
    os.makedirs(a.out_dir, exist_ok=True)
    model = load_model(a.ckpt, DM)
    agent, rec = make_agent(model, a.no_aim_trk)
    groups = []
    plan = seed_plan()
    for m in a.maps.split(','):
        if m:
            groups.append((m, WAD_V1, plan[m][:a.limit] if a.limit else plan[m]))
    for m in a.v2_maps.split(','):
        if m:
            lm = m.lower()
            groups.append((lm, a.v2_wad, list(range(80000, 80000 + a.v2_seeds))))
    total = 0
    for map_name, wad, seeds in groups:
        cfg = replace(DM, map=map_name)
        var = Variant(f'geoloop_{map_name}', pwads=(wad,), split='test', kind='map', doom_map=map_name)
        for s in seeds:
            outp = os.path.join(a.out_dir, f'{map_name}_{s}.npz')
            if os.path.exists(outp):
                continue
            d = run_episode(s, agent, rec, cfg, var, a.sectors_dir, map_name)
            np.savez_compressed(outp, **d)
            total += 1
            print(f'[dump] {outp} T={len(d["pose"])} esc_steps~{int(d["esc_latched"].sum())}', flush=True)
    print(f'done: {total} new episodes -> {a.out_dir}', flush=True)


if __name__ == '__main__':
    main()
