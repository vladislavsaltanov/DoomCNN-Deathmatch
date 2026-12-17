"""Step 0 diagnostic for Frontier-DAgger (Muse proposal):
coverage of walkable NavGrid cells (student 204k deploy vs teacher on same maps/seeds),
frontier-turn/move agreement of deployed policy with frontier label computed from
NavGrid + student's own visited set (no privileged teacher goal).

Uses the 4 deploy-state matches already recorded in data/dm_dagger_probe (obs215 map07/map10)
and plays the rule-based teacher on the same variants/seeds.
"""
import argparse
import glob
import heapq
import json
import math
import os
import sys

import numpy as np

from doomagent.dm.actions import FORWARD, STAY
from doomagent.dm.aim import pick_turn, target_angle
from doomagent.dm.config import DM, STEP_HEIGHT
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.nav import nav_for, lookahead
from doomagent.dm.teacher import DMTeacher, visible_bots, NAV_TOL, WALK_MAX
from doomagent.dm.weapons import WEAPONS
from doomagent.variants import Variant

DIRS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


def load_pack_map(manifest, variant_name):
    for p in manifest['packs']:
        for m in p['maps']:
            if f"{p['prefix']}_{m.lower()}" == variant_name:
                v = Variant(variant_name, pwads=(p['pwad'],), split='train', kind='map', doom_map=m.lower())
                return v
    raise KeyError(variant_name)


def nav_for_variant(v):
    env = DeathmatchEnv(DM, v)
    env.reset(1)
    nav = nav_for(env.sectors)
    env.close()
    return nav


def coverage(nav, pose):
    walk = nav.largest_component()
    n = int(walk.sum())
    seen = set()
    cov = []
    for x, y, _a in pose:
        i, j = nav.cell_of(float(x), float(y))
        if walk[i, j]:
            seen.add((i, j))
        cov.append(len(seen) / max(n, 1))
    cov = np.asarray(cov)
    return dict(cov50=float(cov[len(cov) // 2]), cov100=float(cov[-1]), n_walk=n)


def weapon_rank_series(weapon):
    return np.array([WEAPONS[int(w)].rank if int(w) in WEAPONS else 0 for w in weapon])


class FrontierLabeler:
    def __init__(self, nav):
        self.nav = nav
        self.walk = nav.largest_component()
        self.ny, self.nx = self.walk.shape
        self.floor = nav.floor

    def label(self, x, y, angle, visited):
        nav, walk = self.nav, self.walk
        unv = walk & ~visited
        if not unv.any():
            return None
        cnt = np.zeros(walk.shape, np.int16)
        for di, dj in DIRS:
            ys = slice(max(0, -di), min(self.ny, self.ny - di))
            xs = slice(max(0, -dj), min(self.nx, self.nx - dj))
            sy = slice(max(0, di), min(self.ny, self.ny + di))
            sx = slice(max(0, dj), min(self.nx, self.nx + dj))
            cnt[ys, xs] += unv[sy, sx]
        frontier = unv & (cnt >= 4)
        if not frontier.any():
            return None
        s = nav.nearest_walkable(*nav.cell_of(x, y))
        if not walk[s]:
            return None
        # Dijkstra from current cell; first frontier cell popped is the nearest by path
        INF = float('inf')
        dist = np.full(walk.shape, INF, np.float32)
        prev = {}
        dist[s] = 0.0
        heap = [(0.0, s)]
        best = None
        while heap:
            d, a = heapq.heappop(heap)
            if d > dist[a]:
                continue
            if frontier[a]:
                best = a
                break
            for di, dj in DIRS:
                b = (a[0] + di, a[1] + dj)
                if not (0 <= b[0] < self.ny and 0 <= b[1] < self.nx) or not walk[b]:
                    continue
                fa, fb = self.floor[a], self.floor[b]
                if math.isnan(fa) or math.isnan(fb) or abs(fb - fa) > STEP_HEIGHT:
                    continue
                if di and dj and not (walk[a[0] + di, a[1]] and walk[a[0], a[1] + dj]):
                    continue
                nd = d + (1.41421356 if di and dj else 1.0)
                if nd < dist[b]:
                    dist[b] = nd
                    prev[b] = a
                    heapq.heappush(heap, (nd, b))
        if best is None:
            return None
        path = []
        a = best
        while a is not None:
            path.append(nav.center(*a))
            a = prev.get(a)
        path.reverse()
        la = lookahead(path, x, y, 64.0)
        if la is None:
            return None
        rel = target_angle(x, y, angle, la[0], la[1])
        move = FORWARD if abs(rel) < WALK_MAX else STAY
        turn = pick_turn(rel, NAV_TOL)
        return int(move), int(turn)


def play_teacher(v, seed):
    env = DeathmatchEnv(DM, v)
    teacher = DMTeacher(DM)
    obs = env.reset(seed)
    teacher.reset()
    nav = nav_for(env.sectors)
    pose, first, botvis, weapon, actions = [], [], [], [], []
    done = False
    while not done:
        p = env.privileged()
        a = tuple(int(x) for x in teacher(obs, p))
        pose.append((p.px, p.py, p.angle))
        first.append(bool(obs.first))
        botvis.append(bool(visible_bots(p.labels, p.px, p.py, DM.width, p.vis_px, DM.min_vis_px)))
        weapon.append(int(p.weapon))
        actions.append(a)
        obs, _r, done = env.step(a)
    env.close()
    return dict(pose=np.asarray(pose, np.float32), first=np.asarray(first, bool),
                bot_visible=np.asarray(botvis, bool), weapon=np.asarray(weapon, np.int16),
                executed=np.asarray(actions, np.int64)), nav


def frontier_agreement(nav, pose, first, bot_visible, actions):
    lab = FrontierLabeler(nav)
    visited = np.zeros(nav.walk.shape, bool)
    n_valid = 0
    turn_match = move_match = 0
    turn_match_nz = 0
    n_turn_nz = 0
    methods = {0: 0, 1: 0}
    for t in range(len(pose)):
        x, y, ang = (float(v) for v in pose[t])
        if first[t]:
            visited[:] = False
        i, j = nav.cell_of(x, y)
        if 0 <= i < visited.shape[0] and 0 <= j < visited.shape[1] and nav.walk[i, j]:
            visited[i, j] = True
        if bot_visible[t]:
            continue
        fl = lab.label(x, y, ang, visited)
        if fl is None:
            continue
        fm, ft = fl
        am, at = int(actions[t, 0]), int(actions[t, 1])
        n_valid += 1
        move_match += int(am == fm)
        turn_match += int(at == ft)
        if ft != 0:
            n_turn_nz += 1
            turn_match_nz += int(at == ft)
        methods[int(at == ft)] += 1
    return dict(n_valid=int(n_valid), move_acc=round(move_match / max(n_valid, 1), 4),
                turn_acc=round(turn_match / max(n_valid, 1), 4),
                turn_acc_label_nz=round(turn_match_nz / max(n_turn_nz, 1), 4),
                n_turn_label_nz=int(n_turn_nz),
                turn_agree_nz=round(turn_match_nz / max(n_turn_nz, 1), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe-root', default='data/dm_dagger_probe')
    ap.add_argument('--maps-file', default='configs/dm/train_packs.json')
    ap.add_argument('--report', default='reports/dm/frontier_probe_report.json')
    a = ap.parse_args()
    man = json.load(open(a.maps_file))
    files = sorted(glob.glob(os.path.join(a.probe_root, '*', 'ep_*.npz')))
    if not files:
        raise SystemExit('no probe files')
    out = dict(matches=[], summary={})
    for f in files:
        with np.load(f) as s:
            vname = str(s['variant'])
            seed = int(s['seed'])
            s_pose = np.asarray(s['pose'], np.float32)
            s_first = np.asarray(s['first'], bool)
            s_vis = np.asarray(s['bot_visible'], bool)
            s_act = np.asarray(s['executed'], np.int64)
            s_weap = np.asarray(s['weapon'], np.int16)
        v = load_pack_map(man, vname)
        # teacher on the same variant & seed
        t, nav = play_teacher(v, seed)
        # student uses teacher rollout's nav if same map; if nav cached by sectors identity it's identical anyway
        stu_cov = coverage(nav, s_pose)
        tch_cov = coverage(nav, t['pose'])
        stu_agree = frontier_agreement(nav, s_pose, s_first, s_vis, s_act)
        tch_agree = frontier_agreement(nav, t['pose'], t['first'], t['bot_visible'], t['executed'])
        sr = weapon_rank_series(s_weap)
        tr = weapon_rank_series(t['weapon'])
        rec = dict(
            file=os.path.basename(f), variant=vname, seed=seed, steps=len(s_pose),
            student=dict(cov50=round(stu_cov['cov50'], 4), cov100=round(stu_cov['cov100'], 4),
                         frontier=stu_agree,
                         weapon_rank_mid=round(float(sr[len(sr) // 2]), 2), weapon_rank_end=round(float(sr[-1]), 2)),
            teacher=dict(cov50=round(tch_cov['cov50'], 4), cov100=round(tch_cov['cov100'], 4),
                         frontier=tch_agree,
                         weapon_rank_mid=round(float(tr[len(tr) // 2]), 2), weapon_rank_end=round(float(tr[-1]), 2)),
            n_walk=stu_cov['n_walk'])
        out['matches'].append(rec)
        print(json.dumps(rec), flush=True)

    ms = out['matches']
    def mean_of(getter):
        vals = [getter(m) for m in ms]
        return round(float(np.mean(vals)), 4)
    scov50 = mean_of(lambda m: m['student']['cov50']); scov100 = mean_of(lambda m: m['student']['cov100'])
    tcov50 = mean_of(lambda m: m['teacher']['cov50']); tcov100 = mean_of(lambda m: m['teacher']['cov100'])
    sft = mean_of(lambda m: m['student']['frontier']['turn_acc'])
    sfm = mean_of(lambda m: m['student']['frontier']['move_acc'])
    sft_nz = mean_of(lambda m: m['student']['frontier']['turn_acc_label_nz'])
    tft = mean_of(lambda m: m['teacher']['frontier']['turn_acc'])
    t_s_mid = mean_of(lambda m: m['student']['weapon_rank_mid']); t_t_mid = mean_of(lambda m: m['teacher']['weapon_rank_mid'])
    summary = dict(
        n_matches=len(ms),
        student_cov50=scov50, student_cov100=scov100, teacher_cov50=tcov50, teacher_cov100=tcov100,
        coverage_ratio_50=round(scov50 / max(tcov50, 1e-9), 3), coverage_ratio_100=round(scov100 / max(tcov100, 1e-9), 3),
        frontier_student_turn_acc=round(sft, 4), frontier_student_move_acc=round(sfm, 4),
        frontier_student_turn_acc_label_nz=round(sft_nz, 4),
        frontier_teacher_turn_acc=round(tft, 4),
        weapon_rank_mid_student=t_s_mid, weapon_rank_mid_teacher=t_t_mid)
    summary['GO'] = bool(summary['student_cov100'] < 0.8 * summary['teacher_cov100'] and sft < 0.50)
    out['summary'] = summary
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    json.dump(out, open(a.report, 'w'), indent=2)
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
