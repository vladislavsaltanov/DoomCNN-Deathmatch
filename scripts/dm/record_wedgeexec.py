"""WedgeExec recording (GEO-LOOP V7): synthetic wedge states on TRAIN maps.

Executor: scripted drive into the nearest wall (raycast from priv sectors),
press FORWARD/diagonal for 24 steps, then release to the student chooser.
Teacher labels every step (record_match). Data Gate (checked after):
teacher-vs-executed move disagreement in wedge+recovery window >= 70%.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.actions import TURN_DEG
from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.model import load_model
from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import bearing_offsets, raycast_depths
from doomagent.dm.record import record_dataset
from doomagent.variants import Variant

OFFS = bearing_offsets()


class WedgeExecutor:
    def __init__(self, chooser, press_max=48, max_cycles=3):
        self.chooser = chooser
        self.press_max = int(press_max)
        self.max_cycles = int(max_cycles)
        self.walls = None
        self.reset()

    def reset(self, seed=None):
        self.chooser.reset()
        self.t = 0
        self.cycle = 0
        self.phase = 'plan'   # plan -> turn -> press -> release
        self.phase_t = 0
        self.press_left = 0
        self.stall = 0
        self.prev_xy = None
        self.target_bearing = 0.0
        self.wedge_type = 0
        self._turned = 0.0
        self.seed = seed

    def _plan(self, priv):
        if self.walls is None or getattr(self, '_walls_key', None) != id(priv.sectors):
            self.walls = walls_from_sectors(priv.sectors)
            self._walls_key = id(priv.sectors)
        d = raycast_depths(self.walls, float(priv.px), float(priv.py), float(priv.angle))
        j = int(np.argmin(d))
        self.target_bearing = float(OFFS[j])
        self.wedge_type = (self.seed or 0) % 2
        self.phase = 'turn'
        self.phase_t = 0
        self._turned = 0.0
        self.stall = 0
        self.prev_xy = np.array([priv.px, priv.py])

    def __call__(self, obs, priv, label=None):
        self.t += 1
        if obs.first and self.t > 1 and self.cycle < self.max_cycles:
            self.phase = 'plan'  # respawn: wedge again
            self.cycle += 1
            self.stall = 0
            self.prev_xy = None
        if self.phase == 'plan':
            self._plan(priv)
        if self.phase == 'turn':
            self.phase_t += 1
            rem = self.target_bearing - self._turned
            if abs(rem) <= 5.6 or self.phase_t > 14:
                self.phase = 'press'
                self.phase_t = 0
                self.press_left = self.press_max
            else:
                cand = sorted(range(len(TURN_DEG)), key=lambda i: abs(TURN_DEG[i] - rem))
                ti = cand[0] if TURN_DEG[cand[0]] != 0 else cand[1]
                self._turned += TURN_DEG[ti]
                return (0, ti, 0, 0)
        if self.phase == 'press':
            # press until true contact: commanded move but ~zero displacement for 3 steps
            xy = np.array([priv.px, priv.py])
            if self.prev_xy is not None and float(np.hypot(*(xy - self.prev_xy))) < 2.0:
                self.stall += 1
            else:
                self.stall = 0
            self.prev_xy = xy
            self.phase_t += 1
            if self.stall >= 3 or self.phase_t > self.press_max:
                self.phase = 'release'
                self.stall = 0
                return self.chooser(obs, priv)
            mv = 1 if self.wedge_type == 0 else (5 if self.target_bearing > 0 else 6)
            return (mv, 0, 0, 0)
        return self.chooser(obs, priv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/dm/triloop_ppo/step_00602k.pt')
    ap.add_argument('--out', default='data/dm/wedgeexec')
    ap.add_argument('--maps-file', default='configs/dm/obsidian_dm_v1.json')
    ap.add_argument('--matches-per-variant', type=int, default=4)
    ap.add_argument('--seed-start', type=int, default=61000)
    ap.add_argument('--num-loops', type=int, default=4)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    cfg = replace(DM, depth=True)
    model = load_model(args.ckpt, cfg)
    state, mem = model.state_dict(), model.memory
    del model
    chooser = DMChooser(state, mem, cfg, keep_diag=False, num_loops=int(args.num_loops))
    executor = WedgeExecutor(chooser)

    md = json.load(open(args.maps_file))
    wad = md['pwad']
    names = [m.lower() for m in md['maps']['train']]
    plan = []
    for i, m in enumerate(names):
        seeds = tuple(args.seed_start + i * 100 + j for j in range(args.matches_per_variant))
        plan.append((Variant('obs_' + m, pwads=(wad,), split='train', kind='map', doom_map=m), seeds))
    print(f'wedgeexec: {len(plan)} train variants x {args.matches_per_variant} -> {args.out}', flush=True)
    record_dataset(args.out, plan, executor, cfg, workers=args.workers)
    print(open(os.path.join(args.out, 'meta.json')).read(), flush=True)


if __name__ == '__main__':
    main()
