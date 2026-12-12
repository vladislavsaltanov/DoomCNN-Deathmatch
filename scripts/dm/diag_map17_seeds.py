"""Falsifier step 0 (minimax): are MAP17 catastrophe seeds policy-independent?
Run noop + random-move executors on cat seeds (51002/03/10/22) + healthy controls
(51000/51009) on MAP17; stuck_share via evaluate.stuck_steps. If noop reproduces
~.80-.89 stuck, catastrophes measure the map/spawn, not the policy."""
import json

import numpy as np

from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.evaluate import stuck_steps
from doomagent.variants import Variant
from dataclasses import replace

SEEDS = [51002, 51003, 51010, 51022, 51000, 51009]
WAD = 'data/dm/obsidian_dm_v1.wad'


def run_one(seed, mode):
    cfg = replace(DM, map='map17')
    v = Variant('obs_map17', pwads=(WAD,), split='train', kind='map', doom_map='map17')
    env = DeathmatchEnv(cfg, v)
    rng = np.random.default_rng(0)
    obs = env.reset(seed)
    pos, enemy, first = [], [], []
    done = False
    while not done:
        if mode == 'noop':
            act = (0, 0, 0, 0)
        else:
            act = (int(rng.integers(0, 5)), int(rng.integers(0, 3)), 0, 0)
        obs, _, done = env.step(act)
        p = env.privileged()
        pos.append((p.px, p.py))
        enemy.append(len(p.labels) > 0)
        first.append(bool(obs.first))
    env.close()
    n_stuck = stuck_steps(pos, enemy, first)
    return dict(seed=seed, mode=mode, stuck_share=n_stuck / max(len(pos), 1), steps=len(pos))


def main():
    out = []
    for mode in ('noop', 'random'):
        for s in SEEDS:
            r = run_one(s, mode)
            out.append(r)
            print(r, flush=True)
    with open('reports/dm/diag_map17_seeds.json', 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
