"""Step B (Minimax plan): privileged teacher ceiling on MAP01/17/23, fresh seeds 52000+.

Records pure-teacher matches (executor returns the teacher label) and summarizes frags
(counters delta), deaths, hits_per_shot, and gate-definition stuck share
(compute_positional_stuck, STUCK_STEPS=35/STUCK_DIST=24) per map.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json
from dataclasses import replace

import numpy as np

from doomagent.dm.config import DM
from doomagent.dm.corticalloop_s3 import compute_positional_stuck
from doomagent.dm.record import record_dataset
from doomagent.variants import Variant

WAD = 'data/dm/obsidian_dm_v1.wad'
MAPS = ['map01', 'map17', 'map23']
SEED0 = 52000
N = 24


class TeacherExecutor:
    def reset(self, seed=None):
        pass

    def __call__(self, obs, priv, label=None):
        return label


def main():
    plan = []
    for i, m in enumerate(MAPS):
        v = Variant(f'obs_{m}', pwads=(WAD,), split='train', kind='map', doom_map=m)
        plan.append((v, tuple(SEED0 + i * 1000 + j for j in range(N))))
    out = 'data/dm/teacher_ceiling'
    cfg = replace(DM, depth=False, cheats=True)
    record_dataset(out, plan, TeacherExecutor(), cfg, workers=2, live=False)
    res = {}
    for i, m in enumerate(MAPS):
        eps = []
        for j in range(N):
            seed = SEED0 + i * 1000 + j
            p = os.path.join(out, f'ep_obs_{m}_{seed}.npz')
            if not os.path.exists(p):
                import glob
                cand = sorted(glob.glob(os.path.join(out, f'*_{seed}.npz')))
                if not cand:
                    print('missing', p, flush=True)
                    continue
                p = cand[0]
            with np.load(p) as z:
                pose = np.asarray(z['pose'], dtype=np.float64)
                counters = np.asarray(z['counters'], dtype=np.float64)
                first = np.asarray(z['first'], dtype=bool)
                botv = np.asarray(z['bot_visible'], dtype=bool)
            frags = float(counters[-1, 0] - counters[0, 0])
            deaths = float(counters[-1, 1] - counters[0, 1])
            hits = float(counters[-1, 2] - counters[0, 2])
            stuck = compute_positional_stuck(first, pose, botv)
            eps.append(dict(seed=seed, frags=frags, deaths=deaths, hits=hits,
                            stuck_share=float(stuck.mean()), steps=len(pose)))
        shots = sum(e['hits'] for e in eps)
        res[m] = dict(n=len(eps), frags=float(np.mean([e['frags'] for e in eps])),
                      stuck_share=float(np.mean([e['stuck_share'] for e in eps])),
                      bad30=[e['seed'] for e in eps if e['stuck_share'] >= 0.30],
                      deaths=float(np.mean([e['deaths'] for e in eps])),
                      episodes=eps)
        print(m, {k: res[m][k] for k in ('n', 'frags', 'stuck_share', 'deaths')}, 'bad30', res[m]['bad30'], flush=True)
    os.makedirs('reports/dm', exist_ok=True)
    json.dump(res, open('reports/dm/teacher_ceiling.json', 'w'), indent=2)
    print('saved reports/dm/teacher_ceiling.json', flush=True)


if __name__ == '__main__':
    main()
