"""H2 round-0 recording (owner-approved counts): teacher executor on OOD mix
MAP17/23/27/31 x16 + obsidian train maps x2 = 110 matches, seeds 60000+ disjoint
from all gates, depth recorded. Output format = standard dm records (frames+pose+
teacher labels+depth aux). Plan: reports/dm/h2_vision_plan_2026-12-12.md Task 1."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json
from dataclasses import replace

from doomagent.dm.config import DM
from doomagent.dm.record import record_dataset
from doomagent.variants import Variant

WAD = 'data/dm/obsidian_dm_v1.wad'
OOD = ['map17', 'map23', 'map27', 'map31']


class TeacherExecutor:
    def reset(self, seed=None):
        pass

    def __call__(self, obs, priv, label=None):
        return label


def main():
    md = json.load(open('configs/dm/obsidian_dm_v1.json'))
    train_maps = [m.lower() for m in md['maps']['train']]
    plan = []
    for i, m in enumerate(OOD):
        v = Variant(f'obs_{m}', pwads=(WAD,), split='train', kind='map', doom_map=m)
        plan.append((v, tuple(60000 + i * 1000 + j for j in range(16))))
    for k, m in enumerate(train_maps):
        v = Variant(f'obs_{m}', pwads=(WAD,), split='train', kind='map', doom_map=m)
        plan.append((v, tuple(64000 + k * 100 + j for j in range(2))))
    cfg = replace(DM, depth=True)
    print(f'h2 round0: {len(plan)} variants, {sum(len(s) for _, s in plan)} matches', flush=True)
    record_dataset('data/dm/h2_round0', plan, TeacherExecutor(), cfg, workers=2, live=False)


if __name__ == '__main__':
    main()
