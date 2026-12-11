"""Dump static sector geometry per H1 map: one env reset per map, sectors snapshot
(recorded once at reset, env.py precedent) -> pickle for offline raycast labels."""
import json
import os
import pickle
from dataclasses import replace

from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.nav import walls_from_sectors
from doomagent.variants import BASE, Variant

OUT = 'data/dm_h1/sectors'


def main():
    os.makedirs(OUT, exist_ok=True)
    md = json.load(open('configs/dm/obsidian_dm_v1.json'))
    wad = md['pwad']
    jobs = [('map02', BASE, DM.map)]
    for m in sorted(set(md['maps']['train'] + md['maps']['val_ood'])):
        ml = m.lower()
        jobs.append((ml, Variant('obs_' + ml, pwads=(wad,), split='train', kind='map', doom_map=ml), ml))
    for key, variant, mp in jobs:
        p = os.path.join(OUT, key + '.pkl')
        if os.path.exists(p):
            print('skip', key, flush=True)
            continue
        env = DeathmatchEnv(replace(DM, map=mp), variant)
        env.reset(0)
        secs = env.sectors
        env.close()
        with open(p, 'wb') as f:
            pickle.dump(secs, f)
        print(key, 'sectors', len(secs), 'walls', len(walls_from_sectors(secs)), flush=True)


if __name__ == '__main__':
    main()
