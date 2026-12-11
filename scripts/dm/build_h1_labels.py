"""H1 raycast labels: per episode (T,16) wall distances from privileged pose x sectors.
Splits (ledger): train = r0/r1 teacher (MAP02) minus held tails + dagger_v1 MAP26/28/29/30;
held_ep = last 15 r0 + last 10 r1; held_map = MAP03-25 maps never trained
(dagger_v1 + obs_v4_demo + teacher_ceiling MAP17/23); map01 reported separately."""
import glob
import json
import os
import pickle
import re

import numpy as np

from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import MAX_D, labels_for_episode

OUT = 'data/dm_h1/labels'
DAGGER_OUTSIDE_BAR = {'map26', 'map28', 'map29', 'map30'}


def geom_key(variant):
    m = re.search(r'map(\d+)', str(variant).lower())
    return 'map' + m.group(1) if m and (str(variant).startswith(('obs_', 'newmap_'))) else 'map02'


def map_num(variant):
    m = re.search(r'map(\d+)', str(variant).lower())
    return int(m.group(1)) if m else None


def splits():
    r0 = sorted(glob.glob('data/dm/r0/ep_*.npz'))
    r1 = sorted(glob.glob('data/dm/r1/ep_*.npz'))
    dag = sorted(glob.glob('data/dm/dagger_v1/ep_*.npz'))
    demo = sorted(glob.glob('data/dm/obs_v4_demo_MAP*/ep_*.npz'))
    ceil = sorted(glob.glob('data/dm/teacher_ceiling/ep_*.npz'))
    tr = r0[:-15] + r1[:-10] + [f for f in dag if geom_key(variant_of(f)) in DAGGER_OUTSIDE_BAR]
    held_ep = r0[-15:] + r1[-10:]
    held_map = [f for f in dag if (map_num(variant_of(f)) or 99) <= 25 and map_num(variant_of(f)) != 1]
    held_map += [f for f in demo if (map_num(variant_of(f)) or 99) <= 25]
    held_map += [f for f in ceil if map_num(variant_of(f)) in (17, 23)]
    map01 = [f for f in ceil if map_num(variant_of(f)) == 1]
    return dict(train=tr, held_ep=held_ep, held_map=held_map, map01=map01)


def variant_of(p):
    with np.load(p) as z:
        return str(z['variant'])


def main():
    os.makedirs(OUT, exist_ok=True)
    sp = splits()
    walls = {}
    all_lab = []
    for group, files in sp.items():
        os.makedirs(os.path.join(OUT, group), exist_ok=True)
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            dst = os.path.join(OUT, group, stem + '.npy')
            if os.path.exists(dst):
                continue
            gk = geom_key(variant_of(f))
            if gk not in walls:
                with open(f'data/dm_h1/sectors/{gk}.pkl', 'rb') as fh:
                    walls[gk] = walls_from_sectors(pickle.load(fh))
            with np.load(f) as z:
                pose = z['pose'].astype(np.float64)
            lab = labels_for_episode(pose, walls[gk])
            np.save(dst, lab)
            all_lab.append(lab)
        print(group, len(files), 'episodes', flush=True)
    with open('data/dm_h1/manifest.json', 'w') as f:
        json.dump(sp, f, indent=1)
    lab = np.concatenate(all_lab).ravel()
    print('label dist: hit(<MAX_D) frac %.3f  p10 %.0f p50 %.0f p90 %.0f' %
          ((lab < MAX_D).mean(), *np.percentile(lab, [10, 50, 90])))


if __name__ == '__main__':
    main()
