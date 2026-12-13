"""Geodesic route labels for cache eps (R1): per step (stride 5 computed, fwd-filled)
16-bin direction to A* lookahead point (64u) relative heading + dist class (4).
NavGrid per map from data/dm_h1/sectors. Output data/dm_route_labels/<ds>/<ep>.npy
int8 (T,2): [dir16, dist4]; -1 where unavailable."""
import glob
import os
import pickle
import re

import numpy as np

from doomagent.dm.nav import NavGrid, lookahead

CACHE = 'data/dm_cache_triloop_fp16'
SRC = 'data/dm'
OUT = 'data/dm_route_labels'


def main():
    navs = {}
    total = 0
    for cache_p in sorted(glob.glob(os.path.join(CACHE, '*', 'ep_*.npz'))):
        ds = os.path.basename(os.path.dirname(cache_p))
        name = os.path.basename(cache_p)
        src = os.path.join(SRC, ds, name)
        dst = os.path.join(OUT, ds, name)
        if os.path.exists(dst) or not os.path.exists(src):
            continue
        with np.load(src) as z:
            pose = z['pose'].astype(np.float64)
            goal = z['goal'].astype(np.float64)
            variant = str(z['variant']) if 'variant' in z.files else 'base'
        mm = re.search(r'map(\d+)', variant.lower())
        gk = 'map' + mm.group(1) if mm and variant.startswith(('obs_', 'newmap_')) else 'map02'
        if gk not in navs:
            with open(f'data/dm_h1/sectors/{gk}.pkl', 'rb') as fh:
                navs[gk] = NavGrid(pickle.load(fh))
        nav = navs[gk]
        T = len(pose)
        lab = np.full((T, 2), -1, np.int8)
        heading = np.radians(pose[:, 2])
        last_dir = -1
        for t in range(0, T, 5):
            if not np.all(np.isfinite(goal[t])) or not np.all(np.isfinite(pose[t, :2])):
                continue
            path = nav.path(tuple(pose[t, :2]), tuple(goal[t]))
            if not path:
                continue
            la = lookahead(path, pose[t, 0], pose[t, 1], 64.0)
            if la is None:
                continue
            rel = np.degrees(np.arctan2(la[1] - pose[t, 1], la[0] - pose[t, 0]) - heading[t])
            last_dir = int(((rel + 180.0) % 360.0) // 22.5) % 16
            gdist = float(np.linalg.norm(goal[t] - pose[t, :2]))
            dcls = int(np.clip(np.searchsorted([128, 512, 1536], gdist), 0, 3))
            lab[t] = (last_dir, dcls)
            for u in range(t + 1, min(t + 5, T)):
                lab[u] = (last_dir, dcls)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.save(dst, lab)
        total += 1
        if total % 100 == 0:
            print(total, 'eps labelled', flush=True)
    print('DONE', total)


if __name__ == '__main__':
    main()
