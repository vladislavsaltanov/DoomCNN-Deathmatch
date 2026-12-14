import sys, json, pickle, os
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, gate_labels, PHI
from falsifier_f2_pgeo import gt_pano, clear_by_move, p_geo, BIN_C
from doomagent.dm.nav import walls_from_sectors

eps = load_dump_episodes('data/dm_traces_geoloop')
walls_cache = {}
cat = dict(n=0, flip_open=0, flip_stay=0, blocked=0)
healthy = dict(n=0, distort=0)
for ep in eps:
    sp = f"data/dm_h1/sectors_v2/{ep['map']}.pkl"
    if not os.path.exists(sp):
        continue
    if ep['map'] not in walls_cache:
        walls_cache[ep['map']] = walls_from_sectors(pickle.load(open(sp, 'rb')))
    walls = walls_cache[ep['map']]
    d = np.load(f"data/dm_traces_geoloop/{ep['name']}.npz")
    lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
    for t in range(16, len(lab), 2):
        gt = gt_pano(walls, ep['pose'][t])
        gt_clear = clear_by_move(gt)
        # current-scan pano: interpolate prox rays (90deg FOV) onto bins, outside=1024
        cur = np.full(32, 1024.0)
        rel = np.degrees(PHI)
        for i in range(16):
            b = int(((rel[i] + 180) % 360) // 11.25)
            cur[b] = min(cur[b], ep['depth'][t][i])
        clear = clear_by_move(cur)
        pg = p_geo(clear, 6.0)
        logits = d['move_logits'][t].astype(np.float64)
        pol = int(np.argmax(logits)); new = int(np.argmax(logits + pg))
        if lab[t] == 1:
            cat['n'] += 1
            if gt_clear[new] < 64.0: cat['blocked'] += 1
            if new != pol and new != 0 and gt_clear[new] >= 64.0: cat['flip_open'] += 1
            elif new != pol and new == 0: cat['flip_stay'] += 1
        elif lab[t] == 0 and gt_clear[pol] >= 88.0:
            healthy['n'] += 1
            if new != pol: healthy['distort'] += 1
print('current-scan P_geo cat:', cat, 'flip_open_rate', round(cat['flip_open']/max(cat['n'],1),4),
      'blocked_rate', round(cat['blocked']/max(cat['n'],1),4), 'flip_stay', cat['flip_stay'])
print('healthy:', healthy, 'distort_rate', round(healthy['distort']/max(healthy['n'],1),4))
