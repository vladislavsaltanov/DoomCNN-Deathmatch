"""Depth-unit verification (Minimax hypothesis check): raw ViZDoom depth_buffer range.

Step0 killed the depth head on 8-bin accuracy over recorded uint8 labels; Minimax
hypothesized the float->uint8 cast might wrap metric values >255 modulo 256.
Direct measurement on a live env (cfg.depth=True): raw st.depth_buffer stats.
"""
import numpy as np
from dataclasses import replace

from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.variants import Variant

cfg = replace(DM, depth=True)
env = DeathmatchEnv(cfg, Variant('obs_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='train', kind='map', doom_map='map01'))
env.reset(52000)
samples = []
for t in range(60):
    env.step((1, 3, 0, 0))
    st = env.game.get_state()
    if st is not None and getattr(st, 'depth_buffer', None) is not None:
        samples.append(np.asarray(st.depth_buffer, dtype=np.float64))
env.close()
A = np.stack(samples)
out = dict(shape=list(A.shape), min=float(A.min()), max=float(A.max()),
           p50=float(np.quantile(A, 0.5)), p90=float(np.quantile(A, 0.9)),
           p99=float(np.quantile(A, 0.99)), frac_gt255=float((A > 255).mean()),
           frac_gt1=float((A > 1).mean()))
print(out)
import json
json.dump(out, open('reports/dm/diag_depth_unit.json', 'w'), indent=2)
print('saved reports/dm/diag_depth_unit.json')
