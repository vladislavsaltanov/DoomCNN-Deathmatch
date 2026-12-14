import sys, json
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, disp17_series, gate_labels, rf2o_step, wrap180

vels = np.asarray(json.load(open('reports/dm/geoloop_f4rf2o_partial.json'))['v_cmd'])
eps = {e['name']: e for e in load_dump_episodes('data/dm_traces_geoloop')}
for name in ('map31_53016', 'map31_53035', 'map31_53029'):
    if name not in eps:
        print(name, 'missing'); continue
    ep = eps[name]
    disp = disp17_series(ep['depth'], ep['conf'], ep['pose'], ep['executed'], ep['first'], vels, 0.01, +1)
    lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
    pos = np.where(lab == 1)[0]
    print(f"{name}: T={len(lab)} pos_windows={len(pos)}")
    if len(pos):
        print('  RF2O disp on pos: med', round(float(np.nanmedian(disp[pos])), 1),
              'p25/p75', np.round(np.nanpercentile(disp[pos], [25, 75]), 1))
        # true ego velocity vs rf2o on a pos window middle
        t = pos[len(pos) // 2]
        dyaw = wrap180(np.diff(ep['pose'][:, 2], prepend=ep['pose'][0, 2]))
        seg = slice(t - 16, t + 1)
        print('  window moves', ep['executed'][seg, 0], 'fires', ep['executed'][seg, 2].mean())
        for s in range(t - 16, t + 1):
            v, nv = rf2o_step(ep['depth'][s - 1], ep['depth'][s], ep['conf'][s], dyaw[s],
                              vels[int(ep['executed'][s - 1, 0])], 0.01, +1)
            true_d = ep['pose'][s, :2] - ep['pose'][s - 1, :2]
            print(f"   s={s} move={ep['executed'][s-1,0]} v_est={np.round(v,1)} nvalid={nv} true_dxy={np.round(true_d,1)} conf_med={np.median(ep['conf'][s]):.2f} dmed={np.median(ep['depth'][s]):.0f}")
