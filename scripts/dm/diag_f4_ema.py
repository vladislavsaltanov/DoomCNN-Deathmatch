import sys, glob, os, json
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, disp17_series, gate_labels, metrics, rf2o_step, wrap180

def smooth(depth, alpha):
    if alpha >= 1.0:
        return depth
    out = np.empty_like(depth)
    out[0] = depth[0]
    for t in range(1, len(depth)):
        out[t] = alpha * depth[t] + (1 - alpha) * out[t - 1]
    return out

vels = np.asarray(json.load(open('reports/dm/geoloop_f4rf2o_partial.json'))['v_cmd'])
eps = [e for e in load_dump_episodes('data/dm_traces_geoloop') if e['map'] in ('map31', 'map23')]
print('eps', len(eps), flush=True)
for alpha in (1.0, 0.5, 0.25, 0.1):
    P, Y = [], []
    ana = {}
    for ep in eps:
        dep = smooth(ep['depth'], alpha)
        disp = disp17_series(dep, ep['conf'], ep['pose'], ep['executed'], ep['first'], vels, 0.01, +1)
        lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
        ok = lab >= 0
        pred = (disp < 32.0).astype(int)
        P.append(pred[ok]); Y.append(lab[ok])
        mv, fr, tn = ep['executed'][:, 0].astype(int), ep['executed'][:, 2].astype(int), ep['executed'][:, 1].astype(int)
        for t in range(16, len(lab)):
            if lab[t] != 1:
                continue
            w_mv, w_fr, w_tn = mv[t-16:t+1], fr[t-16:t+1], tn[t-16:t+1]
            if ep['map'] == 'map23' and (w_mv == 0).mean() > 0.8 and (w_tn != 0).mean() > 0.5:
                k = 'stay_spin'
            elif ep['map'] == 'map31' and (w_mv != 0).mean() > 0.8:
                k = 'map31_wallpress_like'
            else:
                continue
            ana.setdefault(k, []).append(int(pred[t] == 1))
    m = metrics(np.concatenate(P), np.concatenate(Y))
    print(f"alpha={alpha}: P={m['precision']} R={m['recall']} FP={m['fp_rate']} anatomy="
          f"{ {k: (round(float(np.mean(v)),3), len(v)) for k,v in ana.items()} }", flush=True)
