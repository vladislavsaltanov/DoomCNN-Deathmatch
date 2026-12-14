import sys, json
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, gate_labels, metrics, rf2o_step, wrap180

vels = np.asarray(json.load(open('reports/dm/geoloop_f4rf2o_partial.json'))['v_cmd'])
eps = [e for e in load_dump_episodes('data/dm_traces_geoloop') if e['map'] in ('map23', 'map31')]
print('eps', len(eps), flush=True)

def v_series(ep, lam):
    T = len(ep['depth']); v = np.zeros((T, 2))
    dyaw = wrap180(np.diff(ep['pose'][:, 2], prepend=ep['pose'][0, 2]))
    for t in range(1, T):
        if ep['first'][t]:
            continue
        v[t], _ = rf2o_step(ep['depth'][t-1], ep['depth'][t], ep['conf'][t], dyaw[t],
                            vels[int(ep['executed'][t-1, 0])], lam, +1)
    return v

def disp_variants(ep, v):
    T = len(v); yaw = np.deg2rad(ep['pose'][:, 2])
    cf, sf = np.cos(yaw), np.sin(yaw)
    wx = v[:, 0] * cf - v[:, 1] * sf; wy = v[:, 0] * sf + v[:, 1] * cf
    cx = np.concatenate([[0.], np.cumsum(wx)]); cy = np.concatenate([[0.], np.cumsum(wy)])
    d_int = np.full(T, np.nan); d_med = np.full(T, np.nan); d_trim = np.full(T, np.nan)
    for t in range(16, T):
        if ep['first'][t-16:t+1].any():
            continue
        d_int[t] = np.hypot(cx[t+1]-cx[t-15], cy[t+1]-cy[t-15])
        w = np.stack([wx[t-16:t+1], wy[t-16:t+1]], axis=1)
        d_med[t] = 17 * np.hypot(*np.median(w, axis=0))
        lo, hi = np.percentile(w, [25, 75], axis=0)
        sel = np.all((w >= lo) & (w <= hi), axis=1)
        d_trim[t] = 17 * np.hypot(*w[sel].mean(axis=0)) if sel.any() else d_med[t]
    return dict(int=d_int, med=d_med, trim=d_trim)

for lam in (0.0, 0.0001, 0.001):
    acc = {k: ([], []) for k in ('int', 'med', 'trim')}
    ana = {k: {} for k in ('int', 'med', 'trim')}
    for ep in eps:
        v = v_series(ep, lam)
        dvs = disp_variants(ep, v)
        lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
        ok = lab >= 0
        mv, fr, tn = ep['executed'][:,0].astype(int), ep['executed'][:,2].astype(int), ep['executed'][:,1].astype(int)
        for name, disp in dvs.items():
            pred = (disp < 32.0).astype(int)
            acc[name][0].append(pred[ok]); acc[name][1].append(lab[ok])
            for t in range(16, len(lab)):
                if lab[t] != 1: continue
                w_mv, w_fr, w_tn = mv[t-16:t+1], fr[t-16:t+1], tn[t-16:t+1]
                if ep['map'] == 'map23' and (w_mv == 0).mean() > 0.8 and (w_tn != 0).mean() > 0.5: k = 'stay_spin'
                elif ep['map'] == 'map31' and (w_mv != 0).mean() > 0.8: k = 'wallpress'
                else: continue
                ana[name].setdefault(k, []).append(int(pred[t] == 1))
    for name in ('int', 'med', 'trim'):
        m = metrics(np.concatenate(acc[name][0]), np.concatenate(acc[name][1]))
        a = {k: round(float(np.mean(v)), 3) for k, v in ana[name].items()}
        print(f"lam={lam} {name}: P={m['precision']} R={m['recall']} FP={m['fp_rate']} anatomyR={a}", flush=True)
