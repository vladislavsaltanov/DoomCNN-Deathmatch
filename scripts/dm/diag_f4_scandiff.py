import sys, json
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, gate_labels, metrics, derotate, wrap180

eps = [e for e in load_dump_episodes('data/dm_traces_geoloop') if e['map'] in ('map23', 'map31')]
print('eps', len(eps), flush=True)
def scandiff_series(ep, W=17):
    T = len(ep['depth']); m = np.full(T, np.nan)
    for t in range(W - 1, T):
        if ep['first'][t-W+1:t+1].any():
            continue
        dp = derotate(ep['depth'][t-W+1], wrap180(ep['pose'][t,2]-ep['pose'][t-W+1,2]), +1)
        ok = np.isfinite(dp) & (ep['depth'][t] < 950) & (dp < 950) & (ep['conf'][t] >= 0.5)
        if ok.sum() >= 6:
            m[t] = np.median(np.abs(np.log(np.maximum(ep['depth'][t][ok],1)) - np.log(np.maximum(dp[ok],1))))
    return m

S, L, ANA = [], [], {}
series = []
for ep in eps:
    m = scandiff_series(ep)
    lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
    series.append((ep, m, lab))
for thr in (0.08, 0.12, 0.16, 0.20, 0.25):
    P, Y = [], []; ana = {}
    for ep, m, lab in series:
        ok = (lab >= 0) & np.isfinite(m)
        pred = (m < thr).astype(int)
        P.append(pred[ok]); Y.append(lab[ok])
        mv, tn = ep['executed'][:,0].astype(int), ep['executed'][:,1].astype(int)
        for t in range(16, len(lab)):
            if lab[t] != 1 or not np.isfinite(m[t]): continue
            w_mv, w_tn = mv[t-16:t+1], tn[t-16:t+1]
            if ep['map']=='map23' and (w_mv==0).mean()>0.8 and (w_tn!=0).mean()>0.5: k='stay_spin'
            elif ep['map']=='map31' and (w_mv!=0).mean()>0.8: k='wallpress'
            else: continue
            ana.setdefault(k, []).append(int(pred[t]==1))
    mm = metrics(np.concatenate(P), np.concatenate(Y))
    a = {k: round(float(np.mean(v)),3) for k,v in ana.items()}
    print(f"thr={thr}: P={mm['precision']} R={mm['recall']} FP={mm['fp_rate']} anatomyR={a}", flush=True)
