"""MAPFIELD T0 falsifier: action dead-reckoning drift (mechanically != learned odometry).

Calibrates per-move ego displacement vectors (median, respawn transitions excluded),
then integrates open-loop per life with TRUE heading (exact by prior measurement):
  pos_{t+1} = pos_t + R(theta_t) * v[executed_move_t]
Variants: naive (always apply v) and oracle-blocked (zero the step when the true
displacement is ~0 despite a move command — optimistic bound for any blocked detector).
Bar: median drift @300 steps <= 80u.
"""
import glob
import json
import os

import numpy as np

DATA = 'data/dm/dagger_v1'
eps = []
for p in sorted(glob.glob(os.path.join(DATA, 'ep_*.npz'))):
    with np.load(p) as z:
        pose = np.asarray(z['pose'], dtype=np.float64)
        ex = np.asarray(z['executed'], dtype=np.int64)
        first = np.asarray(z['first'], dtype=bool)
    eps.append(dict(pose=pose, ex=ex, first=first, T=len(pose)))

# calibration: ego-frame displacement per move class
calib = {m: [] for m in range(9)}
for e in eps:
    pose, ex = e['pose'], e['ex']
    head = np.deg2rad(pose[:, 2] % 360.0)
    d = pose[1:, :2] - pose[:-1, :2]
    cs, sn = np.cos(head[:-1]), np.sin(head[:-1])
    ego = np.stack([cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1]], axis=1)
    ok = ~e['first'][1:]
    for m in range(9):
        sel = ok & (ex[:-1, 0] == m)
        if sel.any():
            calib[m].append(ego[sel])
vel = {}
for m in range(9):
    if calib[m]:
        A = np.concatenate(calib[m])
        vel[m] = np.median(A, axis=0)
        # fraction of effectively-blocked steps (true displacement < 4u despite move)
        blocked_frac = float((np.hypot(A[:, 0], A[:, 1]) < 4.0).mean())
    else:
        vel[m] = np.zeros(2); blocked_frac = 0.0
    print('move', m, 'vel', np.round(vel[m], 2), 'blocked_frac', round(blocked_frac, 4), 'n', int(sum(len(x) for x in calib[m])), flush=True)
V = np.stack([vel[m] for m in range(9)])


def integrate(e, oracle_blocked):
    pose, ex = e['pose'], e['ex']
    T = e['T']
    head = np.deg2rad(pose[:, 2] % 360.0)
    est = np.zeros((T, 2))
    est[0] = pose[0, :2]
    for t in range(T - 1):
        if e['first'][t + 1]:
            est[t + 1] = pose[t + 1, :2]
            continue
        v = V[ex[t, 0]]
        if oracle_blocked:
            true_step = pose[t + 1, :2] - pose[t, :2]
            if np.hypot(*true_step) < 4.0:
                v = np.zeros(2)
        c, s = np.cos(head[t]), np.sin(head[t])
        est[t + 1] = est[t] + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    return est


def drift_stats(variant):
    d100, d300, dend = [], [], []
    for e in eps:
        est = integrate(e, variant == 'oracle_blocked')
        err = np.hypot(*(est - e['pose'][:, :2]).T)
        starts = np.where(e['first'])[0]
        bounds = list(starts) + [e['T']]
        for i in range(len(bounds) - 1):
            s0, s1 = bounds[i], bounds[i + 1]
            L = s1 - s0
            if L > 100:
                d100.append(err[s0 + 100])
            if L > 300:
                d300.append(err[s0 + 300])
            dend.append(err[s1 - 1])
    f = lambda a: float(np.median(a)) if len(a) else None
    return dict(n100=len(d100), drift100_med=f(d100), n300=len(d300), drift300_med=f(d300),
                drift300_p90=float(np.quantile(d300, 0.9)) if len(d300) else None,
                drift_end_med=f(dend))


report = dict(velocities={str(m): [round(float(x), 2) for x in V[m]] for m in range(9)},
              naive=drift_stats('naive'), oracle_blocked=drift_stats('oracle_blocked'),
              bar_drift300_med_le80=80.0)
report['pass_naive'] = bool(report['naive']['drift300_med'] is not None and report['naive']['drift300_med'] <= 80.0)
report['pass_oracle_blocked'] = bool(report['oracle_blocked']['drift300_med'] is not None
                                     and report['oracle_blocked']['drift300_med'] <= 80.0)
print(json.dumps(report, indent=1), flush=True)
json.dump(report, open('reports/dm/diag_mapfield_t0.json', 'w'), indent=2)
print('saved reports/dm/diag_mapfield_t0.json', flush=True)
