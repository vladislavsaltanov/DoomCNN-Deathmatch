import sys
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_train_episodes, rf2o_step, wrap180, ego_velocities
from doomagent.dm.proximity import bearing_offsets

eps = load_train_episodes(6)
PHI = np.deg2rad(bearing_offsets().astype(np.float64))
for ep in eps:
    vc = ego_velocities(ep['pose'], ep['executed'])
    dyaw = wrap180(np.diff(ep['pose'][:, 2], prepend=ep['pose'][0, 2]))
    yaw = np.deg2rad(ep['pose'][:, 2])
    d = np.diff(ep['pose'][:, :2], axis=0)
    cf, sf = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    true_v = np.stack([d[:, 0] * cf + d[:, 1] * sf, -d[:, 0] * sf + d[:, 1] * cf], axis=1)
    tv = np.hypot(true_v[:, 0], true_v[:, 1])
    est = np.zeros((len(ep['depth']) - 1, 2)); nv = np.zeros(len(ep['depth']) - 1)
    for t in range(1, len(ep['depth'])):
        est[t - 1], nv[t - 1] = rf2o_step(ep['depth'][t - 1], ep['depth'][t], ep['conf'][t], dyaw[t],
                                          vc[int(ep['executed'][t - 1, 0])], 0.01, +1)
    still = (~ep['first'][1:]) & (tv < 2)
    for name, sel in [('still+enemy', still & ep['enemy'][1:]),
                      ('still+noenemy', still & ~ep['enemy'][1:])]:
        if sel.sum() >= 10:
            e = est[sel]
            print(f"{ep['name']} {name} n={sel.sum()} est|v|med={np.median(np.hypot(e[:,0],e[:,1])):.1f} "
                  f"vf_med={np.median(e[:,0]):.1f} vl_med={np.median(e[:,1]):.1f} valid_med={np.median(nv[sel]):.0f}")
    # windowed scan-diff detector (17-step, derotated log-depth median abs diff)
    from falsifier_rf2o import derotate, gate_labels
    lab = gate_labels(ep['pose'], ep['enemy'], ep['first'])
    for W in (17,):
        m = np.full(len(ep['depth']), np.nan)
        cum = np.deg2rad(wrap180(ep['pose'][:, 2]))
        for t in range(W - 1, len(ep['depth'])):
            if ep['first'][t - W + 1:t + 1].any():
                continue
            dp = derotate(ep['depth'][t - W + 1], wrap180(ep['pose'][t, 2] - ep['pose'][t - W + 1, 2]), +1)
            ok = np.isfinite(dp) & (ep['depth'][t] < 950) & (dp < 950)
            if ok.sum() >= 6:
                m[t] = np.median(np.abs(np.log(np.maximum(ep['depth'][t][ok], 1)) - np.log(np.maximum(dp[ok], 1))))
        for thr in (0.03, 0.05, 0.08, 0.12):
            pred = (m < thr).astype(int)
            okw = (lab >= 0) & np.isfinite(m)
            tp = ((pred == 1) & (lab == 1) & okw).sum(); fp = ((pred == 1) & (lab == 0) & okw).sum()
            fn = ((pred == 0) & (lab == 1) & okw).sum()
            print(f"  W{W} thr={thr}: P={tp/max(tp+fp,1):.3f} R={tp/max(tp+fn,1):.3f} (pos={okw.sum() and (lab[okw]==1).sum()})")
        break
