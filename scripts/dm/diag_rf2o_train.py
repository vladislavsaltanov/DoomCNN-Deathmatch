import sys
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_train_episodes, rf2o_step, wrap180, ego_velocities

eps = load_train_episodes(4)
for ep in eps:
    vc = ego_velocities(ep['pose'], ep['executed'])
    dyaw = wrap180(np.diff(ep['pose'][:, 2], prepend=ep['pose'][0, 2]))
    yaw = np.deg2rad(ep['pose'][:, 2])
    d = np.diff(ep['pose'][:, :2], axis=0)
    cf, sf = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    true_v = np.stack([d[:, 0] * cf + d[:, 1] * sf, -d[:, 0] * sf + d[:, 1] * cf], axis=1)
    est = np.zeros_like(true_v)
    for t in range(1, len(ep['depth'])):
        v, nv = rf2o_step(ep['depth'][t - 1], ep['depth'][t], ep['conf'][t], dyaw[t],
                          vc[int(ep['executed'][t - 1, 0])], 0.01, +1)
        est[t - 1] = v
    ok = ~ep['first'][1:]
    for name, sel in [('all', ok), ('moving(|v|>10)', ok & (np.hypot(true_v[:, 0], true_v[:, 1]) > 10)),
                      ('still(|v|<2)', ok & (np.hypot(true_v[:, 0], true_v[:, 1]) < 2))]:
        if sel.sum() < 10:
            continue
        ef, et = est[sel], true_v[sel]
        cf_ = np.corrcoef(ef[:, 0], et[:, 0])[0, 1] if et[:, 0].std() > 0 else float('nan')
        cl_ = np.corrcoef(ef[:, 1], et[:, 1])[0, 1] if et[:, 1].std() > 0 else float('nan')
        print(f"{ep['name']} {name} n={sel.sum()} corr_f={cf_:.3f} corr_l={cl_:.3f} "
              f"est|v|med={np.median(np.hypot(ef[:,0],ef[:,1])):.1f} true|v|med={np.median(np.hypot(et[:,0],et[:,1])):.1f} "
              f"err_f_med={np.median(np.abs(ef[:,0]-et[:,0])):.1f} err_l_med={np.median(np.abs(ef[:,1]-et[:,1])):.1f}")
    # scan temporal jitter on still steps
    still = np.where(ok & (np.hypot(true_v[:, 0], true_v[:, 1]) < 2) & (np.abs(dyaw[1:]) < 1))[0]
    if len(still):
        jit = []
        for t in still[:200]:
            jit.append(np.median(np.abs(np.log(np.maximum(ep['depth'][t + 1], 1)) - np.log(np.maximum(ep['depth'][t], 1)))))
        print(f"  still-step median |dlogd| jitter = {np.median(jit):.4f} (n={len(jit)})")
