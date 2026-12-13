"""ROLLOOP falsifiers F3+F4 (offline, no training):
F3: RGS features (rotated prox ring: flows at lags 1/8/32, free/blocked, panorama)
    -> linear probe of geodesic direction (16 bins). Kill: acc <= Euclid+5pp or <=25%.
F4: per-bearing blocked detector precision (pred: moved & |flow1|<eps & d<192 vs
    raycast GT depth<96) >= 0.8; P_geo argmax chooses GT-blocked sector <= 20%.
Data: dagger_triloop eps (prox cache + poses + route labels). -> reports/dm/diag_rollloop_f34.json"""
import glob
import json
import pickle
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score
from sklearn.preprocessing import StandardScaler

from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import bearing_offsets

OFFS = bearing_offsets()
STEP = 5.625
LAGS = (1, 8, 32)
ALPHA_EPS_FLOW = 0.15


def rot_sample(profile, dh, xs):
    """Sample profile (16 bearings at OFFS) rotated by dh at relative angles xs; NaN outside."""
    idx = (dh + 42.1875 - xs) / STEP
    out = np.full(len(xs), np.nan)
    ok = (idx >= 0) & (idx <= 15)
    i0 = np.clip(np.floor(idx[ok]).astype(int), 0, 14)
    fr = idx[ok] - i0
    out[ok] = profile[i0] * (1 - fr) + profile[i0 + 1] * fr
    return out


def rgs_features(prox_d, pose):
    """prox_d (T,16) depths; pose (T,3) -> per-step feature rows (stride handled by caller)."""
    T = len(prox_d)
    ld = np.log(np.clip(prox_d, 1, 1024))
    heading = pose[:, 2]
    feats = np.zeros((T, 16 * 3 + 16 + 64 + 64), np.float32)
    pano_offs = (np.arange(64) - 32) * STEP + STEP / 2
    for t in range(T):
        cur = ld[t]
        free = 1.0 / (1.0 + np.exp(-(prox_d[t] - 96.0) / 32.0))
        pano = np.full(64, np.nan)
        flows = []
        for lag in LAGS:
            k = t - lag
            if k < 0:
                flows.append(np.zeros(16, np.float32))
                continue
            dh = (heading[t] - heading[k] + 180.0) % 360.0 - 180.0
            rot = rot_sample(ld[k], dh, OFFS)
            flows.append(np.where(np.isnan(rot), 0.0, rot - cur).astype(np.float32))
        for k in range(t, max(t - 32, -1), -1):
            dh = (heading[t] - heading[k] + 180.0) % 360.0 - 180.0
            vals = rot_sample(ld[k], dh, pano_offs)
            m = np.isnan(pano) & ~np.isnan(vals)
            pano[m] = vals[m]
        cov = (~np.isnan(pano)).astype(np.float32)
        pano_f = np.where(np.isnan(pano), 0.5, pano / 7.0).astype(np.float32)
        feats[t] = np.concatenate([*flows, free.astype(np.float32), pano_f, cov])
    return feats


def gt_depths(walls, pose_t, offs):
    ang = np.radians(pose_t[2] + offs)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    x1, y1, x2, y2 = (walls[:, i][None, :] for i in range(4))
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = ((x1 - pose_t[0]) * ey - (y1 - pose_t[1]) * ex) / den
        uu = ((x1 - pose_t[0]) * dy - (y1 - pose_t[1]) * dx) / den
    ok = (np.abs(den) > 1e-9) & (tt > 0) & (uu >= 0) & (uu <= 1)
    tt = np.where(ok, tt, np.inf)
    return np.minimum(tt.min(axis=1), 1024.0)


def main():
    files = sorted(glob.glob('data/dm/dagger_triloop/ep_*.npz'))
    navs = {}
    X_all, y_all, eu_all = [], [], []
    prec_num = prec_den = 0
    pgeo_blocked = pgeo_total = 0
    # move unit vectors (forward,left) for 9 moves in MOVE_NAMES order
    U = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
                  [.7071, .7071], [.7071, -.7071], [-.7071, .7071], [-.7071, -.7071]], np.float64)
    E = np.stack([np.cos(np.radians(OFFS)), np.sin(np.radians(OFFS))], axis=1)  # (16,2)
    align = np.clip(U @ E.T, 0, None)  # (9,16)
    for gi, f in enumerate(files):
        name = f.split('/')[-1].split('\\')[-1]
        with np.load(f) as z:
            pose = z['pose'].astype(np.float64)
            first = z['first']
            goal = z['goal'].astype(np.float64)
            executed = (z['executed'] if 'executed' in z.files else z['actions']).astype(np.int64)
        with np.load(f'data/dm_cache_triloop_fp16/dagger_triloop/{name}') as c:
            prox_d = c['prox_depth'].astype(np.float64)
        lab = np.load(f'data/dm_route_labels/dagger_triloop/{name}.npy')
        mm = re.search(r'map(\d+)', f.lower())
        gk = 'map' + mm.group(1)
        if gk not in navs:
            with open(f'data/dm_h1/sectors/{gk}.pkl', 'rb') as fh:
                navs[gk] = walls_from_sectors(pickle.load(fh))
        walls = navs[gk]
        F = rgs_features(prox_d, pose)
        # F4 per-bearing blocked precision + P_geo sector check (stride 3)
        ld = np.log(np.clip(prox_d, 1, 1024))
        prev_move = np.zeros(len(pose), dtype=int)
        prev_move[1:] = executed[:-1, 0]
        for t in range(32, len(pose), 3):
            if first[max(0, t - 31):t + 1].any():
                continue
            dh1 = (pose[t, 2] - pose[t - 1, 2] + 180.0) % 360.0 - 180.0
            rot1 = rot_sample(ld[t - 1], dh1, OFFS)
            flow1 = np.where(np.isnan(rot1), 9.9, np.abs(rot1 - ld[t]))
            pred_b = (prev_move[t] != 0) & (flow1 < ALPHA_EPS_FLOW) & (prox_d[t] < 192)
            gt = gt_depths(walls, pose[t], OFFS)
            gt_b = gt < 96
            prec_num += int((pred_b & gt_b).sum())
            prec_den += int(pred_b.sum())
            free = 1.0 / (1.0 + np.exp(-(prox_d[t] - 96.0) / 32.0))
            pgeo = align @ (free - 2.0 * pred_b.astype(np.float64))
            a_star = int(np.argmax(pgeo[1:])) + 1  # exclude stay
            sector = align[a_star] > 0.5
            if sector.any():
                pgeo_total += 1
                pgeo_blocked += int(float(gt[sector].mean()) < 96)
        # F3 rows
        sel = np.arange(0, len(pose), 3)
        eu = np.full(len(pose), -1)
        dg = goal - pose[:, :2]
        rel_e = np.degrees(np.arctan2(dg[:, 1], dg[:, 0]) - np.radians(pose[:, 2]))
        eu = (((rel_e + 180.0) % 360.0) // 22.5).astype(int) % 16
        m = lab[sel, 0] >= 0
        X_all.append(F[sel][m]); y_all.append(lab[sel, 0][m].astype(int)); eu_all.append(eu[sel][m])
        if gi % 20 == 0:
            print('eps done', gi, flush=True)
    X = np.concatenate(X_all); y = np.concatenate(y_all); eu = np.concatenate(eu_all)
    ep_id = np.concatenate([np.full(len(x), i) for i, x in enumerate(X_all)])
    tr, te = ep_id % 3 != 2, ep_id % 3 == 2
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=600, C=1.0)
    clf.fit(sc.transform(X[tr]), y[tr])
    acc = float(clf.score(sc.transform(X[te]), y[te]))
    euclid_acc = float((eu[te] == y[te]).mean())
    precision = prec_num / max(prec_den, 1)
    pgeo_frac = pgeo_blocked / max(pgeo_total, 1)
    out = dict(F3=dict(probe_acc=acc, euclid_acc=euclid_acc, chance=1 / 16,
                       kill=bool(acc <= euclid_acc + 0.05 or acc <= 0.25)),
               F4=dict(blocked_precision=float(precision), pgeo_chooses_blocked_frac=float(pgeo_frac),
                       kill=bool(precision < 0.8 or pgeo_frac > 0.20)))
    out['stop_gate_pass'] = bool(not out['F3']['kill'] and not out['F4']['kill'])
    with open('reports/dm/diag_rollloop_f34.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
