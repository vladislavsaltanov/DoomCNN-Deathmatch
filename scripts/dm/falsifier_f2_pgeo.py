"""F2-SE2 + P_geo falsifier (GEO-LOOP Phase 1, directive 4.2).

- Reconstruction: rotation-only pano vs MAP RF2O SE(2) pano (16-step window),
  MAE outside current 90deg FOV vs exact sector raycasts (pano32).
- P_geo quadratic barrier (R_player=16, d_safe=72, beta=6): STAY-trap check
  (argmax flips to open non-STAY, not STAY), blocked-choice rate on cat steps,
  healthy distortion at GT clearance >=88u.
GT raycasts from sectors/*.pkl dumped in Step C (walls_from_sectors).
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np

import sys
sys.path.insert(0, 'scripts/dm')
from falsifier_rf2o import PHI, rf2o_step, wrap180, gate_labels
from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import bearing_offsets

NB = 32
BIN_C = np.linspace(-180 + 360 / NB / 2, 180 - 360 / NB / 2, NB)  # rel-bearing centers, deg
W = 16
U = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
              [.7071, .7071], [.7071, -.7071], [-.7071, .7071], [-.7071, -.7071]], np.float64)
MOVE_DIR = np.degrees(np.arctan2(U[:, 1], U[:, 0]))  # 0=stay undefined


def gt_pano(walls, pose_t):
    ang = np.radians(pose_t[2] + BIN_C)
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


def bin_of(rel_deg):
    d = (rel_deg + 180) % 360
    return np.minimum((d / (360 / NB)).astype(int), NB - 1)


def pano_rot(depth_win, yaw_win, yaw_t):
    pano = np.full(NB, np.nan)
    offs = bearing_offsets()
    for s in range(len(depth_win) - 1, -1, -1):  # most recent first
        rel = wrap180(yaw_win[s] + offs - yaw_t)
        b = bin_of(rel)
        for i, bi in enumerate(b):
            if np.isnan(pano[bi]):
                pano[bi] = depth_win[s][i]
    return pano


def rf2o_velocities(ep, vels_by_move, lam):
    T = len(ep['depth'])
    v = np.zeros((T, 2))
    dyaw = wrap180(np.diff(ep['pose'][:, 2], prepend=ep['pose'][0, 2]))
    for t in range(1, T):
        if ep['first'][t]:
            continue
        v[t], _ = rf2o_step(ep['depth'][t - 1], ep['depth'][t], ep['conf'][t], dyaw[t],
                            vels_by_move[int(ep['executed'][t - 1, 0])], lam, +1)
    return v


def pano_se2(ep, v, t, cum=None, yaw=None):
    if yaw is None:
        yaw = np.deg2rad(ep['pose'][:, 2])
    if cum is None:
        cf, sf = np.cos(yaw), np.sin(yaw)
        wx = v[:, 0] * cf - v[:, 1] * sf
        wy = v[:, 0] * sf + v[:, 1] * cf
        cum = np.cumsum(np.stack([wx, wy], axis=1), axis=0)
    pano = np.full(NB, np.inf)
    ct, st = np.cos(yaw[t]), np.sin(yaw[t])
    for s in range(max(0, t - W + 1), t + 1):
        if ep['first'][s:t + 1].any():
            continue
        d = ep['depth'][s]
        # scan points in ego_s (fwd,left)
        px = d * np.cos(PHI); py = d * np.sin(PHI)
        # world offset relative to pose_t: R(yaw_s)*p + (cum[s]-cum[t]); then ego_t = R(-yaw_t)*that
        cs, ss = np.cos(yaw[s]), np.sin(yaw[s])
        wxp = px * cs - py * ss + (cum[s][0] - cum[t][0])
        wyp = px * ss + py * cs + (cum[s][1] - cum[t][1])
        ex = wxp * ct + wyp * st
        ey = -wxp * st + wyp * ct
        ang = np.degrees(np.arctan2(ey, ex))
        rng = np.hypot(ex, ey)
        b = bin_of(ang)
        np.minimum.at(pano, b, rng)
    pano[~np.isfinite(pano)] = np.nan
    pano = np.minimum(pano, 1024.0)
    return pano


def p_geo(clear, beta=6.0, r_player=16.0, d_safe=72.0):
    return -beta * np.clip(1.0 - np.maximum(0.0, clear - r_player) / d_safe, 0.0, None) ** 2


def clear_by_move(pano):
    """min pano depth within +/-11.25deg of each move dir (STAY: +inf handled by barrier 0)."""
    out = np.full(9, 1024.0)
    for a in range(1, 9):
        dd = np.abs(wrap180(BIN_C - MOVE_DIR[a]))
        sel = dd <= 11.25
        vals = pano[sel]
        vals = vals[np.isfinite(vals)]
        out[a] = vals.min() if len(vals) else 1024.0
    out[0] = 1024.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace-dir', default='data/dm_traces_geoloop')
    ap.add_argument('--sectors-dir', default='data/dm_h1/sectors_v2')
    ap.add_argument('--lam', type=float, default=0.03)
    ap.add_argument('--beta', type=float, default=6.0)
    ap.add_argument('--out', default='reports/dm/geoloop_f2_pgeo.json')
    ap.add_argument('--max-eps', type=int, default=0)
    a = ap.parse_args()
    # v_cmd prior by move: reuse simple unit*speed from executed medians on the fly per map not needed:
    # use canonical speeds from train fit stored in f4 json if present else defaults
    vels = np.array([[0, 0], [27.6, 0], [-19.6, 1.8], [-0.3, 15.4], [-0.3, -13.3],
                     [27.0, 13.7], [27.7, -11.3], [0, 0], [0, 0]], dtype=np.float64)
    for cand in ('reports/dm/geoloop_f4rf2o.json', 'reports/dm/geoloop_f4rf2o_partial.json'):
        if os.path.exists(cand):
            vels = np.asarray(json.load(open(cand))['v_cmd'], dtype=np.float64)
            break
    walls_cache = {}
    mae_rot, mae_se2 = [], []
    cat = dict(n=0, flip_open=0, flip_stay=0, blocked=0, policy_blocked=0)
    healthy = dict(n=0, distort=0, pgeo0=0)
    files = sorted(glob.glob(os.path.join(a.trace_dir, '*.npz')))
    if a.max_eps:
        files = files[:a.max_eps]
    for f in files:
        d = np.load(f)
        name = os.path.basename(f)[:-4]
        mp = name.rsplit('_', 1)[0]
        sp = os.path.join(a.sectors_dir, f'{mp}.pkl')
        if not os.path.exists(sp):
            continue
        if mp not in walls_cache:
            walls_cache[mp] = walls_from_sectors(pickle.load(open(sp, 'rb')))
        walls = walls_cache[mp]
        ep = dict(depth=d['prox_depth'].astype(np.float64), conf=d['prox_conf'].astype(np.float64),
                  pose=d['pose'].astype(np.float64), executed=d['executed_action'],
                  first=d['life_reset'].astype(bool))
        v = rf2o_velocities(ep, vels, a.lam)
        _yaw = np.deg2rad(ep['pose'][:, 2])
        _cf, _sf = np.cos(_yaw), np.sin(_yaw)
        _cum = np.cumsum(np.stack([v[:, 0] * _cf - v[:, 1] * _sf, v[:, 0] * _sf + v[:, 1] * _cf], axis=1), axis=0)
        lab = gate_labels(ep['pose'], d['enemy_any'].astype(bool), ep['first'])
        T = len(ep['pose'])
        outside = np.abs(BIN_C) > 45.0
        for t in range(W - 1, T, 4):  # stride 4 for speed
            if ep['first'][t - W + 1:t + 1].any():
                continue
            gt = gt_pano(walls, ep['pose'][t])
            pr = pano_rot(ep['depth'][t - W + 1:t + 1], ep['pose'][t - W + 1:t + 1, 2], ep['pose'][t, 2])
            ps = pano_se2(ep, v, t, cum=_cum, yaw=_yaw)
            m = outside & np.isfinite(gt) & np.isfinite(pr)
            if m.sum() >= 4:
                mae_rot.append(np.mean(np.abs(pr[m] - gt[m])))
            m2 = outside & np.isfinite(gt) & np.isfinite(ps)
            if m2.sum() >= 4:
                mae_se2.append(np.mean(np.abs(ps[m2] - gt[m2])))
            # P_geo from SE2 pano (fallback GT pano where SE2 missing? use SE2 only, nan->1024)
            psf = np.where(np.isfinite(ps), ps, 1024.0)
            clear = clear_by_move(psf)
            gt_clear = clear_by_move(gt)
            pg = p_geo(clear, a.beta)
            logits = d['move_logits'][t].astype(np.float64)
            pol = int(np.argmax(logits))
            new = int(np.argmax(logits + pg))
            if lab[t] == 1:  # cat window
                cat['n'] += 1
                if gt_clear[pol] < 64.0:
                    cat['policy_blocked'] += 1
                if gt_clear[new] < 64.0:
                    cat['blocked'] += 1
                if new != pol and new != 0 and gt_clear[new] >= 64.0:
                    cat['flip_open'] += 1
                elif new != pol and new == 0:
                    cat['flip_stay'] += 1
            elif lab[t] == 0 and gt_clear[pol] >= 88.0:  # healthy, clear
                healthy['n'] += 1
                if pg[pol] == 0.0:
                    healthy['pgeo0'] += 1
                if new != pol:
                    healthy['distort'] += 1
    mr, ms = float(np.mean(mae_rot)), float(np.mean(mae_se2))
    res = dict(n_windows_rot=len(mae_rot), n_windows_se2=len(mae_se2),
               mae_rot_outside_fov=round(mr, 2), mae_se2_outside_fov=round(ms, 2),
               mae_reduction_pct=round(100 * (mr - ms) / max(mr, 1e-9), 2),
               cat_steps=cat, cat_flip_open_rate=round(cat['flip_open'] / max(cat['n'], 1), 4),
               cat_flip_stay_rate=round(cat['flip_stay'] / max(cat['n'], 1), 4),
               cat_blocked_rate=round(cat['blocked'] / max(cat['n'], 1), 4),
               healthy=healthy,
               healthy_distort_rate=round(healthy['distort'] / max(healthy['n'], 1), 4),
               lam=a.lam, beta=a.beta)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
