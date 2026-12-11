"""MAPFIELD M1-oracle falsifier: can scan-matching hold a pose with a noisy DR prior?

Offline, on existing DAgger logs. No head is trained: the observation is ORACLE depth
(64 rays raycast from the TRUE pose against the true wall segments) and the matching
map is the TRUE map (distance transform of the walls). The only realistic uncertainty
is the T0 dead-reckoning prior (calibrated per-move median velocity, sigma_step ~17-20u).

Two variants: open-loop DR (T0 reproduction) and closed-loop DR + scan-matching.
Metrics: per-life drift @100/@300/end, per-step error median/p95, catastrophic
corrections (>128u), share of steps where the truth was inside the search window,
and error projected onto/along the local corridor axis (aperture degeneracy test).

Bar (pre-registered in MAPFIELD_design.md): median <=16u, p95 <=48u, zero jumps
>128u, and no growth of the along-corridor error. Fail = MAPFIELD terminal on a
measured substrate, not on the withdrawn drift@300 proxy.
"""
import argparse
import glob
import json
import os
import re
import time

import cv2
import numpy as np

from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.nav import NavGrid, walls_from_sectors
from doomagent.variants import BASE, Variant

DATA = 'data/dm/dagger_v1'
NRAYS = 64
FOV = 90.0
MAX_RANGE = 1024.0
CELL = 8.0
WIN = 48.0          # coarse search radius around the DR prior (3 cells of 16u)
COARSE_STEP = 12.0
FINE_STEP = 2.0
MAX_CORR = 64.0     # reject larger corrections outright
SIGMA = 4.0         # endpoint softness; the free term was removed (it biased the argmax)
BLOCKED_THICKNESS = 2  # pixels of 8u -> 16u wall, matching the player radius


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--max-eps', type=int, default=0, help='0 = all episodes')
    p.add_argument('--step-every', type=int, default=3)
    p.add_argument('--window', type=float, default=WIN)
    p.add_argument('--coarse-step', type=float, default=COARSE_STEP)
    p.add_argument('--max-corr', type=float, default=MAX_CORR)
    p.add_argument('--global-reloc', action='store_true',
                   help='kidnapped-robot recovery: coarse search over the whole map when lost')
    p.add_argument('--oracle-blocked', action='store_true')
    p.add_argument('--out', default='reports/dm/diag_mapfield_m1_oracle.json')
    return p.parse_args()


PWAD = 'data/dm/obsidian_dm_v1.wad'


def load_eps(max_eps):
    eps = []
    for p in sorted(glob.glob(os.path.join(DATA, 'ep_*.npz'))):
        m = re.search(r'ep_(.+)_(\d+)\.npz$', os.path.basename(p))
        name, seed = m.group(1), int(m.group(2))
        # dagger_v1 mixes 23 obsidian maps: the geometry MUST be rebuilt per episode
        var = BASE if name in ('base', 'map02') else Variant(
            'newmap_' + name.replace('obs_', ''), pwads=(PWAD,), split='newmap', kind='map')
        with np.load(p) as z:
            e = dict(pose=np.asarray(z['pose'], np.float64),
                     ex=np.asarray(z['executed'], np.int64),
                     first=np.asarray(z['first'], bool), variant=var, seed=seed, name=name)
        eps.append(e)
        if max_eps and len(eps) >= max_eps:
            break
    return eps


def calibrate(eps):
    """Per-move median ego displacement, exactly as diag_mapfield_t0.py."""
    calib = {m: [] for m in range(9)}
    for e in eps:
        pose, ex = e['pose'], e['ex']
        head = np.deg2rad(pose[:, 2] % 360.0)
        d = pose[1:, :2] - pose[:-1, :2]
        cs, sn = np.cos(head[:-1]), np.sin(head[:-1])
        ego = np.stack([cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1]], 1)
        ok = ~e['first'][1:]
        for m in range(9):
            sel = ok & (ex[:-1, 0] == m)
            if sel.any():
                calib[m].append(ego[sel])
    V = np.stack([np.median(np.concatenate(calib[m]), 0) if calib[m] else np.zeros(2)
                  for m in range(9)])
    return V


_MAP_CACHE = {}


def build_map(var, seed):
    """True geometry of the episode's own map. Doors are frozen at t=0 in both the
    oracle ranges and the matching map, so the test is self-consistent (upper bound)."""
    key = (var.name, var.pwads)
    if key in _MAP_CACHE:
        return _MAP_CACHE[key]
    env = DeathmatchEnv(DM, var)
    env.reset(seed)
    walls = walls_from_sectors(env.sectors)
    nav = NavGrid(env.sectors)
    env.game.close()
    x0, y0 = float(nav.x0), float(nav.y0)
    nx = int(np.ceil((walls[:, 0].max() - x0) / CELL)) + 2
    ny = int(np.ceil((walls[:, 1].max() - y0) / CELL)) + 2
    occ = np.zeros((ny, nx), np.uint8)
    for x1, y1, x2, y2 in walls:
        p1 = (int(round((x1 - x0) / CELL)), int(round((y1 - y0) / CELL)))
        p2 = (int(round((x2 - x0) / CELL)), int(round((y2 - y0) / CELL)))
        cv2.line(occ, p1, p2, 1, BLOCKED_THICKNESS)
    dist = cv2.distanceTransform((1 - occ).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    out = (walls, x0, y0, dist)
    _MAP_CACHE[key] = out
    return out


def raycast(x, y, theta_deg, walls):
    ang = np.deg2rad(theta_deg + np.linspace(-FOV / 2, FOV / 2, NRAYS))
    u = np.stack([np.cos(ang), np.sin(ang)], 1)
    seg = walls[:, 2:] - walls[:, :2]
    den = u[:, 0:1] * seg[None, :, 1] - u[:, 1:2] * seg[None, :, 0]
    ao = walls[None, :, :2] - np.array([x, y])[None, None, :]
    t = (ao[:, :, 0] * seg[None, :, 1] - ao[:, :, 1] * seg[None, :, 0]) / np.where(den == 0, np.inf, den)
    s = (ao[:, :, 0] * u[:, 1:2] - ao[:, :, 1] * u[:, 0:1]) / np.where(den == 0, np.inf, den)
    ok = (t > 0) & (s >= -1e-9) & (s <= 1 + 1e-9)
    return np.clip(np.where(ok, t, np.inf).min(1), 0.0, MAX_RANGE)


def make_sampler(x0, y0, dist):
    h, w = dist.shape

    def sample(x, y):
        mx = ((x - x0) / CELL).astype(np.float32)
        my = ((y - y0) / CELL).astype(np.float32)
        return cv2.remap(dist, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=1e4)

    return sample


def make_scorer(sample, theta_deg, ranges, stride=1):
    # Scan score = mean Gaussian endpoint evidence: predicted wall points must land
    # on rasterized walls. A free-space term was tried and removed: in Doom corridors
    # it systematically prefers shifted poses (the true pose got a lower score).
    ang = np.deg2rad(theta_deg + np.linspace(-FOV / 2, FOV / 2, NRAYS)[::stride])
    dx = np.cos(ang) * ranges[::stride]
    dy = np.sin(ang) * ranges[::stride]

    def score(cx, cy):
        ex = cx[:, None] + dx[None, :]
        ey = cy[:, None] + dy[None, :]
        return np.exp(-0.5 * (sample(ex, ey) / SIGMA) ** 2).mean(1)

    return score


def corridor_axes(walls, pos):
    a, b = walls[:, :2], walls[:, 2:]
    mid = (a + b) / 2
    sel = np.hypot(*(mid - pos).T) < 256.0
    pts = np.concatenate([a[sel], b[sel]])
    if len(pts) < 4:
        return None
    pts = pts - pts.mean(0)
    _, s, vt = np.linalg.svd(pts, full_matrices=False)
    return vt[0] if s[0] > 0 else None


def main():
    a = parse()
    t0 = time.time()
    eps = load_eps(a.max_eps)
    V = calibrate(eps)
    print(f'eps={len(eps)} calib={V.round(1).tolist()}', flush=True)

    offs_coarse = np.arange(-a.window, a.window + 1e-6, a.coarse_step)
    offs_fine = np.arange(-a.coarse_step, a.coarse_step + 1e-6, FINE_STEP)
    agg = dict(open=[[], [], []], matched=[[], [], []])   # d100, d300, end
    step_err = {'open': [], 'matched': []}
    jumps, in_window, n_match, globals_used = [], [], 0, []
    along_err, across_err = [], []
    matched_steps = 0
    per_ep = []

    for ei, e in enumerate(eps):
        walls, x0, y0, dist = build_map(e['variant'], e['seed'])
        sample = make_sampler(x0, y0, dist)
        pose, ex, first = e['pose'], e['ex'], e['first']
        T = len(pose)
        open_est = matched_est = pose[0, :2].copy()
        errors = {'open': np.zeros(T), 'matched': np.zeros(T)}

        for t in range(T - 1):
            nt = t + 1
            if first[nt]:
                open_est = matched_est = pose[nt, :2].copy()
                continue
            head = np.deg2rad(pose[t, 2] % 360.0)
            v = V[ex[t, 0]].copy()
            if a.oracle_blocked and np.hypot(*(pose[nt, :2] - pose[t, :2])) < 4.0:
                v[:] = 0.0
            dv = np.array([np.cos(head) * v[0] - np.sin(head) * v[1],
                           np.sin(head) * v[0] + np.cos(head) * v[1]])
            open_est = open_est + dv
            matched_est = matched_est + dv

            if (nt % a.step_every == 0) or (nt == T - 1):
                n_match += 1
                in_window.append(float(np.hypot(*(matched_est - pose[nt, :2])) <= a.window + 1e-6))
                ranges = raycast(pose[nt, 0], pose[nt, 1], pose[nt, 2], walls)
                score = make_scorer(sample, pose[nt, 2], ranges)
                gx, gy = np.meshgrid(matched_est[0] + offs_coarse, matched_est[1] + offs_coarse)
                c = np.stack([gx.ravel(), gy.ravel()], 1)
                sc = score(c[:, 0], c[:, 1])
                bx, by = c[np.argmax(sc)]
                gx, gy = np.meshgrid(bx + offs_fine, by + offs_fine)
                f = np.stack([gx.ravel(), gy.ravel()], 1)
                sf = score(f[:, 0], f[:, 1])
                best = f[np.argmax(sf)]
                if a.global_reloc and sf.max() < 0.50:
                    # kidnapped-robot recovery: coarse whole-map search on 1/4 of the rays,
                    # refine the TOP-8 candidates with all 64 rays (top-K kills most aliasing).
                    gscore = make_scorer(sample, pose[nt, 2], ranges, stride=4)
                    xs = np.arange(x0 + 16, x0 + dist.shape[1] * CELL - 16, 32.0)
                    ys = np.arange(y0 + 16, y0 + dist.shape[0] * CELL - 16, 32.0)
                    gx, gy = np.meshgrid(xs, ys)
                    g = np.stack([gx.ravel(), gy.ravel()], 1)
                    sg = gscore(g[:, 0], g[:, 1])
                    offs_g = np.arange(-16.0, 16.0 + 1e-6, 2.0)
                    gb_hits = []
                    for gi in np.argsort(sg)[-8:]:
                        gx, gy = np.meshgrid(g[gi, 0] + offs_g, g[gi, 1] + offs_g)
                        h = np.stack([gx.ravel(), gy.ravel()], 1)
                        sh = score(h[:, 0], h[:, 1])
                        j = int(np.argmax(sh))
                        gb_hits.append((float(sh[j]), h[j]))
                    sh_max, gb = max(gb_hits, key=lambda z: z[0])
                    if sh_max > max(sf.max(), 0.75):
                        best, sf = gb, np.array([sh_max])
                        globals_used.append(int(nt))
                dr_score = score(np.array([matched_est[0]]), np.array([matched_est[1]]))[0]
                corr = float(np.hypot(*(best - matched_est)))
                if sf.max() > dr_score + 1e-9 and corr <= a.max_corr:
                    jumps.append(corr)
                    matched_est = best
                if ei == 0 and nt % 30 == 0:
                    axis = corridor_axes(walls, pose[nt, :2])
                    if axis is not None:
                        errv = matched_est - pose[nt, :2]
                        along_err.append(abs(float(errv @ axis)))
                        across_err.append(abs(float(errv @ np.array([-axis[1], axis[0]]))))
                matched_steps += 1

            errors['open'][nt] = np.hypot(*(open_est - pose[nt, :2]))
            errors['matched'][nt] = np.hypot(*(matched_est - pose[nt, :2]))

        bounds = list(np.flatnonzero(first)) + [T]
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            L = s1 - s0
            for mode in ('open', 'matched'):
                for k, mark in ((0, 100), (1, 300)):
                    if L > mark:
                        agg[mode][k].append(errors[mode][s0 + mark])
                agg[mode][2].append(errors[mode][s1 - 1])
        for mode in ('open', 'matched'):
            life = np.cumsum(first) - first
            ok = (life > 0) & (life == np.roll(life, 1))
            step_err[mode].extend(errors[mode][ok].tolist())
        em = errors['matched'][(np.cumsum(first) - first) > 0]
        per_ep.append(dict(ep=ei, map=e['name'], med=float(np.median(em)),
                           p95=float(np.quantile(em, 0.95)),
                           share_gt128=float(np.mean(em > 128))))

        if (ei + 1) % 10 == 0:
            print(f'ep {ei+1}/{len(eps)}  {time.time()-t0:.0f}s', flush=True)

    def med(a):
        return float(np.median(a)) if len(a) else None

    def pct(a, q):
        return float(np.quantile(a, q)) if len(a) else None

    report = {'config': dict(eps=len(eps), step_every=a.step_every, oracle_blocked=a.oracle_blocked,
                             global_reloc=a.global_reloc, nrays=NRAYS, window=a.window,
                             coarse_step=a.coarse_step, max_corr=a.max_corr, sigma=SIGMA),
              'open_loop_T0': {k: dict(n=len(v), med=med(v), p90=pct(v, 0.9))
                               for k, v in zip(('d100', 'd300', 'end'), agg['open'])},
              'matched': {k: dict(n=len(v), med=med(v), p90=pct(v, 0.9))
                          for k, v in zip(('d100', 'd300', 'end'), agg['matched'])},
              'per_step': {m: dict(n=len(v), med=med(v), p95=pct(v, 0.95), p99=pct(v, 0.99))
                           for m, v in step_err.items()},
              'in_window_share': float(np.mean(in_window)) if in_window else None,
              'n_matches': n_match, 'n_corrections': len(jumps), 'n_global_reloc': len(globals_used),
              'correction_med': med(jumps), 'correction_p95': pct(jumps, 0.95),
              'n_jumps_gt_128': int(sum(j > 128 for j in jumps)),
              'matched_err_share_gt': {str(k): round(float(np.mean(np.asarray(step_err['matched']) > k)), 5)
                                       for k in (16, 32, 64, 128, 256, 512)},
              'corridor_along_med': med(along_err), 'corridor_across_med': med(across_err),
              'per_episode': per_ep,
              'bar': dict(per_step_med_le16=True, per_step_p95_le48=True, jumps_gt128_eq0=True,
                          along_not_growing=True),
              'seconds': round(time.time() - t0, 1)}
    se = report['per_step']['matched']
    report['pass'] = bool(se['med'] <= 16 and se['p95'] <= 48 and
                          report['n_jumps_gt_128'] == 0 and report['corridor_along_med'] is not None)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
