"""ROLLOOP stop-gate falsifiers F1+F2 (minimax consult):
F1: frozen ProxEnc free/blocked classification in near field (GT depth<512) on gate
    maps (teacher_ceiling MAP01/17/23 + h2_round0 MAP27/31). Kill: balacc < 0.90.
F2: 360 panorama from rolling prox window (dagger_triloop eps): rotated profiles
    predict back-bearing depths vs raycast GT. Kill: AUC < 0.75 (free/blocked) or
    rotation error > 2x unrotated error.
-> reports/dm/diag_rollloop_falsifiers.json"""
import glob
import json
import pickle
import re

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import MAX_D, ProximityEncoder, bearing_offsets, raycast_depths

CKPT = 'runs/dm/h1_proximity/last.pt'
OUT = 'reports/dm/diag_rollloop_falsifiers.json'


def load_walls(gk, cache={}):
    if gk not in cache:
        with open(f'data/dm_h1/sectors/{gk}.pkl', 'rb') as fh:
            cache[gk] = walls_from_sectors(pickle.load(fh))
    return cache[gk]


def gt_depths(walls, pose, offsets_deg):
    # full-circle raycast at world angles heading+offsets (vectorized like raycast_depths)
    out = np.empty((len(pose), len(offsets_deg)), np.float64)
    for t, (x, y, a) in enumerate(pose):
        ang = np.radians(a + offsets_deg)
        dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
        x1, y1, x2, y2 = (walls[:, i][None, :] for i in range(4))
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = ((x1 - x) * ey - (y1 - y) * ex) / den
            uu = ((x1 - x) * dy - (y1 - y) * dx) / den
        ok = (np.abs(den) > 1e-9) & (tt > 0) & (uu >= 0) & (uu <= 1)
        tt = np.where(ok, tt, np.inf)
        out[t] = np.minimum(tt.min(axis=1), MAX_D)
    return out


@torch.no_grad()
def prox_predict(enc, npz, device):
    mm = np.load(npz[:-4] + '.frames.npy', mmap_mode='r')
    preds = []
    for s in range(0, len(mm), 256):
        fr = torch.from_numpy(np.ascontiguousarray(mm[s:s + 256])[:, None].astype(np.float32) / 255.0).to(device)
        preds.append(enc(fr)['depth'].cpu().numpy())
    return np.concatenate(preds)


def f1(enc, device):
    files = (sorted(glob.glob('data/dm/teacher_ceiling/ep_obs_map01_*.npz'))[::4] +
             sorted(glob.glob('data/dm/teacher_ceiling/ep_obs_map17_*.npz'))[::4] +
             sorted(glob.glob('data/dm/teacher_ceiling/ep_obs_map23_*.npz'))[::4] +
             sorted(glob.glob('data/dm/h2_round0/ep_obs_map27_*.npz'))[::4] +
             sorted(glob.glob('data/dm/h2_round0/ep_obs_map31_*.npz'))[::4])
    offs = bearing_offsets()
    per_map = {}
    all_pred, all_gt = [], []
    for f in files:
        m = re.search(r'map(\d+)', f.lower())
        gk = 'map' + m.group(1)
        walls = load_walls(gk)
        with np.load(f) as z:
            pose = z['pose'].astype(np.float64)
        idx = np.arange(0, len(pose), 3)
        gt = gt_depths(walls, pose[idx], offs)
        pred = prox_predict(enc, f, device)[idx]
        per_map.setdefault(gk, []).append((pred, gt))
        all_pred.append(pred); all_gt.append(gt)
    def balacc(preds_gts):
        ps = np.concatenate([p.ravel() for p, _ in preds_gts])
        gs = np.concatenate([g.ravel() for _, g in preds_gts])
        near = gs < 512
        blocked = gs < 96
        free = (gs >= 192) & near
        sel = near & (blocked | free)
        pred_blocked = ps[sel] < 96
        y = blocked[sel]
        if y.sum() == 0 or (~y).sum() == 0:
            return None
        tpr = float((pred_blocked & y).sum() / y.sum())
        tnr = float((~pred_blocked & ~y).sum() / (~y).sum())
        return 0.5 * (tpr + tnr)
    res = {gk: balacc(v) for gk, v in per_map.items()}
    res['overall'] = balacc([(np.concatenate(all_pred), np.concatenate(all_gt))])
    return res


def f2():
    offs = bearing_offsets()
    pano_offs = (np.arange(64) - 32) * 5.625 + 2.8125  # 64 bins centered, rel heading
    rows = []
    for f in sorted(glob.glob('data/dm/dagger_triloop/ep_*.npz'))[::6]:
        name = f.split('/')[-1].split('\\')[-1]
        m = re.search(r'map(\d+)', f.lower())
        gk = 'map' + m.group(1)
        walls = load_walls(gk)
        with np.load(f) as z:
            pose = z['pose'].astype(np.float64)
            first = z['first']
        with np.load(f'data/dm_cache_triloop_fp16/dagger_triloop/{name}') as c:
            prox = c['prox_depth'].astype(np.float64)
        T = len(pose)
        for t in range(40, T, 10):
            if first[max(0, t - 31):t + 1].any():
                continue
            # panorama assemble: for each pano bin, most recent profile covering it
            pano = np.full(64, np.nan)
            pano0 = np.full(64, np.nan)
            for k in range(t, max(t - 32, -1), -1):
                dh = (pose[t, 2] - pose[k, 2] + 180.0) % 360.0 - 180.0
                rel = dh + offs  # world bearing of profile bin b relative current heading
                bins = np.round(rel / 5.625).astype(int)  # pano index offset from center
                bins0 = np.round(offs / 5.625).astype(int)  # unrotated baseline (ignore dh)
                for b in range(16):
                    idx = 32 + bins[b]
                    if 0 <= idx < 64 and np.isnan(pano[idx]):
                        pano[idx] = prox[k, b]
                    idx0 = 32 + bins0[b]
                    if 0 <= idx0 < 64 and np.isnan(pano0[idx0]):
                        pano0[idx0] = prox[k, b]
            gt = gt_depths(walls, pose[t:t + 1], pano_offs)[0]
            rows.append((pano, gt, pano0))
    # back bearings: pano idx <24 or >40 (outside current +-45deg FOV approx: |rel|>45)
    rels = np.abs(pano_offs)
    back = rels > 45.0
    P = np.stack([r[0] for r in rows]); G = np.stack([r[1] for r in rows]); P0 = np.stack([r[2] for r in rows])
    Pb, Gb, P0b = P[:, back], G[:, back], P0[:, back]
    ok = ~np.isnan(Pb) & ~np.isnan(P0b)
    cov = float((~np.isnan(Pb)).mean())
    y = (Gb[ok] >= 192).astype(int)
    auc = float(roc_auc_score(y, Pb[ok])) if y.sum() and (~y.astype(bool)).sum() else None
    mae = float(np.abs(np.clip(Pb[ok], 0, MAX_D) - Gb[ok]).mean())
    mae0 = float(np.abs(np.clip(P0b[ok], 0, MAX_D) - Gb[ok]).mean())
    return dict(coverage=cov, auc_free=auc, mae_back=mae, mae_back_unrotated=mae0,
                rotation_ratio=mae / max(mae0, 1e-9), n_back_samples=int(ok.sum()))


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = ProximityEncoder()
    enc.load_state_dict(torch.load(CKPT, map_location='cpu')['state'])
    enc = enc.to(device).eval()
    r1 = f1(enc, device)
    print('F1', r1, flush=True)
    r2 = f2()
    print('F2', r2, flush=True)
    out = dict(F1={k: v for k, v in r1.items()}, F2=r2,
               stop_gate_pass=bool((r1.get('overall') or 0) >= 0.90 and (r2['auc_free'] or 0) >= 0.75
                                   and r2['rotation_ratio'] < 2.0))
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
