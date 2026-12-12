"""H1 proximity tract (TRILOOP plan §3): own small encoder from the frame -> 16 bearings
across the 90deg FOV x (wall depth in map units, confidence). Labels are raycast against
walls_from_sectors geometry from the privileged pose (walls only; sprites never occlude
a label). Repeatability: one predicted wall point seen from two poses <=30 steps apart
after a known-heading turn must give the same distance."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_BEARINGS = 16
FOV_DEG = 90.0
MAX_D = 1024.0
# Fixed standardization constants for log-depth (measured on H1 train labels, hit rays).
PROX_LOG_MEAN = 5.5070
PROX_LOG_STD = 0.9196


def bearing_offsets():
    # image left -> right; left is heading+ (teacher: left = angle+90, nav.wall_dist)
    step = FOV_DEG / N_BEARINGS
    return FOV_DEG / 2 - step / 2 - step * np.arange(N_BEARINGS)


def bearing_pool_matrix(ncol=40, width=320, stride=8):
    """(16, ncol) pooling weights aligning conv columns to angular bearing wedges.
    adaptive_avg_pool2d((.,16)) is uniform in PIXELS; bearings are uniform in ANGLE,
    so pixel-uniform pooling misaligns rays by up to ~5deg (run-3 fix, minimax-audited).
    Row centroids sit on the bearing rays; flip-symmetric so mirror aug stays exact."""
    step = FOV_DEG / N_BEARINGS / 2
    hi = np.radians(bearing_offsets() + step)
    lo = np.radians(bearing_offsets() - step)
    a = (width / 2 - (width / 2) * np.tan(hi)) / stride   # left edge, conv-col units
    b = (width / 2 - (width / 2) * np.tan(lo)) / stride
    c = np.arange(ncol)[None, :]
    w = np.clip(np.minimum(c + 1, b[:, None]) - np.maximum(c, a[:, None]), 0, None)
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


def raycast_depths(walls, x, y, angle_deg, max_d=MAX_D):
    """(16,) distances along the FOV bearings from (x, y, angle_deg); max_d when no wall."""
    if len(walls) == 0:
        return np.full(N_BEARINGS, max_d)
    ang = np.radians(angle_deg + bearing_offsets())          # (16,)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]       # (16, 1)
    x1, y1, x2, y2 = (walls[:, i][None, :] for i in range(4))
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((x1 - x) * ey - (y1 - y) * ex) / den
        u = ((x1 - x) * dy - (y1 - y) * dx) / den
    ok = (np.abs(den) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf)
    return np.minimum(t.min(axis=1), max_d)


def raycast_depths_seg(walls, x, y, angle_deg, max_d=MAX_D):
    """Like raycast_depths, plus argmin wall index per bearing (-1 on miss)."""
    if len(walls) == 0:
        return np.full(N_BEARINGS, max_d), np.full(N_BEARINGS, -1)
    ang = np.radians(angle_deg + bearing_offsets())
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    x1, y1, x2, y2 = (walls[:, i][None, :] for i in range(4))
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((x1 - x) * ey - (y1 - y) * ex) / den
        u = ((x1 - x) * dy - (y1 - y) * dx) / den
    ok = (np.abs(den) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf)
    seg = t.argmin(axis=1)
    tmin = t[np.arange(N_BEARINGS), seg]
    d = np.minimum(tmin, max_d)
    return d, np.where(np.isfinite(tmin) & (tmin <= max_d), seg, -1)


def labels_for_episode(pose, walls, max_d=MAX_D):
    """pose (T,3) x,y,angle_deg -> (T,16) float32 wall distances in map units."""
    out = np.empty((len(pose), N_BEARINGS), np.float32)
    for t, (x, y, a) in enumerate(pose):
        out[t] = raycast_depths(walls, float(x), float(y), float(a), max_d)
    return out


def flip_sample(frame, lab):
    """Horizontal mirror augmentation: frame (H,W) flipped, bearing labels reversed.
    Exact under world mirror x->-x, heading->180-heading (tested vs raycast)."""
    return np.ascontiguousarray(frame[:, ::-1]), np.ascontiguousarray(lab[::-1])


def _wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def repeatability_errors(pose, first, preds, horizon=30, min_turn_deg=15.0):
    """Self-consistency errors (units) of predicted wall points across pose pairs."""
    pose = np.asarray(pose, np.float64)
    preds = np.asarray(preds, np.float64)
    offs = bearing_offsets()
    step = FOV_DEG / N_BEARINGS
    top = FOV_DEG / 2 - step / 2
    idx = np.where(np.asarray(first, bool), np.arange(len(first)), 0)
    starts = np.maximum.accumulate(idx)
    errs = []
    for t in range(len(pose)):
        for k in range(1, horizon + 1):
            t2 = t + k
            if t2 >= len(pose) or starts[t2] != starts[t]:
                continue
            if abs(_wrap180(pose[t2, 2] - pose[t, 2])) < min_turn_deg:
                continue
            if math.hypot(*(pose[t2, :2] - pose[t, :2])) < 1.0:
                continue
            wdir = np.radians(pose[t, 2] + offs)
            px = pose[t, 0] + preds[t] * np.cos(wdir)
            py = pose[t, 1] + preds[t] * np.sin(wdir)
            vx, vy = px - pose[t2, 0], py - pose[t2, 1]
            dist2 = np.hypot(vx, vy)
            off2 = _wrap180(np.degrees(np.arctan2(vy, vx)) - pose[t2, 2])
            f = (top - off2) / step
            ok = (f >= 0) & (f <= N_BEARINGS - 1)
            if not ok.any():
                continue
            lo = np.clip(np.floor(f).astype(int), 0, N_BEARINGS - 2)
            frac = np.clip(f - lo, 0.0, 1.0)
            interp = preds[t2, lo] * (1 - frac) + preds[t2, lo + 1] * frac
            errs.append(np.abs(interp - dist2)[ok])
    return np.concatenate(errs) if errs else np.empty(0)


def repeatability_detail(pose, first, preds, segs=None, horizon=30, min_turn_deg=15.0):
    """Per-pair repeatability records (same pair selection as repeatability_errors),
    with both interpolation and nearest-bearing errors and geometry covariates."""
    pose = np.asarray(pose, np.float64)
    preds = np.asarray(preds, np.float64)
    offs = bearing_offsets()
    step = FOV_DEG / N_BEARINGS
    top = FOV_DEG / 2 - step / 2
    idx = np.where(np.asarray(first, bool), np.arange(len(first)), 0)
    starts = np.maximum.accumulate(idx)
    rec = dict(err_interp=[], err_nearest=[], dist1=[], dhead=[], off_frac=[],
               same_seg=[])
    for t in range(len(pose)):
        for k in range(1, horizon + 1):
            t2 = t + k
            if t2 >= len(pose) or starts[t2] != starts[t]:
                continue
            dh = abs(_wrap180(pose[t2, 2] - pose[t, 2]))
            if dh < min_turn_deg or math.hypot(*(pose[t2, :2] - pose[t, :2])) < 1.0:
                continue
            wdir = np.radians(pose[t, 2] + offs)
            px = pose[t, 0] + preds[t] * np.cos(wdir)
            py = pose[t, 1] + preds[t] * np.sin(wdir)
            vx, vy = px - pose[t2, 0], py - pose[t2, 1]
            dist2 = np.hypot(vx, vy)
            off2 = _wrap180(np.degrees(np.arctan2(vy, vx)) - pose[t2, 2])
            f = (top - off2) / step
            ok = (f >= 0) & (f <= N_BEARINGS - 1)
            if not ok.any():
                continue
            lo = np.clip(np.floor(f).astype(int), 0, N_BEARINGS - 2)
            frac = np.clip(f - lo, 0.0, 1.0)
            interp = preds[t2, lo] * (1 - frac) + preds[t2, lo + 1] * frac
            near = np.clip(np.round(f).astype(int), 0, N_BEARINGS - 1)
            rec['err_interp'].append(np.abs(interp - dist2)[ok])
            rec['err_nearest'].append(np.abs(preds[t2, near] - dist2)[ok])
            rec['dist1'].append(preds[t][ok])
            rec['dhead'].append(np.full(int(ok.sum()), dh))
            rec['off_frac'].append(np.abs(f - near)[ok] / 1.0)  # in bearing steps, 0..0.5
            if segs is not None:
                rec['same_seg'].append((segs[t] == segs[t2][near])[ok])
            else:
                rec['same_seg'].append(np.zeros(int(ok.sum()), bool))
    return {k: (np.concatenate(v) if v else np.empty(0)) for k, v in rec.items()}


class ProximityEncoder(nn.Module):
    """3 conv blocks from the grayscale frame (stack=1) -> per-bearing (depth, conf).
    Run-3 geometry (minimax-audited): vertical pool 8 rows; horizontal pooling by the
    bearing_pool_matrix (angular wedges), not pixel-uniform adaptive pooling."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 7, stride=2, padding=3), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.register_buffer('bearing_pool',
                             torch.tensor(bearing_pool_matrix()))  # (16,40)
        self.feat = nn.Linear(128 * 8, 128)
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        h = F.adaptive_avg_pool2d(self.conv(x), (8, 40))           # (B,128,8,40)
        h = torch.einsum('bcvh,ih->bcvi', h, self.bearing_pool)    # (B,128,8,16)
        h = h.permute(0, 3, 1, 2).reshape(x.shape[0], N_BEARINGS, -1)
        o = self.head(F.relu(self.feat(h)))                        # (B,16,2)
        depth = (F.softplus(o[..., 0]) * 64.0).clamp(1.0, MAX_D)
        return dict(depth=depth, conf_logit=o[..., 1])
