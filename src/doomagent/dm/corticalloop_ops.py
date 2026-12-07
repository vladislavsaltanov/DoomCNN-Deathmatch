"""Stage 0 pure primitives for CorticalLoop: deterministic SWA attention and reset-aware targets."""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS


def build_swa_mask(ep_id: torch.Tensor, window: int = 16, prefix_len: int = 15) -> torch.Tensor:
    """[Query] Build (B, T, L) boolean causal SWA mask over prefix+chunk keys.

    Query i (absolute key index u = prefix_len + i) attends to key j iff
    0 <= u - j < window and ep_id[j] == ep_id[u] (ep_id >= 0). Key j = u is always open.
    """
    if ep_id.ndim != 2:
        raise ValueError(f'ep_id must be 2D (B, L), got shape {tuple(ep_id.shape)}')
    B, L = ep_id.shape
    T = L - int(prefix_len)
    if T <= 0:
        raise ValueError(f'prefix_len={prefix_len} must be < L={L}')
    if window <= 0:
        raise ValueError(f'window must be positive, got {window}')
    dev = ep_id.device
    u = torch.arange(prefix_len, L, device=dev)[:, None]
    j = torch.arange(L, device=dev)[None, :]
    in_win = (u - j >= 0) & (u - j < int(window))
    q_ep = ep_id[:, prefix_len:].unsqueeze(-1)
    k_ep = ep_id.unsqueeze(1)
    same_ep = (q_ep == k_ep) & (q_ep >= 0)
    mask = in_win.unsqueeze(0) & same_ep
    # Self-key j == u must stay open even if caller passed negative dummy ep_id during init.
    diag = (u == j).unsqueeze(0).expand(B, -1, -1)
    return mask | diag


def deterministic_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       attn_mask: torch.Tensor) -> torch.Tensor:
    """[Query] Manual FP32 attention avoiding nondeterministic kernel switching across sequence lengths.

    q: (B, H, T, D), k/v: (B, H, L, D), attn_mask: broadcastable bool mask to (B, H, T, L) where True = keep.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError('q, k, v must be 4D tensors (B, H, seq, D)')
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3] or k.shape[2:] != v.shape[2:]:
        raise ValueError(f'Incompatible shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}')
    mask = attn_mask.bool()
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    scores = scores.masked_fill(~mask, float('-inf'))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v.float())


def _segment_ids_1d(ep_id: np.ndarray, reset: np.ndarray | None) -> np.ndarray:
    """[Query] Monotonic segment id incrementing on episode change or reset/respawn."""
    T = len(ep_id)
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    ep = np.asarray(ep_id, dtype=np.int64)
    boundary = np.zeros(T, dtype=bool)
    boundary[1:] = ep[1:] != ep[:-1]
    if reset is not None:
        rst = np.asarray(reset, dtype=bool)
        if rst.shape != (T,):
            raise ValueError(f'reset shape {rst.shape} != ({T},)')
        boundary |= rst
    boundary[0] = False
    return np.cumsum(boundary, dtype=np.int64)


def valid_horizon_mask(ep_id: np.ndarray, offset: int, reset: np.ndarray | None = None) -> np.ndarray:
    """[Query] True at t iff t + offset is in bounds, shares ep_id, and has no reset in (min, max]."""
    T = len(ep_id)
    if offset == 0:
        return np.ones(T, dtype=bool)
    seg = _segment_ids_1d(ep_id, reset)
    t = np.arange(T, dtype=np.int64)
    target = t + int(offset)
    in_bounds = (target >= 0) & (target < T)
    safe_target = np.clip(target, 0, max(T - 1, 0))
    return in_bounds & (seg[t] == seg[safe_target])


def compute_loop_closure_targets(
    xy: np.ndarray,
    ep_id: np.ndarray,
    reset: np.ndarray | None = None,
    radius: float = 112.0,
    min_excursion: float = 256.0,
    min_lag: int = 16,
    max_lag: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """[Query] Compute binary loop-closure labels and validity mask (history >= min_lag in same life).

    Label[t] == 1 iff there exists s in [t - max_lag, t - min_lag] in the same life/episode segment
    such that ||xy[t] - xy[s]||_2 < radius and max_{u in (s, t)} ||xy[u] - xy[t]||_2 > min_excursion.
    """
    xy_arr = np.asarray(xy, dtype=np.float64)
    if xy_arr.ndim != 2 or xy_arr.shape[1] != 2:
        raise ValueError(f'xy must have shape (T, 2), got {xy_arr.shape}')
    T = len(xy_arr)
    if T == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    if min_lag < 2 or max_lag < min_lag:
        raise ValueError(f'Require 2 <= min_lag <= max_lag, got min_lag={min_lag}, max_lag={max_lag}')

    seg = _segment_ids_1d(ep_id, reset)
    lags = min(int(max_lag), T - 1)
    if lags < min_lag:
        empty = np.zeros(T, dtype=bool)
        return empty, empty.copy()

    # Build (T, lags) pairwise distances for s = t - d (d = 1..lags) inside the same continuous segment.
    dist = np.zeros((T, lags), dtype=np.float64)
    valid = np.zeros((T, lags), dtype=bool)
    for idx, d in enumerate(range(1, lags + 1)):
        same_seg = seg[d:] == seg[:-d]
        valid[d:, idx] = same_seg
        diff = xy_arr[d:] - xy_arr[:-d]
        dist[d:, idx] = np.where(same_seg, np.hypot(diff[:, 0], diff[:, 1]), 0.0)

    max_exc = np.zeros_like(dist)
    max_exc[:, 1:] = np.maximum.accumulate(dist[:, :-1], axis=1)

    start_col = min_lag - 1
    hit = valid[:, start_col:] & (dist[:, start_col:] < float(radius)) & (max_exc[:, start_col:] > float(min_excursion))
    labels = hit.any(axis=1)
    has_history = valid[:, start_col:].any(axis=1)
    return labels, has_history


def filter_top_episodes(files: list[str], drop_bottom_share: float = 0.25) -> list[str]:
    """[Query] Drop bottom `drop_bottom_share` episodes by (frags - deaths, hits), preserving order."""
    if drop_bottom_share <= 0.0 or len(files) <= 1:
        return list(files)
    if drop_bottom_share >= 1.0:
        raise ValueError(f'drop_bottom_share must be < 1.0, got {drop_bottom_share}')
    scored = []
    for idx, path in enumerate(files):
        with np.load(path) as z:
            c = np.asarray(z['counters'], dtype=np.float64)
            net_frags = float(c[-1, 0] - c[-1, 1]) if len(c) else 0.0
            hits = float(c[-1, 2]) if len(c) else 0.0
        scored.append(((net_frags, hits, os.path.basename(path)), idx))
    scored.sort(key=lambda item: item[0])
    drop_n = int(len(files) * float(drop_bottom_share))
    drop_idx = {idx for _, idx in scored[:drop_n]}
    return [p for idx, p in enumerate(files) if idx not in drop_idx]


def compute_bc_sample_weights(
    first: np.ndarray,
    executed: np.ndarray,
    pose: np.ndarray,
    stats: np.ndarray,
    counters: np.ndarray,
    bot_visible: np.ndarray,
    weapon: np.ndarray,
    stuck_w: float = 0.15,
    boost: float = 3.0,
    window: int = 10,
) -> np.ndarray:
    """[Query] Per-step BC weights: downweight passive stuck, boost pre-combat/switch/damage/unstuck windows."""
    first_b = np.asarray(first, dtype=bool)
    T = len(first_b)
    if T == 0:
        return np.zeros(0, dtype=np.float32)

    exe = np.asarray(executed, dtype=np.int64)
    p = np.asarray(pose, dtype=np.float64)
    st = np.asarray(stats, dtype=np.float64)
    cnt = np.asarray(counters, dtype=np.float64)
    vis = np.asarray(bot_visible, dtype=bool)
    wep = np.asarray(weapon, dtype=np.int64)

    w = np.ones(T, dtype=np.float32)

    # Positional stuck without firing (same geometry criterion as evaluate.stuck_steps).
    pos_stuck = np.zeros(T, dtype=bool)
    if T > STUCK_STEPS:
        no_bad = (~vis) & (~first_b)
        csum = np.concatenate([[0], np.cumsum(no_bad.astype(np.int64))])
        win_ok = (csum[STUCK_STEPS + 1:] - csum[1:T - STUCK_STEPS + 1]) == STUCK_STEPS
        disp = np.hypot(p[STUCK_STEPS:, 0] - p[:-STUCK_STEPS, 0], p[STUCK_STEPS:, 1] - p[:-STUCK_STEPS, 1])
        pos_stuck[STUCK_STEPS:] = win_ok & (disp < STUCK_DIST)
        w[pos_stuck & (exe[:, 2] == 0)] = float(stuck_w)

    events = exe[:, 2] > 0
    if T > 1:
        events[1:] |= cnt[1:, 2] > cnt[:-1, 2]                       # hit dealt
        events[1:] |= cnt[1:, 0] > cnt[:-1, 0]                       # frag scored
        events[1:] |= (wep[1:] != wep[:-1]) & (~first_b[1:])         # weapon switch
        events[1:] |= (st[1:, 0] < st[:-1, 0]) & (~first_b[1:])      # damage taken
        step_dxy = np.hypot(p[1:, 0] - p[:-1, 0], p[1:, 1] - p[:-1, 1])
        events[1:] |= pos_stuck[:-1] & (~pos_stuck[1:]) & (~first_b[1:]) & (step_dxy >= 8.0)  # unstuck

    life_start = np.maximum.accumulate(np.where(first_b, np.arange(T), 0))
    for e in np.flatnonzero(events):
        lo = max(int(life_start[e]), int(e) - int(window))
        w[lo:int(e) + 1] = np.maximum(w[lo:int(e) + 1], float(boost))
    return w


def future_action_targets(actions: np.ndarray, first: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """[Query] Next k (move, turn) targets a_{t+1..t+k} masked against match end and respawns."""
    act = np.asarray(actions, dtype=np.int64)
    first_b = np.asarray(first, dtype=bool)
    T = len(act)
    fut_act = np.zeros((T, k, 2), dtype=np.int64)
    fut_ok = np.zeros((T, k), dtype=bool)
    if T == 0:
        return fut_act, fut_ok
    ep_id = np.zeros(T, dtype=np.int64)
    t = np.arange(T, dtype=np.int64)
    for h in range(1, k + 1):
        ok = valid_horizon_mask(ep_id, offset=h, reset=first_b)
        idx = np.clip(t + h, 0, T - 1)
        fut_act[:, h - 1, :] = np.where(ok[:, None], act[idx, :2], 0)
        fut_ok[:, h - 1] = ok
    return fut_act, fut_ok


def aux_chunk_loss(
    logits_chunk: torch.Tensor,
    fut_act: torch.Tensor,
    fut_ok: torch.Tensor,
    mask: torch.Tensor,
    label_smoothing: float = 0.05,
) -> tuple[torch.Tensor, float]:
    """[Query] Auxiliary action-chunking CE loss over k future (move, turn) steps."""
    B, T, _ = logits_chunk.shape
    k = fut_act.shape[2]
    m_num, t_num = HEAD_SIZES[0], HEAD_SIZES[1]
    lg = logits_chunk.view(B, T, k, m_num + t_num)
    lg_m, lg_t = lg[..., :m_num], lg[..., m_num:]
    valid = (mask.unsqueeze(-1).to(fut_ok.device) & fut_ok).reshape(-1)
    n = valid.float().sum().clamp_min(1.0)
    ce_m = F.cross_entropy(lg_m.reshape(-1, m_num), fut_act[..., 0].reshape(-1).long(),
                           reduction='none', label_smoothing=float(label_smoothing))
    ce_t = F.cross_entropy(lg_t.reshape(-1, t_num), fut_act[..., 1].reshape(-1).long(),
                           reduction='none', label_smoothing=float(label_smoothing))
    loss = ((ce_m + ce_t) * valid.float()).sum() / n
    acc = (((lg_m.argmax(-1) == fut_act[..., 0]) & (lg_t.argmax(-1) == fut_act[..., 1])).reshape(-1) & valid).float().sum() / n
    return loss, float(acc.item())
