"""Stage 0 pure primitives for CorticalLoop: deterministic SWA attention and reset-aware targets."""
import math

import numpy as np
import torch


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
