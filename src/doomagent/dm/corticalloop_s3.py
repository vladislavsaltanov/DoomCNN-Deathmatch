"""Stage 3 CorticalLoop System 2 BC: cache loading, memory-forcing losses, and leak-free MAP02 probes.

Safety and determinism invariants:
- Casts cached fp16 (z0, m0, h_s1) immediately to fp32; System 2 never trains or probes in fp16.
- Strictly separates held-out MAP02 validation/probe episodes from training and PCA fitting.
- Enforces match_first=(t==0) vs respawn=first so W_cold persists across deaths inside a match.
"""
import glob
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from doomagent.dm.actions import HEAD_SIZES
from doomagent.dm.corticalloop import D_COLD, D_HOT, D_LOOP, D_NAV, CorticalLoop, SWA_DIM, contract_hinge_loss, softmin_loss
from doomagent.dm.corticalloop_ops import (
    aux_chunk_loss,
    compute_bc_sample_weights,
    compute_loop_closure_targets,
    filter_top_episodes,
    future_action_targets,
    valid_horizon_mask,
)
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS
from doomagent.dm.fastloop_v6 import plan_vicreg_loss


@dataclass
class Stage3Config:
    """Hyperparameters for Stage 3 System 2 BC and A/B memory-forcing arms."""

    memory_forcing: bool = True
    epochs: int = 6
    batch_size: int = 4
    seg_len: int = 32
    grad_accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 1e-2
    clip_grad: float = 1.0
    ttt_w: float = 0.20
    plan_var_w: float = 0.40
    plan_dc_w: float = 0.40
    plan_cov_w: float = 0.05
    slot_ortho_w: float = 0.25
    bc_nav_w: float = 1.0
    aux_chunk_w: float = 0.25
    mf_quad_w: float = 0.50
    mf_stuck_w: float = 0.25
    mf_lc_w: float = 0.25
    s1_drop_p: float = 0.25
    s1_temp: float = 1.5
    label_smoothing: float = 0.05
    holdout_r0: int = 24
    drop_bottom: float = 0.27
    map02_weight: float = 0.5
    obs_weight: float = 3.0
    seed: int = 0
    contract_w: float = 0.0
    contract_rho: float = 0.85
    contractive_mode: str = 'none'
    random_k_max: int = 6
    every_depth: bool = False
    z_anchor_pull: bool = True
    mem_distill_w: float = 0.0
    deliberative: bool = False
    softmin_tau: float = 0.5
    delib_score_w: float = 0.1
    delib_sel_w: float = 1.0
    delib_bal_w: float = 0.01
    stuck_w: float = 0.1
    odo_w: float = 0.0
    egomap_w: float = 0.0


def tau_at_epoch(epoch: int, epochs: int, tau0: float = 0.5, tau_end: float = 0.25) -> float:
    """[Query] Geometric softmin tau schedule epoch->tau (1-indexed); epochs<=1 keeps tau0."""
    if epochs <= 1 or epoch <= 1:
        return float(tau0)
    frac = min(float(epoch - 1) / float(epochs - 1), 1.0)
    return float(tau0 * (float(tau_end) / float(tau0)) ** frac)


class Stage3Heads(nn.Module):
    """Training-only Stage 3 heads on p_pre (discarded before eval and Stage 4 PPO)."""

    def __init__(self, d_loop: int = D_LOOP):
        super().__init__()
        self.fut4 = nn.Linear(d_loop, 768)
        self.fut16 = nn.Linear(d_loop, 768)
        self.retro32 = nn.Linear(d_loop, 768)
        self.stuck = nn.Linear(d_loop, 1)
        self.lc = nn.Linear(d_loop, 1)
        self.aux_chunk = nn.Linear(d_loop, 4 * D_NAV)
        # MapLoop M1 aux heads (training-only): odometry from h_s1 pairs, egomap walkability from h_s1.
        self.odo = nn.Linear(2 * SWA_DIM, 3)
        self.egomap = nn.Linear(SWA_DIM, 64)


def build_s3_splits(
    data_root: str = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm',
    cache_root: str = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16',
    holdout_r0: int = 24,
    drop_bottom: float = 0.27,
    map02_weight: float = 0.5,
    obs_weight: float = 3.0,
) -> tuple[list[dict], list[dict]]:
    """[Query] Partition cached episodes into disjoint filtered train and untouched MAP02 holdout."""
    r0_all = sorted(glob.glob(os.path.join(data_root, 'r0', 'ep_*.npz')))
    r1_all = sorted(glob.glob(os.path.join(data_root, 'r1', 'ep_*.npz')))
    if len(r0_all) <= holdout_r0:
        raise ValueError(f'Need > {holdout_r0} episodes in r0, found {len(r0_all)}')

    val_raw = r0_all[-holdout_r0:]
    train_r0 = filter_top_episodes(r0_all[:-holdout_r0], drop_bottom_share=drop_bottom)
    train_r1 = filter_top_episodes(r1_all, drop_bottom_share=drop_bottom)

    def _to_item(path: str, weight: float) -> dict:
        ds_name = os.path.basename(os.path.dirname(path))
        cpath = os.path.join(cache_root, ds_name, os.path.basename(path))
        if not os.path.exists(cpath):
            raise FileNotFoundError(f'Missing Stage 3 cache file: {cpath}')
        return {'npz': path, 'cache': cpath, 'dir': ds_name, 'weight': float(weight)}

    train_items = [_to_item(p, map02_weight) for p in train_r0] + [_to_item(p, map02_weight) for p in train_r1]
    for d in sorted(glob.glob(os.path.join(data_root, 'obs_v4_demo_*'))):
        for p in sorted(glob.glob(os.path.join(d, 'ep_*.npz'))):
            train_items.append(_to_item(p, obs_weight))
    val_items = [_to_item(p, 1.0) for p in val_raw]
    return train_items, val_items


def compute_quadrants_z0(z0: np.ndarray) -> np.ndarray:
    """[Query] Pool Z0 (T, 96, 6, 8) into L2-normalized 2x4 spatial quadrants (T, 768) in fp32."""
    z = np.asarray(z0, dtype=np.float32)
    T = z.shape[0]
    # 6x8 canvas splits cleanly into 2x4 cells of 3x2 each.
    q = z.reshape(T, 96, 2, 3, 4, 2).mean(axis=(3, 5))
    q = q.transpose(0, 2, 3, 1).reshape(T, 8, 96)
    norms = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-6)
    return (q / norms).reshape(T, 768).astype(np.float32)


def compute_positional_stuck(first: np.ndarray, pose: np.ndarray, bot_visible: np.ndarray) -> np.ndarray:
    """[Query] Geometric stuck target matching evaluate.py STUCK_STEPS=35 / STUCK_DIST=24."""
    first_b = np.asarray(first, dtype=bool)
    p = np.asarray(pose, dtype=np.float64)
    vis = np.asarray(bot_visible, dtype=bool)
    T = len(first_b)
    stuck = np.zeros(T, dtype=bool)
    if T <= STUCK_STEPS:
        return stuck
    no_bad = (~vis) & (~first_b)
    csum = np.concatenate([[0], np.cumsum(no_bad.astype(np.int64))])
    win_ok = (csum[STUCK_STEPS + 1:] - csum[1:T - STUCK_STEPS + 1]) == STUCK_STEPS
    disp = np.hypot(p[STUCK_STEPS:, 0] - p[:-STUCK_STEPS, 0], p[STUCK_STEPS:, 1] - p[:-STUCK_STEPS, 1])
    stuck[STUCK_STEPS:] = win_ok & (disp < STUCK_DIST)
    return stuck


def load_episode_labels(item: dict) -> dict[str, np.ndarray]:
    """[Query] Load lightweight original .npz labels & precompute stuck/loop-closure once per episode."""
    with np.load(item['npz']) as z:
        actions = np.asarray(z['actions'], dtype=np.int64)
        executed = np.asarray(z['executed'], dtype=np.int64) if 'executed' in z.files else actions
        first = np.asarray(z['first'], dtype=bool)
        pose = np.asarray(z['pose'], dtype=np.float64)
        stats = np.asarray(z['stats'], dtype=np.float64)
        counters = np.asarray(z['counters'], dtype=np.float64)
        vis = np.asarray(z['bot_visible'], dtype=bool)
        weapon = np.asarray(z['weapon'], dtype=np.int64)
        modes = (np.asarray(z['modes'], dtype=np.int64) if 'modes' in z.files
                 else np.full(len(pose), 4, dtype=np.int64))
        goal_raw = (np.asarray(z['goal'], dtype=np.float64) if 'goal' in z.files
                    else np.full((len(pose), 2), np.nan, dtype=np.float64))

    T = len(actions)
    prev_action = np.zeros_like(executed)
    if T > 1:
        prev_action[1:] = executed[:-1]

    match_first = np.zeros(T, dtype=bool)
    match_first[0] = True
    respawn = first.copy()
    respawn[0] = False

    ep_id = np.zeros(T, dtype=np.int64)
    fut4_ok = valid_horizon_mask(ep_id, 4, reset=first)
    fut16_ok = valid_horizon_mask(ep_id, 16, reset=first)
    retro32_ok = valid_horizon_mask(ep_id, -32, reset=first)
    pos_stuck = compute_positional_stuck(first, pose, vis)
    lc_label, lc_ok = compute_loop_closure_targets(
        pose[:, :2], ep_id, reset=first, radius=112.0, min_excursion=256.0, min_lag=16, max_lag=400,
    )
    fut_act, fut_ok = future_action_targets(actions, first, k=4)
    sample_weight = compute_bc_sample_weights(first, executed, pose, stats, counters, vis, weapon)

    # MapLoop M1 targets: agent-frame ego-motion per transition (pose angle is DEGREES in [0,360))
    # and pooled egomap walkability. Respawn teleports are masked out of odometry supervision.
    ang = np.deg2rad(pose[:, 2] % 360.0)
    dxy = pose[1:, :2] - pose[:-1, :2]
    dang = np.angle(np.exp(1j * (ang[1:] - ang[:-1])))
    cs_, sn_ = np.cos(ang[:-1]), np.sin(ang[:-1])
    disp_ego = np.zeros((T, 3), dtype=np.float32)
    if T > 1:
        disp_ego[1:, 0] = cs_ * dxy[:, 0] + sn_ * dxy[:, 1]
        disp_ego[1:, 1] = -sn_ * dxy[:, 0] + cs_ * dxy[:, 1]
        disp_ego[1:, 2] = dang
    disp_ok = np.zeros(T, dtype=bool)
    if T > 1:
        disp_ok[1:] = ~first[1:]
    # goal-direction/dist supervision (relative to pose heading; valid where teacher.goal finite)
    gdx = goal_raw[:, 0] - pose[:, 0]
    gdy = goal_raw[:, 1] - pose[:, 1]
    gfwd = gdx * np.cos(ang) + gdy * np.sin(ang)
    gleft = -gdx * np.sin(ang) + gdy * np.cos(ang)
    gdist = np.hypot(gfwd, gleft)
    goal_ok = np.isfinite(goal_raw).all(axis=1) & (gdist > 1.0)
    gerr = np.degrees(np.arctan2(gleft, gfwd))
    goal_sc = np.stack([np.sin(np.deg2rad(gerr)), np.cos(np.deg2rad(gerr)),
                        np.log1p(gdist)], axis=1).astype(np.float32)
    goal_sc[~goal_ok] = 0.0
    with np.load(item['npz']) as zf:
        if 'egomap' in zf.files:
            ego = np.asarray(zf['egomap'], dtype=np.float32)
            egomap8 = ego.reshape(T, 8, 2, 8, 2).mean(axis=(2, 4)).reshape(T, 64).astype(np.float32)
            egomap_ok = np.ones(T, dtype=bool)
        else:
            egomap8 = np.zeros((T, 64), dtype=np.float32)
            egomap_ok = np.zeros(T, dtype=bool)

    return {
        'first': first,
        'action': actions,
        'prev_action': prev_action,
        'match_first': match_first,
        'respawn': respawn,
        'sample_weight': sample_weight,
        'fut_act': fut_act,
        'fut_ok': fut_ok,
        'fut4_ok': fut4_ok,
        'fut16_ok': fut16_ok,
        'retro32_ok': retro32_ok,
        'pos_stuck': pos_stuck,
        'lc_label': lc_label,
        'lc_ok': lc_ok,
        'disp_ego': disp_ego,
        'disp_ok': disp_ok,
        'egomap8': egomap8,
        'egomap_ok': egomap_ok,
        'mode': modes.astype(np.int64),
        'goal_sc': goal_sc,
        'goal_ok': goal_ok,
    }


def preload_labels(items: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """[Query] Precompute lightweight per-episode labels into <100 MB RAM map keyed by npz path."""
    return {it['npz']: load_episode_labels(it) for it in items}


def load_cached_episode(item: dict, label_cache: dict[str, dict[str, np.ndarray]] | None = None) -> dict[str, np.ndarray]:
    """[Query] Load fp16 cache cast to fp32 plus labels, reset masks, and memory-forcing targets."""
    with np.load(item['cache']) as c:
        z0 = np.asarray(c['z0'], dtype=np.float32)
        m0 = np.asarray(c['m0'], dtype=np.float32)
        h_s1 = np.asarray(c['h_s1'], dtype=np.float32)
        # DAgger-Mem teacher-forced memory-error trace targets (absent in legacy caches -> zeros, distill off).
        e_hot_tgt = np.asarray(c['e_hot_t'], dtype=np.float32) if 'e_hot_t' in c.files else np.zeros((len(z0), D_HOT), dtype=np.float32)
        e_cold_tgt = np.asarray(c['e_cold_t'], dtype=np.float32) if 'e_cold_t' in c.files else np.zeros((len(z0), D_COLD), dtype=np.float32)

    lbl = label_cache[item['npz']] if label_cache and item['npz'] in label_cache else load_episode_labels(item)
    T = len(lbl['action'])
    quad_z0 = compute_quadrants_z0(z0)
    idx = np.arange(T, dtype=np.int64)
    fut4_tgt = np.where(lbl['fut4_ok'][:, None], quad_z0[np.clip(idx + 4, 0, T - 1)], 0.0).astype(np.float32)
    fut16_tgt = np.where(lbl['fut16_ok'][:, None], quad_z0[np.clip(idx + 16, 0, T - 1)], 0.0).astype(np.float32)
    retro32_tgt = np.where(lbl['retro32_ok'][:, None], quad_z0[np.clip(idx - 32, 0, T - 1)], 0.0).astype(np.float32)

    return {
        'z0': z0,
        'm0': m0,
        'h_s1': h_s1,
        'e_hot_tgt': e_hot_tgt,
        'e_cold_tgt': e_cold_tgt,
        'action': lbl['action'],
        'prev_action': lbl['prev_action'],
        'match_first': lbl['match_first'],
        'respawn': lbl['respawn'],
        'sample_weight': lbl['sample_weight'],
        'fut_act': lbl['fut_act'],
        'fut_ok': lbl['fut_ok'],
        'fut4_tgt': fut4_tgt,
        'fut4_ok': lbl['fut4_ok'],
        'fut16_tgt': fut16_tgt,
        'fut16_ok': lbl['fut16_ok'],
        'retro32_tgt': retro32_tgt,
        'retro32_ok': lbl['retro32_ok'],
        'pos_stuck': lbl['pos_stuck'],
        'lc_label': lbl['lc_label'],
        'lc_ok': lbl['lc_ok'],
        'disp_ego': lbl['disp_ego'],
        'disp_ok': lbl['disp_ok'],
        'egomap8': lbl['egomap8'],
        'egomap_ok': lbl['egomap_ok'],
        'mode': lbl['mode'],
        'goal_sc': lbl['goal_sc'],
        'goal_ok': lbl['goal_ok'],
    }


def _weighted_schedule(items: list[dict], seed: int) -> list[int]:
    """[Query] Largest-remainder per-episode epoch schedule with seed-random tie-breaking."""
    rng = np.random.default_rng(seed)
    raw = np.array([it['weight'] for it in items], dtype=np.float64)
    target = max(1, int(round(raw.sum())))
    alloc = raw / raw.sum() * target
    counts = np.floor(alloc).astype(np.int64)
    rest = target - int(counts.sum())
    if rest > 0:
        tie = rng.random(len(raw)) * 1e-9
        counts[np.argsort(-(alloc - counts + tie))[:rest]] += 1
    sched = np.repeat(np.arange(len(items)), counts)
    rng.shuffle(sched)
    return sched.tolist()


def _pad_chunk(ep: dict[str, np.ndarray], start: int, seg_len: int, is_chunk0: bool) -> dict[str, np.ndarray]:
    T = len(ep['action'])
    end = min(start + seg_len, T)
    n = max(0, end - start)
    out = {
        'z0': np.zeros((seg_len, 96, 6, 8), dtype=np.float32),
        'm0': np.zeros((seg_len, 32, 6, 8), dtype=np.float32),
        'h_s1': np.zeros((seg_len, SWA_DIM), dtype=np.float32),
        'e_hot_tgt': np.zeros((seg_len, D_HOT), dtype=np.float32),
        'e_cold_tgt': np.zeros((seg_len, D_COLD), dtype=np.float32),
        'disp_ego': np.zeros((seg_len, 3), dtype=np.float32),
        'disp_ok': np.zeros((seg_len,), dtype=bool),
        'egomap8': np.zeros((seg_len, 64), dtype=np.float32),
        'egomap_ok': np.zeros((seg_len,), dtype=bool),
        'action': np.zeros((seg_len, 4), dtype=np.int64),
        'prev_action': np.zeros((seg_len, 4), dtype=np.int64),
        'match_first': np.zeros((seg_len,), dtype=bool),
        'respawn': np.zeros((seg_len,), dtype=bool),
        'valid': np.zeros((seg_len,), dtype=bool),
        'sample_weight': np.zeros((seg_len,), dtype=np.float32),
        'fut_act': np.zeros((seg_len, 4, 2), dtype=np.int64),
        'fut_ok': np.zeros((seg_len, 4), dtype=bool),
        'fut4_tgt': np.zeros((seg_len, 768), dtype=np.float32),
        'fut4_ok': np.zeros((seg_len,), dtype=bool),
        'fut16_tgt': np.zeros((seg_len, 768), dtype=np.float32),
        'fut16_ok': np.zeros((seg_len,), dtype=bool),
        'retro32_tgt': np.zeros((seg_len, 768), dtype=np.float32),
        'retro32_ok': np.zeros((seg_len,), dtype=bool),
        'pos_stuck': np.zeros((seg_len,), dtype=bool),
        'lc_label': np.zeros((seg_len,), dtype=bool),
        'lc_ok': np.zeros((seg_len,), dtype=bool),
        'mode': np.zeros((seg_len,), dtype=np.int64),
        'goal_sc': np.zeros((seg_len, 3), dtype=np.float32),
        'goal_ok': np.zeros((seg_len,), dtype=bool),
    }
    if n > 0:
        for k in out:
            if k == 'valid':
                out['valid'][:n] = True
            else:
                out[k][:n] = ep[k][start:end]
        out['match_first'][0] = bool(is_chunk0)
    return out


def iter_episode_groups(
    items: list[dict],
    batch_size: int = 4,
    seg_len: int = 32,
    seed: int = 0,
    weighted: bool = True,
    label_cache: dict[str, dict[str, np.ndarray]] | None = None,
):
    """[Query] Yield sequential (batch_size, seg_len) fp32 batches per match group with reset flags."""
    order = _weighted_schedule(items, seed) if weighted else list(range(len(items)))
    for g_start in range(0, len(order), batch_size):
        grp_idx = order[g_start:g_start + batch_size]
        # Pad final partial group so CUDA batch size stays constant.
        while len(grp_idx) < batch_size:
            grp_idx.append(grp_idx[-1])
        eps = [load_cached_episode(items[i], label_cache=label_cache) for i in grp_idx]
        n_chunks = max(1, max(-(-len(ep['action']) // seg_len) for ep in eps))
        for c in range(n_chunks):
            s = c * seg_len
            chunks = [_pad_chunk(ep, s, seg_len, is_chunk0=(c == 0)) for ep in eps]
            batch = {k: torch.from_numpy(np.stack([ch[k] for ch in chunks], axis=0)) for k in chunks[0]}
            batch['reset_group'] = (c == 0)
            yield batch


def offdiag_cov_loss(x: torch.Tensor) -> torch.Tensor:
    """[Query] VICReg off-diagonal covariance penalty encouraging high rank on (N, D)."""
    n, d = x.shape
    if n <= 1:
        return x.new_zeros(())
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / float(n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / float(d)


def _slot_ortho_loss(slots: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[Query] Per-sample slot decorrelation: mean squared off-diagonal cosine over N slots, masked by valid."""
    B, T, N, _ = slots.shape
    s = F.normalize(slots.float(), dim=-1, eps=1e-6)
    cos = torch.einsum('btnd,btmd->btnm', s, s)
    off = cos - torch.diag_embed(torch.diagonal(cos, dim1=-2, dim2=-1))
    per = off.pow(2).sum(dim=(-2, -1)) / float(N * (N - 1))
    m = valid.float()
    return (per * m).sum() / m.sum().clamp_min(1.0)


def _masked_quad_cos_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[Query] 1 - cosine_similarity across 8 (2x4) quadrants in fp32."""
    B, T, _ = pred.shape
    p = F.normalize(pred.float().view(B, T, 8, 96), dim=-1, eps=1e-6)
    t = target.float().view(B, T, 8, 96)
    err = 1.0 - (p * t).sum(dim=-1).mean(dim=-1)
    m = mask.float()
    return (err * m).sum() / m.sum().clamp_min(1.0)


def _masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, pos_weight: float) -> torch.Tensor:
    pw = torch.tensor([float(pos_weight)], device=logits.device, dtype=torch.float32)
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), pos_weight=pw, reduction='none')
    m = mask.float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def compute_stage3_loss(
    model: CorticalLoop,
    heads: Stage3Heads,
    h_s1: torch.Tensor,
    p_pre: torch.Tensor,
    batch: dict[str, torch.Tensor],
    cfg: Stage3Config,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """[Query] Compute Stage 3 loss (W_nav BC with S1 logit drop/softening, VICReg+cov, TTT, k=4, MF)."""
    valid = batch['valid']
    v_f = valid.float()
    v_sum = v_f.sum().clamp_min(1.0)
    w_bc = batch['sample_weight'].float() * v_f
    w_sum = w_bc.sum().clamp_min(1.0)

    # S1 nav logits on h_s1 detached + softening & dropout p=0.25 so W_nav receives clean gradients.
    with torch.no_grad():
        h_det = h_s1.detach().float()
        s1_m = model.head_move(h_det)
        s1_t = model.head_turn(torch.cat([h_det, model.move_embed(batch['action'][..., 0])], dim=-1))
        s1_nav = torch.cat([s1_m, s1_t], dim=-1) / float(cfg.s1_temp)
        if cfg.s1_drop_p > 0.0:
            keep = (torch.rand((*valid.shape, 1), device=h_det.device, generator=rng) >= cfg.s1_drop_p).float()
            s1_nav = s1_nav * keep

    m_num, t_num = HEAD_SIZES[0], HEAD_SIZES[1]

    def _bc_at_k(p_k: torch.Tensor) -> torch.Tensor:
        nav_logits = s1_nav + model.w_nav(p_k.float())
        ce_m = F.cross_entropy(nav_logits[..., :m_num].reshape(-1, m_num), batch['action'][..., 0].reshape(-1),
                               reduction='none', label_smoothing=float(cfg.label_smoothing))
        ce_t = F.cross_entropy(nav_logits[..., m_num:].reshape(-1, t_num), batch['action'][..., 1].reshape(-1),
                               reduction='none', label_smoothing=float(cfg.label_smoothing))
        return ((ce_m + ce_t) * w_bc.reshape(-1)).sum() / w_sum

    bc_nav = _bc_at_k(p_pre)
    bc_last = bc_nav
    bc_sel0 = bc_nav  # selected-plan BC (Phase B task gradient through selection weights)
    slot_ce = None
    slot_score_loss = p_pre.new_zeros(())
    slot_balance = p_pre.new_zeros(())
    slot_stuck_bce = p_pre.new_zeros(())
    slot_sel_entropy = 0.0
    slot_score_acc = 0.0
    bc_slot_min = bc_nav
    if cfg.deliberative and getattr(model, 'last_p_slots', None) is not None and getattr(model, 'last_slot_scores', None) is not None:
        # Deliberative slots: per-slot nav CE (BT, N_SLOTS), softmin plan loss (BoD-style),
        # score CE against the detached argmin-CE slot (winner supervision).
        ps = model.last_p_slots.reshape(-1, model.last_p_slots.shape[2], D_LOOP)
        s1_flat = s1_nav.reshape(-1, s1_nav.shape[-1])
        ce_list = []
        for s_idx in range(ps.shape[1]):
            nav_s = s1_flat + model.w_nav(ps[:, s_idx].float())
            ce_m = F.cross_entropy(nav_s[..., :m_num].reshape(-1, m_num), batch['action'][..., 0].reshape(-1),
                                   reduction='none', label_smoothing=float(cfg.label_smoothing))
            ce_t = F.cross_entropy(nav_s[..., m_num:].reshape(-1, t_num), batch['action'][..., 1].reshape(-1),
                                   reduction='none', label_smoothing=float(cfg.label_smoothing))
            ce_list.append(ce_m + ce_t)
        slot_ce = torch.stack(ce_list, dim=1)  # (BT, N_SLOTS)
        wf = w_bc.reshape(-1)
        bc_nav = (softmin_loss(slot_ce, tau=cfg.softmin_tau) * wf).sum() / w_sum
        with torch.no_grad():
            target_slot = slot_ce.detach().argmin(dim=1)
            bc_slot_min = (slot_ce.detach().min(dim=1).values * wf).sum() / w_sum
        scores_flat = model.last_slot_scores.reshape(-1, model.last_slot_scores.shape[2])
        vf = valid.reshape(-1).float()
        slot_score_loss = (F.cross_entropy(scores_flat, target_slot, reduction='none') * vf).sum() / vf.sum().clamp_min(1.0)
        slot_score_acc = float((scores_flat.detach().argmax(dim=1) == target_slot).float().mean())
        bc_last = bc_nav
        # Phase B: load-balance on selection weights (adj scores incl. stuck grounding) + stuck BCE.
        if getattr(model, 'last_slot_stuck', None) is not None:
            stuck_flat = model.last_slot_stuck.reshape(-1, model.last_slot_stuck.shape[2])
            adj_flat = scores_flat - model.loop.score_stuck_mix * stuck_flat
            sel_w = torch.softmax(adj_flat / 0.5, dim=-1)
            mean_w = (sel_w * vf.unsqueeze(1)).sum(0) / vf.sum().clamp_min(1.0)
            slot_balance = ((mean_w - 1.0 / float(mean_w.shape[0])) ** 2).sum() * float(mean_w.shape[0])
            slot_stuck_bce = (F.binary_cross_entropy_with_logits(
                stuck_flat, batch['pos_stuck'].reshape(-1).float().unsqueeze(1).expand_as(stuck_flat),
                reduction='none').mean(dim=1) * vf).sum() / vf.sum().clamp_min(1.0)
            slot_sel_entropy = float((-(sel_w * sel_w.clamp_min(1e-8).log()).sum(dim=1) * vf).sum().detach()
                                     / vf.sum().clamp_min(1.0))
    if cfg.every_depth and not cfg.deliberative and getattr(model, 'last_p_pre_all', None) is not None:
        # Mean-Depth: uniform BC supervision at every unrolled depth in the same forward.
        per_k = [_bc_at_k(model.last_p_pre_all[:, :, kk]) for kk in range(model.last_p_pre_all.shape[2])]
        bc_last = per_k[-1]
        bc_nav = torch.stack(per_k).mean()

    pp_flat = p_pre.reshape(-1, D_LOOP)[valid.reshape(-1)]
    if pp_flat.shape[0] > 1:
        var_loss, dc_loss = plan_vicreg_loss(pp_flat, gamma=0.75)
        cov_loss = offdiag_cov_loss(pp_flat)
    else:
        z0_s = p_pre.new_zeros(())
        var_loss, dc_loss, cov_loss = z0_s, z0_s, z0_s

    ttt_loss = model.last_ttt_loss.float() if model.last_ttt_loss is not None else p_pre.new_zeros(())
    slot_ortho = (
        _slot_ortho_loss(model.last_slots, valid)
        if model.last_slots is not None
        else p_pre.new_zeros(())
    )
    chunk_loss, chunk_acc = aux_chunk_loss(
        heads.aux_chunk(p_pre.float()), batch['fut_act'], batch['fut_ok'], valid, label_smoothing=cfg.label_smoothing,
    )

    contract_loss = (
        contract_hinge_loss(model.last_step_norms, rho=cfg.contract_rho, mask=valid.reshape(-1))
        if getattr(model, 'last_step_norms', None) is not None else p_pre.new_zeros(())
    )
    g_mean_val = float(model.last_g_mean.detach()) if getattr(model, 'last_g_mean', None) is not None else 0.0

    # MapLoop M1: odometry (agent-frame ego-motion from h_s1 pairs) + egomap walkability from h_s1.
    odo_mse = p_pre.new_zeros(())
    egomap_bce = p_pre.new_zeros(())
    if cfg.odo_w > 0.0 and 'disp_ego' in batch:
        h_prev = torch.cat([h_s1[:, :1].float(), h_s1[:, :-1].float()], dim=1)
        odo_pred = heads.odo(torch.cat([h_prev, h_s1.float()], dim=-1))
        scale = torch.tensor([30.0, 30.0, 0.7], device=h_s1.device, dtype=torch.float32)
        omask = (batch['disp_ok'] & valid).float()
        odo_mse = (F.mse_loss(odo_pred, batch['disp_ego'].float() / scale, reduction='none').mean(dim=-1) * omask).sum() / omask.sum().clamp_min(1.0)
    if cfg.egomap_w > 0.0 and 'egomap8' in batch:
        emask = (batch['egomap_ok'] & valid).float()
        egomap_bce = (F.binary_cross_entropy_with_logits(heads.egomap(h_s1.float()), batch['egomap8'].float(),
                                                         reduction='none').mean(dim=-1) * emask).sum() / emask.sum().clamp_min(1.0)

    mem_distill = p_pre.new_zeros(())
    if cfg.mem_distill_w > 0.0 and getattr(model, 'last_e_hot', None) is not None and 'e_hot_tgt' in batch:
        eh = (model.last_e_hot.float() - batch['e_hot_tgt'].float()).pow(2).mean(dim=-1)
        ec = (model.last_e_cold.float() - batch['e_cold_tgt'].float()).pow(2).mean(dim=-1)
        mem_distill = (((eh + ec) * v_f).sum() / v_sum)

    total = (
        cfg.bc_nav_w * bc_nav
        + cfg.ttt_w * ttt_loss
        + cfg.plan_var_w * var_loss
        + cfg.plan_dc_w * dc_loss
        + cfg.plan_cov_w * cov_loss
        + cfg.aux_chunk_w * chunk_loss
        + cfg.slot_ortho_w * slot_ortho
        + cfg.contract_w * contract_loss
        + cfg.mem_distill_w * mem_distill
        + float(cfg.delib_score_w) * slot_score_loss
        + (float(cfg.delib_sel_w) * bc_sel0 if cfg.deliberative else 0.0)
        + float(cfg.delib_bal_w) * slot_balance
        + float(cfg.stuck_w) * slot_stuck_bce
        + float(cfg.odo_w) * odo_mse
        + float(cfg.egomap_w) * egomap_bce
    )

    metrics = {
        'bc_nav': float(bc_nav.detach()),
        'bc_last': float(bc_last.detach()),
        'ttt': float(ttt_loss.detach()),
        'var': float(var_loss.detach()),
        'dc': float(dc_loss.detach()),
        'cov': float(cov_loss.detach()),
        'chunk_ce': float(chunk_loss.detach()),
        'chunk_acc': float(chunk_acc),
        'slot_ortho': float(slot_ortho.detach()),
        'contract': float(contract_loss.detach()),
        'g_mean': g_mean_val,
        'mem_distill': float(mem_distill.detach()),
        'bc_slot_min': float(bc_slot_min.detach()) if torch.is_tensor(bc_slot_min) else float(bc_slot_min),
        'slot_score_acc': float(slot_score_acc),
        'slot_score_loss': float(slot_score_loss.detach()),
        'bc_sel': float(bc_sel0.detach()),
        'slot_balance': float(slot_balance.detach()),
        'slot_stuck_bce': float(slot_stuck_bce.detach()),
        'slot_sel_entropy': float(slot_sel_entropy),
        'odo_mse': float(odo_mse.detach()),
        'egomap_bce': float(egomap_bce.detach()),
    }

    if cfg.memory_forcing:
        l_f4 = _masked_quad_cos_loss(heads.fut4(p_pre), batch['fut4_tgt'], valid & batch['fut4_ok'])
        l_f16 = _masked_quad_cos_loss(heads.fut16(p_pre), batch['fut16_tgt'], valid & batch['fut16_ok'])
        l_r32 = _masked_quad_cos_loss(heads.retro32(p_pre), batch['retro32_tgt'], valid & batch['retro32_ok'])
        l_st = _masked_bce(heads.stuck(p_pre).squeeze(-1), batch['pos_stuck'], valid, pos_weight=10.0)
        l_lc = _masked_bce(heads.lc(p_pre).squeeze(-1), batch['lc_label'], valid & batch['lc_ok'], pos_weight=4.0)
        total = total + cfg.mf_quad_w * (l_f4 + l_f16 + l_r32) + cfg.mf_stuck_w * l_st + cfg.mf_lc_w * l_lc
        metrics.update({
            'mf_f4': float(l_f4.detach()),
            'mf_f16': float(l_f16.detach()),
            'mf_r32': float(l_r32.detach()),
            'mf_stuck': float(l_st.detach()),
            'mf_lc': float(l_lc.detach()),
        })

    metrics['total'] = float(total.detach())
    return total, metrics


@torch.no_grad()
def evaluate_holdout_k_sweep(
    model: CorticalLoop,
    val_items: list[dict],
    dev: torch.device,
    ks: tuple[int, ...] = tuple(range(1, 9)),
) -> dict[str, dict]:
    """[Query] Measure K=1..8 norm stability, slot competition, erank, dc_ratio, and flip rate on holdout."""
    model.eval()
    sub = val_items[:4]
    out = {}
    for k in ks:
        st = model.init_state(4, device=dev)
        p_all, h_all = [], []
        last_diag = None
        for b in iter_episode_groups(sub, batch_size=4, seg_len=32, seed=0, weighted=False):
            if b['reset_group']:
                st = model.init_state(4, device=dev)
            v = b['valid'].reshape(-1)
            p_pre, st, diag, _dm, _dt, _aux = model.encode_s2_from_cache(
                b['z0'].to(dev), b['m0'].to(dev),
                state=st, prev_actions=b['prev_action'].to(dev),
                first=b['respawn'].to(dev), match_first=b['match_first'].to(dev),
                num_loops=k, collect_diag=True,
            )
            last_diag = diag
            p_all.append(p_pre.reshape(-1, D_LOOP)[v].cpu())
            h_all.append(b['h_s1'].to(dev).reshape(-1, SWA_DIM)[v].cpu())

        pp = torch.cat(p_all, dim=0)
        hh = torch.cat(h_all, dim=0)
        xc = pp - pp.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(xc)
        ev = (sv ** 2)
        ev = ev / ev.sum().clamp_min(1e-12)
        erank = float(torch.exp(-(ev * ev.clamp_min(1e-12).log()).sum()))
        pre_std = float(pp.std(dim=0, unbiased=False).mean())
        dc_ratio = float(pp.mean(dim=0).pow(2).sum() / (pp.pow(2).sum(dim=1).mean() + 1e-8))

        lg_base = model.decode_logits(hh.to(dev), p_pre=pp.to(dev), zero_plan=True)
        lg_full = model.decode_logits(hh.to(dev), p_pre=pp.to(dev), zero_plan=False)
        flips = ((lg_base[:, :HEAD_SIZES[0]].argmax(-1) != lg_full[:, :HEAD_SIZES[0]].argmax(-1))
                 | (lg_base[:, HEAD_SIZES[0]:D_NAV].argmax(-1) != lg_full[:, HEAD_SIZES[0]:D_NAV].argmax(-1)))

        out[str(k)] = {
            'plan_pre_std': round(pre_std, 4),
            'plan_dc_ratio': round(dc_ratio, 4),
            'erank': round(erank, 2),
            'decision_flip_rate': round(float(flips.float().mean()), 4),
            'w_nav_norm': round(float(model.w_nav.weight.detach().norm()), 4),
            'slot_mass_min': round(float(last_diag['slot_mass_min']), 4),
            'slot_cos_mean': round(float(last_diag['slot_cos_mean']), 4),
            'x_norms': [round(float(v), 3) for v in last_diag['x_norms']],
            'z_norms': [round(float(v), 3) for v in last_diag['z_norms']],
        }
    return out


@torch.no_grad()
def evaluate_linear_probes(
    model: CorticalLoop,
    train_items: list[dict],
    val_items: list[dict],
    dev: torch.device,
    max_pca_samples: int = 30_000,
) -> dict[str, float]:
    """[Query] Leak-free MAP02 holdout linear probes: p_pre(128) vs train-fitted PCA-128(Z0)."""
    model.eval()
    # Fit PCA-128 strictly on training r0 episodes (never touching val_items).
    train_r0 = [it for it in train_items if it['dir'] == 'r0']
    per_ep = max(1, max_pca_samples // max(len(train_r0), 1))
    pca_chunks = []
    for it in train_r0:
        with np.load(it['cache']) as c:
            z0 = np.asarray(c['z0'], dtype=np.float32)
        stride = max(1, len(z0) // per_ep)
        pca_chunks.append(z0[::stride][:per_ep].reshape(min(per_ep, len(z0[::stride])), -1))
    pca_fit_x = np.concatenate(pca_chunks, axis=0)[:max_pca_samples]
    pca = PCA(n_components=128, random_state=0)
    pca.fit(pca_fit_x)

    # Collect held-out MAP02 episodes sequentially with K=4.
    feats_p, feats_z, r32_t, r32_ok, lc_y, lc_ok, st_y, ep_ids = [], [], [], [], [], [], [], []
    for ep_i in range(0, len(val_items), 4):
        grp = val_items[ep_i:ep_i + 4]
        B_g = len(grp)
        eps = [load_cached_episode(it) for it in grp]
        st = model.init_state(B_g, device=dev)
        n_c = max(-(-len(ep['action']) // 32) for ep in eps)
        for c in range(n_c):
            s = c * 32
            chunks = [_pad_chunk(ep, s, 32, is_chunk0=(c == 0)) for ep in eps]
            z0_b = torch.from_numpy(np.stack([ch['z0'] for ch in chunks])).to(dev)
            m0_b = torch.from_numpy(np.stack([ch['m0'] for ch in chunks])).to(dev)
            pa_b = torch.from_numpy(np.stack([ch['prev_action'] for ch in chunks])).to(dev)
            rsp_b = torch.from_numpy(np.stack([ch['respawn'] for ch in chunks])).to(dev)
            mf_b = torch.from_numpy(np.stack([ch['match_first'] for ch in chunks])).to(dev)
            p_pre, st, _, _dm, _dt, _aux = model.encode_s2_from_cache(
                z0_b, m0_b, state=st, prev_actions=pa_b, first=rsp_b, match_first=mf_b,
                num_loops=4, collect_diag=False,
            )
            for lane, ch in enumerate(chunks):
                vm = ch['valid']
                if not vm.any():
                    continue
                feats_p.append(p_pre[lane, vm].cpu().numpy())
                feats_z.append(pca.transform(ch['z0'][vm].reshape(-1, 96 * 6 * 8)))
                r32_t.append(ch['retro32_tgt'][vm])
                r32_ok.append(ch['retro32_ok'][vm])
                lc_y.append(ch['lc_label'][vm])
                lc_ok.append(ch['lc_ok'][vm])
                st_y.append(ch['pos_stuck'][vm])
                ep_ids.append(np.full(int(vm.sum()), ep_i + lane, dtype=np.int64))

    P = np.concatenate(feats_p, axis=0)
    Z = np.concatenate(feats_z, axis=0)
    R32 = np.concatenate(r32_t, axis=0)
    R32_OK = np.concatenate(r32_ok, axis=0)
    LC = np.concatenate(lc_y, axis=0)
    LC_OK = np.concatenate(lc_ok, axis=0)
    ST = np.concatenate(st_y, axis=0)
    EP = np.concatenate(ep_ids, axis=0)

    folds = EP % 3
    auc_p_lc, auc_z_lc = [], []
    auc_p_st, auc_z_st = [], []
    r2_p_r32, r2_z_r32 = [], []
    cos_p_r32, cos_z_r32 = [], []

    for f in range(3):
        tr, te = folds != f, folds == f
        for name_mask, target, out_p, out_z, bal in (
            (LC_OK, LC, auc_p_lc, auc_z_lc, None),
            (np.ones_like(ST), ST, auc_p_st, auc_z_st, 'balanced'),
        ):
            m_tr, m_te = tr & name_mask, te & name_mask
            if len(np.unique(target[m_te])) < 2 or len(np.unique(target[m_tr])) < 2:
                continue
            for X, bag in ((P, out_p), (Z, out_z)):
                sc = StandardScaler().fit(X[m_tr])
                clf = LogisticRegression(C=1.0, max_iter=1000, class_weight=bal)
                clf.fit(sc.transform(X[m_tr]), target[m_tr].astype(np.int64))
                prob = clf.predict_proba(sc.transform(X[m_te]))[:, 1]
                bag.append(float(roc_auc_score(target[m_te], prob)))

        m_tr, m_te = tr & R32_OK, te & R32_OK
        for X, bag_r2, bag_cos in ((P, r2_p_r32, cos_p_r32), (Z, r2_z_r32, cos_z_r32)):
            sc = StandardScaler().fit(X[m_tr])
            reg = Ridge(alpha=10.0)
            reg.fit(sc.transform(X[m_tr]), R32[m_tr])
            pred = reg.predict(sc.transform(X[m_te]))
            bag_r2.append(float(r2_score(R32[m_te], pred, multioutput='variance_weighted')))
            p_q = pred.reshape(-1, 8, 96)
            t_q = R32[m_te].reshape(-1, 8, 96)
            p_q /= np.linalg.norm(p_q, axis=-1, keepdims=True).clip(min=1e-6)
            bag_cos.append(float((p_q * t_q).sum(axis=-1).mean()))

    return {
        'lc_auc_p_pre': round(float(np.mean(auc_p_lc)), 4) if auc_p_lc else None,
        'lc_auc_pca_z0': round(float(np.mean(auc_z_lc)), 4) if auc_z_lc else None,
        'retro32_r2_p_pre': round(float(np.mean(r2_p_r32)), 4) if r2_p_r32 else None,
        'retro32_r2_pca_z0': round(float(np.mean(r2_z_r32)), 4) if r2_z_r32 else None,
        'retro32_cos_p_pre': round(float(np.mean(cos_p_r32)), 4) if cos_p_r32 else None,
        'retro32_cos_pca_z0': round(float(np.mean(cos_z_r32)), 4) if cos_z_r32 else None,
        'stuck_auc_p_pre': round(float(np.mean(auc_p_st)), 4) if auc_p_st else None,
        'stuck_auc_pca_z0': round(float(np.mean(auc_z_st)), 4) if auc_z_st else None,
        'val_steps': int(len(P)),
        'lc_positive_rate_eligible': round(float(LC[LC_OK].mean()), 4),
    }
