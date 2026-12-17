"""CorticalLoop (System 1 + System 2, Graph-Safe): ~2.48M architecture with clean 3-horizon memory.

Design invariants:
- Single grayscale frame I_t in (B, T, 1, 240, 320); fixed pools only (no Adaptive*Pool2d, no FlashAttention).
- Graph-safe forward when collect_diag=False: zero GPU->CPU syncs (.item()/.cpu()/float()), zero tensor-data Python `if`.
- Reset separation: `life_reset` resets L1, SWA, W_hot, S_cold, M_buf, cnt; `is_new_match` also resets W_cold.
- Combat isolation (Invariant 3): head_fire & head_weapon read strictly h_s1; System 2 gradients detach at Z_0/M_0.
"""
import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from doomagent.dm.actions import HEAD_SIZES, N_LOGITS, VEC_DIM
from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.config import DM
from doomagent.dm.corticalloop_ops import build_swa_mask, deterministic_sdpa
from doomagent.dm.fastloop import RMSNorm, actions_to_onehot
from doomagent.dm.proximity import PROX_LOG_MEAN, PROX_LOG_STD, ProximityEncoder, bearing_offsets
from doomagent.dm.spatial import MAP_CELL, MAP_N
from doomagent.dm.spatial_memory import SpatialMapMemory

SWA_WINDOW = 16
SWA_PREFIX = SWA_WINDOW - 1
SWA_DIM = 384
SWA_HEADS = 6
SWA_HEAD_DIM = SWA_DIM // SWA_HEADS
L1_CHANNELS = 24
L1_CACHE_LEN = 3
AIM_GRID = (3, 20)
CHUNK_K = 4

D_HOT = 64
D_COLD = 128
COLD_CHUNK = 8
N_SLOTS = 8
D_LOOP = 128
LOOP_HEADS = 4
LOOP_HEAD_DIM = D_LOOP // LOOP_HEADS
LOOP_FFN_DIM = 384
D_NAV = HEAD_SIZES[0] + HEAD_SIZES[1]
TRK_X_DIM = D_LOOP + 48 + D_NAV  # p_pre + z0 channel-mean (6x8) + prev-action one-hot = 200
TRK_DECAYS = (0.85, 0.95, 0.99)
TRK_EMA_DIM = TRK_X_DIM * len(TRK_DECAYS)  # 600


def _rms_no_gain(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


def contract_hinge_loss(step_norms: torch.Tensor, rho: float = 0.85, eps: float = 1e-5,
                        mask: torch.Tensor | None = None) -> torch.Tensor:
    """[Query] Trajectory contraction hinge: mean_k relu(||dx_{k+1}||/(||dx_k||+eps) - rho)^2 over last dim K.

    step_norms (..., K) with K>=2 gives K-1 ratio terms; K<2 -> 0. Optional mask (...) selecting rows.
    """
    if step_norms.shape[-1] < 2:
        return step_norms.new_zeros(())
    ratio = step_norms[..., 1:] / (step_norms[..., :-1] + float(eps))
    hinge = F.relu(ratio - float(rho)).pow(2)
    if mask is not None:
        m = mask.float()
        while m.ndim < hinge.ndim:
            m = m.unsqueeze(-1)
        return (hinge * m).sum() / m.sum().clamp_min(1.0)
    return hinge.mean()


def softmin_loss(ce: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """[Query] Smooth minimum over the last dim: -tau * logsumexp(-ce/tau). tau->0 recovers min (BoD-style)."""
    return -float(tau) * torch.logsumexp(-ce / float(tau), dim=-1)


@dataclass
class CorticalLoopState:
    """Recurrent per-environment state carried across T=1 steps, T=32 chunks, and CUDA Graph buffers."""

    l1_cache: torch.Tensor     # (B, 3, 24, 6, 8) fp32
    l1_valid: torch.Tensor     # (B,) int64 in [0, 3]
    k_cache: torch.Tensor      # (B, 15, 6, 64) fp32
    v_cache: torch.Tensor      # (B, 15, 6, 64) fp32
    ep_id_cache: torch.Tensor  # (B, 15) int64 (-1 = empty)
    step_counter: torch.Tensor # (B,) int64
    ep_counter: torch.Tensor   # (B,) int64 (-1 = uninitialized)
    w_hot: torch.Tensor        # (B, 64, 64) fp32
    w_cold: torch.Tensor       # (B, 128, 128) fp32
    s_cold: torch.Tensor       # (B, 128, 128) fp32
    m_cold: torch.Tensor       # (B, 128, 128) fp32
    cnt: torch.Tensor          # (B,) int64
    trk_ema: torch.Tensor      # (B, TRK_EMA_DIM) fp32 blocking-tracker EMA bank
    trk_prev_zm: torch.Tensor  # (B, 48) fp32 previous z0 channel-mean summary
    # TRILOOP proximity-branch memory (independent hot/cold; None for non-triloop states)
    w_hot_p: torch.Tensor | None = None    # (B, 64, 64)
    w_cold_p: torch.Tensor | None = None   # (B, 128, 128)
    s_cold_p: torch.Tensor | None = None   # (B, 128, 128)
    m_cold_p: torch.Tensor | None = None   # (B, 128, 128)
    cnt_p: torch.Tensor | None = None      # (B,)
    # TRILOOP stuck-counter state (DAgger fine-tune): EMA log-depth ring (window 17)
    stk_ema: torch.Tensor | None = None      # (B, 16) EMA of log prox-depth per bearing
    stk_ring: torch.Tensor | None = None     # (B, 17, 16) EMA history ring buffer
    stk_cnt: torch.Tensor | None = None      # (B,) blocked-streak count (float)
    stk_prog: torch.Tensor | None = None     # (B,) consecutive-progress count (float)
    # Explicit egocentric spatial memory (direction 2; None when spatial_map_on=False)
    map_state: torch.Tensor | None = None    # (B, hidden, map_n, map_n) fp32

    def detach(self) -> 'CorticalLoopState':
        """[Query] Graph-detached copy for truncated BPTT across chunks."""
        return CorticalLoopState(
            l1_cache=self.l1_cache.detach(),
            l1_valid=self.l1_valid.detach(),
            k_cache=self.k_cache.detach(),
            v_cache=self.v_cache.detach(),
            ep_id_cache=self.ep_id_cache.detach(),
            step_counter=self.step_counter.detach(),
            ep_counter=self.ep_counter.detach(),
            w_hot=self.w_hot.detach(),
            w_cold=self.w_cold.detach(),
            s_cold=self.s_cold.detach(),
            m_cold=self.m_cold.detach(),
            cnt=self.cnt.detach(),
            trk_ema=self.trk_ema.detach(),
            trk_prev_zm=self.trk_prev_zm.detach(),
            w_hot_p=self.w_hot_p.detach() if self.w_hot_p is not None else None,
            w_cold_p=self.w_cold_p.detach() if self.w_cold_p is not None else None,
            s_cold_p=self.s_cold_p.detach() if self.s_cold_p is not None else None,
            m_cold_p=self.m_cold_p.detach() if self.m_cold_p is not None else None,
            cnt_p=self.cnt_p.detach() if self.cnt_p is not None else None,
            stk_ema=self.stk_ema.detach() if self.stk_ema is not None else None,
            stk_ring=self.stk_ring.detach() if self.stk_ring is not None else None,
            stk_cnt=self.stk_cnt.detach() if self.stk_cnt is not None else None,
            stk_prog=self.stk_prog.detach() if self.stk_prog is not None else None,
            map_state=self.map_state.detach() if self.map_state is not None else None,
        )

    def clone(self) -> 'CorticalLoopState':
        """[Query] Return an independent deep copy of every state tensor."""
        return CorticalLoopState(**{f.name: (getattr(self, f.name).clone()
                                            if getattr(self, f.name) is not None else None)
                                   for f in fields(self)})

    def copy_from_(self, other: 'CorticalLoopState') -> None:
        """[Command] In-place copy into static GPU buffers (used at the end of CUDA Graph replay)."""
        self.l1_cache.copy_(other.l1_cache)
        self.l1_valid.copy_(other.l1_valid)
        self.k_cache.copy_(other.k_cache)
        self.v_cache.copy_(other.v_cache)
        self.ep_id_cache.copy_(other.ep_id_cache)
        self.step_counter.copy_(other.step_counter)
        self.ep_counter.copy_(other.ep_counter)
        self.w_hot.copy_(other.w_hot)
        self.w_cold.copy_(other.w_cold)
        self.s_cold.copy_(other.s_cold)
        self.m_cold.copy_(other.m_cold)
        self.cnt.copy_(other.cnt)
        self.trk_ema.copy_(other.trk_ema)
        self.trk_prev_zm.copy_(other.trk_prev_zm)
        if self.w_hot_p is not None and other.w_hot_p is not None:
            self.w_hot_p.copy_(other.w_hot_p)
            self.w_cold_p.copy_(other.w_cold_p)
            self.s_cold_p.copy_(other.s_cold_p)
            self.m_cold_p.copy_(other.m_cold_p)
            self.cnt_p.copy_(other.cnt_p)
        if self.stk_ema is not None and other.stk_ema is not None:
            self.stk_ema.copy_(other.stk_ema)
            self.stk_ring.copy_(other.stk_ring)
            self.stk_cnt.copy_(other.stk_cnt)
            self.stk_prog.copy_(other.stk_prog)
        if self.map_state is not None and other.map_state is not None:
            self.map_state.copy_(other.map_state)

    def max_abs_diff(self, other: 'CorticalLoopState') -> float:
        """[Query] Maximum absolute difference across all tensors in the state."""
        diffs = [
            float((self.l1_cache.float() - other.l1_cache.float()).abs().max()),
            float((self.l1_valid - other.l1_valid).abs().max()),
            float((self.k_cache.float() - other.k_cache.float()).abs().max()),
            float((self.v_cache.float() - other.v_cache.float()).abs().max()),
            float((self.ep_id_cache - other.ep_id_cache).abs().max()),
            float((self.step_counter - other.step_counter).abs().max()),
            float((self.ep_counter - other.ep_counter).abs().max()),
            float((self.w_hot.float() - other.w_hot.float()).abs().max()),
            float((self.w_cold.float() - other.w_cold.float()).abs().max()),
            float((self.s_cold.float() - other.s_cold.float()).abs().max()),
            float((self.m_cold.float() - other.m_cold.float()).abs().max()),
            float((self.cnt - other.cnt).abs().max()),
            float((self.trk_ema.float() - other.trk_ema.float()).abs().max()),
            float((self.trk_prev_zm.float() - other.trk_prev_zm.float()).abs().max()),
        ]
        if self.w_hot_p is not None and other.w_hot_p is not None:
            diffs += [
                float((self.w_hot_p.float() - other.w_hot_p.float()).abs().max()),
                float((self.w_cold_p.float() - other.w_cold_p.float()).abs().max()),
                float((self.s_cold_p.float() - other.s_cold_p.float()).abs().max()),
                float((self.m_cold_p.float() - other.m_cold_p.float()).abs().max()),
                float((self.cnt_p - other.cnt_p).abs().max()),
            ]
        if self.stk_ema is not None and other.stk_ema is not None:
            diffs += [
                float((self.stk_ema.float() - other.stk_ema.float()).abs().max()),
                float((self.stk_ring.float() - other.stk_ring.float()).abs().max()),
                float((self.stk_cnt.float() - other.stk_cnt.float()).abs().max()),
                float((self.stk_prog.float() - other.stk_prog.float()).abs().max()),
            ]
        if self.map_state is not None and other.map_state is not None:
            diffs.append(float((self.map_state.float() - other.map_state.float()).abs().max()))
        return max(diffs)


class GNResBlock(nn.Module):
    """Residual 3x3 conv block with GroupNorm(8) and SiLU (no BatchNorm, no 1x1 shortcut)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class ImpalaBackbone(nn.Module):
    """IMPALA-GN-SiLU visual trunk producing 30x40 features F_s3 and 6x8 cortical grid Z_0."""

    def __init__(self, in_channels: int = 1, grad_checkpoint: bool = False):
        super().__init__()
        self.in_channels = int(in_channels)
        self.grad_checkpoint = bool(grad_checkpoint)

        self.conv1 = nn.Conv2d(self.in_channels, 32, 3, stride=2, padding=1)
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.res1 = GNResBlock(32)

        self.conv2 = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(3, stride=2, padding=1)
        self.res2 = GNResBlock(64)

        self.conv3 = nn.Conv2d(64, 96, 3, stride=1, padding=1)
        self.res3 = GNResBlock(96)

        # Fixed pools avoid nondeterministic Adaptive*Pool2d CUDA backward kernels.
        self.grid_max = nn.MaxPool2d(5, stride=5)
        self.grid_avg = nn.AvgPool2d(5, stride=5)
        self.grid_conv = nn.Conv2d(194, 96, 1)
        self.grid_norm = nn.GroupNorm(8, 96)

        ys = torch.linspace(-1.0, 1.0, 6).view(1, 1, 6, 1).expand(1, 1, 6, 8)
        xs = torch.linspace(-1.0, 1.0, 8).view(1, 1, 1, 8).expand(1, 1, 6, 8)
        self.register_buffer('coord_xy', torch.cat([xs, ys], dim=1), persistent=True)

    def _forward_stages(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.res1(self.pool1(self.conv1(x)))
        h = self.res2(self.pool2(self.conv2(h)))
        f_s3 = self.res3(self.conv3(h))
        p_grid = torch.cat([self.grid_max(f_s3), self.grid_avg(f_s3)], dim=1)
        coords = self.coord_xy.to(device=p_grid.device, dtype=p_grid.dtype).expand(p_grid.shape[0], -1, -1, -1)
        z0 = F.silu(self.grid_norm(self.grid_conv(torch.cat([p_grid, coords], dim=1))))
        return f_s3, z0

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[Query] frames (N, C>=1, 240, 320) -> F_s3 (N, 96, 30, 40), Z_0 (N, 96, 6, 8)."""
        x = frames[:, -self.in_channels:] if frames.shape[1] > self.in_channels else frames
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
        if self.training and self.grad_checkpoint:
            return checkpoint(self._forward_stages, x, use_reentrant=False)
        return self._forward_stages(x)


class SpatialL1(nn.Module):
    """FIFO-3 2D motion contrast on 6x8 grid with reset-aware lag clamping."""

    def __init__(self, in_ch: int = 96, mid_ch: int = L1_CHANNELS, out_ch: int = 32):
        super().__init__()
        self.mid_ch, self.out_ch = mid_ch, out_ch
        self.proj = nn.Conv2d(in_ch, mid_ch, 1)
        self.norm_f = nn.GroupNorm(4, mid_ch)
        self.delta_conv = nn.Conv2d(2 * mid_ch, out_ch, 1)
        self.norm_m = nn.GroupNorm(8, out_ch)

    def forward(
        self,
        z0: torch.Tensor,
        life_reset: torch.Tensor,
        cache0: torch.Tensor,
        valid0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """[Query] z0 (B, T, 96, 6, 8) -> M_0 (B, T, 32, 6, 8), F_seq, new_cache, new_valid."""
        B, T = z0.shape[:2]
        dev = z0.device
        f_seq = F.silu(self.norm_f(self.proj(z0.reshape(B * T, *z0.shape[2:])))).view(B, T, self.mid_ch, 6, 8)
        all_f = torch.cat([cache0.to(f_seq.dtype), f_seq], dim=1)

        base = (L1_CACHE_LEN - valid0.clamp(0, L1_CACHE_LEN)).to(torch.long)
        step_idx = torch.arange(L1_CACHE_LEN, L1_CACHE_LEN + T, device=dev, dtype=torch.long)[None, :]
        marks = torch.where(life_reset, step_idx, torch.zeros_like(step_idx))
        last_reset = torch.cummax(torch.cat([base[:, None], marks], dim=1), dim=1).values[:, 1:]

        idx1 = torch.maximum(step_idx - 1, last_reset)
        idx3 = torch.maximum(step_idx - 3, last_reset)
        f1 = all_f.gather(1, idx1[..., None, None, None].expand(B, T, self.mid_ch, 6, 8))
        f3 = all_f.gather(1, idx3[..., None, None, None].expand(B, T, self.mid_ch, 6, 8))

        delta = torch.cat([f_seq - f1, f_seq - f3], dim=2)
        m0 = F.silu(self.norm_m(self.delta_conv(delta.reshape(B * T, 2 * self.mid_ch, 6, 8)))).view(
            B, T, self.out_ch, 6, 8
        )
        new_cache = all_f[:, -L1_CACHE_LEN:].detach().contiguous()
        new_valid = (L1_CACHE_LEN + T - last_reset[:, -1]).clamp(0, L1_CACHE_LEN)
        return m0, f_seq, new_cache, new_valid


class AimStrip(nn.Module):
    """Fixed-pool horizontal aim strip over Stage 3 features (30x40 -> 3x20)."""

    def __init__(self, in_ch: int = 96, out_ch: int = 8, pool_kernel: tuple[int, int] = (10, 2), lora_r: int = 0):
        super().__init__()
        self.pool = nn.MaxPool2d(pool_kernel, stride=pool_kernel)
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.norm = nn.GroupNorm(4, out_ch)
        self.out_dim = out_ch * (30 // pool_kernel[0]) * (40 // pool_kernel[1])
        self.lora_r = int(lora_r)
        if self.lora_r > 0:
            # LoRA on the 1x1 aim conv; B is zero so the start equals the base checkpoint.
            self.lora_A = nn.Parameter(torch.empty(self.lora_r, in_ch))
            self.lora_B = nn.Parameter(torch.zeros(out_ch, self.lora_r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, f_s3: torch.Tensor) -> torch.Tensor:
        """[Query] f_s3 (BT, 96, 30, 40) -> flattened aim strip (BT, out_dim)."""
        x = self.pool(f_s3)
        y = self.conv(x)
        if self.lora_r > 0:
            y = y + torch.einsum('brhw,or->bohw', torch.einsum('bchw,rc->brhw', x, self.lora_A), self.lora_B)
        return F.silu(self.norm(y)).flatten(1)


class GatedCausalSWA(nn.Module):
    """Single-layer 6Q/6KV causal sliding-window attention (W=16) with QK-Norm, fp64 RoPE, G1, zero W_O."""

    def __init__(self, d_model: int = SWA_DIM, n_heads: int = SWA_HEADS, window: int = SWA_WINDOW,
                 rope_theta: float = 100.0, lora_r: int = 0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = int(window)
        self.prefix_len = self.window - 1
        self.rope_theta = float(rope_theta)

        self.norm_in = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.lora_r = int(lora_r)
        if self.lora_r > 0:
            # LoRA on q/v projections; B zero-init keeps the base policy exact at start.
            self.w_q_lora_A = nn.Parameter(torch.empty(self.lora_r, d_model))
            self.w_q_lora_B = nn.Parameter(torch.zeros(d_model, self.lora_r))
            self.w_v_lora_A = nn.Parameter(torch.empty(self.lora_r, d_model))
            self.w_v_lora_B = nn.Parameter(torch.zeros(d_model, self.lora_r))
            nn.init.kaiming_uniform_(self.w_q_lora_A, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w_v_lora_A, a=math.sqrt(5))
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.w_g = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.w_g.bias)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.w_o.weight)

    def _apply_rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        dev = x.device
        half = self.head_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=dev, dtype=torch.float64) / self.head_dim))
        angles = pos.to(torch.float64).unsqueeze(-1) * inv_freq
        cos = torch.cos(angles).to(torch.float32).unsqueeze(2)
        sin = torch.sin(angles).to(torch.float32).unsqueeze(2)
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)

    def forward(
        self,
        e_s1: torch.Tensor,
        life_reset: torch.Tensor,
        k_cache0: torch.Tensor,
        v_cache0: torch.Tensor,
        ep_cache0: torch.Tensor,
        step_counter0: torch.Tensor,
        ep_counter0: torch.Tensor,
        key_dropout: float = 0.0,
        collect_diag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """[Query] Graph-safe forward when collect_diag=False; returns optional SWA weights/gates for X-Ray."""
        B, T, _ = e_s1.shape
        dev = e_s1.device

        x_hat = self.norm_in(e_s1)
        q_lin = self.w_q(x_hat)
        v_lin = self.w_v(x_hat)
        if self.lora_r > 0:
            q_lin = q_lin + torch.einsum('btk,dk->btd', torch.einsum('btd,rd->btr', x_hat, self.w_q_lora_A), self.w_q_lora_B)
            v_lin = v_lin + torch.einsum('btk,dk->btd', torch.einsum('btd,rd->btr', x_hat, self.w_v_lora_A), self.w_v_lora_B)
        q = self.q_norm(q_lin.view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(self.w_k(x_hat).view(B, T, self.n_heads, self.head_dim))
        v = v_lin.view(B, T, self.n_heads, self.head_dim)

        t_idx = torch.arange(T, device=dev, dtype=torch.long)[None, :]
        base_reset = -step_counter0.to(torch.long)
        sentinel = base_reset[:, None] - (T + 1)
        marks = torch.where(life_reset, t_idx, sentinel)
        last_reset_t = torch.cummax(torch.cat([base_reset[:, None], marks], dim=1), dim=1).values[:, 1:]
        pos = t_idx - last_reset_t

        q_rot = self._apply_rope(q, pos)
        k_rot = self._apply_rope(k, pos)

        ep_chunk = ep_counter0.to(torch.long)[:, None] + life_reset.to(torch.long).cumsum(dim=1)
        ep_all = torch.cat([ep_cache0.to(torch.long), ep_chunk], dim=1)
        k_all = torch.cat([k_cache0.to(k_rot.dtype), k_rot], dim=1)
        v_all = torch.cat([v_cache0.to(v.dtype), v], dim=1)

        mask = build_swa_mask(ep_all, window=self.window, prefix_len=self.prefix_len)
        if self.training and key_dropout > 0.0:
            L = self.prefix_len + T
            u = torch.arange(self.prefix_len, L, device=dev)[:, None]
            j = torch.arange(L, device=dev)[None, :]
            diag = (u == j).unsqueeze(0)
            keep_keys = torch.rand(B, T, L, device=dev) >= float(key_dropout)
            mask = mask & (keep_keys | diag)

        qh, kh, vh = q_rot.transpose(1, 2), k_all.transpose(1, 2), v_all.transpose(1, 2)
        attn = deterministic_sdpa(qh, kh, vh, mask)
        attn_flat = attn.transpose(1, 2).reshape(B, T, self.d_model)
        g = torch.sigmoid(self.w_g(x_hat))
        o = self.w_o(g * attn_flat)
        h_s1 = e_s1 + o

        swa_attn = None
        if collect_diag:
            # Extract last-step (B, 6, 16) attention window weights purely in diagnostic eager mode.
            scores = torch.matmul(qh[:, :, -1:].float(), kh.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~mask[:, None, -1:], float('-inf'))
            swa_attn = torch.softmax(scores, dim=-1)[:, :, 0, -self.window:].detach()

        new_k = k_all[:, -self.prefix_len:].detach().contiguous()
        new_v = v_all[:, -self.prefix_len:].detach().contiguous()
        new_ep = ep_all[:, -self.prefix_len:].detach().contiguous()
        new_step = pos[:, -1] + 1
        new_ep_counter = ep_chunk[:, -1]
        return h_s1, o, new_k, new_v, new_ep, new_step, new_ep_counter, swa_attn, (g.detach() if collect_diag else None)


class DualSpatialMemory(nn.Module):
    """System 2 hot (64x64 per-tick) and cold (128x128 chunked C=8) fast-weight memories.

    Strictly graph-safe: all resets (life_reset vs is_new_match) and chunk triggers use torch.where.
    Targets v_hot/v_cold are frozen orthogonal projections of the isolated descriptor u_t.
    """

    def __init__(self, d_hot: int = D_HOT, d_cold: int = D_COLD, chunk: int = COLD_CHUNK,
                 eta_cold_max: float = 0.15):
        super().__init__()
        self.d_hot, self.d_cold, self.chunk = int(d_hot), int(d_cold), int(chunk)
        self.eta_cold_max = float(eta_cold_max)
        self.register_buffer('chunk_size', torch.tensor(float(chunk)), persistent=True)

        # Isolated descriptor u_t from [Z_0.detach(), M_0.detach()] bypassing Z_0 adapter.
        self.desc_conv = nn.Conv2d(128, 16, 1)
        self.desc_pool = nn.AvgPool2d((3, 2), stride=(3, 2))
        self.act_emb = nn.Linear(N_LOGITS, 32, bias=False)
        self.d_desc = 128 + 32

        self.W0_hot = nn.Parameter(0.02 * torch.randn(1, d_hot, d_hot))
        self.W0_cold = nn.Parameter(0.02 * torch.randn(1, d_cold, d_cold))

        self.proj_k_hot = nn.Linear(self.d_desc, d_hot)
        self.proj_k_cold = nn.Linear(self.d_desc, d_cold)
        self.proj_v_hot = nn.Linear(self.d_desc, d_hot, bias=False)
        self.proj_v_cold = nn.Linear(self.d_desc, d_cold, bias=False)
        for layer in (self.proj_v_hot, self.proj_v_cold):
            nn.init.orthogonal_(layer.weight)
            for p in layer.parameters():
                p.requires_grad_(False)

        self.gate_alpha_hot = nn.Linear(self.d_desc, 1)   # [0.95, 0.985]
        self.gate_eta_hot = nn.Linear(self.d_desc, 1)     # (0, 0.5]
        self.gate_alpha_cold = nn.Linear(self.d_desc, 1)  # per-chunk [0.960, 0.996]
        self.gate_eta_cold = nn.Linear(self.d_desc, 1)    # (0, eta_cold_max]
        self.gate_beta_cold = nn.Linear(self.d_desc, 1)   # [0.5, 0.9]
        for g in (self.gate_alpha_hot, self.gate_eta_hot, self.gate_alpha_cold, self.gate_eta_cold, self.gate_beta_cold):
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        nn.init.constant_(self.gate_eta_hot.bias, 0.4)
        nn.init.constant_(self.gate_eta_cold.bias, -1.4)

    def descriptor(self, z0_det: torch.Tensor, m0_det: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        """[Query] Build isolated descriptor u_t (B, T, 160) from detached Z_0/M_0 and prev action."""
        B, T = z0_det.shape[:2]
        zm = torch.cat([z0_det.reshape(B * T, 96, 6, 8), m0_det.reshape(B * T, 32, 6, 8)], dim=1)
        u_quad = self.desc_pool(self.desc_conv(zm)).flatten(1).view(B, T, 128)
        return torch.cat([u_quad, self.act_emb(a_prev.to(u_quad.dtype))], dim=-1)

    def forward_seq(
        self,
        u_t: torch.Tensor,
        life_reset: torch.Tensor,
        is_new_match: torch.Tensor,
        w_hot0: torch.Tensor,
        w_cold0: torch.Tensor,
        s_cold0: torch.Tensor,
        m_cold0: torch.Tensor,
        cnt0: torch.Tensor,
        freeze_hot: bool = False,
        freeze_cold: bool = False,
        collect_diag: bool = False,
    ):
        """[Query] Strict read->error->update over (B, T); graph-safe when collect_diag=False."""
        B, T, _ = u_t.shape
        dev = u_t.device
        u_f = u_t.float()

        k_hot = F.normalize(self.proj_k_hot(u_f), dim=-1, eps=1e-6)
        k_cold = F.normalize(self.proj_k_cold(u_f), dim=-1, eps=1e-6)
        # Frozen orthogonal value projections stay detached so TTT never collapses descriptors.
        u_det = u_f.detach()
        v_hot = F.normalize(self.proj_v_hot(u_det).detach(), dim=-1, eps=1e-6)
        v_cold = F.normalize(self.proj_v_cold(u_det).detach(), dim=-1, eps=1e-6)

        alpha_hot_all = 0.95 + 0.035 * torch.sigmoid(self.gate_alpha_hot(u_f))
        eta_hot_all = 0.5 * torch.sigmoid(self.gate_eta_hot(u_f))
        alpha_cold_all = 0.960 + 0.036 * torch.sigmoid(self.gate_alpha_cold(u_f))
        eta_cold_all = self.eta_cold_max * torch.sigmoid(self.gate_eta_cold(u_f))
        beta_cold_all = 0.5 + 0.4 * torch.sigmoid(self.gate_beta_cold(u_f))

        w_hot = w_hot0.float()
        w_cold = w_cold0.float()
        s_cold = s_cold0.float()
        m_cold = m_cold0.float()
        cnt = cnt0.to(torch.long)

        w0_hot = self.W0_hot.float().expand(B, -1, -1)
        w0_cold = self.W0_cold.float().expand(B, -1, -1)

        # Hoist loop-invariant masks, zeros, and base decay matrices out of the sequential loop.
        valid_mask = ~life_reset
        valid_f = valid_mask.float()
        valid_sum = valid_f.sum()
        lr_b = life_reset.view(B, T, 1, 1)
        nm_b = is_new_match.view(B, T, 1, 1)
        v_b = valid_mask.view(B, T, 1, 1)
        v_f = valid_f.view(B, T, 1, 1)
        base_hot = (1.0 - alpha_hot_all.view(B, T, 1, 1)) * w0_hot.unsqueeze(1)
        base_cold = (1.0 - alpha_cold_all.view(B, T, 1, 1)) * w0_cold.unsqueeze(1)
        zeros_sc = torch.zeros_like(s_cold)
        zeros_mc = torch.zeros_like(m_cold)
        zeros_cnt = torch.zeros_like(cnt)

        ws_hot, ws_cold, preds_hot, preds_cold, errs_hot, errs_cold = [], [], [], [], [], []
        cold_updates = torch.zeros((), device=dev)

        for t in range(T):
            lr_bt = lr_b[:, t]
            nm_bt = nm_b[:, t]
            valid_bt = v_b[:, t]
            valid_ft = v_f[:, t]
            valid_t = valid_mask[:, t]

            # Lifecycle resets before read: W_cold persists through respawn, resets only on new match.
            w_hot = torch.where(lr_bt, w0_hot, w_hot)
            w_cold = torch.where(nm_bt, w0_cold, w_cold)
            s_cold = torch.where(lr_bt, zeros_sc, s_cold)
            m_cold = torch.where(lr_bt, zeros_mc, m_cold)
            cnt = torch.where(life_reset[:, t], zeros_cnt, cnt)

            if freeze_hot:
                w_hot = w0_hot
            if freeze_cold:
                w_cold = w0_cold

            ws_hot.append(w_hot)
            ws_cold.append(w_cold)

            kh_t = k_hot[:, t]
            kc_t = k_cold[:, t]
            pred_hot = torch.bmm(w_hot, kh_t.unsqueeze(-1)).squeeze(-1)
            pred_cold = torch.bmm(w_cold, kc_t.unsqueeze(-1)).squeeze(-1)
            preds_hot.append(pred_hot)
            preds_cold.append(pred_cold)

            e_hot = (v_hot[:, t] - pred_hot).clamp(-1.0, 1.0)
            e_cold = (v_cold[:, t] - pred_cold).clamp(-1.0, 1.0)
            errs_hot.append(e_hot * valid_f[:, t].unsqueeze(-1))
            errs_cold.append(e_cold * valid_f[:, t].unsqueeze(-1))

            if not freeze_hot:
                ah = alpha_hot_all[:, t].view(B, 1, 1)
                eh = eta_hot_all[:, t].view(B, 1, 1)
                upd_h = ah * w_hot + base_hot[:, t] + eh * torch.bmm(e_hot.unsqueeze(-1), kh_t.unsqueeze(1))
                w_hot = torch.where(valid_bt, upd_h, w_hot)

            if not freeze_cold:
                ec = eta_cold_all[:, t].view(B, 1, 1)
                m_cold = m_cold + valid_ft * ec * torch.bmm(e_cold.unsqueeze(-1), kc_t.unsqueeze(1))
                cnt = cnt + valid_t.long()
                fire = cnt >= self.chunk
                fire_b = fire.view(B, 1, 1)
                g_chunk = m_cold / float(self.chunk)
                bc = beta_cold_all[:, t].view(B, 1, 1)
                s_new = bc * s_cold + (1.0 - bc) * g_chunk
                ac_chunk = alpha_cold_all[:, t].view(B, 1, 1)
                w_new = ac_chunk * w_cold + base_cold[:, t] + s_new
                w_cold = torch.where(fire_b, w_new, w_cold)
                s_cold = torch.where(fire_b, s_new, s_cold)
                m_cold = torch.where(fire_b, zeros_mc, m_cold)
                cnt = torch.where(fire, zeros_cnt, cnt)
                if collect_diag:
                    cold_updates = cold_updates + fire.float().sum()

        # Vectorized Huber losses over (B, T) outside the recurrent loop.
        pred_hot_seq = torch.stack(preds_hot, dim=1)
        pred_cold_seq = torch.stack(preds_cold, dim=1)
        loss_hot = (F.huber_loss(pred_hot_seq, v_hot, delta=1.0, reduction='none').mean(dim=-1) * valid_f).sum()
        loss_cold = (F.huber_loss(pred_cold_seq, v_cold, delta=1.0, reduction='none').mean(dim=-1) * valid_f).sum()
        ttt_loss = 0.5 * (loss_hot + loss_cold) / valid_sum.clamp_min(1.0)
        diag = None
        if collect_diag:
            diag = {
                'ttt_loss': float(ttt_loss.detach()),
                'ttt_hot': float((loss_hot / valid_sum.clamp_min(1.0)).detach()),
                'ttt_cold': float((loss_cold / valid_sum.clamp_min(1.0)).detach()),
                'alpha_hot': float(alpha_hot_all[:, -1].mean().detach()),
                'eta_hot': float(eta_hot_all[:, -1].mean().detach()),
                'alpha_cold': float(alpha_cold_all[:, -1].mean().detach()),
                'eta_cold': float(eta_cold_all[:, -1].mean().detach()),
                'beta_cold': float(beta_cold_all[:, -1].mean().detach()),
                'w_hot_norm': float(w_hot.flatten(1).norm(dim=-1).mean().detach()),
                'w_cold_norm': float(w_cold.flatten(1).norm(dim=-1).mean().detach()),
                's_cold_norm': float(s_cold.flatten(1).norm(dim=-1).mean().detach()),
                'cold_updates': float(cold_updates.detach()),
            }
        return (
            torch.stack(ws_hot, dim=1),
            torch.stack(ws_cold, dim=1),
            torch.stack(errs_hot, dim=1),
            torch.stack(errs_cold, dim=1),
            ttt_loss,
            (w_hot.detach(), w_cold.detach(), s_cold.detach(), m_cold.detach(), cnt.detach()),
            diag,
        )


class BidirectionalCorticalLoop(nn.Module):
    """Iterative top-down FiLM + competitive slot cross-attention + per-slot active memory recall."""

    def __init__(self, n_slots: int = N_SLOTS, d: int = D_LOOP, d_hot: int = D_HOT, d_cold: int = D_COLD,
                 n_heads: int = LOOP_HEADS, ffn_dim: int = LOOP_FFN_DIM, num_loops: int = 4,
                 contractive_mode: str = 'none', fuse: bool = False):
        super().__init__()
        if contractive_mode not in ('none', 'ms_ccl', 'ms_ccl_lite', 'edc', 'delib'):
            raise ValueError(f'unknown contractive_mode: {contractive_mode!r}')
        self.n_slots, self.d, self.d_hot, self.d_cold = n_slots, d, d_hot, d_cold
        self.n_heads, self.head_dim, self.num_loops = n_heads, d // n_heads, int(num_loops)
        self.contractive_mode = contractive_mode
        self.rms_rescale = False  # opt-in Stage 3.4 contractive rescale; default off (closed after v3 live NO-GO)
        self._last_step_norms: torch.Tensor | None = None
        self._last_g_mean_ts: torch.Tensor | None = None
        self._last_pooled_all: torch.Tensor | None = None
        self._last_p_slots: torch.Tensor | None = None
        self._last_slot_scores: torch.Tensor | None = None
        self._last_slot_stuck: torch.Tensor | None = None

        # Slot initialization: [AvgPool(Z_0_det)=96, e_hot=64, e_cold=128] = 288 -> 128 + orthogonal E_slot.
        self.w_init = nn.Linear(96 + d_hot + d_cold, d)
        self.e_slot = nn.Parameter(torch.empty(1, n_slots, d))
        nn.init.orthogonal_(self.e_slot[0], gain=0.25)

        # Step A: Spatial competitive FiLM + tied 2D ResBlock on 6x8 canvas.
        self.film_norm = RMSNorm(d)
        self.film_proj = nn.Linear(d, 192)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)
        self.canvas_norm = nn.GroupNorm(8, 96)
        self.canvas_res = GNResBlock(96)
        self.alpha_z = nn.Parameter(torch.full((96,), 0.25))

        # Step B: Competitive slot cross-attention (8 -> 48, 4 heads, d_h=32).
        self.tok_norm_z = nn.GroupNorm(8, 96)
        self.tok_conv = nn.Conv2d(130, d, 1)
        self.vis_q_norm_in = RMSNorm(d)
        self.vis_q = nn.Linear(d, d, bias=False)
        self.vis_k = nn.Linear(d, d, bias=False)
        self.vis_v = nn.Linear(d, d, bias=False)
        self.vis_q_norm = RMSNorm(self.head_dim)
        self.vis_k_norm = RMSNorm(self.head_dim)
        self.vis_o = nn.Linear(d, d, bias=False)

        # Step C: Per-slot active memory recall.
        self.mem_norm = RMSNorm(d)
        self.mem_q_hot = nn.Linear(d, d_hot, bias=False)
        self.mem_q_cold = nn.Linear(d, d_cold, bias=False)
        self.mem_proj = nn.Linear(d_hot + d_cold, d)

        # Step D: Pre-Norm residual blocks with separate LayerScale (init 0.25) and SwiGLU(384).
        self.alpha_vis = nn.Parameter(torch.full((d,), 0.25))
        self.alpha_mem = nn.Parameter(torch.full((d,), 0.25))
        self.alpha_2 = nn.Parameter(torch.full((d,), 0.25))
        self.alpha_3 = nn.Parameter(torch.full((d,), 0.25))

        self.sa_norm = RMSNorm(d)
        self.sa_q = nn.Linear(d, d, bias=False)
        self.sa_k = nn.Linear(d, d, bias=False)
        self.sa_v = nn.Linear(d, d, bias=False)
        self.sa_q_norm = RMSNorm(self.head_dim)
        self.sa_k_norm = RMSNorm(self.head_dim)
        self.sa_o = nn.Linear(d, d, bias=False)

        self.ffn_norm = RMSNorm(d)
        self.ffn_w_gate = nn.Linear(d, ffn_dim, bias=False)
        self.ffn_w_up = nn.Linear(d, ffn_dim, bias=False)
        self.ffn_w_down = nn.Linear(ffn_dim, d, bias=False)

        # TRILOOP branches + H3 late fusion (owner notation: State-heads + H1 + H2 -> H3 -> Loop;
        # owner independence ruling 2026-12-12: layers must not poison each other — each branch
        # computes its readout from its OWN tokens (+ shared memory READ queries only), H3 fuses
        # the branch CONCLUSIONS, never mixed tokens/carry.)
        self.fuse = bool(fuse)
        if self.fuse:
            self.prox_init_proj = nn.Linear(d, 96)
            self.vision_readout = nn.Linear(d, d, bias=False)
            self.prox_readout = nn.Linear(d, d, bias=False)
            self.fuse_state_proj = nn.Linear(2 * (d_hot + d_cold) + 1, d)  # +1 stuck-counter feat
            self.register_buffer('stk_eps', torch.tensor(0.70))  # calibrated windowed prox-delta (saved in ckpt)
            self.h3_in = nn.Linear(3 * d, d)
            self.h3_out = nn.Linear(d, d)
            nn.init.zeros_(self.h3_out.weight)
            nn.init.zeros_(self.h3_out.bias)

        # Readout: 1-query AttnPool over 8 slots -> RMSNorm -> readout_proj (bias=False).
        self.pool_q = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.out_norm = RMSNorm(d)
        self.readout_proj = nn.Linear(d, d, bias=False)

        # MS-CCL (opt-in): per-channel Z anchor a_c=exp(-softplus(u_c)) in (0,1), log-spaced a in [0.65,0.95];
        # scale-free pool temperature tau (matches v1 pool scale at K=4, RMS(x)~0.78). Lite stops here.
        if self.contractive_mode in ('ms_ccl', 'ms_ccl_lite'):
            a_init = torch.linspace(0.65, 0.95, 96)
            self.z_anchor_u = nn.Parameter(torch.log(1.0 / a_init - 1.0))
            self.pool_tau = nn.Parameter(torch.tensor(0.78))
        # EDC (opt-in): scale-free pool + STATIC per-slot increment damping eps_s/K (buffer constants,
        # log-spaced 0.35..1.0 then mean-normalized; no input-dependent gate, no Z anchor, no new RNG draws).
        if self.contractive_mode == 'edc':
            self.pool_tau = nn.Parameter(torch.tensor(0.78))
            eps_raw = torch.exp(torch.linspace(math.log(0.35), math.log(1.0), n_slots))
            self.register_buffer('slot_eps', eps_raw / eps_raw.mean())
        # DSL (opt-in): per-slot candidate scoring head; selection replaces AttnPool averaging.
        # Zero-init weight so selection starts uniform (=mean of per-slot readouts).
        if self.contractive_mode == 'delib':
            self.score_head = nn.Linear(d, 1, bias=True)
            nn.init.zeros_(self.score_head.weight)
            nn.init.zeros_(self.score_head.bias)
            # Phase B grounding: per-slot stuck logit (supervised BCE to pos_stuck in Stage 3);
            # score_stuck_mix (init 0) lets training dial its influence on selection scores.
            self.stuck_head = nn.Linear(d, 1, bias=True)
            nn.init.zeros_(self.stuck_head.weight)
            nn.init.zeros_(self.stuck_head.bias)
            self.score_stuck_mix = nn.Parameter(torch.tensor(0.0))
        # MS-CCL full: per-slot convex gate g=exp(-lambda_s * softplus(Wd RMSNorm(x)+b));
        # Wd=0 soft start with per-slot bias set so g_init=0.70 for every slot given log-spaced lambda_s.
        if self.contractive_mode == 'ms_ccl':
            lam_init = torch.exp(torch.linspace(math.log(0.5), math.log(2.0), n_slots))
            self.gate_log_lambda = nn.Parameter(torch.log(lam_init))
            # Per-slot scalar delta: Linear(d,1) read per slot + per-slot bias compensating lambda_s.
            self.gate_proj = nn.Linear(d, 1, bias=False)
            nn.init.zeros_(self.gate_proj.weight)
            delta_init = -math.log(0.70) / lam_init
            self.gate_bias = nn.Parameter(torch.log(torch.exp(delta_init) - 1.0))

    def _slot_self_attn(self, x: torch.Tensor) -> torch.Tensor:
        BT, N, D = x.shape
        xn = self.sa_norm(x)
        q = self.sa_q_norm(self.sa_q(xn).view(BT, N, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.sa_k_norm(self.sa_k(xn).view(BT, N, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.sa_v(xn).view(BT, N, self.n_heads, self.head_dim).transpose(1, 2)
        mask = torch.ones(BT, self.n_heads, N, N, dtype=torch.bool, device=x.device)
        out = deterministic_sdpa(q, k, v, mask).transpose(1, 2).reshape(BT, N, D)
        return self.sa_o(out)

    def _fuse_attn(self, tokens: torch.Tensor) -> torch.Tensor:
        raise RuntimeError('token-level fusion removed (owner independence ruling); use _forward_branches')

    def _iter_once(self, x, z, z0_adapt, logits_prev, tokens, mem_seqs, coef, do_film, m0_in, coords):
        """One loop iteration (none contractive mode): FiLM (optional) -> slot cross-attention
        -> memory recall (summed over mem_seqs) -> residuals -> optional write coefficient."""
        BT, dev = x.shape[0], x.device
        if do_film:
            if logits_prev is None or logits_prev.numel() != BT * self.n_slots * 48:
                s_map = torch.full((BT, self.n_slots, 6, 8), 1.0 / self.n_slots, device=dev, dtype=x.dtype)
            else:
                s_map = 0.98 * torch.softmax(logits_prev.view(BT, self.n_slots, 6, 8), dim=1) + 0.02 / self.n_slots
            gb = self.film_proj(self.film_norm(x))
            gamma, beta = gb.chunk(2, dim=-1)
            gamma_hw = torch.einsum('bnhw,bnc->bchw', s_map, gamma)
            beta_hw = torch.einsum('bnhw,bnc->bchw', s_map, beta)
            z_tilde = (1.0 + torch.tanh(gamma_hw)) * self.canvas_norm(z) + beta_hw
            z_next = z + self.alpha_z.view(1, 96, 1, 1) * self.canvas_res(z_tilde + 0.5 * z0_adapt)
        else:
            z_next = z
        q_vis = self.vis_q_norm(self.vis_q(self.vis_q_norm_in(x)).view(BT, self.n_slots, self.n_heads, self.head_dim))
        k_vis = self.vis_k_norm(self.vis_k(tokens).view(BT, tokens.shape[1], self.n_heads, self.head_dim))
        v_vis = self.vis_v(tokens).view(BT, tokens.shape[1], self.n_heads, self.head_dim)
        logits_k = torch.einsum('bnhd,bmhd->bnm', q_vis, k_vis) / math.sqrt(float(self.d))
        attn_slots = torch.softmax(logits_k, dim=1)
        attn_mix = 0.98 * attn_slots + 0.02 / float(self.n_slots)
        weights = attn_mix / attn_mix.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        x_vis = self.vis_o(torch.einsum('bnm,bmhd->bnhd', weights, v_vis).reshape(BT, self.n_slots, self.d))
        xm = self.mem_norm(x)
        q_h = F.normalize(self.mem_q_hot(xm), dim=-1, eps=1e-6)
        q_c = F.normalize(self.mem_q_cold(xm), dim=-1, eps=1e-6)
        r_h = r_c = 0.0
        for w_hot_all, w_cold_all in mem_seqs:
            r_h = r_h + torch.bmm(q_h, w_hot_all.to(x.dtype).transpose(1, 2))
            r_c = r_c + torch.bmm(q_c, w_cold_all.to(x.dtype).transpose(1, 2))
        x_mem = self.mem_proj(torch.cat([r_h, r_c], dim=-1))
        x_1 = x + self.alpha_vis.view(1, 1, -1) * x_vis + self.alpha_mem.view(1, 1, -1) * x_mem
        x_2 = x_1 + self.alpha_2.view(1, 1, -1) * self._slot_self_attn(x_1)
        x_next = x_2 + self.alpha_3.view(1, 1, -1) * self._swiglu(x_2)
        if coef is not None:
            x_next = x + coef.to(x_next.dtype) * (x_next - x)
        return x_next, z_next, logits_k

    def _pool(self, x):
        ps = torch.einsum('qd,bnd->bqn', self.pool_q[0], x) / math.sqrt(float(self.d))
        return torch.bmm(torch.softmax(ps, dim=-1), x).squeeze(1)

    def _forward_branches(self, z0_adapt, z0_det, m0_det, coord_xy, mem_v, mem_p, prox_tokens,
                          pass_coefs=None, branch_off=None, third_off=False, stk_feat=None):
        """TRILOOP branch path (owner independence ruling): vision branch (1 iter, FiLM +
        vision tokens, memory V) and proximity branch (1 iter, prox tokens only, NO FiLM,
        memory P, no vision-derived init) compute INDEPENDENT readouts; H3 fuses branch
        conclusions + state heads; a third shared pass (System-2 smoothing) runs over the
        fused init attending both token sets. mem_* = (e_hot, e_cold, w_hot_all, w_cold_all)."""
        self._last_pooled_all = None
        BT, dev = z0_adapt.shape[0], z0_adapt.device
        coords = coord_xy.to(device=dev, dtype=z0_adapt.dtype).expand(BT, -1, -1, -1)
        m0_in = m0_det.to(z0_adapt.dtype)
        slot_emb = self.e_slot.to(z0_adapt.dtype)
        coefs = [None, None, None] if pass_coefs is None else [pass_coefs[i] for i in range(3)]

        def vision_tokens(z_next):
            return self.tok_conv(torch.cat([self.tok_norm_z(z_next), m0_in, coords], dim=1)).flatten(2).transpose(1, 2)

        eh_v, ec_v, wh_v, wc_v = mem_v
        eh_p, ec_p, wh_p, wc_p = mem_p
        # vision branch (1 iteration)
        init_v = torch.cat([z0_det.mean(dim=(-2, -1)).to(z0_adapt.dtype),
                            eh_v.to(z0_adapt.dtype), ec_v.to(z0_adapt.dtype)], dim=-1)
        x_v = self.w_init(init_v).unsqueeze(1) + slot_emb
        # FiLM step for vision branch (none-mode, uniform map on first iter)
        s_map = torch.full((BT, self.n_slots, 6, 8), 1.0 / self.n_slots, device=dev, dtype=z0_adapt.dtype)
        gb = self.film_proj(self.film_norm(x_v))
        gamma, beta = gb.chunk(2, dim=-1)
        z_tilde = (1.0 + torch.tanh(torch.einsum('bnhw,bnc->bchw', s_map, gamma))) * \
            self.canvas_norm(z0_adapt) + torch.einsum('bnhw,bnc->bchw', s_map, beta)
        z_v = z0_adapt + self.alpha_z.view(1, 96, 1, 1) * self.canvas_res(z_tilde + 0.5 * z0_adapt)
        x_v, _, lg_v = self._iter_once(x_v, z_v, z0_adapt, None, vision_tokens(z_v),
                                       [(wh_v, wc_v)], coefs[0], False, m0_in, coords)
        rv = self.vision_readout(self.out_norm(self._pool(x_v)))
        # proximity branch (1 iteration, no FiLM, prox tokens only, own memory/init)
        init_p = torch.cat([self.prox_init_proj(prox_tokens.mean(1).to(z0_adapt.dtype)),
                            eh_p.to(z0_adapt.dtype), ec_p.to(z0_adapt.dtype)], dim=-1)
        x_p = self.w_init(init_p).unsqueeze(1) + slot_emb
        x_p, _, _ = self._iter_once(x_p, z0_adapt, z0_adapt, None, prox_tokens.to(z0_adapt.dtype),
                                    [(wh_p, wc_p)], coefs[1], False, m0_in, coords)
        rp = self.prox_readout(self.out_norm(self._pool(x_p)))
        _kv = torch.ones(BT, dtype=torch.bool, device=rv.device)
        _kp = torch.ones(BT, dtype=torch.bool, device=rv.device)
        if branch_off == 'vision':
            rv = torch.zeros_like(rv); _kv[:] = False
        elif branch_off == 'prox':
            rp = torch.zeros_like(rp); _kp[:] = False
        elif self.training and getattr(self, '_branch_drop_p', 0.0) > 0:
            # Branch dropout (Stage A fix, per-row): H3 must not over-trust either readout.
            _r = torch.rand(BT, device=rv.device)
            _kv = _r >= self._branch_drop_p / 2
            _kp = (_r < self._branch_drop_p / 2) | (_r >= self._branch_drop_p)
            rv = rv * _kv.float().view(-1, 1)
            rp = rp * _kp.float().view(-1, 1)
        self._last_branch_mask = (_kv, _kp)
        _sf = (torch.zeros(BT, 1, device=dev, dtype=z0_adapt.dtype) if stk_feat is None
               else stk_feat.to(z0_adapt.dtype))
        rs = self.fuse_state_proj(torch.cat([eh_v.to(z0_adapt.dtype), ec_v.to(z0_adapt.dtype),
                                             eh_p.to(z0_adapt.dtype), ec_p.to(z0_adapt.dtype), _sf], dim=-1))
        fused0 = (rv + rp + rs) / 3.0 + self.h3_out(F.silu(self.h3_in(torch.cat([rv, rp, rs], dim=-1))))
        if third_off:
            self._last_triloop_readouts = torch.stack([rv, rp, fused0], dim=1)
            return fused0, None
        # third pass (System-2 smoothing over fused init; both token sets, both memories)
        x_t = fused0.unsqueeze(1) + slot_emb
        s_map = torch.full((BT, self.n_slots, 6, 8), 1.0 / self.n_slots, device=dev, dtype=z0_adapt.dtype)
        gb = self.film_proj(self.film_norm(x_t))
        gamma, beta = gb.chunk(2, dim=-1)
        z_tilde = (1.0 + torch.tanh(torch.einsum('bnhw,bnc->bchw', s_map, gamma))) * \
            self.canvas_norm(z0_adapt) + torch.einsum('bnhw,bnc->bchw', s_map, beta)
        z_t = z0_adapt + self.alpha_z.view(1, 96, 1, 1) * self.canvas_res(z_tilde + 0.5 * z0_adapt)
        toks_t = torch.cat([vision_tokens(z_t), prox_tokens.to(z0_adapt.dtype)], dim=1)
        x_t, _, _ = self._iter_once(x_t, z_t, z0_adapt, None, toks_t,
                                    [(wh_v, wc_v), (wh_p, wc_p)], coefs[2], False, m0_in, coords)
        p_pre = self.readout_proj(self.out_norm(self._pool(x_t)))
        self._last_triloop_readouts = torch.stack([rv, rp, p_pre], dim=1)
        return p_pre, None

    def _swiglu(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.ffn_norm(x)
        return self.ffn_w_down(F.silu(self.ffn_w_gate(xn)) * self.ffn_w_up(xn))

    def forward(
        self,
        z0_adapt: torch.Tensor,
        z0_det: torch.Tensor,
        m0_det: torch.Tensor,
        coord_xy: torch.Tensor,
        e_hot: torch.Tensor,
        e_cold: torch.Tensor,
        w_hot_all: torch.Tensor,
        w_cold_all: torch.Tensor,
        num_loops: int | None = None,
        freeze_topdown: bool = False,
        shuffle_slots: bool = False,
        recall_once: bool = False,
        collect_diag: bool = False,
        z_anchor_pull: bool = True,
        x0_reinject: float = 0.0,
        retract_target_rms: float | None = None,
        collect_readouts: bool = False,
        prox_tokens: torch.Tensor | None = None,
        pass_coefs: torch.Tensor | None = None,
        prox_all_passes: bool = False,
    ) -> tuple[torch.Tensor, dict | None]:
        """[Query] Run K loop iterations -> p_pre (BT, 128) and optional X-Ray trace dict.
        TRILOOP (prox_tokens given): K=3 heterogeneous passes — pass1 vision tokens,
        pass2 proximity tokens, pass3 both; pass_coefs scale increments (fusion anti-explosion)."""
        BT = z0_adapt.shape[0]
        dev = z0_adapt.device
        K = 3 if prox_tokens is not None else (self.num_loops if num_loops is None else int(num_loops))

        z_pool = z0_det.mean(dim=(-2, -1))
        init_in = torch.cat([z_pool, e_hot.to(z_pool.dtype), e_cold.to(z_pool.dtype)], dim=-1)
        slot_emb = self.e_slot.to(z0_adapt.dtype)
        if shuffle_slots:
            perm = torch.randperm(self.n_slots, device=dev)
            slot_emb = slot_emb[:, perm, :]
        x = self.w_init(init_in).unsqueeze(1) + slot_emb
        x0_anchor = x
        z = z0_adapt

        coords = coord_xy.to(device=dev, dtype=z0_adapt.dtype).expand(BT, -1, -1, -1)
        m0_in = m0_det.to(z0_adapt.dtype)
        w_hot_bt = w_hot_all.to(z0_adapt.dtype)
        w_cold_bt = w_cold_all.to(z0_adapt.dtype)

        logits_prev = None
        cached_mem = None
        last_s = None
        # Trajectory/gate bookkeeping only in training or diag mode: never inside T=1 CUDA Graph capture/replay.
        track_step = bool(collect_diag or self.training)
        step_norm_list: list[torch.Tensor] | None = [] if track_step else None
        pooled_list: list[torch.Tensor] | None = [] if collect_readouts else None
        g_sum = None
        g_count = 0
        trace = {'dx': [], 'dz': [], 'slot_logits': [], 'slot_attn': [], 'x_norms': [], 'z_norms': []} if collect_diag else None

        for k_it in range(K):
            # Step A: Spatial competitive FiLM (uniform 1/8 on k=1).
            if freeze_topdown:
                z_next = z0_adapt
                s_map = torch.full((BT, self.n_slots, 6, 8), 1.0 / self.n_slots, device=dev, dtype=z0_adapt.dtype)
            else:
                if logits_prev is None or logits_prev.numel() != BT * self.n_slots * 48:
                    # TRILOOP guard: non-vision token counts (e.g. 16 prox) cannot drive
                    # the 6x8 FiLM map -> uniform (also protects any future K>3 prox path).
                    s_map = torch.full((BT, self.n_slots, 6, 8), 1.0 / self.n_slots, device=dev, dtype=z0_adapt.dtype)
                else:
                    s_raw = torch.softmax(logits_prev.view(BT, self.n_slots, 6, 8), dim=1)
                    s_map = 0.98 * s_raw + 0.02 / float(self.n_slots)
                gb = self.film_proj(self.film_norm(x))
                gamma, beta = gb.chunk(2, dim=-1)
                gamma_hw = torch.einsum('bnhw,bnc->bchw', s_map, gamma)
                beta_hw = torch.einsum('bnhw,bnc->bchw', s_map, beta)
                z_tilde = (1.0 + torch.tanh(gamma_hw)) * self.canvas_norm(z) + beta_hw
                dz_block = self.alpha_z.view(1, 96, 1, 1) * self.canvas_res(z_tilde + 0.5 * z0_adapt)
                if self.contractive_mode == 'edc':
                    z_next = z + dz_block / float(K)
                elif self.contractive_mode in ('ms_ccl', 'ms_ccl_lite'):
                    # Per-channel (spatially uniform) exponential anchor to Z0: preserves 6x8 energy contrast.
                    # z_anchor_pull=False drops the (1-a_c)*Z0 term (Parcae-style carry screen): fresh dz_block
                    # already re-injects 0.5*z0_adapt internally, so equilibrium follows injection, not Z0.
                    a_c = torch.exp(-F.softplus(self.z_anchor_u)).view(1, 96, 1, 1).to(dz_block.dtype)
                    z_next = a_c * z + dz_block if not z_anchor_pull else a_c * z + (1.0 - a_c) * z0_adapt + dz_block
                else:
                    z_next = z + dz_block
            last_s = s_map

            # Step B: Competitive Slot Cross-Attention (8 -> 48).
            tokens = self.tok_conv(torch.cat([self.tok_norm_z(z_next), m0_in, coords], dim=1)).flatten(2).transpose(1, 2)
            if prox_tokens is not None and not self.fuse:
                # Legacy sequential routing (fuse=False only; triloop branches live in
                # _forward_branches, routed from CorticalLoop._encode_s2).
                pt = prox_tokens.to(tokens.dtype)
                if prox_all_passes or k_it == 1:
                    tokens = pt
                elif k_it == 2:
                    tokens = torch.cat([tokens, pt], dim=1)
            q_vis = self.vis_q_norm(self.vis_q(self.vis_q_norm_in(x)).view(BT, self.n_slots, self.n_heads, self.head_dim))
            k_vis = self.vis_k_norm(self.vis_k(tokens).view(BT, tokens.shape[1], self.n_heads, self.head_dim))
            v_vis = self.vis_v(tokens).view(BT, tokens.shape[1], self.n_heads, self.head_dim)

            logits_k = torch.einsum('bnhd,bmhd->bnm', q_vis, k_vis) / math.sqrt(float(self.d))
            attn_slots = torch.softmax(logits_k, dim=1)
            attn_mix = 0.98 * attn_slots + 0.02 / float(self.n_slots)
            weights = attn_mix / attn_mix.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            x_vis = self.vis_o(torch.einsum('bnm,bmhd->bnhd', weights, v_vis).reshape(BT, self.n_slots, self.d))

            # Step C: Per-slot Active Memory Recall.
            if recall_once and cached_mem is not None:
                x_mem = cached_mem
            else:
                xm = self.mem_norm(x)
                q_h = F.normalize(self.mem_q_hot(xm), dim=-1, eps=1e-6)
                q_c = F.normalize(self.mem_q_cold(xm), dim=-1, eps=1e-6)
                r_h = torch.bmm(q_h, w_hot_bt.transpose(1, 2))
                r_c = torch.bmm(q_c, w_cold_bt.transpose(1, 2))
                x_mem = self.mem_proj(torch.cat([r_h, r_c], dim=-1))
                if recall_once:
                    cached_mem = x_mem

            # Step D: Pre-Norm Residual with separate LayerScale and SwiGLU(384).
            x_1 = x + self.alpha_vis.view(1, 1, -1) * x_vis + self.alpha_mem.view(1, 1, -1) * x_mem
            x_2 = x_1 + self.alpha_2.view(1, 1, -1) * self._slot_self_attn(x_1)
            x_next = x_2 + self.alpha_3.view(1, 1, -1) * self._swiglu(x_2)

            # EDC: static per-slot Mann damping of the whole increment (eps_s/K) + dz/K above (Loop-muP-style,
            # runtime-K tied so alpha_* cannot absorb it at a single K). No input-dependent term.
            if self.contractive_mode == 'edc':
                x_next = x + (x_next - x) * (self.slot_eps.view(1, -1, 1) / float(K)).to(x_next.dtype)

            # MS-CCL full gate: convex pull toward the X0-anchored block target U=X0+(x_next-x).
            # g->1 (softplus delta->0) freezes the slot; g<1 bounds ||X|| by the anchored target scale.
            if self.contractive_mode == 'ms_ccl':
                delta_k = F.softplus(self.gate_proj(_rms_no_gain(x)).squeeze(-1) + self.gate_bias)  # (BT, N_SLOTS)
                lam_s = torch.exp(self.gate_log_lambda).view(1, -1).to(delta_k.dtype)
                g_slot = torch.exp(-lam_s * delta_k)                            # (BT, N_SLOTS) in (0,1)
                gf = g_slot.unsqueeze(-1).to(x_next.dtype)
                x_next = gf * x + (1.0 - gf) * (x0_anchor + (x_next - x))
                if track_step:
                    gm = g_slot.float().mean()
                    g_sum = gm if g_sum is None else g_sum + gm
                    g_count += 1
            # TRILOOP static per-pass write coefficients (learned scalars, state-independent).
            if pass_coefs is not None:
                x_next = x + pass_coefs[k_it].to(x_next.dtype) * (x_next - x)
            # Eval-screen flags (python scalars baked at graph capture; defaults are identity):
            # static X0 re-injection (Huginn/FPRM screen) and X-only RMS retraction (nGPT screen).
            if x0_reinject:
                x_next = x_next + float(x0_reinject) * x0_anchor
            if retract_target_rms is not None:
                x_next = _rms_no_gain(x_next) * float(retract_target_rms)
            if track_step:
                assert step_norm_list is not None
                step_norm_list.append((x_next - x).float().flatten(1).norm(dim=-1))

            # Contractive update (Stage 3.4, opt-in via rms_rescale): per-iteration RMS rescale keeps
            # ||X^(k)||/||Z^(k)|| flat across K but degraded live closed-loop play (v2/v3 NO-GO) — default off.
            # MS-CCL modes never combine with the closed RMS path.
            if self.rms_rescale and self.contractive_mode == 'none':
                x_next = x_next * torch.rsqrt(x_next.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x_next.dtype)
                z_next = z_next * torch.rsqrt(z_next.float().pow(2).mean(1, keepdim=True) + 1e-6).to(z_next.dtype)

            if collect_diag:
                trace['dx'].append(float((x_next - x).detach().float().norm(dim=-1).mean()))
                trace['dz'].append(float((z_next - z).detach().float().flatten(1).norm(dim=-1).mean()))
                trace['x_norms'].append(float(x_next.detach().float().norm(dim=-1).mean()))
                trace['z_norms'].append(float(z_next.detach().float().flatten(1).norm(dim=-1).mean()))
                trace['slot_logits'].append(logits_k[-1].detach().float().cpu())
                trace['slot_attn'].append(weights[-1].detach().float().cpu())

            # TRILOOP: proximity-pass logits (16 tokens) cannot drive the 6x8 FiLM map;
            # keep pass-1 vision logits for the pass-3 FiLM step.
            x, z, logits_prev = x_next, z_next, (logits_prev if (prox_tokens is not None and k_it == 1) else logits_k)
            if pooled_list is not None and self.contractive_mode != 'delib':
                if self.contractive_mode != 'none':
                    ps = self.pool_tau * torch.einsum('qd,bnd->bqn', self.pool_q[0], _rms_no_gain(x)) / math.sqrt(float(self.d))
                else:
                    ps = torch.einsum('qd,bnd->bqn', self.pool_q[0], x) / math.sqrt(float(self.d))
                pooled_list.append(torch.bmm(torch.softmax(ps, dim=-1), x).squeeze(1))

        self._last_pooled_all = torch.stack(pooled_list, dim=1) if pooled_list else None
        self._last_p_slots: torch.Tensor | None = None
        self._last_slot_scores: torch.Tensor | None = None
        self._last_slot_stuck: torch.Tensor | None = None

        if track_step and step_norm_list:
            self._last_step_norms = torch.stack(step_norm_list, dim=1)  # (BT, K) Frobenius step norms
            self._last_g_mean_ts = (g_sum / float(g_count)) if g_count else None
        else:
            self._last_step_norms = None
            self._last_g_mean_ts = None
        if collect_diag and trace is not None and g_count:
            trace['g_mean'] = float((g_sum / float(g_count)).detach())

        # AttnPool (1 learned query over 8 slots) -> RMSNorm -> readout_proj (bias=False).
        # MS-CCL/EDC: scale-free scores on RMSNorm(X) with learned tau, decoupled from ||X_K|| / K.
        # DSL/delib: per-slot readouts + learned score head + soft selection (candidates, not averages).
        if self.contractive_mode == 'delib':
            p_slots = self.readout_proj(self.out_norm(x))          # (BT, N_SLOTS, d)
            # Scorer v2: score the PLAN (p_slot), not the raw slot state -- the teacher's
            # per-slot agreement target is a function of the plan, learnable from it directly.
            slot_scores = self.score_head(p_slots).squeeze(-1)     # (BT, N_SLOTS)
            stuck_logits = self.stuck_head(x).squeeze(-1)         # (BT, N_SLOTS) Phase B grounding
            adj_scores = slot_scores - self.score_stuck_mix * stuck_logits
            pool_w = torch.softmax(adj_scores / 0.5, dim=-1).unsqueeze(1)  # (BT,1,N) for diag compat
            pooled = p_slots  # sentinel: p_pre computed below from selection, bypassing shared readout
            p_pre = torch.einsum('bn,bnd->bd', pool_w[:, 0], p_slots)
            if self.training:
                self._last_p_slots = p_slots
                self._last_slot_scores = slot_scores
                self._last_slot_stuck = stuck_logits
        elif pooled_list:
            pooled = pooled_list[-1]
            pool_w = torch.softmax(
                (self.pool_tau * torch.einsum('qd,bnd->bqn', self.pool_q[0], _rms_no_gain(x)) / math.sqrt(float(self.d)))
                if self.contractive_mode != 'none' else
                torch.einsum('qd,bnd->bqn', self.pool_q[0], x) / math.sqrt(float(self.d)), dim=-1)
        else:
            if self.contractive_mode != 'none':
                pool_scores = self.pool_tau * torch.einsum('qd,bnd->bqn', self.pool_q[0], _rms_no_gain(x)) / math.sqrt(float(self.d))
            else:
                pool_scores = torch.einsum('qd,bnd->bqn', self.pool_q[0], x) / math.sqrt(float(self.d))
            pool_w = torch.softmax(pool_scores, dim=-1)  # (BT, 1, 8)
            pooled = torch.bmm(pool_w, x).squeeze(1)     # (BT, 128)
        if self.contractive_mode != 'delib':
            p_pre = self.readout_proj(self.out_norm(pooled))

        if collect_diag:
            # Slot competition metrics: mean share of the 48 spatial cells won by each slot (sums to 1 over N=8).
            p_slot = attn_mix.detach().float().mean(dim=-1)  # (BT, 8)
            pool_p = pool_w[:, 0].detach().float()
            ent = -(pool_p * pool_p.clamp_min(1e-8).log()).sum(dim=-1).mean()
            xn = F.normalize(x.detach().float(), dim=-1, eps=1e-6)
            cos_mat = torch.bmm(xn, xn.transpose(1, 2))
            off_diag = (cos_mat.sum(dim=(1, 2)) - self.n_slots) / float(self.n_slots * (self.n_slots - 1))
            trace['slot_mass_min'] = float(p_slot.mean(dim=0).min())
            trace['slot_mass_mean'] = p_slot.mean(dim=0).cpu().tolist()
            trace['slot_cos_mean'] = float(off_diag.mean())
            trace['attn_entropy'] = float(ent)
            trace['s_map_last'] = last_s[-1].detach().float().cpu()
            trace['pool_weights_last'] = pool_p[-1].cpu()

        # Graph-linked stash for Stage 3 slot-orthogonality loss (same lifecycle as last_ttt_loss);
        # overwritten every forward, consumed by CorticalLoop._encode_s2 right after the call.
        self._last_slots = x
        return p_pre, trace


class CorticalLoop(nn.Module):
    """CorticalLoop full architecture (System 1 + System 2), graph-safe and deterministically fp32."""

    arch = 'corticalloop'
    arch_version = 2

    def __init__(
        self,
        cfg=DM,
        in_channels: int = 1,
        aux: bool = False,
        aux_chunk: bool = True,
        grad_checkpoint: bool = False,
        aim_pool_kernel: tuple[int, int] = (10, 2),
        action_drop_p: float = 0.0,
        swa_key_dropout: float = 0.0,
        num_loops: int = 4,
        contractive_mode: str = 'none',
        tracker_on: bool = False,
        aim_on: bool = False,
        loop_variant: str = 'none',
        stk_mode: str = 'v2_prox',
        spatial_map_on: bool = False,
        spatial_map_n: int = MAP_N,
        spatial_map_hidden: int = 32,
        spatial_map_cell: float = MAP_CELL,
        spatial_map_vin_iters: int = 4,
        lora_r: int = 0,
    ):
        super().__init__()
        self.cfg = cfg
        self.contractive_mode = contractive_mode
        self.lora_r = int(lora_r)
        if loop_variant not in ('none', 'triloop'):
            raise ValueError(f'unknown loop_variant: {loop_variant!r}')
        self.loop_variant = loop_variant
        if stk_mode not in ('v1_zm', 'v2_prox', 'v3_rf2o'):
            raise ValueError(f'unknown stk_mode: {stk_mode!r}')
        self.stk_mode = stk_mode  # explicit stuck-signal mode (GEO-LOOP Phase 0); only v2_prox implemented
        self.spatial_map_on = bool(spatial_map_on)
        self.route_off = False    # ablation: disable R1 route conditioning in decode (Phase 0 paired control)
        self.branch_off = None    # ablation: 'prox' | 'vision' | None (eval-time only)
        self.third_off = False    # ablation: skip third pass, p_pre = fused branch readout
        self.gates_off = True     # §4 ablation verdict: static gates harmful -> off permanently
        self.branch_drop_p = 0.0  # train-time: prob of zeroing one branch readout pre-H3
        self.memory = True
        self.hidden = SWA_DIM
        self.d_hot, self.d_cold, self.d_plan = D_HOT, D_COLD, D_LOOP
        self.aux_on = bool(aux)
        self.spatial_on = False
        self.ego_on = False
        self.aux_chunk_on = bool(aux_chunk)
        self.action_drop_p = float(action_drop_p)
        self.swa_key_dropout = float(swa_key_dropout)
        self.num_loops_eval: int | None = None
        self.random_loops = False
        self.collect_diag = False

        # Ablation flags (used in Stage 2/5 evals and X-Ray).
        self.zero_plan = False
        self.frozen_memory = False
        self.freeze_hot = False
        self.freeze_cold = False
        self.zero_l1 = False
        self.freeze_topdown = False
        self.shuffle_slots = False
        self.recall_once = False
        self.z_anchor_pull = True
        self.x0_reinject = 0.0
        self.retract_target_rms: float | None = None
        self.every_depth = False
        self.zero_aimstrip = False
        self.plan_noise_std = 0.0
        self.s1_logit_drop_p = 0.0
        self.tracker_on = bool(tracker_on)
        self.trk_scale = 1.0
        self.aim_on = bool(aim_on)

        self.last_diag: dict = {}
        self.last_xray: dict = {}
        self.last_ttt_loss: torch.Tensor | None = None
        self.last_plan_pre: torch.Tensor | None = None
        self.last_slots: torch.Tensor | None = None
        self.last_step_norms: torch.Tensor | None = None
        self.last_g_mean: torch.Tensor | None = None
        self.last_p_pre_all: torch.Tensor | None = None  # (B, T, K, D_LOOP) when every_depth, else None
        self.last_p_slots: torch.Tensor | None = None    # (B, T, N_SLOTS, D_LOOP) delib train stash
        self.last_slot_scores: torch.Tensor | None = None  # (B, T, N_SLOTS) delib train stash
        self.last_slot_stuck: torch.Tensor | None = None   # (B, T, N_SLOTS) delib Phase B stuck logits
        self.last_e_hot: torch.Tensor | None = None   # (B, T, D_HOT) memory prediction errors, for DAgger-Mem distill
        self.last_e_cold: torch.Tensor | None = None  # (B, T, D_COLD)

        # System 1
        self.backbone = ImpalaBackbone(in_channels=in_channels, grad_checkpoint=grad_checkpoint)
        self.l1 = SpatialL1(in_ch=96, mid_ch=L1_CHANNELS, out_ch=32)
        self.u_nav_conv = nn.Conv2d(128, 24, 1)
        self.u_nav_norm = nn.GroupNorm(4, 24)
        self.aim_strip = AimStrip(in_ch=96, out_ch=8, pool_kernel=aim_pool_kernel, lora_r=self.lora_r)

        fuse_in = 24 * 6 * 8 + self.aim_strip.out_dim
        self.vis_proj = nn.Sequential(nn.Linear(fuse_in, SWA_DIM), nn.LayerNorm(SWA_DIM), nn.SiLU())
        self.prev_act_proj = nn.Linear(N_LOGITS, SWA_DIM, bias=False)
        self.vec_proj = nn.Linear(VEC_DIM, SWA_DIM, bias=False)
        self.swa = GatedCausalSWA(d_model=SWA_DIM, n_heads=SWA_HEADS, window=SWA_WINDOW, rope_theta=100.0,
                                  lora_r=self.lora_r)

        # System 2: adapter, isolated memory, bidirectional cortical loop, zero-init W_nav.
        self.z_adapt = nn.Conv2d(96, 96, 1)
        self.mem = DualSpatialMemory(d_hot=D_HOT, d_cold=D_COLD, chunk=COLD_CHUNK, eta_cold_max=0.15)
        self.loop = BidirectionalCorticalLoop(
            n_slots=N_SLOTS, d=D_LOOP, d_hot=D_HOT, d_cold=D_COLD,
            n_heads=LOOP_HEADS, ffn_dim=LOOP_FFN_DIM, num_loops=num_loops,
            contractive_mode=contractive_mode, fuse=(loop_variant == 'triloop'),
        )
        self.w_nav = nn.Linear(D_LOOP, D_NAV, bias=False)
        nn.init.zeros_(self.w_nav.weight)

        # TRILOOP (Stage A): proximity tract + tokenization + static per-pass write coefs.
        if self.loop_variant == 'triloop':
            self.mem_p = DualSpatialMemory(d_hot=D_HOT, d_cold=D_COLD, chunk=COLD_CHUNK, eta_cold_max=0.15)
            self.prox_desc = nn.Linear(2 * D_LOOP, 128)  # prox descriptor quad-part (mean+std tokens)
            self.proximity = ProximityEncoder()
            self.prox_in = nn.Linear(4, 64)
            self.prox_out = nn.Linear(64, D_LOOP)
            self.prox_bearing_emb = nn.Parameter(0.02 * torch.randn(1, 16, D_LOOP))
            self.pass_coefs = nn.Parameter(torch.tensor([0.3, 0.6, 1.0]))
            self.register_buffer('prox_log_mean', torch.tensor(PROX_LOG_MEAN))
            self.register_buffer('prox_log_std', torch.tensor(PROX_LOG_STD))
            _off = torch.tensor(bearing_offsets(), dtype=torch.float32) * (3.141592653589793 / 180.0)
            self.register_buffer('prox_cos', torch.cos(_off))
            self.register_buffer('prox_sin', torch.sin(_off))
            # R1 route heads (understanding): geodesic direction (16) + distance class (4)
            # predicted from p_pre; soft embeddings added ONLY to move delta in decode
            # (turn untouched — aim-kill lesson). route_proj zero-init = inert at start.
            self.route_head_dir = nn.Linear(D_LOOP, 16)
            self.route_head_dist = nn.Linear(D_LOOP, 4)
            self.route_emb_dir = nn.Embedding(16, 32)
            self.route_emb_dist = nn.Embedding(4, 16)
            self.route_proj = nn.Linear(48, HEAD_SIZES[0])
            nn.init.zeros_(self.route_proj.weight)
            nn.init.zeros_(self.route_proj.bias)

        if self.spatial_map_on:
            # Explicit ego-map memory + VIN planner (direction 2); injected into p_pre only,
            # so fire/weapon heads remain h_s1-only (Invariant 3).
            self.map_mem = SpatialMapMemory(hidden=spatial_map_hidden, d_loop=D_LOOP,
                                            vin_iters=spatial_map_vin_iters,
                                            map_n=spatial_map_n, cell=spatial_map_cell)
            self.w_map = nn.Linear(D_LOOP, D_LOOP, bias=False)
            nn.init.zeros_(self.w_map.weight)
        self.last_map_logits: torch.Tensor | None = None
        self.last_map_goal: torch.Tensor | None = None
        self.last_map_feat: torch.Tensor | None = None

        # Heads: dependent move -> turn; combat fire/weapon strictly from h_s1 only (Invariant 3).
        self.head_move = nn.Linear(SWA_DIM, HEAD_SIZES[0])
        self.move_embed = nn.Embedding(HEAD_SIZES[0], 32)
        self.head_turn = nn.Linear(SWA_DIM + 32, HEAD_SIZES[1])
        self.head_fire = nn.Linear(SWA_DIM, HEAD_SIZES[2])
        self.head_weapon = nn.Linear(SWA_DIM, HEAD_SIZES[3])

        # Critic head: p_pre.detach() weights zero-initialized until ACP critic pretraining.
        self.value_head = nn.Linear(SWA_DIM + D_LOOP, 1)
        nn.init.zeros_(self.value_head.weight[:, SWA_DIM:])

        # Blocking tracker (always registered; active only when tracker_on): EMA over
        # [p_pre, dz0-mean, prev-action one-hot] -> disp/stuck/bot heads + gated escape residual.
        self.trk_head = nn.Sequential(nn.Linear(TRK_X_DIM + TRK_EMA_DIM, 128), nn.SiLU())
        self.trk_disp = nn.Linear(128, 1)
        self.trk_stuck = nn.Linear(128, 1)
        self.trk_bot = nn.Linear(128, 1)
        self.trk_res = nn.Linear(128, D_NAV)
        nn.init.zeros_(self.trk_res.weight)
        nn.init.zeros_(self.trk_res.bias)
        # Aim-turn residual (always registered; active only when aim_on): Linear(p_pre -> turn logits).
        self.aim_res = nn.Linear(D_LOOP, HEAD_SIZES[1])
        nn.init.zeros_(self.aim_res.weight)
        nn.init.zeros_(self.aim_res.bias)

        if self.aux_on:
            self.aux = nn.Linear(SWA_DIM, sum(AUX_SIZES.values()))
        if self.aux_chunk_on:
            self.aux_chunk = nn.Linear(SWA_DIM, CHUNK_K * D_NAV)

    def prox_tokenize(self, depth: torch.Tensor, conf_logit: torch.Tensor) -> torch.Tensor:
        """Proximity outputs (...,16) -> bearing tokens (...,16,D_LOOP).
        Fixed-constant standardization of log-depth (plan §2.4a); shared per-bearing MLP
        so horizontal flip augmentation stays exact (test-pinned)."""
        lead = depth.shape[:-1]
        d = depth.reshape(-1, 16).float().clamp(1.0, 1024.0)
        c = torch.sigmoid(conf_logit.reshape(-1, 16).float())
        std_log = (torch.log(d) - self.prox_log_mean) / self.prox_log_std
        cos = self.prox_cos.to(d.device).view(1, 16).expand_as(d)
        sin = self.prox_sin.to(d.device).view(1, 16).expand_as(d)
        feats = torch.stack([std_log, c, cos, sin], dim=-1)          # (N,16,4)
        h = self.prox_out(F.silu(self.prox_in(feats)))               # (N,16,D_LOOP)
        return (h + self.prox_bearing_emb.to(h.device)).view(*lead, 16, -1)

    def freeze_system1(self) -> list[str]:
        """[Command] Freeze System 1 modules for Stage 3 System 2 BC."""
        frozen = []
        for name in ('backbone', 'l1', 'u_nav_conv', 'u_nav_norm', 'aim_strip', 'vis_proj',
                     'prev_act_proj', 'vec_proj', 'swa', 'head_move', 'move_embed',
                     'head_turn', 'head_fire', 'head_weapon', 'aux', 'proximity'):
            mod = getattr(self, name, None)
            if mod is not None:
                mod.requires_grad_(False)
                frozen.append(name)
        return frozen

    def init_state(self, batch_size: int, device=None) -> CorticalLoopState:
        """[Query] Fresh per-match state: zero L1/SWA/S_cold/M_cold/cnt, ep_id_cache=-1, W=W0."""
        w_hot0 = self.mem.W0_hot.detach().float().to(device).expand(batch_size, -1, -1).contiguous()
        w_cold0 = self.mem.W0_cold.detach().float().to(device).expand(batch_size, -1, -1).contiguous()
        return CorticalLoopState(
            l1_cache=torch.zeros(batch_size, L1_CACHE_LEN, L1_CHANNELS, 6, 8, device=device, dtype=torch.float32),
            l1_valid=torch.zeros(batch_size, device=device, dtype=torch.long),
            k_cache=torch.zeros(batch_size, SWA_PREFIX, SWA_HEADS, SWA_HEAD_DIM, device=device, dtype=torch.float32),
            v_cache=torch.zeros(batch_size, SWA_PREFIX, SWA_HEADS, SWA_HEAD_DIM, device=device, dtype=torch.float32),
            ep_id_cache=torch.full((batch_size, SWA_PREFIX), -1, device=device, dtype=torch.long),
            step_counter=torch.zeros(batch_size, device=device, dtype=torch.long),
            ep_counter=torch.full((batch_size,), -1, device=device, dtype=torch.long),
            w_hot=w_hot0,
            w_cold=w_cold0,
            s_cold=torch.zeros(batch_size, D_COLD, D_COLD, device=device, dtype=torch.float32),
            m_cold=torch.zeros(batch_size, D_COLD, D_COLD, device=device, dtype=torch.float32),
            cnt=torch.zeros(batch_size, device=device, dtype=torch.long),
            trk_ema=torch.zeros(batch_size, TRK_EMA_DIM, device=device, dtype=torch.float32),
            trk_prev_zm=torch.zeros(batch_size, 48, device=device, dtype=torch.float32),
            w_hot_p=(self.mem_p.W0_hot.detach().float().to(device).expand(batch_size, -1, -1).contiguous()
                     if getattr(self, 'mem_p', None) is not None else None),
            w_cold_p=(self.mem_p.W0_cold.detach().float().to(device).expand(batch_size, -1, -1).contiguous()
                      if getattr(self, 'mem_p', None) is not None else None),
            s_cold_p=(torch.zeros(batch_size, D_COLD, D_COLD, device=device, dtype=torch.float32)
                      if getattr(self, 'mem_p', None) is not None else None),
            m_cold_p=(torch.zeros(batch_size, D_COLD, D_COLD, device=device, dtype=torch.float32)
                      if getattr(self, 'mem_p', None) is not None else None),
            cnt_p=(torch.zeros(batch_size, device=device, dtype=torch.long)
                   if getattr(self, 'mem_p', None) is not None else None),
            stk_ema=torch.zeros(batch_size, 16, device=device, dtype=torch.float32),
            stk_ring=torch.zeros(batch_size, 17, 16, device=device, dtype=torch.float32),
            stk_cnt=torch.zeros(batch_size, device=device, dtype=torch.float32),
            stk_prog=torch.zeros(batch_size, device=device, dtype=torch.float32),
            map_state=(torch.zeros(batch_size, self.map_mem.hidden, self.map_mem.map_n,
                                   self.map_mem.map_n, device=device, dtype=torch.float32)
                       if self.spatial_map_on else None),
        )

    @staticmethod
    def _resolve_resets(
        B: int,
        T: int,
        dev: torch.device,
        ep_counter: torch.Tensor,
        first: torch.Tensor | None,
        respawn: torch.Tensor | None,
        match_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """[Query] Resolve (life_reset, is_new_match) without tensor-data Python branches."""
        f_b = torch.zeros(B, T, dtype=torch.bool, device=dev) if first is None else first.bool().to(dev)
        if match_first is not None:
            mf_b = match_first.bool().to(dev)
            r_b = torch.zeros_like(f_b) if respawn is None else respawn.bool().to(dev)
            life_reset = f_b | r_b | mf_b
            is_new_match = mf_b
        elif respawn is not None:
            # Explicit first + respawn call: first=new match, respawn=death inside match (preserves W_cold).
            r_b = respawn.bool().to(dev)
            is_new_match = f_b
            life_reset = f_b | r_b
        else:
            is_new_match = f_b
            life_reset = f_b
        uninit = (ep_counter < 0).to(dev)
        # Functional OR on column 0: in-place |= would mutate the caller's match_first/first tensor
        # (aliased via .bool().to(dev) when already bool/device), breaking autograd in PPO update
        # where the same mb tensors are reused by the no_grad prior forward before backward.
        life_reset = torch.cat([(life_reset[:, 0] | uninit).unsqueeze(1), life_reset[:, 1:]], dim=1)
        is_new_match = torch.cat([(is_new_match[:, 0] | uninit).unsqueeze(1), is_new_match[:, 1:]], dim=1)
        return life_reset, is_new_match

    def _encode_s1(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        st: CorticalLoopState,
        life_reset: torch.Tensor,
        prev_actions: torch.Tensor | None,
        collect_diag: bool,
    ):
        """[Query] Core System 1 pass returning features and updated S1/SWA/L1 states."""
        B, T = frames.shape[:2]
        dev = frames.device
        f_s3, z0_flat = self.backbone(frames.reshape(B * T, *frames.shape[2:]))
        z0 = z0_flat.view(B, T, 96, 6, 8)
        m0, _, l1_cache_new, l1_valid_new = self.l1(z0.detach(), life_reset, st.l1_cache, st.l1_valid)
        if self.zero_l1:
            m0 = torch.zeros_like(m0)

        zm = torch.cat([z0.reshape(B * T, 96, 6, 8), m0.reshape(B * T, 32, 6, 8)], dim=1)
        u_nav = F.silu(self.u_nav_norm(self.u_nav_conv(zm))).flatten(1)
        aim = self.aim_strip(f_s3)
        if self.zero_aimstrip:
            aim = torch.zeros_like(aim)
        vis = self.vis_proj(torch.cat([u_nav, aim], dim=-1)).view(B, T, SWA_DIM)

        if prev_actions is None:
            a_prev = torch.zeros(B, T, N_LOGITS, device=dev, dtype=vis.dtype)
        else:
            a_prev = actions_to_onehot(prev_actions).to(device=dev, dtype=vis.dtype)
            a_prev = a_prev.masked_fill(life_reset.unsqueeze(-1), 0.0)
            if self.training and self.action_drop_p > 0.0:
                keep = (torch.rand(B, T, 1, device=dev) >= self.action_drop_p).to(vis.dtype)
                a_prev = a_prev * keep

        e_s1 = vis + self.prev_act_proj(a_prev) + self.vec_proj(vec.to(device=dev, dtype=vis.dtype))
        h_s1, o_t, k_new, v_new, ep_cache_new, step_new, ep_cnt_new, swa_attn, swa_g = self.swa(
            e_s1,
            life_reset,
            st.k_cache,
            st.v_cache,
            st.ep_id_cache,
            st.step_counter,
            st.ep_counter,
            key_dropout=self.swa_key_dropout,
            collect_diag=collect_diag,
        )
        return (
            z0, m0, h_s1, e_s1, o_t,
            l1_cache_new, l1_valid_new,
            k_new, v_new, ep_cache_new, step_new, ep_cnt_new,
            swa_attn, swa_g,
        )

    @torch.no_grad()
    def encode_s1(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        state: CorticalLoopState | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, CorticalLoopState]:
        """[Query] Run System 1 only (backbone + L1 + SWA) for offline Stage 3 fp16 feature caching."""
        B, T = frames.shape[:2]
        dev = frames.device
        st = self.init_state(B, device=dev) if state is None else state
        life_reset, _ = self._resolve_resets(B, T, dev, st.ep_counter, first, respawn, None)
        (
            z0, m0, h_s1, _, _,
            l1_cache_new, l1_valid_new,
            k_new, v_new, ep_cache_new, step_new, ep_cnt_new,
            _, _,
        ) = self._encode_s1(frames, vec, st, life_reset, prev_actions, False)
        next_state = CorticalLoopState(
            l1_cache=l1_cache_new,
            l1_valid=l1_valid_new,
            k_cache=k_new,
            v_cache=v_new,
            ep_id_cache=ep_cache_new,
            step_counter=step_new,
            ep_counter=ep_cnt_new,
            w_hot=st.w_hot,
            w_cold=st.w_cold,
            s_cold=st.s_cold,
            m_cold=st.m_cold,
            cnt=st.cnt,
            trk_ema=st.trk_ema,
            trk_prev_zm=st.trk_prev_zm,
        )
        return z0, m0, h_s1, next_state

    def _encode_s2(
        self,
        z0_det: torch.Tensor,
        m0_det: torch.Tensor,
        st: CorticalLoopState,
        life_reset: torch.Tensor,
        is_new_match: torch.Tensor,
        prev_actions: torch.Tensor | None,
        num_loops: int | None,
        diag_on: bool,
        prox_tokens: torch.Tensor | None = None,
        prox_all_passes: bool = False,
        branch_off: str | None = None,
        prox_depth: torch.Tensor | None = None,
        prox_conf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple, dict | None, dict | None]:
        """[Query] Core System 2 pass (strictly detached Z0/M0 in fp32) -> (p_pre, mem_st, mem_diag, loop_trace)."""
        B, T = z0_det.shape[:2]
        dev = z0_det.device
        map_state_new = st.map_state
        self.last_map_logits = self.last_map_goal = self.last_map_feat = None
        if self.spatial_map_on and prox_depth is not None and prox_conf is not None:
            mp = self.map_mem.forward_seq(
                prox_depth.float(), prox_conf.float(), prev_actions, life_reset, state=st.map_state,
            )
            map_state_new = mp['state']
            self.last_map_logits = mp['map_logits']
            self.last_map_goal = mp['goal']
            self.last_map_feat = mp['feat']
        a_prev_mem = (
            torch.zeros(B, T, N_LOGITS, device=dev, dtype=torch.float32)
            if prev_actions is None
            else actions_to_onehot(prev_actions).to(device=dev, dtype=torch.float32).masked_fill(
                life_reset.unsqueeze(-1), 0.0
            )
        )
        u_t = self.mem.descriptor(z0_det, m0_det, a_prev_mem)
        w_hot_all, w_cold_all, e_hot, e_cold, ttt_loss, mem_st, mem_diag = self.mem.forward_seq(
            u_t,
            life_reset,
            is_new_match,
            st.w_hot,
            st.w_cold,
            st.s_cold,
            st.m_cold,
            st.cnt,
            freeze_hot=bool(self.frozen_memory or self.freeze_hot),
            freeze_cold=bool(self.frozen_memory or self.freeze_cold),
            collect_diag=diag_on,
        )
        self.last_ttt_loss = ttt_loss
        self.last_e_hot = e_hot
        self.last_e_cold = e_cold

        BT = B * T
        z0_adapt = self.z_adapt(z0_det.reshape(BT, 96, 6, 8))
        if self.loop_variant == 'triloop' and self.training:
            # Plan §2.5: train-only seeded noise (relative RMS 1e-3), zero at inference.
            # Seed components: (match=ep_counter, layer=z0/prox offset, step=step_counter +
            # per-call train counter so noise varies across epochs). NOTE: .item() host sync
            # makes this path incompatible with CUDA-graph capture (train path only).
            self._noise_step = getattr(self, '_noise_step', 0) + 1
            _seed = (int(st.ep_counter.clamp_min(0).sum().item()) * 1000003
                     + int(st.step_counter.sum().item()) * 101 + self._noise_step * 7919)
            _g = torch.Generator(device=dev).manual_seed(_seed)
            z0_adapt = z0_adapt + torch.randn(z0_adapt.shape, generator=_g, device=dev) * (
                1e-3 * z0_adapt.float().pow(2).mean().sqrt())
            if prox_tokens is not None:
                _gp = torch.Generator(device=dev).manual_seed(_seed + 55555)
                prox_tokens = prox_tokens + torch.randn(prox_tokens.shape, generator=_gp, device=dev) * (
                    1e-3 * prox_tokens.float().pow(2).mean().sqrt())
        _branch_off = branch_off or ('vision' if prox_all_passes else getattr(self, 'branch_off', None))
        _use_branches = self.loop_variant == 'triloop' and prox_tokens is not None
        if _use_branches:
            # Proximity memory stream: OWN descriptor + hot/cold (independence ruling;
            # shared cold read is plan §2.6, but writes/descriptor are per-branch here).
            _pt = prox_tokens.reshape(B, T, 16, -1).float()
            _u_p = torch.cat([self.prox_desc(torch.cat([_pt.mean(2), _pt.std(2)], dim=-1)),
                              self.mem_p.act_emb(a_prev_mem)], dim=-1)
            wh_p, wc_p, eh_p, ec_p, ttt_p, mem_st_p, _ = self.mem_p.forward_seq(
                _u_p, life_reset, is_new_match, st.w_hot_p, st.w_cold_p, st.s_cold_p, st.m_cold_p, st.cnt_p,
                freeze_hot=bool(self.frozen_memory or self.freeze_hot),
                freeze_cold=bool(self.frozen_memory or self.freeze_cold),
                collect_diag=False,
            )
            self.last_ttt_loss = ttt_loss + ttt_p
            if self.stk_mode != 'v2_prox':
                raise NotImplementedError(f'stk_mode={self.stk_mode!r} not implemented; '
                                          'v1_zm removed, v3_rf2o lands with Phase-1 F4-RF2O falsifier')
            # Stuck counter v2 (windowed prox-depth): EMA(alpha .25) of log wall depth
            # per bearing, delta vs 17-step-oldest EMA — walls are static so enemy motion
            # cannot inflate it (v1 z0-mean delta was blinded on MAP23). NOT reset by stay
            # (anti-hacking) — reset only after 3 consecutive progress steps or life_reset.
            _ld = torch.log(prox_depth.float().clamp(1.0, 1024.0)) if prox_depth is not None else None
            if _ld is None:
                raise RuntimeError('triloop branch path requires prox_depth for stuck counter')
            _ema = st.stk_ema.float() if st.stk_ema is not None else torch.zeros(B, 16, device=dev)
            _ring = st.stk_ring.float() if st.stk_ring is not None else torch.zeros(B, 17, 16, device=dev)
            _cnt = st.stk_cnt.float() if st.stk_cnt is not None else torch.zeros(B, device=dev)
            _prog = st.stk_prog.float() if st.stk_prog is not None else torch.zeros(B, device=dev)
            _mv = (prev_actions[..., 0].long() if prev_actions is not None
                   else torch.zeros(B, T, dtype=torch.long, device=dev))
            _eps = self.loop.stk_eps
            _feats = []
            for _t in range(T):
                _rst = life_reset[:, _t]
                _ema_new = torch.where(_rst.unsqueeze(1), _ld[:, _t],
                                       0.25 * _ld[:, _t] + 0.75 * _ema)
                _delta = (_ema_new - _ring[:, 0]).norm(dim=-1)
                _blocked = (_mv[:, _t] != 0) & (_delta < _eps) & ~_rst
                _progress = (_delta >= _eps) & ~_rst
                _prog = torch.where(_progress, _prog + 1.0, torch.zeros_like(_prog))
                _cnt = torch.where(_blocked, _cnt + 1.0,
                                   torch.where(_prog >= 3.0, torch.zeros_like(_cnt), _cnt))
                _cnt = torch.where(_rst, torch.zeros_like(_cnt), _cnt)
                _prog = torch.where(_rst, torch.zeros_like(_prog), _prog)
                _ring = torch.cat([_ring[:, 1:], _ema_new.unsqueeze(1)], dim=1)
                _ring = torch.where(_rst.view(B, 1, 1), _ema_new.unsqueeze(1).expand(-1, 17, -1), _ring)
                _ema = _ema_new
                _feats.append((torch.log1p(_cnt) / 4.159).clamp(0.0, 1.0))
            stk_feat = torch.stack(_feats, dim=1).reshape(BT, 1)
            self.loop._branch_drop_p = float(getattr(self, 'branch_drop_p', 0.0))
            p_pre_flat, loop_trace = self.loop._forward_branches(
                z0_adapt,
                z0_det.reshape(BT, 96, 6, 8),
                m0_det.reshape(BT, 32, 6, 8),
                self.backbone.coord_xy,
                (e_hot.reshape(BT, D_HOT), e_cold.reshape(BT, D_COLD),
                 w_hot_all.reshape(BT, D_HOT, D_HOT), w_cold_all.reshape(BT, D_COLD, D_COLD)),
                (eh_p.reshape(BT, D_HOT), ec_p.reshape(BT, D_COLD),
                 wh_p.reshape(BT, D_HOT, D_HOT), wc_p.reshape(BT, D_COLD, D_COLD)),
                prox_tokens.reshape(BT, 16, -1),
                pass_coefs=(None if getattr(self, 'gates_off', False) else self.pass_coefs),
                branch_off=_branch_off, third_off=bool(getattr(self, 'third_off', False)),
                stk_feat=stk_feat,
            )
            mem_st = tuple(mem_st) + tuple(mem_st_p) + (_ema, _ring, _cnt, _prog)
        k_use = self.num_loops_eval if num_loops is None else num_loops
        if k_use is None and self.random_loops and self.training:
            k_use = int(torch.randint(1, 7, (1,), device=dev).item())
        if not _use_branches:
            p_pre_flat, loop_trace = self.loop(
            z0_adapt,
            z0_det.reshape(BT, 96, 6, 8),
            m0_det.reshape(BT, 32, 6, 8),
            self.backbone.coord_xy,
            e_hot.reshape(BT, D_HOT),
            e_cold.reshape(BT, D_COLD),
            w_hot_all.reshape(BT, D_HOT, D_HOT),
            w_cold_all.reshape(BT, D_COLD, D_COLD),
            num_loops=k_use,
            freeze_topdown=self.freeze_topdown,
            shuffle_slots=self.shuffle_slots,
            recall_once=self.recall_once,
            collect_diag=diag_on,
            z_anchor_pull=self.z_anchor_pull,
            x0_reinject=self.x0_reinject,
            retract_target_rms=self.retract_target_rms,
            collect_readouts=bool(self.every_depth or self.loop_variant == 'triloop'),
            prox_tokens=(prox_tokens.reshape(BT, 16, -1) if prox_tokens is not None else None),
            pass_coefs=(self.pass_coefs if (self.loop_variant == 'triloop'
                                            and prox_tokens is not None) else None),
            prox_all_passes=prox_all_passes,
        )
        loop_last = getattr(self.loop, '_last_slots', None)
        self.last_slots = (
            loop_last.reshape(B, T, self.loop.n_slots, self.loop.d) if loop_last is not None else None
        )
        self.last_step_norms = getattr(self.loop, '_last_step_norms', None)
        self.last_g_mean = getattr(self.loop, '_last_g_mean_ts', None)
        if getattr(self.loop, 'contractive_mode', 'none') == 'delib' and self.training:
            ps = getattr(self.loop, '_last_p_slots', None)
            self.last_p_slots = ps.reshape(B, T, self.loop.n_slots, self.loop.d) if ps is not None else None
            ss = getattr(self.loop, '_last_slot_scores', None)
            self.last_slot_scores = ss.reshape(B, T, self.loop.n_slots) if ss is not None else None
            sk = getattr(self.loop, '_last_slot_stuck', None)
            self.last_slot_stuck = sk.reshape(B, T, self.loop.n_slots) if sk is not None else None
        else:
            self.last_p_slots = None
            self.last_slot_scores = None
            self.last_slot_stuck = None
        pooled_all = getattr(self.loop, '_last_pooled_all', None)
        if _use_branches:
            self.last_p_pre_all = self.loop._last_triloop_readouts.view(B, T, 3, D_LOOP)
        elif pooled_all is not None and (self.every_depth or self.loop_variant == 'triloop'):
            kk = pooled_all.shape[1]
            self.last_p_pre_all = self.loop.readout_proj(
                self.loop.out_norm(pooled_all.reshape(BT, kk, -1).reshape(BT * kk, -1))).view(B, T, kk, -1)
        else:
            self.last_p_pre_all = None
        if self.last_map_feat is not None:
            p_pre_flat = p_pre_flat + self.w_map(self.last_map_feat.float().reshape(BT, D_LOOP))
        if self.plan_noise_std > 0.0:
            p_pre_flat = torch.randn_like(p_pre_flat) * float(self.plan_noise_std)
        p_pre = p_pre_flat.view(B, T, D_LOOP)
        self.last_plan_pre = p_pre
        if len(mem_st) >= 14:
            mem_st = tuple(mem_st) + (map_state_new,)
        return p_pre, mem_st, mem_diag, loop_trace

    def encode_s2_from_cache(
        self,
        z0: torch.Tensor,
        m0: torch.Tensor,
        state: CorticalLoopState | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
        match_first: torch.Tensor | None = None,
        num_loops: int | None = None,
        collect_diag: bool | None = None,
        prox: tuple[torch.Tensor, torch.Tensor] | None = None,
        prox_all_passes: bool = False,
        branch_off: str | None = None,
    ) -> tuple[torch.Tensor, CorticalLoopState, dict | None, torch.Tensor | None, torch.Tensor | None, dict | None]:
        """[Query] Run System 2 only in strict fp32 from cached fp16/fp32 (z0, m0) for Stage 3."""
        B, T = z0.shape[:2]
        dev = z0.device
        diag_on = self.collect_diag if collect_diag is None else bool(collect_diag)
        st = self.init_state(B, device=dev) if state is None else state
        life_reset, is_new_match = self._resolve_resets(
            B, T, dev, st.ep_counter, first, respawn, match_first,
        )
        z0_f = z0.float().detach()
        m0_f = m0.float().detach()
        prox_tokens = self.prox_tokenize(prox[0], prox[1]) if prox is not None else None
        p_pre, mem_st, mem_diag, loop_trace = self._encode_s2(
            z0_f, m0_f, st, life_reset, is_new_match, prev_actions, num_loops, diag_on,
            prox_tokens=prox_tokens, prox_all_passes=prox_all_passes, branch_off=branch_off,
            prox_depth=(prox[0] if prox is not None else None),
            prox_conf=(prox[1] if prox is not None else None),
        )
        trk_dmove, trk_dturn, trk_ema_last, trk_zm_last, trk_aux = self.tracker_delta(
            p_pre, z0_f, prev_actions, st, life_reset,
        )
        # Advance ep_counter without running SWA so later chunks stay initialized (ep_counter >= 0).
        ep_cnt_new = (st.ep_counter.clamp_min(-1) + is_new_match.long().sum(dim=1)).clamp_min(0)
        next_state = CorticalLoopState(
            l1_cache=st.l1_cache,
            l1_valid=st.l1_valid,
            k_cache=st.k_cache,
            v_cache=st.v_cache,
            ep_id_cache=st.ep_id_cache,
            step_counter=st.step_counter + T,
            ep_counter=ep_cnt_new,
            w_hot=mem_st[0],
            w_cold=mem_st[1],
            s_cold=mem_st[2],
            m_cold=mem_st[3],
            cnt=mem_st[4],
            trk_ema=trk_ema_last,
            trk_prev_zm=trk_zm_last,
            w_hot_p=mem_st[5] if len(mem_st) > 5 else st.w_hot_p,
            w_cold_p=mem_st[6] if len(mem_st) > 6 else st.w_cold_p,
            s_cold_p=mem_st[7] if len(mem_st) > 7 else st.s_cold_p,
            m_cold_p=mem_st[8] if len(mem_st) > 8 else st.m_cold_p,
            cnt_p=mem_st[9] if len(mem_st) > 9 else st.cnt_p,
            stk_ema=mem_st[10] if len(mem_st) > 10 else st.stk_ema,
            stk_ring=mem_st[11] if len(mem_st) > 11 else st.stk_ring,
            stk_cnt=mem_st[12] if len(mem_st) > 12 else st.stk_cnt,
            stk_prog=mem_st[13] if len(mem_st) > 13 else st.stk_prog,
            map_state=mem_st[14] if len(mem_st) > 14 else st.map_state,
        )
        s2_diag = None
        if diag_on and loop_trace is not None and mem_diag is not None:
            pre_std, dc_ratio, erank = self._plan_stats(p_pre)
            s2_diag = {
                'plan_pre_std': pre_std,
                'plan_dc_ratio': dc_ratio,
                'erank': erank,
                'slot_mass_min': loop_trace['slot_mass_min'],
                'slot_cos_mean': loop_trace['slot_cos_mean'],
                'attn_entropy': loop_trace['attn_entropy'],
                'x_norms': loop_trace['x_norms'],
                'z_norms': loop_trace['z_norms'],
                **mem_diag,
            }
            if loop_trace.get('g_mean') is not None:
                s2_diag['g_mean'] = loop_trace['g_mean']
        return p_pre, next_state, s2_diag, trk_dmove, trk_dturn, trk_aux

    @staticmethod
    def _plan_stats(p_pre: torch.Tensor) -> tuple[float, float, float]:
        """[Query] Compute (pre_std, dc_ratio, effective_rank) on fp32 p_pre."""
        pp = p_pre.reshape(-1, D_LOOP).float()
        bt = pp.shape[0]
        pre_std = float(pp.std(dim=0, unbiased=False).mean()) if bt > 1 else 0.0
        dc_ratio = float(pp.mean(dim=0).pow(2).sum() / (pp.pow(2).sum(dim=1).mean() + 1e-8))
        erank = 0.0
        if bt > 1:
            xc = pp - pp.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(xc)
            ev = sv ** 2
            ev = ev / ev.sum().clamp_min(1e-12)
            erank = float(torch.exp(-(ev * ev.clamp_min(1e-12).log()).sum()))
        return pre_std, dc_ratio, erank

    def encode_trunk(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        state: CorticalLoopState | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
        match_first: torch.Tensor | None = None,
        num_loops: int | None = None,
        collect_diag: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CorticalLoopState, torch.Tensor, torch.Tensor,
               torch.Tensor | None, torch.Tensor | None, dict | None]:
        """[Query] Run System 1 + System 2 -> (h_s1, p_pre, next_state, z0, m0, trk_dmove, trk_dturn, trk_aux). Graph-safe if collect_diag=False."""
        B, T = frames.shape[:2]
        dev = frames.device
        diag_on = self.collect_diag if collect_diag is None else bool(collect_diag)
        st = self.init_state(B, device=dev) if state is None else state

        life_reset, is_new_match = self._resolve_resets(
            B, T, dev, st.ep_counter, first, respawn, match_first,
        )

        # System 1
        (
            z0, m0, h_s1, e_s1, o_t,
            l1_cache_new, l1_valid_new,
            k_new, v_new, ep_cache_new, step_new, ep_cnt_new,
            swa_attn, swa_g,
        ) = self._encode_s1(frames, vec, st, life_reset, prev_actions, diag_on)

        # System 2 (strictly detached Z_0 and M_0 protect System 1 from TTT/VICReg/loop gradients).
        z0_det = z0.detach()
        m0_det = m0.detach()
        prox_tokens = None
        prox_depth = None
        prox_conf = None
        if self.loop_variant == 'triloop':
            fr_last = frames[:, :, -1].reshape(B * T, 1, frames.shape[-2], frames.shape[-1])
            if fr_last.dtype == torch.uint8:
                fr_last = fr_last.float() / 255.0
            po = self.proximity(fr_last)
            prox_depth = po['depth'].view(B, T, 16)
            prox_conf = po['conf_logit'].view(B, T, 16)
            prox_tokens = self.prox_tokenize(prox_depth, prox_conf)
        p_pre, mem_st, mem_diag, loop_trace = self._encode_s2(
            z0_det, m0_det, st, life_reset, is_new_match, prev_actions, num_loops, diag_on,
            prox_tokens=prox_tokens, prox_depth=prox_depth, prox_conf=prox_conf,
        )
        trk_dmove, trk_dturn, trk_ema_last, trk_zm_last, trk_aux = self.tracker_delta(
            p_pre, z0_det, prev_actions, st, life_reset,
        )

        if diag_on:
            self._collect_step_diagnostics(
                e_s1, o_t, h_s1, m0_det, p_pre, swa_attn, swa_g, mem_diag, loop_trace,
            )

        next_state = CorticalLoopState(
            l1_cache=l1_cache_new,
            l1_valid=l1_valid_new,
            k_cache=k_new,
            v_cache=v_new,
            ep_id_cache=ep_cache_new,
            step_counter=step_new,
            ep_counter=ep_cnt_new,
            w_hot=mem_st[0],
            w_cold=mem_st[1],
            s_cold=mem_st[2],
            m_cold=mem_st[3],
            cnt=mem_st[4],
            trk_ema=trk_ema_last,
            trk_prev_zm=trk_zm_last,
            w_hot_p=mem_st[5] if len(mem_st) > 5 else st.w_hot_p,
            w_cold_p=mem_st[6] if len(mem_st) > 6 else st.w_cold_p,
            s_cold_p=mem_st[7] if len(mem_st) > 7 else st.s_cold_p,
            m_cold_p=mem_st[8] if len(mem_st) > 8 else st.m_cold_p,
            cnt_p=mem_st[9] if len(mem_st) > 9 else st.cnt_p,
            stk_ema=mem_st[10] if len(mem_st) > 10 else st.stk_ema,
            stk_ring=mem_st[11] if len(mem_st) > 11 else st.stk_ring,
            stk_cnt=mem_st[12] if len(mem_st) > 12 else st.stk_cnt,
            stk_prog=mem_st[13] if len(mem_st) > 13 else st.stk_prog,
            map_state=mem_st[14] if len(mem_st) > 14 else st.map_state,
        )
        return h_s1, p_pre, next_state, z0, m0, trk_dmove, trk_dturn, trk_aux

    def _collect_step_diagnostics(
        self, e_s1, o_t, h_s1, m0_det, p_pre, swa_attn, swa_g, mem_diag, loop_trace,
    ) -> None:
        """[Command] Populate CPU X-Ray and scalar diagnostics strictly when collect_diag=True."""
        if loop_trace is None:
            self.last_diag = {}  # TRILOOP branch path: loop trace unavailable (diag degraded)
            return
        with torch.no_grad():
            e_norm = float(e_s1.float().norm(dim=-1).mean().clamp_min(1e-8))
            o_norm = float(o_t.float().norm(dim=-1).mean())
            pre_std, dc_ratio, erank = self._plan_stats(p_pre)
            lg_base = self.decode_logits(h_s1, p_pre=p_pre, zero_plan=True)
            lg_full = self.decode_logits(h_s1, p_pre=p_pre, zero_plan=False)
            flips = ((lg_base[..., :HEAD_SIZES[0]].argmax(-1) != lg_full[..., :HEAD_SIZES[0]].argmax(-1))
                     | (lg_base[..., HEAD_SIZES[0]:D_NAV].argmax(-1) != lg_full[..., HEAD_SIZES[0]:D_NAV].argmax(-1)))
            self.last_diag = {
                'swa_o_norm': o_norm,
                'e_s1_norm': e_norm,
                'swa_o_ratio': o_norm / e_norm,
                'swa_gate_mean': float(swa_g.mean()),
                'l1_motion': float(m0_det.float().abs().mean()),
                'plan_pre_std': pre_std,
                'plan_dc_ratio': dc_ratio,
                'erank': erank,
                'decision_flip_rate': float(flips.float().mean()),
                'slot_mass_min': loop_trace['slot_mass_min'],
                'slot_cos_mean': loop_trace['slot_cos_mean'],
                'attn_entropy': loop_trace['attn_entropy'],
                **mem_diag,
            }
            if loop_trace.get('g_mean') is not None:
                self.last_diag['g_mean'] = loop_trace['g_mean']
            self.last_xray = {
                'swa_attn': swa_attn[-1].cpu(),
                'swa_gate': swa_g[-1, -1].cpu(),
                's_map': loop_trace['s_map_last'],
                'pool_weights': loop_trace['pool_weights_last'],
                'slot_mass': loop_trace['slot_mass_mean'],
                'dx': loop_trace['dx'],
                'dz': loop_trace['dz'],
                'x_norms': loop_trace['x_norms'],
                'z_norms': loop_trace['z_norms'],
                'slot_attn': loop_trace['slot_attn'],
                'slot_logits': loop_trace['slot_logits'],
            }

    def encode_features(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        state: CorticalLoopState | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
        match_first: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, CorticalLoopState, torch.Tensor, torch.Tensor]:
        """[Query] Stage-1-compatible wrapper returning (h_s1, next_state, z0, m0)."""
        h_s1, _, next_state, z0, m0, _dm, _dt, _aux = self.encode_trunk(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
        )
        return h_s1, next_state, z0, m0

    def tracker_features(
        self,
        p_pre: torch.Tensor,
        z0: torch.Tensor,
        prev_actions: torch.Tensor | None,
    ) -> torch.Tensor:
        """[Query] Raw tracker input [B,T,200]: [p_pre, z0 channel-mean(48), prev-action one-hot(24)]."""
        B, T = p_pre.shape[:2]
        zm = z0.float().mean(dim=2).reshape(B, T, 48)
        if prev_actions is None:
            oh = p_pre.new_zeros(B, T, D_NAV)
        elif prev_actions.shape[-1] == D_NAV:
            oh = prev_actions.float()
        else:
            pa = prev_actions.long()
            oh = torch.cat([
                F.one_hot(pa[..., 0].clamp(0, HEAD_SIZES[0] - 1), HEAD_SIZES[0]),
                F.one_hot(pa[..., 1].clamp(0, HEAD_SIZES[1] - 1), HEAD_SIZES[1]),
            ], dim=-1).float()
        return torch.cat([p_pre.float(), zm, oh.to(zm.dtype)], dim=-1)

    def tracker_delta(
        self,
        p_pre: torch.Tensor,
        z0: torch.Tensor,
        prev_actions: torch.Tensor | None,
        state: CorticalLoopState,
        life_reset: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, dict | None]:
        """[Query] EMA scan + heads + gated escape residual.

        Returns (d_move[B,T,9], d_turn[B,T,15], ema_last[B,TRK_EMA_DIM], zm_last[B,48], aux|None);
        all deltas None when tracker_on is False (state fields passed through untouched).
        At life_reset positions: dzm = 0 and every EMA bank resets to the current input.
        """
        if not self.tracker_on:
            return None, None, state.trk_ema, state.trk_prev_zm, None
        x = self.tracker_features(p_pre, z0, prev_actions)
        B, T, _ = x.shape
        dev = x.device
        if life_reset is None:
            life_reset = torch.zeros(B, T, dtype=torch.bool, device=dev)
        ema = state.trk_ema.float().view(B, len(TRK_DECAYS), TRK_X_DIM)
        prev_zm = state.trk_prev_zm.float()
        vs, emas = [], []
        for t in range(T):
            rst = life_reset[:, t].unsqueeze(1)
            zm_t = x[:, t, D_LOOP:D_LOOP + 48]
            dzm = torch.where(rst, torch.zeros_like(zm_t), zm_t - prev_zm)
            v = torch.cat([x[:, t, :D_LOOP], dzm, x[:, t, D_LOOP + 48:]], dim=-1)
            banks = []
            for j, dec in enumerate(TRK_DECAYS):
                upd = dec * ema[:, j] + (1.0 - dec) * v
                banks.append(torch.where(rst, v, upd))
            ema = torch.stack(banks, dim=1)
            prev_zm = zm_t
            vs.append(v)
            emas.append(ema.reshape(B, TRK_EMA_DIM))
        v_seq = torch.stack(vs, dim=1)
        ema_seq = torch.stack(emas, dim=1)
        h = self.trk_head(torch.cat([v_seq, ema_seq], dim=-1))
        disp = self.trk_disp(h)[..., 0]
        stuck = self.trk_stuck(h)[..., 0]
        bot = self.trk_bot(h)[..., 0]
        gate = (torch.sigmoid(stuck) * (1.0 - torch.sigmoid(bot))).detach()
        res = self.trk_res(h) * gate.unsqueeze(-1) * float(self.trk_scale)
        return res[..., :HEAD_SIZES[0]], res[..., HEAD_SIZES[0]:], ema_seq[:, -1], prev_zm, {
            'trk_disp': disp, 'trk_stuck': stuck, 'trk_bot': bot,
        }

    def route_logits(self, p_pre: torch.Tensor):
        """(dir_logits (...,16), dist_logits (...,4)) from p_pre — R1 understanding heads."""
        return self.route_head_dir(p_pre), self.route_head_dist(p_pre)

    def decode_logits(
        self,
        h_s1: torch.Tensor,
        p_pre: torch.Tensor | None = None,
        move_actions: torch.Tensor | None = None,
        zero_plan: bool | None = None,
        trk_dmove: torch.Tensor | None = None,
        trk_dturn: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[Query] Decode (B, T, N_LOGITS); W_nav shifts move/turn only, combat heads ignore p_pre/a_move."""
        zp = self.zero_plan if zero_plan is None else bool(zero_plan)
        lg_move = self.head_move(h_s1)
        if not zp and p_pre is not None:
            delta_nav = self.w_nav(p_pre.to(h_s1.dtype))
            delta_move, delta_turn = delta_nav[..., :HEAD_SIZES[0]], delta_nav[..., HEAD_SIZES[0]:]
        else:
            delta_move = delta_turn = None

        if self.training and self.s1_logit_drop_p > 0.0 and not zp:
            keep = (torch.rand(*lg_move.shape[:-1], 1, device=h_s1.device) >= self.s1_logit_drop_p).to(lg_move.dtype)
            lg_move_base = lg_move * keep
        else:
            lg_move_base = lg_move
            keep = None

        if delta_move is not None:
            lg_move_out = lg_move_base + delta_move
        else:
            lg_move_out = lg_move_base
        # R1 route conditioning (TRILOOP only): soft route embeddings shift MOVE only.
        if (getattr(self, 'loop_variant', 'none') == 'triloop' and not zp and p_pre is not None
                and not getattr(self, 'route_off', False)):
            _pd = torch.softmax(self.route_head_dir(p_pre.to(h_s1.dtype)), dim=-1)
            _pt = torch.softmax(self.route_head_dist(p_pre.to(h_s1.dtype)), dim=-1)
            _emb = torch.cat([_pd @ self.route_emb_dir.weight, _pt @ self.route_emb_dist.weight], dim=-1)
            lg_move_out = lg_move_out + self.route_proj(_emb.to(lg_move_out.dtype))
        if trk_dmove is not None:
            lg_move_out = lg_move_out + trk_dmove.to(lg_move_out.dtype)

        a_move = lg_move_out.argmax(dim=-1) if move_actions is None else move_actions.long()
        lg_turn = self.head_turn(torch.cat([h_s1, self.move_embed(a_move)], dim=-1))
        if keep is not None:
            lg_turn = lg_turn * keep
        if delta_turn is not None:
            lg_turn = lg_turn + delta_turn
        if trk_dturn is not None:
            lg_turn = lg_turn + trk_dturn.to(lg_turn.dtype)
        if self.aim_on and not zp and p_pre is not None:
            lg_turn = lg_turn + self.aim_res(p_pre.to(lg_turn.dtype))

        # Invariant 3: combat heads depend strictly on h_s1.
        lg_fire = self.head_fire(h_s1)
        lg_weapon = self.head_weapon(h_s1)
        return torch.cat([lg_move_out, lg_turn, lg_fire, lg_weapon], dim=-1)

    def decode_all_turn_logits_step(
        self,
        h_s1: torch.Tensor,
        p_pre: torch.Tensor | None = None,
        zero_plan: bool | None = None,
        trk_dmove: torch.Tensor | None = None,
        trk_dturn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """[Query] Graph-safe T=1 inference heads for CPU sampling: returns move, turn_all (B, 9, 15), fire, weapon, value."""
        zp = self.zero_plan if zero_plan is None else bool(zero_plan)
        h = h_s1[:, 0] if h_s1.ndim == 3 else h_s1
        pp = (p_pre[:, 0] if p_pre.ndim == 3 else p_pre) if p_pre is not None else torch.zeros(
            h.shape[0], D_LOOP, device=h.device, dtype=h.dtype
        )
        lg_move = self.head_move(h)
        if not zp and p_pre is not None:
            delta_nav = self.w_nav(pp.to(h.dtype))
            lg_move = lg_move + delta_nav[:, :HEAD_SIZES[0]]
            delta_turn = delta_nav[:, HEAD_SIZES[0]:].unsqueeze(1)
        else:
            delta_turn = None

        B = h.shape[0]
        n_move = HEAD_SIZES[0]
        h_rep = h.unsqueeze(1).expand(B, n_move, SWA_DIM)
        m_emb = self.move_embed.weight.unsqueeze(0).expand(B, -1, -1)
        lg_turn_all = self.head_turn(torch.cat([h_rep, m_emb], dim=-1))
        if delta_turn is not None:
            lg_turn_all = lg_turn_all + delta_turn

        if trk_dmove is not None:
            dm = trk_dmove[:, 0] if trk_dmove.ndim == 3 else trk_dmove
            lg_move = lg_move + dm.to(lg_move.dtype)
        if trk_dturn is not None:
            dt = trk_dturn[:, 0] if trk_dturn.ndim == 3 else trk_dturn
            lg_turn_all = lg_turn_all + dt.to(lg_turn_all.dtype).unsqueeze(1)
        if self.aim_on and not zp and p_pre is not None:
            lg_turn_all = lg_turn_all + self.aim_res(pp.to(h.dtype)).unsqueeze(1)

        lg_fire = self.head_fire(h)
        lg_weapon = self.head_weapon(h)
        val_in = torch.cat([h, (torch.zeros_like(pp) if zp else pp.detach()).to(h.dtype)], dim=-1)
        value = self.value_head(val_in)
        return lg_move, lg_turn_all, lg_fire, lg_weapon, value

    def value(self, h_s1: torch.Tensor, p_pre: torch.Tensor | None = None) -> torch.Tensor:
        """[Query] Critic scalar value from [h_s1, p_pre.detach()]."""
        pp = torch.zeros(*h_s1.shape[:-1], D_LOOP, device=h_s1.device, dtype=h_s1.dtype) if p_pre is None else p_pre.detach().to(h_s1.dtype)
        return self.value_head(torch.cat([h_s1, pp], dim=-1))

    def forward(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        state: CorticalLoopState | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
        match_first: torch.Tensor | None = None,
        move_actions: torch.Tensor | None = None,
        zero_plan: bool | None = None,
        num_loops: int | None = None,
        collect_diag: bool | None = None,
    ) -> tuple[torch.Tensor, CorticalLoopState]:
        """[Query] Step/chunk forward returning (logits, next_state)."""
        h_s1, p_pre, next_state, _, _, trk_dmove, trk_dturn, _aux = self.encode_trunk(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
            num_loops=num_loops, collect_diag=collect_diag,
        )
        logits = self.decode_logits(h_s1, p_pre=p_pre, move_actions=move_actions, zero_plan=zero_plan,
                                     trk_dmove=trk_dmove, trk_dturn=trk_dturn)
        return logits, next_state

    def forward_logits(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        state: CorticalLoopState | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
        match_first: torch.Tensor | None = None,
        move_actions: torch.Tensor | None = None,
        zero_plan: bool | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """[Query] Convenience wrapper returning action logits only."""
        logits, _ = self.forward(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
            move_actions=move_actions, zero_plan=zero_plan, num_loops=num_loops,
        )
        return logits

    def forward_aux(
        self,
        frames: torch.Tensor,
        vec: torch.Tensor,
        state: CorticalLoopState | None = None,
        aux: bool = True,
        fut: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        respawn: torch.Tensor | None = None,
        match_first: torch.Tensor | None = None,
        move_actions: torch.Tensor | None = None,
        zero_plan: bool | None = None,
        num_loops: int | None = None,
        collect_diag: bool | None = None,
    ) -> tuple[torch.Tensor, CorticalLoopState, dict | None]:
        """[Query] Training forward returning action logits, next_state, and auxiliary heads dict."""
        _ = fut
        h_s1, p_pre, next_state, z0, m0, trk_dmove, trk_dturn, trk_aux = self.encode_trunk(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
            num_loops=num_loops, collect_diag=collect_diag,
        )
        logits = self.decode_logits(h_s1, p_pre=p_pre, move_actions=move_actions, zero_plan=zero_plan,
                                     trk_dmove=trk_dmove, trk_dturn=trk_dturn)
        out = {}
        if trk_aux is not None:
            out.update(trk_aux)
        if aux and self.aux_on:
            out.update(zip(AUX_SIZES, torch.split(self.aux(h_s1), list(AUX_SIZES.values()), dim=-1)))
        if aux and self.aux_chunk_on:
            out['aux_chunk'] = self.aux_chunk(h_s1)
        out['p_pre'] = p_pre
        out['z0'] = z0
        out['m0'] = m0
        out['h_s1'] = h_s1
        return logits, next_state, out
