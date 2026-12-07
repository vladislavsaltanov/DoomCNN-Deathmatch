"""CorticalLoop Stage 1 (System 1): IMPALA-GN-SiLU, Spatial L1 FIFO-3, Aim Strip, GatedCausalSWA, dependent move->turn.

System 1 invariants:
- Single current grayscale frame I_t in (B, T, 1, 240, 320); no Adaptive*Pool2d or FlashAttention.
- Explicit reset separation: `life_reset = first | respawn` resets L1 and SWA (per-env pos via cummax, ep_id),
  while `match_first` is accepted and carried through for Stage 2 cold memory without refactoring.
- Combat isolation (Invariant 3): `head_fire` and `head_weapon` depend strictly on h_s1 (never on a_move or p_pre).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from doomagent.dm.actions import HEAD_SIZES, N_LOGITS, VEC_DIM
from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.config import DM
from doomagent.dm.corticalloop_ops import build_swa_mask, deterministic_sdpa
from doomagent.dm.fastloop import RMSNorm, actions_to_onehot

SWA_WINDOW = 16
SWA_PREFIX = SWA_WINDOW - 1
SWA_DIM = 384
SWA_HEADS = 6
SWA_HEAD_DIM = SWA_DIM // SWA_HEADS
L1_CHANNELS = 24
L1_CACHE_LEN = 3
AIM_GRID = (3, 20)
CHUNK_K = 4


@dataclass
class CorticalLoopState:
    """Recurrent per-environment state carried across T=1 steps or T=32 chunks."""

    l1_cache: torch.Tensor     # (B, 3, 24, 6, 8) fp32
    l1_valid: torch.Tensor     # (B,) int64 in [0, 3]
    k_cache: torch.Tensor      # (B, 15, 6, 64) fp32
    v_cache: torch.Tensor      # (B, 15, 6, 64) fp32
    ep_id_cache: torch.Tensor  # (B, 15) int64 (-1 = empty)
    step_counter: torch.Tensor # (B,) int64
    ep_counter: torch.Tensor   # (B,) int64 (-1 = uninitialized)

    def detach(self) -> 'CorticalLoopState':
        """[Query] Return a graph-detached state copy for truncated BPTT across chunks."""
        return CorticalLoopState(
            l1_cache=self.l1_cache.detach(),
            l1_valid=self.l1_valid.detach(),
            k_cache=self.k_cache.detach(),
            v_cache=self.v_cache.detach(),
            ep_id_cache=self.ep_id_cache.detach(),
            step_counter=self.step_counter.detach(),
            ep_counter=self.ep_counter.detach(),
        )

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
        ]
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

        # Fixed-kernel pools avoid CUDA nondeterminism in Adaptive*Pool2d backward kernels.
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
        # Option A: always take the newest single grayscale frame.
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
        all_f = torch.cat([cache0.to(f_seq.dtype), f_seq], dim=1)  # (B, 3 + T, 24, 6, 8)

        # Track the most recent reset index inside all_f without crossing prior lives.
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

    def __init__(self, in_ch: int = 96, out_ch: int = 8, pool_kernel: tuple[int, int] = (10, 2)):
        super().__init__()
        self.pool = nn.MaxPool2d(pool_kernel, stride=pool_kernel)
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.norm = nn.GroupNorm(4, out_ch)
        self.out_dim = out_ch * (30 // pool_kernel[0]) * (40 // pool_kernel[1])

    def forward(self, f_s3: torch.Tensor) -> torch.Tensor:
        """[Query] f_s3 (BT, 96, 30, 40) -> flattened aim strip (BT, out_dim)."""
        return F.silu(self.norm(self.conv(self.pool(f_s3)))).flatten(1)


class GatedCausalSWA(nn.Module):
    """Single-layer 6Q/6KV causal sliding-window attention (W=16) with QK-Norm, fp64 RoPE, G1, zero W_O."""

    def __init__(self, d_model: int = SWA_DIM, n_heads: int = SWA_HEADS, window: int = SWA_WINDOW,
                 rope_theta: float = 100.0):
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
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.w_g = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.w_g.bias)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.w_o.weight)

    def _apply_rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # Compute RoPE angles in fp64 before casting to fp32 to keep long-rollout drift < 1e-5.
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """[Query] e_s1 (B, T, 384) -> (h_s1, o_t, new_k_cache, new_v_cache, new_ep_cache, new_step, new_ep)."""
        B, T, _ = e_s1.shape
        dev = e_s1.device

        x_hat = self.norm_in(e_s1)
        q = self.q_norm(self.w_q(x_hat).view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(self.w_k(x_hat).view(B, T, self.n_heads, self.head_dim))
        v = self.w_v(x_hat).view(B, T, self.n_heads, self.head_dim)

        # Per-env position since last life_reset via cummax (identical between T=1 and T=32).
        t_idx = torch.arange(T, device=dev, dtype=torch.long)[None, :]
        base_reset = -step_counter0.to(torch.long)
        sentinel = base_reset[:, None] - (T + 1)
        marks = torch.where(life_reset, t_idx, sentinel)
        last_reset_t = torch.cummax(torch.cat([base_reset[:, None], marks], dim=1), dim=1).values[:, 1:]
        pos = t_idx - last_reset_t

        q_rot = self._apply_rope(q, pos)
        k_rot = self._apply_rope(k, pos)

        # Episode segment ids in chunk: increment monotonically on every life_reset.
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

        attn = deterministic_sdpa(
            q_rot.transpose(1, 2),
            k_all.transpose(1, 2),
            v_all.transpose(1, 2),
            mask,
        )
        attn_flat = attn.transpose(1, 2).reshape(B, T, self.d_model)
        g = torch.sigmoid(self.w_g(x_hat))
        o = self.w_o(g * attn_flat)
        h_s1 = e_s1 + o

        new_k = k_all[:, -self.prefix_len:].detach().contiguous()
        new_v = v_all[:, -self.prefix_len:].detach().contiguous()
        new_ep = ep_all[:, -self.prefix_len:].detach().contiguous()
        new_step = pos[:, -1] + 1
        new_ep_counter = ep_chunk[:, -1]
        return h_s1, o, new_k, new_v, new_ep, new_step, new_ep_counter


class CorticalLoop(nn.Module):
    """CorticalLoop Stage 1 architecture (System 1 only; System 2 interfaces prepared for Stage 2)."""

    arch = 'corticalloop'
    arch_version = 1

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
    ):
        super().__init__()
        self.cfg = cfg
        self.memory = True
        self.hidden = SWA_DIM
        self.aux_on = bool(aux)
        self.spatial_on = False
        self.ego_on = False
        self.aux_chunk_on = bool(aux_chunk)
        self.action_drop_p = float(action_drop_p)
        self.swa_key_dropout = float(swa_key_dropout)
        self.zero_plan = True
        self.last_diag: dict[str, float] = {}

        self.backbone = ImpalaBackbone(in_channels=in_channels, grad_checkpoint=grad_checkpoint)
        self.l1 = SpatialL1(in_ch=96, mid_ch=L1_CHANNELS, out_ch=32)
        self.u_nav_conv = nn.Conv2d(128, 24, 1)
        self.u_nav_norm = nn.GroupNorm(4, 24)
        self.aim_strip = AimStrip(in_ch=96, out_ch=8, pool_kernel=aim_pool_kernel)

        fuse_in = 24 * 6 * 8 + self.aim_strip.out_dim
        self.vis_proj = nn.Sequential(nn.Linear(fuse_in, SWA_DIM), nn.LayerNorm(SWA_DIM), nn.SiLU())
        self.prev_act_proj = nn.Linear(N_LOGITS, SWA_DIM, bias=False)
        self.vec_proj = nn.Linear(VEC_DIM, SWA_DIM, bias=False)

        self.swa = GatedCausalSWA(d_model=SWA_DIM, n_heads=SWA_HEADS, window=SWA_WINDOW, rope_theta=100.0)

        # Dependent navigation decoder move -> turn; combat heads strictly read h_s1 only (Invariant 3).
        self.head_move = nn.Linear(SWA_DIM, HEAD_SIZES[0])
        self.move_embed = nn.Embedding(HEAD_SIZES[0], 32)
        self.head_turn = nn.Linear(SWA_DIM + 32, HEAD_SIZES[1])
        self.head_fire = nn.Linear(SWA_DIM, HEAD_SIZES[2])
        self.head_weapon = nn.Linear(SWA_DIM, HEAD_SIZES[3])

        if self.aux_on:
            self.aux = nn.Linear(SWA_DIM, sum(AUX_SIZES.values()))
        if self.aux_chunk_on:
            self.aux_chunk = nn.Linear(SWA_DIM, CHUNK_K * (HEAD_SIZES[0] + HEAD_SIZES[1]))

    def init_state(self, batch_size: int, device=None) -> CorticalLoopState:
        """[Query] Fresh per-match state: zero caches, ep_id_cache=-1, step_counter=0, ep_counter=-1."""
        return CorticalLoopState(
            l1_cache=torch.zeros(batch_size, L1_CACHE_LEN, L1_CHANNELS, 6, 8, device=device, dtype=torch.float32),
            l1_valid=torch.zeros(batch_size, device=device, dtype=torch.long),
            k_cache=torch.zeros(batch_size, SWA_PREFIX, SWA_HEADS, SWA_HEAD_DIM, device=device, dtype=torch.float32),
            v_cache=torch.zeros(batch_size, SWA_PREFIX, SWA_HEADS, SWA_HEAD_DIM, device=device, dtype=torch.float32),
            ep_id_cache=torch.full((batch_size, SWA_PREFIX), -1, device=device, dtype=torch.long),
            step_counter=torch.zeros(batch_size, device=device, dtype=torch.long),
            ep_counter=torch.full((batch_size,), -1, device=device, dtype=torch.long),
        )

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
        """[Query] Run System 1 trunk -> (h_s1 (B, T, 384), next_state, z0 (B, T, 96, 6, 8), m0 (B, T, 32, 6, 8))."""
        B, T = frames.shape[:2]
        dev = frames.device
        st = self.init_state(B, device=dev) if state is None else state

        life_reset = torch.zeros(B, T, dtype=torch.bool, device=dev)
        if first is not None:
            life_reset |= first.bool().to(dev)
        if respawn is not None:
            life_reset |= respawn.bool().to(dev)
        # Ensure step 0 after init_state always opens a valid ep_id >= 0 even if first was omitted.
        life_reset[:, 0] |= st.ep_counter < 0
        _ = match_first  # Reserved for Stage 2 W_cold lifecycle; System 1 resets on life_reset.

        f_s3, z0_flat = self.backbone(frames.reshape(B * T, *frames.shape[2:]))
        z0 = z0_flat.view(B, T, 96, 6, 8)
        m0, _, l1_cache_new, l1_valid_new = self.l1(z0.detach(), life_reset, st.l1_cache, st.l1_valid)

        zm = torch.cat([z0.reshape(B * T, 96, 6, 8), m0.reshape(B * T, 32, 6, 8)], dim=1)
        u_nav = F.silu(self.u_nav_norm(self.u_nav_conv(zm))).flatten(1)
        aim = self.aim_strip(f_s3)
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
        h_s1, o_t, k_new, v_new, ep_cache_new, step_new, ep_cnt_new = self.swa(
            e_s1,
            life_reset,
            st.k_cache,
            st.v_cache,
            st.ep_id_cache,
            st.step_counter,
            st.ep_counter,
            key_dropout=self.swa_key_dropout,
        )

        with torch.no_grad():
            e_norm = float(e_s1.float().norm(dim=-1).mean().clamp_min(1e-8))
            o_norm = float(o_t.float().norm(dim=-1).mean())
            self.last_diag = {
                'swa_o_norm': o_norm,
                'e_s1_norm': e_norm,
                'swa_o_ratio': o_norm / e_norm,
                'swa_gate_mean': float(torch.sigmoid(self.swa.w_g(self.swa.norm_in(e_s1))).mean()),
                'l1_motion': float(m0.detach().float().abs().mean()),
            }

        next_state = CorticalLoopState(
            l1_cache=l1_cache_new,
            l1_valid=l1_valid_new,
            k_cache=k_new,
            v_cache=v_new,
            ep_id_cache=ep_cache_new,
            step_counter=step_new,
            ep_counter=ep_cnt_new,
        )
        return h_s1, next_state, z0, m0

    def decode_logits(
        self,
        h_s1: torch.Tensor,
        move_actions: torch.Tensor | None = None,
        zero_plan: bool | None = None,
    ) -> torch.Tensor:
        """[Query] Decode (B, T, N_LOGITS) logits; turn conditions on move_actions (or argmax move)."""
        _ = self.zero_plan if zero_plan is None else zero_plan  # Stage 1 has no System 2 plan residual.
        lg_move = self.head_move(h_s1)
        a_move = lg_move.argmax(dim=-1) if move_actions is None else move_actions.long()
        turn_in = torch.cat([h_s1, self.move_embed(a_move)], dim=-1)
        lg_turn = self.head_turn(turn_in)
        lg_fire = self.head_fire(h_s1)
        lg_weapon = self.head_weapon(h_s1)
        return torch.cat([lg_move, lg_turn, lg_fire, lg_weapon], dim=-1)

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
        zero_plan: bool = True,
    ) -> tuple[torch.Tensor, CorticalLoopState]:
        """[Query] Step/chunk forward returning (logits, next_state)."""
        h_s1, next_state, _, _ = self.encode_features(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
        )
        logits = self.decode_logits(h_s1, move_actions=move_actions, zero_plan=zero_plan)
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
        zero_plan: bool = True,
    ) -> torch.Tensor:
        """[Query] Convenience wrapper returning action logits only."""
        logits, _ = self.forward(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
            move_actions=move_actions, zero_plan=zero_plan,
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
    ) -> tuple[torch.Tensor, CorticalLoopState, dict | None]:
        """[Query] Training forward returning action logits, next_state, and auxiliary heads dict."""
        _ = fut
        h_s1, next_state, _, _ = self.encode_features(
            frames, vec, state=state, prev_actions=prev_actions,
            first=first, respawn=respawn, match_first=match_first,
        )
        logits = self.decode_logits(h_s1, move_actions=move_actions, zero_plan=True)
        out = {}
        if aux and self.aux_on:
            out.update(zip(AUX_SIZES, torch.split(self.aux(h_s1), list(AUX_SIZES.values()), dim=-1)))
        if aux and self.aux_chunk_on:
            out['aux_chunk'] = self.aux_chunk(h_s1)
        return logits, next_state, (out or None)
