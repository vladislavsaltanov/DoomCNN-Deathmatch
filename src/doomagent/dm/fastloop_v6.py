"""FastLoopNet v6: L1 4-frame window, hot/cold dual fast-weight memory, looped dual-memory planner.

System 1 (body/fc/gru/head/aux/ego) keeps v5's names and shapes, so it warm-starts from v5 checkpoints.
System 2:
- L1: a 4-frame ring buffer of detached (B, 512) features. Resets fill all four slots with f_t.
- L2 hot fast weights W_hot (64x64, FP32): every valid tick, resets to W0_hot at every life start.
- L3 cold fast weights W_cold (128x128, FP32): updated in chunks of `chunk` valid steps with Titan momentum,
  resets to W0_cold only at a new match; a respawn drops the partial chunk and the momentum.
- LoopedDualMemoryPlanner: the v5 shared block rolled K times, reading both memories each iteration and
  updating the branch state with fixed log-spaced EMA rates.
The memory keys of step t are built from the previous tick's features and the action executed between them,
exactly like v5's `k_prev = proj_k(z_prev, a_prev)`; the carried frame buffer supplies f_{t-1} at a window start.
"""
import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, N_LOGITS, VEC_DIM
from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.config import DM
from doomagent.dm.fastloop import RMSNorm, actions_to_onehot
from doomagent.dm.model import make_pool
from doomagent.dm.rnn import make_rnn
from doomagent.dm.spatial import EGO_OUT, EGO_VISITED, FUT_IN, FUT_OUT, SPATIAL_SIZES

L1_STACK = 4
SYSTEM1_PREFIXES = ('body.', 'fc.', 'gru.', 'head.', 'aux.', 'ego.')


def _rms_norm_no_gain(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # RMSNorm_loop without a learnable gain: keeps the scale of X fixed across K iterations
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def plan_vicreg_loss(plan_pre: torch.Tensor, gamma: float = 0.75, eps: float = 1e-4):
    """[Query] VICReg variance hinge and DC mean penalty on (N, D) plan_pre before the gate."""
    x = plan_pre.float()
    std = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).mean(), x.mean(dim=0).pow(2).mean()


class TemporalWindowL1(nn.Module):
    """4-frame ring buffer of detached visual features -> a compact motion-aware token."""

    def __init__(self, d_vis: int = 512, d_out: int = 64, stack: int = L1_STACK):
        super().__init__()
        self.d_vis, self.stack = d_vis, stack
        self.proj = nn.Linear(d_vis, d_out)
        self.mix = nn.Linear(stack * d_out, d_out)
        self.out_norm = nn.LayerNorm(d_out)

    def encode_buf(self, buf: torch.Tensor) -> torch.Tensor:
        """[Query] Encode one (B, stack, d_vis) buffer state the same way forward() encodes a step."""
        f = F.layer_norm(buf.float(), (self.d_vis,))
        return F.silu(self.out_norm(self.mix(self.proj(f).flatten(1))))

    def forward(self, feats: torch.Tensor, first: torch.Tensor, buf0: torch.Tensor, zero: bool = False):
        """[Query] feats (B, T, d_vis) detached; first (B, T) life starts; returns l1 (B, T, 64), motion, buffer."""
        B, T, _ = feats.shape
        buf = buf0.float()
        bufs = []
        for t in range(T):
            f = feats[:, t].float()
            if zero:  # ablation: every slot is f_t, the scale stays, the 4-frame dynamics are gone
                buf = f[:, None].expand_as(buf)
            else:
                rolled = torch.cat([buf[:, 1:], f[:, None]], dim=1)
                filled = f[:, None].expand_as(buf)
                buf = torch.where(first[:, t].view(B, 1, 1), filled, rolled)
            bufs.append(buf)
        bufs = torch.stack(bufs, dim=1)  # (B, T, 4, d_vis)
        f_ln = F.layer_norm(bufs, (self.d_vis,))
        l1 = F.silu(self.out_norm(self.mix(self.proj(f_ln).flatten(2))))
        motion = (f_ln[:, :, -1] - f_ln[:, :, -2]).norm(dim=-1, keepdim=True)
        return l1, motion, buf


class DualFastWeightMemory(nn.Module):
    """Hot (every tick, resets at a life start) and cold (chunked, resets only at a match start) memories.

    All updates run in FP32 with autocast disabled. v targets are frozen projections of the detached
    features; ttt_loss can shape W0/proj_k/gates but never the CNN.
    """

    def __init__(self, d_vis: int = 512, d_hot: int = 64, d_cold: int = 128, l1_dim: int = 64,
                 action_dim: int = N_LOGITS, chunk: int = 8, delta_hot: float = 1.0, delta_cold: float = 1.0,
                 eta_cold_max: float = 0.15):
        super().__init__()
        self.d_vis, self.d_hot, self.d_cold, self.chunk = d_vis, d_hot, d_cold, int(chunk)
        self.delta_hot, self.delta_cold = delta_hot, delta_cold
        self.eta_cold_max = float(eta_cold_max)
        self.register_buffer('chunk_size', torch.tensor(float(chunk)), persistent=True)
        # persisted so an old checkpoint keeps the cap it was trained with (v6 before the cold fix used 0.5)
        self.register_buffer('eta_cold_max_buf', torch.tensor(float(eta_cold_max)), persistent=True)
        self.W0_hot = nn.Parameter(0.02 * torch.randn(1, d_hot, d_hot))
        self.W0_cold = nn.Parameter(0.02 * torch.randn(1, d_cold, d_cold))
        self.proj_k_hot = nn.Linear(d_vis + l1_dim + action_dim, d_hot)
        self.proj_k_cold = nn.Linear(d_vis + l1_dim + action_dim, d_cold)
        self.proj_v_hot = nn.Linear(d_vis, d_hot, bias=False)
        self.proj_v_cold = nn.Linear(d_vis, d_cold, bias=False)
        for layer in (self.proj_v_hot, self.proj_v_cold):
            nn.init.orthogonal_(layer.weight)
            for p in layer.parameters():
                p.requires_grad_(False)
        self.gate_alpha_hot = nn.Linear(d_vis + 1, 1)   # 0.85 + 0.11 * sigmoid, start 0.905
        self.gate_eta_hot = nn.Linear(d_vis + 1, 1)     # 0.5 * sigmoid, start 0.30
        self.gate_alpha_cold = nn.Linear(d_vis + 1, 1)  # 0.995 + 0.0045 * sigmoid, start 0.99725
        self.gate_eta_cold = nn.Linear(d_vis + 1, 1)    # eta_cold_max * sigmoid, start 0.03 (0.075 after reset)
        self.gate_beta_cold = nn.Linear(d_vis + 1, 1)   # 0.5 + 0.4 * sigmoid, start 0.70
        nn.init.zeros_(self.gate_alpha_hot.weight)
        nn.init.zeros_(self.gate_alpha_hot.bias)
        nn.init.zeros_(self.gate_eta_hot.weight)
        nn.init.constant_(self.gate_eta_hot.bias, 0.4)
        nn.init.zeros_(self.gate_alpha_cold.weight)
        nn.init.zeros_(self.gate_alpha_cold.bias)
        nn.init.zeros_(self.gate_eta_cold.weight)
        nn.init.constant_(self.gate_eta_cold.bias, -1.4)
        nn.init.zeros_(self.gate_beta_cold.weight)
        nn.init.zeros_(self.gate_beta_cold.bias)
        self.freeze_hot = False
        self.freeze_cold = False
        self.last = {}

    def keys_seq(self, z_prev: torch.Tensor, l1_prev: torch.Tensor, a_prev: torch.Tensor):
        """[Query] Normalized keys of each transition, from the previous tick's features and executed action."""
        with torch.amp.autocast(device_type=z_prev.device.type, enabled=False):
            x = torch.cat([z_prev.float(), l1_prev.float(), a_prev.float()], dim=-1)
            k_hot = F.normalize(self.proj_k_hot(x), dim=-1, eps=1e-6)
            k_cold = F.normalize(self.proj_k_cold(x), dim=-1, eps=1e-6)
        return k_hot, k_cold

    def values_seq(self, z_curr: torch.Tensor):
        """[Query] Frozen, layer-normed, normalized targets of each tick's features."""
        with torch.amp.autocast(device_type=z_curr.device.type, enabled=False):
            z = F.layer_norm(z_curr.float(), (self.d_vis,))
            v_hot = F.normalize(self.proj_v_hot(z).detach(), dim=-1, eps=1e-6)
            v_cold = F.normalize(self.proj_v_cold(z).detach(), dim=-1, eps=1e-6)
        return v_hot, v_cold

    def forward_seq(self, k_hot, k_cold, v_hot, v_cold, z_curr, first, match_first, state):
        """[Query] Run both memories over (B, T) transitions; returns per-step matrices, surprises, ttt loss, state."""
        B, T, _ = k_hot.shape
        dev = k_hot.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            first_b, mfirst_b = first.bool(), match_first.bool()
            if state is None:
                W_hot = self.W0_hot.float().expand(B, -1, -1).contiguous()
                W_cold = self.W0_cold.float().expand(B, -1, -1).contiguous()
                S_cold = torch.zeros(B, self.d_cold, self.d_cold, device=dev)
                M_buf = torch.zeros(B, self.d_cold, self.d_cold, device=dev)
                cnt = torch.zeros(B, device=dev)
            else:
                W_hot, W_cold, S_cold, M_buf, cnt = (x.float() for x in state)
            W0_hot = self.W0_hot.float().expand(B, -1, -1)
            W0_cold = self.W0_cold.float().expand(B, -1, -1)
            v_hot, v_cold, z_curr = v_hot.float(), v_cold.float(), z_curr.float()

            Ws_hot, Ws_cold, surprises_hot, surprises_cold = [], [], [], []
            loss_hot = torch.zeros((), device=dev)
            loss_cold = torch.zeros((), device=dev)
            valid_sum = torch.zeros((), device=dev)
            cold_updates = torch.zeros((), device=dev)
            last = {}
            for t in range(T):
                f_t, mf_t = first_b[:, t], mfirst_b[:, t]
                respawn = f_t & ~mf_t
                # Lifecycle resets happen before this tick's prediction.
                W_hot = torch.where(f_t.view(B, 1, 1), W0_hot, W_hot)
                W_cold = torch.where(mf_t.view(B, 1, 1), W0_cold, W_cold)
                S_cold = torch.where(respawn.view(B, 1, 1), torch.zeros_like(S_cold), S_cold)
                M_buf = torch.where(respawn.view(B, 1, 1), torch.zeros_like(M_buf), M_buf)
                cnt = torch.where(respawn, torch.zeros_like(cnt), cnt)
                if self.freeze_hot:
                    W_hot = W0_hot
                if self.freeze_cold:
                    W_cold = W0_cold
                valid = ~(f_t | mf_t)

                pred_hot = torch.bmm(W_hot, k_hot[:, t].unsqueeze(-1)).squeeze(-1)
                pred_cold = torch.bmm(W_cold, k_cold[:, t].unsqueeze(-1)).squeeze(-1)
                e_hot = (v_hot[:, t] - pred_hot).clamp(-self.delta_hot, self.delta_hot)
                e_cold = (v_cold[:, t] - pred_cold).clamp(-self.delta_cold, self.delta_cold)
                s_hot = e_hot.pow(2).mean(dim=-1)
                s_cold = e_cold.pow(2).mean(dim=-1)

                g_in_hot = torch.cat([z_curr[:, t], s_hot.sqrt().unsqueeze(-1)], dim=-1)
                g_in_cold = torch.cat([z_curr[:, t], s_cold.sqrt().unsqueeze(-1)], dim=-1)
                alpha_hot = 0.85 + 0.11 * torch.sigmoid(self.gate_alpha_hot(g_in_hot))
                eta_hot = 0.5 * torch.sigmoid(self.gate_eta_hot(g_in_hot))
                alpha_step = 0.995 + 0.0045 * torch.sigmoid(self.gate_alpha_cold(g_in_cold))
                eta_cold = self.eta_cold_max * torch.sigmoid(self.gate_eta_cold(g_in_cold))
                beta_cold = 0.5 + 0.4 * torch.sigmoid(self.gate_beta_cold(g_in_cold))

                if not self.freeze_hot:
                    upd = (alpha_hot.view(B, 1, 1) * W_hot
                           + (1.0 - alpha_hot).view(B, 1, 1) * W0_hot
                           + eta_hot.view(B, 1, 1) * torch.bmm(e_hot.unsqueeze(-1), k_hot[:, t].unsqueeze(1)))
                    W_hot = torch.where(valid.view(B, 1, 1), upd, W_hot)
                if not self.freeze_cold:
                    M_buf = M_buf + valid.view(B, 1, 1) * eta_cold.view(B, 1, 1) * torch.bmm(
                        e_cold.unsqueeze(-1), k_cold[:, t].unsqueeze(1))
                    cnt = cnt + valid.float()
                    fire = cnt >= self.chunk
                    G = M_buf / self.chunk
                    # true EMA momentum: the (1 - beta) factor keeps the steady-state gain at 1, not 1/(1-beta)
                    S_new = (beta_cold.view(B, 1, 1) * S_cold
                             + (1.0 - beta_cold).view(B, 1, 1) * G)
                    alpha_chunk = alpha_step.view(B, 1, 1) ** self.chunk
                    W_new = alpha_chunk * W_cold + (1.0 - alpha_chunk) * W0_cold + S_new
                    W_cold = torch.where(fire.view(B, 1, 1), W_new, W_cold)
                    S_cold = torch.where(fire.view(B, 1, 1), S_new, S_cold)
                    M_buf = torch.where(fire.view(B, 1, 1), torch.zeros_like(M_buf), M_buf)
                    cnt = torch.where(fire, torch.zeros_like(cnt), cnt)
                    cold_updates = cold_updates + fire.float().sum()

                hh = F.huber_loss(pred_hot, v_hot[:, t], delta=self.delta_hot, reduction='none').mean(dim=-1)
                hc = F.huber_loss(pred_cold, v_cold[:, t], delta=self.delta_cold, reduction='none').mean(dim=-1)
                loss_hot = loss_hot + (hh * valid).sum()
                loss_cold = loss_cold + (hc * valid).sum()
                valid_sum = valid_sum + valid.float().sum()
                Ws_hot.append(W_hot)
                Ws_cold.append(W_cold)
                surprises_hot.append((s_hot * valid).unsqueeze(-1))
                surprises_cold.append((s_cold * valid).unsqueeze(-1))
                last = dict(alpha_hot=float(alpha_hot.mean().detach()), eta_hot=float(eta_hot.mean().detach()),
                            alpha_cold=float(alpha_step.mean().detach()), eta_cold=float(eta_cold.mean().detach()),
                            beta_cold=float(beta_cold.mean().detach()))
            denom = valid_sum.clamp_min(1.0)
            self.last = last
            return (torch.stack(Ws_hot, dim=1), torch.stack(Ws_cold, dim=1),
                    torch.stack(surprises_hot, dim=1), torch.stack(surprises_cold, dim=1),
                    loss_hot / denom, loss_cold / denom, (W_hot, W_cold, S_cold, M_buf, cnt),
                    dict(**last, cold_updates=float(cold_updates)))


class LoopedDualMemoryPlanner(nn.Module):
    """K shared iterations over N branch tokens; each iteration reads W_hot and W_cold and mixes them."""

    def __init__(self, d: int = 128, d_hot: int = 64, n_branches: int = 8, n_heads: int = 4,
                 num_loops: int = 4, loop_trunc: int = 2, readout_bias: bool = True):
        super().__init__()
        if d % n_heads:
            raise ValueError(f'd_plan ({d}) must be divisible by n_heads ({n_heads})')
        self.d, self.d_hot, self.n_branches, self.n_heads = d, d_hot, n_branches, n_heads
        self.head_dim, self.num_loops, self.loop_trunc = d // n_heads, num_loops, loop_trunc
        self.register_buffer('n_heads_buf', torch.tensor(int(n_heads)), persistent=True)

        self.branch_emb = nn.Parameter(0.02 * torch.randn(1, n_branches, d))
        self.surprise_proj_hot = nn.Linear(1, d)
        self.surprise_proj_cold = nn.Linear(1, d)
        self.inj_proj = nn.Linear(4 * d, d)
        self.norm_inj = RMSNorm(d)
        self.proj_q_cold = nn.Linear(d, d)
        self.proj_q_hot = nn.Linear(d, d_hot)
        self.proj_hot_up = nn.Linear(d_hot, d)
        self.gate_w = nn.Linear(d, d)
        nn.init.zeros_(self.gate_w.weight)
        nn.init.constant_(self.gate_w.bias, -2.0)
        self.attn_q = nn.Linear(d, d)
        self.attn_k = nn.Linear(d, d)
        self.attn_v = nn.Linear(d, d)
        self.norm_q = RMSNorm(self.head_dim)
        self.norm_k = RMSNorm(self.head_dim)
        self.proj_o = nn.Linear(d, d)
        self.readout_proj = nn.Linear(2 * d, d, bias=readout_bias)
        self.norm_plan = RMSNorm(d)
        self.trace, self.trace_index = None, None  # xray: per-iteration X^(k) of one sample, CPU copies
        # STRM: fixed log-spaced EMA speeds, 0.25 (slow) .. 1.0 (instant)
        self.register_buffer('ema_rates', torch.exp(torch.linspace(math.log(0.25), 0.0, d)).view(1, 1, d),
                             persistent=False)

    @staticmethod
    def _scaled(W: torch.Tensor, d: int) -> torch.Tensor:
        rms = W.flatten(1).pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-2).view(W.shape[0], 1, 1)
        return W / (rms * math.sqrt(d))

    def forward(self, z_plan, l1_plan, surprise_hot, surprise_cold, W_hot, W_cold, num_loops: int = None):
        """[Query] (BT, d)/(BT, 1)/(BT, d_hot, d_hot)/(BT, d_cold, d_cold) -> plan_vec (BT, d)."""
        BT = z_plan.shape[0]
        d = self.d
        N, H_n, D_h = self.n_branches, self.n_heads, self.head_dim
        K = self.num_loops if num_loops is None else num_loops
        X0 = (z_plan.unsqueeze(1) + l1_plan.unsqueeze(1) + self.branch_emb
              + self.surprise_proj_hot(surprise_hot.to(z_plan.dtype)).unsqueeze(1)
              + self.surprise_proj_cold(surprise_cold.to(z_plan.dtype)).unsqueeze(1))
        X = X0
        if self.trace is not None:
            self.trace = [X0[self.trace_index].detach().float().cpu()]
        W_hot_eff = self._scaled(W_hot.to(z_plan.dtype), self.d_hot)
        W_cold_eff = self._scaled(W_cold.to(z_plan.dtype), d)
        for it in range(K):
            # only the last loop_trunc iterations keep the graph (fixed-point warm-up before that)
            ctx = torch.no_grad() if (self.training and self.loop_trunc and it < K - self.loop_trunc) else nullcontext()
            with ctx:
                q_cold = F.normalize(self.proj_q_cold(X), dim=-1, eps=1e-6)
                q_hot = F.normalize(self.proj_q_hot(X), dim=-1, eps=1e-6)
                r_cold = torch.bmm(q_cold, W_cold_eff.transpose(1, 2))
                r_hot = self.proj_hot_up(torch.bmm(q_hot, W_hot_eff.transpose(1, 2)))
                h = self.norm_inj(self.inj_proj(torch.cat([X, X0, r_hot, r_cold], dim=-1)))
                u = h + torch.sigmoid(self.gate_w(h)) * (r_hot + r_cold)

                Q = self.norm_q(self.attn_q(u).view(BT, N, H_n, D_h)).transpose(1, 2)
                K_t = self.norm_k(self.attn_k(u).view(BT, N, H_n, D_h)).transpose(1, 2)
                V = self.attn_v(u).view(BT, N, H_n, D_h).transpose(1, 2)
                attn = F.scaled_dot_product_attention(Q, K_t, V).transpose(1, 2).reshape(BT, N, d)
                u_bar = u + self.proj_o(attn)
                a = self.ema_rates.to(X.dtype)
                X = _rms_norm_no_gain((1.0 - a) * X + a * u_bar)
            if self.trace is not None:
                self.trace.append(X[self.trace_index].detach().float().cpu())
        return self.norm_plan(self.readout_proj(torch.cat([X.mean(dim=1), X.max(dim=1).values], dim=-1)))


class FastLoopNetV6(nn.Module):
    """v5-compatible FastLoopNet: System 1 unchanged, dual-memory System 2, plan residual on move/turn only."""

    arch = 'fastloop'
    arch_version = 6

    def __init__(self, cfg=DM, aux: bool = False, spatial: bool = False, hidden: int = 512,
                 d_hot: int = 64, d_cold: int = 128, d_plan: int = 128, n_branches: int = 8,
                 n_heads: int = 4, num_loops: int = 4, pool: str = 'flatten', ego: bool = False,
                 chunk: int = 8, eta_cold_max: float = 0.15, no_plan_bias: bool = False):
        super().__init__()
        self.memory, self.aux_on, self.spatial_on, self.ego_on = True, aux, spatial, ego
        self.rnn_kind, self.hidden, self.pool_kind, self.residual = 'rg_lru', hidden, pool, False
        self.d_vis = 512
        self.d_hot, self.d_cold, self.d_plan = d_hot, d_cold, d_plan
        self.no_plan_bias = bool(no_plan_bias)
        self.decoupled_plan, self.plan_gate_on = True, True
        self.modality_dropout = 0.0
        self.plan_drop = 0.0
        self.num_loops_eval = None
        self.random_loops = False
        self.zero_plan = False
        self.frozen_memory = False  # v5 name: freezes both memories
        self.freeze_hot = False
        self.freeze_cold = False
        self.zero_l1 = False
        self.last_ttt_loss, self.last_logits_reflex = None, None
        self.last_diag = {}
        self.plan_gate = nn.Parameter(torch.full((d_plan,), -2.0))

        self.body = nn.Sequential(
            nn.Conv2d(cfg.stack, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU())
        with torch.no_grad():
            fmap = self.body(torch.zeros(1, cfg.stack, cfg.height, cfg.width))
        self.pool = make_pool(pool, fmap.shape[1])
        with torch.no_grad():
            flat = self.pool(fmap).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat, self.d_vis), nn.ReLU())
        self.gru = make_rnn('rg_lru', self.d_vis + VEC_DIM, hidden)

        self.l1 = TemporalWindowL1(self.d_vis, 64, L1_STACK)
        self.mem = DualFastWeightMemory(self.d_vis, d_hot=d_hot, d_cold=d_cold, l1_dim=64,
                                        action_dim=N_LOGITS, chunk=chunk, eta_cold_max=eta_cold_max)
        self.proj_z = nn.Linear(self.d_vis, d_plan)
        self.proj_l1 = nn.Linear(64, d_plan)
        self.planner = LoopedDualMemoryPlanner(d_plan, d_hot, n_branches=n_branches, n_heads=n_heads,
                                               num_loops=num_loops, loop_trunc=2,
                                               readout_bias=not no_plan_bias)

        self.head = nn.Linear(hidden, N_LOGITS)
        self.plan_nav_head = nn.Linear(d_plan, HEAD_SIZES[0] + HEAD_SIZES[1], bias=not no_plan_bias)
        nn.init.normal_(self.plan_nav_head.weight, std=0.01)
        if self.plan_nav_head.bias is not None:
            nn.init.zeros_(self.plan_nav_head.bias)
        if aux:
            self.aux = nn.Linear(hidden, sum(AUX_SIZES.values()))
        if spatial:
            self.spatial = nn.Linear(hidden + d_plan, sum(SPATIAL_SIZES.values()))
            self.fwd = nn.Sequential(nn.Linear(hidden + d_plan + FUT_IN, 256), nn.ReLU(),
                                     nn.Linear(256, FUT_OUT))
        if ego:
            self.ego = nn.Linear(hidden, EGO_OUT)
        self.z_dim = hidden + d_plan

    @property
    def state_size(self) -> int:
        return (self.hidden + L1_STACK * self.d_vis + self.d_hot * self.d_hot
                + 3 * self.d_cold * self.d_cold + 1)

    def _offsets(self):
        o1 = self.hidden
        o2 = o1 + L1_STACK * self.d_vis
        o3 = o2 + self.d_hot * self.d_hot
        o4 = o3 + self.d_cold * self.d_cold
        o5 = o4 + self.d_cold * self.d_cold
        o6 = o5 + self.d_cold * self.d_cold
        return o1, o2, o3, o4, o5, o6

    def init_state(self, batch_size: int, device=None, dtype=torch.float32) -> torch.Tensor:
        """[Query] Packed state (1, B, state_size): zero RGLRU/L1/S/M/cnt, W_hot = W0_hot, W_cold = W0_cold."""
        o1, o2, o3, o4, o5, o6 = self._offsets()
        s = torch.zeros(1, batch_size, self.state_size, device=device, dtype=dtype)
        s[0, :, o2:o3] = self.mem.W0_hot.detach().to(device=device, dtype=dtype).expand(batch_size, -1, -1).reshape(batch_size, -1)
        s[0, :, o3:o4] = self.mem.W0_cold.detach().to(device=device, dtype=dtype).expand(batch_size, -1, -1).reshape(batch_size, -1)
        return s

    def _unpack_state(self, h: torch.Tensor, B: int, device):
        o1, o2, o3, o4, o5, o6 = self._offsets()
        if h is None:
            h1d = torch.zeros(1, B, self.hidden, device=device, dtype=torch.float32)
            buf = torch.zeros(B, L1_STACK, self.d_vis, device=device, dtype=torch.float32)
            W_hot = self.mem.W0_hot.detach().to(device=device, dtype=torch.float32).expand(B, -1, -1)
            W_cold = self.mem.W0_cold.detach().to(device=device, dtype=torch.float32).expand(B, -1, -1)
            zero = torch.zeros(B, self.d_cold, self.d_cold, device=device, dtype=torch.float32)
            return h1d, buf, W_hot, W_cold, zero, zero, torch.zeros(B, device=device)
        flat = h[0].float()
        h1d = flat[:, :o1].unsqueeze(0).contiguous()
        buf = flat[:, o1:o2].view(B, L1_STACK, self.d_vis)
        W_hot = flat[:, o2:o3].view(B, self.d_hot, self.d_hot)
        W_cold = flat[:, o3:o4].view(B, self.d_cold, self.d_cold)
        S_cold = flat[:, o4:o5].view(B, self.d_cold, self.d_cold)
        M_buf = flat[:, o5:o6].view(B, self.d_cold, self.d_cold)
        cnt = flat[:, o6]
        return h1d, buf, W_hot, W_cold, S_cold, M_buf, cnt

    def _pack_state(self, h1d, buf, W_hot, W_cold, S_cold, M_buf, cnt) -> torch.Tensor:
        B = buf.shape[0]
        parts = [h1d[0].float(), buf.float().reshape(B, -1), W_hot.float().reshape(B, -1),
                 W_cold.float().reshape(B, -1), S_cold.float().reshape(B, -1),
                 M_buf.float().reshape(B, -1), cnt.float().unsqueeze(-1)]
        return torch.cat(parts, dim=-1).unsqueeze(0)

    def freeze_system1(self):
        """[Query] Freeze the warm-started body/fc/gru/head/aux; BatchNorm stats stay frozen too."""
        frozen = []
        for name in ('body', 'fc', 'gru', 'head', 'aux'):
            mod = getattr(self, name, None)
            if mod is not None:
                mod.requires_grad_(False)
                frozen.append(name)
        for mod in self.modules():  # no BN in this net today; keep any future running stats fixed
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.eval()
        return frozen

    def reset_cold_eta(self):
        """[Query] Put the cold update-rate gate back at its fresh init: eta_cold = eta_cold_max * 0.5."""
        nn.init.zeros_(self.mem.gate_eta_cold.weight)
        nn.init.zeros_(self.mem.gate_eta_cold.bias)
        return float(self.mem.eta_cold_max * 0.5)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """[Query] Encode (N, stack, H, W) frames into (N, d_vis) visual embeddings."""
        x = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames
        return self.fc(self.pool(self.body(x)))

    def _run_rglru(self, x: torch.Tensor, h1d: torch.Tensor, first: torch.Tensor):
        keep = (~first.bool()).to(x.dtype).T[:, None, :, None]
        if not first[:, 1:].any():
            return self.gru(x, h1d.to(x.dtype) * keep[0])
        outs = []
        h = h1d.to(x.dtype)
        for t in range(x.shape[1]):
            o, h = self.gru(x[:, t:t + 1], h * keep[t])
            outs.append(o)
        return torch.cat(outs, dim=1), h

    def trunk(self, frames: torch.Tensor, vec: torch.Tensor, h: torch.Tensor = None,
              first: torch.Tensor = None, match_first: torch.Tensor = None,
              prev_actions: torch.Tensor = None):
        """[Query] Head features (B, T, hidden + d_plan) and the next packed state (1, B, state_size)."""
        B, T = frames.shape[:2]
        dev = frames.device
        first_b = torch.zeros(B, T, dtype=torch.bool, device=dev) if first is None else first.bool()
        if first is None and h is None:
            first_b[:, 0] = True
        mfirst_b = first_b if match_first is None else match_first.bool()

        h1d_0, buf0, W_hot0, W_cold0, S0, M0, cnt0 = self._unpack_state(h, B, dev)
        feat = self.encode(frames.reshape(B * T, *frames.shape[2:])).view(B, T, self.d_vis)
        x_1d = torch.cat([feat, vec.to(feat.dtype)], dim=-1)
        h_1d_seq, h1d_last = self._run_rglru(x_1d, h1d_0, first_b)

        if prev_actions is None:
            a_prev = torch.zeros(B, T, N_LOGITS, device=dev, dtype=torch.float32)
        else:
            a_prev = actions_to_onehot(prev_actions).to(device=dev, dtype=torch.float32)
            a_prev = a_prev.masked_fill((first_b | mfirst_b).unsqueeze(-1), 0.0)

        self.mem.freeze_hot = bool(self.frozen_memory or self.freeze_hot)
        self.mem.freeze_cold = bool(self.frozen_memory or self.freeze_cold)
        feat_det = feat.detach()
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            feat_f = feat_det.float()
            l1_seq, l1_motion, buf_new = self.l1(feat_f, first_b, buf0, zero=self.zero_l1)
            z_curr = F.layer_norm(feat_f, (self.d_vis,))
            # The transition key at t uses the previous tick's features and this tick's executed prev action.
            # prev_f takes the same layer-norm as the in-window features, so T=1 and chunked runs match exactly.
            prev_f = F.layer_norm(buf0[:, -1].float(), (self.d_vis,))
            prev_l1 = self.l1.encode_buf(buf0)
            z_prev_seq = torch.cat([prev_f.unsqueeze(1), z_curr[:, :-1]], dim=1)
            l1_prev_seq = torch.cat([prev_l1.unsqueeze(1), l1_seq[:, :-1]], dim=1)
            k_hot, k_cold = self.mem.keys_seq(z_prev_seq, l1_prev_seq, a_prev)
            v_hot, v_cold = self.mem.values_seq(z_curr)
            (W_hot_all, W_cold_all, s_hot, s_cold, ttt_hot, ttt_cold, mem_state,
             mem_diag) = self.mem.forward_seq(k_hot, k_cold, v_hot, v_cold, z_curr, first_b, mfirst_b,
                                              (W_hot0, W_cold0, S0, M0, cnt0))
        self.last_ttt_loss = 0.5 * (ttt_hot + ttt_cold)

        BT = B * T
        z_fast = self.proj_z(feat_det).reshape(BT, self.d_plan)
        l1_fast = self.proj_l1(l1_seq).reshape(BT, self.d_plan)
        s_hot_in = torch.log1p(s_hot.clamp_min(0.0)).reshape(BT, 1)
        s_cold_in = torch.log1p(s_cold.clamp_min(0.0)).reshape(BT, 1)
        k = self.num_loops_eval
        if self.random_loops and self.training:
            k = int(torch.randint(2, 6, (1,), device=dev).item())
        plan_vec = self.planner(z_fast, l1_fast, s_hot_in, s_cold_in,
                                W_hot_all.reshape(BT, self.d_hot, self.d_hot),
                                W_cold_all.reshape(BT, self.d_cold, self.d_cold), num_loops=k)
        if self.training and self.plan_drop > 0.0:
            keep = (torch.rand(B, 1, device=dev) >= self.plan_drop).to(plan_vec.dtype)
            plan_vec = (plan_vec.view(B, T, -1) * keep[:, :, None]).view(BT, -1)
        self.last_plan_pre = plan_vec  # before the gate: the VICReg target and the X-Ray's dc_ratio
        plan_vec = plan_vec * torch.sigmoid(self.plan_gate)
        if self.zero_plan:
            plan_vec = torch.zeros_like(plan_vec)
        self.last_plan_post = plan_vec

        h_actor = h_1d_seq.reshape(BT, self.hidden)
        z_out = torch.cat([h_actor, plan_vec.to(h_actor.dtype)], dim=-1).view(B, T, -1)
        with torch.no_grad():
            pp = self.last_plan_pre.float()
            if BT > 1:
                pre_std = float(pp.std(dim=0, unbiased=False).mean().item())
                dc_ratio = float((pp.mean(dim=0).pow(2).sum() / (pp.pow(2).sum(dim=1).mean() + 1e-8)).item())
            else:
                pre_std, dc_ratio = 0.0, 1.0
            self.last_diag = {
                'ttt_loss': float(self.last_ttt_loss.item()),
                'ttt_hot': float(ttt_hot.item()), 'ttt_cold': float(ttt_cold.item()),
                'w_norm': float(W_hot_all.flatten(2).norm(dim=-1).mean().item()),
                'w_hot_norm': float(W_hot_all.flatten(2).norm(dim=-1).mean().item()),
                'w_cold_norm': float(W_cold_all.flatten(2).norm(dim=-1).mean().item()),
                's_cold_norm': float(mem_state[2].flatten(1).norm(dim=-1).mean().item()),
                'surprise': float(s_hot.mean().item()),
                'alpha': mem_diag['alpha_hot'], 'eta': mem_diag['eta_hot'],
                'alpha_hot': mem_diag['alpha_hot'], 'eta_hot': mem_diag['eta_hot'],
                'alpha_cold': mem_diag['alpha_cold'], 'eta_cold': mem_diag['eta_cold'],
                'beta_cold': mem_diag['beta_cold'], 'cold_updates': mem_diag['cold_updates'],
                'l1_motion': float(l1_motion.mean().item()),
                'plan_gate_sigmoid': float(torch.sigmoid(self.plan_gate).mean().item()),
                'plan_std': float(plan_vec.float().std(dim=0).mean().item()) if BT > 1
                else float(plan_vec.float().std().item()),
                'plan_pre_std': pre_std, 'plan_dc_ratio': dc_ratio,
                'h1d_slice': h_actor.detach(),
                'plan_slice': plan_vec.detach(),
            }
        a_last = a_prev[:, -1]
        state_out = self._pack_state(h1d_last, buf_new, mem_state[0], mem_state[1], mem_state[2],
                                     mem_state[3], mem_state[4])
        return z_out, state_out

    def policy_logits(self, z: torch.Tensor) -> torch.Tensor:
        """[Query] Reflex logits plus the loop's residual on move/turn; zero_plan drops the whole residual."""
        h, plan = z[..., :self.hidden], z[..., self.hidden:]
        reflex = self.head(h)
        self.last_logits_reflex = reflex
        if self.zero_plan:  # honest ablation: neither the weight nor the bias of plan_nav_head reaches the logits
            return reflex
        m, t = HEAD_SIZES[0], HEAD_SIZES[1]
        delta = self.plan_nav_head(plan)
        return torch.cat([reflex[..., :m + t] + delta, reflex[..., m + t:]], dim=-1)

    def reflex_logits(self, z: torch.Tensor) -> torch.Tensor:
        """[Query] The pure reflex logits."""
        return self.head(z[..., :self.hidden])

    def outputs(self, z: torch.Tensor, aux: bool = True, fut: torch.Tensor = None):
        """[Query] Action logits and optional aux/spatial/ego head outputs."""
        out = {}
        h = z[..., :self.hidden]
        if aux and self.aux_on:
            out.update(zip(AUX_SIZES, torch.split(self.aux(h), list(AUX_SIZES.values()), dim=-1)))
        if aux and self.spatial_on:
            out.update(zip(SPATIAL_SIZES, torch.split(self.spatial(z), list(SPATIAL_SIZES.values()), dim=-1)))
            if fut is not None:
                out['fwd'] = self.fwd(torch.cat([z, fut.to(z.dtype)], -1))
        if aux and self.ego_on:
            out['ego_visited'], out['ego_path'] = torch.split(self.ego(h), [EGO_VISITED, EGO_OUT - EGO_VISITED],
                                                              dim=-1)
        if aux:  # the v6.1 VICReg target, with its graph; losses read model.last_plan_pre too
            out['plan_pre'] = self.last_plan_pre
        return self.policy_logits(z), out or None

    def forward(self, frames, vec, h=None, first=None, match_first=None, prev_actions=None):
        """[Query] Action logits (B, T, N_LOGITS) and the next packed state."""
        logits, h_out, _ = self.forward_aux(frames, vec, h, aux=False, first=first,
                                            match_first=match_first, prev_actions=prev_actions)
        return logits, h_out

    def forward_aux(self, frames, vec, h=None, aux=True, fut=None, first=None, match_first=None,
                    prev_actions=None):
        """[Query] (logits, next state, aux dict) across a sequence window."""
        z, h_out = self.trunk(frames, vec, h, first=first, match_first=match_first, prev_actions=prev_actions)
        logits, out = self.outputs(z, aux, fut)
        return logits, h_out, out


def warm_start_system1(model: FastLoopNetV6, state: dict) -> dict:
    """Load body/fc/gru/head/aux/ego from a v5 state dict; log which groups were taken."""
    target = model.state_dict()
    fit = {}
    for k, v in state.items():
        t = target.get(k)
        if t is not None and k.startswith(SYSTEM1_PREFIXES) and v.shape == t.shape:
            fit[k] = v
    model.load_state_dict(fit, strict=False)
    groups = {}
    for prefix in SYSTEM1_PREFIXES:
        want = [k for k in target if k.startswith(prefix)]
        got = [k for k in fit if k.startswith(prefix)]
        groups[prefix] = (len(got), len(want))
    print('v6 warm start from v5: ' + ', '.join(f'{p[:-1]} {got}/{want}' for p, (got, want) in groups.items()),
          flush=True)
    return groups
