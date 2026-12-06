"""FastLoop spatial memory and planning module for ViZDoom Deathmatch.

Replaces metric 2D grids/odometry with:
1. FastWeightMemory: FP32 Gated Delta-Rule (Test-Time Training) fast weights W_t in R^{d x d}
   accumulated across a full match (preserved across respawns, reset to meta-prior W0 on new match).
2. LoopedFastWeightPlanner: single shared Transformer block rolled K times over N=8 branch tokens
   against frozen W_t via flat (B * T, ...) batching.
3. FastLoopNet: drop-in recurrent architecture reusing DMNet's 3-layer CNN and 1D RGLRUCore.
"""
import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, N_LOGITS, VEC_DIM
from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.config import DM
from doomagent.dm.model import make_pool
from doomagent.dm.rnn import make_rnn
from doomagent.dm.spatial import EGO_OUT, EGO_VISITED, FUT_IN, FUT_OUT, SPATIAL_SIZES


class RMSNorm(nn.Module):
    """Root Mean Square layer normalization without mean centering."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[Query] Normalize last dimension in FP32-safe RMS scale."""
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x * norm * self.weight


def actions_to_onehot(actions: torch.Tensor) -> torch.Tensor:
    """[Query] Convert (..., 4) discrete action indices into (..., N_LOGITS) one-hot float tensor."""
    if actions.dim() >= 1 and actions.shape[-1] == N_LOGITS and actions.is_floating_point():
        return actions
    parts = [F.one_hot(actions[..., k].long().clamp(0, n - 1), n) for k, n in enumerate(HEAD_SIZES)]
    return torch.cat(parts, dim=-1).float()


class FastWeightMemory(nn.Module):
    """Outer-loop episodic fast-weight memory updated via FP32 Gated Delta-Rule (TTT).

    Invariants:
    - Updates always execute in FP32 with autocast disabled to prevent BF16/FP16 drift.
    - v_curr is detached so TTT error never collapses visual CNN representations.
    - match_first resets W_t -> W0; respawn (first=1, match_first=0) preserves W_t and skips TTT on that tick.
    """

    def __init__(self, d_vis: int = 512, d_fast: int = 64, action_dim: int = N_LOGITS, eta_max: float = 0.5,
                 gate_alpha_bias: float = 4.6, freeze_proj_v: bool = False, anchor_w0: bool = False):
        super().__init__()
        self.d_vis, self.d_fast, self.action_dim, self.eta_max = d_vis, d_fast, action_dim, eta_max
        self.freeze_proj_v = freeze_proj_v  # v5: fixed random projection + layer-normed features
        self.anchor_w0 = anchor_w0  # v5: decay relaxes to the meta-prior W0, not to zero
        self.W0 = nn.Parameter(0.02 * torch.randn(1, d_fast, d_fast))
        self.proj_k = nn.Linear(d_vis + action_dim, d_fast)
        self.proj_v = nn.Linear(d_vis, d_fast)
        if freeze_proj_v:
            # Keep the bias for v3/v4 state-dict compatibility, but never train the target projection:
            # otherwise W_t/proj_k can make the next-state targets trivial.
            for p in self.proj_v.parameters():
                p.requires_grad_(False)
        self.gate_alpha = nn.Linear(d_vis + 1, 1)
        self.gate_eta = nn.Linear(d_vis + 1, 1)
        # Slow decay (alpha ~ 0.99) preserves arena memory over 300-1000 step matches; v5 uses 6.0
        # (alpha ~ 0.9975, half-life ~277 steps) so W_t holds the map for a third of a match.
        nn.init.constant_(self.gate_alpha.bias, gate_alpha_bias)
        nn.init.constant_(self.gate_eta.bias, -1.0)
        self.eta_max = 0.5
        self.last_alpha, self.last_eta = 0.0, 0.0  # diagnostics only

    def _delta_step(self, W_prev: torch.Tensor, k_prev: torch.Tensor, v_curr: torch.Tensor,
                    z_curr: torch.Tensor, reset_w: torch.Tensor, skip_ttt: torch.Tensor):
        """[Query] Single FP32 Gated Delta-Rule step; returns (W_new, surprise, err_sq_masked, valid_count)."""
        B = W_prev.shape[0]
        W0 = self.W0.float().expand(B, -1, -1)
        rw = reset_w.float().view(B, 1, 1)
        sk = skip_ttt.float().view(B, 1, 1)

        # New match resets to meta-prior W0; respawn preserves W_prev without teleport update.
        W_base = (1.0 - rw) * W_prev + rw * W0
        pred = torch.bmm(W_base, k_prev.unsqueeze(-1)).squeeze(-1)
        err = v_curr - pred
        surprise_raw = err.norm(dim=-1, keepdim=True)

        z_s = torch.cat([z_curr, surprise_raw], dim=-1)
        alpha = torch.sigmoid(self.gate_alpha(z_s)).unsqueeze(-1)
        eta = self.eta_max * torch.sigmoid(self.gate_eta(z_s)).unsqueeze(-1)
        self.last_alpha = float(alpha.mean().detach())
        self.last_eta = float(eta.mean().detach())
        if self.anchor_w0:  # v5: a vanishing alpha relaxes W_t to W0, not to zero
            W_upd = alpha * W_base + (1.0 - alpha) * W0 + eta * torch.bmm(err.unsqueeze(-1), k_prev.unsqueeze(1))
        else:
            W_upd = alpha * W_base + eta * torch.bmm(err.unsqueeze(-1), k_prev.unsqueeze(1))

        active = 1.0 - sk
        W_new = active * W_upd + sk * W_base
        surprise = active.squeeze(-1) * surprise_raw
        err_sq = (active.squeeze(-1) * err.pow(2)).sum()
        return W_new, surprise, err_sq, active.sum()

    def _value_target(self, z: torch.Tensor) -> torch.Tensor:
        # v5: layer-norm removes the ReLU cone, the fixed random projection keeps the target diverse;
        # detach outside proj_v so TTT never trains the target projection.
        z = z.detach()
        if self.freeze_proj_v:
            z = F.layer_norm(z, (self.d_vis,))
        return F.normalize(self.proj_v(z).detach(), dim=-1, eps=1e-6)

    def step(self, W_prev: torch.Tensor, z_prev: torch.Tensor, a_prev: torch.Tensor,
             z_curr: torch.Tensor, done_t: torch.Tensor, skip_ttt: torch.Tensor = None):
        """[Query] Single-step fast-weight update in FP32; done_t=1 resets W_t->W0, skip_ttt=1 skips update."""
        if skip_ttt is None:
            skip_ttt = done_t
        with torch.amp.autocast(device_type=z_curr.device.type, enabled=False):
            W_f = W_prev.float()
            zp_f, ap_f, zc_f = z_prev.float(), a_prev.float(), z_curr.float()
            k_prev = F.normalize(self.proj_k(torch.cat([zp_f, ap_f], dim=-1)), dim=-1, eps=1e-6)
            v_curr = self._value_target(zc_f)
            W_new, surprise, err_sq, cnt = self._delta_step(W_f, k_prev, v_curr, zc_f, done_t, skip_ttt)
            ttt_loss = err_sq / (cnt.clamp_min(1.0) * self.d_fast)
        return W_new, surprise, ttt_loss

    def forward_seq(self, z_seq: torch.Tensor, a_prev_seq: torch.Tensor, first_seq: torch.Tensor,
                    match_first_seq: torch.Tensor = None, state=None, frozen: bool = False,
                    detach_input: bool = False, detach_ttt: bool = False):
        """[Query] Vectorize key/value projections over (B, T) and run lightweight FP32 recurrence over T.

        detach_input (v5): the CNN feature is already detached in FastLoopNet.trunk; this makes the memory
        module's own boundary explicit, so ttt_loss can train W0/proj_k/gates but never the visual body.
        detach_ttt (v3/v4): keep only the scalar loss, not its per-step graph, to save VRAM.
        """
        B, T, _ = z_seq.shape
        if match_first_seq is None:
            match_first_seq = first_seq
        with torch.amp.autocast(device_type=z_seq.device.type, enabled=False):
            z_f = z_seq.float().detach() if detach_input else z_seq.float()
            a_f = a_prev_seq.float()
            first_f = first_seq.float()
            mfirst_f = match_first_seq.float()
            skip_f = torch.maximum(first_f, mfirst_f)

            if state is None:
                W_t = self.W0.float().expand(B, -1, -1).contiguous()
                z_prev_0 = torch.zeros(B, self.d_vis, device=z_seq.device, dtype=torch.float32)
            else:
                W_t, z_prev_0 = state[0].float(), state[1].float()

            z_prev_seq = torch.cat([z_prev_0.unsqueeze(1), z_f[:, :-1]], dim=1)
            # Precompute k and v across (B, T) before the Python loop to minimize BPTT overhead.
            k_all = F.normalize(self.proj_k(torch.cat([z_prev_seq, a_f], dim=-1)), dim=-1, eps=1e-6)
            v_all = self._value_target(z_f)

            Ws, surprises = [], []
            err_sum = z_f.new_zeros(())
            cnt_sum = z_f.new_zeros(())
            for t in range(T):
                if frozen:  # eval ablation: W_t stays W0, surprise is W0's prediction error
                    active = 1.0 - skip_f[:, t]
                    err = v_all[:, t] - torch.bmm(W_t, k_all[:, t].unsqueeze(-1)).squeeze(-1)
                    s_t = active.unsqueeze(-1) * err.norm(dim=-1, keepdim=True)
                    err_sq, cnt = (active * err.pow(2)).sum(), active.sum()
                else:
                    W_t, s_t, err_sq, cnt = self._delta_step(
                        W_t, k_all[:, t], v_all[:, t], z_f[:, t], mfirst_f[:, t], skip_f[:, t]
                    )
                Ws.append(W_t)
                surprises.append(s_t)
                err_sum = err_sum + (err_sq.detach() if detach_ttt else err_sq)
                cnt_sum = cnt_sum + cnt

            W_all = torch.stack(Ws, dim=1)
            surprise_all = torch.stack(surprises, dim=1)
            # v5 trains this loss (ttt_w); keeping the graph lets it shape W0/proj_k/gates while v_all and
            # z_f stay detached, so the CNN never sees it.
            ttt_loss = err_sum / (cnt_sum.clamp_min(1.0) * self.d_fast)
        return W_all, surprise_all, (W_t, z_f[:, -1]), ttt_loss


class LoopedFastWeightPlanner(nn.Module):
    """Inner-loop planner executing K shared Transformer iterations over frozen W_t."""

    def __init__(self, d_fast: int = 64, n_branches: int = 8, n_heads: int = 4, num_loops: int = 4,
                 stable_loops: bool = False, loop_trunc: int = 0):
        super().__init__()
        if d_fast % n_heads != 0:
            raise ValueError(f'd_fast ({d_fast}) must be divisible by n_heads ({n_heads})')
        self.d_fast, self.n_branches, self.n_heads, self.num_loops = d_fast, n_branches, n_heads, num_loops
        self.head_dim = d_fast // n_heads
        self.stable_loops, self.loop_trunc = stable_loops, loop_trunc  # v5: fixed-point stability, TBPTT depth

        self.branch_emb = nn.Parameter(0.02 * torch.randn(1, n_branches, d_fast))
        self.surprise_proj = nn.Linear(1, d_fast)

        self.inj_proj = nn.Linear(2 * d_fast, d_fast)
        self.norm_inj = RMSNorm(d_fast)
        self.proj_q = nn.Linear(d_fast, d_fast)
        self.gate_w = nn.Linear(d_fast, d_fast)
        nn.init.zeros_(self.gate_w.weight)
        nn.init.constant_(self.gate_w.bias, -2.0)

        self.attn_q = nn.Linear(d_fast, d_fast)
        self.attn_k = nn.Linear(d_fast, d_fast)
        self.attn_v = nn.Linear(d_fast, d_fast)
        self.norm_q = RMSNorm(self.head_dim)
        self.norm_k = RMSNorm(self.head_dim)
        self.proj_o = nn.Linear(d_fast, d_fast)

        self.norm_prog = RMSNorm(d_fast)
        self.prog_gate = nn.Linear(d_fast, d_fast)
        nn.init.zeros_(self.prog_gate.weight)
        nn.init.constant_(self.prog_gate.bias, -2.0)

        self.readout_proj = nn.Linear(2 * d_fast, d_fast)
        self.norm_plan = RMSNorm(d_fast)
        if stable_loops:  # v5: normalize the iteration output so K=2..8 stays at the same scale
            self.norm_loop = RMSNorm(d_fast)

    def forward(self, z_fast: torch.Tensor, W_all: torch.Tensor, surprise: torch.Tensor,
                num_loops: int = None) -> torch.Tensor:
        """[Query] Run K imagination loops over flat (BT, ...) batch; returns plan_vec (BT, d_fast)."""
        BT = z_fast.shape[0]
        N, H_n, D_h = self.n_branches, self.n_heads, self.head_dim
        K = self.num_loops if num_loops is None else num_loops

        X0 = z_fast.unsqueeze(1) + self.branch_emb + self.surprise_proj(surprise.to(z_fast.dtype)).unsqueeze(1)
        H = X0
        # Scale-stabilize W_t readouts across 32-step training windows and 1000-step matches.
        w_f = W_all.to(dtype=H.dtype)
        w_rms = w_f.flatten(1).pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(
            1e-2 if self.stable_loops else 1e-4).view(BT, 1, 1)
        W_eff = w_f / (w_rms * math.sqrt(self.d_fast))

        for it in range(K):
            # v5: only the last loop_trunc iterations keep the graph; earlier ones are a fixed-point warm-up.
            ctx = torch.no_grad() if (self.training and self.loop_trunc and it < K - self.loop_trunc) else nullcontext()
            with ctx:
                h = self.norm_inj(self.inj_proj(torch.cat([H, X0], dim=-1)))
                q = F.normalize(self.proj_q(h), dim=-1, eps=1e-6)
                imagined = torch.bmm(q, W_eff.transpose(1, 2))
                u = h + torch.sigmoid(self.gate_w(h)) * imagined

                Q = self.norm_q(self.attn_q(u).view(BT, N, H_n, D_h)).transpose(1, 2)
                K_t = self.norm_k(self.attn_k(u).view(BT, N, H_n, D_h)).transpose(1, 2)
                V = self.attn_v(u).view(BT, N, H_n, D_h).transpose(1, 2)
                attn_out = F.scaled_dot_product_attention(Q, K_t, V).transpose(1, 2).reshape(BT, N, self.d_fast)
                u_bar = u + self.proj_o(attn_out)

                g_p = torch.sigmoid(self.prog_gate(self.norm_prog(u_bar)))
                H = H + g_p * (u_bar - H)
                if self.stable_loops:
                    H = self.norm_loop(H)

        return self.norm_plan(self.readout_proj(torch.cat([H.mean(dim=1), H.max(dim=1).values], dim=-1)))


class FastLoopNet(nn.Module):
    """DMNet-compatible architecture pairing 3-layer CNN + 1D RGLRUCore with FastLoop memory/planner.

    Packs (h_1d, W_prev, z_prev, a_prev) into a single (1, B, state_size) tensor so existing
    Collector, DMAgent, and PPO windowing pipelines carry the full state transparently.
    """

    def __init__(self, cfg=DM, aux: bool = False, spatial: bool = False, hidden: int = 512,
                 d_fast: int = 64, n_branches: int = 8, n_heads: int = 4, num_loops: int = 4,
                 pool: str = 'flatten', ego: bool = False, modality_dropout: float = 0.15,
                 plan_gate_on: bool = False, decoupled_plan: bool = False):
        super().__init__()
        self.arch = 'fastloop'
        self.memory, self.aux_on, self.spatial_on, self.ego_on = True, aux, spatial, ego
        self.rnn_kind, self.hidden, self.pool_kind, self.residual = 'rg_lru', hidden, pool, False
        self.d_vis, self.d_fast = 512, d_fast
        self.decoupled_plan = decoupled_plan  # v5: reflexes own all four heads; the loop only shifts move/turn
        # v5 keeps the fast trunk available on every BC/DAgger batch; the plan gate is part of the split.
        self.modality_dropout = 0.0 if decoupled_plan else modality_dropout
        self.num_loops_eval = None
        self.random_loops = False  # v5 BC/DAgger: K in {2,3,4,5} per batch; PPO keeps K=4
        self.zero_plan = False
        self.frozen_memory = False  # eval ablation: keep W_t = W0, no online TTT
        self.plan_gate_on, self.plan_drop = plan_gate_on or decoupled_plan, 0.0
        self.last_ttt_loss, self.last_logits_reflex = None, None
        if self.plan_gate_on:  # gated residual: plan starts weak (sigmoid(-2) ≈ 0.12), reflexes can lead
            self.plan_gate = nn.Parameter(torch.full((d_fast,), -2.0))
        self.last_diag = {}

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
        self.proj_z = nn.Linear(self.d_vis, d_fast)
        self.fast_mem = FastWeightMemory(d_vis=self.d_vis, d_fast=d_fast, action_dim=N_LOGITS,
                                         gate_alpha_bias=6.0 if decoupled_plan else 4.6,
                                         freeze_proj_v=decoupled_plan, anchor_w0=decoupled_plan)
        self.planner = LoopedFastWeightPlanner(d_fast=d_fast, n_branches=n_branches, n_heads=n_heads,
                                               num_loops=num_loops, stable_loops=decoupled_plan,
                                               loop_trunc=2 if decoupled_plan else 0)

        actor_in = hidden if decoupled_plan else hidden + d_fast + 1
        self.head = nn.Linear(actor_in, N_LOGITS)
        if decoupled_plan:  # v5: the loop adds a residual to move/turn only; fire/weapon stay reflex-only
            self.plan_nav_head = nn.Linear(d_fast, HEAD_SIZES[0] + HEAD_SIZES[1])
            nn.init.normal_(self.plan_nav_head.weight, std=0.01)
            nn.init.zeros_(self.plan_nav_head.bias)
        aux_in = hidden if decoupled_plan else actor_in
        spatial_in = hidden + d_fast if decoupled_plan else actor_in
        if aux:
            self.aux = nn.Linear(aux_in, sum(AUX_SIZES.values()))
        if spatial:
            self.spatial = nn.Linear(spatial_in, sum(SPATIAL_SIZES.values()))
            self.fwd = nn.Sequential(nn.Linear(spatial_in + FUT_IN, 256), nn.ReLU(), nn.Linear(256, FUT_OUT))
        if ego:
            self.ego = nn.Linear(aux_in, EGO_OUT)
        self.z_dim = hidden + d_fast + (0 if decoupled_plan else 1)

    @property
    def state_size(self) -> int:
        return self.hidden + self.d_fast * self.d_fast + self.d_vis + N_LOGITS

    def init_state(self, batch_size: int, device=None, dtype=torch.float32) -> torch.Tensor:
        """[Query] Initial packed state (1, B, state_size) with W0 meta-prior and zero 1D state."""
        s = torch.zeros(1, batch_size, self.state_size, device=device, dtype=dtype)
        w0 = self.fast_mem.W0.detach().to(device=device, dtype=dtype).expand(batch_size, -1, -1).reshape(batch_size, -1)
        s[0, :, self.hidden:self.hidden + self.d_fast * self.d_fast] = w0
        return s

    def _unpack_state(self, h: torch.Tensor, B: int, device):
        if h is None:
            h1d = torch.zeros(1, B, self.hidden, device=device, dtype=torch.float32)
            w = self.fast_mem.W0.detach().to(device=device, dtype=torch.float32).expand(B, -1, -1)
            zp = torch.zeros(B, self.d_vis, device=device, dtype=torch.float32)
            ap = torch.zeros(B, N_LOGITS, device=device, dtype=torch.float32)
            return h1d, w, zp, ap
        flat = h[0]
        o1 = self.hidden
        o2 = o1 + self.d_fast * self.d_fast
        o3 = o2 + self.d_vis
        h1d = flat[:, :o1].unsqueeze(0).contiguous()
        w = flat[:, o1:o2].view(B, self.d_fast, self.d_fast)
        zp = flat[:, o2:o3]
        ap = flat[:, o3:]
        return h1d, w, zp, ap

    def _pack_state(self, h1d: torch.Tensor, W_t: torch.Tensor, z_last: torch.Tensor, a_last: torch.Tensor) -> torch.Tensor:
        parts = [h1d[0].float(), W_t.float().reshape(W_t.shape[0], -1), z_last.float(), a_last.float()]
        return torch.cat(parts, dim=-1).unsqueeze(0)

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
        """[Query] Compute actor/head features (B, T, actor_in) and next packed state (1, B, state_size)."""
        B, T = frames.shape[:2]
        dev = frames.device
        first_b = torch.zeros(B, T, dtype=torch.bool, device=dev) if first is None else first.bool()
        if first is None and h is None:
            first_b[:, 0] = True
        mfirst_b = first_b if match_first is None else match_first.bool()

        h1d_0, w_0, zp_0, ap_0 = self._unpack_state(h, B, dev)
        feat = self.encode(frames.reshape(B * T, *frames.shape[2:])).view(B, T, self.d_vis)
        x_1d = torch.cat([feat, vec.to(feat.dtype)], dim=-1)
        h_1d_seq, h1d_last = self._run_rglru(x_1d, h1d_0, first_b)

        if prev_actions is None:
            a_prev_seq = torch.zeros(B, T, N_LOGITS, device=dev, dtype=torch.float32)
            a_prev_seq[:, 0] = ap_0.float()
        else:
            a_prev_seq = actions_to_onehot(prev_actions).to(device=dev, dtype=torch.float32)
            # Zero out prev_action on reset ticks so stale actions never enter k_prev.
            a_prev_seq = a_prev_seq.masked_fill((first_b | mfirst_b).unsqueeze(-1), 0.0)

        feat_mem = feat.detach() if self.decoupled_plan else feat  # v5: System 2 cannot pull the visual CNN
        W_all, surprise_all, (W_last, z_last), ttt_loss = self.fast_mem.forward_seq(
            feat_mem, a_prev_seq, first_b, mfirst_b, state=(w_0, zp_0), frozen=self.frozen_memory,
            detach_input=self.decoupled_plan, detach_ttt=not self.decoupled_plan
        )
        self.last_ttt_loss = ttt_loss

        # Bottleneck fix: flatten (B, T) once and execute LoopedFastWeightPlanner in a single batch.
        BT = B * T
        z_fast = self.proj_z(feat_mem).reshape(BT, self.d_fast)
        surprise_in = torch.log1p(surprise_all.clamp_min(0.0)) if self.decoupled_plan else surprise_all
        k = self.num_loops_eval
        if self.random_loops and self.training:  # v5 BC/DAgger: random depth, PPO keeps K=4 for logp parity
            k = int(torch.randint(2, 6, (1,), device=dev).item())
        plan_vec = self.planner(
            z_fast,
            W_all.reshape(BT, self.d_fast, self.d_fast),
            surprise_in.reshape(BT, 1),
            num_loops=k,
        )
        if self.training and self.plan_drop > 0.0:
            # training only: drop the whole planner path for a window, so the CNN + 1D core learn the reflexes
            keep = (torch.rand(B, 1, device=dev) >= self.plan_drop).to(plan_vec.dtype)
            plan_vec = (plan_vec.view(B, T, -1) * keep[:, :, None]).view(BT, -1)
        if self.plan_gate_on:
            plan_vec = plan_vec * torch.sigmoid(self.plan_gate)
        if self.zero_plan:
            plan_vec = torch.zeros_like(plan_vec)

        h_actor = h_1d_seq.reshape(BT, self.hidden)
        if self.training and self.modality_dropout > 0.0:
            keep_p = 1.0 - self.modality_dropout
            mask = (torch.rand(BT, 1, device=dev) >= self.modality_dropout).to(h_actor.dtype) / keep_p
            h_actor = h_actor * mask

        if self.decoupled_plan:  # v5: no raw surprise in the head; the plan only reaches move/turn logits
            z_out = torch.cat([h_actor, plan_vec.to(h_actor.dtype)], dim=-1).view(B, T, -1)
        else:
            z_out = torch.cat([h_actor, plan_vec.to(h_actor.dtype), surprise_all.reshape(BT, 1).to(h_actor.dtype)],
                              dim=-1).view(B, T, -1)

        with torch.no_grad():
            w_norms = W_all.flatten(2).norm(dim=-1).mean()
            self.last_diag = {
                'ttt_loss': float(ttt_loss.item()),
                'w_norm': float(w_norms.item()),
                'surprise': float(surprise_all.mean().item()),
                'alpha': self.fast_mem.last_alpha,
                'eta': self.fast_mem.last_eta,
                'plan_std': float(plan_vec.float().std(dim=0).mean().item()) if BT > 1
                else float(plan_vec.float().std().item()),  # eval: spread over the 64 plan dims
                'h1d_slice': h_actor.detach(),
                'plan_slice': plan_vec.detach(),
            }
        a_last = a_prev_seq[:, -1]
        return z_out, self._pack_state(h1d_last, W_last, z_last, a_last)

    def policy_logits(self, z: torch.Tensor) -> torch.Tensor:
        """[Query] Action logits from the actor vector; v5 adds the loop's residual to move/turn only."""
        if not self.decoupled_plan:
            return self.head(z)
        h, plan = z[..., :self.hidden], z[..., self.hidden:]
        reflex = self.head(h)
        self.last_logits_reflex = reflex
        if self.zero_plan:  # honest ablation: neither the weight nor the bias of plan_nav_head reaches the logits
            return reflex
        m, t = HEAD_SIZES[0], HEAD_SIZES[1]
        delta = self.plan_nav_head(plan)
        return torch.cat([reflex[..., :m + t] + delta, reflex[..., m + t:]], dim=-1)

    def reflex_logits(self, z: torch.Tensor) -> torch.Tensor:
        """[Query] The pure reflex logits (v5) or the only logits (v3/v4)."""
        return self.head(z[..., :self.hidden]) if self.decoupled_plan else self.head(z)

    def outputs(self, z: torch.Tensor, aux: bool = True, fut: torch.Tensor = None):
        """[Query] Compute action logits and optional aux/spatial/ego head outputs."""
        out = {}
        h = z[..., :self.hidden] if self.decoupled_plan else z
        if aux and self.aux_on:
            out.update(zip(AUX_SIZES, torch.split(self.aux(h), list(AUX_SIZES.values()), dim=-1)))
        if aux and self.spatial_on:
            out.update(zip(SPATIAL_SIZES, torch.split(self.spatial(z), list(SPATIAL_SIZES.values()), dim=-1)))
            if fut is not None:
                out['fwd'] = self.fwd(torch.cat([z, fut.to(z.dtype)], -1))
        if aux and self.ego_on:
            out['ego_visited'], out['ego_path'] = torch.split(self.ego(h), [EGO_VISITED, EGO_OUT - EGO_VISITED], dim=-1)
        return self.policy_logits(z), out or None

    def forward(self, frames: torch.Tensor, vec: torch.Tensor, h: torch.Tensor = None,
                first: torch.Tensor = None, match_first: torch.Tensor = None,
                prev_actions: torch.Tensor = None):
        """[Query] Return action logits (B, T, N_LOGITS) and next packed state (1, B, state_size)."""
        logits, h_out, _ = self.forward_aux(frames, vec, h, aux=False, first=first,
                                            match_first=match_first, prev_actions=prev_actions)
        return logits, h_out

    def forward_aux(self, frames: torch.Tensor, vec: torch.Tensor, h: torch.Tensor = None,
                    aux: bool = True, fut: torch.Tensor = None, first: torch.Tensor = None,
                    match_first: torch.Tensor = None, prev_actions: torch.Tensor = None):
        """[Query] Return (logits, next_state, aux_dict) across a sequence window."""
        z, h_out = self.trunk(frames, vec, h, first=first, match_first=match_first, prev_actions=prev_actions)
        logits, out = self.outputs(z, aux, fut)
        return logits, h_out, out
