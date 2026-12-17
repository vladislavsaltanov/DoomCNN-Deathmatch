"""Explicit egocentric spatial memory + VIN-style planner for TRILOOP (direction 2).

A 16x16 grid in the player's frame (same layout as dm.spatial.egomap: row 0 ahead, col 0 left,
player at the grid centre) is updated online from the proximity ray scan (16 bearings over 90 deg)
and the previous action (discrete shift/rotation), then read by a small value-iteration planner.
Trained with teacher egomap/goal as aux targets only (never fed as input), so at eval time the
memory sees only own observations and actions.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from doomagent.dm.actions import TURN_DEG
from doomagent.dm.spatial import MAP_CELL, MAP_N

FOV_DEG = 90.0
N_BEARINGS = 16
N_DIRS = 8
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
# median displacement (forward, left) per move action, measured on recorded episodes (map units/step)
MOVE_DISP = ((0.0, 0.0), (25.8, 0.0), (-10.4, 0.0), (0.0, 12.8), (0.0, -12.4),
             (19.9, 11.0), (19.1, -13.8), (-8.0, 9.0), (-8.0, -9.0))


def _action_table(map_n: int = MAP_N, cell: float = MAP_CELL) -> torch.Tensor:
    # affine_grid theta (2,3) mapping output normalized (u=left->right, v=ahead->behind) to old-frame coords
    half = (map_n - 1) / 2.0 * cell
    rows = []
    for tf, tl in MOVE_DISP:
        for deg in TURN_DEG:
            d = math.radians(float(deg))
            c, s = math.cos(d), math.sin(d)
            rows.append(((c, s, -tl / half), (-s, c, -tf / half)))
    return torch.tensor(rows, dtype=torch.float32)


def _obs_geometry(map_n: int = MAP_N, cell: float = MAP_CELL):
    # cell centres in the ego grid: row 0 = farthest ahead, col 0 = farthest left (see dm.spatial.egomap)
    r = ((map_n - 1) / 2.0 - np.arange(map_n)) * cell
    half = (map_n - 1) / 2.0 * cell
    fwd, left = np.meshgrid(r, r, indexing='ij')
    rng = np.hypot(fwd, left)
    bearing = np.degrees(np.arctan2(left, fwd))
    offs = FOV_DEG / 2.0 - (FOV_DEG / N_BEARINGS) / 2.0 - (FOV_DEG / N_BEARINGS) * np.arange(N_BEARINGS)
    idx = (offs[0] - bearing) / (FOV_DEG / N_BEARINGS)
    in_fov = (fwd > 0) & (np.abs(bearing) <= FOV_DEG / 2.0 + 2.0)
    idx = np.clip(idx, 0.0, N_BEARINGS - 1.0)
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, N_BEARINGS - 1)
    w1 = (idx - i0).astype(np.float32)
    return (torch.tensor(fwd / half, dtype=torch.float32), torch.tensor(left / half, dtype=torch.float32),
            torch.tensor(rng, dtype=torch.float32), torch.tensor(i0), torch.tensor(i1), torch.tensor(w1),
            torch.tensor(in_fov, dtype=torch.bool))


class SpatialMapMemory(nn.Module):
    def __init__(self, hidden: int = 32, d_loop: int = 128, vin_iters: int = 4, gamma: float = 0.9,
                 map_n: int = MAP_N, cell: float = MAP_CELL):
        super().__init__()
        self.hidden = int(hidden)
        self.d_loop = int(d_loop)
        self.vin_iters = int(vin_iters)
        self.gamma = float(gamma)
        self.map_n = int(map_n)
        self.cell = float(cell)
        self.half_span = (self.map_n - 1) / 2.0 * self.cell
        self.register_buffer('act_table', _action_table(self.map_n, self.cell))
        fwd, left, rng, i0, i1, w1, in_fov = _obs_geometry(self.map_n, self.cell)
        self.register_buffer('cell_fwd', fwd)
        self.register_buffer('cell_left', left)
        self.register_buffer('cell_rng', rng)
        self.register_buffer('ray_i0', i0)
        self.register_buffer('ray_i1', i1)
        self.register_buffer('ray_w1', w1)
        self.register_buffer('in_fov', in_fov)
        kernels = torch.zeros(N_DIRS, 1, 3, 3)
        for k, (di, dj) in enumerate(_DIRS):
            kernels[k, 0, 1 + di, 1 + dj] = 1.0
        self.register_buffer('shift_kernels', kernels)
        self.register_buffer('shift_valid', F.conv2d(torch.ones(1, 1, self.map_n, self.map_n), kernels, padding=1))
        # observation: [in_fov, free, wall, (depth-range)/128, conf*in_fov, fwd, left]
        self.obs_enc = nn.Sequential(
            nn.Conv2d(7, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
        )
        self.gate_conv = nn.Conv2d(2 * hidden, hidden, 3, padding=1)
        self.cand_conv = nn.Sequential(
            nn.Conv2d(2 * hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
        )
        self.map_head = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, 1, 1),
        )
        self.reward_conv = nn.Conv2d(hidden, 1, 1)
        self.readout = nn.Linear(hidden * 16 + N_DIRS * 4, d_loop)
        self.goal_head = nn.Linear(d_loop, 3)
        self._init_weights()

    def _init_weights(self):
        # map output starts as a weak prior around free cells seen this step; reset gate starts mostly open
        for m in (self.obs_enc, self.cand_conv):
            for layer in m:
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.gate_conv.bias)

    def render_obs(self, prox_depth: torch.Tensor, prox_conf: torch.Tensor) -> torch.Tensor:
        """(B,T,16) depth map units, conf logit -> (B,T,7,N,N) ego observation channels."""
        B, T = prox_depth.shape[:2]
        dev = prox_depth.device
        n = self.map_n
        depth = prox_depth.float().clamp(1.0, 1024.0)
        conf = torch.sigmoid(prox_conf.float())
        d_b = depth.gather(-1, self.ray_i0.to(dev).reshape(1, 1, -1).expand(B, T, -1).long())
        d_b1 = depth.gather(-1, self.ray_i1.to(dev).reshape(1, 1, -1).expand(B, T, -1).long())
        w = self.ray_w1.to(dev).reshape(1, 1, -1)
        d = (d_b * (1.0 - w) + d_b1 * w).reshape(B, T, 1, n, n)
        c_b = conf.gather(-1, self.ray_i0.to(dev).reshape(1, 1, -1).expand(B, T, -1).long())
        c_b1 = conf.gather(-1, self.ray_i1.to(dev).reshape(1, 1, -1).expand(B, T, -1).long())
        c = (c_b * (1.0 - w) + c_b1 * w).reshape(B, T, 1, n, n)
        rng = self.cell_rng.to(dev).reshape(1, 1, 1, n, n)
        fov = self.in_fov.to(dev).reshape(1, 1, 1, n, n).expand(B, T, 1, n, n)
        ok = fov.bool() & (c > 0.3)
        free = (ok & (rng <= d - 12.0)).float()
        wall = (ok & (rng >= d - 12.0)).float()
        gap = (ok * ((d - rng) / 128.0).clamp(-1.0, 1.0)).float()
        fovf = fov.float()
        base = [fovf, free, wall, gap, ok.float() * c]
        # constant positional channels
        fwd = self.cell_fwd.to(dev).reshape(1, 1, 1, n, n).expand(B, T, 1, n, n)
        left = self.cell_left.to(dev).reshape(1, 1, 1, n, n).expand(B, T, 1, n, n)
        return torch.cat(base + [fwd, left], dim=2).reshape(B * T, 7, n, n)

    def init_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.hidden, self.map_n, self.map_n, device=device, dtype=torch.float32)

    def _plan(self, mem: torch.Tensor, logits: torch.Tensor):
        # VIN: Bellman value iteration on predicted walkability; q at the player's centre cells
        V = torch.zeros_like(logits)
        reward = self.reward_conv(mem)
        valid = self.shift_valid
        q = None
        for _ in range(self.vin_iters):
            sv = F.conv2d(V, self.shift_kernels, padding=1)
            if sv.shape[1] != N_DIRS:
                sv = sv.expand(-1, N_DIRS, -1, -1)
            q = reward + self.gamma * sv * valid
            V, _ = q.max(dim=1, keepdim=True)
        # q is (B, 8, N, N); centre 2x2 around the player -> (B, 32)
        c = self.map_n // 2
        q_center = q[:, :, c - 1:c + 1, c - 1:c + 1].reshape(q.shape[0], -1)
        return q_center, V

    def forward_seq(self, prox_depth: torch.Tensor, prox_conf: torch.Tensor,
                    prev_actions: torch.Tensor | None, life_reset: torch.Tensor,
                    state: torch.Tensor | None = None, return_plan: bool = False):
        """Run the recurrent map over (B,T). prev_actions: (B,T,4) ints (previous executed action)."""
        B, T = prox_depth.shape[:2]
        dev = prox_depth.device
        n = self.map_n
        obs = self.obs_enc(self.render_obs(prox_depth, prox_conf)).reshape(B, T, self.hidden, n, n)
        if state is None:
            mem = self.init_state(B, device=dev)
        else:
            mem = state.float()
        if prev_actions is None:
            act_idx = torch.zeros(B, T, dtype=torch.long, device=dev)
        else:
            mv = prev_actions[..., 0].long().clamp(0, 8)
            ti = prev_actions[..., 1].long().clamp(0, 14)
            act_idx = mv * len(TURN_DEG) + ti
        theta_all = self.act_table.to(dev)[act_idx]  # (B,T,2,3)
        logits, feats = [], []
        for t in range(T):
            rst = life_reset[:, t]
            # move/rotate old memory into the new frame (zero when the life resets)
            theta = theta_all[:, t]  # (B,2,3)
            grid = F.affine_grid(theta, (B, self.hidden, n, n), align_corners=True)
            moved = F.grid_sample(mem, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
            moved = moved * (~rst).view(B, 1, 1, 1).to(moved.dtype)
            o = obs[:, t]
            g = torch.sigmoid(self.gate_conv(torch.cat([o, moved], dim=1)))
            cand = torch.tanh(self.cand_conv(torch.cat([o, g * moved], dim=1)))
            mem = torch.where(rst.view(B, 1, 1, 1), cand, (1.0 - g) * moved + g * cand)
            logits.append(self.map_head(mem))
            feats.append(mem)
        logit_seq = torch.stack(logits, dim=1).squeeze(2)  # (B,T,N,N)
        mem_seq = torch.stack(feats, dim=1)
        # readout pooled from the final-step memory features collected per step
        flat = mem_seq.reshape(B * T, self.hidden, n, n)
        c = self.map_n // 2
        center = flat[:, :, c - 2:c + 2, c - 2:c + 2].reshape(B * T, self.hidden * 16)
        # recompute planner q at all steps (cheap) if needed for readout
        logit_flat = logit_seq.reshape(B * T, n, n).unsqueeze(1)
        q_center, _ = self._plan(flat, logit_flat)
        feat = self.readout(torch.cat([center, q_center], dim=-1)).reshape(B, T, self.d_loop)
        goal = self.goal_head(feat)
        return dict(map_logits=logit_seq, feat=feat, goal=goal, state=mem)

    @torch.no_grad()
    def step(self, prox_depth, prox_conf, prev_actions, life_reset, state=None):
        """T=1 inference helper: returns (map_logits, feat, goal, next_state)."""
        if prox_depth.ndim == 2:
            prox_depth = prox_depth.unsqueeze(1)
            prox_conf = prox_conf.unsqueeze(1)
            life_reset = life_reset.reshape(-1, 1)
            if prev_actions is not None and prev_actions.ndim == 2:
                prev_actions = prev_actions.unsqueeze(1)
        out = self.forward_seq(prox_depth, prox_conf, prev_actions, life_reset, state=state)
        return out['map_logits'][:, -1], out['feat'][:, -1], out['goal'][:, -1], out['state']
