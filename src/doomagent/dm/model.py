import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, HEADS, N_LOGITS, VEC_DIM
from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.config import DM
from doomagent.dm.rnn import make_rnn, rnn_from_state
from doomagent.dm.spatial import EGO_OUT, EGO_VISITED, FUT_IN, FUT_OUT, SPATIAL_SIZES


POOLS = ('flatten', 'coord_avgpool', 'spatial_softmax')
POOL_GRID, POOL_MID = (4, 6), 64


class CoordAvgPool(nn.Module):
    # (B, C, H, W) -> (B, POOL_MID * 4 * 6): the (u, v) coordinates in [-1, 1] as two more channels, a 1x1 conv with
    # GroupNorm and SiLU, then an average over a coarse grid, so several objects keep their rough place
    def __init__(self, channels, mid=POOL_MID, grid=POOL_GRID):
        super().__init__()
        self.proj, self.norm = nn.Conv2d(channels + 2, mid, 1), nn.GroupNorm(8, mid)
        self.avg = nn.AdaptiveAvgPool2d(grid)

    def forward(self, f):
        B, _, H, W = f.shape
        v = torch.linspace(-1, 1, H, device=f.device, dtype=f.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        u = torch.linspace(-1, 1, W, device=f.device, dtype=f.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return self.avg(nn.functional.silu(self.norm(self.proj(torch.cat([f, u, v], 1))))).flatten(1)


class SpatialSoftmax(nn.Module):
    # (B, C, H, W) -> (B, 4C): per channel the soft-argmax x and y in [-1, 1] (a learned temperature, 1 at the start),
    # the activation under that softmax and the channel maximum, so the heads know whether the feature is there at all
    def __init__(self, channels):
        super().__init__()
        self.tau_raw = nn.Parameter(torch.full((channels,), math.log(math.e - 1)))  # softplus = 1

    def forward(self, f):
        B, C, H, W = f.shape
        flat = f.flatten(2)
        p = torch.softmax(flat / nn.functional.softplus(self.tau_raw).view(1, C, 1), -1)
        u = torch.linspace(-1, 1, W, device=f.device, dtype=f.dtype).repeat(H)
        v = torch.linspace(-1, 1, H, device=f.device, dtype=f.dtype).repeat_interleave(W)
        return torch.cat([(p * u).sum(-1), (p * v).sum(-1), (p * flat).sum(-1), flat.amax(-1)], 1)


def make_pool(kind, channels):
    # what turns the last conv map into the vector the 512-unit layer reads; flatten (all of it) is the original
    if kind == 'flatten':
        return nn.Flatten(1)
    if kind == 'coord_avgpool':
        return CoordAvgPool(channels)
    if kind == 'spatial_softmax':
        return SpatialSoftmax(channels)
    raise ValueError(f'pool {kind!r}, expected one of {POOLS}')


def pool_from_state(state):
    return 'coord_avgpool' if 'pool.proj.weight' in state else 'spatial_softmax' if 'pool.tau_raw' in state else 'flatten'


class DMNet(nn.Module):
    # M0 (memory=False): conv features + the vector (dm.actions.make_vec) -> one linear layer of N_LOGITS, read as
    # four heads (split_logits). M1 (memory=True): the same features + vector go through a recurrent core first
    # (dm.rnn: rnn in gru | lstm | tanh | linear, hidden units; the default is the original GRU of 512).
    # residual=True (M1, hidden 512): the heads read LN(features) + alpha * LN(core output) instead of the core
    # output alone, so the reactive skills keep a path that bypasses the memory (see mix); memory_dropout is set by
    # training only and is never part of a checkpoint. pool: how the last conv map becomes a vector for the 512-unit
    # layer (POOLS; flatten is the original and has no weights of its own). ego: the head of the egocentric memory
    # targets (dm.spatial.ego_targets), M1 only.
    def __init__(self, cfg=DM, memory=False, aux=False, spatial=False, rnn='gru', hidden=512, residual=False,
                 pool='flatten', ego=False):
        super().__init__()
        self.memory, self.aux_on, self.spatial_on, self.ego_on = memory, aux, spatial, ego
        self.rnn_kind, self.hidden, self.pool_kind = rnn, hidden, pool
        if residual and not (memory and hidden == 512):
            raise ValueError('residual needs the recurrent core (memory=True) with hidden=512')
        self.residual, self.memory_dropout = residual, 0.0
        self.body = nn.Sequential(
            nn.Conv2d(cfg.stack, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU())
        with torch.no_grad():
            fmap = self.body(torch.zeros(1, cfg.stack, cfg.height, cfg.width))
        self.pool = make_pool(pool, fmap.shape[1])
        with torch.no_grad():
            flat = self.pool(fmap).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat, 512), nn.ReLU())
        if memory:
            self.gru = make_rnn(rnn, 512 + VEC_DIM, hidden)
            if residual:
                self.in_norm, self.out_norm = nn.LayerNorm(512), nn.LayerNorm(hidden)
                self.res_alpha = nn.Parameter(torch.full((hidden,), 0.1))
            self.head = nn.Linear(hidden, N_LOGITS)
        else:
            self.head = nn.Linear(512 + VEC_DIM, N_LOGITS)
        if aux:  # auxiliary heads (dm.auxtargets) read what the action heads read
            self.aux = nn.Linear(self.head.in_features, sum(AUX_SIZES.values()))
        if spatial:  # spatial heads (dm.spatial), and a forward model: features + the next moves -> motion, depth
            z = self.head.in_features
            self.spatial = nn.Linear(z, sum(SPATIAL_SIZES.values()))
            self.fwd = nn.Sequential(nn.Linear(z + FUT_IN, 256), nn.ReLU(), nn.Linear(256, FUT_OUT))
        if ego:
            self.ego = nn.Linear(self.head.in_features, EGO_OUT)

    def encode(self, frames):
        x = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames
        return self.fc(self.pool(self.body(x)))

    def rnn_in(self, feat, vec):
        # what the core reads: the features (normalized with residual) and the vector
        if self.residual:
            feat = self.in_norm(feat)
        return torch.cat([feat, vec.to(feat.dtype)], -1)

    def mix(self, x, y):
        # what the heads read, from the core input x (rnn_in) and output y: y itself, or with residual
        # LN(features) + alpha * LN(y); while training the core branch is dropped for a whole window with
        # probability memory_dropout
        if not self.residual:
            return y
        m = 1.0
        if self.training and self.memory_dropout > 0:
            m = (torch.rand(y.shape[0], 1, 1, device=y.device) >= self.memory_dropout).to(y.dtype)
        return x[..., :512] + m * self.res_alpha * self.out_norm(y)

    def features(self, frames, vec, h=None):
        # frames (B, T, stack, H, W), vec (B, T, 2); h is the GRU state before the window (zero if None)
        B, T = frames.shape[:2]
        feat = self.encode(frames.reshape(B * T, *frames.shape[2:])).view(B, T, -1)
        if not self.memory:
            return feat, None, None
        x = self.rnn_in(feat, vec)
        hid, h_out = self.gru(x, h)
        return feat, self.mix(x, hid), h_out

    def features_seq(self, frames, vec, first, h=None):
        # features() over a window that may cross life starts (PPO rollouts): the memory is zeroed before every
        # step with first (B, T), as DMAgent does step by step; h is the state before the window
        if not self.memory:
            return self.features(frames, vec)
        B, T = frames.shape[:2]
        feat = self.encode(frames.reshape(B * T, *frames.shape[2:])).view(B, T, -1)
        x = self.rnn_in(feat, vec)
        h = x.new_zeros(1, B, self.gru.state_size) if h is None else h
        keep = (~first.bool()).to(x.dtype).T[:, None, :, None]  # (T, 1, B, 1)
        if not first[:, 1:].any():  # a life start only before the first step: one call
            hid, h_out = self.gru(x, h * keep[0])
            return feat, self.mix(x, hid), h_out
        outs = []
        for t in range(T):
            o, h = self.gru(x[:, t:t + 1], h * keep[t])
            outs.append(o)
        return feat, self.mix(x, torch.cat(outs, 1)), h

    def trunk(self, frames, vec, h=None, first=None):
        # what the heads read (the GRU output, or the features and the vector) and the GRU state after the window
        feat, hid, h_out = self.features(frames, vec, h) if first is None else self.features_seq(frames, vec, first, h)
        return (hid if self.memory else torch.cat([feat, vec.to(feat.dtype)], -1)), h_out

    def outputs(self, z, aux=True, fut=None):
        # the action logits and {target: logits} of the auxiliary and spatial heads (None without them)
        out = {}
        if aux and self.aux_on:
            out.update(zip(AUX_SIZES, torch.split(self.aux(z), list(AUX_SIZES.values()), dim=-1)))
        if aux and self.spatial_on:
            out.update(zip(SPATIAL_SIZES, torch.split(self.spatial(z), list(SPATIAL_SIZES.values()), dim=-1)))
            if fut is not None:
                out['fwd'] = self.fwd(torch.cat([z, fut.to(z.dtype)], -1))
        if aux and self.ego_on:
            out['ego_visited'], out['ego_path'] = torch.split(self.ego(z), [EGO_VISITED, EGO_OUT - EGO_VISITED], dim=-1)
        return self.policy_logits(z), out or None

    def policy_logits(self, z):
        return self.head(z)

    def forward(self, frames, vec, h=None):
        logits, h_out, _ = self.forward_aux(frames, vec, h, aux=False)
        return logits, h_out

    def forward_aux(self, frames, vec, h=None, aux=True, fut=None):
        # the action logits, the GRU state and {target: logits} of the auxiliary and spatial heads (None without
        # them); fut (B, T, FUT_IN): the moves and turns played next (fut_input), for the forward model 'fwd'
        z, h_out = self.trunk(frames, vec, h)
        logits, out = self.outputs(z, aux, fut)
        return logits, h_out, out


def split_logits(logits):
    # (..., N_LOGITS) -> [move, turn, fire, weapon] logits
    return list(torch.split(logits, HEAD_SIZES, dim=-1))


def bc_loss(logits, actions, mask, weights=(1.0, 1.0, 1.0, 1.0), label_smoothing=0.0, sample_weight=None):
    # sum over the heads of the cross-entropy over the steps in mask; actions (..., 4)
    m_bool = mask.reshape(-1).bool()
    m = m_bool.float()
    w = m if sample_weight is None else (m * sample_weight.reshape(-1).float().to(m.device))
    n = m.sum().clamp_min(1.0)
    wn = w.sum().clamp_min(1.0)
    loss, parts, all_ok = 0.0, {}, torch.ones_like(m_bool)
    for k, (name, lg) in enumerate(zip(HEADS, split_logits(logits))):
        a = actions[..., k].reshape(-1)
        ce = (F.cross_entropy(lg.reshape(-1, lg.shape[-1]), a, reduction='none',
                              label_smoothing=float(label_smoothing)) * w).sum() / wn
        ok = lg.reshape(-1, lg.shape[-1]).argmax(1) == a
        all_ok &= ok
        loss = loss + weights[k] * ce
        parts[f'ce_{name}'], parts[f'acc_{name}'] = ce.item(), ((ok.float() * m).sum() / n).item()
    parts['ce'], parts['acc'] = float(loss.item()), ((all_ok.float() * m).sum() / n).item()
    return loss, parts


def aux_loss(aux, b, mask, no_map_pose=False):
    # mean of the auxiliary losses over the steps in mask that have the target: enemy on screen (BCE),
    # its column, the map cell, the heading (CE; -1 = none or mirrored), items in view (BCE), coarse depth (MSE)
    m = mask.reshape(-1)
    T = mask.shape[-1] if mask.dim() > 1 else 1
    per_step = lambda ok: ok.reshape(-1, 1).expand(-1, T).reshape(-1) if ok.dim() == 1 else ok.reshape(-1)
    flat = {k: v.reshape(m.shape[0], -1) for k, v in aux.items()}
    total, parts = 0.0, {}

    def ce(name, key):
        nonlocal total
        y = b[key].reshape(-1).to(m.device)
        ok = m & (y >= 0)
        if ok.any():
            lg = flat[name][ok]
            total = total + F.cross_entropy(lg, y[ok])
            parts[key + '_acc'] = (lg.argmax(1) == y[ok]).float().mean().item()

    y = b['aux_enemy'].reshape(-1).to(m.device).float()
    if m.any():
        lg = flat['enemy'][:, 0][m]
        total = total + F.binary_cross_entropy_with_logits(lg, y[m])
        parts['aux_enemy_acc'] = ((lg > 0).float() == (y[m] > 0.5).float()).float().mean().item()
    ce('enemy_x', 'aux_x')
    if not no_map_pose:  # the absolute map cell and heading belong to one arena: left out with --no-map-pose
        ce('pos', 'aux_pos')
        ce('heading', 'aux_head')
    ok = m & per_step(b['aux_items_ok'].to(m.device))
    if ok.any():
        total = total + F.binary_cross_entropy_with_logits(flat['items'][ok], b['aux_items'].reshape(m.shape[0], -1).to(m.device)[ok])
    ok = m & per_step(b['aux_depth_ok'].to(m.device))
    if ok.any():
        mse = F.mse_loss(torch.sigmoid(flat['depth'][ok]), b['aux_depth'].reshape(m.shape[0], -1).to(m.device)[ok])
        total = total + mse
        parts['aux_depth_mse'] = mse.item()
    parts['aux'] = float(total.detach()) if torch.is_tensor(total) else 0.0
    return total, parts


def fut_input(move, turn):
    # (..., FUT_K) moves and turns played next -> (..., FUT_IN) one-hot; padding (-1) gives zeros
    def one_hot(v, n):
        return (F.one_hot(v.clamp_min(0), n) * (v >= 0)[..., None]).flatten(-2)
    return torch.cat([one_hot(move, HEAD_SIZES[0]), one_hot(turn, HEAD_SIZES[1])], -1).float()


def spatial_loss(out, b, mask):
    # sum of the spatial losses (dm.spatial) over the steps in mask that have the target: walkable cells around
    # (BCE), motion over the last steps and after the next ones (smooth L1), depth after them (MSE), the
    # teacher's goal direction and distance and its mode (CE; -1 = none)
    m = mask.reshape(-1)
    N = m.shape[0]
    flat = {k: v.reshape(N, -1) for k, v in out.items()}
    total, parts = 0.0, {}

    def y(key):
        return b[key].to(m.device).reshape(N, -1)

    def add(loss, key, value):
        nonlocal total
        total = total + loss
        parts[key] = value

    ok = m & y('sp_map_ok')[:, 0]
    if ok.any():
        lg, t = flat['egomap'][ok], y('sp_map')[ok]
        add(F.binary_cross_entropy_with_logits(lg, t), 'sp_map_acc', ((lg > 0).float() == t).float().mean().item())
    ok = m[:, None] & y('sp_odo_ok').repeat_interleave(3, 1)
    if ok.any():
        p, t = flat['odo'][ok], y('sp_odo')[ok]
        add(F.smooth_l1_loss(p, t), 'sp_odo_err', (p - t).abs().mean().item())
    if 'fwd' in flat:
        ok = m & y('sp_fut_ok')[:, 0]
        if ok.any():
            p, t = flat['fwd'][ok, :3], y('sp_fut')[ok]
            add(F.smooth_l1_loss(p, t), 'sp_fut_err', (p - t).abs().mean().item())
        ok = m & y('sp_fut_depth_ok')[:, 0]
        if ok.any():
            mse = F.mse_loss(torch.sigmoid(flat['fwd'][ok, 3:]), y('sp_fut_depth')[ok])
            add(mse, 'sp_fut_depth_mse', mse.item())
    for name, key in (('goal_dir', 'sp_goal_dir'), ('goal_dist', 'sp_goal_dist'), ('mode', 'sp_mode')):
        t = y(key)[:, 0].long()
        ok = m & (t >= 0)
        if ok.any():
            lg = flat[name][ok]
            add(F.cross_entropy(lg, t[ok]), key + '_acc', (lg.argmax(1) == t[ok]).float().mean().item())
    parts['spatial'] = float(total.detach()) if torch.is_tensor(total) else 0.0
    return total, parts


def ego_loss(out, b, mask):
    # the egocentric memory losses (dm.spatial.ego_targets) over the steps in mask that have them: visited cells (BCE)
    # and where the player was k steps ago (smooth L1); nothing when the batch has no such targets
    if 'ego_visited' not in b or 'ego_visited' not in out:
        return 0.0, {}
    m = mask.reshape(-1)
    N = m.shape[0]
    total, parts = 0.0, {}

    def y(key):
        return b[key].to(m.device).reshape(N, -1)

    ok = m & y('ego_visited_ok')[:, 0]
    if ok.any():
        lg, t = out['ego_visited'].reshape(N, -1)[ok], y('ego_visited')[ok]
        total = total + F.binary_cross_entropy_with_logits(lg, t)
        hit = ((lg > 0).float() * t).sum()
        parts['ego_visited_f1'] = float(2 * hit / ((lg > 0).float().sum() + t.sum()).clamp_min(1.0))
        parts['ego_visited_rate'] = float(t.mean())
    ok = m[:, None] & y('ego_path_ok').repeat_interleave(2, 1)
    if ok.any():
        p, t = out['ego_path'].reshape(N, -1)[ok], y('ego_path')[ok]
        total = total + F.smooth_l1_loss(p, t)
        parts['ego_path_err'] = float((p.detach() - t).abs().mean())
    parts['ego'] = float(total.detach()) if torch.is_tensor(total) else 0.0
    return total, parts


def load_conv(model, path):
    # the three conv layers of the first section's final model (.pt StudentCNN or PPO .zip)
    if str(path).endswith('.zip'):
        from stable_baselines3 import PPO
        from doomagent.model import StudentCNN
        from doomagent.ppo import policy_state
        state = policy_state(PPO.load(path, device='cpu'), StudentCNN().state_dict())
    else:
        state = torch.load(path, map_location='cpu')
    body = {k[len('body.'):]: v for k, v in state.items() if k.startswith('body.')}
    model.body.load_state_dict(body)
    return len(body)


def gru_gates(gru, x, h):
    # one GRU step from its own weights (PyTorch gate order r, z, n): r, z, n, new state
    gi = x @ gru.weight_ih_l0.T + gru.bias_ih_l0
    gh = h @ gru.weight_hh_l0.T + gru.bias_hh_l0
    i_r, i_z, i_n = gi.chunk(3, -1)
    h_r, h_z, h_n = gh.chunk(3, -1)
    r, z = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    return r, z, n, (1 - z) * n + z * h


def save_model(model, path):
    sd = model.state_dict()
    if not getattr(model, 'tracker_on', False):
        sd = {k: v for k, v in sd.items() if not k.startswith('trk_')}
    if not getattr(model, 'aim_on', False):
        sd = {k: v for k, v in sd.items() if not k.startswith('aim_res.')}
    sp = None
    if getattr(model, 'spatial_map_on', False) and hasattr(model, 'map_mem'):
        mm = model.map_mem
        sp = dict(hidden=mm.hidden, map_n=mm.map_n, cell=mm.cell, vin_iters=mm.vin_iters)
    torch.save(dict(state=sd, memory=model.memory, aux=model.aux_on, spatial=model.spatial_on,
                    spatial_map=sp, arch=getattr(model, 'arch', 'dmnet')), path)


def init_from(model, state):
    # the weights of state in model; heads model has and state lacks (auxiliary, spatial) keep their fresh init.
    # v5 takes the h_actor (and h_actor + plan) columns of a v3/v4 head and drops the old surprise column; with a
    # different d_fast the memory/planner tensors stay fresh instead of raising.
    if getattr(model, 'arch', '') == 'corticalloop':
        target = model.state_dict()
        fit = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape}
        missing, unexpected = model.load_state_dict(fit, strict=False)
        allowed = ('z_adapt.', 'mem.', 'loop.', 'w_nav.', 'value_head.', 'aux.', 'aux_chunk.', 'trk_', 'aim_res.',
                   'map_mem.', 'w_map.')
        bad = list(unexpected) + [k for k in missing if not k.startswith(allowed)]
        if bad:
            raise RuntimeError(f'init_from(corticalloop): keys do not match: {bad[:6]}')
        return model
    if getattr(model, 'arch_version', 0) == 6:
        if 'mem.W0_hot' not in state:  # v5 -> v6: System 1 warm-starts, System 2 stays fresh
            from doomagent.dm.fastloop_v6 import warm_start_system1
            warm_start_system1(model, state)
            return model
        target = model.state_dict()
        if getattr(model, 'no_plan_bias', False) and 'plan_nav_head.bias' in state:
            print('v6.1: dropping plan_nav_head.bias and planner.readout_proj.bias from the warm start', flush=True)
        fit = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape}
        missing, unexpected = model.load_state_dict(fit, strict=False)
        allowed = ('aux.', 'spatial.', 'fwd.', 'ego.', 'plan_gate', 'plan_nav_head.', 'planner.', 'mem.',
                   'l1.', 'proj_z.', 'proj_l1.')
        bad = list(unexpected) + [k for k in missing if not k.startswith(allowed)]
        if bad:
            raise RuntimeError(f'init_from: keys do not match: {bad[:6]}')
        return model
    target = model.state_dict()
    w0t, w0s = target.get('fast_mem.W0'), state.get('fast_mem.W0')
    d_fast_changed = w0t is not None and w0s is not None and w0t.shape != w0s.shape
    fit = {}
    for k, v in state.items():
        t = target.get(k)
        if t is None or v.shape == t.shape:
            fit[k] = v
        elif v.dim() == t.dim() and v.shape[0] == t.shape[0] and v.shape[1] > t.shape[1]:
            fit[k] = v[:, :t.shape[1]].contiguous()
    missing, unexpected = model.load_state_dict(fit, strict=False)
    allowed = ('aux.', 'spatial.', 'fwd.', 'ego.', 'plan_gate', 'plan_nav_head.', 'norm_loop.', 'planner.norm_loop.')
    if d_fast_changed and getattr(model, 'decoupled_plan', False):
        allowed += ('fast_mem.', 'planner.', 'proj_z.')
    bad = list(unexpected) + [k for k in missing if not k.startswith(allowed)]
    if bad:
        raise RuntimeError(f'init_from: keys do not match: {bad[:6]}')
    return model


def net_from_state(state, cfg=DM, memory=None, contractive_mode=None, lora_r=None, spatial_meta=None):
    # a DMNet, FastLoopNet (v3-v5), FastLoopNetV6 or CorticalLoop shaped like a state dict
    if 'swa.w_q.weight' in state:
        from doomagent.dm.corticalloop import CorticalLoop
        from doomagent.dm.spatial import MAP_CELL, MAP_N
        pool_k = (10, 1) if state['vis_proj.0.weight'].shape[1] > 1700 else (10, 2)
        mode = contractive_mode or ('delib' if 'loop.score_head.weight' in state else
                                    'edc' if 'loop.slot_eps' in state else
                                    'ms_ccl' if 'loop.gate_proj.weight' in state else
                                    'ms_ccl_lite' if 'loop.z_anchor_u' in state else 'none')
        if lora_r is None:
            lora_r = int(state['swa.w_q_lora_A'].shape[0]) if 'swa.w_q_lora_A' in state else 0
        spatial_on = any(k.startswith('map_mem.') for k in state)
        sm = spatial_meta or {}
        map_n, map_hidden, map_cell, map_vin = MAP_N, 32, MAP_CELL, 4
        if spatial_on:
            if 'map_mem.cell_fwd' in state:
                map_n = int(sm.get('map_n', state['map_mem.cell_fwd'].shape[-1]))
            if 'map_mem.obs_enc.0.weight' in state:
                map_hidden = int(sm.get('hidden', state['map_mem.obs_enc.0.weight'].shape[0]))
            if 'cell' in sm:
                map_cell = float(sm['cell'])
            elif 'map_mem.cell_rng' in state and map_n > 1:
                half = float(state['map_mem.cell_rng'].max()) / math.sqrt(2.0)
                map_cell = half * 2.0 / (map_n - 1)
            map_vin = int(sm.get('vin_iters', map_vin))
        return CorticalLoop(cfg, in_channels=state['backbone.conv1.weight'].shape[1],
                            aux='aux.weight' in state, aux_chunk='aux_chunk.weight' in state,
                            aim_pool_kernel=pool_k, contractive_mode=mode,
                            tracker_on=any(k.startswith('trk_') for k in state),
                            aim_on=any(k.startswith('aim_res.') for k in state),
                            loop_variant='triloop' if 'proximity.conv.0.weight' in state else 'none',
                            spatial_map_on=spatial_on, spatial_map_n=map_n, spatial_map_hidden=map_hidden,
                            spatial_map_cell=map_cell, spatial_map_vin_iters=map_vin, lora_r=int(lora_r))
    if 'mem.W0_hot' in state:
        from doomagent.dm.fastloop_v6 import FastLoopNetV6
        return FastLoopNetV6(cfg, aux='aux.weight' in state, spatial='spatial.weight' in state,
                             hidden=state['gru.wr.weight'].shape[0],
                             d_hot=state['mem.W0_hot'].shape[-1], d_cold=state['mem.W0_cold'].shape[-1],
                             d_plan=state['proj_z.weight'].shape[0],
                             n_branches=state['planner.branch_emb'].shape[1],
                             n_heads=int(state['planner.n_heads_buf']),
                             chunk=int(state['mem.chunk_size']),
                             eta_cold_max=float(state.get('mem.eta_cold_max_buf', 0.5)),  # legacy v6 ckpt: 0.5
                             no_plan_bias='plan_nav_head.bias' not in state,  # v6.1 has no plan biases
                             pool=pool_from_state(state), ego='ego.weight' in state)
    if 'fast_mem.W0' in state:
        from doomagent.dm.fastloop import FastLoopNet
        hidden = state['gru.wr.weight'].shape[0]
        d_fast = state['fast_mem.W0'].shape[-1]
        n_branches = state['planner.branch_emb'].shape[1]
        return FastLoopNet(cfg, aux='aux.weight' in state, spatial='spatial.weight' in state,
                           hidden=hidden, d_fast=d_fast, n_branches=n_branches,
                           pool=pool_from_state(state), ego='ego.weight' in state,
                           plan_gate_on='plan_gate' in state,
                           decoupled_plan='plan_nav_head.weight' in state)
    has_core = 'gru.weight_ih_l0' in state or 'gru.lam' in state
    memory = has_core if memory is None else memory
    rnn, hidden = rnn_from_state(state) if memory else ('gru', 512)
    return DMNet(cfg, memory, aux='aux.weight' in state, spatial='spatial.weight' in state, rnn=rnn, hidden=hidden,
                 residual=memory and 'res_alpha' in state, pool=pool_from_state(state),
                 ego='ego.weight' in state)


def load_model(path, cfg=DM, map_location='cpu', contractive_mode=None, lora_r=0):
    d = torch.load(path, map_location=map_location)
    m = net_from_state(d['state'], cfg, d['memory'], contractive_mode=contractive_mode,
                       lora_r=(int(lora_r) if lora_r else None), spatial_meta=d.get('spatial_map'))
    state = d['state']
    if getattr(m, 'arch', '') == 'corticalloop' and 'mem.W0_hot' not in state:
        # Backward compatibility for Stage 1 checkpoints (System 1 only) loaded into Stage 2 CorticalLoop.
        m.zero_plan = True
        init_from(m, state)
        return m
    _cmode = getattr(m, 'contractive_mode', 'none')
    _mode_key = {'edc': 'loop.slot_eps', 'delib': 'loop.score_head.weight'}.get(_cmode, 'loop.z_anchor_u')
    _delib_pre_stuck = _cmode == 'delib' and 'loop.stuck_head.weight' not in state
    if getattr(m, 'arch', '') == 'corticalloop' and ((_cmode != 'none' and (_mode_key not in state or _delib_pre_stuck))
                                                     or 'trk_head.0.weight' not in state
                                                     or 'aim_res.weight' not in state):
        # Expanded MS-CCL/EDC architecture from a plain v1 checkpoint: common weights load, new loop.* stay fresh.
        init_from(m, state)
        return m
    # TRILOOP stuck-counter expansion: pad fuse_state_proj.weight with a zero column
    # (counter feature starts inert; fine-tuned ckpts carry the full 385 width).
    _fsp = 'loop.fuse_state_proj.weight'
    if 'loop.stk_eps' in m.state_dict() and 'loop.stk_eps' not in state:
        state = {**state, 'loop.stk_eps': torch.tensor(0.70)}  # v2_prox scale (was 0.05 v1-scale shim)
    if _fsp in state and state[_fsp].shape[1] < m.state_dict()[_fsp].shape[1]:
        _w = torch.zeros(m.state_dict()[_fsp].shape, dtype=state[_fsp].dtype)
        _w[:, :state[_fsp].shape[1]] = state[_fsp]
        state = {**state, _fsp: _w}
    _missing = [k for k in m.state_dict() if k not in state]
    if _missing and all(k.startswith('route_') for k in _missing):
        m.load_state_dict(state, strict=False)  # pre-R1 ckpt: route heads stay fresh
        return m
    if 'mem.eta_cold_max_buf' in m.state_dict() and 'mem.eta_cold_max_buf' not in state:
        # v6 checkpoints saved before the cold fix carry no cap buffer: keep the legacy 0.5 that net_from_state chose
        state = {**state, 'mem.eta_cold_max_buf': m.state_dict()['mem.eta_cold_max_buf']}
    _lora_missing = [k for k in m.state_dict() if k not in state and 'lora' in k]
    if int(lora_r) > 0 and _lora_missing:
        # training model with fresh LoRA adapters over a base checkpoint: A random / B zero stay as initialized
        bad = [k for k in m.state_dict() if k not in state and 'lora' not in k]
        if bad:
            raise RuntimeError(f'load_model(lora_r={lora_r}): non-LoRA keys missing: {bad[:6]}')
        m.load_state_dict(state, strict=False)
        return m
    m.load_state_dict(state)
    return m
