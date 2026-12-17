"""E6: recurrent PPO on DMNet with the teacher's hints (docs/E6_PPO_проект.md).

- The policy is DMNet itself: four independent heads (the action's log-probability is their sum); M1's GRU state is
  kept per env, zeroed at life starts, stored at the start of every training window (seg_len steps), and zeroed
  inside windows at life starts too (DMNet.features_seq).
- An asymmetric critic: an MLP on the policy's features without gradient into them, the vector and the privileged
  vector of dm.rlenv.critic_vec. It exists only in training.
- An anchor to the start: KL(policy || start policy) on the rollout states, weight annealed from prior to prior_end
  (fine-tuning after imitation as in AlphaStar or RLHF). Kickstarting, cross-entropy to the shadow teacher's label of
  every step (ks), is there but off: with weight 1 it broke the policy in 250k steps (val 3.57 -> 1.06, stuck 42 %);
  the teacher's labels on the student's states depend on its path, which the picture does not show.
- The auxiliary and spatial heads keep training on the rollout steps: dm.rlenv gives their targets in the
  recorder's format, so dm.data._aux, dm.spatial.spatial_targets and the losses of dm.model are reused.
- Reward: frags plus small shaping parts (dm.rlenv.PARTS) weighted by REWARD; the evaluation counts frags only.
- The first evaluation runs before any update and the critic warms up with the policy frozen, so the best
  checkpoint is never below the start (lessons of the first section's S7).

Run through scripts/dm/dm_ppo.py: env processes re-import the main module, and that one does not import torch.
"""
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from doomagent.dm.actions import HEADS, VEC_DIM
from doomagent.dm.agent import DMChooser, pick_device
from doomagent.dm.config import DM, RL_SEEDS, VARIANTS_DIR, val_plan
from doomagent.dm.data import _aux
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import DMNet, bc_loss, fut_input, load_model, save_model, split_logits
from doomagent.dm.rlenv import N_PARTS, PARTS, PRIV_DIM, Runner
from doomagent.dm.spatial import spatial_targets
from doomagent.evaluate import val_score
from doomagent.variants import BASE, Variant, load_variants

REWARD = dict(
    frag=1.0, death=-0.2, damage=0.005, item=0.02, weapon=0.1, stuck=-0.01, explore=0.0, linger=0.0,
    territory=0.0, blind_fire=0.0, region=0.0, region_stay=0.0,
    dmg_taken=0.0, weapon_switch=0.0, weak_weapon=0.0, medkit_low=0.0, medkit_mid=0.0,
    medkit_search=0.0, medkit_high=0.0, medkit_approach=0.0, chase_find=0.0, chase_kill=0.0,
    rapid_hit=0.0, rapid_kill=0.0, hesitate=0.0, osc=0.0, turn_smooth=0.0,
    strong_hit=0.0, strong_kill=0.0,
)


@dataclass(frozen=True)
class PPOCfg:
    steps: int = 3_000_000       # env steps in all, the warm-up included
    n_envs: int = 8
    horizon: int = 256           # steps per env per rollout: n_envs * horizon per update
    gamma: float = 0.995         # a step is 4 tics; a frag pays off seconds after the decisions behind it
    lam: float = 0.95
    collector_seed: int = 40000  # collector training seeds: range(collector_seed, +1000)
    clip: float = 0.1
    epochs: int = 3
    mb_windows: int = 16         # windows of seg_len steps per minibatch
    lr: float = 2e-5
    lr_end: float = 0.3          # the policy's lr falls linearly to this share of lr by the end
    critic_lr: float = 3e-4
    ent: float = 0.001           # on the sum of the heads' entropies
    prior: float = 0.1           # weight of KL(policy || start policy) after the warm-up, falling linearly ...
    prior_end: float = 0.02      # ... to this by the end
    prior_steps: int = 0         # >0: reach prior_end after this many post-warmup steps, then hold
    ks: float = 0.0              # kickstarting weight after the warm-up (0: off) ...
    ks_end: float = 0.0          # ... falling linearly to this ...
    ks_steps: int = 2_000_000    # ... over these steps
    aux_w: float = 1.0           # the BC weights of the auxiliary and spatial losses
    spatial_w: float = 1.0
    warmup: int = 50_000         # steps that train the critic only
    temp: float = 1.0            # the policy is softmax(logits / temp)
    num_loops: int = 4           # FastLoop planner depth in collect/update/eval (v5)
    fastloop_v6: bool = False    # build FastLoopNetV6 (L1 window + hot/cold fast weights) instead of v5
    no_plan_bias: bool = False   # v6.1: no bias in plan_nav_head and the planner readout
    plan_var_w: float = 0.0      # v6.1: VICReg variance hinge weight on plan_pre (0.10 for v6.1)
    plan_var_gamma: float = 0.75  # v6.1: variance target std
    plan_dc_w: float = 0.0       # v6.1: DC mean penalty weight on plan_pre (0.10 for v6.1)
    xray_every: int = 0          # write xray_latest.* every N updates for scripts/dm/xray_server.py --mode watch
    cuda_graph: bool = True      # CorticalLoop T=1 CUDA Graph rollout (disable with --no-cuda-graph)
    freeze_system1: bool = False  # CorticalLoop: freeze System 1 in PPO (Stage 4 start from BC)
    unfreeze_s1: str = ''        # CorticalLoop: partial unfreeze of S1: heads | heads_aim | heads_aim_swa | backbone
    unfreeze_s2: bool = False    # with unfreeze_s1: also unfreeze System 2 modules (loop/mem/w_nav/...)
    lora_r: int = 0              # CorticalLoop: LoRA rank on swa w_q/w_v + aim_strip conv (0: off)
    cluster_bonus: float = 0.0   # count-based cluster novelty bonus (Just Cluster It / ViZDoom), reward coef
    cluster_k: int = 128         # max cluster centers for cluster_bonus
    freeze_parent: bool = False  # CorticalLoop tracker stage 2: train only trk_res + value_head
    plan_gate_lr_mult: float = 50.0  # the plan valve gets its own Adam group at lr * this
    max_grad: float = 0.5
    target_kl: float = 0.03      # an update stops its epochs past this KL
    base_share: float = 0.5      # matches on the base map; the rest on the train variants
    eval_every: int = 250_000
    ckpt_every: int = 100_000
    latest_every: int = 25_000   # runs/<out>/latest.pt this often: the dashboard's live game can play the network now
    eval_workers: int = 4
    live: bool = True            # the training games on the dashboard (runs/dm/live)
    warp_p: float = 0.0          # chance that a match or a life starts at a random walkable spot (dm.rlenv.Runner)
    demo_dirs: tuple = ()        # the teacher's recorded matches mixed into every update as BC (RLPD / DQfD style) ...
    demo: float = 0.1            # ... with this weight, falling linearly ...
    demo_end: float = 0.02       # ... to this by the end
    demo_windows: int = 8        # windows of seg_len steps per update minibatch
    no_map_pose: bool = False    # drop absolute map02 pos/heading aux losses and zero critic x,y
    region_once: bool = False    # pay rare-region bonus at most once per match
    plan_drop: float = 0.0       # training only: chance to zero the FastLoop planner path for a whole window
    plan_gate: bool = False      # FastLoop v4: gated plan residual, gate starts near zero
    ttt_w: float = 0.0           # v5: weight of the TTT next-state loss (trains W0/proj_k/gates)
    weapon_switch_w: float = 0.0
    weak_weapon_w: float = 0.0
    medkit_low_w: float = 0.0
    medkit_search_w: float = 0.0
    medkit_high_pen: float = 0.0
    chase_find_w: float = 0.0
    chase_kill_w: float = 0.0
    rapid_hit_w: float = 0.0
    hesitate_w: float = 0.0
    dmg_taken_w: float = 0.0
    osc_w: float = 0.0
    turn_smooth_w: float = 0.0
    strong_hit_w: float = 0.0
    strong_kill_w: float = 0.0
    seed: int = 0


def map_variants(maps, pwad=None):
    # build Variant list for multi-map training/validation; map05 is OOD and strictly forbidden here
    out = []
    for m in maps:
        if m == 'map05':
            raise ValueError('map05 is OOD and forbidden in E4 training/validation')
        if m == 'map02':
            out.append(BASE)
            continue
        if not pwad:
            raise ValueError(f'pwad is required for map {m!r}')
        out.append(Variant(f'newmap_{m}', pwads=(pwad,), split='train', kind='map'))
    return out


class Critic(nn.Module):
    # V(s) from what the policy's heads read (detached: the value loss never moves the policy's features), the
    # agent's vector and the privileged vector
    def __init__(self, z_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim + VEC_DIM + PRIV_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 1))

    def forward(self, z, vec, priv):
        return self.net(torch.cat([z.detach(), vec, priv], -1)).squeeze(-1)


def head_dists(logits, temp=1.0):
    return [torch.distributions.Categorical(logits=lg / temp) for lg in split_logits(logits)]


def log_prob_entropy(logits, actions, temp=1.0):
    # log-probability of the (..., 4) actions (sum over the heads) and the entropy of each head (..., 4)
    ds = head_dists(logits, temp)
    lp = sum(d.log_prob(actions[..., k]) for k, d in enumerate(ds))
    return lp, torch.stack([d.entropy() for d in ds], -1)


def gae(rewards, values, dones, last_value, gamma, lam):
    # (N, T) tensors; dones[:, t] = 1 when the match ended after step t (no value is carried across);
    # last_value (N,) is the value of the observation after the last step. Advantages and returns.
    adv = torch.zeros_like(rewards)
    run = torch.zeros_like(last_value)
    T = rewards.shape[1]
    for t in reversed(range(T)):
        nxt = last_value if t == T - 1 else values[:, t + 1]
        go = 1.0 - dones[:, t]
        run = rewards[:, t] + gamma * nxt * go - values[:, t] + gamma * lam * go * run
        adv[:, t] = run
    return adv, adv + values


def stack_index(first, stack):
    # (T, stack) positions of every step's frame stack, oldest..newest, in a rollout's frame buffer: the buffer holds
    # the stack - 1 frames before the rollout, then frame t at stack - 1 + t; a life start pads the stack with its
    # first frame (the DMObs rule)
    T = len(first)
    idx, start = np.empty((T, stack), np.int64), None
    for t in range(T):
        if first[t]:
            start = t
        for j in range(stack):
            u = t - (stack - 1 - j)
            idx[t, j] = stack - 1 + (max(u, start) if start is not None else u)
    return idx


class _Z(dict):
    # a dict that answers .files like a loaded npz, for dm.data._aux and dm.spatial.spatial_targets
    @property
    def files(self):
        return list(self)


def step_targets(rec):
    # per-env (T, ...) recorded arrays of a rollout -> the auxiliary and spatial targets in the training batch format
    z = _Z(pose=rec['pose'], first=rec['first'], actions=rec['label'], executed=rec['action'], modes=rec['mode'],
           bot_visible=rec['bot_visible'], enemy_x=rec['enemy_x'], items=rec['items'])
    if rec['depth_ok'].all():
        z['depth'] = rec['depth']
    if rec['map_ok'].all():
        z['egomap'], z['goal'] = rec['egomap'], rec['goal']
    a, sp = _aux(z), spatial_targets(z)
    out = {k: a[k] for k in ('aux_enemy', 'aux_x', 'aux_pos', 'aux_head', 'aux_items')}
    out['aux_depth'] = a['aux_depth'].astype(np.float32) / 255.0
    out.update({k: sp[k] for k in ('sp_map_ok', 'sp_odo', 'sp_odo_ok', 'sp_fut', 'sp_fut_ok', 'sp_fut_move',
                                   'sp_fut_turn', 'sp_goal_dir', 'sp_goal_dist', 'sp_mode')})
    out['sp_map'] = sp['sp_map'].astype(np.float32)
    out['sp_fut_depth'] = out['aux_depth'][sp['sp_fut_idx']]
    out['sp_fut_depth_ok'] = sp['sp_fut_ok'] & a['depth_ok']
    return out, bool(a['items_ok']), bool(a['depth_ok'])


class ProcEnvs:
    # n Runner processes (dm.rlenv.worker); start() and step(actions) give one record per env. A process that
    # fails is started again with a new match (its record says done, the step's reward parts are lost).
    def __init__(self, n, cfg, variants, seeds, seed, base_share, live=None, warp_p=0.0, map_pose=True,
                 region_once=False, medkit_search_w=0.0):
        import multiprocessing as mp
        self.ctx, self.args = mp.get_context('spawn'), (cfg, list(variants), list(seeds), base_share)
        self.live, self.warp_p, self.map_pose = live, warp_p, map_pose
        self.region_once, self.medkit_search_w = region_once, medkit_search_w
        self.seed, self.restarts = seed, 0
        self.procs, self.conns = [None] * n, [None] * n
        for i in range(n):
            self._spawn(i)

    def _spawn(self, i):
        from doomagent.dm.rlenv import worker
        cfg, variants, seeds, base_share = self.args
        a, b = self.ctx.Pipe()
        p = self.ctx.Process(target=worker, args=(b, cfg, variants, seeds, 1000 * self.seed + i + 97 * self.restarts,
                                                  base_share, self.live, f'ppo{i + 1}', self.warp_p, self.map_pose,
                                                  self.region_once, self.medkit_search_w),
                             daemon=True)
        p.start()
        self.procs[i], self.conns[i] = p, a

    def _ask(self, msgs):
        for c, m in zip(self.conns, msgs):
            c.send(m)
        out = []
        for i, c in enumerate(self.conns):
            try:
                out.append(c.recv())
            except (EOFError, ConnectionError, OSError):
                print(f'env {i} failed, restarting it', flush=True)
                self.procs[i].kill()
                self.restarts += 1
                self._spawn(i)
                self.conns[i].send(('start', None))
                rec = self.conns[i].recv()
                rec['done'] = True
                out.append(rec)
        return out

    def start(self):
        return self._ask([('start', None)] * len(self.conns))

    def step(self, actions):
        return self._ask([('step', tuple(int(x) for x in a)) for a in actions])

    def close(self):
        for c, p in zip(self.conns, self.procs):
            try:
                c.send(('close', None))
            except (OSError, BrokenPipeError):
                pass
            p.join(timeout=10)
            if p.is_alive():
                p.kill()


class LocalEnvs:
    # the same interface with Runners in this process (tests, debugging)
    def __init__(self, runners):
        self.runners = runners

    def start(self):
        return [r.start() for r in self.runners]

    def step(self, actions):
        return [r.step(a) for r, a in zip(self.runners, actions)]

    def close(self):
        for r in self.runners:
            r.close()


REC_KEYS = ('vec', 'first', 'label', 'mode', 'pose', 'bot_visible', 'enemy_x', 'items', 'depth', 'depth_ok', 'egomap',
            'map_ok', 'goal', 'critic')


def sample_rollout_actions(logits, temp=1.0, need_switch=None, min_switch_p=0.0):
    """Query: sample (N, 4) actions and exact behavior logp, enforcing min_switch_p for weapon=1 where needed."""
    ds = head_dists(logits, temp)
    actions = [d.sample() for d in ds]
    if min_switch_p > 0.0 and need_switch is not None:
        need = torch.as_tensor(need_switch, device=logits.device, dtype=torch.bool)
        pw = ds[3].probs.clone()
        low = need & (pw[:, 1] < min_switch_p)
        if low.any():
            pw[low, 1] = min_switch_p
            pw[low, 0] = 1.0 - min_switch_p
            dw = torch.distributions.Categorical(probs=pw)
            actions[3] = torch.where(low, dw.sample(), actions[3])
            lp_w = torch.where(low, dw.log_prob(actions[3]), ds[3].log_prob(actions[3]))
            lp = sum(d.log_prob(a) for d, a in zip(ds[:3], actions[:3])) + lp_w
            return torch.stack(actions, -1), lp
    action = torch.stack(actions, -1)
    lp, _ = log_prob_entropy(logits, action, temp)
    return action, lp


PARTIAL_UNFREEZE_S1 = {
    'heads': ('head_move', 'move_embed', 'head_turn', 'head_fire', 'head_weapon'),
    'nav_heads': ('head_move', 'move_embed', 'head_turn'),  # freeze combat heads (fire/weapon)
    'heads_aim': ('head_move', 'move_embed', 'head_turn', 'head_fire', 'head_weapon', 'aim_strip'),
    'heads_aim_swa': ('head_move', 'move_embed', 'head_turn', 'head_fire', 'head_weapon', 'aim_strip', 'swa'),
    'lora': (),  # LoRA adapters only (swa w_q/w_v + aim_strip conv) + value_head
    'backbone': ('head_move', 'move_embed', 'head_turn', 'head_fire', 'head_weapon', 'aim_strip', 'swa', 'backbone'),
}
S2_PREFIXES = ('z_adapt.', 'mem.', 'mem_p.', 'loop.', 'w_nav.', 'prox_desc.', 'prox_in.', 'prox_out.',
               'prox_bearing_emb.', 'prox_log_', 'pass_coefs', 'route_', 'trk_', 'aim_res.',
               'map_mem.', 'w_map.')
S2_NAV_FROZEN = ('prox_in.', 'prox_out.', 'prox_desc.', 'prox_bearing_emb.', 'route_', 'trk_', 'aim_res.')


def partial_unfreeze_system1(model, mode, unfreeze_s2=False):
    """Freeze everything, then unfreeze selected S1 modules (+ value_head, optional S2)."""
    if mode not in PARTIAL_UNFREEZE_S1:
        raise ValueError(f'unknown unfreeze_s1 mode: {mode!r}')
    for p in model.parameters():
        p.requires_grad_(False)
    names = PARTIAL_UNFREEZE_S1[mode]
    for nm in names:
        mod = getattr(model, nm, None)
        if mod is not None:
            mod.requires_grad_(True)
    if mode == 'lora':
        for nm, p in model.named_parameters():
            if 'lora' in nm.lower():
                p.requires_grad_(True)
    if hasattr(model, 'value_head'):
        model.value_head.requires_grad_(True)
    if unfreeze_s2 and mode != 'lora':
        for nm, p in model.named_parameters():
            if nm.startswith(S2_PREFIXES) and not (mode == 'nav_heads' and nm.startswith(S2_NAV_FROZEN)):
                p.requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f'partial_unfreeze_s1({mode}, s2={unfreeze_s2}): trainable {n_train}/{n_all}', flush=True)
    return names


class ClusterNovelty:
    """Count-based cluster novelty (inspired by Just Cluster It, arXiv:2402.03138 — evaluated on ViZDoom).
    Features: 8x8 mean-pooled grayscale frame, standardized per frame; online centers with
    global + episodic pseudo-count bonuses."""

    def __init__(self, k=128, create_dist=0.9, feature_dim=64):
        self.k, self.create_dist, self.dim = int(k), float(create_dist), int(feature_dim)
        self.centers = None
        self.counts = None
        self.ep_counts = None

    @staticmethod
    def _feat(frames):
        x = frames.astype(np.float32).reshape(-1, 8, 30, 8, 40).mean(axis=(2, 4)).reshape(frames.shape[0], -1)
        x -= x.mean(1, keepdims=True)
        x /= (x.std(1, keepdims=True) + 1e-3)
        return x

    def step(self, frames, first):
        x = self._feat(frames)
        n = x.shape[0]
        if self.centers is None:
            self.centers = np.zeros((0, self.dim), dtype=np.float32)
            self.counts = np.zeros(0, dtype=np.float32)
            self.ep_counts = [dict() for _ in range(n)]
        out = np.zeros(n, dtype=np.float32)
        for i in range(n):
            if bool(first[i]):
                self.ep_counts[i] = {}
            if len(self.centers) == 0:
                self.centers = np.vstack([self.centers, x[i:i + 1]])
                self.counts = np.append(self.counts, 0.0)
                c = 0
            else:
                dists = np.linalg.norm(self.centers - x[i], axis=1)
                c = int(np.argmin(dists))
                if dists[c] > self.create_dist and len(self.centers) < self.k:
                    self.centers = np.vstack([self.centers, x[i:i + 1]])
                    self.counts = np.append(self.counts, 0.0)
                    c = len(self.centers) - 1
                else:
                    self.counts[c] += 1.0
                    self.centers[c] += 0.01 * (x[i] - self.centers[c])
            ec = self.ep_counts[i].get(c, 0) + 1
            self.ep_counts[i][c] = ec
            out[i] = 1.0 / np.sqrt(1.0 + self.counts[c]) + 0.5 / np.sqrt(1.0 + ec)
        return out


class Collector:
    # plays rollouts: the policy acts on every env at once on the device; keeps every env's frame stack and GRU
    # state across rollouts
    def __init__(self, envs, n, cfg, dev, memory, temp=1.0, min_switch_p=0.0,
                 use_cuda_graph=True, num_loops=4, cluster_novelty=None, cluster_bonus=0.0):
        self.envs, self.n, self.cfg, self.dev, self.memory, self.temp = envs, n, cfg, dev, memory, temp
        self.cluster_novelty = cluster_novelty
        self.cluster_bonus = float(cluster_bonus)
        self.min_switch_p = float(min_switch_p)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.num_loops = int(num_loops)
        self._cl_runner = None
        self.recs = envs.start()
        f = self._frames(self.recs)
        self.stack = f[:, None].repeat(1, cfg.stack, 1, 1)
        self.h = None
        self.match_first = np.ones(n, dtype=bool)
        self.prev_action = torch.zeros(n, 4, dtype=torch.long, device=dev)
        self.matches = []

    def close(self):
        """[Command] Release any captured CUDA Graph runner tied to this collector."""
        if self._cl_runner is not None:
            self._cl_runner.close()
            self._cl_runner = None

    def _frames(self, recs):
        return torch.from_numpy(np.stack([r['frame'] for r in recs])).to(self.dev)

    def _push(self, recs):
        f = self._frames(recs)
        first = torch.tensor([r['first'] for r in recs], device=self.dev)
        rolled = torch.cat([self.stack[:, 1:], f[:, None]], 1)
        self.stack = torch.where(first[:, None, None, None], f[:, None].expand_as(self.stack), rolled)

    def _inputs(self, recs):
        t = lambda k, dt: torch.from_numpy(np.stack([r[k] for r in recs]).astype(dt)).to(self.dev)  # noqa: E731
        return t('vec', np.float32), t('first', bool), t('critic', np.float32)

    @torch.no_grad()
    def _policy(self, model, critic, recs, h):
        vec, first, priv = self._inputs(recs)
        is_fl = getattr(model, 'arch', 'dmnet') == 'fastloop'
        if is_fl:
            mf = torch.from_numpy(self.match_first).to(self.dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=str(self.dev).startswith('cuda')):
                z, h_out = model.trunk(self.stack[:, None], vec[:, None], h, first[:, None],
                                       match_first=mf[:, None], prev_actions=self.prev_action[:, None])
                z_f = z[:, 0].float()
                logits = model.policy_logits(z[:, 0]).float()
            return logits, critic(z_f, vec, priv), h_out
        z, h_out = model.trunk(self.stack[:, None], vec[:, None], h, first[:, None])
        logits = model.head(z[:, 0])
        return logits, critic(z[:, 0], vec, priv), h_out

    @staticmethod
    def _cl_step_inputs(recs):
        fr = np.stack([r['frame'] for r in recs])[:, None]
        vec = np.stack([r['vec'] for r in recs]).astype(np.float32)
        first = np.array([bool(r['first']) for r in recs], dtype=bool)
        return fr, vec, first

    @torch.no_grad()
    def _collect_corticalloop(self, model, T, weights):
        """[Command] Collect T steps for CorticalLoop via T=1 CUDA Graph, CPU sampling, and uint8 frames."""
        from doomagent.dm.corticalloop_graph import CorticalLoopRolloutGraph, sample_actions_cpu
        N, dev = self.n, self.dev
        model.eval()
        zp = getattr(model, 'zero_plan', False)
        if (
            self._cl_runner is None
            or self._cl_runner.model is not model
            or self._cl_runner.batch_size != N
            or self._cl_runner.num_loops != self.num_loops
            or self._cl_runner.zero_plan != zp
            or self._cl_runner.use_cuda_graph != self.use_cuda_graph
        ):
            if self._cl_runner is not None:
                self._cl_runner.close()
            self._cl_runner = CorticalLoopRolloutGraph(
                model, batch_size=N, num_loops=self.num_loops, zero_plan=zp,
                device=dev, use_cuda_graph=self.use_cuda_graph,
            )
        fbuf = torch.empty((N, T, *self.stack.shape[-2:]), dtype=torch.uint8, device=dev)
        rec = {k: [] for k in REC_KEYS + ('match_first', 'prev_action', 'action', 'logp', 'policy_logp', 'value', 'reward', 'done', 'parts')}
        w = np.array([weights[k] for k in PARTS], np.float32)
        prev_act_cpu = self.prev_action.detach().cpu()
        snaps = []
        seg = int(self.cfg.seg_len) if getattr(self.cfg, 'seg_len', None) else 32
        for t in range(T):
            if t % seg == 0:  # per-window init state for the PPO update recompute (CL only)
                snaps.append(self._cl_runner.state_curr.clone())
            fbuf[:, t] = self.stack[:, -1]
            for k in REC_KEYS:
                rec[k].append(np.stack([r[k] for r in self.recs]))
            rec['match_first'].append(self.match_first.copy())
            rec['prev_action'].append(prev_act_cpu.numpy().copy())
            fr_np, vec_np, first_np = self._cl_step_inputs(self.recs)
            lg_m, lg_ta, lg_f, lg_w, val = self._cl_runner.step(
                fr_np, vec_np, prev_act_cpu, first_np, self.match_first,
            )
            need_sw = [bool(r.get('need_weapon_switch', False)) for r in self.recs]
            action_cpu, lp_cpu, pol_lp_cpu = sample_actions_cpu(
                lg_m, lg_ta, lg_f, lg_w, self.temp, self.min_switch_p, need_sw,
            )
            action = action_cpu.to(dev)
            nxt = self.envs.step(action_cpu.numpy())
            parts = np.stack([r['parts'] for r in nxt])
            rec['action'].append(action_cpu.numpy())
            rec['logp'].append(lp_cpu.numpy())
            rec['policy_logp'].append(pol_lp_cpu.numpy())
            rec['value'].append(val.squeeze(-1).numpy())
            rec['parts'].append(parts)
            r_step = parts @ w
            if self.cluster_novelty is not None and self.cluster_bonus > 0.0:
                r_step = r_step + self.cluster_bonus * self.cluster_novelty.step(fr_np[:, 0], first_np)
            rec['reward'].append(r_step)
            rec['done'].append(np.array([r['done'] for r in nxt], np.float32))
            self.matches += [r['match'] for r in nxt if r['match'] is not None]
            prev_act_cpu = action_cpu
            self.prev_action = action.detach()
            self.match_first = np.array([r['done'] for r in nxt], dtype=bool)
            self._push(nxt)
            self.recs = nxt
        # Probe final step value without advancing persistent rollout state.
        saved_state = self._cl_runner.state_curr.clone()
        fr_last, vec_last, first_last = self._cl_step_inputs(self.recs)
        _, _, _, _, last_val = self._cl_runner.step(
            fr_last, vec_last, prev_act_cpu, first_last, self.match_first,
        )
        self._cl_runner.state_curr.copy_from_(saved_state)
        out = {k: np.stack(v, 1) for k, v in rec.items()}
        out['fbuf'], out['last_value'], out['h0'] = fbuf, last_val.squeeze(-1).to(dev), None
        out['h0_cl'] = snaps
        out['fidx'] = np.stack([stack_index(out['first'][e], 1) for e in range(N)])
        model.train()
        return out

    @torch.no_grad()
    def collect(self, model, critic, T, weights):
        if getattr(model, 'arch', 'dmnet') == 'corticalloop':
            return self._collect_corticalloop(model, T, weights)
        N, S, dev = self.n, self.cfg.stack, self.dev
        model.eval()
        fbuf = torch.empty((N, S - 1 + T) + tuple(self.stack.shape[-2:]), dtype=torch.uint8, device=dev)
        fbuf[:, :S] = self.stack
        rec = {k: [] for k in REC_KEYS + ('match_first', 'prev_action', 'action', 'logp', 'policy_logp', 'value', 'reward', 'done', 'parts')}
        h0 = []
        w = np.array([weights[k] for k in PARTS], np.float32)
        state_sz = getattr(model, 'state_size', None) or (model.gru.state_size if self.memory else 0)
        for t in range(T):
            if t:
                fbuf[:, S - 1 + t] = self.stack[:, -1]
            if self.memory and t % self.cfg.seg_len == 0:  # the state before the window, zeroed at a life start
                if self.h is not None:
                    h0.append(self.h[0].clone())
                elif hasattr(model, 'init_state'):
                    h0.append(model.init_state(N, dev)[0])
                else:
                    h0.append(torch.zeros(N, state_sz, device=dev))
            for k in REC_KEYS:
                rec[k].append(np.stack([r[k] for r in self.recs]))
            rec['match_first'].append(self.match_first.copy())
            rec['prev_action'].append(self.prev_action.cpu().numpy())
            logits, value, self.h = self._policy(model, critic, self.recs, self.h)
            need_sw = [bool(r.get('need_weapon_switch', False)) for r in self.recs]
            action, lp = sample_rollout_actions(logits, self.temp, need_sw, self.min_switch_p)
            policy_lp, _ = log_prob_entropy(logits, action, self.temp)
            a = action.cpu().numpy()
            nxt = self.envs.step(a)
            parts = np.stack([r['parts'] for r in nxt])
            rec['action'].append(a)
            rec['logp'].append(lp.cpu().numpy())
            rec['policy_logp'].append(policy_lp.cpu().numpy())
            rec['value'].append(value.cpu().numpy())
            rec['parts'].append(parts)
            rec['reward'].append(parts @ w)
            rec['done'].append(np.array([r['done'] for r in nxt], np.float32))
            self.matches += [r['match'] for r in nxt if r['match'] is not None]
            self.prev_action = action.detach()
            self.match_first = np.array([r['done'] for r in nxt], dtype=bool)
            self._push(nxt)
            self.recs = nxt
        _, last_value, _ = self._policy(model, critic, self.recs, self.h)
        out = {k: np.stack(v, 1) for k, v in rec.items()}  # (N, T, ...)
        out['fbuf'], out['last_value'] = fbuf, last_value
        out['h0'] = torch.stack(h0, 1) if self.memory else None  # (N, K, 512)
        out['fidx'] = np.stack([stack_index(out['first'][e], S) for e in range(N)])
        model.train()
        return out


def batch_tensors(roll, dev, L):
    # the rollout's steps as windows of L steps: {key: (N * T / L, L, ...)} tensors on the device, the targets of
    # the auxiliary and spatial heads included; per-window 'env' and 'aux_*_ok' flags
    N, T = roll['first'].shape
    K = T // L
    per_env = [step_targets({k: roll[k][e] for k in roll if isinstance(roll[k], np.ndarray)}) for e in range(N)]
    tg = {k: np.stack([p[0][k] for p in per_env]) for k in per_env[0][0]}
    win = lambda x: x.reshape(N * K, L, *x.shape[2:])  # noqa: E731
    out = {k: win(torch.as_tensor(v).to(dev)) for k, v in tg.items()}
    for k, dt in (('vec', torch.float32), ('first', torch.bool), ('match_first', torch.bool),
                  ('prev_action', torch.long), ('critic', torch.float32), ('label', torch.long),
                  ('action', torch.long), ('logp', torch.float32), ('fidx', torch.long)):
        if k in roll:
            out[k] = win(torch.as_tensor(roll[k]).to(dev, dt))
    if 'policy_logp' in roll:
        out['policy_logp'] = win(torch.as_tensor(roll['policy_logp']).to(dev, torch.float32))
    out['env'] = torch.arange(N, device=dev).repeat_interleave(K)
    out['aux_items_ok'] = torch.tensor([p[1] for p in per_env], device=dev).repeat_interleave(K)
    out['aux_depth_ok'] = torch.tensor([p[2] for p in per_env], device=dev).repeat_interleave(K)
    if roll['h0'] is not None:
        out['h0'] = roll['h0'].reshape(N * K, -1)
    if roll.get('h0_cl') is not None:  # CorticalLoop per-window init states, row-major (env, segment)
        from dataclasses import fields as _dc_fields

        from doomagent.dm.corticalloop import CorticalLoopState as _CLS

        snaps = roll['h0_cl']
        out['h0_cl'] = [_CLS(**{f.name: (getattr(snaps[k], f.name)[e:e + 1]
                                         if getattr(snaps[k], f.name) is not None else None)
                                for f in _dc_fields(_CLS)})
                        for e in range(N) for k in range(K)]
    return out


def minibatch(b, idx, fbuf):
    mb = {k: v[idx] for k, v in b.items() if k != 'h0_cl'}
    if 'h0_cl' in b:
        mb['h0_cl'] = [b['h0_cl'][int(i)] for i in idx.tolist()]
    mb['frames'] = fbuf[mb['env'][:, None, None], mb['fidx']]  # (B, L, stack, H, W)
    return mb


def _cat_cl_states(states):
    from dataclasses import fields as _dc_fields

    from doomagent.dm.corticalloop import CorticalLoopState as _CLS

    out = {}
    for f in _dc_fields(_CLS):
        v0 = getattr(states[0], f.name)
        out[f.name] = None if v0 is None else torch.cat([getattr(s, f.name) for s in states], 0)
    return _CLS(**out)


def prior_kl(logits, prior_logits, temp=1.0, skip_weapon=False):
    # KL(policy || start policy) per step, summed over the heads (optionally skipping weapon head)
    kl = 0.0
    for i, (lg, lp) in enumerate(zip(split_logits(logits / temp), split_logits(prior_logits / temp))):
        if skip_weapon and i == 3:
            continue
        a, b = torch.log_softmax(lg, -1), torch.log_softmax(lp, -1)
        kl = kl + (a.exp() * (a - b)).sum(-1)
    return kl


def demo_batches(dirs, cfg, n, dev):
    # an endless stream of the teacher's M1 windows (the BC batch format of dm.train): the PPO update's demonstrations
    from torch.utils.data import DataLoader
    from doomagent.dm.data import MatchSegments, match_files
    ds = MatchSegments(match_files(dirs), cfg.seg_len, cfg.burn_in, cfg.stack, compact=True)
    dl = DataLoader(ds, batch_size=n, shuffle=True, num_workers=2, pin_memory=dev == 'cuda', persistent_workers=True,
                    drop_last=True)
    while True:
        yield from dl


def demo_loss(model, demo, temp, dev):
    # BC on a batch of the teacher's own states, mirrored half of the time like in dm.train (cross-entropy of the
    # policy softmax(logits / temp) to the teacher's labels, burn-in steps masked)
    from doomagent.dm.data import mirror_batch
    from doomagent.dm.train import _device, _to_model
    b = _device(next(demo), dev)
    if torch.rand(()) < 0.5:
        b = mirror_batch(b)
    f, v, a, m = _to_model(b, model.memory, dev)
    if getattr(model, 'arch', 'dmnet') == 'fastloop':
        pa = b['prev_action'].to(dev) if 'prev_action' in b else torch.zeros_like(a)
        if 'prev_action' not in b:
            pa[:, 1:] = a[:, :-1]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=str(dev).startswith('cuda')):
            logits, _ = model(f, v, prev_actions=pa)
            logits = logits.float()
    else:
        logits, _ = model(f, v)
    return bc_loss(logits / temp, a, m)


def update(model, critic, opt_a, opt_c, roll, pc, ks_w, frozen, cfg=DM, extra_losses=None, prior=None, prior_w=0.0,
           demo=None, demo_w=0.0, xray=False, xray_dir=None):
    # one PPO update on a rollout; frozen: the critic only (warm-up); prior: the frozen start model, pulled towards
    # with weight prior_w. Returns mean numbers for the log.
    from doomagent.dm.train import _extra_losses
    extra_losses = extra_losses or _extra_losses
    dev = roll['fbuf'].device
    L = cfg.seg_len
    is_fl = getattr(model, 'arch', 'dmnet') == 'fastloop'
    is_cl = getattr(model, 'arch', 'dmnet') == 'corticalloop'
    rew, val = torch.as_tensor(roll['reward'], device=dev), torch.as_tensor(roll['value'], device=dev)
    done = torch.as_tensor(roll['done'], device=dev)
    adv, ret = gae(rew, val, done, roll['last_value'], pc.gamma, pc.lam)
    b = batch_tensors(roll, dev, L)
    win = lambda x: x.reshape(-1, L)  # noqa: E731
    b['adv'], b['ret'] = win(adv), win(ret)
    n = b['adv'].shape[0]
    sums, count, stop = {}, 0, False
    probe, snap_done = None, False
    if xray and is_fl and not frozen:
        from doomagent.dm.xray import Probe
        probe = Probe(model)
    for _ in range(pc.epochs):
        kls = []
        for idx in torch.randperm(n, device=dev).split(pc.mb_windows):
            mb = minibatch(b, idx, roll['fbuf'])
            h0 = mb['h0'][None].contiguous() if 'h0' in mb else None
            cl_state = _cat_cl_states(mb['h0_cl']) if is_cl and 'h0_cl' in mb else None
            mask = torch.ones_like(mb['first'])
            pa = None
            if is_fl:
                if 'prev_action' in mb:
                    pa = mb['prev_action']
                else:
                    pa = torch.zeros_like(mb['action'])
                    pa[:, 1:] = mb['action'][:, :-1]
            snap = probe is not None and not snap_done
            if snap:
                probe.begin(L - 1, L)  # env 0, the last step; the whole window for std/dead
            with torch.set_grad_enabled(not frozen):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev.type == 'cuda'):
                    if is_fl:
                        z, h_out = model.trunk(mb['frames'], mb['vec'], h0, mb['first'],
                                               match_first=mb.get('match_first'), prev_actions=pa)
                    elif is_cl:
                        h_s1_cl, p_cl, _h_cl, _, _, trk_dm, trk_dt, _trk_aux = model.encode_trunk(
                            mb['frames'], mb['vec'], cl_state, prev_actions=mb.get('prev_action'),
                            first=mb['first'], match_first=mb.get('match_first'), num_loops=pc.num_loops)
                        z = p_cl
                    else:
                        z, h_out = model.trunk(mb['frames'], mb['vec'], h0, mb['first'])
                if is_fl and not frozen and z.requires_grad:
                    z.retain_grad()
            if snap:
                probe.capture_plan(model)
            if is_cl:
                v = model.value(h_s1_cl.detach(), p_cl)[..., 0]
            else:
                v = critic(z.float(), mb['vec'], mb['critic'])
            v_loss = 0.5 * ((v - mb['ret']) ** 2).mean()
            opt_c.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), pc.max_grad)
            opt_c.step()
            parts = dict(v_loss=v_loss.item())
            for k, x in getattr(model, 'last_diag', {}).items():  # v5/v6 memory diagnostics, floats only
                if isinstance(x, float):
                    parts['fl_' + k] = x
                    if k in ('ttt_hot', 'ttt_cold', 'w_hot_norm', 'w_cold_norm', 's_cold_norm', 'alpha_hot',
                             'alpha_cold', 'eta_hot', 'eta_cold', 'plan_pre_std', 'plan_dc_ratio'):
                        parts[k] = x
                    elif k == 'plan_gate_sigmoid':  # the request calls the valve value plan_gate
                        parts['plan_gate'] = x
            if not frozen:
                fut = fut_input(mb['sp_fut_move'], mb['sp_fut_turn']) if model.spatial_on else None
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev.type == 'cuda'):
                    if is_cl:
                        logits = model.decode_logits(h_s1_cl, p_cl, move_actions=mb['action'][..., 0],
                                                     trk_dmove=trk_dm, trk_dturn=trk_dt).float()
                    else:
                        logits, out = model.outputs(z, aux=True, fut=fut)
                        logits = logits.float()
                lp, ent = log_prob_entropy(logits, mb['action'], pc.temp)
                ratio = torch.exp(lp - mb['logp'])
                a = mb['adv']
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - pc.clip, 1 + pc.clip) * a).mean()
                ks, kp = bc_loss(logits / pc.temp, mb['label'], mask)
                if is_cl:  # no PPO aux/spatial losses for CorticalLoop (BC aux already trained)
                    ex, ep = logits.new_zeros(()), {}
                elif pc.no_map_pose:
                    ex, ep = extra_losses(model, out, mb, mask, dev, pc.aux_w, pc.spatial_w, no_map_pose=True)
                else:
                    ex, ep = extra_losses(model, out, mb, mask, dev, pc.aux_w, pc.spatial_w)
                loss = pg - pc.ent * ent.sum(-1).mean() + ks_w * ks + ex
                if pc.ttt_w > 0 and getattr(model, 'last_ttt_loss', None) is not None:
                    loss = loss + pc.ttt_w * model.last_ttt_loss
                if (pc.plan_var_w > 0 or pc.plan_dc_w > 0) and getattr(model, 'last_plan_pre', None) is not None:
                    from doomagent.dm.fastloop_v6 import plan_vicreg_loss
                    pre = model.last_plan_pre  # from this minibatch's trunk, before the prior/demo forwards
                    if pre.shape[0] > 1:
                        lv, ldc = plan_vicreg_loss(pre, pc.plan_var_gamma)
                        loss = loss + pc.plan_var_w * lv + pc.plan_dc_w * ldc
                        parts['loss_var'], parts['loss_dc'] = float(lv.detach()), float(ldc.detach())
                if prior is not None:
                    with torch.no_grad():
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev.type == 'cuda'):
                            if is_cl:
                                ph, pp_cl, _pst, _pz, _pm, pdm, pdt, _paux = prior.encode_trunk(
                                    mb['frames'], mb['vec'], cl_state, prev_actions=mb.get('prev_action'),
                                    first=mb['first'], match_first=mb.get('match_first'),
                                    num_loops=pc.num_loops)
                                pl = prior.decode_logits(ph, pp_cl, move_actions=mb['action'][..., 0],
                                                         trk_dmove=pdm, trk_dturn=pdt).float()
                            else:
                                zp, _ = (prior.trunk(mb['frames'], mb['vec'], h0, mb['first'],
                                                     match_first=mb.get('match_first'), prev_actions=pa)
                                         if is_fl else prior.trunk(mb['frames'], mb['vec'], h0, mb['first']))
                                pl = prior.policy_logits(zp).float()
                    pk = prior_kl(logits, pl, pc.temp, skip_weapon=pc.weapon_switch_w > 0.0).mean()
                    loss = loss + prior_w * pk
                    parts['prior_kl'] = pk.item()
                if demo is not None and demo_w > 0:
                    dl, dp = demo_loss(model, demo, pc.temp, dev)
                    loss = loss + demo_w * dl
                    parts.update(demo_ce=dp['ce'], demo_acc=dp['acc'])
                opt_a.zero_grad()
                loss.backward()
                if is_fl:
                    parts['ttt_loss'] = model.last_diag.get('ttt_loss', 0.0)
                    parts['w_norm'] = model.last_diag.get('w_norm', 0.0)
                    parts['plan_std'] = model.last_diag.get('plan_std', 0.0)
                    if z.grad is not None:
                        d_plan = getattr(model, 'd_fast', None) or getattr(model, 'd_plan', 0)
                        g_h = float(z.grad[..., :model.hidden].float().norm().item())
                        g_p = float(z.grad[..., model.hidden:model.hidden + d_plan].float().norm().item())
                        parts['grad_ratio'] = g_p / max(g_h, 1e-12)
                if snap:
                    from doomagent.dm.xray import save_train_snapshot
                    save_train_snapshot(xray_dir, model, probe, mb['frames'], 0, parts, h=h_out, mode='PPO TRAIN')
                    probe.end()
                    probe.close()
                    snap_done = True
                nn.utils.clip_grad_norm_(model.parameters(), pc.max_grad)
                opt_a.step()
                with torch.no_grad():
                    # Measure KL against the unmixed rollout policy (not behavior mix) for early_stop.
                    lr_ = lp - mb.get('policy_logp', mb['logp'])
                    kl = ((torch.exp(lr_) - 1) - lr_).mean().item()
                kls.append(kl)
                parts.update(pg=pg.item(), kl=kl, clipfrac=((ratio - 1).abs() > pc.clip).float().mean().item(),
                             ks=kp['ce'], agree=kp['acc'], aux=ep.get('aux', 0.0), spatial=ep.get('spatial', 0.0),
                             **{f'agree_{h}': kp[f'acc_{h}'] for h in HEADS},
                             **{f'ent_{h}': ent[..., i].mean().item() for i, h in enumerate(HEADS)})
            for k, x in parts.items():
                sums[k] = sums.get(k, 0.0) + x
            count += 1
        if kls and np.mean(kls) > pc.target_kl:
            stop = True
            break
    out = {k: x / max(count, 1) for k, x in sums.items()}
    with torch.no_grad():
        out['explained_var'] = float(1 - torch.var(ret - val) / (torch.var(ret) + 1e-8))
    out['early_stop'] = stop
    return out


def policy_param_groups(model, plan_gate_lr_mult=50.0):
    # the plan valve has its own Adam group so it can open on the shared policy lr; every group carries lr_mult
    # so the LR schedule can scale all of them by their own base
    others, gate = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (gate if name == 'plan_gate' else others).append(p)
    groups = [dict(params=others, lr_mult=1.0)]
    if gate:
        groups.append(dict(params=gate, lr_mult=float(plan_gate_lr_mult)))
    return groups


def schedule(pc, step):
    # (policy lr, kickstarting weight, prior weight) at this env step; all start after the warm-up
    p = min(max(step - pc.warmup, 0) / max(pc.steps - pc.warmup, 1), 1.0)
    k = min(max(step - pc.warmup, 0) / max(pc.ks_steps, 1), 1.0)
    q = min(max(step - pc.warmup, 0) / pc.prior_steps, 1.0) if pc.prior_steps > 0 else p
    return (pc.lr * (1 - (1 - pc.lr_end) * p), pc.ks + (pc.ks_end - pc.ks) * k, pc.prior + (pc.prior_end - pc.prior) * q,
            pc.demo + (pc.demo_end - pc.demo) * p)


def evaluate(model, plan, cfg, workers, num_loops=4):
    # the policy by argmax on the plan, through the same evaluate_plan as E4-E5
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    res = evaluate_plan(plan, DMChooser(state, model.memory, cfg, num_loops=num_loops), cfg, workers=workers)
    score, per = val_score(res)
    s = summarize(res)
    return dict(val_score=score, per_variant=per, frags=s['frags'], kd_total=s['kd_total'],
                path=s['path']['mean'], stuck_share=s['stuck_share']['mean'], first_share=s['first_share'])


def match_numbers(matches):
    # means over the training matches finished since the last row
    if not matches:
        return {}
    out = dict(matches=len(matches))
    for k in ('frags', 'deaths', 'best_bot', 'stuck_share'):
        out['m_' + k] = float(np.mean([m[k] for m in matches]))
    for k in PARTS:
        out['m_part_' + k] = float(np.mean([m['parts'][k] for m in matches]))
    return out


def _atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _effective_reward(pc, reward):
    """Query: merge base REWARD, behavioral weights from PPOCfg, and explicit reward overrides."""
    shaping = dict(
        dmg_taken=-pc.dmg_taken_w, weapon_switch=pc.weapon_switch_w, weak_weapon=-pc.weak_weapon_w,
        medkit_low=pc.medkit_low_w, medkit_mid=0.08 if pc.medkit_low_w > 0.0 else 0.0,
        medkit_search=pc.medkit_search_w, medkit_high=-pc.medkit_high_pen,
        medkit_approach=-0.008 if pc.medkit_high_pen > 0.0 else 0.0,
        chase_find=pc.chase_find_w, chase_kill=pc.chase_kill_w,
        rapid_hit=pc.rapid_hit_w, rapid_kill=3.0 * pc.rapid_hit_w, hesitate=-pc.hesitate_w,
        osc=-pc.osc_w, turn_smooth=-pc.turn_smooth_w,
        strong_hit=pc.strong_hit_w, strong_kill=pc.strong_kill_w,
    )
    return {**REWARD, **shaping, **(reward or {})}


def freeze_parent_params(model) -> list[str]:
    """[Command] Tracker stage 2: train only the escape residual (trk_res) + value_head."""
    trainable = []
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith('trk_res.') or n.startswith('value_head.'))
        if p.requires_grad:
            trainable.append(n)
    return trainable


def run(out, init, pc=PPOCfg(), reward=None, cfg=DM, plan=None, envs=None, variants=None, arch='dmnet',
        plan_gate=False, decoupled_plan=False, d_fast=None, fastloop_v6=False):
    # PPO from init (a save_model .pt; None: a fresh M1 with every head, PPO from scratch) into folder out;
    # restarts from out/state.pt if it is there. plan: the evaluation plan (val_plan; [] for none)
    reward = _effective_reward(pc, reward)
    cfg = replace(cfg, depth=True)  # the coarse depth target
    os.makedirs(out, exist_ok=True)
    dev = pick_device()
    torch.manual_seed(pc.seed)
    torch.backends.cudnn.benchmark = True
    if decoupled_plan or fastloop_v6:
        from doomagent.dm.model import init_from
        ref = load_model(init, cfg) if init else None
        v6 = fastloop_v6 or getattr(ref, 'arch_version', 0) == 6
        if v6:
            from doomagent.dm.fastloop_v6 import FastLoopNetV6
            no_plan_bias = pc.no_plan_bias or getattr(ref, 'no_plan_bias', False)
            model = FastLoopNetV6(cfg, aux=True, spatial=True, hidden=ref.hidden if ref else 512,
                                  d_hot=getattr(ref, 'd_hot', 64), d_cold=getattr(ref, 'd_cold', 128),
                                  d_plan=getattr(ref, 'd_plan', 128),
                                  n_branches=ref.planner.n_branches if ref else 8,
                                  pool=ref.pool_kind if ref else 'flatten',
                                  no_plan_bias=no_plan_bias).to(dev)
        else:
            from doomagent.dm.fastloop import FastLoopNet
            model = FastLoopNet(cfg, aux=True, spatial=True, hidden=ref.hidden if ref else 512,
                                d_fast=d_fast or (ref.d_fast if ref else 64),
                                n_branches=ref.planner.n_branches if ref else 8,
                                pool=ref.pool_kind if ref else 'flatten',
                                plan_gate_on=True, decoupled_plan=True).to(dev)
        if ref is not None:
            init_from(model, ref.state_dict())
    elif init:
        model = load_model(init, cfg, lora_r=pc.lora_r).to(dev)
        if arch == 'fastloop' and plan_gate and not getattr(model, 'plan_gate_on', False):
            from doomagent.dm.fastloop import FastLoopNet
            from doomagent.dm.model import init_from
            gated = FastLoopNet(cfg, aux=True, spatial=True, plan_gate_on=True).to(dev)
            init_from(gated, model.state_dict())  # old v3/v3b weights, fresh gate near zero
            model = gated
    elif arch == 'fastloop':
        from doomagent.dm.fastloop import FastLoopNet
        model = FastLoopNet(cfg, aux=True, spatial=True, plan_gate_on=plan_gate).to(dev)
    else:
        model = DMNet(cfg, memory=True, aux=True, spatial=True).to(dev)
    # Disable modality dropout during PPO so rollout collection (eval) and update (train) match.
    if hasattr(model, 'modality_dropout'):
        model.modality_dropout = 0.0
    if hasattr(model, 's1_logit_drop_p'):
        model.s1_logit_drop_p = 0.0  # PPO logp recompute must match collect (no S1 logit dropout)
    if getattr(model, 'arch', '') == 'fastloop':
        model.plan_drop = pc.plan_drop
        model.random_loops = False  # v5 PPO: fixed K in collect() and update(), so old/new logp match
        model.num_loops_eval = pc.num_loops
    _z_dim = getattr(model, 'z_dim', None)
    if _z_dim is None:
        _z_dim = model.loop.d if hasattr(model, 'loop') else model.head.in_features
    critic = Critic(_z_dim).to(dev)
    prior = None
    if init and pc.prior > 0:
        prior = load_model(init, cfg).to(dev).eval()
        prior.requires_grad_(False)
        if hasattr(prior, 'num_loops_eval'):
            prior.num_loops_eval = pc.num_loops
    if pc.unfreeze_s1:
        partial_unfreeze_system1(model, pc.unfreeze_s1, unfreeze_s2=pc.unfreeze_s2)
    elif pc.freeze_system1 and hasattr(model, 'freeze_system1'):
        frozen_names = model.freeze_system1()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f'freeze_system1: froze {len(frozen_names)} groups; trainable {n_train}/{n_all}', flush=True)
    if pc.freeze_parent:
        assert not pc.freeze_system1, '--freeze-parent and --freeze-system1 are mutually exclusive'
        _names = freeze_parent_params(model)
        _n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _n_all = sum(p.numel() for p in model.parameters())
        print(f'freeze_parent: trainable {_n_train}/{_n_all} ({len(_names)} tensors: trk_res + value_head)', flush=True)
    opt_a = torch.optim.Adam(policy_param_groups(model, pc.plan_gate_lr_mult), lr=pc.lr)
    _critic_params = model.value_head.parameters() if getattr(model, 'arch', '') == 'corticalloop' else critic.parameters()
    opt_c = torch.optim.Adam(_critic_params, lr=pc.critic_lr)
    state_path = os.path.join(out, 'state.pt')
    step, best, last_eval, last_ckpt = 0, -math.inf, None, 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=dev, weights_only=True)
        target = model.state_dict()  # v6 <-> v6.1: the plan biases may appear or disappear
        sd = {k: v for k, v in st['model'].items() if k in target and v.shape == target[k].shape}
        if len(sd) != len(st['model']):
            print(f'resume: dropped {len(st["model"]) - len(sd)} keys that v6.1 does not have', flush=True)
        model.load_state_dict(sd, strict=False)
        critic.load_state_dict(st['critic'])
        try:
            opt_a.load_state_dict(st['opt_a'])
        except ValueError:  # v5 state.pt had one param group; keep the model, drop stale Adam moments
            print('optimizer state reset: param groups changed', flush=True)
        opt_c.load_state_dict(st['opt_c'])
        step, best, last_eval = st['step'], st['best'], st['last_eval']
        last_ckpt = step
        print(f'resumed at step {step}', flush=True)
    variants = [BASE] + load_variants('train', VARIANTS_DIR) if variants is None else list(variants)
    assert all(v.name != 'newmap_map05' and getattr(v, 'doom_map', '') != 'map05' for v in variants), 'map05 is OOD'
    with open(os.path.join(out, 'config.json'), 'w') as fh:
        json.dump(dict(init=init, ppo=asdict(pc), reward=reward, parts=PARTS, memory=model.memory,
                       aux=model.aux_on, spatial=model.spatial_on, seg_len=cfg.seg_len,
                       decoupled_plan=getattr(model, 'decoupled_plan', False), d_fast=getattr(model, 'd_fast', None),
                       fastloop_v6=getattr(model, 'arch_version', 0) == 6,
                       variants=[v.name for v in variants]), fh, indent=1)
    plan = val_plan() if plan is None else plan
    log_path = os.path.join(out, 'log.jsonl')

    def log(row):
        print(json.dumps(row), flush=True)
        with open(log_path, 'a') as fh:
            fh.write(json.dumps(row) + '\n')

    def save_state():
        _atomic_save(dict(model=model.state_dict(), critic=critic.state_dict(), opt_a=opt_a.state_dict(),
                          opt_c=opt_c.state_dict(), step=step, best=best, last_eval=last_eval), state_path)

    def eval_now():
        nonlocal best, last_eval
        last_eval = step
        if not plan:
            return
        torch.cuda.empty_cache()
        t0 = time.time()
        ecfg = replace(cfg, depth=False, cheats=False)  # evaluation as always: no depth buffer, no teleports
        row = dict(kind='eval', step=step, **evaluate(model, plan, ecfg, pc.eval_workers, pc.num_loops),
                   minutes=(time.time() - t0) / 60)
        save_model(model, os.path.join(out, f'step_{step // 1000:05d}k.pt'))
        if row['val_score'] > best:
            best = row['val_score']
            save_model(model, os.path.join(out, 'best.pt'))
        row['best'] = best
        log(row)

    if last_eval is None:  # before any update: the start's level, best.pt can never be below it
        eval_now()
        save_state()
    live = None
    if pc.live and envs is None:
        from doomagent.dm.livetap import LIVE_DIR, write_plan
        from doomagent.dm.rlenv import match_steps
        live = LIVE_DIR
        write_plan(f'{os.path.basename(os.path.normpath(out))} · обучение PPO', out,
                   (pc.steps - step) // match_steps(cfg), kind='ppo')
    envs = envs or ProcEnvs(pc.n_envs, replace(cfg, cheats=pc.warp_p > 0), variants,
                            tuple(range(pc.collector_seed, pc.collector_seed + 1000)), pc.seed + step,
                            pc.base_share, live, pc.warp_p, map_pose=not pc.no_map_pose,
                            region_once=pc.region_once, medkit_search_w=pc.medkit_search_w)
    novelty = ClusterNovelty(k=pc.cluster_k) if pc.cluster_bonus > 0.0 else None
    if novelty is not None:
        print(f'cluster_novelty: k={pc.cluster_k} coef={pc.cluster_bonus}', flush=True)
    col = Collector(envs, pc.n_envs, cfg, dev, model.memory, pc.temp,
                    min_switch_p=0.20 if pc.weapon_switch_w > 0.0 else 0.0,
                    use_cuda_graph=pc.cuda_graph, num_loops=pc.num_loops,
                    cluster_novelty=novelty, cluster_bonus=pc.cluster_bonus)
    demo = demo_batches(list(pc.demo_dirs), cfg, pc.demo_windows, dev) if pc.demo_dirs else None
    t_start, s_start = time.time(), step
    try:
        while step < pc.steps:
            lr, ks_w, prior_w, demo_w = schedule(pc, step)
            for g in opt_a.param_groups:
                g['lr'] = lr * g.get('lr_mult', 1.0)
            frozen = step < pc.warmup
            t0 = time.time()
            roll = col.collect(model, critic, pc.horizon, reward)
            t1 = time.time()
            xn = bool(pc.xray_every) and (step // (pc.n_envs * pc.horizon)) % pc.xray_every == 0
            u = update(model, critic, opt_a, opt_c, roll, pc, ks_w, frozen, cfg, prior=prior, prior_w=prior_w, demo=demo,
                       demo_w=demo_w, xray=xn, xray_dir=out)
            step += pc.n_envs * pc.horizon
            parts = roll['parts'].reshape(-1, N_PARTS).mean(0)
            row = dict(kind='update', step=step, phase='warmup' if frozen else 'ppo', lr=lr, ks_w=ks_w, prior_w=prior_w,
                       demo_w=demo_w if demo is not None else 0.0,
                       collect_s=t1 - t0, update_s=time.time() - t1,
                       fps=(step - s_start) / (time.time() - t_start), reward=float(roll['reward'].mean()),
                       vram_gb=torch.cuda.max_memory_allocated() / 1e9 if str(dev).startswith('cuda') else 0.0,
                       **{'step_' + k: float(x) for k, x in zip(PARTS, parts)}, **u, **match_numbers(col.matches))
            col.matches = []
            log(row)
            if step - last_eval >= pc.eval_every or step >= pc.steps:
                eval_now()
            if step // pc.latest_every != (step - pc.n_envs * pc.horizon) // pc.latest_every:
                save_model(model, os.path.join(out, 'latest.pt'))
            if step - last_ckpt >= pc.ckpt_every or step >= pc.steps:
                save_state()
                save_model(model, os.path.join(out, f'step_{step // 1000:05d}k.pt'))
                last_ckpt = step
    finally:
        col.close()
        envs.close()
    return os.path.join(out, 'best.pt')


def local_envs(n, cfg, variants, seeds, env_factory=None, teacher_factory=None, base_share=0.5):
    # Runners in this process (tests): env_factory(cfg, variant), teacher_factory() for each
    return LocalEnvs([Runner(cfg, variants, seeds, i, base_share, env_factory,
                             teacher_factory() if teacher_factory else None) for i in range(n)])
