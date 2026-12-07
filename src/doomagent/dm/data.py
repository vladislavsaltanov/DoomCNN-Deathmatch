import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from doomagent.dm.actions import MOVE_MIRROR, TURN_MIRROR
from doomagent.dm.auxtargets import (AUX_SIZES, DEPTH_SHAPE, ENEMY_X_BINS, ITEM_KINDS, heading_bin,
                                     pos_cell, pose_targets_valid)
from doomagent.dm.config import DM
from doomagent.dm.corticalloop_ops import compute_bc_sample_weights, future_action_targets
from doomagent.dm.spatial import GOAL_BINS, MAP_N, MOTION_MIRROR, ODO_K, ego_horizons, ego_targets, spatial_targets

MOVE_T, TURN_T = torch.tensor(MOVE_MIRROR), torch.tensor(TURN_MIRROR)
ODO_T, FUT_T = torch.tensor(np.tile(MOTION_MIRROR, len(ODO_K))), torch.tensor(MOTION_MIRROR)


def life_starts(first):
    # for every step, the index of the step that started its life
    idx = np.where(np.asarray(first, bool), np.arange(len(first)), 0)
    return np.maximum.accumulate(idx)


def stack_at(frames, t, start, stack=4):
    # same rule as DeathmatchEnv: oldest..newest, padded with the first frame of the life
    return frames[[max(t - j, start) for j in range(stack - 1, -1, -1)]]


def windows(first, seg_len=32, burn_in=8):
    # M1 windows inside lives: starts every seg_len - burn_in steps; a window that starts a life
    # has an exact zero memory and trains on all its steps, the others warm up for burn_in steps,
    # so every step is in exactly one window's loss
    first = np.asarray(first, bool)
    starts = list(np.flatnonzero(first)) + [len(first)]
    out = []
    for a, b in zip(starts, starts[1:]):
        s = a
        while s < b:
            lf = s if s == a else s + burn_in
            e = min(s + seg_len, b)
            if lf >= e:
                break
            out.append((s, e, lf))
            s += seg_len - burn_in
    return out


def match_files(dirs):
    return [p for d in dirs for p in sorted(glob.glob(os.path.join(d, 'ep_*.npz')))]


def split_holdout(dirs, share=0.05):
    # the last files of the first dir are held out for offline loss, accuracy and confusion
    first = sorted(glob.glob(os.path.join(dirs[0], 'ep_*.npz')))
    k = max(1, int(len(first) * share)) if len(first) >= 2 else 0
    hold = first[len(first) - k:] if k else []
    return [p for p in match_files(dirs) if p not in set(hold)], hold


def _aux(z):
    # targets of the auxiliary heads (dm.auxtargets); files recorded before them have none of the
    # per-step targets (-1 and not-ok), the map cell and heading come from the pose every file has
    T = len(z['actions'])
    pose = z['pose']
    on_map = pose_targets_valid(z['variant']) if 'variant' in z.files else True
    a = dict(aux_enemy=z['bot_visible'].astype(np.float32),
             aux_x=z['enemy_x'].astype(np.int64) if 'enemy_x' in z.files else np.full(T, -1, np.int64),
             aux_pos=np.array([pos_cell(x, y) for x, y in pose[:, :2]] if on_map else [-1] * T, np.int64),
             aux_head=np.array([heading_bin(h) for h in pose[:, 2]] if on_map else [-1] * T, np.int64))
    a['items_ok'] = 'items' in z.files
    a['aux_items'] = z['items'].astype(np.float32) if a['items_ok'] else np.zeros((T, len(ITEM_KINDS)), np.float32)
    a['depth_ok'] = 'depth' in z.files
    a['aux_depth'] = z['depth'].reshape(T, -1) if a['depth_ok'] else np.zeros((T, AUX_SIZES['depth']), np.uint8)
    return a


AUX_STEP = ('aux_enemy', 'aux_x', 'aux_pos', 'aux_head', 'aux_items')
# per-step targets of the spatial heads (dm.spatial); the depth after the next steps is read at its index
SP_STEP = ('sp_map', 'sp_map_ok', 'sp_odo', 'sp_odo_ok', 'sp_fut', 'sp_fut_ok', 'sp_fut_move', 'sp_fut_turn',
           'sp_goal_dir', 'sp_goal_dist', 'sp_mode')


class _Matches(Dataset):
    # labels in RAM; frames through memmaps opened lazily in each loader process
    def __init__(self, files, stack, k_future=0, event_weights=False):
        self.stack, self.files, self._mm = stack, list(files), {}
        self.k_future, self.event_weights = int(k_future), bool(event_weights)
        self.eps = []
        for p in self.files:
            with np.load(p) as z:  # deterministic handle close; the loaded label arrays stay in RAM
                executed = z['executed'] if 'executed' in z.files else z['actions']
                ep = dict(actions=z['actions'], executed=executed, vec=z['vec'].astype(np.float32),
                          first=z['first'], starts=life_starts(z['first']), pose=np.asarray(z['pose'], np.float64),
                          **_aux(z),
                          **spatial_targets(z))
                if self.k_future > 0:
                    ep['fut_act'], ep['fut_ok'] = future_action_targets(z['actions'], z['first'], k=self.k_future)
                if self.event_weights:
                    ep['sample_weight'] = compute_bc_sample_weights(
                        z['first'], executed, z['pose'], z['stats'], z['counters'], z['bot_visible'], z['weapon']
                    )
                self.eps.append(ep)

    def __getstate__(self):
        return dict(self.__dict__, _mm={})

    def _spatial(self, e, ts):
        # the spatial targets of steps ts as float32 / int64 / bool arrays
        out = {k: e[k][ts] for k in SP_STEP}
        out['sp_map'] = out['sp_map'].astype(np.float32)
        out['sp_fut_depth'] = e['aux_depth'][e['sp_fut_idx'][ts]].astype(np.float32) / 255.0
        out['sp_fut_depth_ok'] = out['sp_fut_ok'] & e['depth_ok']
        return out

    def _frames(self, i):
        if i not in self._mm:
            self._mm[i] = np.load(self.files[i][:-4] + '.frames.npy', mmap_mode='r')
        return self._mm[i]


class MatchSteps(_Matches):
    # M0: one sample per step
    def __init__(self, files, stack=DM.stack):
        super().__init__(files, stack)
        self.index = [(i, t) for i, e in enumerate(self.eps) for t in range(len(e['actions']))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, t = self.index[k]
        e = self.eps[i]
        frames = np.ascontiguousarray(stack_at(self._frames(i), t, e['starts'][t], self.stack))
        out = dict(frames=torch.from_numpy(frames), vec=torch.from_numpy(e['vec'][t]),
                   action=torch.from_numpy(e['actions'][t].astype(np.int64)), loss=True,
                   aux_depth=torch.from_numpy(e['aux_depth'][t].astype(np.float32) / 255.0),
                   aux_items_ok=e['items_ok'], aux_depth_ok=e['depth_ok'])
        out.update({k: torch.as_tensor(e[k][t]) for k in AUX_STEP})
        out.update({k: torch.as_tensor(np.asarray(v)) for k, v in self._spatial(e, t).items()})
        return out


class MatchSegments(_Matches):
    # M1: one window of seg_len steps inside a life, padded at the end. compact: instead of the (L, stack)
    # frames, the window's L + stack - 1 distinct frames 'uframes' and the stack indices 'fidx' into them
    # (expand_frames), a quarter of the reading, copying and augmenting. ego: also the egocentric memory targets
    # (dm.spatial.ego_targets) of every step, from the window's own poses
    def __init__(self, files, seg_len=DM.seg_len, burn_in=DM.burn_in, stack=DM.stack, compact=False, ego=False,
                 k_future=0, event_weights=False):
        super().__init__(files, stack, k_future=k_future, event_weights=event_weights)
        self.seg_len, self.compact, self.ego, self.burn_in = seg_len, compact, ego, burn_in
        if ego:
            ego_horizons(seg_len, burn_in)
        self.index = [(i, s, e, lf) for i, ep in enumerate(self.eps)
                      for s, e, lf in windows(ep['first'], seg_len, burn_in)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s, e, lf = self.index[k]
        return self.sample(i, s, e, lf)

    def sample(self, i, s, e, lf):
        # one chunk [s, e) of match i; lf is the first supervised step (a window's burn-in ends there)
        ep, fr, L = self.eps[i], self._frames(i), self.seg_len
        out = self._compact(fr, ep['starts'][s], s, e) if self.compact else \
            dict(frames=torch.from_numpy(self._stacked(fr, ep['starts'], s, e)))
        vec = np.zeros((L, ep['vec'].shape[1]), np.float32)
        vec[:e - s] = ep['vec'][s:e]
        action = np.zeros((L, ep['actions'].shape[1]), np.int64)
        action[:e - s] = ep['actions'][s:e]
        valid = np.arange(L) < e - s
        loss = valid & (np.arange(L) >= lf - s)
        first = np.zeros(L, bool)
        first[:e - s] = ep['first'][s:e]
        prev = np.zeros((L, ep['actions'].shape[1]), np.int64)
        prev_src = ep.get('executed', ep['actions'])  # the action actually played, not the teacher's label
        if s > 0:
            prev[0] = prev_src[s - 1]  # the real action before the chunk, for W_t's k_prev
        prev[1:e - s] = prev_src[s:e - 1]
        out.update(vec=torch.from_numpy(vec), action=torch.from_numpy(action), loss=torch.from_numpy(loss),
                   valid=torch.from_numpy(valid), first=torch.from_numpy(first),
                   prev_action=torch.from_numpy(prev), aux_items_ok=ep['items_ok'], aux_depth_ok=ep['depth_ok'])
        for k in AUX_STEP + ('aux_depth',):
            src = ep[k][s:e]
            pad = np.full((L,) + src.shape[1:], -1 if src.dtype == np.int64 else 0, src.dtype)
            pad[:e - s] = src
            out[k] = torch.from_numpy(pad.astype(np.float32) / 255.0 if k == 'aux_depth' else pad)
        for k, src in self._spatial(ep, np.arange(s, e)).items():
            pad = np.full((L,) + src.shape[1:], -1 if src.dtype == np.int64 else 0, src.dtype)
            pad[:e - s] = src
            out[k] = torch.from_numpy(pad)
        if self.ego:
            for k, src in ego_targets(ep['pose'][s:e], self.seg_len, self.burn_in).items():
                pad = np.zeros((L,) + src.shape[1:], src.dtype)
                pad[:e - s] = src
                out[k] = torch.from_numpy(pad)
        if 'fut_act' in ep:
            fa = np.zeros((L,) + ep['fut_act'].shape[1:], np.int64)
            fok = np.zeros((L,) + ep['fut_ok'].shape[1:], bool)
            fa[:e - s], fok[:e - s] = ep['fut_act'][s:e], ep['fut_ok'][s:e]
            out['fut_act'], out['fut_ok'] = torch.from_numpy(fa), torch.from_numpy(fok)
        if 'sample_weight' in ep:
            sw = np.zeros(L, np.float32)
            sw[:e - s] = ep['sample_weight'][s:e]
            out['sample_weight'] = torch.from_numpy(sw)
        return out

    def _stacked(self, fr, starts, s, e):
        frames = np.zeros((self.seg_len, self.stack) + fr.shape[1:], np.uint8)
        for j in range(e - s):
            frames[j] = stack_at(fr, s + j, starts[s + j], self.stack)
        return frames

    def _compact(self, fr, start, s, e):
        # uframes[u] is the frame of step s - (stack - 1) + u (the life's first frame before it starts, zeros
        # after the window); step j's stack is uframes[j:j + stack], a padded step's points at the last zeros
        L, S = self.seg_len, self.stack
        base = s - (S - 1)
        lo = max(base, start)
        uf = np.zeros((L + S - 1,) + fr.shape[1:], np.uint8)
        uf[lo - base:e - base] = fr[lo:e]
        uf[:lo - base] = uf[lo - base]
        idx = np.full((L, S), L + S - 2, np.int64)
        idx[:e - s] = np.arange(e - s)[:, None] + np.arange(S)
        return dict(uframes=torch.from_numpy(uf), fidx=torch.from_numpy(idx))


def dir_weights(ds, weights):
    # one sampling weight per item of ds: {folder: weight} by the folder of the item's match file, 1 for the others
    w = {os.path.normpath(d): float(x) for d, x in weights.items()}
    per_file = [w.get(os.path.normpath(os.path.dirname(p)), 1.0) for p in ds.files]
    return torch.tensor([per_file[it[0]] for it in ds.index], dtype=torch.double)


class SequentialMatchLoader(MatchSegments):
    """v5 BC/DAgger: whole matches in order, seg_len chunks, h carried by the training loop.

    A fixed weighted schedule is split into groups of `bs` lanes; every lane plays one match from chunk 0
    to the end, so W_t and the RGLRU state live across chunks and only match_first=1 resets them. The flip
    is chosen per match, never per chunk, so a mirrored match stays mirrored for its whole length. The loop
    gets h_out.detach() between chunks; a group starts from the model's init state.
    """

    def __init__(self, files, seg_len=DM.seg_len, stack=DM.stack, bs=16, dir_weights=None, seed=0,
                 compact=True, k_future=0, event_weights=False, hflip=True):
        super().__init__(files, seg_len, 0, stack, compact=compact, k_future=k_future, event_weights=event_weights)
        self.bs, self.hflip = bs, bool(hflip)
        self.schedule = self._schedule(dir_weights, seed)
        self.groups = [self.schedule[i:i + bs] for i in range(0, len(self.schedule), bs)]
        self.n_batches = sum(max(self._n_chunks(m) for m in g) for g in self.groups)

    def _schedule(self, weights, seed):
        # largest-remainder allocation: a dir weight W gives its matches W occurrences per epoch
        w = {os.path.normpath(d): float(x) for d, x in (weights or {}).items()}
        raw = np.array([w.get(os.path.normpath(os.path.dirname(p)), 1.0) for p in self.files], np.float64)
        target = max(1, int(round(raw.sum())))
        alloc = raw / raw.sum() * target
        count = np.floor(alloc).astype(np.int64)
        rest = target - int(count.sum())
        if rest:
            count[np.argsort(-(alloc - count))[:rest]] += 1
        sched = np.repeat(np.arange(len(self.files)), count)
        np.random.default_rng(seed).shuffle(sched)
        return sched.tolist()

    def _n_chunks(self, i):
        return max(1, -(-len(self.eps[i]['actions']) // self.seg_len))

    def release(self):
        # Drop the per-file frame maps; the next epoch (or weighted repeat) reopens them lazily. Keeps the
        # process from holding every match's pages mapped for the whole 8-epoch run.
        self._mm.clear()

    def _chunk(self, i, c, flip):
        s = c * self.seg_len
        e = min(s + self.seg_len, len(self.eps[i]['actions']))
        out = self.sample(i, s, e, s)
        first = torch.zeros(self.seg_len, dtype=torch.bool)
        first[0] = c == 0  # only the match's first step resets W_t
        out['match_first'] = first
        if flip:  # one decision per match, applied to every chunk of it
            b = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in out.items()}
            out = {k: v[0] for k, v in mirror_batch(b).items()}
        return out

    @staticmethod
    def _sample(chunk):
        # one sample as tensors (Python bools become 0-dim tensors) so default_collate can stack it
        return {k: (v if torch.is_tensor(v) else torch.tensor(v)) for k, v in chunk.items()}

    @staticmethod
    def _flip_sample(chunk):
        b = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in chunk.items()}
        return {k: v[0] for k, v in mirror_batch(b).items()}

    def epoch(self, seed):
        rng = np.random.default_rng(seed)
        for g in self.groups:
            flips = [bool(rng.random() < 0.5) if self.hflip else False for _ in g]
            n = max(self._n_chunks(m) for m in g)
            last = [self._chunk(m, self._n_chunks(m) - 1, False) for m in g]
            try:
                for c in range(n):
                    lanes = []
                    for j, (m, flip) in enumerate(zip(g, flips)):
                        if c < self._n_chunks(m):
                            z = self._chunk(m, c, False)
                            if flip:  # one decision per match, applied to every chunk of it
                                z = self._flip_sample(z)
                        else:  # this lane's match ended: keep the batch shape, supervise nothing
                            z = dict(last[j])
                            if flip:
                                z = self._flip_sample(z)
                            z['loss'] = torch.zeros_like(z['loss'])
                            z['valid'] = torch.zeros_like(z['valid'])
                            z['first'] = torch.zeros_like(z['first'])
                            z['match_first'] = torch.zeros_like(z['match_first'])
                            if 'sample_weight' in z:
                                z['sample_weight'] = torch.zeros_like(z['sample_weight'])
                            if 'fut_ok' in z:
                                z['fut_ok'] = torch.zeros_like(z['fut_ok'])
                        lanes.append(self._sample(z))
                    yield default_collate(lanes)
            finally:  # a finished group is never revisited in this epoch: drop its maps (~1.2 GB per 16)
                for m in g:
                    self._mm.pop(m, None)


def expand_frames(b):
    # the (B, L, stack, H, W) frames of a batch, gathered from a compact one's uframes by fidx
    if 'uframes' not in b:
        return b['frames']
    u = b['uframes']
    return u[torch.arange(u.shape[0], device=u.device)[:, None, None], b['fidx']]


def mirror_batch(b):
    # a horizontally flipped batch: frames flipped, left and right moves swapped, turns negated
    out = dict(b)
    key = 'uframes' if 'uframes' in b else 'frames'
    out[key] = torch.flip(b[key], dims=[-1])
    a = b['action'].clone()
    a[..., 0] = MOVE_T.to(a.device)[a[..., 0]]
    a[..., 1] = TURN_T.to(a.device)[a[..., 1]]
    out['action'] = a
    if 'prev_action' in b:  # v5 sequential chunks carry the action across the chunk boundary
        p = b['prev_action'].clone()
        p[..., 0] = MOVE_T.to(p.device)[p[..., 0]]
        p[..., 1] = TURN_T.to(p.device)[p[..., 1]]
        out['prev_action'] = p
    if 'fut_act' in b:
        fa = b['fut_act'].clone()
        fa[..., 0] = MOVE_T.to(fa.device)[fa[..., 0]]
        fa[..., 1] = TURN_T.to(fa.device)[fa[..., 1]]
        out['fut_act'] = fa
    if 'aux_x' in b:  # the enemy column flips; the map cell and heading of a mirrored world do not exist
        out['aux_x'] = torch.where(b['aux_x'] >= 0, ENEMY_X_BINS - 1 - b['aux_x'], b['aux_x'])
        out['aux_pos'] = torch.full_like(b['aux_pos'], -1)
        out['aux_head'] = torch.full_like(b['aux_head'], -1)
        out['aux_depth'] = _flip_depth(b['aux_depth'])
    if 'sp_map' in b:  # the egomap and the depth flip, left motion and turns change sign, moves and turns mirror
        mp = b['sp_map']
        out['sp_map'] = torch.flip(mp.reshape(*mp.shape[:-1], MAP_N, MAP_N), dims=[-1]).reshape(mp.shape)
        out['sp_odo'] = b['sp_odo'] * ODO_T.to(mp.device)
        out['sp_fut'] = b['sp_fut'] * FUT_T.to(mp.device)
        out['sp_fut_depth'] = _flip_depth(b['sp_fut_depth'])
        for k, table in (('sp_fut_move', MOVE_T), ('sp_fut_turn', TURN_T)):
            v = b[k]
            out[k] = torch.where(v >= 0, table.to(v.device)[v.clamp_min(0)], v)
        g = b['sp_goal_dir']
        out['sp_goal_dir'] = torch.where(g >= 0, (-g) % GOAL_BINS, g)
    if 'ego_visited' in b:  # the visited cells flip with the egomap, the left part of a path vector changes sign
        v = b['ego_visited']
        out['ego_visited'] = torch.flip(v.reshape(*v.shape[:-1], MAP_N, MAP_N), dims=[-1]).reshape(v.shape)
        out['ego_path'] = b['ego_path'] * torch.tensor([1.0, -1.0] * 3, device=v.device)
    return out


def _flip_depth(d):
    return torch.flip(d.reshape(*d.shape[:-1], *DEPTH_SHAPE), dims=[-1]).reshape(d.shape)
