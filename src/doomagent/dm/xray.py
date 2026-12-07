"""X-Ray telemetry for FastLoopNet v6: cheap hooks for the live/replay/watch dashboard.

The probe copies one sample (env 0, last step of the window) to the CPU; nothing else is retained, so a
training snapshot costs a few milliseconds and no VRAM. Watch-mode snapshots are two files next to the run
(`xray_latest.npz` + `xray_latest.json`, written atomically).
"""
import json
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

CONV_GRID, VEC_GRID, MAT_GRID = (8, 16), (16, 32), (32, 32)
MATS = ('w_hot', 'w_hot_delta', 'w_cold', 'w_cold_delta', 's_cold')


def _conv_grid(x):
    t = x.detach().float().mean(0)[None, None]
    return F.adaptive_avg_pool2d(t, CONV_GRID)[0, 0].cpu().numpy()


def _vec_grid(x, shape=VEC_GRID):
    return x.detach().float().cpu().numpy().reshape(shape)


def _mat(x, grid=MAT_GRID):
    t = x.detach().float()[None, None]
    return F.adaptive_avg_pool2d(t, grid)[0, 0].cpu().numpy()


def downsample_mat(a, n=MAT_GRID[0]):
    a = np.asarray(a, np.float32)
    h, w = a.shape
    return a.reshape(n, h // n, n, w // n).mean((1, 3)) if h % n == 0 and w % n == 0 else a[:n, :n]


class Probe:
    """Forward hooks of one FastLoopNetV6 or CorticalLoop; begin() captures env 0's last step."""

    def __init__(self, model):
        self.model, self.index, self.T, self.data = model, 0, 1, {}
        self.is_cl = getattr(model, 'arch', '') == 'corticalloop'
        self.plan_pre = self.plan_post = None
        if self.is_cl:
            self.handles = [
                model.backbone.conv1.register_forward_hook(self._conv('conv1')),
                model.backbone.conv2.register_forward_hook(self._conv('conv2')),
                model.backbone.conv3.register_forward_hook(self._conv('conv3')),
                model.vis_proj.register_forward_hook(self._vis_proj),
                model.swa.register_forward_hook(self._swa),
                model.l1.register_forward_hook(self._cl_l1),
                model.w_nav.register_forward_hook(self._flat('delta')),
            ]
        else:
            self.handles = [
                model.body[0].register_forward_hook(self._conv('conv1')),
                model.body[2].register_forward_hook(self._conv('conv2')),
                model.body[4].register_forward_hook(self._conv('conv3')),
                model.fc.register_forward_hook(self._fc),
                model.gru.register_forward_hook(self._rnn),
                model.head.register_forward_hook(self._flat('head')),
            ]
            for name, mod in (('l1', getattr(model, 'l1', None)), ('plan_nav_head', getattr(model, 'plan_nav_head', None))):
                if mod is not None:
                    self.handles.append(mod.register_forward_hook(self._l1 if name == 'l1' else self._flat('delta')))

    def begin(self, index, T=1):
        self.index, self.T, self.data = int(index), int(T), {}
        self.plan_pre = self.plan_post = None
        if self.is_cl:
            self._prev_diag = self.model.collect_diag
            self.model.collect_diag = True
        else:
            self.model.planner.trace, self.model.planner.trace_index = [], self.index

    def capture_plan(self, model):
        # after trunk(), before any prior/demo forward overwrites the model's last plan
        pre, post = getattr(model, 'last_plan_pre', None), getattr(model, 'last_plan_post', None)
        if pre is not None and pre.shape[0]:
            i = min(self.index, pre.shape[0] - 1) if pre.ndim == 2 else 0
            p_pre = pre.reshape(-1, pre.shape[-1])
            self.plan_pre = p_pre[min(self.index, p_pre.shape[0] - 1)].detach().float().cpu().numpy()
            if post is not None and post.shape[0]:
                p_post = post.reshape(-1, post.shape[-1])
                self.plan_post = p_post[min(self.index, p_post.shape[0] - 1)].detach().float().cpu().numpy()
            else:
                self.plan_post = None

    def end(self):
        if self.is_cl:
            self.model.collect_diag = getattr(self, '_prev_diag', False)
        else:
            self.model.planner.trace = self.model.planner.trace_index = None

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _conv(self, name):
        def hook(mod, inp, out):
            self.data[name] = _conv_grid(out[min(self.index, out.shape[0] - 1)])
            self.data[name + '_dead'] = float((out[min(self.index, out.shape[0] - 1)] == 0).float().mean())
        return hook

    def _fc(self, mod, inp, out):
        self.data['fc_T'] = out[:self.T].detach().float().cpu().numpy()
        self.data['fc'] = _vec_grid(out[min(self.index, out.shape[0] - 1)])

    def _rnn(self, mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        o = o[0] if o.dim() == 3 else o[:self.T]
        self.data['rglru_T'] = o.detach().float().cpu().numpy()
        self.data['rglru'] = _vec_grid(o[-1])

    def _l1(self, mod, inp, out):
        l1, motion, buf = out
        self.data['l1'] = buf[0].detach().float().cpu().numpy().reshape(4, *VEC_GRID)
        self.data['l1_motion'] = float(motion[0, -1, 0])

    def _vis_proj(self, mod, inp, out):
        v = out.reshape(-1, out.shape[-1])
        self.data['fc_T'] = v[:self.T].detach().float().cpu().numpy()
        self.data['fc'] = v[min(self.index, v.shape[0] - 1)].detach().float().cpu().numpy().reshape(16, 24)

    def _swa(self, mod, inp, out):
        h_s1 = out[0]
        o = h_s1[0] if h_s1.dim() == 3 else h_s1[:self.T]
        self.data['swa_T'] = o.detach().float().cpu().numpy()
        self.data['swa'] = o[-1].detach().float().cpu().numpy().reshape(16, 24)

    def _cl_l1(self, mod, inp, out):
        m0, _, cache, _ = out
        self.data['l1_motion'] = float(m0[0, -1].abs().mean())
        self.data['l1'] = cache[0].detach().float().cpu().numpy()

    def _flat(self, name):
        def hook(mod, inp, out):
            v = out.reshape(-1, out.shape[-1])  # (B, T, C) from a sequence, (N, C) from one step
            self.data[name] = v[min(self.index, v.shape[0] - 1)].detach().float().cpu().numpy()
        return hook


def _mem_full(model, h):
    if getattr(model, 'arch', '') == 'corticalloop':
        w0h = model.mem.W0_hot[0].detach().float()
        w0c = model.mem.W0_cold[0].detach().float()
        if h is None:
            wh, wc = w0h, w0c
            sc = torch.zeros_like(w0c)
            cnt = 0.0
        else:
            wh = h.w_hot[0].detach().float()
            wc = h.w_cold[0].detach().float()
            sc = h.s_cold[0].detach().float()
            cnt = float(h.cnt[0].detach())
        return dict(w_hot=wh.cpu().numpy(), w_hot_delta=(wh - w0h).cpu().numpy(),
                    w_cold=wc.cpu().numpy(), w_cold_delta=(wc - w0c).cpu().numpy(),
                    s_cold=sc.cpu().numpy(), cnt=cnt, chunk=int(model.mem.chunk))
    B = 1 if h is None else h.shape[1]
    dev = next(model.parameters()).device
    if not hasattr(model, 'mem'):  # v5: one fast memory, no cold one; show W0 as the hot burger
        z = np.zeros_like(model.fast_mem.W0[0].detach().float().cpu().numpy())
        w = model.fast_mem.W0[0].detach().float().cpu().numpy()
        return dict(w_hot=w, w_hot_delta=z.copy(), w_cold=z, w_cold_delta=z.copy(), s_cold=z, cnt=0.0, chunk=0)
    if h is None:
        W_hot = model.mem.W0_hot.detach().expand(B, -1, -1)
        W_cold = model.mem.W0_cold.detach().expand(B, -1, -1)
        S_cold = torch.zeros(B, model.d_cold, model.d_cold, device=dev)
        cnt = torch.zeros(B, device=dev)
    else:
        _, _, W_hot, W_cold, S_cold, _, cnt = model._unpack_state(h, B, dev)
    w0h, w0c = model.mem.W0_hot[0].detach().float(), model.mem.W0_cold[0].detach().float()
    wh, wc, sc = W_hot[0].detach().float(), W_cold[0].detach().float(), S_cold[0].detach().float()
    return dict(w_hot=wh.cpu().numpy(), w_hot_delta=(wh - w0h).cpu().numpy(),
                w_cold=wc.cpu().numpy(), w_cold_delta=(wc - w0c).cpu().numpy(),
                s_cold=sc.cpu().numpy(), cnt=float(cnt[0].detach()), chunk=int(model.mem.chunk))


def full_matrix(model, h, name):
    return _mem_full(model, h)[name]


def _plan_arrays(model, probe=None):
    if getattr(model, 'arch', '') == 'corticalloop':
        xr = getattr(model, 'last_xray', {})
        pre_t = getattr(model, 'last_plan_pre', None)
        pre = (getattr(probe, 'plan_pre', None) if probe is not None else None)
        if pre is None:
            pre = pre_t.reshape(-1, 128)[0].detach().float().cpu().numpy() if pre_t is not None else np.zeros(128, np.float32)
        dx = np.asarray(xr.get('dx', []), np.float32)
        dz = np.asarray(xr.get('dz', []), np.float32)
        plan_x = np.asarray(xr.get('x_norms', [0.0]), np.float32)
        return plan_x, dx, pre, pre
    tr = getattr(model.planner, 'trace', None) or []
    if tr:
        x = torch.stack([t.mean(0).float() for t in tr]).numpy()  # (K+1, d)
        plan_x = np.stack([v.reshape(8, 16) for v in x])
        plan_dx = np.stack([(x[i] - x[i - 1]).reshape(8, 16) for i in range(1, len(x))])
    else:
        plan_x = np.zeros((1, 8, 16), np.float32)
        plan_dx = np.zeros((0, 8, 16), np.float32)
    d_plan = getattr(model, 'd_plan', getattr(model, 'd_fast', 128))
    pre = getattr(probe, 'plan_pre', None) if probe is not None else None
    post = getattr(probe, 'plan_post', None) if probe is not None else None
    if pre is None:
        p = getattr(model, 'last_plan_pre', None)
        pre = p[0].float().cpu().numpy() if p is not None and p.shape[0] else np.zeros(d_plan, np.float32)
    if post is None:
        p = getattr(model, 'last_plan_post', None)
        post = p[0].float().cpu().numpy() if p is not None and p.shape[0] else np.zeros(d_plan, np.float32)
    return plan_x, plan_dx, pre, post


def _scalars(model, extra=None):
    out = {k: float(v) for k, v in getattr(model, 'last_diag', {}).items() if isinstance(v, (int, float))}
    out.update({k: float(v) for k, v in (extra or {}).items() if isinstance(v, (int, float))})
    return out


def live_snapshot(model, probe, h, extra=None):
    """Arrays and scalars from the last probe.begin()/forward; matrices are downsampled for the page."""
    d, arrays = probe.data, {}
    for k in ('conv1', 'conv2', 'conv3', 'fc', 'rglru', 'l1', 'head', 'delta'):
        if k in d:
            arrays[k] = np.asarray(d[k], np.float32)
    for k in ('conv1_dead', 'conv2_dead', 'conv3_dead', 'l1_motion'):
        if k in d:
            arrays[k] = float(d[k])
    arrays['plan_x'], arrays['plan_dx'], arrays['plan_pre'], arrays['plan_post'] = _plan_arrays(model, probe)
    if getattr(model, 'arch', '') == 'corticalloop':
        xr = getattr(model, 'last_xray', {})
        if 'swa_attn' in xr:
            arrays['swa_attn'] = np.asarray(xr['swa_attn'], np.float32)
        if 's_map' in xr:
            s_map = np.asarray(xr['s_map'], np.float32)
            pw = np.asarray(xr.get('pool_weights', np.full(s_map.shape[0], 1.0 / s_map.shape[0])), np.float32)
            arrays['s_map'] = s_map
            arrays['attention_overlay'] = np.einsum('n,nhw->hw', pw, s_map)
        for k in ('dx', 'dz', 'x_norms', 'z_norms', 'slot_mass'):
            if k in xr:
                arrays[f'loop_{k}'] = np.asarray(xr[k], np.float32)
    mem = _mem_full(model, h)
    for k in MATS:
        arrays[k] = downsample_mat(mem[k])
    arrays.update(logits_s1=d.get('head', np.zeros(28, np.float32)),
                  logits_s2=d.get('delta', np.zeros(24, np.float32)))
    return arrays, _scalars(model, dict(extra or {}, dw_hot=float(np.linalg.norm(mem['w_hot_delta'])),
                                        dw_cold=float(np.linalg.norm(mem['w_cold_delta'])),
                                        cnt=mem['cnt'], chunk=mem['chunk']))


def _vec_stats(v):
    # v: (T, N) -> mean grid, temporal std grid, share of units zero across the window
    mean, std = v.mean(0), v.std(0)
    return mean.reshape(VEC_GRID), std.reshape(VEC_GRID), float(np.mean(np.all(v == 0, axis=0)))


def grad_norms(model):
    """Per-block L2 grad norms (after backward, before clipping)."""
    if getattr(model, 'arch', '') == 'corticalloop':
        groups = {
            'conv': ('backbone.',), 'l1': ('l1.',), 'swa': ('swa.',),
            'mem': ('mem.', 'z_adapt.'), 'loop': ('loop.',),
            'heads': ('head_move.', 'head_turn.', 'head_fire.', 'head_weapon.', 'w_nav.', 'value_head.', 'aux.'),
        }
    else:
        groups = {'conv': ('body.',), 'fc': ('fc.',), 'rglru': ('gru.',), 'l1': ('l1.',), 'mem': ('mem.',),
                  'planner': ('planner.',), 'heads': ('head.', 'plan_nav_head.', 'aux.', 'spatial.', 'fwd.', 'ego.'),
                  'plan_gate': ('plan_gate',)}
    out = {}
    for name, prefixes in groups.items():
        sq = [p.grad.detach().float().pow(2).sum() for n, p in model.named_parameters()
              if p.grad is not None and n.startswith(prefixes)]
        out[name] = float(torch.sqrt(sum(sq)).item()) if sq else 0.0
    return out


def _paths(out):
    base = os.path.join(str(out), 'xray_latest') if os.path.isdir(str(out)) or not str(out).endswith('.pt') \
        else str(out) + '.xray_latest'
    os.makedirs(os.path.dirname(base) or '.', exist_ok=True)
    return base + '.npz', base + '.json'


def save_train_snapshot(out, model, probe, frames, step=0, parts=None, h=None, mode='TRAIN'):
    """One sample + batch metrics + grad norms, atomically. Only called on --xray-every batches."""
    d = probe.data
    arrays = {}
    if 'fc_T' in d:
        mean, std, dead = _vec_stats(d['fc_T'])
        arrays.update(fc=mean, fc_std=std, fc_dead=dead)
        arrays['fc_last'] = d['fc_T'][-1].reshape(VEC_GRID)
    if 'rglru_T' in d:
        mean, std, dead = _vec_stats(d['rglru_T'])
        arrays.update(rglru=mean, rglru_std=std, rglru_dead=dead)
    for k in ('conv1', 'conv2', 'conv3', 'l1', 'head', 'delta'):
        if k in d:
            arrays[k] = np.asarray(d[k], np.float32)
    for k in ('conv1_dead', 'conv2_dead', 'conv3_dead', 'l1_motion'):
        if k in d:
            arrays[k] = float(d[k])
    arrays['plan_x'], arrays['plan_dx'], pre, post = _plan_arrays(model, probe)
    arrays['plan_pre'], arrays['plan_post'] = pre, post
    mem = _mem_full(model, h)
    for k in MATS:
        arrays[k] = mem[k].astype(np.float16)
    arrays['cnt'] = float(mem['cnt'])
    arrays['chunk'] = int(mem['chunk'])
    f = frames[0, -1, -1].detach().float().cpu().numpy()
    arrays['frame'] = (np.clip(f, 0.0, 1.0) * 255).astype(np.uint8) if f.max() <= 1.0 else f.astype(np.uint8)
    meta = dict(mode=mode, step=int(step), time=time.time(), grad=grad_norms(model),
                losses={k: float(v) for k, v in (parts or {}).items() if isinstance(v, (int, float))})
    meta.update({k: float(v) for k, v in getattr(model, 'last_diag', {}).items() if isinstance(v, (int, float))})
    meta.update(dw_hot=float(np.linalg.norm(mem['w_hot_delta'])), dw_cold=float(np.linalg.norm(mem['w_cold_delta'])),
                cnt=float(mem['cnt']), chunk=int(mem['chunk']))
    npz_path, json_path = _paths(out)
    tmp = npz_path.replace('.npz', '.tmp.npz')
    np.savez(tmp, **arrays)
    try:
        os.replace(tmp, npz_path)
        jtmp = json_path + '.tmp'
        with open(jtmp, 'w') as fh:
            json.dump(meta, fh)
        os.replace(jtmp, json_path)
    except OSError:  # a reader holds the file this instant (Windows); the next snapshot retries
        pass


class Rolling:
    """Live history: per-block temporal std/dead masks and 200-point sparklines."""

    def __init__(self, steps=32, spark=200):
        self.steps, self.spark = steps, spark
        self.maps = {k: deque(maxlen=steps) for k in ('conv1', 'conv2', 'conv3', 'fc', 'rglru')}
        self.pre, self.post = deque(maxlen=64), deque(maxlen=64)
        self.scal = {}

    def push(self, arrays, scalars, plan=True):
        for k, q in self.maps.items():
            if k in arrays:
                q.append(np.asarray(arrays[k], np.float32))
        if plan and 'plan_pre' in arrays:  # one step per call: the variance needs the last 64 plan vectors
            self.pre.append(np.asarray(arrays['plan_pre'], np.float32))
            if 'plan_post' in arrays:
                self.post.append(np.asarray(arrays['plan_post'], np.float32))
            if len(self.pre) >= 2:
                p = np.stack(self.pre)
                scalars['plan_pre_std'] = float(p.std(0).mean())
                scalars['plan_dc_ratio'] = float(np.square(p.mean(0)).sum() / (np.square(p).sum(1).mean() + 1e-8))
            if len(self.post) >= 2:
                scalars['plan_post_std'] = float(np.stack(self.post).std(0).mean())
        for k, v in scalars.items():
            q = self.scal.setdefault(k, deque(maxlen=self.spark))
            q.append(float(v))

    def stats(self, name, vector=False):
        if not self.maps[name]:
            return None, None, 0.0
        a = np.stack(self.maps[name])
        if vector:
            dead = float(np.mean(np.all(a == 0, axis=0))) if len(a) >= 2 else float(np.mean(a[-1] == 0))
            return a.std(0), dead, float(a[-1].mean())
        dead = float(np.mean((a == 0).mean((1, 2))))
        return a.std(0), dead, float(a[-1].mean())

    def sparks(self):
        return {k: list(v) for k, v in self.scal.items()}
