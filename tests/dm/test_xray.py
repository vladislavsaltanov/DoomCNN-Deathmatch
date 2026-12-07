"""X-Ray: probe shapes, atomic snapshots, BC/PPO hooks, rolling dead%, HTTP endpoints."""
import json
import os
import sys
import threading
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from dmfiles import FakeMatchEnv, StubTeacher, make_match, row
from doomagent.dm import xray
from doomagent.dm.actions import FORWARD, HEAD_SIZES, VEC_DIM
from doomagent.dm.config import DM
from doomagent.dm.fastloop_v6 import FastLoopNetV6
from doomagent.dm.ppo import REWARD, Collector, Critic, PPOCfg, local_envs, update
from doomagent.dm.train import train
from doomagent.variants import BASE


def _v6(cfg=DM):
    torch.manual_seed(0)
    return FastLoopNetV6(cfg, aux=True, spatial=True)


def _batch(B=1, T=8, cfg=DM, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, 255, (B, T, cfg.stack, cfg.height, cfg.width), generator=g, dtype=torch.uint8)
    v = torch.rand(B, T, VEC_DIM, generator=g)
    a = torch.stack([torch.randint(0, k, (B, T), generator=g) for k in HEAD_SIZES], -1)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    return f, v, a, first


def _check_finite(arrays):
    for k, v in arrays.items():
        if k == 'frame':
            continue
        a = np.asarray(v)
        if a.dtype.kind in 'fc':
            assert np.isfinite(a).all(), k


def test_probe_live_snapshot_has_every_layer_and_finite_values():
    m = _v6().eval()
    p = xray.Probe(m)
    f, v, a, first = _batch(1, 1)
    p.begin(0, 1)
    with torch.no_grad():
        z, h = m.trunk(f, v, None, first=first, match_first=first, prev_actions=a)
        m.policy_logits(z)
    p.capture_plan(m)
    arrays, scalars = xray.live_snapshot(m, p, h)
    p.end()
    _check_finite(arrays)
    assert arrays['conv1'].shape == xray.CONV_GRID and arrays['fc'].shape == xray.VEC_GRID
    assert arrays['l1'].shape == (4, 16, 32) and arrays['w_hot'].shape == xray.MAT_GRID
    assert arrays['plan_x'].shape[1:] == (8, 16) and arrays['plan_pre'].shape == (128,)
    assert 0.0 <= arrays['conv1_dead'] <= 1.0 and np.isfinite(scalars['plan_pre_std'])
    assert m.planner.trace is None  # probe.end() released it


def test_save_train_snapshot_is_atomic_and_finite(tmp_path):
    m = _v6()
    p = xray.Probe(m)
    f, v, a, first = _batch(2, 8, seed=1)
    p.begin(7, 8)
    logits, h, _ = m.forward_aux(f, v, prev_actions=a, first=first, match_first=first)
    p.capture_plan(m)
    logits.sum().backward()
    out = tmp_path / 'run'
    xray.save_train_snapshot(str(out), m, p, f, 3, {'ce': 1.0}, h=h, mode='BC TRAIN')
    assert (out / 'xray_latest.npz').exists() and (out / 'xray_latest.json').exists()
    assert not list(out.glob('*.tmp*'))
    z = np.load(out / 'xray_latest.npz')
    meta = json.load(open(out / 'xray_latest.json'))
    _check_finite({k: z[k] for k in z.files})
    assert z['frame'].shape == (DM.height, DM.width) and z['w_hot'].shape == (64, 64)
    assert z['w_cold'].shape == (128, 128) and meta['mode'] == 'BC TRAIN'
    assert meta['grad']['conv'] > 0 and meta['losses']['ce'] == 1.0 and meta['plan_pre_std'] >= 0


def test_rolling_counts_dead_units_and_sparks():
    r = xray.Rolling(steps=4, spark=8)
    for _ in range(4):
        r.push({'fc': np.zeros((16, 32), np.float32)}, {'plan_pre_std': 0.1})
    std, dead, _ = r.stats('fc', vector=True)
    assert dead == 1.0 and float(std.max()) == 0.0
    for _ in range(4):
        r.push({'fc': np.ones((16, 32), np.float32)}, {'plan_pre_std': 0.2})
    assert r.stats('fc', vector=True)[1] == 0.0
    assert r.sparks()['plan_pre_std'][-1] == 0.2 and len(r.sparks()['plan_pre_std']) == 8


def _rows(T=30):
    return [row(px=float(t), first=t in (0, 10), deaths=float(t >= 10), frags=float(t >= 5))
            for t in range(T)]


def test_bc_smoke_writes_xray_snapshot(tmp_path):
    for s in range(2):
        make_match(tmp_path / 'd', s, T=70, first_at=(0, 30))
    out = str(tmp_path / 'bc.pt')
    train('m1', [str(tmp_path / 'd')], out, epochs=1, val=[], workers=0, batch_steps=32,
          arch='fastloop', fastloop_v6=True, xray_every=1)
    npz = out + '.xray_latest.npz'
    meta = json.load(open(out + '.xray_latest.json'))
    assert os.path.exists(npz) and meta['mode'] == 'BC TRAIN'
    z = np.load(npz)
    _check_finite({k: z[k] for k in z.files})
    assert meta['grad']['conv'] > 0 and 'fc_std' in z.files


def test_ppo_smoke_writes_xray_snapshot_and_vicreg_losses(tmp_path):
    cfg = replace(DM, seg_len=8)
    envs = local_envs(2, cfg, [BASE], (7,), env_factory=lambda c, v: FakeMatchEnv(_rows()),
                      teacher_factory=lambda: StubTeacher((FORWARD, 0, 1, 0)))
    model = FastLoopNetV6(cfg, aux=True, spatial=True, no_plan_bias=True)
    critic = Critic(model.z_dim)
    pc = replace(PPOCfg(), horizon=16, mb_windows=2, epochs=1, lr=1e-3,
                 plan_var_w=0.10, plan_dc_w=0.10, xray_every=1)
    col = Collector(envs, 2, cfg, 'cpu', True)
    roll = col.collect(model, critic, pc.horizon, REWARD)
    opt_a, opt_c = torch.optim.Adam(model.parameters(), 1e-3), torch.optim.Adam(critic.parameters(), 1e-3)
    out = update(model, critic, opt_a, opt_c, roll, pc, 1.0, frozen=False, cfg=cfg,
                 xray=True, xray_dir=str(tmp_path / 'ppo'))
    assert np.isfinite(out['loss_var']) and np.isfinite(out['loss_dc'])
    meta = json.load(open(tmp_path / 'ppo' / 'xray_latest.json'))
    assert meta['mode'] == 'PPO TRAIN' and np.isfinite(meta['losses']['loss_var'])
    assert meta['grad']['planner'] > 0
    envs.close()


def test_watch_session_reloads_a_snapshot(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'dm'))
    import types

    import xray_server
    m = _v6()
    p = xray.Probe(m)
    f, v, a, first = _batch(1, 8, seed=2)
    p.begin(7, 8)
    logits, h, _ = m.forward_aux(f, v, prev_actions=a, first=first, match_first=first)
    p.capture_plan(m)
    logits.sum().backward()
    out = tmp_path / 'run'
    xray.save_train_snapshot(str(out), m, p, f, 9, {'ce': 0.5}, h=h, mode='BC TRAIN')
    w = xray_server.WatchSession(types.SimpleNamespace(dir=str(out)))
    assert w.mode == 'BC TRAIN' and w.step == 9 and 'conv1' in w.arrays and 'fc_std' in w.arrays
    assert w.jpg is not None and w.payload()['scalars']['fc_dead'] >= 0
    full, _ = w.matrix('w_hot')
    assert full.shape == (64, 64)


def test_http_endpoints(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'dm'))
    import xray_server
    from http.server import ThreadingHTTPServer

    class Fake(xray_server.Session):
        def matrix(self, name):
            return (np.arange(4, dtype=np.float32).reshape(2, 2), 5) if name == 'w_hot' else (None, None)

    s = Fake()
    s.arrays = {'conv1': np.zeros((8, 16), np.float32)}
    s.scalars = {'plan_pre_std': 0.5, 'cnt': 3.0}
    s.mode, s.status, s.step = 'LIVE', 'играет', 7
    srv = ThreadingHTTPServer(('127.0.0.1', 0), xray_server.make_handler(s))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        page = urllib.request.urlopen(base + '/').read().decode()
        assert 'X-RAY' in page and 'layers' in page
        d = json.loads(urllib.request.urlopen(base + '/api/xray').read())
        assert d['mode'] == 'LIVE' and d['step'] == 7 and d['scalars']['plan_pre_std'] == 0.5
        urllib.request.urlopen(base + '/api/control?running=0&speed=99')
        assert s.req['running'] is False and s.req['speed'] == 30.0
        m = json.loads(urllib.request.urlopen(base + '/api/matrix?name=w_hot').read())
        assert m['data'] == [[0.0, 1.0], [2.0, 3.0]]
    finally:
        srv.shutdown()
        srv.server_close()
