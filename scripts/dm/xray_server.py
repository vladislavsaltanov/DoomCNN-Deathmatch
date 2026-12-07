"""Live X-Ray of FastLoopNet v6: game frame, layer/memory burgers, plan and metrics in a browser.

    python scripts/dm/xray_server.py --mode live --ckpt runs/dm/bc_v6/fastloop_bc_v6_ep5_calm.pt --map MAP01 --seed 50000
    python scripts/dm/xray_server.py --mode replay --ckpt runs/dm/bc_v6/fastloop_bc_v6_ep5_calm.pt --npz data/dm/r0/ep_base_30000.npz
    python scripts/dm/xray_server.py --mode watch --dir runs/dm/bc_v6

Open http://127.0.0.1:8765 . --steps N runs the session headless and prints the layer-liveness table.
"""
import argparse
import glob
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from doomagent.dm import xray
from doomagent.dm.agent import DMAgent, pick_device
from doomagent.dm.config import DM, VARIANTS_DIR
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.model import load_model
from doomagent.variants import BASE, Variant, get_variant

HERE = os.path.dirname(os.path.abspath(__file__))
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 82]
BLOCKS = (('Conv1', 'conv1'), ('Conv2', 'conv2'), ('Conv3', 'conv3'), ('FC 512', 'fc'),
          ('RGLRU h', 'rglru'), ('L1', 'l1'), ('Planner', 'plan_x'))


def _jpg(rgb):
    return cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb, JPEG)[1].tobytes()


def _gray_jpg(g):
    return _jpg(np.repeat(np.asarray(g)[..., None], 3, -1))


def _rows(arrays, scalars):
    grad_key = {'conv1': 'conv', 'conv2': 'conv', 'conv3': 'conv', 'fc': 'fc', 'rglru': 'rglru',
                'l1': 'l1', 'plan_x': 'planner'}
    out = []
    for name, key in BLOCKS:
        a = arrays.get(key)
        if a is None:
            continue
        std = arrays.get(key + '_std')
        dead = arrays.get(key + '_dead', scalars.get(key + '_dead', 0.0))
        out.append(dict(block=name, l2=float(np.linalg.norm(np.asarray(a, np.float32))),
                        std=float(np.mean(std)) if std is not None else float(np.std(a)),
                        dead=100.0 * float(dead),  # arrays keep the fraction; the table shows percent
                        grad=float(scalars.get('grad_' + grad_key.get(key, key), 0.0))))
    return out


def _stuck(pos):
    return len(pos) >= 16 and max(math.hypot(x - pos[0][0], y - pos[0][1]) for x, y in pos) < 32.0


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.req = dict(running=True, speed=8.0, loops=4, zero_plan=False, freeze_hot=False,
                        freeze_cold=False, zero_l1=False)
        self.arrays, self.scalars, self.game, self.step = {}, {}, None, 0
        self.status, self.mode, self.jpg = 'старт', 'LIVE', None
        self.roll = xray.Rolling()
        self.rolling_plan = True

    def _publish(self, arrays, scalars, rgb=None, game=None):
        self.roll.push(arrays, scalars, plan=self.rolling_plan)
        if 'fc' in arrays:
            std, dead, _ = self.roll.stats('fc', vector=True)
            if std is not None:
                arrays['fc_std'], arrays['fc_dead'] = std, dead
        if 'rglru' in arrays:
            std, dead, _ = self.roll.stats('rglru', vector=True)
            if std is not None:
                arrays['rglru_std'], arrays['rglru_dead'] = std, dead
        for k in ('conv1', 'conv2', 'conv3'):
            if k in arrays:
                std, dead, _ = self.roll.stats(k)
                if std is not None:
                    arrays[k + '_std'], arrays[k + '_dead'] = std, dead
        with self.lock:
            self.arrays, self.scalars, self.step = arrays, scalars, int(scalars.get('step', self.step))
            self.game = game
            if rgb is not None:
                self.jpg = _jpg(rgb)

    def payload(self):
        with self.lock:
            arrays = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.arrays.items()}
            scalars = dict(self.scalars)
            return dict(mode=self.mode, status=self.status, running=self.req['running'], speed=self.req['speed'],
                        loops=self.req['loops'], ablate={k: self.req[k] for k in
                                                         ('zero_plan', 'freeze_hot', 'freeze_cold', 'zero_l1')},
                        step=self.step, game=self.game, scalars=scalars, arrays=arrays,
                        rows=_rows(self.arrays, self.scalars), spark=self.roll.sparks(),
                        hist={'plan_pre_std': list(self.roll.scal.get('plan_pre_std', []))[-200:],
                              'dc_ratio': list(self.roll.scal.get('plan_dc_ratio', []))[-200:]})

    def control(self, q):
        with self.lock:
            for k in ('running', 'zero_plan', 'freeze_hot', 'freeze_cold', 'zero_l1'):
                if k in q:
                    self.req[k] = q[k] == '1'
            for k, t in (('speed', float), ('loops', int)):
                if k in q:
                    self.req[k] = t(q[k])
            self.req['speed'] = min(max(self.req['speed'], 1.0), 30.0)
            self.req['loops'] = min(max(self.req['loops'], 1), 8)
            if 'step' in q:
                self.req['step_once'] = True
            if 'reset' in q:
                self.req['reset'] = True

    def matrix(self, name):
        return None, None  # live/replay override

    def summary(self, n):
        for _ in range(n):
            self._advance(pace=False)
        skip = {'step', 'move', 'turn', 'fire', 'weapon'}
        return dict(mode=self.mode, steps=n, status=self.status, game=self.game, step=self.step,
                    rows=_rows(self.arrays, self.scalars),
                    means={k: float(np.mean(v)) for k, v in self.roll.scal.items() if v and k not in skip})


class LiveSession(Session):
    def __init__(self, a):
        super().__init__()
        import torch
        torch.set_num_threads(2)
        self.dev, self.cfg, self.seed = pick_device(), DM, int(a.seed)
        cfg = replace(DM, map=a.map.lower()) if a.map else DM
        variant = get_variant(a.variant, VARIANTS_DIR)
        if a.pwad:
            variant = Variant('xray_' + (a.map or 'map').lower(), pwads=tuple(a.pwad), doom_map=(a.map or '').lower())
        elif a.map and a.map.lower() != cfg.map:
            variant = Variant('xray_' + a.map.lower(), doom_map=a.map.lower())
        self.env = DeathmatchEnv(cfg, variant)
        self.model = load_model(a.ckpt, cfg, map_location=self.dev).to(self.dev)
        self.agent = DMAgent(self.model)
        self.probe = xray.Probe(self.model)
        self.pos = deque(maxlen=16)
        self.match_seed = self.seed
        self.status = 'запуск ViZDoom...'
        self.obs = self.env.reset(self.match_seed)
        self.mode = 'LIVE'

    def _model_flags(self, req):
        self.model.num_loops_eval = int(req['loops'])
        self.model.zero_plan = bool(req['zero_plan'])
        self.model.freeze_hot = bool(req['freeze_hot'])
        self.model.freeze_cold = bool(req['freeze_cold'])
        self.model.zero_l1 = bool(req['zero_l1'])

    def _advance(self, pace=True):
        import torch
        with self.lock:
            req = dict(self.req)
            reset, self.req['reset'] = self.req.get('reset', False), False
            if reset:
                self.match_seed = int(self.req.get('seed', self.match_seed))
        self._model_flags(req)
        if reset:
            self.agent.reset()
            self.obs, self.pos = self.env.reset(self.match_seed), deque(maxlen=16)
        p = self.env.privileged()
        self.pos.append((p.px, p.py))
        self.probe.begin(0, 1)
        info = self.agent.explain(self.obs.frames, self.obs.vec, self.obs.first)
        arrays, scalars = xray.live_snapshot(self.model, self.probe, self.agent.h)
        self.probe.end()
        a = tuple(int(x) for x in info['action'])
        scalars.update(step=self.step, move=a[0], turn=a[1], fire=a[2], weapon=a[3])
        game = dict(frags=p.frags, deaths=p.deaths, hp=max(p.health, 0.0), ammo=p.ammo, weapon=int(p.weapon),
                    stuck=_stuck(self.pos), seed=self.match_seed)
        self._publish(arrays, scalars, self.env.screen(), game)
        self.status = 'играет'
        self.step += 1
        self.obs, _, done = self.env.step(a)
        if done:
            self.match_seed += 1
            self.agent.reset()
            self.obs, self.pos = self.env.reset(self.match_seed), deque(maxlen=16)
            self.step = 0
        if pace:
            time.sleep(max(0.0, 1.0 / max(1.0, req['speed']) - 0.0))

    def run(self):
        while True:
            with self.lock:
                run, once = self.req['running'], self.req.pop('step_once', False)
            if not run and not once:
                time.sleep(0.05)
                continue
            try:
                self._advance()
            except Exception as e:  # a broken game must not kill the server
                self.status = f'ошибка: {e}'
                time.sleep(0.5)

    def matrix(self, name):
        if name not in xray.MATS:
            return None, None
        return xray.full_matrix(self.model, self.agent.h, name), self.step


class ReplaySession(Session):
    def __init__(self, a):
        super().__init__()
        import torch
        torch.set_num_threads(2)
        self.dev, self.cfg = pick_device(), DM
        self.z = np.load(a.npz)
        self.frames = np.load(a.npz[:-4] + '.frames.npy', mmap_mode='r') if os.path.exists(a.npz[:-4] + '.frames.npy') \
            else None
        if self.frames is None:
            raise SystemExit(f'{a.npz}: missing {a.npz[:-4]}.frames.npy')
        self.model = load_model(a.ckpt, DM, map_location=self.dev).to(self.dev)
        self.agent = DMAgent(self.model)
        self.probe = xray.Probe(self.model)
        self.T = len(self.z['actions'])
        self.t = 0
        self.stack, self.agree = None, {h: 0 for h in ('move', 'turn', 'fire', 'weapon', 'all')}
        self.mode, self.status = 'REPLAY', 'реплей'
        self.arrays, self.scalars = {}, {}

    def _advance(self, pace=True):
        if self.t >= self.T:
            self.status = 'матч закончен'
            return
        t = self.t
        f = np.asarray(self.frames[t], np.uint8)
        if bool(self.z['first'][t]) or self.stack is None:
            self.stack = deque([f] * DM.stack, maxlen=DM.stack)
        else:
            self.stack.append(f)
        self.probe.begin(0, 1)
        info = self.agent.explain(np.stack(self.stack), self.z['vec'][t], bool(self.z['first'][t]))
        arrays, scalars = xray.live_snapshot(self.model, self.probe, self.agent.h)
        self.probe.end()
        pred, want = info['action'], self.z['actions'][t]
        same = [int(pred[k]) == int(want[k]) for k in range(4)]
        for k, h in enumerate(('move', 'turn', 'fire', 'weapon')):
            self.agree[h] += same[k]
        self.agree['all'] += int(all(same))
        game = dict(frags=float(self.z['counters'][t, 0]), deaths=float(self.z['counters'][t, 1]),
                    hp=float(self.z['vec'][t, 0]) * 100.0, ammo=float(self.z['vec'][t, 2]) * 100.0,
                    stuck=False, seed=int(self.z['seed']), t=t, of=self.T,
                    agree={h: self.agree[h] / (t + 1) for h in self.agree})
        scalars.update(step=t, move=int(pred[0]), turn=int(pred[1]), fire=int(pred[2]), weapon=int(pred[3]),
                       teacher_move=int(want[0]), teacher_turn=int(want[1]))
        self._publish(arrays, scalars, np.repeat(f[..., None], 3, -1), game)
        self.status = f'реплей {t + 1}/{self.T}'
        self.t += 1
        if pace:
            with self.lock:
                speed = self.req['speed']
            time.sleep(1.0 / max(1.0, speed))

    def run(self):
        while True:
            with self.lock:
                run, once = self.req['running'], self.req.pop('step_once', False)
                reset = self.req.pop('reset', False)
            if reset:
                self.agent.reset()
                self.stack, self.t, self.agree = None, 0, {h: 0 for h in self.agree}
            if not run and not once:
                time.sleep(0.05)
                continue
            try:
                self._advance()
            except Exception as e:
                self.status = f'ошибка: {e}'
                time.sleep(0.5)

    def matrix(self, name):
        if name in xray.MATS:
            return xray.full_matrix(self.model, self.agent.h, name), self.t
        return None, None


class WatchSession(Session):
    def __init__(self, a):
        super().__init__()
        self.dir = a.dir
        self.path = self.npz_path = None
        self.mtime = 0.0
        self.mode, self.status = 'BC TRAIN', 'ожидание снапшота'
        self.rolling_plan = False  # the snapshot already carries the batch's std/dc_ratio
        self.req['running'] = True
        self._reload()

    def _find(self):
        found = glob.glob(os.path.join(self.dir, '**', '*xray_latest.json'), recursive=True)
        return max(found, key=os.path.getmtime) if found else None

    def _reload(self):
        p = self._find()
        if not p:
            return
        m = os.path.getmtime(p)
        if m == self.mtime:
            return
        try:
            meta = json.load(open(p))
            npz = p.replace('.json', '.npz')
            z = np.load(npz)
            arrays = {k: z[k] for k in z.files}
            arrays['frame'] = None
            for k in xray.MATS:
                if k in arrays:
                    arrays[k] = xray.downsample_mat(arrays[k])
            for k in ('fc', 'fc_std', 'rglru', 'rglru_std', 'l1', 'conv1', 'conv2', 'conv3', 'plan_x', 'plan_dx'):
                if k not in arrays:
                    arrays[k] = np.zeros((1, 8, 16), np.float32) if 'plan' in k or 'conv' in k else np.zeros(1, np.float32)
            scalars = {k: float(v) for k, v in meta.items() if isinstance(v, (int, float))}
            scalars.update({f'grad_{k}': float(v) for k, v in (meta.get('grad') or {}).items()})
            scalars.update({f'loss_{k}': float(v) for k, v in (meta.get('losses') or {}).items()})
            for k in ('fc_dead', 'rglru_dead', 'conv1_dead', 'conv2_dead', 'conv3_dead'):
                if k in z.files:
                    scalars[k] = float(z[k])
            self._publish(arrays, scalars, None, None)
            self.mode = str(meta.get('mode', 'TRAIN'))
            self.status = f'обновление {time.strftime("%H:%M:%S", time.localtime(m))}'
            self.jpg = _gray_jpg(z['frame']) if 'frame' in z.files else None
            self.npz_path, self.mtime = npz, m
        except (OSError, ValueError, KeyError):  # a writer is replacing the files this instant
            pass

    def run(self):
        while True:
            self._reload()
            time.sleep(0.2)

    def matrix(self, name):
        if name in xray.MATS and self.npz_path and os.path.exists(self.npz_path):
            with np.load(self.npz_path) as z:
                return z[name], self.step
        return None, None


def _arg():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['live', 'replay', 'watch'], default='live')
    ap.add_argument('--ckpt', help='BC/PPO checkpoint (.pt); v5, v6 and v6.1 are detected')
    ap.add_argument('--npz', help='replay match (data/dm/r0/ep_*.npz)')
    ap.add_argument('--dir', help='run folder for --mode watch')
    ap.add_argument('--map', default='MAP01', help='Doom map for live (default MAP01)')
    ap.add_argument('--variant', default='base')
    ap.add_argument('--pwad', action='append', default=[])
    ap.add_argument('--seed', type=int, default=50000)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--steps', type=int, default=0, help='headless: run N steps and print the liveness table')
    return ap.parse_args()


def main():
    a = _arg()
    if a.mode in ('live', 'replay') and not a.ckpt:
        raise SystemExit('--ckpt is required for live/replay')
    if a.mode == 'replay' and not a.npz:
        raise SystemExit('--npz is required for replay')
    if a.mode == 'watch' and not a.dir:
        raise SystemExit('--dir is required for watch')
    session = {'live': LiveSession, 'replay': ReplaySession, 'watch': WatchSession}[a.mode](a)
    if a.steps:
        print(json.dumps(session.summary(a.steps), ensure_ascii=False, indent=1), flush=True)
        return
    threading.Thread(target=session.run, daemon=True).start()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(session))
    srv.daemon_threads = True
    print(f'X-Ray: http://127.0.0.1:{a.port} ({a.mode})', flush=True)
    srv.serve_forever()


def make_handler(session):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype='application/json', code=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ('/', '/xray'):
                with open(os.path.join(HERE, 'xray_ui.html'), encoding='utf-8') as fh:
                    return self._send(fh.read(), 'text/html; charset=utf-8')
            if u.path == '/api/xray':
                return self._send(session.payload())
            if u.path == '/api/control':
                session.control(q)
                return self._send({'ok': True})
            if u.path == '/frame.jpg':
                with session.lock:
                    img = session.jpg
                return self._send(img, 'image/jpeg') if img else self._send({'error': 'not yet'}, code=404)
            if u.path == '/api/matrix':
                m, step = session.matrix(q.get('name', ''))
                if m is None:
                    return self._send({'error': 'not found'}, code=404)
                return self._send(dict(name=q['name'], step=step, data=np.asarray(m, np.float32).tolist()))
            return self._send({'error': 'not found'}, code=404)
    return H


if __name__ == '__main__':
    main()
