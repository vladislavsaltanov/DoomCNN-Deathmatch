"""The deathmatch dashboard, apart from the first section's panel: a live match (teacher or network),
the minimap, the network and its memory, and the training charts of the dm_* runs. Read-only towards
the project: it never writes to runs/ or data/.

    python -m doomagent.dm.dashboard            # then open http://127.0.0.1:8766
"""
import argparse
import ctypes
import glob
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from doomagent.dm.actions import HEADS, MOVE_NAMES, TURN_DEG
from doomagent.dm.config import DM, MODES, VARIANTS_DIR

# the values of every head, for the charts
VALUES = dict(move=list(MOVE_NAMES), turn=[f'{d:+g}°' for d in TURN_DEG], fire=['no', 'fire'], weapon=['keep', 'next'])
from doomagent.dm.live import DMLive

HERE = os.path.dirname(os.path.abspath(__file__))
VIEWS = ('screen', 'map', 'brain', 'memory')
BOOT = str(time.time())  # a new value after a restart: the page then reconnects its picture streams


def _read_json(p):
    try:
        with open(p, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _run_name(p):
    return os.path.basename(p).split('.pt.')[0]


def dm_runs():
    # every dm_* training run: from its log (after the first evaluation) or its progress file
    names = {_run_name(p) for p in glob.glob('runs/dm/*.pt.log.json') + glob.glob('runs/dm/*.pt.progress.json')}
    out = []
    for name in names:
        files = [f'runs/dm/{name}.pt.{k}.json' for k in ('log', 'progress')]
        last = max((os.path.getmtime(f) for f in files if os.path.exists(f)), default=0)
        log = (_read_json(files[0]) or {}).get('log', [])
        best = max((r['val_score'] for r in log if 'val_score' in r), default=None)
        out.append(dict(name=name, updated=last, active=time.time() - last < 5 * 60, best=best,
                        epochs_done=log[-1]['epoch'] if log else 0))
    return sorted(out, key=lambda r: -r['updated'])


def dm_train(name):
    name = os.path.basename(name)  # no paths from the query string
    d = {k: _read_json(f'runs/dm/{name}.pt.{k}.json') for k in ('progress', 'live', 'log')}
    return dict(name=name, heads=list(HEADS), values=VALUES, teacher=_teacher_frags(), **d)


# --- CorticalLoop Stage 3 live card: progress sidecar (future runs) or stdout log tail (current run) ---
_S3_GROUP = re.compile(r'^\s*\[(.+?)\] ep=(\d+)/(\d+) group=(\d+) steps=(\d+) \(([\d.]+)s\)')
_S3_EPOCH = re.compile(r'^\[(.+?)\] ep=(\d+)/(\d+) (\{.*\})\s*$')
_S3_SANITY = re.compile(r'^\[MAP01 sanity (.+?)\] (\{.*\})\s*$')


def parse_s3_log(text):
    out = dict(arm=None, epoch=0, epochs=0, group=None, steps=None, epoch_s=None, history=[], sanity={}, done=False)
    for line in text.splitlines():
        m = _S3_GROUP.match(line)
        if m:
            out.update(arm=m.group(1), epoch=int(m.group(2)), epochs=int(m.group(3)), group=int(m.group(4)),
                       steps=int(m.group(5)), epoch_s=float(m.group(6)))
            continue
        m = _S3_EPOCH.match(line)
        if m:
            try:
                d = json.loads(m.group(4))
            except ValueError:  # partial line: the trainer is mid-print
                continue
            out.update(arm=m.group(1), epoch=int(m.group(2)), epochs=int(m.group(3)))
            out['history'].append(d)
            continue
        m = _S3_SANITY.match(line)
        if m:
            try:
                out['sanity'][m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
            continue
        if 'Saved Stage 3 report' in line:
            out['done'] = True
    return out


def gate_table(report, arm='arm_a_mf'):
    a = (report or {}).get(arm)
    if not a:
        return []
    rows = []

    def row(key, name, value, threshold, ok):
        rows.append(dict(key=key, name=name, value=value, threshold=threshold, ok=bool(ok)))

    def ge(v, t):
        return v is not None and v >= t

    def lt(v, t):
        return v is not None and v < t

    worst = None
    for k in (a.get('k_sweep') or {}).values():
        for norms in (k.get('x_norms'), k.get('z_norms')):
            if norms and min(norms) > 0:
                r = max(norms) / min(norms)
                worst = r if worst is None else max(worst, r)
    row('norms', 'нормы K=1..8 (рост)', round(worst, 3) if worst else None, '<1.3', lt(worst, 1.3))
    k4 = a.get('k4') or {}
    row('pre_std', 'plan_pre_std', k4.get('plan_pre_std'), '>=0.75', ge(k4.get('plan_pre_std'), 0.75))
    row('dc', 'plan_dc_ratio', k4.get('plan_dc_ratio'), '<0.15', lt(k4.get('plan_dc_ratio'), 0.15))
    row('erank', 'erank', k4.get('erank'), '>=25', ge(k4.get('erank'), 25))
    row('slot_cos', 'slot_cos_mean', k4.get('slot_cos_mean'), '<0.90', lt(k4.get('slot_cos_mean'), 0.90))
    row('slot_mass', 'slot_mass_min', k4.get('slot_mass_min'), '>0.0625', (k4.get('slot_mass_min') or 0) > 0.0625)
    p = a.get('probes') or {}
    lc, lc_pca = p.get('lc_auc_p_pre'), p.get('lc_auc_pca_z0')
    row('lc', 'lc_auc', lc, '>0.71 и >PCA', ge(lc, 0.71) and lc > 0.71 and (lc_pca is None or lc > lc_pca))
    row('stuck_auc', 'stuck_auc', p.get('stuck_auc_p_pre'), '>PCA',
        p.get('stuck_auc_p_pre') is not None and p.get('stuck_auc_pca_z0') is not None
        and p['stuck_auc_p_pre'] > p['stuck_auc_pca_z0'])
    s = report.get('map01_sanity_eval') or {}
    base = s.get('baseline') or {}
    row('frags', 'MAP01 frags', base.get('frags'), '>=3.5', ge(base.get('frags'), 3.5))
    row('stuck', 'MAP01 stuck_share', base.get('stuck_share'), '<0.08', lt(base.get('stuck_share'), 0.08))
    others = [s[m]['frags'] for m in ('zero_plan', 'freeze_memory') if (s.get(m) or {}).get('frags') is not None]
    diff = round(base['frags'] - max(others), 3) if base.get('frags') is not None and others else None
    row('causal', 'причинность (baseline − max(zero,freeze))', diff, '>0', diff is not None and diff > 0)
    return rows


_S3_TXT_CACHE = {}


def _read_text_cached(path):
    try:
        m = os.path.getmtime(path)
    except OSError:
        return None
    hit = _S3_TXT_CACHE.get(path)
    if hit and hit[0] == m:
        return hit[1]
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            text = fh.read()
    except OSError:  # the trainer is replacing the file this instant (Windows)
        return None
    _S3_TXT_CACHE[path] = (m, text)
    return text


def dm_s3(cfg):
    cfg = cfg or {}
    state = dict(source=None, arm=None, epoch=0, epochs=0, group=None, steps=None, epoch_s=None,
                 elapsed_s=None, history=[], sanity={}, done=False)
    prog_txt = _read_text_cached(cfg['progress']) if cfg.get('progress') else None
    if prog_txt:
        try:
            prog = json.loads(prog_txt)
            state['source'] = 'progress'
            for k in ('arm', 'epoch', 'epochs', 'group', 'steps', 'elapsed_s', 'history'):
                if prog.get(k) is not None:
                    state[k] = prog[k]
        except ValueError:
            pass
    if state['source'] is None and cfg.get('log'):
        log_txt = _read_text_cached(cfg['log'])
        if log_txt is not None:
            state['source'] = 'log'
            state.update(parse_s3_log(log_txt))
    gates = None
    rep_txt = _read_text_cached(cfg['report']) if cfg.get('report') else None
    if rep_txt:
        try:
            gates = gate_table(json.loads(rep_txt)) or None
        except ValueError:
            gates = None
    state['gates'] = gates
    return state


def _teacher_frags():
    # the teacher on the val matches: the final one (E3), else the E1 one
    for p in ('reports/dm/e1_teacher/e1_teacher_final.json', 'reports/dm/e1_teacher/e1_teacher.json'):
        frags = (_read_json(p) or {}).get('report', {}).get('teacher', {}).get('frags')
        if frags:
            return frags
    return None


_MATCH_CACHE = {}  # npz path -> (mtime, its numbers): finished matches are read once


def _match_numbers(path):
    import numpy as np
    m = os.path.getmtime(path)
    if path not in _MATCH_CACHE or _MATCH_CACHE[path][0] != m:
        z = np.load(path)
        a, c = z['actions'], z['counters']
        frames = path[:-4] + '.frames.npy'
        _MATCH_CACHE[path] = (m, dict(
            steps=len(a), frags=float(c[-1, 0]), deaths=float(c[-1, 1]), hits=float(c[-1, 2]),
            fire=int(a[:, 2].sum()), switch=int(a[:, 3].sum()), bot=int(z['bot_visible'].sum()),
            modes=np.bincount(z['modes'], minlength=len(MODES)).tolist(),
            weapons=np.bincount(z['weapon'].astype(int), minlength=8).tolist(), mtime=m,
            bytes=os.path.getsize(path) + (os.path.getsize(frames) if os.path.exists(frames) else 0)))
    return _MATCH_CACHE[path][1]


def dm_record():
    # the top strip: a recording or an evaluation in progress, and the training run, if one is active
    return dict(_record_plan(), train=_train_status(), teacher=_teacher_frags())


def _train_status():
    # the newest active run: where it is, time left (training and its val checks together), the last check
    run = next((r for r in dm_runs() if r['active']), None)
    if run is None:
        return None
    p = _read_json(f'runs/dm/{run["name"]}.pt.progress.json') or {}
    log = (_read_json(f'runs/dm/{run["name"]}.pt.log.json') or {}).get('log', [])
    if not p.get('epochs') or not p.get('n_batches'):
        return dict(name=run['name'], done=None, eta_s=None, last=log[-1] if log else None, progress=p)
    done = ((p['epoch'] - 1) * p['n_batches'] + p['batch']) / (p['epochs'] * p['n_batches'])
    spent = p['t'] - p['start']
    last = None
    if log:
        last = {k: v for k, v in log[-1].items() if k != 'holdout_acc_per_value'}
        fire = (log[-1].get('holdout_acc_per_value') or {}).get('fire') or [None, None]
        last['holdout_fire_recall'] = fire[1]  # share of the teacher's shots the network also fires
    return dict(name=run['name'], done=done, eta_s=spent * (1 - done) / done if done > 0 else None,
                last=last, progress={k: p.get(k) for k in ('epoch', 'batch', 'n_batches', 'epochs')})


def _record_plan():
    # what is recorded, the finished matches and their numbers, the live workers
    from doomagent.dm.livetap import LIVE_DIR, STALE_S
    from doomagent.dm.weapons import WEAPONS
    plan = _read_json(os.path.join(LIVE_DIR, 'record.json'))
    now = time.time()
    workers = []
    for p in sorted(glob.glob(os.path.join(LIVE_DIR, '*.json'))):
        w = _read_json(p)
        if os.path.basename(p) != 'record.json' and not p.endswith('.done.json') and w and now - w.get('time', 0) < STALE_S:
            workers.append(w)
    if not plan:
        return dict(plan=None, workers=workers)
    if plan.get('kind') in ('eval', 'ppo'):  # matches are listed by the workers, nothing is saved
        return _eval_progress(plan, workers, now)
    rows = []
    for p in glob.glob(os.path.join(plan['out'], 'ep_*.npz')):
        try:
            rows.append(_match_numbers(p))
        except (OSError, ValueError, KeyError):  # being written
            pass
    rows.sort(key=lambda r: r['mtime'])
    steps = sum(r['steps'] for r in rows)
    new = [r for r in rows if r['mtime'] >= plan['start']]
    rate = len(new) / max(now - plan['start'], 1.0)
    left = max(plan['total'] - len(rows), 0)
    weapons = [sum(r['weapons'][s] for r in rows) for s in range(8)]
    metrics = None
    if rows:
        metrics = dict(
            frags=sum(r['frags'] for r in rows) / len(rows), deaths=sum(r['deaths'] for r in rows) / len(rows),
            kd=sum(r['frags'] for r in rows) / max(sum(r['deaths'] for r in rows), 1.0),
            hits=sum(r['hits'] for r in rows) / len(rows), fire_share=sum(r['fire'] for r in rows) / steps,
            switch_share=sum(r['switch'] for r in rows) / steps, bot_share=sum(r['bot'] for r in rows) / steps,
            mode_share={m: sum(r['modes'][i] for r in rows) / steps for i, m in enumerate(MODES)},
            weapon_share={WEAPONS[s].name: weapons[s] / steps for s in WEAPONS if weapons[s]},
            frags_per_match=[r['frags'] for r in rows[-60:]])
    return dict(plan=plan, workers=workers, done=len(rows), steps=steps,
                gb=sum(r['bytes'] for r in rows) / 1e9, per_min=60 * rate,
                eta_s=left / rate if new and left else (0 if not left else None), metrics=metrics)


def _eval_progress(plan, workers, now):
    from doomagent.dm.livetap import LIVE_DIR
    done = []
    for p in glob.glob(os.path.join(LIVE_DIR, '*.done.json')):
        done += [d for d in (_read_json(p) or []) if d.get('time', 0) >= plan['start']]
    done.sort(key=lambda d: d['time'])
    rate = len(done) / max(now - plan['start'], 1.0)
    left = max(plan['total'] - len(done), 0)
    metrics = None
    if done:
        n = len(done)
        metrics = dict(frags=sum(d['frags'] for d in done) / n, deaths=sum(d['deaths'] for d in done) / n,
                       kd=sum(d['frags'] for d in done) / max(sum(d['deaths'] for d in done), 1.0),
                       best_bot=sum(d['best_bot'] for d in done) / n, first_share=sum(bool(d['first']) for d in done) / n,
                       frags_per_match=[d['frags'] for d in done[-60:]])
    return dict(plan=plan, workers=workers, done=len(done), per_min=60 * rate,
                eta_s=left / rate if done and left else (0 if not left else None), metrics=metrics)


def dm_neurons(run):
    # neuron maps of this run's network kind (m0 or m1), newest first
    kind = next((k for k in os.path.basename(run).split('_') if k in ('m0', 'm1')), None)
    if kind is None:
        return dict(images=[])
    files = sorted(glob.glob(f'artifacts/dm/**/*_select_{kind}.png', recursive=True), key=os.path.getmtime, reverse=True)
    return dict(images=[dict(name=os.path.basename(f), mtime=os.path.getmtime(f)) for f in files])


def dm_options():
    # BC and DAgger models sit in runs/dm, a PPO run's in its own folder (best.pt and copies like runs/dm/e6/*.pt);
    # its periodic snapshots and its training state are left out
    found = glob.glob('runs/dm/*.pt') + glob.glob('runs/dm/*/*.pt')
    models = sorted((p for p in found if not os.path.basename(p).startswith(('step_', 'state'))),
                    key=os.path.getmtime, reverse=True)
    variants = ['base']
    try:
        from doomagent.variants import load_variants
        variants += [v.name for v in load_variants(root=VARIANTS_DIR)]
    except Exception:  # no deathmatch variants yet (D3)
        pass
    return dict(models=['auto', 'teacher'] + [m.replace('\\', '/') for m in models], variants=variants)


_FIG_LOCK, _FIG_CACHE = threading.Lock(), {}


def ppo_runs():
    # PPO runs (runs/dm/<run>/log.jsonl), the most recently written first, with their last numbers
    out = []
    for p in sorted(glob.glob('runs/dm/*/log.jsonl'), key=os.path.getmtime, reverse=True):
        run = os.path.basename(os.path.dirname(p))
        last = ev = None
        try:
            with open(p, encoding='utf-8') as fh:
                for line in fh:
                    if '"kind": "eval"' in line:
                        ev = line
                    last = line
            last, ev = json.loads(last) if last else None, json.loads(ev) if ev else None
        except (OSError, ValueError):
            pass
        out.append(dict(run=run, mtime=os.path.getmtime(p), step=last and last.get('step'),
                        val=ev and ev.get('val_score'), val_step=ev and ev.get('step')))
    return out


def ppo_figure_png(run):
    # the PPO curves of a run (reports.ppo_figure) as PNG bytes, redrawn when its log grows; matplotlib is not
    # thread-safe, so one drawing at a time
    p = os.path.join('runs', 'dm', run, 'log.jsonl')
    if not re.fullmatch(r'[\w.-]+', run) or not os.path.exists(p):
        return None
    key = (run, os.path.getmtime(p))
    with _FIG_LOCK:
        if key not in _FIG_CACHE:
            import tempfile
            from doomagent.dm.reports import ppo_figure
            with open(p, encoding='utf-8') as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            tmp = os.path.join(tempfile.gettempdir(), f'dm_ppo_{run}.png')
            ppo_figure(rows, tmp, 11.90)
            with open(tmp, 'rb') as fh:
                _FIG_CACHE.clear()
                _FIG_CACHE[key] = fh.read()
        return _FIG_CACHE[key]


def make_handler(dm, system=None, s3=None):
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

        def _mjpeg(self, which):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            seen = -1
            try:
                while True:
                    dm.seen[which] = time.time()  # someone watches: keep drawing it
                    with dm.lock:
                        img = getattr(dm, which)
                    if img is not None and id(img) != seen:
                        seen = id(img)
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(img)).encode() + b'\r\n\r\n' + img + b'\r\n')
                    time.sleep(1 / 35)
            except (ConnectionError, OSError):
                return

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ('/', '/dm'):
                with open(os.path.join(HERE, 'dashboard_dm.html'), encoding='utf-8') as fh:
                    return self._send(fh.read(), 'text/html; charset=utf-8')
            if u.path.startswith('/live/') and u.path.endswith('.mjpg') and u.path[6:-5] in VIEWS:
                return self._mjpeg(u.path[6:-5])
            if u.path == '/api/live':
                with dm.lock:
                    req = {k: v for k, v in dm.req.items() if k != 'changed'}
                return self._send(dict(boot=BOOT, state=dm.state, req=req, history=list(dm.history),
                                       series=list(dm.series), heads=list(HEADS), values=VALUES))
            if u.path == '/api/control':
                kw = {k: q[k] for k in ('model', 'variant') if k in q}
                if 'seed' in q:
                    kw['seed'] = int(q['seed'])
                if 'speed' in q:
                    kw['speed'] = float(q['speed'])
                kw.update({k: q[k] == '1' for k in ('running', 'boxes', 'hud') if k in q})
                dm.control(**kw)
                return self._send({'ok': True})
            if u.path == '/api/options':
                return self._send(dm_options())
            if u.path == '/api/runs':
                return self._send(dm_runs())
            if u.path == '/api/train':
                return self._send(dm_train(q.get('run', '')))
            if u.path == '/api/record':
                return self._send(dm_record())
            if u.path == '/api/record/img':
                from doomagent.dm.livetap import LIVE_DIR
                w, k = q.get('w', ''), q.get('k', '')
                path = os.path.join(LIVE_DIR, f'{w}.{k}.jpg')
                if re.fullmatch(r'[\w-]+', w) and k in ('screen', 'map') and os.path.exists(path):
                    try:
                        with open(path, 'rb') as fh:
                            return self._send(fh.read(), 'image/jpeg')
                    except OSError:  # the worker is replacing the file this instant (Windows): the next poll gets it
                        pass
                return self._send({'error': 'not found'}, code=404)
            if u.path == '/api/neurons':
                return self._send(dm_neurons(q.get('run', '')))
            if u.path == '/artifact':
                name = q.get('name', '')
                # artifacts sit in one folder per slice (artifacts/dm/e2_pilot/...): found by file name
                found = glob.glob(f'artifacts/dm/**/{name}', recursive=True) if re.fullmatch(r'[\w.-]+\.png', name) else []
                path = found[0] if found else ''
                if path and '..' not in name:
                    with open(path, 'rb') as fh:
                        return self._send(fh.read(), 'image/png')
                return self._send({'error': 'not found'}, code=404)
            if u.path == '/api/system':
                return self._send(dict(now=system.now if system else {}))
            if u.path == '/api/place.jpg':  # the live game's place maps (dm.liveplace), redrawn every few seconds
                with dm.lock:
                    img = dm.place
                return self._send(img, 'image/jpeg') if img else self._send({'error': 'not yet'}, code=404)
            if u.path == '/api/ppo':
                return self._send(dict(runs=ppo_runs()))
            if u.path == '/api/s3':
                return self._send(dm_s3(s3))
            if u.path == '/api/ppo/figure.png':
                png = ppo_figure_png(q.get('run', ''))
                return self._send(png, 'image/png') if png else self._send({'error': 'no run'}, code=404)
            return self._send({'error': 'not found'}, code=404)

    return H


def main():
    from doomagent.dashboard import System
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8766)
    ap.add_argument('--s3-log', default=None, help='stdout log of a running Stage 3 training (tail mode)')
    ap.add_argument('--s3-progress', default='runs/dm/corticalloop_s3_v2/progress.json')
    ap.add_argument('--s3-report', default='reports/dm/corticalloop_s3_v2_report.json')
    a = ap.parse_args()
    if os.name == 'nt':
        ctypes.windll.winmm.timeBeginPeriod(1)  # smooth 35 fps pacing
    s3cfg = dict(log=a.s3_log, progress=a.s3_progress, report=a.s3_report)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(DMLive(DM), System(), s3cfg))
    srv.daemon_threads = True
    print(f'deathmatch dashboard: http://127.0.0.1:{a.port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
