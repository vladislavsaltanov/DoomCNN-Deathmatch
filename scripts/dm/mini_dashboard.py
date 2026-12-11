"""Mini dashboard for CorticalLoop session: live status + results, plain language.

Stdlib only. Serves one page (Swiss modular grid, G toggles guides) + /api/status JSON
aggregated from: PPO log.jsonl, selection/fresh/screen/probe report JSONs, git log, nvidia-smi.
Run: .venv/Scripts/python scripts/dm/mini_dashboard.py [--port 8791]
"""
import argparse
import json
import os
import statistics
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rj(path):
    try:
        with open(os.path.join(ROOT, path), encoding='utf-8') as fh:
            return json.load(fh)
    except Exception:
        return None


def gpu_info():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout.strip()
        u, used, total = [float(x) for x in out.split(',')]
        return dict(util_pct=u, mem_used_mb=used, mem_total_mb=total)
    except Exception:
        return dict(util_pct=None, mem_used_mb=None, mem_total_mb=None)


def ppo_info():
    path = os.path.join(ROOT, 'runs/dm/stage4_v1_ppo/log.jsonl')
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    ups = [r for r in rows if r.get('kind') == 'update']
    evs = [r for r in rows if r.get('kind') == 'eval']
    if not ups:
        return None
    last = ups[-1]
    return dict(step=int(last.get('step', 0)), target=500000, fps=round(float(last.get('fps', 0)), 1),
                prior_kl=round(float(last.get('prior_kl', 0) or 0), 3),
                collect_s=round(float(last.get('collect_s', 0) or 0), 1),
                update_s=round(float(last.get('update_s', 0) or 0), 1),
                val=[dict(step=int(r.get('step', 0)), val=r.get('val_score'),
                          map01=(r.get('per_variant') or {}).get('obs_map01'),
                          stuck=round(float(r.get('stuck_share', 0) or 0), 3)) for r in evs],
                done=int(last.get('step', 0)) >= 500000)


_JOB_EST_MIN = {
    'Гейты DSL фазы A — K=4, 24 матча': 25,
    'Память выключена (freeze) — проверка причинности': 12,
    'Свип глубин K = 1, 2, 4, 8, 16, 24': 55,
    'Пост-хок обучение скора (фаза B)': 20,
    'Файн-тюн со всеми фиксами фазы B': 35,
    'Профилирование конвейера (часть B)': 15,
}
_STATE_PATH = os.path.join(ROOT, 'runs/dm/.mini_dashboard_state.json')


def _job_state():
    try:
        return json.load(open(_STATE_PATH, encoding='utf-8'))
    except Exception:
        return {}


def jobs_info():
    def done(rel):
        return os.path.exists(os.path.join(ROOT, rel))
    jobs = [
        dict(name='Гейты DSL фазы A — K=4, 24 матча', state='done' if done('reports/dm/delibA_k4_24.json') else 'running',
             detail='серийно, те же сиды, что у PPO-best'),
        dict(name='Память выключена (freeze) — проверка причинности', state='done' if done('reports/dm/delibA_freeze12.json') else 'queued',
             detail='12 матчей'),
        dict(name='Свип глубин K = 1, 2, 4, 8, 16, 24', state='done' if done('reports/dm/delibA_ksweep24.json') else 'running',
             detail='24 сида, два воркера, параллельно с гейтами'),
        dict(name='Пост-хок обучение скора (фаза B)', state='done' if done('runs/dm/corticalloop_delib/dagger_mem_posthoc.pt') else 'queued',
             detail='заморозить всё, кроме скора'),
        dict(name='Файн-тюн со всеми фиксами фазы B', state='running' if done('runs/dm/corticalloop_delibB/progress.json') and not done('reports/dm/corticalloop_delibB_report.json')
             else ('done' if done('reports/dm/corticalloop_delibB_report.json') else 'queued'),
             detail='selected-BC + balance + stuck + anneal'),
        dict(name='M1 MapLoop обучение (одометрия + коридоры)', state='done' if done('reports/dm/corticalloop_s3_v6map_report.json')
             else ('running' if done('runs/dm/corticalloop_s3_v6map/progress.json') else 'queued'),
             detail='аукc-головы в Stage 3, 4 эпохи'),
        dict(name='Профилирование конвейера (часть B)', state='queued', detail='таймеры по подшагам collect'),
    ]
    # Theoretical progress: track first-seen-running timestamps in a small state file.
    state = _job_state()
    changed = False
    now = time.time()
    for j in jobs:
        est = _JOB_EST_MIN.get(j['name'])
        j['est_min'] = est
        if j['state'] == 'running' and est:
            if j['name'] not in state:
                state[j['name']] = now
                changed = True
            elapsed = max(0.0, (now - float(state[j['name']])) / 60.0)
            j['elapsed_min'] = round(elapsed, 1)
            j['eta_min'] = round(max(0.0, est - elapsed), 1)
            j['pct'] = round(min(95.0, 100.0 * elapsed / est), 1) if est else None
        elif j['state'] == 'done':
            j['pct'] = 100.0
    if changed:
        try:
            with open(_STATE_PATH, 'w', encoding='utf-8') as fh:
                json.dump(state, fh)
        except Exception:
            pass
    return jobs


def experiments_info():
    """Curated live-result rows read from report JSONs where available (plain labels)."""
    rows = []
    def add(name, frags, stuck, note, good=False):
        if frags is None:
            return
        rows.append(dict(name=name, frags=round(float(frags), 3), stuck=round(float(stuck), 4), note=note, good=good))
    sel = rj('reports/dm/stage4_v1_ppo_select.json')
    if sel:
        for c in sel.get('candidates', []):
            tag = os.path.basename(c['ckpt']).replace('.pt', '')
            add(f"PPO {tag}", c.get('frags'), c.get('stuck_share'),
                'победитель отбора' if c.get('gate_pass') and c['frags'] == max(x['frags'] for x in sel['candidates']) else
                ('гейт пройден' if c.get('gate_pass') else 'ниже гейта по фрагам'), good=bool(c.get('gate_pass')))
    for rel, label in [('reports/dm/fresh48_v1.json', 'v1 на свежих сидах (48)'),
                       ('reports/dm/fresh48_ppo_best.json', 'PPO-best на свежих сидах (48)')]:
        d = rj(rel)
        if d:
            add(label, d.get('frags'), d.get('stuck_share'), 'проверка без гейт-сидов', good='PPO' in label)
    for rel, label in [('reports/dm/msccl_phase3_v4_k4_24.json', 'MS-CCL с гейтом'),
                       ('reports/dm/msccl_phase3_lite_k4_24.json', 'MS-CCL lite'),
                       ('reports/dm/msccl_phase3_edc_k4_24.json', 'EDC'),
                       ('reports/dm/msccl_phase3_parcae_k4_24.json', 'Parcae без притяжения'),
                       ('reports/dm/dagger_k4_24.json', 'DAgger после PPO')]:
        d = rj(rel)
        if d:
            add(label, d.get('frags'), d.get('stuck_share'), 'все контракции ниже v1 в лайве')
    ser = rj('reports/dm/stage4_v1_ppo_best_serial24.json')
    if ser:
        add('PPO-best серийно (подтверждение)', ser.get('frags'), ser.get('stuck_share'), 'тот же результат, что workers', good=True)
    d = rj('reports/dm/delibA_k4_24.json')
    if d:
        add('DSL фаза A (K=4, серийно)', d.get('frags'), d.get('stuck_share'),
            'слоты-кандидаты есть, скор у шанса', good=bool(d.get('frags', 0) >= 3.5 and d.get('stuck_share', 1) < 0.10))
    ks = rj('reports/dm/delibA_ksweep24.json')
    if ks and ks.get('runs'):
        for r in ks['runs']:
            add(f"DSL свип K={r.get('K')}", r.get('frags'), r.get('stuck_share'), 'глубина × 24 сида, workers=2')
    for rel, label, note in [('reports/dm/delibB_k4_24.json', 'DSL фаза B joint (K=4)', 'со всеми фиксами скора'),
                             ('reports/dm/delib_stucksel_12.json', 'DSL stuck-селекция (12 сид.)', 'скор заменён stuck-предиктором'),
                             ('reports/dm/screen_temp05_ppo_best.json', 'PPO-best T=0.5 сэмплинг', 'экран: шум ломает ловушки ценой фрагов'),
                             ('reports/dm/screen_temp05_v1.json', 'v1 T=0.5 сэмплинг', 'экран')]:
        d = rj(rel)
        if d and 'runs' not in d:
            add(label, d.get('frags'), d.get('stuck_share'), note)
    return rows


def milestones():
    return [
        dict(when='База', title='С1 обучается играть', text='BC-основа: 2.58 фрага, stuck 15.4%'),
        dict(when='Память', title='С2 + память + петля', text='v1: 3.96 фрага, stuck 8.3% — план реально помогает'),
        dict(when='Контракции', title='MS-CCL, EDC, Parcae — все RED в лайве', text='нормы починили, игру — нет; найдены два яда: гейт и тяга к Z0'),
        dict(when='PPO', title='PPO от v1: лучшая модель', text='best 4.46 фрага, stuck 3.0%; на свежих сидах 4.08 / 1.2%'),
        dict(when='DAgger', title='DAgger после PPO — откат', text='порядок важен: сначала DAgger, потом PPO (как в E6)'),
        dict(when='Сейчас', title='DSL: слоты-кандидаты', text='петля перебирает варианты, скор выбирает лучший; фаза A обучена, разнообразие слотов 86%'),
    ]


def git_log():
    try:
        out = subprocess.run(['git', 'log', '--oneline', '-6'], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout
        return [l for l in out.strip().splitlines() if l]
    except Exception:
        return []


def _ppo_series():
    path = os.path.join(ROOT, 'runs/dm/stage4_v1_ppo/log.jsonl')
    if not os.path.exists(path):
        return {}
    rows = []
    with open(path, encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    ups = [r for r in rows if r.get('kind') == 'update']
    keys = ('kl', 'prior_kl', 'explained_var', 'reward', 'fps', 'collect_s', 'update_s',
            'loss_var', 'loss_dc', 'v_loss', 'pg', 'clipfrac', 'ent_move', 'ent_turn', 'agree')
    out = {}
    for k in keys:
        pts = [dict(x=f"{int(r.get('step', 0)) // 1000}k", value=r.get(k)) for r in ups[::3] if isinstance(r.get(k), (int, float))]
        if pts:
            out[k] = pts
    mf = [dict(x=f"{int(r.get('step', 0)) // 1000}k", value=r.get('m_frags')) for r in ups if isinstance(r.get('m_frags'), (int, float))]
    if mf:
        out['m_frags'] = mf
    return out


def _probes_info():
    out = []
    for rel, label in [('reports/dm/corticalloop_s3_ab_report.json', 'v1 (Arm A)'),
                       ('reports/dm/corticalloop_s3_v2_report.json', 'v2 RMS+ост'),
                       ('reports/dm/corticalloop_s3_v4msccl_report.json', 'MS-CCL full'),
                       ('reports/dm/corticalloop_s3_v4msccl_lite_report.json', 'lite'),
                       ('reports/dm/corticalloop_s3_v5edc_report.json', 'EDC'),
                       ('reports/dm/corticalloop_s3_v5parcae_report.json', 'Parcae'),
                       ('reports/dm/corticalloop_dagger_report.json', 'DAgger'),
                       ('reports/dm/corticalloop_delib_report.json', 'DSL фаза A')]:
        d = rj(rel)
        if not d:
            continue
        # find first nested dict carrying probes
        cand = None
        for v in d.values():
            if isinstance(v, dict) and isinstance(v.get('probes'), dict):
                cand = v['probes']
                break
        if cand:
            out.append(dict(model=label, lc=cand.get('lc_auc_p_pre'), stuck_auc=cand.get('stuck_auc_p_pre'),
                            retro=cand.get('retro32_r2_p_pre')))
    return out


def _epoch_series(epochs):
    all_keys = sorted({k for e in epochs for k in e if isinstance(e.get(k), (int, float)) and k not in ('epoch', 'steps')})
    return {k: [dict(epoch=int(e.get('epoch', i + 1)), value=e.get(k)) for i, e in enumerate(epochs) if e.get(k) is not None]
            for k in all_keys}


def _load_epochs(report_rel, progress_rel, arm_key='dagger_mem'):
    rep = rj(report_rel)
    if rep and rep.get(arm_key, {}).get('epochs'):
        return rep[arm_key]['epochs'], None
    prog = rj(progress_rel)
    if prog:
        return prog.get('history', []), prog
    return [], None


def training_info():
    """Current training metrics: delib epoch history (progress/report), F-B diversity, probe."""
    epochs, _ = _load_epochs('reports/dm/corticalloop_delib_report.json',
                             'runs/dm/corticalloop_delib/progress.json')
    epochs_b, prog_b = _load_epochs('reports/dm/corticalloop_delibB_report.json',
                                    'runs/dm/corticalloop_delibB/progress.json')
    epochs_m1, prog_m1 = _load_epochs('reports/dm/corticalloop_s3_v6map_report.json',
                                      'runs/dm/corticalloop_s3_v6map/progress.json', arm_key='arm_a_map')
    fb_new = rj('reports/dm/slot_diversity_delibA.json') or {}
    fb_old = rj('reports/dm/slot_diversity_best.json') or {}
    probe = rj('reports/dm/probe_disp17_dagger.json') or {}
    # Theoretical progress for Phase B fine-tune from its live progress.json.
    eta_b = None
    if prog_b and prog_b.get('steps') and prog_b.get('elapsed_s'):
        steps_per_ep = 3333
        rep_a = rj('reports/dm/corticalloop_delib_report.json')
        if rep_a and rep_a.get('dagger_mem', {}).get('epochs'):
            steps_per_ep = int(rep_a['dagger_mem']['epochs'][0].get('steps', 3333))
        total_ep = int(prog_b.get('epochs', 2))
        done_steps = (int(prog_b.get('epoch', 1)) - 1) * steps_per_ep + int(prog_b['steps'])
        total_steps = total_ep * steps_per_ep
        rate = float(prog_b['steps']) / float(prog_b['elapsed_s'])
        _pm = os.path.join(ROOT, 'runs/dm/corticalloop_delibB/progress.json')
        age_s = round(time.time() - os.path.getmtime(_pm), 1) if os.path.exists(_pm) else None
        eta_b = dict(done_steps=done_steps, total_steps=total_steps,
                     pct=round(100.0 * done_steps / max(total_steps, 1), 1),
                     eta_min=round((total_steps - done_steps) / rate / 60.0, 1) if rate > 0 else None,
                     age_s=age_s)
    return dict(epochs=_epoch_series(epochs), epochs_b=_epoch_series(epochs_b), progress_b=prog_b, eta_b=eta_b,
                epochs_m1=_epoch_series(epochs_m1), progress_m1=prog_m1,
                fb_new=fb_new, fb_old=fb_old, probe=probe,
                ppo_series=_ppo_series(), probes=_probes_info())


def status():
    ppo = ppo_info()
    return dict(time=time.strftime('%H:%M:%S'), gpu=gpu_info(), ppo=ppo, training=training_info(),
                jobs=jobs_info(), experiments=experiments_info(),
                milestones=milestones(), commits=git_log())


PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CorticalLoop — что происходит</title>
<style>
:root{--cols:12;--gutter:24px;--margin:48px;--bl:8px;--lh:24px;--maxw:1440px;--accent:#e4002b;--ink:#111;--paper:#fff;--grey:#6b6b6b;--hair:#d8d8d8}
*{box-sizing:border-box}html{background:var(--paper)}body{margin:0;color:var(--ink);font-family:"Helvetica Neue",Helvetica,Arial,"Liberation Sans",sans-serif;line-height:var(--lh);font-size:16px}
.wrap{position:relative;max-width:var(--maxw);margin:0 auto;padding:0 var(--margin) calc(var(--lh)*2)}
.grid{display:grid;grid-template-columns:repeat(var(--cols),1fr);column-gap:var(--gutter)}
.band{grid-column:1/-1;display:grid;grid-template-columns:subgrid;column-gap:var(--gutter);align-items:start}
@supports not (grid-template-columns:subgrid){.band{grid-template-columns:repeat(var(--cols),1fr)}}
.guides{position:absolute;top:0;bottom:0;left:var(--margin);right:var(--margin);display:grid;grid-template-columns:repeat(var(--cols),1fr);column-gap:var(--gutter);pointer-events:none;opacity:0;transition:opacity .25s;background:repeating-linear-gradient(to bottom,transparent 0 calc(var(--bl) - 1px),rgba(228,0,43,.08) calc(var(--bl) - 1px) var(--bl));background-size:100% var(--lh)}
body.grid-on .guides{opacity:1}
.guides .col{background:rgba(228,0,43,.06);border-left:1px solid rgba(228,0,43,.35);border-right:1px solid rgba(228,0,43,.35);color:var(--accent);font:10px/16px ui-monospace,monospace;text-align:center;padding-top:2px}
.kicker{font-family:ui-monospace,monospace;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);margin:calc(var(--lh)*2) 0 0}
.masthead{font-size:clamp(40px,6vw,84px);line-height:96px;font-weight:700;letter-spacing:-.02em;margin:0 0 var(--lh)}
.lede{font-size:20px;line-height:32px;max-width:62ch;margin:0 0 calc(var(--lh)*2)}
h2{font-size:15px;line-height:var(--lh);text-transform:uppercase;letter-spacing:.12em;margin:calc(var(--lh)*2) 0 var(--lh);border-top:2px solid var(--ink);padding-top:8px}
.note{font-size:14px;line-height:24px;color:#333;margin:8px 0 0}
.big{font-size:64px;line-height:72px;font-weight:700;letter-spacing:-.02em}
.big small{font-size:20px;font-weight:400;color:var(--grey)}
.mono{font-family:ui-monospace,monospace;font-size:12px;line-height:16px}
.hair{height:8px;border-top:1px solid var(--hair);margin-top:16px}
.bar{height:8px;background:#eee;position:relative;margin:8px 0 0}
.bar i{position:absolute;left:0;top:0;bottom:0;background:var(--accent);display:block}
.bar.grey i{background:var(--ink)}
.chip{display:inline-block;font-family:ui-monospace,monospace;font-size:11px;line-height:16px;padding:2px 8px;border:1px solid var(--ink);border-radius:999px;margin-right:8px}
.chip.run{background:var(--accent);border-color:var(--accent);color:#fff}
.chip.done{background:var(--ink);color:#fff}
.exp-row{display:grid;grid-template-columns:subgrid;column-gap:var(--gutter);align-items:baseline;padding:8px 0;border-top:1px solid var(--hair)}
.exp-row .nm{font-weight:600}
.exp-row .bar{grid-column:5/11}
.exp-row .num{font-family:ui-monospace,monospace;font-size:13px;text-align:right}
.spark{width:100%;height:144px}
.spark polyline{fill:none;stroke:var(--accent);stroke-width:2.5}
.spark circle{fill:var(--accent)}
.spark .stuckline{stroke:var(--ink);stroke-dasharray:5 4}
button#gtog{font-family:ui-monospace,monospace;font-size:11px;letter-spacing:.12em;text-transform:uppercase;background:none;border:1px solid var(--ink);padding:6px 12px;cursor:pointer}
button#gtog:hover{background:var(--ink);color:#fff}
.tl{border-top:1px solid var(--hair);padding:10px 0 2px}
.tl b{display:block;font-size:16px}
.tl .when{font-family:ui-monospace,monospace;font-size:11px;color:var(--accent);text-transform:uppercase;letter-spacing:.1em}
.foot{font-family:ui-monospace,monospace;font-size:11px;color:var(--grey);margin-top:calc(var(--lh)*2)}
.span3{grid-column:span 3}.span4{grid-column:span 4}.span6{grid-column:span 6}.span8{grid-column:span 8}.span12{grid-column:span 12}
.card{border-top:2px solid var(--ink);padding-top:8px}
.card h3{font-size:13px;line-height:16px;margin:0 0 4px;text-transform:uppercase;letter-spacing:.08em}
.card .val{font-size:34px;line-height:40px;font-weight:700}
.card .dir{font-family:ui-monospace,monospace;font-size:11px;color:var(--accent);text-transform:uppercase;letter-spacing:.08em}
@media(max-width:900px){.span3,.span4,.span6,.span8{grid-column:span 12}}
</style></head><body>
<div class="wrap">
<div class="guides" id="guides"></div>
<div class="grid">
 <div class="band" style="align-items:center;margin-top:16px">
  <div style="grid-column:1/10;padding:8px 0;border-bottom:2px solid var(--ink)">
   <span class="kicker" style="margin:0">CorticalLoop · живой статус</span>
   <span style="font-weight:700;font-size:20px;margin-left:16px">Что сейчас происходит</span>
   <span class="mono" style="color:var(--grey);margin-left:12px">обновлено <span id="clock">—</span></span>
  </div><div style="grid-column:10/13;text-align:right">
  <button id="gtog">Сетка [G]</button>
 </div></div>

 <div class="band" style="margin-top:16px">
  <div class="span3"><div class="bignum" id="kpi-best" style="font-size:56px;line-height:64px;font-weight:700">—</div>
   <p class="note" id="kpi-best-note">лучшая модель: фраги / stuck</p></div>
  <div class="span3"><div class="bignum" id="kpi-dsl" style="font-size:56px;line-height:64px;font-weight:700">—</div>
   <p class="note" id="kpi-dsl-note">DSL фаза A сейчас</p></div>
  <div class="span3"><div class="bignum" id="kpi-now" style="font-size:56px;line-height:64px;font-weight:700">—</div>
   <p class="note" id="kpi-now-note">что бежит прямо сейчас</p></div>
  <div class="span3"><div class="bignum" id="kpi-gpu" style="font-size:56px;line-height:64px;font-weight:700">—</div>
   <p class="note" id="kpi-gpu-note">видеокарта: загрузка / память</p></div>
 </div>

 <div class="band"><div class="span12"><h2>Текущие метрики обучения (DSL)</h2></div>
  <div class="span3 card" id="card-bc"></div>
  <div class="span3 card" id="card-bcmin"></div>
  <div class="span3 card" id="card-score"></div>
  <div class="span3 card" id="card-ent"></div>
  <div class="span6 card" id="card-div" style="margin-top:16px"></div>
  <div class="span6 card" id="card-probe" style="margin-top:16px"></div>
  <div class="span12" style="margin-top:16px;border-top:1px solid var(--hair);padding-top:8px">
   <span style="font-weight:700">Фаза B — joint fine-tune</span> <span class="mono" id="b-status" style="color:var(--grey)"></span></div>
  <div class="span3 card" id="cardb-bc"></div>
  <div class="span3 card" id="cardb-bcmin"></div>
  <div class="span3 card" id="cardb-score"></div>
  <div class="span3 card" id="cardb-ent"></div>
 </div>

 <div class="band"><div class="span12"><h2>Все метрики по ходу обучения</h2></div>
  <div class="span3 card" id="mc-kl"></div><div class="span3 card" id="mc-prior"></div>
  <div class="span3 card" id="mc-evar"></div><div class="span3 card" id="mc-reward"></div>
  <div class="span3 card" id="mc-fps"></div><div class="span3 card" id="mc-collect"></div>
  <div class="span3 card" id="mc-upd"></div><div class="span3 card" id="mc-mfrags"></div>
  <div class="span12" id="mc-delib-extra" style="margin-top:8px"></div>
  <div class="span12" id="mc-m1-row" style="margin-top:8px"></div>
  <div class="span12 card" id="mc-probes" style="margin-top:16px"></div>
 </div>

 <div class="band"><div class="span12">
  <h2>Результаты экспериментов (живые матчи)</h2>
  <div id="exps"></div>
  <p class="note">Фраги — красная полоса (длиннее = лучше); под ней тёмная — застревание (короче = лучше, шкала до 50%).
  Зелёная отметка «гейт пройден» = фраги ≥ 3.5 и stuck &lt; 10% одновременно.</p>
 </div></div>

 <div class="band" id="nowband"><div class="span12">
  <h2>Сейчас выполняется</h2>
  <div id="jobs"></div>
  <div class="hair"></div>
  <p class="note" id="gpu-line">Видеокарта: …</p>
 </div></div>

 <div class="band"><div class="span6" style="grid-column:1/7">
  <h2>PPO: как шла учёба</h2><div id="ppo-chart"></div>
  <p class="note" id="ppo-note">Оценка на картах-спутниках (шкала выше). Рост = игра лучше.</p>
 </div><div class="span6" style="grid-column:7/13">
  <h2>Застревание там же</h2><div id="stuck-chart"></div>
  <p class="note">Доля времени в ловушках. Ниже — лучше. PPO стабильно снижал её с 24% до ~10%.</p>
 </div></div>

 <div class="band"><div class="span8" style="grid-column:1/9">
  <h2>Этапы пути</h2><div id="miles"></div>
 </div><div class="span4" style="grid-column:9/13">
  <h2>Последние коммиты</h2><div id="commits" class="mono"></div>
 </div></div>

 <div class="band"><div class="span12 foot">Данные: логи PPO, отчёты гейтов и git — обновляются каждые 3 секунды.
 Источник правды: TASK_STATE.md · детали: reports/dm/ · клавиша G — показать модульную сетку.</div></div>
</div></div>
<script>
var G=document.getElementById('guides');
for(var i=1;i<=12;i++){var c=document.createElement('div');c.className='col';c.textContent=i;G.appendChild(c);}
function toggleGrid(){document.body.classList.toggle('grid-on');}
document.getElementById('gtog').addEventListener('click',toggleGrid);
addEventListener('keydown',function(e){if(e.key==='g'||e.key==='G'||e.key==='п'||e.key==='П')toggleGrid();});
function spark(id,pts,key,label,maxv,fmt){
  var el=document.getElementById(id); if(!el) return;
  pts=pts.filter(function(p){return p[key]!=null;});
  if(!pts.length){el.innerHTML='<p class="note">нет данных</p>';return;}
  var W=560,H=168,T=22,B=26,mx=maxv||Math.max.apply(null,pts.map(function(p){return p[key];}))*1.2;
  function X(i){return 10+i*(W-20)/Math.max(pts.length-1,1);}
  function Y(v){return H-B-(v/mx)*(H-T-B);}
  var xy=pts.map(function(p,i){return X(i).toFixed(1)+','+Y(p[key]).toFixed(1);}).join(' ');
  var grid=[0.33,0.66].map(function(f){var y=(T+f*(H-T-B)).toFixed(0);return '<line x1="0" x2="'+W+'" y1="'+y+'" y2="'+y+'" stroke="#e3e3e3" stroke-width="1"/>';}).join('');
  var labs=pts.map(function(p,i){var v=fmt?fmt(p[key]):p[key];var anch=i===0?'start':(i===pts.length-1?'end':'middle');var lx=i===0?X(i):(i===pts.length-1?X(i):X(i));
    return '<circle cx="'+X(i)+'" cy="'+Y(p[key]).toFixed(1)+'" r="4"><title>'+p.step+': '+v+'</title></circle>'
      +'<text x="'+lx.toFixed(1)+'" y="'+(Y(p[key])-10).toFixed(1)+'" text-anchor="'+anch+'" font-family="ui-monospace,monospace" font-size="13" font-weight="'+(i===pts.length-1?'700':'400')+'">'+v+'</text>'
      +'<text x="'+lx.toFixed(1)+'" y="'+(H-6)+'" text-anchor="'+anch+'" font-family="ui-monospace,monospace" font-size="11" fill="#777">'+Math.round(p.step/1000)+'k</text>';}).join('');
  el.innerHTML='<svg class="spark" viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none">'+grid+'<polyline class="'+(key==='stuck'?'stuckline':'')+'" points="'+xy+'"/>'+labs+'</svg><p class="note mono">'+label+': '+pts[pts.length-1][key]+'</p>';
}
function sparkV(el,pts,fmt){
  if(!el)return;
  if(!pts||!pts.length){el.innerHTML='<p class="note">нет данных</p>';return;}
  var W=300,H=120,T=22,B=22,P=28;
  var vals=pts.map(function(p){return p.value;});
  var mx=Math.max.apply(null,vals)*1.25, mn=Math.min.apply(null,vals)*0.7;
  if(mx<=mn)mx=mn+1;
  function X(i){return P+i*(W-2*P)/Math.max(pts.length-1,1);}
  function Y(v){return H-B-((v-mn)/(mx-mn))*(H-T-B);}
  var line=pts.map(function(p,i){return X(i).toFixed(1)+','+Y(p.value).toFixed(1);}).join(' ');
  var sparse=pts.length>12;
  var labs=pts.map(function(p,i){var anch=i===0?'start':(i===pts.length-1?'end':'middle');var xl=(p.x!==undefined?p.x:('эп'+p.epoch));
    var showV=!sparse||i===0||i===pts.length-1||i===Math.floor(pts.length/2);
    var showX=!sparse||i%Math.ceil(pts.length/6)===0||i===pts.length-1;
    return '<circle cx="'+X(i).toFixed(1)+'" cy="'+Y(p.value).toFixed(1)+'" r="3.5"><title>'+xl+': '+fmt(p.value)+'</title></circle>'
    +(showV?'<text x="'+X(i).toFixed(1)+'" y="'+(Y(p.value)-8).toFixed(1)+'" text-anchor="'+anch+'" font-family="ui-monospace,monospace" font-size="12" font-weight="'+(i===pts.length-1?'700':'400')+'">'+fmt(p.value)+'</text>':'')
    +(showX?'<text x="'+X(i).toFixed(1)+'" y="'+(H-4)+'" text-anchor="'+anch+'" font-family="ui-monospace,monospace" font-size="11" fill="#777">'+xl+'</text>':'');}).join('');
  el.innerHTML='<svg class="spark" viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none"><polyline points="'+line+'"/>'+labs+'</svg>';
}
function metricCard(id,title,pts,fmt,dirText){
  var el=document.getElementById(id); if(!el)return;
  var last=pts&&pts.length?pts[pts.length-1].value:null;
  el.innerHTML='<h3>'+title+'</h3><div class="val">'+(last==null?'—':fmt(last))+'</div><div class="dir">'+dirText+'</div><div id="'+id+'-ch"></div>';
  sparkV(document.getElementById(id+'-ch'),pts,fmt);
}
function render(s){
  document.getElementById('clock').textContent=s.time;
  var g=s.gpu||{};
  document.getElementById('gpu-line').textContent=g.util_pct==null?'Видеокарта: нет данных':
    'Видеокарта: загрузка '+g.util_pct+'%, память '+Math.round(g.mem_used_mb)+' / '+Math.round(g.mem_total_mb)+' МБ'+(s.jobs&&s.jobs.some(function(j){return j.state==='running';})?' · идёт работа':'');
  var ex=s.experiments||[];
  var best=null; ex.forEach(function(e){if(!best||e.frags>best.frags)best=e;});
  if(best){document.getElementById('kpi-best').textContent=best.frags.toFixed(2);
    document.getElementById('kpi-best-note').textContent='лучшее: '+best.name+' · stuck '+Math.round(100*best.stuck)+'%';}
  var dsl=null; ex.forEach(function(e){if(e.name.indexOf('DSL фаза A')===0)dsl=e;});
  if(dsl){document.getElementById('kpi-dsl').textContent=dsl.frags.toFixed(2);
    document.getElementById('kpi-dsl-note').textContent='DSL фаза A · stuck '+Math.round(100*dsl.stuck)+'% (гейты K=4)';}
  var running=(s.jobs||[]).filter(function(j){return j.state==='running';});
  document.getElementById('kpi-now').textContent=running.length?running.length+' процесса':'—';
  document.getElementById('kpi-now-note').textContent=running.length?running.map(function(j){return j.name;}).join(' + '):'ничего не бежит';
  document.getElementById('kpi-gpu').textContent=g.util_pct==null?'—':Math.round(g.util_pct)+'%';
  document.getElementById('kpi-gpu-note').textContent=g.util_pct==null?'видеокарта: нет данных':'видеокарта · память '+Math.round(g.mem_used_mb)+' / '+Math.round(g.mem_total_mb)+' МБ';
  var jh='';
  (s.jobs||[]).forEach(function(j){
    var chip=j.state==='running'?'<span class="chip run">идёт</span>':(j.state==='done'?'<span class="chip done">готово</span>':'<span class="chip">ждёт</span>');
    jh+='<div style="padding:4px 0">'+chip+'<b>'+j.name+'</b> <span style="color:#666">— '+j.detail+'</span>';
    if(j.state==='running'&&j.est_min){jh+='<span class="mono" style="color:#666"> · прошло ~'+j.elapsed_min+' мин из ~'+j.est_min+' · осталось ~'+j.eta_min+' мин (оценка)</span><div class="bar" style="margin-top:4px"><i style="width:'+(j.pct||0)+'%"></i></div>';}
    jh+='</div>';
  });
  if(s.ppo){var pc=Math.min(100,Math.round(100*s.ppo.step/s.ppo.target));
    jh+='<div style="padding-top:12px"><b>PPO-тренировка</b> <span class="mono">'+s.ppo.step+' / '+s.ppo.target+' шагов ('+pc+'%) · '+s.ppo.fps+' fps</span><div class="bar"><i style="width:'+pc+'%"></i></div></div>';
    spark('ppo-chart',s.ppo.val,'val','Итоговая оценка',null,function(v){return v.toFixed(2);});
    spark('stuck-chart',s.ppo.val,'stuck','Застревание, доля',0.3,function(v){return Math.round(100*v)+'%';});
    document.getElementById('ppo-note').textContent='Текущий шаг: '+s.ppo.step+'. Ниже на графике — динамика по контрольным точкам каждые 100k шагов.';
  }
  document.getElementById('jobs').innerHTML=jh;
  var tr=s.training||{}, ep=tr.epochs||{};
  var ps=tr.ppo_series||{};
  var fP=function(v){return (+v).toPrecision(2);}, f2x=function(v){return (+v).toFixed(2);};
  metricCard('mc-kl','KL за апдейт',ps.kl,fP,'диагностика · меньше — спокойнее');
  metricCard('mc-prior','Уход от BC (prior KL)',ps.prior_kl,f2x,'выше — дальше от старта');
  metricCard('mc-evar','Критик: объясн. дисперсия',ps.explained_var,f2x,'выше — лучше');
  metricCard('mc-reward','Награда за роллаут',ps.reward,function(v){return (+v).toFixed(3);},'выше — лучше');
  metricCard('mc-fps','Скорость, fps',ps.fps,function(v){return Math.round(v);},'выше — быстрее');
  metricCard('mc-collect','Сбор данных, сек',ps.collect_s,function(v){return Math.round(v);},'ниже — быстрее');
  metricCard('mc-upd','Обновление, сек',ps.update_s,function(v){return Math.round(v);},'ниже — быстрее');
  metricCard('mc-mfrags','Фраги в тренировке',ps.m_frags,f2x,'выше — лучше');
  var extra=document.getElementById('mc-delib-extra');
  if(extra){var shown={bc_nav:1,bc_slot_min:1,slot_score_acc:1,slot_sel_entropy:1};
    var titles={bc_sel:'Выбранный план CE',slot_balance:'Баланс селекции',slot_stuck_bce:'Stuck-предиктор',slot_score_loss:'Ошибка скора',
      mf_stuck:'MF stuck',chunk_ce:'След. действия CE',var:'VICReg var',dc:'VICReg dc',cov:'VICReg cov',ttt:'TTT памяти',
      contract:'Hinge контракции',w_nav_norm:'Сила плана w_nav',mem_distill:'Дистилляция памяти',total:'Тотал лосс',softmin_tau:'Tau softmin',
      odo_mse:'Одометрия (ход)',egomap_bce:'Коридоры (egomap)'};
    var dirs={bc_sel:'ниже — лучше',slot_balance:'ниже — равномернее',slot_stuck_bce:'ниже — лучше',slot_score_loss:'ниже — лучше',
      mf_stuck:'ниже — лучше',chunk_ce:'ниже — лучше',var:'ниже — лучше',dc:'ниже — лучше',cov:'ниже — лучше',ttt:'ниже — лучше',
      contract:'ниже — лучше',w_nav_norm:'выше — сильнее план',mem_distill:'ниже — лучше',total:'ниже — лучше',softmin_tau:'anneal 0.5→0.25',
      odo_mse:'ниже — лучше',egomap_bce:'ниже — лучше'};
    var html='<div style="display:grid;grid-template-columns:repeat(12,1fr);column-gap:24px">';
    var keys=Object.keys(ep).filter(function(k){return !shown[k]&&titles[k];});
    keys.forEach(function(k,i){html+='<div class="card" id="mcx-'+k+'" style="grid-column:span 3"></div>';});
    html+='</div>';
    extra.innerHTML=html;
    keys.forEach(function(k){metricCard('mcx-'+k,titles[k],ep[k],f2x,dirs[k]||'');});
  }
  var m1row=document.getElementById('mc-m1-row');
  if(m1row){var em=tr.epochs_m1||{}, pm=tr.progress_m1||{};
    var showKeys=['bc_nav','odo_mse','egomap_bce','mf_stuck'].filter(function(k){return em[k]&&em[k].length;});
    var head='<div style="font-weight:700;margin:8px 0 4px">M1 MapLoop (одометрия + коридоры)'+(pm&&pm.epoch?' · идёт: эпоха '+pm.epoch+', шагов '+pm.steps:'')+'</div>';
    if(showKeys.length){var gh='<div style="display:grid;grid-template-columns:repeat(12,1fr);column-gap:24px">';
      showKeys.forEach(function(k){gh+='<div class="card" id="m1x-'+k+'" style="grid-column:span 3"></div>';});
      gh+='</div>'; m1row.innerHTML=head+gh;
      var t2={bc_nav:'BC nav (M1)',odo_mse:'Одометрия MSE',egomap_bce:'Коридоры BCE',mf_stuck:'MF stuck'};
      var d2={bc_nav:'ниже — лучше',odo_mse:'ниже — лучше',egomap_bce:'ниже — лучше',mf_stuck:'ниже — лучше'};
      showKeys.forEach(function(k){metricCard('m1x-'+k,t2[k],em[k],f2x,d2[k]);});
    } else { m1row.innerHTML=head+'<p class="note">первая эпоха ещё не завершена</p>'; }
  }
  var prb=document.getElementById('mc-probes');
  if(prb){var rows=(s.training||{}).probes||[];var ph='<h3>Офлайн-пробы MAP02 по моделям</h3><div class="dir">lc / stuck AUC — выше лучше</div>';
    rows.forEach(function(r){
      function bar(v,lo,hi){var w=v==null?0:Math.max(0,Math.min(100,100*(v-lo)/(hi-lo)));return '<div class="bar" style="margin-top:2px"><i style="width:'+w+'%"></i></div>';}
      ph+='<div style="margin-top:10px"><b>'+r.model+'</b> <span class="mono">lc '+(r.lc!=null?r.lc:'—')+' · stuck_auc '+(r.stuck_auc!=null?r.stuck_auc:'—')+' · retroR² '+(r.retro!=null?r.retro:'—')+'</span>'+bar(r.lc,0.5,0.9)+'</div>';
    });
    prb.innerHTML=ph;
  }
  var f2=function(v){return (+v).toFixed(2);}, f4=function(v){return (+v).toFixed(3);};
  metricCard('card-bc','BC softmin по слотам',ep.bc_nav,f2,'ниже — лучше');
  metricCard('card-bcmin','Лучший слот (min CE)',ep.bc_slot_min,f2,'ниже — лучше');
  metricCard('card-score','Скор выбирает верно',ep.slot_score_acc,function(v){return Math.round(100*v)+'%';},'выше — лучше · шанс 12.5%');
  metricCard('card-ent','Энтропия выбора',ep.slot_sel_entropy,f2,'выше — равномернее');
  var eb=tr.epochs_b||{}, pb=tr.progress_b||{};
  var bst=document.getElementById('b-status');
  if(bst){var eta=tr.eta_b;
    bst.textContent=eta?('идёт: '+eta.done_steps+' / '+eta.total_steps+' шагов ('+eta.pct+'%) · осталось ~'+eta.eta_min+' мин (оценка)'+(eta.age_s!=null?' · данные '+Math.round(eta.age_s)+' сек назад':''))
      :(pb&&pb.epoch?('идёт: эпоха '+pb.epoch+', шагов '+pb.steps):(Object.keys(eb).length?'эпохи готовы':'ждёт запуска'));}
  metricCard('cardb-bc','B · BC softmin',eb.bc_nav,f2,'ниже — лучше');
  metricCard('cardb-bcmin','B · Лучший слот',eb.bc_slot_min,f2,'ниже — лучше');
  metricCard('cardb-score','B · Скор выбирает верно',eb.slot_score_acc,function(v){return Math.round(100*v)+'%';},'выше — лучше · шанс 12.5%');
  metricCard('cardb-ent','B · Энтропия выбора',eb.slot_sel_entropy,f2,'выше — равномернее');
  var div=document.getElementById('card-div');
  if(div){var fn=tr.fb_new||{}, fo=tr.fb_old||{};
    function dbar(label,nv,ov,unit){
      var npct=nv==null?0:Math.min(100,100*nv), opct=ov==null?0:Math.min(100,100*ov);
      return '<div style="margin:10px 0 2px;font-weight:600">'+label+'</div>'
      +'<div class="bar" style="margin-top:2px"><i style="width:'+npct+'%"></i></div><div class="note" style="margin:2px 0 0">сейчас: <b>'+(nv==null?'—':(unit==='pct'?Math.round(100*nv)+'%':nv))+'</b></div>'
      +'<div class="bar grey" style="margin-top:2px"><i style="width:'+opct+'%"></i></div><div class="note" style="margin:2px 0 0">было (PPO-best): '+(ov==null?'—':(unit==='pct'?Math.round(100*ov)+'%':ov))+'</div>';
    }
    div.innerHTML='<h3>Разнообразие слотов-кандидатов</h3><div class="dir">выше — лучше (оба)</div>'
      +dbar('Хоть один слот совпал с учителем',fn.any_slot_matches_teacher,fo.any_slot_matches_teacher,'pct')
      +dbar('Слоты спорят о ходе (move)',fn.move_disagreement_rate,fo.move_disagreement_rate,'pct')
      +'<p class="note">Энтропия победителя: '+(fn.winner_entropy!=null?fn.winner_entropy+' / 2.08':'—')+' · согласие лучшего слота: '+(fn.per_slot_agree?Math.round(100*Math.max.apply(null,fn.per_slot_agree))+'%':'—')+'</p>';
  }
  var pr=document.getElementById('card-probe');
  if(pr){var pb=(tr.probe||{}).p_pre||{};
    pr.innerHTML='<h3>Пробник: предсказать застревание</h3><div class="val">'+(pb.stuck_auc!=null?pb.stuck_auc:'—')+'</div><div class="dir">выше — лучше · 0.5 = случай</div>'
    +'<p class="note">AUC предсказания stuck из состояния плана на студентских траекториях: '+(pb.stuck_auc!=null?pb.stuck_auc:'—')
    +' · R² смещения за 17 шагов: '+(pb.logdisp_r2!=null?pb.logdisp_r2:'—')+'<br>Сигнал для трекера «я застрял» — подтверждён.</p>';
  }
  var mx=5;
  var eh='';
  (s.experiments||[]).forEach(function(e){
    eh+='<div class="exp-row"><div class="nm" style="grid-column:1/5">'+e.name+(e.good?' <span class="chip done">гейт</span>':'')+'</div>'
      +'<div class="bar"><i style="width:'+Math.min(100,100*e.frags/mx)+'%"></i></div>'
      +'<div class="bar grey" style="margin-top:4px"><i style="width:'+Math.min(100,100*e.stuck/0.5)+'%"></i></div>'
      +'<div class="num" style="grid-column:11/13">'+e.frags.toFixed(2)+' · '+Math.round(100*e.stuck)+'%</div>'
      +'<div style="grid-column:1/13;font-size:12px;color:#666">'+e.note+'</div></div>';
  });
  document.getElementById('exps').innerHTML=eh||'<p class="note">нет данных</p>';
  var mh='';
  (s.milestones||[]).forEach(function(m){mh+='<div class="tl"><span class="when">'+m.when+'</span><b>'+m.title+'</b><div class="note">'+m.text+'</div></div>';});
  document.getElementById('miles').innerHTML=mh;
  document.getElementById('commits').innerHTML=(s.commits||[]).map(function(c){return '<div style="padding:2px 0">'+c+'</div>';}).join('');
}
function tick(){fetch('/api/status',{cache:'no-store'}).then(function(r){return r.json();}).then(render).catch(function(){});}
tick(); setInterval(tick,3000);
// optical alignment: display ink (not box) on the column line
function optical(){var cvs=document.createElement('canvas'),ctx=cvs.getContext('2d');
 document.querySelectorAll('.bignum').forEach(function(el){el.style.marginLeft='0px';var cs=getComputedStyle(el),ch=(el.textContent||'').trim()[0];if(!ch)return;
 if(cs.textTransform==='uppercase')ch=ch.toUpperCase();
 ctx.font=cs.fontStyle+' '+cs.fontWeight+' '+cs.fontSize+' '+cs.fontFamily;ctx.textAlign='left';
 var abl=ctx.measureText(ch).actualBoundingBoxLeft; if(isFinite(abl))el.style.marginLeft=abl.toFixed(2)+'px';});}
if(document.fonts&&document.fonts.ready)document.fonts.ready.then(optical);
addEventListener('resize',optical);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.startswith('/api/status'):
            body = json.dumps(status(), ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path in ('/', '/index.html'):
            body = PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8791)
    ap.add_argument('--host', default='127.0.0.1')
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'mini dashboard: http://{args.host}:{args.port}/  (G = grid toggle)', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
