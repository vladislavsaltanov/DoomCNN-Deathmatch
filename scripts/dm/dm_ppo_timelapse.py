"""Render a fixed-scale 1920x1080 30-FPS Russian training timelapse MP4 from a PPO log.jsonl.

    python scripts/dm/dm_ppo_timelapse.py --log runs/dm/e9/ppo_e4_rglru_2m_polish/log.jsonl ^
        --out artifacts/dm/e9_memory/e4b_training_timelapse.mp4
"""
import argparse
import json
import os
import shutil
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from doomagent.viz import VideoSink, h264_args

W, H, FPS = 1920, 1080, 30
BG_HEX = '#141619'
CARD_HEX = '#1C1F24'
GRID_HEX = '#2B303A'
BORDER_RGB = (52, 58, 70)
BG_RGB = (20, 22, 25)
CARD_RGB = (28, 31, 36)
INK_RGB = (236, 239, 244)
MUTED_RGB = (158, 166, 178)
CYAN_RGB = (79, 195, 247)
GOLD_RGB = (255, 202, 40)
GREEN_RGB = (102, 187, 106)
RED_RGB = (239, 83, 80)

FONT_REG = 'C:/Windows/Fonts/segoeui.ttf'
FONT_BOLD = 'C:/Windows/Fonts/segoeuib.ttf'
FONT_MONO = 'C:/Windows/Fonts/consola.ttf'


def _font(path, size):
    """Query: load TTF font with fallback to default."""
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


class _SilentAudioVideoSink:
    """Command: encode H.264 MP4 with a silent AAC stereo track so apps treat it as video, not GIF."""

    def __init__(self, path, fps, size):
        self.proc = None
        self.fallback = None
        if shutil.which('ffmpeg'):
            w, h = size
            # Stereo silent AAC avoids video-only GIF heuristics in messengers/viewers.
            self.proc = subprocess.Popen(
                [
                    'ffmpeg', '-v', 'error', '-y',
                    '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
                    '-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100',
                    '-map', '0:v:0', '-map', '1:a:0',
                    *h264_args(size), '-c:a', 'aac', '-b:a', '32k', '-shortest', path,
                ],
                stdin=subprocess.PIPE,
            )
        else:
            self.fallback = VideoSink(path, fps, size)

    def write(self, bgr):
        """Command: write one BGR frame."""
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(bgr, np.uint8).tobytes())
        else:
            self.fallback.write(bgr)

    def close(self):
        """Command: finalize MP4 muxing cleanly."""
        if self.proc is not None:
            self.proc.stdin.close()
            assert self.proc.wait() == 0, 'ffmpeg failed'
        else:
            self.fallback.close()


def _infer_model_label(log_path, data):
    """Query: derive a persistent human-readable model/checkpoint label from log dir and evals."""
    run_dir = os.path.dirname(os.path.abspath(log_path))
    run_name = os.path.basename(run_dir)
    tag = 'E4b (RG-LRU PPO)' if (data['is_e4b'] or '2m_polish' in run_name) else 'E4 (RG-LRU PPO)'
    best_pt = os.path.join(run_dir, 'best.pt')
    evals = data.get('evals') or []
    best_ev = max(evals, key=lambda e: float(e.get('val_score', float('-inf')))) if evals else None
    ckpt_name = 'best.pt' if os.path.exists(best_pt) else 'checkpoint'
    if best_ev is not None:
        step_s = f"{int(best_ev['step']):,}".replace(',', ' ')
        ckpt_part = f"{ckpt_name} (шаг {step_s}, val {best_ev['val_score']:.2f})"
    else:
        ckpt_part = ckpt_name
    return f"Модель: {tag}   |   Прогон: {run_name}   |   Чекпоинт: {ckpt_part}"


def _ema(vals, alpha=0.18):
    """Query: exponential moving average over 1D float sequence."""
    out = np.empty(len(vals), dtype=np.float64)
    if not len(vals):
        return out
    cur = float(vals[0])
    for i, x in enumerate(vals):
        cur = alpha * float(x) + (1.0 - alpha) * cur
        out[i] = cur
    return out


def parse_log(path):
    """Query: parse PPO log.jsonl into cumulative-time series for updates and evals."""
    updates, evals = [], []
    cum_s = 0.0
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            kind = row.get('kind')
            if kind == 'update':
                cum_s += float(row.get('collect_s', 0.0)) + float(row.get('update_s', 0.0))
                row = dict(row, t_min=cum_s / 60.0)
                updates.append(row)
            elif kind == 'eval':
                evals.append(dict(row))
    if not updates:
        raise ValueError(f'No update rows found in {path}')

    # Map each eval step to the cumulative training minutes reached by that step.
    for ev in evals:
        es = ev['step']
        t = 0.0
        for u in updates:
            if u['step'] <= es:
                t = u['t_min']
            else:
                break
        ev['t_min'] = t

    is_e4b = any('step_osc' in u for u in updates)
    return dict(updates=updates, evals=evals, t_max=updates[-1]['t_min'], is_e4b=is_e4b)


def _fmt_mmss(minutes):
    """Query: format minutes as MM:SS or HH:MM:SS if >= 60m."""
    sec = max(0, int(round(minutes * 60)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


def _bounds(vals, floor=None, pad=0.10):
    """Query: compute padded (lo, hi) bounds for fixed axes."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 1.0)
    lo, hi = float(arr.min()), float(arr.max())
    span = max(hi - lo, 1e-4)
    lo -= pad * span
    hi += pad * span
    if floor is not None:
        lo = max(floor, lo)
    return (lo, hi)


def _style_ax(ax, title, xlabel, ylabel):
    """Command: apply dark theme and fixed styling to matplotlib axes."""
    ax.set_facecolor(CARD_HEX)
    ax.tick_params(colors='#B8C0CC', labelsize=11)
    for sp in ax.spines.values():
        sp.set_color('#343A46')
    ax.grid(True, color=GRID_HEX, linewidth=0.8, alpha=0.85)
    ax.set_title(title, color='#ECEFF4', fontsize=14, fontweight='bold', loc='left', pad=8)
    ax.set_xlabel(xlabel, color='#A8B0BC', fontsize=11, labelpad=4)
    ax.set_ylabel(ylabel, color='#A8B0BC', fontsize=11, labelpad=6)


def _build_figure(data):
    """Query: build matplotlib Figure with precomputed fixed axes and artists."""
    plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    updates, evals, t_max, is_e4b = data['updates'], data['evals'], data['t_max'], data['is_e4b']
    t_u = np.array([u['t_min'] for u in updates])
    t_m = np.array([u['t_min'] for u in updates if 'm_frags' in u])
    y_m = np.array([u['m_frags'] for u in updates if 'm_frags' in u])
    y_m_ema = _ema(y_m, 0.20)
    t_e = np.array([e['t_min'] for e in evals])
    y_e = np.array([e['val_score'] for e in evals])

    y_rew = np.array([u['reward'] for u in updates])
    y_rew_ema = _ema(y_rew, 0.16)
    t_p = np.array([u['t_min'] for u in updates if 'explained_var' in u])
    y_ev = np.array([u['explained_var'] for u in updates if 'explained_var' in u])

    fig = plt.figure(figsize=(W / 100.0, H / 100.0), dpi=100, facecolor=BG_HEX)
    xlim = (0.0, max(t_max * 1.02, 1.0))

    # Panel 1: m_frags + val_score
    ax1 = fig.add_axes([0.055, 0.495, 0.415, 0.295])
    _style_ax(ax1, '1. Фраги за матч (роллауты) и валидация', 'Время обучения, мин', 'Фраги за матч')
    ax1.set_xlim(*xlim)
    y1_max = max([float(y_m.max()) if y_m.size else 8.0, float(y_e.max()) if y_e.size else 8.0, 8.0])
    ax1.set_ylim(0.0, y1_max * 1.12)
    ax1.axhline(7.5, color='#90A4AE', linestyle='--', linewidth=1.2, alpha=0.8, label='Ориентир ботов (~7.5)')
    sc_frags = ax1.scatter([], [], s=24, color='#4FC3F7', alpha=0.32, edgecolors='none', label='Матчи роллаута')
    ln_frags, = ax1.plot([], [], color='#4FC3F7', linewidth=2.3, label='Фраги (EMA)')
    ln_val, = ax1.plot([], [], color='#FFCA28', linewidth=2.4, linestyle='-', marker='D', markersize=7,
                       markeredgecolor='#141619', markeredgewidth=1.0, label='Валидация (MAP02/03/04)')
    ax1.legend(loc='upper left', frameon=True, facecolor='#181B20', edgecolor='#343A46',
               labelcolor='#ECEFF4', fontsize=10, ncol=2)

    # Panel 2: reward + explained_var
    ax2 = fig.add_axes([0.545, 0.495, 0.395, 0.295])
    _style_ax(ax2, '2. Средняя награда за шаг и качество критика', 'Время обучения, мин', 'Награда / шаг')
    ax2.set_xlim(*xlim)
    ax2.set_ylim(*_bounds(y_rew, pad=0.12))
    ax2.axhline(0.0, color='#444C5C', linewidth=0.9)
    ax2r = ax2.twinx()
    ax2r.tick_params(colors='#81C784', labelsize=11)
    ax2r.spines['right'].set_color('#4E7A51')
    ax2r.spines['top'].set_visible(False)
    ax2r.spines['left'].set_visible(False)
    ax2r.set_ylabel('Explained Var (критик)', color='#81C784', fontsize=11, labelpad=6)
    ev_lo = min(-0.1, float(y_ev.min()) - 0.05) if y_ev.size else -0.1
    ax2r.set_ylim(ev_lo, 1.05)
    ln_rew_raw, = ax2.plot([], [], color='#FFB74D', linewidth=0.9, alpha=0.35)
    ln_rew, = ax2.plot([], [], color='#FFA726', linewidth=2.3, label='Награда / шаг (EMA)')
    ln_ev, = ax2r.plot([], [], color='#66BB6A', linewidth=2.1, label='Explained Var')
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc='upper left', frameon=True, facecolor='#181B20',
               edgecolor='#343A46', labelcolor='#ECEFF4', fontsize=10, ncol=2)

    # Panel 3: E4b behavioral signals OR legacy E4 metrics
    ax3 = fig.add_axes([0.055, 0.075, 0.415, 0.305])
    p3_artists = []
    if is_e4b:
        _style_ax(ax3, '3. Поведенческие сигналы E4b (EMA за шаг)', 'Время обучения, мин', 'Доля / среднее за шаг')
        specs = [
            ('step_osc', 'Осцилляция (osc)', '#EF5350', '-'),
            ('step_turn_smooth', 'Резк. развороты', '#FF7043', '--'),
            ('step_hesitate', 'Пауза выстрела', '#AB47BC', '-'),
            ('step_weak_weapon', 'Слабая пушка', '#FFA726', '--'),
            ('step_weapon_switch', 'Смена оружия', '#26C6DA', '-'),
            ('step_rapid_hit', 'Быстрый хит', '#66BB6A', '-'),
        ]
        all_ema = {}
        ymax = 0.05
        for key, label, color, ls in specs:
            arr = _ema([u.get(key, 0.0) for u in updates], 0.18)
            all_ema[key] = arr
            ymax = max(ymax, float(arr.max()))
            ln, = ax3.plot([], [], color=color, linestyle=ls, linewidth=2.0, label=label)
            p3_artists.append((key, t_u, arr, ln))
        ax3.set_xlim(*xlim)
        ax3.set_ylim(0.0, ymax * 1.22)
        ax3.legend(loc='upper right', frameon=True, facecolor='#181B20', edgecolor='#343A46',
                   labelcolor='#ECEFF4', fontsize=9.5, ncol=2)
    else:
        _style_ax(ax3, '3. Застревание (stuck) и KL-якорь (E4)', 'Время обучения, мин', 'Доля шагов stuck')
        stk_arr = _ema([u.get('step_stuck', 0.0) for u in updates], 0.18)
        pkl_arr = np.array([u.get('prior_kl', 0.0) for u in updates if 'prior_kl' in u])
        t_pkl = np.array([u['t_min'] for u in updates if 'prior_kl' in u])
        ax3.set_xlim(*xlim)
        ax3.set_ylim(0.0, max(float(stk_arr.max()), 0.05) * 1.18)
        ax3r = ax3.twinx()
        ax3r.tick_params(colors='#4FC3F7', labelsize=11)
        ax3r.spines['right'].set_color('#3A7CA5')
        ax3r.spines['top'].set_visible(False)
        ax3r.spines['left'].set_visible(False)
        ax3r.set_ylabel('prior_kl (якорь)', color='#4FC3F7', fontsize=11, labelpad=6)
        ax3r.set_ylim(0.0, max(float(pkl_arr.max()) if pkl_arr.size else 1.0, 0.5) * 1.15)
        ln_stk, = ax3.plot([], [], color='#EF5350', linewidth=2.2, label='step_stuck (EMA)')
        ln_pkl, = ax3r.plot([], [], color='#4FC3F7', linewidth=2.1, label='prior_kl')
        p3_artists = [('stk', t_u, stk_arr, ln_stk), ('pkl', t_pkl, pkl_arr, ln_pkl)]
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3r.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc='upper left', frameon=True, facecolor='#181B20',
                   edgecolor='#343A46', labelcolor='#ECEFF4', fontsize=10)

    return dict(
        fig=fig, ax1=ax1, ax2=ax2, ax2r=ax2r, ax3=ax3,
        t_u=t_u, t_m=t_m, y_m=y_m, y_m_ema=y_m_ema,
        t_e=t_e, y_e=y_e, y_rew=y_rew, y_rew_ema=y_rew_ema, t_p=t_p, y_ev=y_ev,
        sc_frags=sc_frags, ln_frags=ln_frags, ln_val=ln_val,
        ln_rew_raw=ln_rew_raw, ln_rew=ln_rew, ln_ev=ln_ev, p3_artists=p3_artists,
    )


def _draw_overlays(bgr, data, t_cur, title_text, model_label):
    """Command: draw crisp Cyrillic top HUD and Panel 4 live summary card using Pillow."""
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    f_title = _font(FONT_BOLD, 27)
    f_sub = _font(FONT_REG, 20)
    f_lbl = _font(FONT_BOLD, 17)
    f_card_h = _font(FONT_BOLD, 21)
    f_card = _font(FONT_REG, 19)
    f_mono = _font(FONT_MONO, 19)

    updates, evals, t_max = data['updates'], data['evals'], data['t_max']
    idx = max(0, int(np.searchsorted([u['t_min'] for u in updates], t_cur, side='right')) - 1)
    u = updates[idx]
    ev_list = [e for e in evals if e['t_min'] <= t_cur + 1e-9]
    ev = ev_list[-1] if ev_list else evals[0]

    # Top HUD bar (persistent title, model/checkpoint ID, counters, phase and progress bar)
    d.rounded_rectangle((42, 14, 1878, 148), radius=10, fill=CARD_RGB, outline=BORDER_RGB, width=1)
    d.text((66, 22), title_text, font=f_title, fill=INK_RGB)

    phase = str(u.get('phase', 'ppo')).upper()
    ph_col = GOLD_RGB if phase == 'WARMUP' else GREEN_RGB
    step = int(u['step'])
    max_step = max(int(updates[-1]['step']), 1)
    fps = float(u.get('fps', 0.0))
    lr = float(u.get('lr', 0.0))

    hud_right = (
        f"Время: {_fmt_mmss(t_cur)} / {_fmt_mmss(t_max)}    "
        f"Шаг: {step:,} / {max_step:,}    "
        f"FPS: {fps:.1f}    LR: {lr:.2e}"
    ).replace(',', ' ')
    bbox = d.textbbox((0, 0), hud_right, font=f_sub)
    d.text((1854 - (bbox[2] - bbox[0]), 26), hud_right, font=f_sub, fill=INK_RGB)

    # Persistent model/checkpoint badge line
    d.text((66, 61), model_label, font=f_lbl, fill=CYAN_RGB)

    # Phase pill (wide enough for WARMUP without clipping)
    pill_txt = f"Фаза: {phase}"
    f_pill = _font(FONT_BOLD, 16)
    pw_txt = d.textbbox((0, 0), pill_txt, font=f_pill)[2]
    pill_x1 = max(214, 66 + pw_txt + 28)
    d.rounded_rectangle((66, 98, pill_x1, 130), radius=6, fill=(38, 44, 54), outline=ph_col, width=1)
    d.text((80, 102), pill_txt, font=f_pill, fill=ph_col)

    # Progress bar
    px0, py0, px1, py1 = pill_x1 + 18, 106, 1854, 122
    d.rounded_rectangle((px0, py0, px1, py1), radius=6, fill=(38, 43, 52), outline=BORDER_RGB, width=1)
    frac = min(max(t_cur / max(t_max, 1e-6), 0.0), 1.0)
    fill_x = int(px0 + (px1 - px0) * frac)
    if fill_x > px0 + 4:
        d.rounded_rectangle((px0, py0, fill_x, py1), radius=6, fill=CYAN_RGB)

    # Panel 4: Live Summary Card (bottom-right)
    cx0, cy0, cx1, cy1 = 1030, 610, 1865, 1020
    d.rounded_rectangle((cx0, cy0, cx1, cy1), radius=10, fill=CARD_RGB, outline=BORDER_RGB, width=1)
    d.text((cx0 + 24, cy0 + 18), '4. Живая сводка прогона и последняя валидация', font=f_card_h, fill=INK_RGB)
    d.line((cx0 + 24, cy0 + 52, cx1 - 24, cy0 + 52), fill=BORDER_RGB, width=1)

    m_frags_vals = [x['m_frags'] for x in updates[:idx + 1] if 'm_frags' in x]
    cur_mf = float(np.mean(m_frags_vals[-8:])) if m_frags_vals else 0.0
    ev_val = u.get('explained_var', None)
    kl_val = u.get('kl', None)
    pkl_val = u.get('prior_kl', None)
    ent_w = u.get('ent_weapon', None)

    left_rows = [
        ('Апдейт / Шаг:', f"{idx + 1} / {step:,}".replace(',', ' ')),
        ('Фраги (сред. 8 матчей):', f"{cur_mf:.2f}"),
        ('Награда / шаг:', f"{u['reward']:+.4f}"),
        ('Explained Var:', f"{ev_val:.3f}" if ev_val is not None else '— (warmup)'),
        ('KL / prior_kl:', f"{kl_val:.5f} / {pkl_val:.3f}" if kl_val is not None else '— (warmup)'),
        ('Энтропия weapon:', f"{ent_w:.4f}" if ent_w is not None else '— (warmup)'),
    ]
    for i, (k, v) in enumerate(left_rows):
        y = cy0 + 68 + i * 32
        d.text((cx0 + 24, y), k, font=f_card, fill=MUTED_RGB)
        d.text((cx0 + 258, y), v, font=f_mono, fill=INK_RGB)

    # Validation section inside Panel 4
    vy0 = cy0 + 272
    d.line((cx0 + 24, vy0 - 10, cx1 - 24, vy0 - 10), fill=BORDER_RGB, width=1)
    pv = ev.get('per_variant', {})
    d.text((cx0 + 24, vy0), f"Валидация @ {ev['step']:,} шагов:".replace(',', ' '), font=f_card_h, fill=GOLD_RGB)
    d.text((cx0 + 380, vy0 + 1), f"val_score = {ev['val_score']:.2f}   (best {ev['best']:.2f})",
           font=f_mono, fill=GOLD_RGB)
    d.text((cx0 + 24, vy0 + 36),
           f"MAP02: {pv.get('base', 0):.1f}   |   MAP03: {pv.get('newmap_map03', 0):.1f}   |   MAP04: {pv.get('newmap_map04', 0):.1f}",
           font=f_card, fill=INK_RGB)
    d.text((cx0 + 24, vy0 + 70),
           f"K/D: {ev.get('kd_total', 0):.2f}   |   Побед (1-е место): {ev.get('first_share', 0):.0%}   |   Путь: {ev.get('path', 0):.0f}   |   Stuck: {ev.get('stuck_share', 0):.1%}",
           font=f_card, fill=CYAN_RGB)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def render_timelapse(log_path, out_path, title, seconds=35.0, pause=2.5, model_label=None):
    """Command: render full 1920x1080 30-FPS timelapse MP4 with silent audio from log.jsonl."""
    data = parse_log(log_path)
    label = model_label or _infer_model_label(log_path, data)
    art = _build_figure(data)
    fig = art['fig']
    t_max = data['t_max']
    n_anim = max(int(round(seconds * FPS)), 2)
    n_pause = max(int(round(pause * FPS)), 0)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    sink = _SilentAudioVideoSink(out_path, FPS, (W, H))
    last_bgr = None
    # Draw static axes, grids, ticks, titles, and legends once and blit curves per frame.
    fig.canvas.draw()
    bg_bbox = fig.canvas.copy_from_bbox(fig.bbox)
    ax1, ax2, ax2r, ax3 = art['ax1'], art['ax2'], art['ax2r'], art['ax3']
    try:
        for f in range(n_anim):
            t_cur = t_max * (f / (n_anim - 1))
            fig.canvas.restore_region(bg_bbox)

            # Update Panel 1
            m_mask = art['t_m'] <= t_cur + 1e-9
            if m_mask.any():
                pts = np.column_stack([art['t_m'][m_mask], art['y_m'][m_mask]])
                art['sc_frags'].set_offsets(pts)
                art['ln_frags'].set_data(art['t_m'][m_mask], art['y_m_ema'][m_mask])
                ax1.draw_artist(art['sc_frags'])
                ax1.draw_artist(art['ln_frags'])
            e_mask = art['t_e'] <= t_cur + 1e-9
            if e_mask.any():
                art['ln_val'].set_data(art['t_e'][e_mask], art['y_e'][e_mask])
                ax1.draw_artist(art['ln_val'])

            # Update Panel 2
            u_mask = art['t_u'] <= t_cur + 1e-9
            if u_mask.any():
                art['ln_rew_raw'].set_data(art['t_u'][u_mask], art['y_rew'][u_mask])
                art['ln_rew'].set_data(art['t_u'][u_mask], art['y_rew_ema'][u_mask])
                ax2.draw_artist(art['ln_rew_raw'])
                ax2.draw_artist(art['ln_rew'])
            p_mask = art['t_p'] <= t_cur + 1e-9
            if p_mask.any():
                art['ln_ev'].set_data(art['t_p'][p_mask], art['y_ev'][p_mask])
                ax2r.draw_artist(art['ln_ev'])

            # Update Panel 3
            for _, tx, yarr, ln in art['p3_artists']:
                mk = tx <= t_cur + 1e-9
                if mk.any():
                    ln.set_data(tx[mk], yarr[mk])
                    ln.axes.draw_artist(ln)

            for ax_leg in (ax1, ax2, ax3):
                if ax_leg.get_legend() is not None:
                    ax_leg.draw_artist(ax_leg.get_legend())

            fig.canvas.blit(fig.bbox)
            rgba = np.asarray(fig.canvas.buffer_rgba())
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            last_bgr = _draw_overlays(bgr, data, t_cur, title, label)
            sink.write(last_bgr)

        for _ in range(n_pause):
            sink.write(last_bgr)
    finally:
        sink.close()
        plt.close(fig)
    print(f'written {out_path} ({n_anim + n_pause} frames, {(n_anim + n_pause) / FPS:.1f} s)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True, help='path to PPO log.jsonl')
    ap.add_argument('--out', required=True, help='output MP4 path')
    ap.add_argument('--title', default='Обучение PPO (RG-LRU, 1M шагов)')
    ap.add_argument('--model-label', default=None, help='persistent model/checkpoint caption in top HUD')
    ap.add_argument('--seconds', type=float, default=35.0, help='animation duration before pause')
    ap.add_argument('--pause', type=float, default=2.5, help='final frame hold seconds')
    a = ap.parse_args()
    render_timelapse(a.log, a.out, a.title, a.seconds, a.pause, a.model_label)
