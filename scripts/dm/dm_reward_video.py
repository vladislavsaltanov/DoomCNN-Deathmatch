"""Record a 1600x900 35-FPS deterministic argmax match with live Russian reward/shaping telemetry HUD.

    python scripts/dm/run_hidden.py .venv\\Scripts\\python.exe scripts\\dm\\dm_reward_video.py ^
        --model runs/dm/e9/ppo_e4_rglru_2m_polish/best.pt --pwad ... --doom-map map05 ^
        --seed 50002 --seconds 120 --out artifacts/dm/e9_memory/e4b_reward_hud_map05_s50002.mp4
"""
import argparse
import json
import os
import shutil
import subprocess
from collections import deque
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from doomagent.dm.actions import MOVE_NAMES, TURN_DEG
from doomagent.dm.agent import DMAgent, pick_device
from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.model import load_model
from doomagent.dm.ppo import REWARD
from doomagent.dm.rlenv import PARTS, Runner, _nearest_visible_bot, _want_weapon
from doomagent.dm.viewer import compose_view
from doomagent.hud import Hud
from doomagent.variants import BASE, Variant
from doomagent.viz import VideoSink, h264_args

W, H, FPS = 1600, 900, 35
GAME_W, GAME_H = 1080, 810
PANEL_X, PANEL_W = 1080, 520

BG_RGB = (18, 20, 24)
CARD_RGB = (27, 30, 37)
BORDER_RGB = (52, 59, 72)
INK_RGB = (236, 240, 244)
MUTED_RGB = (154, 163, 176)
GREEN_RGB = (102, 204, 119)
RED_RGB = (242, 92, 84)
ORANGE_RGB = (255, 167, 64)
YELLOW_RGB = (255, 213, 79)
CYAN_RGB = (79, 195, 247)
BLUE_RGB = (100, 181, 246)

FONT_REG = 'C:/Windows/Fonts/segoeui.ttf'
FONT_BOLD = 'C:/Windows/Fonts/segoeuib.ttf'
FONT_MONO = 'C:/Windows/Fonts/consola.ttf'

SLOT_RU = {
    1: 'Кулак', 2: 'Пистолет', 3: 'Двустволка', 4: 'Пулемёт',
    5: 'Ракетомёт', 6: 'Плазма', 7: 'BFG9000',
}

MOVE_RU = {
    'stay': 'Стоп', 'forward': 'Вперёд', 'back': 'Назад',
    'strafe_left': 'Влево', 'strafe_right': 'Вправо',
    'forward_left': 'Вперёд+Л', 'forward_right': 'Вперёд+П',
    'back_left': 'Назад+Л', 'back_right': 'Назад+П',
}

PART_LABELS = {
    'frag': 'Фраг',
    'death': 'Смерть',
    'damage': 'Урон врагу',
    'item': 'Подбор предмета',
    'weapon': 'Подбор оружия',
    'stuck': 'Застревание',
    'explore': 'Новая клетка',
    'linger': 'Топтание без боя',
    'territory': 'Удержание точки',
    'blind_fire': 'Выстрел в молоко',
    'region': 'Новый регион',
    'region_stay': 'Застой в регионе',
    'dmg_taken': 'Получен урон',
    'weapon_switch': 'Смена пушки',
    'weak_weapon': 'Слабая пушка',
    'medkit_low': 'Аптечка (лоу HP)',
    'medkit_mid': 'Аптечка (ср. HP)',
    'medkit_search': 'Поиск аптечки',
    'medkit_high': 'Лишняя аптечка',
    'medkit_approach': 'Тяга к аптечке',
    'chase_find': 'Погоня: нашёл',
    'chase_kill': 'Погоня: фраг',
    'rapid_hit': 'Быстрый хит',
    'rapid_kill': 'Быстрый фраг',
    'hesitate': 'Пауза выстрела',
    'osc': 'Осцилляция',
    'turn_smooth': 'Резкий разворот',
    'strong_hit': 'Хит топ-пушкой',
    'strong_kill': 'Фраг топ-пушкой',
}

GROUPS = (
    ('Бой', ('frag', 'damage', 'death', 'dmg_taken', 'blind_fire')),
    ('Оружие', ('weapon', 'weapon_switch', 'weak_weapon', 'strong_hit', 'strong_kill')),
    ('Аптечки', ('medkit_low', 'medkit_mid', 'medkit_search', 'medkit_high', 'medkit_approach', 'item')),
    ('Погоня и темп', ('chase_find', 'chase_kill', 'rapid_hit', 'rapid_kill', 'hesitate')),
    ('Навигация', ('explore', 'region', 'region_stay')),
    ('Штрафы поведения', ('stuck', 'linger', 'territory', 'osc', 'turn_smooth')),
)

EVENT_TTL_TICS = int(2.3 * FPS)
COALESCE_TICS = int(0.45 * FPS)
MICRO_THRESH = 0.005


def _font(path, size):
    """Query: load TTF font with fallback."""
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


def _infer_model_info(model_path, model_label=None):
    """Query: extract persistent model/checkpoint title, details, and compact viewport tag."""
    abs_m = os.path.abspath(model_path)
    run_dir = os.path.dirname(abs_m)
    run_name = os.path.basename(run_dir)
    ckpt_name = os.path.basename(abs_m)
    family = 'E4b (RG-LRU PPO)' if ('2m_polish' in run_name or 'e4b' in run_name.lower()) else (
        'E4 (RG-LRU PPO)' if 'e4' in run_name.lower() else 'RG-LRU PPO'
    )
    short_tag = family.split()[0]

    best_info = ''
    log_path = os.path.join(run_dir, 'log.jsonl')
    if os.path.exists(log_path) and ckpt_name == 'best.pt':
        best_ev = None
        with open(log_path, encoding='utf-8') as fh:
            for line in fh:
                if '"eval"' not in line:
                    continue
                row = json.loads(line)
                if row.get('kind') == 'eval' and (
                    best_ev is None or float(row.get('val_score', float('-inf'))) > float(best_ev.get('val_score', float('-inf')))
                ):
                    best_ev = row
        if best_ev is not None:
            step_s = f"{int(best_ev['step']):,}".replace(',', ' ')
            best_info = f" ({step_s}, val {best_ev['val_score']:.2f})"

    title = model_label or f"Модель: {family}"
    detail = f"Чекпоинт: {run_name}/{ckpt_name}{best_info}"
    view_tag = f"{short_tag} · RG-LRU · {ckpt_name}"
    return title, detail, view_tag


def _load_run_config(model_path, config_path):
    """Query: load reward weights and Runner shaping options from run config.json."""
    if config_path is None:
        cand = os.path.join(os.path.dirname(os.path.abspath(model_path)), 'config.json')
        if os.path.exists(cand):
            config_path = cand
        else:
            cand2 = os.path.join(os.path.dirname(os.path.abspath(model_path)), 'ppo_e4_rglru_2m_polish', 'config.json')
            if os.path.exists(cand2):
                config_path = cand2
    if not config_path or not os.path.exists(config_path):
        return dict(REWARD), False, 0.0, DM.seg_len
    with open(config_path, encoding='utf-8') as fh:
        raw = json.load(fh)
    ppo = raw.get('ppo', {})
    weights = {**REWARD, **raw.get('reward', {})}
    return (
        weights,
        bool(ppo.get('region_once', False)),
        float(ppo.get('medkit_search_w', 0.0)),
        int(raw.get('seg_len', DM.seg_len)),
    )


class _TapEnv(DeathmatchEnv):
    """Local DeathmatchEnv subclass capturing every tic RGB+privileged and last DMObs for Runner."""

    def __init__(self, cfg, variant):
        super().__init__(cfg, variant)
        self.last_obs = None
        self.tic_frames = []

    def reset(self, seed):
        self.last_obs = super().reset(seed)
        self.tic_frames = []
        return self.last_obs

    def step(self, action, on_tic=None):
        self.tic_frames = []
        obs, r, done = super().step(action, on_tic=lambda rgb, priv: self.tic_frames.append((rgb.copy(), priv)))
        self.last_obs = obs
        return obs, r, done


class _RewardHUD:
    """Command/Renderer: tracks active feed events, micro-ticks, group totals and draws Pillow HUD."""

    def __init__(self, doom_map, seed, max_seconds, model_title='', ckpt_detail='', view_tag=''):
        self.doom_map = doom_map.upper()
        self.seed = seed
        self.max_seconds = max_seconds
        self.model_title = model_title
        self.ckpt_detail = ckpt_detail
        self.view_tag = view_tag
        self.total_r = 0.0
        self.last_dr = 0.0
        self.r_hist = deque(maxlen=160)
        self.feed = []  # list of dicts: part, label, val, count, tic, ttl
        self.micro_text = '—'
        self.micro_col = MUTED_RGB
        self.group_sums = {g: 0.0 for g, _ in GROUPS}
        self._part_to_group = {p: g for g, ps in GROUPS for p in ps}
        self.f_h1 = _font(FONT_BOLD, 20)
        self.f_h2 = _font(FONT_BOLD, 17)
        self.f_reg = _font(FONT_REG, 16)
        self.f_sm = _font(FONT_REG, 14)
        self.f_big = _font(FONT_BOLD, 30)
        self.f_mono = _font(FONT_MONO, 16)
        self.f_badge = _font(FONT_BOLD, 13)

    def push_step(self, parts, weights, tic):
        """Command: ingest one step's parts vector into totals and feed."""
        step_dr = 0.0
        micro_items = []
        for idx, name in enumerate(PARTS):
            w = float(weights.get(name, 0.0))
            val = float(parts[idx]) * w
            if abs(val) < 1e-9:
                continue
            step_dr += val
            grp = self._part_to_group.get(name)
            if grp is not None:
                self.group_sums[grp] += val
            if abs(val) < MICRO_THRESH:
                micro_items.append((name, val))
                continue
            label = PART_LABELS.get(name, name)
            if name == 'weapon_switch' and val < 0:
                label = 'Лишняя смена пушки'
            self._add_feed_event(name, label, val, tic)
        if micro_items:
            micro_items.sort(key=lambda kv: abs(kv[1]), reverse=True)
            top_k, top_v = micro_items[0]
            self.micro_text = f"{PART_LABELS.get(top_k, top_k)}: {top_v:+.4f}"
            if len(micro_items) > 1:
                self.micro_text += f" (+{len(micro_items) - 1})"
            self.micro_col = GREEN_RGB if sum(v for _, v in micro_items) > 0 else ORANGE_RGB
        self.total_r += step_dr
        if abs(step_dr) > 1e-9:
            self.last_dr = step_dr
        self.r_hist.append(self.total_r)

    def _add_feed_event(self, part, label, val, tic):
        # Coalesce repeated identical events inside a short window to avoid feed flicker.
        for item in reversed(self.feed):
            if item['part'] == part and (item['val'] >= 0) == (val >= 0) and (tic - item['tic']) <= COALESCE_TICS:
                item['val'] += val
                item['count'] += 1
                item['tic'] = tic
                item['ttl'] = EVENT_TTL_TICS
                return
        self.feed.append(dict(part=part, label=label, val=val, count=1, tic=tic, ttl=EVENT_TTL_TICS))
        if len(self.feed) > 12:
            self.feed = self.feed[-12:]

    def tick_decay(self):
        """Command: decay active feed event TTLs by one tic (1/35 s)."""
        kept = []
        for item in self.feed:
            item['ttl'] -= 1
            if item['ttl'] > 0:
                kept.append(item)
        self.feed = kept

    def render(self, game_bgr, priv, action, info, runner, tic, cfg):
        """Query: compose full 1600x900 BGR frame with left gameplay bar + right telemetry panel."""
        canvas = Image.new('RGB', (W, H), BG_RGB)
        game_resized = cv2.resize(game_bgr, (GAME_W, GAME_H), interpolation=cv2.INTER_LINEAR)
        canvas.paste(Image.fromarray(cv2.cvtColor(game_resized, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(canvas)

        # Bottom action strip under gameplay
        d.rectangle((0, GAME_H, GAME_W, H), fill=(22, 25, 31))
        d.line((0, GAME_H, GAME_W, GAME_H), fill=BORDER_RGB, width=1)
        if self.view_tag:
            tb = d.textbbox((0, 0), self.view_tag, font=self.f_badge)
            tw = tb[2] - tb[0] + 20
            tx0 = 445 - tw // 2
            d.rounded_rectangle((tx0, 6, tx0 + tw, 28), radius=5, fill=(18, 22, 28), outline=(72, 130, 175))
            d.text((tx0 + 10, 9), self.view_tag, font=self.f_badge, fill=CYAN_RGB)
        if action is not None:
            mv, tn, fr, wp = (int(x) for x in action)
            probs = None if info is None else info.get('probs')
            items = [
                ('Движ.', MOVE_RU.get(MOVE_NAMES[mv], MOVE_NAMES[mv]), probs[0][mv] if probs else None, CYAN_RGB),
                ('Поворот', f"{TURN_DEG[tn]:+g}°", probs[1][tn] if probs else None, BLUE_RGB),
                ('Огонь', 'ДА' if fr else 'нет', probs[2][fr] if probs else None, RED_RGB if fr else MUTED_RGB),
                ('Оружие', 'СМЕНА' if wp else 'держ.', probs[3][wp] if probs else None, ORANGE_RGB if wp else MUTED_RGB),
            ]
            for i, (k, v, pr, col) in enumerate(items):
                bx = 18 + i * 266
                d.rounded_rectangle((bx, GAME_H + 14, bx + 250, H - 14), radius=8, fill=CARD_RGB, outline=BORDER_RGB)
                d.text((bx + 12, GAME_H + 22), f"{k}:", font=self.f_sm, fill=MUTED_RGB)
                txt = f"{v}" + (f" ({pr:.2f})" if pr is not None else '')
                d.text((bx + 82, GAME_H + 20), txt, font=self.f_h2, fill=col)
                if pr is not None:
                    d.rectangle((bx + 12, H - 26, bx + 238, H - 20), fill=(42, 47, 56))
                    d.rectangle((bx + 12, H - 26, bx + 12 + int(226 * min(max(pr, 0.0), 1.0)), H - 20), fill=col)

        # Right panel background
        d.line((PANEL_X, 0, PANEL_X, H), fill=BORDER_RGB, width=2)
        px = PANEL_X + 16
        pw = PANEL_W - 32

        # 0. Persistent Model / Checkpoint banner card
        d.rounded_rectangle((px, 10, px + pw, 62), radius=8, fill=(22, 30, 40), outline=(72, 130, 175))
        d.text((px + 14, 14), self.model_title, font=self.f_h2, fill=CYAN_RGB)
        d.text((px + 14, 37), self.ckpt_detail, font=self.f_sm, fill=YELLOW_RGB)

        # 1. Header card
        d.rounded_rectangle((px, 70, px + pw, 226), radius=10, fill=CARD_RGB, outline=BORDER_RGB)
        t_s = tic / FPS
        mm, ss = divmod(int(t_s), 60)
        tm, ts = divmod(int(self.max_seconds), 60)
        d.text((px + 14, 77), f"Карта: {self.doom_map}   |   Сид: {self.seed}   |   {mm:02d}:{ss:02d} / {tm:02d}:{ts:02d}",
               font=self.f_h2, fill=INK_RGB)
        d.text((px + 14, 106),
               f"Фраги: {priv.frags:.0f}   Смерти: {priv.deaths:.0f}   HP: {priv.health:.0f}   Броня: {priv.armor:.0f}",
               font=self.f_reg, fill=INK_RGB)
        sr_col = GREEN_RGB if self.last_dr > 0 else RED_RGB if self.last_dr < 0 else INK_RGB
        d.text((px + 14, 141), 'ΣR:', font=self.f_h1, fill=MUTED_RGB)
        d.text((px + 54, 135), f"{self.total_r:+.2f}", font=self.f_big, fill=sr_col)
        d.text((px + 14, 180), f"Последний сдвиг: {self.last_dr:+.3f}", font=self.f_sm, fill=MUTED_RGB)

        # Sparkline Sigma R(t)
        sx0, sy0, sx1, sy1 = px + 245, 139, px + pw - 14, 212
        d.rounded_rectangle((sx0, sy0, sx1, sy1), radius=6, fill=(20, 23, 28), outline=BORDER_RGB)
        if len(self.r_hist) >= 2:
            vals = np.asarray(self.r_hist, dtype=np.float64)
            lo = min(float(vals.min()), 0.0)
            hi = max(float(vals.max()), 0.5)
            span = max(hi - lo, 1e-3)
            zy = int(sy1 - 6 - (0.0 - lo) / span * (sy1 - sy0 - 12))
            d.line((sx0 + 4, zy, sx1 - 4, zy), fill=(64, 72, 86), width=1)
            pts = [
                (int(sx0 + 6 + i * (sx1 - sx0 - 12) / (len(vals) - 1)),
                 int(sy1 - 6 - (v - lo) / span * (sy1 - sy0 - 12)))
                for i, v in enumerate(vals)
            ]
            d.line(pts, fill=CYAN_RGB, width=2)

        # 2. State badges
        d.rounded_rectangle((px, 234, px + pw, 322), radius=10, fill=CARD_RGB, outline=BORDER_RGB)
        edist, _ = _nearest_visible_bot(priv, cfg.width, cfg.min_vis_px)
        enemy_vis = edist is not None
        want = _want_weapon(priv, edist)
        cur_name = SLOT_RU.get(priv.weapon, f"#{priv.weapon}")
        want_name = SLOT_RU.get(want, f"#{want}")
        w_ok = (priv.weapon == want)
        d.text((px + 14, 243), f"Оружие: {cur_name} ({priv.weapon_ammo:.0f})", font=self.f_reg,
               fill=GREEN_RGB if w_ok else YELLOW_RGB)
        w_badge = f"ТОП ({want_name})" if w_ok else f"НУЖНА СМЕНА → {want_name}"
        w_col = GREEN_RGB if w_ok else RED_RGB
        bw = d.textbbox((0, 0), w_badge, font=self.f_badge)[2] + 16
        d.rounded_rectangle((px + pw - bw - 12, 242, px + pw - 12, 266), radius=5, fill=(36, 41, 50), outline=w_col)
        d.text((px + pw - bw - 4, 246), w_badge, font=self.f_badge, fill=w_col)

        badges = []
        if getattr(runner, 'chase_ttl', 0) > 0 or getattr(runner, 'chase_kill_window', 0) > 0:
            badges.append(('ПОГОНЯ', CYAN_RGB))
        streak = getattr(runner, 'rapid_streak', 0)
        if streak > 0:
            badges.append((f'СЕРИЯ x{streak}', GREEN_RGB))
        if priv.health < 55:
            badges.append(('НИЗКОЕ HP', RED_RGB))
        elif priv.health >= 80:
            badges.append(('ПОЛНОЕ HP', BLUE_RGB))
        if enemy_vis:
            badges.append(('ВРАГ В КАДРЕ', ORANGE_RGB))
        if not badges:
            badges.append(('ПАТРУЛЬ', MUTED_RGB))

        bx = px + 14
        for text_b, col_b in badges:
            tbw = d.textbbox((0, 0), text_b, font=self.f_badge)[2] + 16
            if bx + tbw > px + pw - 10:
                break
            d.rounded_rectangle((bx, 281, bx + tbw, 307), radius=6, fill=(36, 41, 50), outline=col_b)
            d.text((bx + 8, 285), text_b, font=self.f_badge, fill=col_b)
            bx += tbw + 8

        # 3. Live Event Feed
        d.rounded_rectangle((px, 330, px + pw, 688), radius=10, fill=CARD_RGB, outline=BORDER_RGB)
        d.text((px + 14, 338), 'Лента бонусов и штрафов', font=self.f_h2, fill=INK_RGB)
        d.text((px + 14, 364), f"Текущий тик (|ΔR|<0.005): {self.micro_text}", font=self.f_sm, fill=self.micro_col)
        d.line((px + 14, 386, px + pw - 14, 386), fill=BORDER_RGB, width=1)

        visible_feed = list(reversed(self.feed[-8:]))
        for i, ev in enumerate(visible_feed):
            fade = min(1.0, ev['ttl'] / (0.6 * FPS))
            base_c = GREEN_RGB if ev['val'] >= 0 else RED_RGB
            col = tuple(int(BG_RGB[c] + (base_c[c] - BG_RGB[c]) * max(0.35, fade)) for c in range(3))
            lbl = ev['label'] + (f" ×{ev['count']}" if ev['count'] > 1 else '')
            row_y = 395 + i * 35
            d.rounded_rectangle((px + 12, row_y, px + pw - 12, row_y + 29), radius=6, fill=(32, 36, 44))
            d.text((px + 22, row_y + 4), lbl, font=self.f_reg, fill=INK_RGB)
            val_s = f"{ev['val']:+.3f}" if abs(ev['val']) < 0.05 else f"{ev['val']:+.2f}"
            vb = d.textbbox((0, 0), val_s, font=self.f_mono)[2]
            d.text((px + pw - 22 - vb, row_y + 5), val_s, font=self.f_mono, fill=col)

        # 4. Grouped match summary
        d.rounded_rectangle((px, 696, px + pw, 888), radius=10, fill=CARD_RGB, outline=BORDER_RGB)
        d.text((px + 14, 704), 'Итоговая сводка по группам', font=self.f_h2, fill=INK_RGB)
        d.line((px + 14, 732, px + pw - 14, 732), fill=BORDER_RGB, width=1)
        col_w = (pw - 28) // 2
        for i, (grp, _) in enumerate(GROUPS):
            gx = px + 14 + (i % 2) * col_w
            gy = 744 + (i // 2) * 46
            gv = self.group_sums[grp]
            gcol = GREEN_RGB if gv > 0.001 else RED_RGB if gv < -0.001 else MUTED_RGB
            d.text((gx, gy), grp, font=self.f_sm, fill=MUTED_RGB)
            d.text((gx, gy + 18), f"{gv:+.2f}", font=self.f_h2, fill=gcol)

        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def record_reward_video(model_path, out_path, doom_map, seed, seconds, pwad, config_path, model_label=None):
    """Command: play deterministic argmax match via Runner and write 1600x900 35-FPS MP4 with silent audio."""
    weights, region_once, medkit_search_w, seg_len = _load_run_config(model_path, config_path)
    model_title, ckpt_detail, view_tag = _infer_model_info(model_path, model_label)
    cfg = replace(DM, map=doom_map, seg_len=seg_len, burn_in=seg_len // 4)
    variant = Variant(f'newmap_{doom_map}', pwads=(pwad,), split='newmap', kind='map') if pwad else BASE

    mdl = load_model(model_path, cfg).to(pick_device())
    chooser = DMAgent(mdl)
    chooser.reset()
    hud_bar = Hud()

    env_ref = []

    def _factory(c, v):
        e = _TapEnv(c, v)
        env_ref.append(e)
        return e

    runner = Runner(
        cfg, [variant], (seed,), rng_seed=0, base_share=1.0,
        env_factory=_factory, region_once=region_once, medkit_search_w=medkit_search_w,
    )
    rhud = _RewardHUD(doom_map, seed, seconds, model_title=model_title, ckpt_detail=ckpt_detail, view_tag=view_tag)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    sink = _SilentAudioVideoSink(out_path, FPS, (W, H))

    max_steps = int(round(seconds * FPS / cfg.frame_skip))
    tic_idx = 0
    try:
        runner.start()
        env = env_ref[-1]
        for _ in range(max_steps):
            priv = env.privileged()
            info = chooser.explain(env.last_obs.frames, env.last_obs.vec, env.last_obs.first)
            action = info['action']
            rec = runner.step(action)
            rhud.push_step(rec['parts'], weights, tic_idx)
            for rgb, p_tic in env.tic_frames:
                game = compose_view(rgb, p_tic, action, info, cfg, True, hud_bar, None, None)
                frame = rhud.render(game, p_tic, action, info, runner, tic_idx, cfg)
                sink.write(frame)
                rhud.tick_decay()
                tic_idx += 1
            if rec['done']:
                break
        m = env.privileged()
        print(f"written {out_path} ({tic_idx} tics / {tic_idx / FPS:.1f} s) "
              f"frags={m.frags:.0f} deaths={m.deaths:.0f} total_R={rhud.total_r:+.2f}", flush=True)
    finally:
        runner.close()
        sink.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--model-label', default=None, help='persistent model title shown on every frame')
    ap.add_argument('--config', default=None, help='optional config.json path (auto-detected if omitted)')
    ap.add_argument('--pwad', default=None, help='extra WAD file (e.g. cig_with_unknown.wad)')
    ap.add_argument('--doom-map', default='map02')
    ap.add_argument('--seed', type=int, default=50002)
    ap.add_argument('--seconds', type=int, default=120)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    record_reward_video(a.model, a.out, a.doom_map, a.seed, a.seconds, a.pwad, a.config, a.model_label)
