"""Academic 300-DPI Russian figures for E9 memory ablations and E4 multi-map PPO.

Generates 5 PNG figures in reports/dm/e9_memory/ strictly from JSON reports and log.jsonl:
- e9_fig1_progression.png
- e9_fig2_ppo_curves.png
- e9_fig3_memory_audit_4maps.png
- e9_fig4_horizon_map05.png
- e9_fig5_ablations.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / 'reports' / 'dm' / 'e9_memory'
RUNS = ROOT / 'runs' / 'dm' / 'e9'

# Clean academic palette (high contrast on white/paper background).
C_RGLRU = '#1D4ED8'
C_RGLRU_LIGHT = '#93C5FD'
C_GRU = '#D97706'
C_GRU_LIGHT = '#FCD34D'
C_IL = '#64748B'
C_GREEN = '#0D9488'
C_RED = '#DC2626'
C_PURPLE = '#7C3AED'
GRID_COL = '#E2E8F0'
TEXT_DARK = '#0F172A'
TEXT_MUTED = '#475569'


def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.8,
        'axes.facecolor': '#FFFFFF',
        'figure.facecolor': '#FFFFFF',
        'xtick.color': TEXT_DARK,
        'ytick.color': TEXT_DARK,
        'text.color': TEXT_DARK,
        'savefig.dpi': 300,
    })


def style_ax(ax, title='', ylabel='', grid_axis='y'):
    if title:
        ax.set_title(title, loc='left', pad=8, color=TEXT_DARK)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_MUTED)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_COL, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def boot_ci(vals, seed=0, n_boot=20000):
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


def metric_ci(report, model_key, field):
    pm = report['per_match'][model_key]
    return boot_ci([m[field] for m in pm])


def fig1_progression():
    """Fig 1: Stage-by-stage progression on MAP02 (ID) and MAP05 (OOD)."""
    e5_2 = load_json(REP / 'g3a_r1_map02.json')
    e5_5 = load_json(REP / 'g3a_r1_map05.json')
    g4_2 = load_json(REP / 'g4_g4a_map02.json')
    g4_5 = load_json(REP / 'g4_g4a_map05.json')
    rg_s0_2 = load_json(REP / 'g3b_rglru_map02.json')
    rg_s0_5 = load_json(REP / 'g3b_rglru_map05.json')
    rg_s1_2 = load_json(REP / 'rglru_r1_multiseed_s1_map02.json')
    rg_s1_5 = load_json(REP / 'rglru_r1_multiseed_s1_map05.json')
    rg_s2_2 = load_json(REP / 'rglru_r1_multiseed_s2_map02.json')
    rg_s2_5 = load_json(REP / 'rglru_r1_multiseed_s2_map05.json')
    ppo_rg_2 = load_json(REP / 'e4_ppo_rglru_map02.json')
    ppo_rg_5 = load_json(REP / 'e4_ppo_rglru_map05.json')
    ppo_gr_2 = load_json(REP / 'e4_ppo_gru_map02.json')
    ppo_gr_5 = load_json(REP / 'e4_ppo_gru_map05.json')

    def ms_mean_std(reports, key_fn, field):
        vals = [r['models'][key_fn(r)][field]['mean'] for r in reports]
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        return m, max(0.0, m - sd), m + sd

    stages = [
        'E5\nGRU r3',
        'G3a\nGRU r1',
        'G4a\nGRU r1',
        'G3b RG-LRU\nr1 (s0)',
        'RG-LRU r1\n(3 сида)',
        'E4 PPO\nGRU (1M)',
        'E4 PPO\nRG-LRU (1M)',
    ]

    def collect(m2, m5):
        # Returns dict of (mean, lo, hi) per stage for frags & stuck
        out = {'m2_f': [], 'm5_f': [], 'm2_s': [], 'm5_s': []}
        items = [
            (m2['e5'], 'e9_gru_w128_r3', m5['e5'], 'e9_gru_w128_r3'),
            (m2['e5'], 'e9_gru_w128_g3a_r1', m5['e5'], 'e9_gru_w128_g3a_r1'),
            (m2['g4'], 'e9_gru_w128_g4a_r1', m5['g4'], 'e9_gru_w128_g4a_r1'),
            (m2['s0'], 'e9_rglru_w128_g4a_r1', m5['s0'], 'e9_rglru_w128_g4a_r1'),
        ]
        for r2, k2, r5, k5 in items:
            out['m2_f'].append(metric_ci(r2, k2, 'frags'))
            out['m5_f'].append(metric_ci(r5, k5, 'frags'))
            out['m2_s'].append(metric_ci(r2, k2, 'stuck_share'))
            out['m5_s'].append(metric_ci(r5, k5, 'stuck_share'))

        # 3-seed mean +/- std across s0, s1, s2
        k_s1 = lambda r: next(k for k in r['models'] if 'r1' in k and 'nomem' not in k)
        out['m2_f'].append(ms_mean_std([m2['s0'], m2['s1'], m2['s2']], k_s1, 'frags'))
        out['m5_f'].append(ms_mean_std([m5['s0'], m5['s1'], m5['s2']], k_s1, 'frags'))
        out['m2_s'].append(ms_mean_std([m2['s0'], m2['s1'], m2['s2']], k_s1, 'stuck_share'))
        out['m5_s'].append(ms_mean_std([m5['s0'], m5['s1'], m5['s2']], k_s1, 'stuck_share'))

        for r2, k2, r5, k5 in [
            (m2['ppo_gr'], 'ppo_e4_gru_best', m5['ppo_gr'], 'ppo_e4_gru_best'),
            (m2['ppo_rg'], 'ppo_e4_rglru_best', m5['ppo_rg'], 'ppo_e4_rglru_best'),
        ]:
            out['m2_f'].append(metric_ci(r2, k2, 'frags'))
            out['m5_f'].append(metric_ci(r5, k5, 'frags'))
            out['m2_s'].append(metric_ci(r2, k2, 'stuck_share'))
            out['m5_s'].append(metric_ci(r5, k5, 'stuck_share'))
        return out

    data = collect(
        {'e5': e5_2, 'g4': g4_2, 's0': rg_s0_2, 's1': rg_s1_2, 's2': rg_s2_2, 'ppo_gr': ppo_gr_2, 'ppo_rg': ppo_rg_2},
        {'e5': e5_5, 'g4': g4_5, 's0': rg_s0_5, 's1': rg_s1_5, 's2': rg_s2_5, 'ppo_gr': ppo_gr_5, 'ppo_rg': ppo_rg_5},
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    x = np.arange(len(stages))
    w = 0.36

    # Panel A: Frags
    ax = axes[0]
    for offset, key, color, label in [
        (-w / 2, 'm2_f', C_RGLRU, 'MAP02 (обучающая база)'),
        (+w / 2, 'm5_f', C_GRU, 'MAP05 (невиданная OOD-карта)'),
    ]:
        means = [t[0] for t in data[key]]
        yerr = [[max(0.0, t[0] - t[1]) for t in data[key]], [max(0.0, t[2] - t[0]) for t in data[key]]]
        bars = ax.bar(x + offset, means, w, yerr=yerr, capsize=3, error_kw={'elinewidth': 1.1, 'ecolor': '#334155'},
                      color=color, alpha=0.9, label=label, zorder=3)
        for rect, m, hi in zip(bars, means, [t[2] for t in data[key]]):
            ax.text(rect.get_x() + rect.get_width() / 2, hi + 0.14, f'{m:.2f}',
                    ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=TEXT_DARK)
    style_ax(ax, 'а) Среднее число фрагов за матч (95% ДИ; для 3 сидов — mean ± std)', 'Фраги за матч')
    ax.set_xticks(x, stages, fontsize=8.2)
    ax.set_ylim(0, 10.2)
    ax.legend(frameon=False, loc='upper left', fontsize=8.5)

    # Panel B: Stuck share (%)
    ax = axes[1]
    for offset, key, color, label in [
        (-w / 2, 'm2_s', C_RGLRU, 'MAP02 (обучающая база)'),
        (+w / 2, 'm5_s', C_GRU, 'MAP05 (невиданная OOD-карта)'),
    ]:
        means = [100 * t[0] for t in data[key]]
        yerr = [[max(0.0, 100 * (t[0] - t[1])) for t in data[key]],
                [max(0.0, 100 * (t[2] - t[0])) for t in data[key]]]
        bars = ax.bar(x + offset, means, w, yerr=yerr, capsize=3, error_kw={'elinewidth': 1.1, 'ecolor': '#334155'},
                      color=color, alpha=0.9, label=label, zorder=3)
        for rect, m, hi in zip(bars, means, [100 * t[2] for t in data[key]]):
            ax.text(rect.get_x() + rect.get_width() / 2, hi + 0.45, f'{m:.1f}%',
                    ha='center', va='bottom', fontsize=7.3, color=TEXT_DARK)
    style_ax(ax, 'б) Доля застреваний (stuck_share, %; ниже — лучше)', 'Доля шагов в застое, %')
    ax.set_xticks(x, stages, fontsize=8.2)
    ax.set_ylim(0, 31.0)
    ax.legend(frameon=False, loc='upper right', fontsize=8.5)

    fig.suptitle('Прогрессия качества по этапам E5 → G3a → G4a → G3b → E4 PPO (40 матчей на модель)',
                 fontsize=12, fontweight='bold', y=1.03)
    out = REP / 'e9_fig1_progression.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def fig2_ppo_curves():
    """Fig 2: Multi-map PPO learning curves (0 -> 1M) for RG-LRU vs GRU."""
    def parse_log(folder):
        lines = (RUNS / folder / 'log.jsonl').read_text(encoding='utf-8').splitlines()
        recs = [json.loads(l) for l in lines]
        evals = [r for r in recs if r.get('kind') == 'eval']
        ups = [r for r in recs if r.get('kind') == 'update' and r.get('phase') == 'ppo']
        return evals, ups

    ev_rg, up_rg = parse_log('ppo_e4_rglru')
    ev_gr, up_gr = parse_log('ppo_e4_gru')

    def smooth(vals, win=15):
        arr = np.asarray(vals, dtype=float)
        if len(arr) < win:
            return arr
        kernel = np.ones(win) / win
        # Valid-edge padding for clean length preservation.
        pad_l = win // 2
        pad_r = win - 1 - pad_l
        padded = np.pad(arr, (pad_l, pad_r), mode='edge')
        return np.convolve(padded, kernel, mode='valid')

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), constrained_layout=True)

    # Panel 1: Overall val_score with CI
    ax = axes[0, 0]
    rg_ys = [e['val_score'] for e in ev_rg]
    gr_ys = [e['val_score'] for e in ev_gr]
    for ev, col, lbl, other_ys in [(ev_rg, C_RGLRU, 'PPO RG-LRU', gr_ys), (ev_gr, C_GRU, 'PPO GRU', rg_ys)]:
        xs = [e['step'] / 1e6 for e in ev]
        ys = [e['val_score'] for e in ev]
        lo = [e['frags']['lo'] for e in ev]
        hi = [e['frags']['hi'] for e in ev]
        ax.plot(xs, ys, marker='o', linewidth=2.2, color=col, label=lbl, zorder=4)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.14, zorder=2)
        for x0, y0, oy in zip(xs, ys, other_ys):
            above = y0 >= oy
            ax.annotate(f'{y0:.2f}', (x0, y0), xytext=(0, 7 if above else -13),
                        textcoords='offset points', ha='center', fontsize=7.5, color=col, fontweight='bold')
    style_ax(ax, 'а) Общий val_score (смесь MAP02–04, 30 матчей)', 'Средние фраги')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '252k', '504k', '756k', '1M'])
    ax.set_ylim(1.2, 9.8)
    ax.legend(frameon=False, loc='upper left')

    # Panel 2: Per-map val frags
    ax = axes[0, 1]
    map_styles = [('base', 'MAP02', '-'), ('newmap_map03', 'MAP03', '--'), ('newmap_map04', 'MAP04', ':')]
    for key, mname, ls in map_styles:
        ax.plot([e['step'] / 1e6 for e in ev_rg], [e['per_variant'][key] for e in ev_rg],
                linestyle=ls, marker='o', markersize=4, linewidth=1.8, color=C_RGLRU, label=f'RG-LRU {mname}')
        ax.plot([e['step'] / 1e6 for e in ev_gr], [e['per_variant'][key] for e in ev_gr],
                linestyle=ls, marker='s', markersize=4, linewidth=1.8, color=C_GRU, label=f'GRU {mname}')
    style_ax(ax, 'б) Динамика val_score по отдельным картам', 'Фраги на карте')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '252k', '504k', '756k', '1M'])
    ax.set_ylim(1.0, 10.8)
    ax.legend(frameon=False, ncol=2, fontsize=7.2, loc='upper left')

    # Panel 3: Val path
    ax = axes[0, 2]
    for ev, col, lbl in [(ev_rg, C_RGLRU, 'PPO RG-LRU'), (ev_gr, C_GRU, 'PPO GRU')]:
        xs = [e['step'] / 1e6 for e in ev]
        ys = [e['path'] / 1000.0 for e in ev]
        ax.plot(xs, ys, marker='o', linewidth=2.2, color=col, label=lbl)
        ax.annotate(f'{ys[-1]:.1f}k', (xs[-1], ys[-1]), xytext=(-12, 7 if col == C_RGLRU else -15),
                    textcoords='offset points', fontsize=8, fontweight='bold', color=col)
    style_ax(ax, 'в) Пройденный путь на валидации', 'Путь, тыс. ед.')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '252k', '504k', '756k', '1M'])
    ax.set_ylim(15, 24.5)
    ax.legend(frameon=False, loc='upper left')

    # Panel 4: Val stuck_share
    ax = axes[1, 0]
    rg_st = [100 * e['stuck_share'] for e in ev_rg]
    gr_st = [100 * e['stuck_share'] for e in ev_gr]
    for ev, col, lbl, other_ys in [(ev_rg, C_RGLRU, 'PPO RG-LRU', gr_st), (ev_gr, C_GRU, 'PPO GRU', rg_st)]:
        xs = [e['step'] / 1e6 for e in ev]
        ys = [100 * e['stuck_share'] for e in ev]
        ax.plot(xs, ys, marker='o', linewidth=2.2, color=col, label=lbl)
        for x0, y0, oy in zip(xs, ys, other_ys):
            above = y0 >= oy
            ax.annotate(f'{y0:.1f}%', (x0, y0), xytext=(0, 7 if above else -13),
                        textcoords='offset points', ha='center', fontsize=7.5, color=col)
    style_ax(ax, 'г) Доля застреваний на валидации', 'Доля шагов, %')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '252k', '504k', '756k', '1M'])
    ax.set_xlabel('Шаги среды')
    ax.set_ylim(2, 16)
    ax.legend(frameon=False, loc='upper right')

    # Panel 5: explained_var over updates
    ax = axes[1, 1]
    for ups, col, lbl in [(up_rg, C_RGLRU, 'PPO RG-LRU'), (up_gr, C_GRU, 'PPO GRU')]:
        xs = [u['step'] / 1e6 for u in ups]
        raw = [u['explained_var'] for u in ups]
        sm = smooth(raw, win=19)
        ax.plot(xs, raw, color=col, alpha=0.18, linewidth=0.8)
        ax.plot(xs, sm, color=col, linewidth=2.0, label=f'{lbl} (скольз. ср.)')
    style_ax(ax, 'д) Качество критика (explained_var, 50k→1M)', 'explained_var')
    ax.set_xlabel('Шаги среды (млн)')
    ax.set_ylim(0.25, 0.85)
    ax.legend(frameon=False, loc='lower right', fontsize=8)

    # Panel 6: prior_kl over updates
    ax = axes[1, 2]
    for ups, col, lbl in [(up_rg, C_RGLRU, 'PPO RG-LRU'), (up_gr, C_GRU, 'PPO GRU')]:
        xs = [u['step'] / 1e6 for u in ups]
        raw = [u['prior_kl'] for u in ups]
        sm = smooth(raw, win=19)
        ax.plot(xs, raw, color=col, alpha=0.18, linewidth=0.8)
        ax.plot(xs, sm, color=col, linewidth=2.0, label=f'{lbl} (скольз. ср.)')
    style_ax(ax, 'е) Отклонение от IL-якоря (prior_kl, 50k→1M)', 'KL(π || π_r1)')
    ax.set_xlabel('Шаги среды (млн)')
    ax.set_ylim(0.1, 1.25)
    ax.legend(frameon=False, loc='upper left', fontsize=8)

    fig.suptitle('Обучение мультикарточного PPO (MAP02 / MAP03 / MAP04): RG-LRU против GRU',
                 fontsize=12.5, fontweight='bold', y=1.02)
    out = REP / 'e9_fig2_ppo_curves.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def fig3_memory_audit_4maps():
    """Fig 3: 4-map memory audit (MAP02-05) across r1 starts, PPO base, PPO --no-memory."""
    maps = ['map02', 'map03', 'map04', 'map05']
    map_labels = ['MAP02 (ID)', 'MAP03 (ID)', 'MAP04 (ID)', 'MAP05 (OOD)']

    rglru_files = {
        'map02': ('g3b_rglru_map02.json', 'e4_ppo_rglru_map02.json'),
        'map03': ('e4_ppo_rglru_map03.json', 'e4_ppo_rglru_map03.json'),
        'map04': ('e4_ppo_rglru_map04.json', 'e4_ppo_rglru_map04.json'),
        'map05': ('g3b_rglru_map05.json', 'e4_ppo_rglru_map05.json'),
    }
    gru_files = {
        'map02': ('g4_g4a_map02.json', 'e4_ppo_gru_map02.json'),
        'map03': ('e4_ppo_gru_map03.json', 'e4_ppo_gru_map03.json'),
        'map04': ('e4_ppo_gru_map04.json', 'e4_ppo_gru_map04.json'),
        'map05': ('g4_g4a_map05.json', 'e4_ppo_gru_map05.json'),
    }

    series_spec = [
        ('RG-LRU r1 (IL)', C_IL, lambda m: (load_json(REP / rglru_files[m][0]), 'e9_rglru_w128_g4a_r1')),
        ('PPO RG-LRU (base)', C_RGLRU, lambda m: (load_json(REP / rglru_files[m][1]), 'ppo_e4_rglru_best')),
        ('PPO RG-LRU (nomem)', C_RGLRU_LIGHT, lambda m: (load_json(REP / rglru_files[m][1]), 'ppo_e4_rglru_best_nomem')),
        ('GRU r1 (IL)', '#94A3B8', lambda m: (load_json(REP / gru_files[m][0]), 'e9_gru_w128_g4a_r1')),
        ('PPO GRU (base)', C_GRU, lambda m: (load_json(REP / gru_files[m][1]), 'ppo_e4_gru_best')),
        ('PPO GRU (nomem)', C_GRU_LIGHT, lambda m: (load_json(REP / gru_files[m][1]), 'ppo_e4_gru_best_nomem')),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.5), constrained_layout=True, sharex=True)
    x = np.arange(len(maps))
    n = len(series_spec)
    w = 0.84 / n

    panels = [
        ('frags', 1.0, 'а) Фраги за матч (95% ДИ)', 'Фраги', 10.6, '{:.2f}', 0.12),
        ('path', 1e-3, 'б) Пройденный путь за матч (95% ДИ)', 'Путь, тыс. ед.', 29.5, '{:.1f}', 0.35),
        ('stuck_share', 100.0, 'в) Доля застреваний (stuck_share, %, 95% ДИ)', 'Доля в застое, %', 39.0, '{:.1f}', 0.6),
    ]

    for ax, (field, scale, title, ylabel, ylim, fmt, dy) in zip(axes, panels):
        for i, (lbl, col, getter) in enumerate(series_spec):
            vals, lo_e, hi_e, hi_vals = [], [], [], []
            for mp in maps:
                rep, key = getter(mp)
                mean, lo, hi = metric_ci(rep, key, field)
                vals.append(mean * scale)
                lo_e.append(max(0.0, (mean - lo) * scale))
                hi_e.append(max(0.0, (hi - mean) * scale))
                hi_vals.append(hi * scale)
            pos = x + (i - (n - 1) / 2) * w
            bars = ax.bar(pos, vals, w, yerr=[lo_e, hi_e], capsize=2.5,
                          error_kw={'elinewidth': 0.9, 'ecolor': '#334155'},
                          color=col, edgecolor='#FFFFFF', linewidth=0.5, label=lbl, zorder=3)
            for rect, v, hv in zip(bars, vals, hi_vals):
                ax.text(rect.get_x() + rect.get_width() / 2, hv + dy, fmt.format(v),
                        ha='center', va='bottom', fontsize=6.8, color=TEXT_DARK, rotation=0)
        style_ax(ax, title, ylabel)
        ax.set_ylim(0, ylim)

    axes[0].legend(frameon=False, ncol=3, loc='upper right', fontsize=8.5)
    axes[-1].set_xticks(x, map_labels, fontsize=10, fontweight='bold')
    fig.suptitle('4-карточный аудит памяти (MAP02–05, 40 матчей, сиды 50000:50040): base против --no-memory',
                 fontsize=12, fontweight='bold', y=1.015)
    out = REP / 'e9_fig3_memory_audit_4maps.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def fig4_horizon_map05():
    """Fig 4: Memory horizon test on OOD MAP05 (nomem / reset16 / reset32 / base)."""
    rg_m5 = load_json(REP / 'e4_ppo_rglru_map05.json')
    rg_rs = load_json(REP / 'e4_ppo_rglru_reset_map05.json')
    gr_m5 = load_json(REP / 'e4_ppo_gru_map05.json')
    gr_rs = load_json(REP / 'e4_ppo_gru_reset_map05.json')

    modes = ['Без памяти\n(--no-memory)', 'Сброс каждые\n16 шагов', 'Сброс каждые\n32 шага', 'Полная память\n(base)']
    rg_pairs = [
        (rg_m5, 'ppo_e4_rglru_best_nomem'),
        (rg_rs, 'ppo_e4_rglru_best_reset16'),
        (rg_rs, 'ppo_e4_rglru_best_reset32'),
        (rg_rs, 'ppo_e4_rglru_best'),
    ]
    gr_pairs = [
        (gr_m5, 'ppo_e4_gru_best_nomem'),
        (gr_rs, 'ppo_e4_gru_best_reset16'),
        (gr_rs, 'ppo_e4_gru_best_reset32'),
        (gr_rs, 'ppo_e4_gru_best'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)
    x = np.arange(len(modes))
    w = 0.35

    for ax, field, scale, title, ylabel, ylim, fmt, dy in [
        (axes[0], 'frags', 1.0, 'а) Фраги на OOD MAP05 при ограничении горизонта памяти (95% ДИ)',
         'Фраги за матч', 7.1, '{:.2f}', 0.12),
        (axes[1], 'stuck_share', 100.0, 'б) Доля застреваний на OOD MAP05 (95% ДИ; ниже — лучше)',
         'Доля в застое, %', 12.8, '{:.1f}%', 0.28),
    ]:
        for offset, pairs, col, lbl in [
            (-w / 2, rg_pairs, C_RGLRU, 'PPO RG-LRU'),
            (+w / 2, gr_pairs, C_GRU, 'PPO GRU'),
        ]:
            stats = [metric_ci(r, k, field) for r, k in pairs]
            means = [s[0] * scale for s in stats]
            yerr = [[max(0.0, (s[0] - s[1]) * scale) for s in stats],
                    [max(0.0, (s[2] - s[0]) * scale) for s in stats]]
            bars = ax.bar(x + offset, means, w, yerr=yerr, capsize=3.5,
                          error_kw={'elinewidth': 1.1, 'ecolor': '#334155'},
                          color=col, alpha=0.9, label=lbl, zorder=3)
            for rect, m, hi in zip(bars, means, [s[2] * scale for s in stats]):
                ax.text(rect.get_x() + rect.get_width() / 2, hi + dy, fmt.format(m),
                        ha='center', va='bottom', fontsize=8, fontweight='bold', color=TEXT_DARK)
        style_ax(ax, title, ylabel)
        ax.set_xticks(x, modes, fontsize=8.8)
        ax.set_ylim(0, ylim)
        ax.legend(frameon=False, loc='upper left' if field == 'frags' else 'upper right', fontsize=9)

    axes[0].annotate('RG-LRU: reset16 − base = −0.82*\n(память >16 шагов значима)',
                     xy=(1 - w / 2, 3.65), xytext=(0.15, 5.95),
                     fontsize=7.8, color=C_RGLRU, fontweight='bold',
                     arrowprops={'arrowstyle': '->', 'color': C_RGLRU, 'lw': 1.0})
    axes[0].annotate('GRU: пик на reset32 (4.55),\nnomem (3.92) ≈ base (3.98)',
                     xy=(2 + w / 2, 5.65), xytext=(1.95, 6.15),
                     fontsize=7.8, color='#B45309', fontweight='bold',
                     arrowprops={'arrowstyle': '->', 'color': '#B45309', 'lw': 1.0})

    fig.suptitle('Горизонт рабочей памяти на отложенной карте MAP05 (40 матчей, сиды 50000:50040)',
                 fontsize=12, fontweight='bold', y=1.03)
    out = REP / 'e9_fig4_horizon_map05.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def fig5_ablations():
    """Fig 5: Summary panel of E9 ablations (G2 pooling, G3b cells, G5 regression + reset16)."""
    g3a_2, g3a_5 = load_json(REP / 'g3a_r1_map02.json'), load_json(REP / 'g3a_r1_map05.json')
    c_2, c_5 = load_json(REP / 'g2_coord_avgpool_map02.json'), load_json(REP / 'g2_coord_avgpool_map05.json')
    s_2, s_5 = load_json(REP / 'g2_spatial_softmax_map02.json'), load_json(REP / 'g2_spatial_softmax_map05.json')

    g4_2, g4_5 = load_json(REP / 'g4_g4a_map02.json'), load_json(REP / 'g4_g4a_map05.json')
    mg_2, mg_5 = load_json(REP / 'g3b_mingru_map02.json'), load_json(REP / 'g3b_mingru_map05.json')
    rg_2, rg_5 = load_json(REP / 'g3b_rglru_map02.json'), load_json(REP / 'g3b_rglru_map05.json')

    g5_23 = load_json(REP / 'g5_r23_map05.json')
    g6_rs = load_json(REP / 'g5_r3reset_map05.json')

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), constrained_layout=True)

    # Panel A: G2 pooling vs flatten (GRU G3a r1)
    ax = axes[0]
    cats = ['flatten\n(30.7M)', 'coord_avgpool\n(0.79M)', 'spatial_softmax\n(0.13M)']
    p_m2 = [metric_ci(g3a_2, 'e9_gru_w128_g3a_r1', 'frags'),
            metric_ci(c_2, 'e9_gru_w128_g2_coord_avgpool_r1', 'frags'),
            metric_ci(s_2, 'e9_gru_w128_g2_spatial_softmax_r1', 'frags')]
    p_m5 = [metric_ci(g3a_5, 'e9_gru_w128_g3a_r1', 'frags'),
            metric_ci(c_5, 'e9_gru_w128_g2_coord_avgpool_r1', 'frags'),
            metric_ci(s_5, 'e9_gru_w128_g2_spatial_softmax_r1', 'frags')]
    x = np.arange(len(cats))
    w = 0.35
    for off, stats, col, lbl in [(-w / 2, p_m2, C_RGLRU, 'MAP02'), (+w / 2, p_m5, C_GRU, 'MAP05 (OOD)')]:
        means = [t[0] for t in stats]
        yerr = [[max(0.0, t[0] - t[1]) for t in stats], [max(0.0, t[2] - t[0]) for t in stats]]
        bars = ax.bar(x + off, means, w, yerr=yerr, capsize=3, color=col, alpha=0.9, label=lbl, zorder=3)
        for rect, m, t in zip(bars, means, stats):
            ax.text(rect.get_x() + rect.get_width() / 2, t[2] + 0.12, f'{m:.2f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
    style_ax(ax, 'а) G2: пулинг вместо flatten (G3a GRU r1)', 'Фраги за матч (95% ДИ)')
    ax.set_xticks(x, cats, fontsize=8.5)
    ax.set_ylim(0, 7.2)
    ax.legend(frameon=False, loc='upper right')

    # Panel B: G3b cell comparison on G4a r1
    ax = axes[1]
    cells = ['GRU\n(1.61M)', 'minGRU\n(0.55M)', 'RG-LRU\n(0.82M)']
    c_m2 = [metric_ci(g4_2, 'e9_gru_w128_g4a_r1', 'frags'),
            metric_ci(mg_2, 'e9_mingru_w128_g4a_r1', 'frags'),
            metric_ci(rg_2, 'e9_rglru_w128_g4a_r1', 'frags')]
    c_m5 = [metric_ci(g4_5, 'e9_gru_w128_g4a_r1', 'frags'),
            metric_ci(mg_5, 'e9_mingru_w128_g4a_r1', 'frags'),
            metric_ci(rg_5, 'e9_rglru_w128_g4a_r1', 'frags')]
    s_m5 = [100 * g4_5['models']['e9_gru_w128_g4a_r1']['stuck_share']['mean'],
            100 * mg_5['models']['e9_mingru_w128_g4a_r1']['stuck_share']['mean'],
            100 * rg_5['models']['e9_rglru_w128_g4a_r1']['stuck_share']['mean']]
    x = np.arange(len(cells))
    for off, stats, col, lbl in [(-w / 2, c_m2, C_RGLRU, 'MAP02'), (+w / 2, c_m5, C_GRU, 'MAP05 (OOD)')]:
        means = [t[0] for t in stats]
        yerr = [[max(0.0, t[0] - t[1]) for t in stats], [max(0.0, t[2] - t[0]) for t in stats]]
        bars = ax.bar(x + off, means, w, yerr=yerr, capsize=3, color=col, alpha=0.9, label=lbl, zorder=3)
        for j, (rect, m, t) in enumerate(zip(bars, means, stats)):
            txt = f'{m:.2f}' if off < 0 else f'{m:.2f}\n({s_m5[j]:.1f}% ст.)'
            ax.text(rect.get_x() + rect.get_width() / 2, t[2] + 0.12, txt,
                    ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    style_ax(ax, 'б) G3b: выбор ячейки на базе G4a r1', 'Фраги за матч (95% ДИ)')
    ax.set_xticks(x, cells, fontsize=8.8)
    ax.set_ylim(0, 7.5)
    ax.legend(frameon=False, loc='upper left')

    # Panel C: G5 RG-LRU regression across rounds + reset16 recovery on MAP05
    ax = axes[2]
    g5_labels = ['BC', 'r1', 'r2', 'r3', 'r3\n(reset16)']
    g5_items = [
        (rg_5, 'g4a_rg_lru_h512_w128', C_IL),
        (rg_5, 'e9_rglru_w128_g4a_r1', C_RGLRU),
        (g5_23, 'e9_rglru_w128_g4a_r2', C_RED),
        (g5_23, 'e9_rglru_w128_g4a_r3', C_RED),
        (g6_rs, 'e9_rglru_w128_g4a_r3_reset16', C_GREEN),
    ]
    x = np.arange(len(g5_labels))
    f_stats = [metric_ci(r, k, 'frags') for r, k, _ in g5_items]
    s_stats = [100 * r['models'][k]['stuck_share']['mean'] for r, k, _ in g5_items]
    cols = [c for _, _, c in g5_items]
    means = [t[0] for t in f_stats]
    yerr = [[max(0.0, t[0] - t[1]) for t in f_stats], [max(0.0, t[2] - t[0]) for t in f_stats]]
    bars = ax.bar(x, means, 0.56, yerr=yerr, capsize=3, color=cols, alpha=0.88, label='Фраги (левая ось)', zorder=3)
    for rect, m, t in zip(bars, means, f_stats):
        ax.text(rect.get_x() + rect.get_width() / 2, t[2] + 0.08, f'{m:.2f}',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    style_ax(ax, 'в) G5: регрессия r2/r3 и сброс reset16 (MAP05)', 'Фраги за матч (95% ДИ)')
    ax.set_xticks(x, g5_labels, fontsize=8.5)
    ax.set_ylim(0, 2.75)

    ax2 = ax.twinx()
    ax2.plot(x, s_stats, color='#0F172A', marker='D', markersize=5.5, linewidth=1.8, linestyle='--',
             label='Застой, % (правая ось)', zorder=5)
    for xi, sv in zip(x, s_stats):
        ax2.annotate(f'{sv:.1f}%', (xi, sv), xytext=(0, 9), textcoords='offset points',
                     ha='center', fontsize=7.5, fontweight='bold', color='#0F172A',
                     bbox={'boxstyle': 'round,pad=0.15', 'facecolor': '#FFFFFF', 'edgecolor': 'none', 'alpha': 0.8})
    ax2.set_ylabel('Доля застреваний, %', color='#0F172A')
    ax2.set_ylim(0, 42)
    ax2.spines['top'].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc='upper right', fontsize=7.5)

    fig.suptitle('Сводная панель структурных абляций E9 (40 матчей, сиды 50000:50040)',
                 fontsize=12.2, fontweight='bold', y=1.03)
    out = REP / 'e9_fig5_ablations.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def main():
    setup_style()
    REP.mkdir(parents=True, exist_ok=True)
    fig1_progression()
    fig2_ppo_curves()
    fig3_memory_audit_4maps()
    fig4_horizon_map05()
    fig5_ablations()
    print('generated 5 figures in', REP)


if __name__ == '__main__':
    main()
