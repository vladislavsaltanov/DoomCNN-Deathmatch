"""E8 figures: zero-shot on MAP03-05, the shadow-teacher diagnosis and lava L0 (reports/dm/e8_newmap/).

- e8_frags.png: frags per match on the E7 base (cig.wad MAP02, 40 matches) and on MAP03-05 (40 newmap matches each);
- e8_models_mapXX.png: frags, K/D and the stuck share of every player on one map (models_figure);
- e8_play.png: how the play differs across maps — hits per shot, items, steps with a bot in sight, deaths,
  first of 8, time with heavy weapons in hand;
- e8_weapons.png: time with each weapon in hand on every map, the teacher against E6c and E6c without memory;
- e8_agree.png: agreement with the shadow teacher by head, the teacher-mode mix in the model states, move
  agreement in gear vs patrol;
- e8_lava.png: lava exposure on MAP02 (L0): entries and HP drops per match, share of steps and of lives with BFG.

    python scripts/dm/dm_e8_figures.py
"""
import json

import numpy as np

from doomagent.dm.reports import ENTITY, MUTED, SURFACE, _style, models_figure, plt
from doomagent.reports import CATEGORICAL

D = 'reports/dm/e8_newmap/'
FINAL = 'ppo_e6c_01001k'
NOMEM = FINAL + '_nomem'
MAPS = ['map03', 'map04', 'map05']
LABEL = {'teacher': 'teacher', 'random': 'random', FINAL: 'E6c', 'ppo_e6d_00503k': 'E6d',
         'ppo_explore_01001k': 'explore', 'ppo_kl_03000k': 'kl', 'dagger_sp_r2': 'dagger', NOMEM: 'E6c, no memory'}
PLAYERS = [FINAL, 'ppo_e6d_00503k', 'ppo_explore_01001k', 'ppo_kl_03000k', 'dagger_sp_r2', NOMEM, 'random']
HEADS = ['move', 'turn', 'fire', 'weapon']


def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError) as e:
        print('cannot load ' + path + ':', e, flush=True)
        raise SystemExit(1) from None


def load():
    e8 = {mp: load_json(D + 'e8_' + mp + '.json') for mp in MAPS}
    e7 = load_json('reports/dm/e7_test/e7_test.json')['models']
    diag = {'map02': load_json(D + 'diag_map02.json')}
    diag.update({mp: load_json(D + 'diag_' + mp + '.json') for mp in MAPS})
    return e8, e7, diag, load_json(D + 'lava_map02.json')


def grouped(ax, groups, series, title, colors):
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for k, (name, vals) in enumerate(series):
        b = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w, color=colors[k], label=name)
        ax.bar_label(b, labels=[f'{v:.2f}' for v in vals], color=MUTED, fontsize=6, padding=1)
    ax.set_xticks(x, groups, fontsize=8, rotation=15)
    ax.legend(frameon=False, fontsize=7, labelcolor=MUTED, ncol=min(len(series), 5))
    _style(ax, title)


def w567(models, name):
    return sum(models[name]['weapon_share'][str(s)] for s in (5, 6, 7))


def frags_figure(e8, e7, out):
    groups = ['base (E7)', 'map03', 'map04', 'map05']
    names = ['teacher', FINAL, 'ppo_e6d_00503k', NOMEM]
    vals = {n: [e7[n]['frags']['mean']] + [e8[mp]['models'][n]['frags']['mean'] for mp in MAPS] for n in names}
    colors = [ENTITY['teacher'], CATEGORICAL[1], CATEGORICAL[2], MUTED]
    fig, ax = plt.subplots(figsize=(14, 4.6), facecolor=SURFACE)
    grouped(ax, groups, [(LABEL[n], vals[n]) for n in names],
            'Frags per match: E7 base is cig.wad MAP02 (40 matches); maps are 40 newmap matches each', colors)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def play_figure(e8, out):
    names = ['teacher', FINAL, 'ppo_e6d_00503k', NOMEM]
    colors = [ENTITY['teacher'], CATEGORICAL[1], CATEGORICAL[2], MUTED]
    panels = [('hits_per_shot', 'hits per shot', 1), ('items', 'items picked up per match', 1),
              ('enemy_share', 'share of steps with a bot in sight', 1), ('deaths', 'deaths per match', 1)]
    fig, ax = plt.subplots(2, 3, figsize=(18, 8), facecolor=SURFACE)
    for a, (key, title, _) in zip(ax.flat[:4], panels, strict=True):
        grouped(a, MAPS, [(LABEL[n], [e8[mp]['models'][n][key]['mean'] for mp in MAPS]) for n in names],
                title, colors)
    grouped(ax.flat[4], MAPS, [(LABEL[n], [100 * e8[mp]['models'][n]['first_share'] for mp in MAPS]) for n in names],
            'first of 8 players, % of matches', colors)
    grouped(ax.flat[5], MAPS, [(LABEL[n], [100 * w567(e8[mp]['models'], n) for mp in MAPS]) for n in names],
            'time with heavy weapons (slots 5-7) in hand, %', colors)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def weapons_figure(e8, out):
    from doomagent.dm.weapons import WEAPONS
    slots = [str(s) for s in range(1, 8)]
    names = ['teacher', FINAL, NOMEM]
    colors = [ENTITY['teacher'], CATEGORICAL[1], MUTED]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4), facecolor=SURFACE, sharey=True)
    for a, mp in zip(axes, MAPS, strict=True):
        grouped(a, [WEAPONS[int(s)].name if int(s) in WEAPONS else s for s in slots],
                [(LABEL[n], [100 * e8[mp]['models'][n]['weapon_share'][s] for s in slots]) for n in names],
                mp + ': share of the match with each weapon in hand, % (40 matches)', colors)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def agree_figure(diag, out):
    maps = ['map02', 'map03', 'map04', 'map05']
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6), facecolor=SURFACE,
                           gridspec_kw={'width_ratios': (1.2, 1.2, 1)})
    grouped(ax[0], maps, [(h, [diag[mp]['rows']['agree'][h] for mp in maps]) for h in HEADS],
            'Agreement with the shadow teacher by head', [CATEGORICAL[1], CATEGORICAL[2], CATEGORICAL[3],
                                                         CATEGORICAL[4]])
    modes = ['gear', 'combat', 'chase', 'patrol']
    series = [(m, [diag[mp]['rows']['teacher_modes'].get(m, {}).get('share', 0.0) for mp in maps]) for m in modes]
    other = [max(0.0, 1.0 - sum(v[i] for _, v in series)) for i in range(len(maps))]
    grouped(ax[1], maps, series + [('other', other)], 'Teacher-mode mix in the model states',
            [CATEGORICAL[1], CATEGORICAL[2], CATEGORICAL[3], CATEGORICAL[4], MUTED])
    grouped(ax[2], maps, [(m, [diag[mp]['rows']['teacher_modes'].get(m, {}).get('agree', [0.0])[0]
                                   for mp in maps]) for m in ('gear', 'patrol')],
            'Move agreement in gear vs patrol mode',
            [CATEGORICAL[1], CATEGORICAL[4]])
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def lava_figure(lava, out):
    names = ['teacher', 'model']
    labels = ['teacher', 'E6c']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    grouped(ax[0], labels, [('entries per match', [lava[n]['entries_per_match'] for n in names]),
                            ('HP drops in lava per match', [lava[n]['hp_drops_per_match'] for n in names])],
            'Lava crossings on MAP02 (8 matches, L0: no hazard penalty)',
            [CATEGORICAL[1], CATEGORICAL[4]])
    grouped(ax[1], labels, [('steps in lava, %', [100 * lava[n]['lava_share'] for n in names]),
                            ('lives with BFG, %', [100 * lava[n]['lives_with_bfg'] / lava[n]['lives']
                                                   for n in names])],
            'Exposure and the BFG prize inside the pit', [CATEGORICAL[1], CATEGORICAL[4]])
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


if __name__ == '__main__':
    e8, e7, diag, lava = load()
    frags_figure(e8, e7, D + 'e8_frags.png')
    for mp in MAPS:
        order = [n for n in PLAYERS if n in e8[mp]['models']]
        models_figure({LABEL[n]: e8[mp]['models'][n] for n in order}, D + 'e8_models_' + mp + '.png',
                      teacher=e8[mp]['models']['teacher'])
    play_figure(e8, D + 'e8_play.png')
    weapons_figure(e8, D + 'e8_weapons.png')
    agree_figure(diag, D + 'e8_agree.png')
    lava_figure(lava, D + 'e8_lava.png')
    print('written', D + 'e8_{frags,models_map03,models_map04,models_map05,play,weapons,agree,lava}.png')
