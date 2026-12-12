"""E2 escape-option falsifier (minimax I2): oracle blocked-streak trigger ->
deterministic seeded MOVE replacement (turn/fire untouched) until movement resumes.
Paired vs smoke3 on same seeds. Kill: MAP17 cats>2/24 or MAP01 frags<3.3.
-> reports/dm/diag_escape_<map>.json"""
import argparse
import json
from collections import deque
from dataclasses import replace

import numpy as np

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPT = 'runs/dm/triloop_bc/last.pt'
WAD = 'data/dm/obsidian_dm_v1.wad'
ESCAPE_MOVES = [1, 2, 3, 4, 5, 6]  # fwd/back/strafe/fwd-diag (never stay)


class EscapeChooser(DMChooser):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._reset_ep()

    def _reset_ep(self):
        self._poses = deque(maxlen=17)
        self._acts = deque(maxlen=24)
        self._fires = deque(maxlen=16)
        self._latched = False
        self._hold = 0
        self._rng = np.random.default_rng(777)
        self._entries = 0
        self._latched_steps = 0

    def reset(self):
        super().reset()
        self._reset_ep()

    def __call__(self, obs, priv):
        if obs.first:
            self._reset_ep()
        self._poses.append((priv.px, priv.py))
        disp8 = 0.0
        if len(self._poses) >= 9:
            (x0, y0), (x1, y1) = self._poses[-9], self._poses[-1]
            disp8 = float(np.hypot(x1 - x0, y1 - y0))
        disp17 = 0.0
        if len(self._poses) >= 17:
            (x0, y0), (x1, y1) = self._poses[0], self._poses[-1]
            disp17 = float(np.hypot(x1 - x0, y1 - y0))
        streak = 0
        for a in reversed(self._acts):
            if a[0] == 0:
                break
            streak += 1
        fire_recent = any(a[2] > 0 for a in self._fires)
        if not self._latched:
            if streak >= 8 and disp8 < 16.0 and not fire_recent:
                self._latched = True
                self._hold = 0
                self._entries += 1
        else:
            self._hold += 1
            if disp17 >= 32.0 or self._hold >= 64:
                self._latched = False
        act = super().__call__(obs, priv)
        act = tuple(int(x) for x in act)
        if self._latched:
            act = (int(self._rng.choice(ESCAPE_MOVES)), act[1], act[2], act[3])
            self._latched_steps += 1
        self._acts.append(act)
        self._fires.append(act)
        return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='map17')
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--seed-start', type=int, default=51000)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    cfg = replace(DM, map=args.map)
    seeds = list(range(args.seed_start, args.seed_start + args.n))
    v = Variant(f'obs_{args.map}', pwads=(WAD,), split='train', kind='map', doom_map=args.map)
    model = load_model(CKPT, cfg)
    state, mem = model.state_dict(), model.memory
    del model
    chooser = EscapeChooser(state, mem, cfg, keep_diag=False, num_loops=4)
    res = evaluate_plan([(v, tuple(seeds))], chooser, cfg, workers=args.workers, trace=False)
    s = summarize(res)
    cats = [int(e['seed']) for e in res if e['stuck_share'] >= 0.30]
    base_path = f'reports/dm/triloop_smoke3_{args.map}_24.json'
    base = {e['seed']: e for e in json.load(open(base_path))['episodes']}
    paired_w = sum(1 for e in res if e['frags'] > base[e['seed']]['frags'])
    paired_l = sum(1 for e in res if e['frags'] < base[e['seed']]['frags'])
    out = dict(map=args.map, frags=s['frags']['mean'], stuck=float(s['stuck_share']['mean']),
               cats=cats, n_cats=len(cats), paired_vs_smoke3_W=paired_w, paired_vs_smoke3_L=paired_l,
               per_seed={str(e['seed']): dict(frags=e['frags'], stuck=e['stuck_share']) for e in res})
    path = f'reports/dm/diag_escape_{args.map}.json'
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'per_seed'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
