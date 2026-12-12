"""Containment falsifier step 1 (minimax design): ORACLE-triggered L1 cut live A/B.
Trigger (privileged pose, upper bound): blocked-move streak >=8 with disp8<16u,
no fire in last 16 steps, and branch disagreement d=||rv-rp|| >= thi (95th pct of
healthy calibration rollout) -> latch branch_off='vision' (min hold 32 steps);
exit after 24 healthy steps with d <= tlo (60th pct); reset on life start.
Kill: cats not < smoke2 baseline (4/24), or healthy-seed frags drop >0.3 paired.
Same seeds 51000+ as smoke2 -> paired comparison. -> reports/dm/diag_containment_trigger.json"""
import json
from collections import deque
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPT = 'runs/dm/triloop_bc/last.pt'
WAD = 'data/dm/obsidian_dm_v1.wad'
SEEDS = list(range(51000, 51024))
CAL_SEEDS = [51000, 51001]


class TriggerChooser(DMChooser):
    def __init__(self, *a, thi=None, tlo=None, **kw):
        super().__init__(*a, **kw)
        self.thi, self.tlo = thi, tlo
        self._reset_ep()

    def _reset_ep(self):
        self._poses = deque(maxlen=9)
        self._acts = deque(maxlen=40)
        self._fires = deque(maxlen=16)
        self._latched = False
        self._hold = 0
        self._healthy = 0
        self._d_prev = 0.0
        self.stats = dict(steps=0, latched_steps=0, entries=0, entry_steps=[])

    def reset(self):
        super().reset()
        self._reset_ep()

    def __call__(self, obs, priv):
        if obs.first:
            self._reset_ep()
        self._poses.append((priv.px, priv.py))
        enemy_seen = any(l.object_name == 'DoomPlayer' for l in priv.labels)
        if self.agent is not None and self.thi is not None:
            m = self.agent.model
            blocked_streak = 0
            for a in reversed(self._acts):
                if a[0] == 0:
                    break
                blocked_streak += 1
            disp8 = 0.0
            if len(self._poses) >= 9:
                (x0, y0), (x1, y1) = self._poses[0], self._poses[-1]
                disp8 = float(np.hypot(x1 - x0, y1 - y0))
            fire_recent = any(a[2] > 0 for a in self._fires)
            healthy = disp8 >= 32.0 or enemy_seen
            if not self._latched:
                if blocked_streak >= 8 and disp8 < 16.0 and not fire_recent and self._d_prev >= self.thi:
                    self._latched = True
                    self._hold = 0
                    self._healthy = 0
                    self.stats['entries'] += 1
                    self.stats['entry_steps'].append(self.stats['steps'])
            else:
                self._hold += 1
                self._healthy = self._healthy + 1 if healthy else 0
                if self._hold >= 32 and self._healthy >= 24 and self._d_prev <= self.tlo:
                    self._latched = False
            m.branch_off = 'vision' if self._latched else None
        act = super().__call__(obs, priv)
        self.stats['steps'] += 1
        if self._latched:
            self.stats['latched_steps'] += 1
        self._acts.append(tuple(int(x) for x in act))
        self._fires.append(tuple(int(x) for x in act))
        if self.agent is not None:
            ro = getattr(self.agent.model, 'last_p_pre_all', None)
            if ro is not None:
                self._d_prev = float((ro[0, -1, 0] - ro[0, -1, 1]).norm())
        return act


def rollout(chooser, seeds):
    cfg = replace(DM, map='map17')
    v = Variant('obs_map17', pwads=(WAD,), split='train', kind='map', doom_map='map17')
    plan = [(v, tuple(seeds))]
    return evaluate_plan(plan, chooser, cfg, workers=2, trace=False)


def main():
    from doomagent.dm.env import DeathmatchEnv
    cfg = replace(DM, map='map17')
    model = load_model(CKPT, cfg)
    state, mem = model.state_dict(), model.memory
    del model
    variant = Variant('obs_map17', pwads=(WAD,), split='train', kind='map', doom_map='map17')
    # instrumented calibration rollout (seed 51000, trigger off): d=||rv-rp|| percentiles
    env = DeathmatchEnv(cfg, variant)
    obs = env.reset(51000)
    cal = TriggerChooser(state, mem, cfg, keep_diag=False, num_loops=4)
    cal.reset()
    ds = []
    done = False
    while not done:
        act = cal(obs, env.privileged())
        ds.append(cal._d_prev)
        obs, _, done = env.step(act)
    env.close()
    ds = np.array(ds)
    thi, tlo = float(np.percentile(ds, 95)), float(np.percentile(ds, 60))
    print(f'd percentiles: thi(95)={thi:.3f} tlo(60)={tlo:.3f} median={np.median(ds):.3f}', flush=True)
    import sys
    if '--thi' in sys.argv:
        thi = float(sys.argv[sys.argv.index('--thi') + 1])
        tlo = thi * 0.9
        print(f'THI OVERRIDE -> {thi}', flush=True)

    trig = TriggerChooser(state, mem, cfg, keep_diag=False, num_loops=4, thi=thi, tlo=tlo)
    res = rollout(trig, SEEDS)
    s = summarize(res)
    base = json.load(open('reports/dm/triloop_smoke2_map17_24.json'))
    bm = {e['seed']: e['frags'] for e in base['episodes']}
    am = {e['seed']: e['frags'] for e in res}
    healthy_seeds = [e['seed'] for e in base['episodes'] if e['stuck_share'] < 0.30]
    cats = [e['seed'] for e in res if e['stuck_share'] >= 0.30]
    out = dict(thi=thi, tlo=tlo, d_median=float(np.median(ds)),
               frags=float(s['frags']['mean']), stuck=float(s['stuck_share']['mean']),
               cats=cats, n_cats=len(cats),
               paired_W=int(sum(am[k] > bm[k] for k in bm)), paired_L=int(sum(am[k] < bm[k] for k in bm)),
               healthy_frag_delta=float(np.mean([am[k] - bm[k] for k in healthy_seeds])),
               trig_stats=trig.stats, per_seed={str(e['seed']): e for e in res})
    with open('reports/dm/diag_containment_trigger.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'per_seed'}, indent=1))


if __name__ == '__main__':
    main()
