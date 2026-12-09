"""[Query] Paired v1 vs v2 CorticalLoop diagnosis: live MAP01 eval (same seeds, ablations, per-step
traces: p_pre, slot-mass vector, online decision flips) + T=32 cache slot masses. No training.
Never touches cig MAP05."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import json
import shutil
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.corticalloop_s3 import build_s3_splits, iter_episode_groups
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPTS = {'v1': 'runs/dm/corticalloop_s3/arm_a_mf.pt', 'v2': 'runs/dm/corticalloop_s3_v2/arm_a_mf.pt'}
MODES = {
    'baseline': {},
    'zero_plan': dict(zero_plan=True),
    'freeze_memory': dict(frozen_memory=True),
    'shuffle_slots': dict(shuffle_slots=True),
}
SEEDS = tuple(range(50000, 50005))  # first 5 of the sanity seeds


class DiagChooser(DMChooser):
    """DMChooser + per-episode archive of p_pre vectors, slot-mass vectors and online flip rate."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.archive, self._pp, self._sm = [], [], []

    def _archive_current(self):
        if not self._pp:
            return
        pp = np.stack(self._pp)
        flips = [d.get('decision_flip_rate') for d in self._diag]
        sm = np.mean(self._sm, axis=0) if self._sm and len(self._sm[0]) == 8 else None
        self.archive.append(dict(
            steps=len(self._pp),
            p_pre_std_ep=float(pp.std(0).mean()) if len(pp) > 1 else 0.0,
            flip_online=float(np.mean(flips)) if flips else None,
            slot_mass_mean=[round(float(x), 4) for x in sm] if sm is not None else None,
            slot_mass_min_ep=float(sm.min()) if sm is not None else None))

    def reset(self):
        self._archive_current()
        super().reset()
        self._pp, self._sm = [], []

    def __call__(self, obs, priv):
        act = super().__call__(obs, priv)
        m = self.agent.model
        p = getattr(m, 'last_plan_pre', None)
        if p is not None:
            self._pp.append(p.detach().cpu().float().numpy().reshape(-1, p.shape[-1]).copy())
        sm = (getattr(m, 'last_xray', None) or {}).get('slot_mass')
        if sm is not None:
            self._sm.append([float(x) for x in sm])
        return act

    def finish(self):
        self._archive_current()
        self._pp, self._sm = [], []
        return self.archive


def cache_slot_masses(ckpt, val_items, dev):
    model = load_model(ckpt, DM).to(dev).eval()
    masses = []

    def hook(module, inp, out):
        trace = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        if trace and trace.get('slot_mass_mean') is not None:
            masses.append([float(x) for x in trace['slot_mass_mean']])

    h = model.loop.register_forward_hook(hook)
    p_all = []
    try:
        st = model.init_state(4, device=dev)
        with torch.no_grad():
            for b in iter_episode_groups(val_items[:4], batch_size=4, seg_len=32, seed=0, weighted=False):
                if b['reset_group']:
                    st = model.init_state(4, device=dev)
                p_pre, st, _ = model.encode_s2_from_cache(
                    b['z0'].to(dev), b['m0'].to(dev), state=st, prev_actions=b['prev_action'].to(dev),
                    first=b['respawn'].to(dev), match_first=b['match_first'].to(dev),
                    num_loops=4, collect_diag=True)
                p_all.append(p_pre.reshape(-1, p_pre.shape[-1])[b['valid'].reshape(-1)].cpu())
    finally:
        h.remove()
    pp = torch.cat(p_all, dim=0)
    vec = np.mean(masses, axis=0) if masses else None

    def nrm(t):
        return round(float(t.detach().float().norm()), 4) if t is not None else None

    loop = model.loop
    return dict(
        slot_mass_mean=[round(float(x), 4) for x in vec] if vec is not None else None,
        slot_mass_min_of_mean=round(float(vec.min()), 4) if vec is not None else None,
        cache_pre_std=round(float(pp.std(0).mean()), 4),
        readout_norm=nrm(loop.readout_proj.weight),
        w_nav_norm=nrm(model.w_nav.weight),
        out_norm_gain_norm=nrm(getattr(loop.out_norm, 'weight', None)))


def live_diag(ckpt):
    cfg = replace(DM, map='map01')
    plan = [(Variant('newmap_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='newmap', kind='map'), SEEDS)]
    model = load_model(ckpt, cfg)
    state, mem = model.state_dict(), model.memory
    del model
    out = {}
    for name, kw in MODES.items():
        chooser = DiagChooser(state, mem, cfg, keep_diag=True, num_loops=4, **kw)
        res = evaluate_plan(plan, chooser, cfg, workers=1, trace=False)
        arch = chooser.finish()
        s = summarize(res)
        eps = [dict(seed=r['seed'], frags=r['frags'], stuck_share=round(r['stuck_share'], 4), **a)
               for r, a in zip(res, arch)]
        sm_all = [e['slot_mass_mean'] for e in eps if e.get('slot_mass_mean')]
        out[name] = dict(
            frags=s['frags']['mean'], frags_ci=[s['frags']['lo'], s['frags']['hi']],
            stuck_share=s['stuck_share']['mean'], hits_per_shot=s['hits_per_shot']['mean'],
            kd_total=s['kd_total'], episodes=eps,
            flip_online_mean=round(float(np.mean([e['flip_online'] for e in eps if e['flip_online'] is not None])), 4) if eps else None,
            slot_mass_mean_overall=[round(float(x), 4) for x in np.mean(sm_all, axis=0)] if sm_all else None)
        print(f"[diag] {ckpt} {name}: frags={out[name]['frags']:.3f} stuck={out[name]['stuck_share']:.4f} "
              f"flip={out[name]['flip_online_mean']} slotmass={out[name]['slot_mass_mean_overall']}", flush=True)
    return out


def main():
    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, val_items = build_s3_splits('E:/OtherProjects/DoomCNN/DoomCNN/data/dm',
                                   'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16')
    report = {}
    for tag, ckpt in CKPTS.items():
        print(f'== {tag} cache (T=32) ==', flush=True)
        report[tag] = dict(ckpt=ckpt, cache=cache_slot_masses(ckpt, val_items, dev))
        print(json.dumps(report[tag]['cache']), flush=True)
        print(f'== {tag} live (T=1, seeds {SEEDS[0]}..{SEEDS[-1]}) ==', flush=True)
        report[tag]['live'] = live_diag(ckpt)
    for tag in CKPTS:
        eps = report[tag]['live']['baseline']['episodes']
        st = [e for e in eps if e['stuck_share'] >= 0.15]
        ca = [e for e in eps if e['stuck_share'] < 0.15]

        def m(lst, k):
            vals = [e[k] for e in lst if e.get(k) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        report[tag]['stuck_vs_calm'] = dict(
            n_stuck=len(st), n_calm=len(ca),
            pre_std_stuck=m(st, 'p_pre_std_ep'), pre_std_calm=m(ca, 'p_pre_std_ep'),
            flip_stuck=m(st, 'flip_online'), flip_calm=m(ca, 'flip_online'))
    path = 'reports/dm/corticalloop_s3_v1v2_diag.json'
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print('saved', path, flush=True)
    print(json.dumps({t: report[t]['stuck_vs_calm'] for t in CKPTS}, indent=1))


if __name__ == '__main__':
    main()
