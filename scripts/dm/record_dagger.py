"""DAgger-Mem recording: the student plays, the privileged teacher labels every step.

Uses the existing executor/teacher separation in doomagent.dm.record.record_match:
executed = student actions (drives env + S1 cache prev_action), actions = teacher labels
(BC target). Output format is identical to teacher recordings (ep_*.npz + ep_*.frames.npy),
so the Stage 3 cache builder and mem-trace builder consume it unchanged.
Seeds default to 60000+ (disjoint from MAP01 gate seeds 50000-50023 and val seeds).
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
from dataclasses import replace

import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.model import load_model
from doomagent.dm.record import record_dataset
from doomagent.variants import Variant


class StudentExecutor:
    """Executor adapter: ignores the teacher label, plays the student chooser's action."""

    def __init__(self, chooser):
        self.chooser = chooser

    def reset(self, seed=None):
        self.chooser.reset()

    def __call__(self, obs, priv, label=None):
        return self.chooser(obs, priv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='student checkpoint (best PPO or v1)')
    ap.add_argument('--out', default='data/dm/dagger_v1')
    ap.add_argument('--maps-file', default='configs/dm/obsidian_dm_v1.json')
    ap.add_argument('--matches-per-variant', type=int, default=2)
    ap.add_argument('--seed-start', type=int, default=60000)
    ap.add_argument('--num-loops', type=int, default=4)
    ap.add_argument('--only-maps', default='', help='comma list subset of train maps (smoke tests)')
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    cfg = replace(DM, depth=True)  # depth only feeds privileged aux targets, never obs.frames
    model = load_model(args.ckpt, cfg)
    state, mem = model.state_dict(), model.memory
    cmode = getattr(model.loop, 'contractive_mode', 'none')
    del model
    chooser_kwargs = {}
    if cmode == 'ms_ccl_lite':
        chooser_kwargs['z_anchor_pull'] = False  # parcae semantics are not encoded in the ckpt keys
    executor = StudentExecutor(DMChooser(state, mem, cfg, keep_diag=False,
                                         num_loops=int(args.num_loops), **chooser_kwargs))

    md = json.load(open(args.maps_file))
    wad = md['pwad']
    names = [m.lower() for m in md['maps']['train']]
    if args.only_maps:
        keep = {m.strip().lower() for m in args.only_maps.split(',')}
        names = [m for m in names if m in keep]
    plan = []
    for i, m in enumerate(names):
        seeds = tuple(args.seed_start + i * 100 + j for j in range(args.matches_per_variant))
        plan.append((Variant('obs_' + m, pwads=(wad,), split='train', kind='map', doom_map=m), seeds))
    print(f'dagger recording: {len(plan)} variants x {args.matches_per_variant} matches, '
          f'student mode={cmode} K={args.num_loops} -> {args.out}', flush=True)
    record_dataset(args.out, plan, executor, cfg, workers=1)
    print(open(os.path.join(args.out, 'meta.json')).read(), flush=True)


if __name__ == '__main__':
    main()
