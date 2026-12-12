"""H2 vision tract (standalone S1 trained on frames): loss wiring + grads only to S1 side."""
import importlib.util
import os

import numpy as np
import torch

from doomagent.dm.actions import HEAD_SIZES
from doomagent.dm.config import DM
from doomagent.dm.data import MatchSegments, stack_at

_spec = importlib.util.spec_from_file_location(
    'train_h2_vision', os.path.join(os.path.dirname(__file__), '..', '..', 'scripts', 'dm',
                                    'train_h2_vision.py'))
h2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h2)


def _synthetic_batch(B=2, T=8):
    g = torch.Generator().manual_seed(0)
    return dict(
        frames=torch.randint(0, 256, (B, T, DM.stack, DM.height, DM.width), dtype=torch.uint8, generator=g),
        vec=torch.zeros(B, T, 22), first=torch.zeros(B, T, dtype=torch.bool),
        prev_action=torch.zeros(B, T, 4, dtype=torch.int64),
        action=torch.stack([torch.randint(0, s, (B, T), generator=g) for s in HEAD_SIZES], -1),
        loss=torch.ones(B, T, dtype=torch.bool), valid=torch.ones(B, T, dtype=torch.bool),
        aux_depth=torch.rand(B, T, 8, 16), aux_depth_ok=torch.ones(B, dtype=torch.bool),
    )


def test_tract_loss_grads_only_to_s1_side():
    model = h2.build_tract()
    total, metrics = h2.tract_loss(model, _synthetic_batch())
    total.backward()
    assert model.backbone.conv1.weight.grad is not None
    assert model.head_move.weight.grad is not None
    assert model.loop is not None
    loop_grads = [p.grad for n, p in model.named_parameters() if n.startswith('loop.')]
    assert all(g is None for g in loop_grads)  # System2 frozen out of H2 tract training
    assert set(metrics) >= {'move', 'turn', 'fire', 'weapon', 'aux_depth', 'total'}


def test_dataset_reads_raw_frames_not_cache():
    f = 'data/dm/r0/ep_base_30000.npz'
    if not os.path.exists(f):
        return  # data-dependent; CI without dm records skips
    ds = MatchSegments([f], seg_len=32, burn_in=8, stack=DM.stack)
    sample = ds[3]
    i, s, e, lf = ds.index[3]
    mm = np.load(f[:-4] + '.frames.npy', mmap_mode='r')
    expect = np.stack([stack_at(mm, s + j, ds.eps[i]['starts'][s + j], DM.stack) for j in range(4)])
    assert torch.equal(sample['frames'][:4], torch.from_numpy(expect))
