import json

import numpy as np
import pytest
import torch

from dmfiles import make_match
from doomagent.dm.actions import N_LOGITS, VEC_DIM
from doomagent.dm.agent import DMAgent, DMChooser
from doomagent.dm.config import DM
from doomagent.dm.model import (POOLS, CoordAvgPool, DMNet, SpatialSoftmax, load_model, net_from_state, save_model)
from doomagent.dm.train import train

NEW = [p for p in POOLS if p != 'flatten']
FC_IN = {'flatten': 64 * 26 * 36, 'coord_avgpool': 64 * 4 * 6, 'spatial_softmax': 4 * 64}


def batch(B=2, T=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 255, (B, T, 4, DM.height, DM.width), generator=g, dtype=torch.uint8),
            torch.rand(B, T, VEC_DIM, generator=g))


def test_flatten_is_the_default_and_adds_no_weights():
    m = DMNet(DM, memory=True)
    assert m.pool_kind == 'flatten' and not any(k.startswith('pool.') for k in m.state_dict())
    assert m.fc[0].in_features == FC_IN['flatten']
    assert net_from_state(m.state_dict()).pool_kind == 'flatten'


@pytest.mark.parametrize('pool', NEW)
@pytest.mark.parametrize('memory', [False, True])
def test_pools_shrink_the_layer_and_keep_the_output_shape(pool, memory):
    f, v = batch()
    m = DMNet(DM, memory=memory, pool=pool)
    assert m.fc[0].in_features == FC_IN[pool]
    logits, _ = m(f, v)
    assert logits.shape == (2, 3, N_LOGITS)
    assert sum(p.numel() for p in m.fc.parameters()) < 1e6


def test_unknown_pool_is_refused():
    with pytest.raises(ValueError):
        DMNet(DM, pool='gap')


@pytest.mark.parametrize('pool', NEW)
def test_save_load_and_net_from_state_read_the_pool_back(pool, tmp_path):
    torch.manual_seed(0)
    m = DMNet(DM, memory=True, aux=True, residual=True, pool=pool).eval()
    save_model(m, tmp_path / 'p.pt')
    r = load_model(tmp_path / 'p.pt').eval()
    assert (r.pool_kind, r.residual, r.aux_on) == (pool, True, True)
    f, v = batch(1, 2)
    assert torch.allclose(m(f, v)[0], r(f, v)[0], atol=1e-6)
    assert net_from_state(m.state_dict(), DM, True).pool_kind == pool


@pytest.mark.parametrize('pool', NEW)
def test_step_by_step_equals_the_window_and_life_start_empties_the_memory(pool):
    torch.manual_seed(0)
    m = DMNet(DM, memory=True, pool=pool, hidden=64).eval()
    f, v = batch(1, 4)
    seq, _ = m(f, v)
    h, steps = None, []
    for t in range(4):
        out, h = m(f[:, t:t + 1], v[:, t:t + 1], h)
        steps.append(out)
    assert torch.allclose(seq, torch.cat(steps, 1), atol=1e-4)
    _, hid, _ = m.features_seq(f, v, torch.tensor([[False, False, True, False]]))
    _, hid2, _ = m.features_seq(f[:, 2:], v[:, 2:], torch.tensor([[True, False]]))
    assert torch.allclose(hid[:, 2:], hid2, atol=1e-4)


def test_spatial_softmax_finds_the_hot_spot_and_the_maximum():
    s = SpatialSoftmax(2)
    with torch.no_grad():
        s.tau_raw.fill_(-5.0)  # a very small temperature: close to an argmax
    f = torch.zeros(1, 2, 5, 9)
    f[0, 0, 1, 7] = 3.0
    f[0, 1, 4, 0] = 2.0
    out = s(f)[0]
    x, y, a, g = out[:2], out[2:4], out[4:6], out[6:]
    assert torch.allclose(x, torch.tensor([-1 + 2 * 7 / 8, -1.0]), atol=1e-3)
    assert torch.allclose(y, torch.tensor([-1 + 2 * 1 / 4, 1.0]), atol=1e-3)
    assert torch.allclose(a, torch.tensor([3.0, 2.0]), atol=1e-2) and torch.allclose(g, torch.tensor([3.0, 2.0]))


def test_spatial_softmax_says_when_a_feature_is_absent():
    s = SpatialSoftmax(1)
    empty, seen = torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)
    seen[0, 0, 2, 2] = 5.0
    assert s(empty)[0, 3] == 0.0 and s(seen)[0, 3] == 5.0


def test_coord_avgpool_knows_where_it_is_on_a_constant_map():
    torch.manual_seed(0)
    p = CoordAvgPool(64).eval()
    out = p(torch.ones(1, 64, 26, 36)).view(64, 4, 6)
    assert out.shape == (64, 4, 6) and out[:, 0, 0].sub(out[:, 3, 5]).abs().max() > 1e-4


@pytest.mark.parametrize('pool', NEW)
def test_agent_and_chooser_run_a_pooled_net(pool):
    m = DMNet(DM, memory=True, pool=pool, residual=True).eval()
    fr = np.random.default_rng(0).integers(0, 255, (4, DM.height, DM.width), dtype=np.uint8)
    vec = np.zeros(VEC_DIM, np.float32)
    a = DMAgent(m)
    for i in range(3):
        assert len(a.act(fr, vec, i == 0)) == 4
    c = DMChooser(m.state_dict(), True, DM)
    assert len(c(type('O', (), dict(frames=fr, vec=vec, first=True))(), None)) == 4


def test_train_with_a_pool_and_the_next_round_keeps_it(tmp_path):
    for s in range(3):
        make_match(tmp_path / 'd', s, T=70, first_at=(0, 30), aux=True, spatial=True)
    out = str(tmp_path / 'p.pt')
    train('m1', [str(tmp_path / 'd')], out, epochs=1, val=[], workers=0, batch_steps=64, aux_w=1.0, spatial_w=1.0,
          rnn_residual=True, memory_dropout=0.15, no_map_pose=True, pool='coord_avgpool')
    assert json.load(open(out + '.log.json'))['config']['pool'] == 'coord_avgpool'
    assert load_model(out).pool_kind == 'coord_avgpool'
    out2 = str(tmp_path / 'p2.pt')
    train('m1', [str(tmp_path / 'd')], out2, epochs=1, val=[], workers=0, batch_steps=64, aux_w=1.0, spatial_w=1.0,
          init=out)
    m2 = load_model(out2)
    assert (m2.pool_kind, m2.residual) == ('coord_avgpool', True)
