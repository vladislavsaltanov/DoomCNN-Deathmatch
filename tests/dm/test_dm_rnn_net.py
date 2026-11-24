
import pytest
import torch

from doomagent.dm.actions import N_LOGITS, VEC_DIM
from doomagent.dm.agent import DMAgent, DMChooser
from doomagent.dm.config import DM
from doomagent.dm.model import DMNet, load_model, net_from_state, save_model
from doomagent.dm.rnn import KINDS


def batch(B=2, T=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 255, (B, T, 4, DM.height, DM.width), generator=g, dtype=torch.uint8),
            torch.rand(B, T, VEC_DIM, generator=g))


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('hidden', [256, 512])
def test_forward_and_state_shape(kind, hidden):
    f, v = batch()
    m = DMNet(DM, memory=True, rnn=kind, hidden=hidden)
    logits, h = m(f, v)
    assert logits.shape == (2, 3, N_LOGITS) and h.shape == (1, 2, m.gru.state_size)
    assert m.head.in_features == hidden


@pytest.mark.parametrize('kind', KINDS)
def test_step_by_step_equals_the_window(kind):
    torch.manual_seed(0)
    m = DMNet(DM, memory=True, rnn=kind, hidden=64).eval()
    f, v = batch(1, 6)
    seq, _ = m(f, v)
    h, steps = None, []
    for t in range(6):
        out, h = m(f[:, t:t + 1], v[:, t:t + 1], h)
        steps.append(out)
    assert torch.allclose(seq, torch.cat(steps, 1), atol=1e-4)


@pytest.mark.parametrize('kind', KINDS)
def test_life_start_empties_the_memory_in_a_window(kind):
    torch.manual_seed(0)
    m = DMNet(DM, memory=True, rnn=kind, hidden=64).eval()
    f, v = batch(1, 4)
    first = torch.tensor([[False, False, True, False]])
    _, hid, _ = m.features_seq(f, v, first)
    _, hid2, _ = m.features_seq(f[:, 2:], v[:, 2:], torch.tensor([[True, False]]))
    assert torch.allclose(hid[:, 2:], hid2, atol=1e-4)


@pytest.mark.parametrize('kind', KINDS)
def test_save_load_reads_the_core_back(kind, tmp_path):
    torch.manual_seed(0)
    m = DMNet(DM, memory=True, aux=True, rnn=kind, hidden=96).eval()
    save_model(m, tmp_path / 'm.pt')
    r = load_model(tmp_path / 'm.pt').eval()
    assert (r.rnn_kind, r.hidden, r.aux_on) == (kind, 96, True)
    f, v = batch(1, 2)
    assert torch.allclose(m(f, v)[0], r(f, v)[0], atol=1e-6)


def test_old_gru_state_dict_builds_the_default_net():
    state = DMNet(DM, memory=True).state_dict()
    m = net_from_state(state)
    assert (m.rnn_kind, m.hidden, m.memory) == ('gru', 512, True)
    assert not net_from_state(DMNet(DM, memory=False).state_dict()).memory


@pytest.mark.parametrize('kind', KINDS)
def test_agent_and_chooser_run_every_core(kind):
    import numpy as np
    m = DMNet(DM, memory=True, rnn=kind, hidden=64).eval()
    fr = np.random.default_rng(0).integers(0, 255, (4, DM.height, DM.width), dtype=np.uint8)
    vec = np.zeros(VEC_DIM, np.float32)
    a = DMAgent(m)
    for i in range(3):
        assert len(a.act(fr, vec, i == 0)) == 4
    info = a.explain(fr, vec, False)
    assert info['h'].shape == (m.hidden,)
    c = DMChooser(m.state_dict(), True, DM, keep_trace=True)
    for i in range(2):
        c(type('O', (), dict(frames=fr, vec=vec, first=i == 0))(), None)
    assert c.take_trace()['h'].shape == (2, m.hidden)



def _residual_net(**kw):
    torch.manual_seed(0)
    return DMNet(DM, memory=True, residual=True, **kw)


def test_residual_is_off_by_default_and_old_state_dicts_stay_plain():
    state = DMNet(DM, memory=True).state_dict()
    assert not any(k.startswith(('in_norm', 'out_norm', 'res_alpha')) for k in state)
    m = net_from_state(state)
    assert not m.residual and m.memory_dropout == 0.0


def test_residual_needs_the_core_and_512_units():
    with pytest.raises(ValueError):
        DMNet(DM, memory=False, residual=True)
    with pytest.raises(ValueError):
        DMNet(DM, memory=True, residual=True, hidden=256)


@pytest.mark.parametrize('kind', ['gru', 'lstm'])
def test_residual_step_by_step_equals_the_window_and_life_start_empties_it(kind):
    m = _residual_net(rnn=kind).eval()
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


def test_residual_save_load_and_net_from_state_read_it_back(tmp_path):
    m = _residual_net(aux=True).eval()
    m.memory_dropout = 0.5
    save_model(m, tmp_path / 'r.pt')
    r = load_model(tmp_path / 'r.pt').eval()
    assert r.residual and r.memory_dropout == 0.0 and r.aux_on
    f, v = batch(1, 2)
    assert torch.allclose(m(f, v)[0], r(f, v)[0], atol=1e-6)
    assert net_from_state(m.state_dict(), DM, True).residual
    assert DMChooser(m.state_dict(), True) is not None


def test_memory_dropout_drops_the_core_branch_only_in_training():
    m = _residual_net()
    m.memory_dropout = 1.0
    f, v = batch(2, 3)
    feat = m.encode(f.reshape(6, *f.shape[2:])).view(2, 3, -1)
    _, hid, _ = m.train().features(f, v)
    assert torch.allclose(hid, m.in_norm(feat), atol=1e-6)
    _, hid_eval, _ = m.eval().features(f, v)
    assert not torch.allclose(hid_eval, m.in_norm(feat), atol=1e-4)


def test_loaded_residual_net_never_drops_even_in_train_mode():
    m = net_from_state(_residual_net().state_dict(), DM, True)
    m.load_state_dict(_residual_net().state_dict())
    m.train()
    f, v = batch(1, 3)
    assert torch.equal(m(f, v)[0], m(f, v)[0])


def test_agent_runs_a_residual_net():
    import numpy as np
    m = _residual_net().eval()
    fr = np.random.default_rng(0).integers(0, 255, (4, DM.height, DM.width), dtype=np.uint8)
    vec = np.zeros(VEC_DIM, np.float32)
    a = DMAgent(m)
    for i in range(3):
        assert len(a.act(fr, vec, i == 0)) == 4
    assert a.explain(fr, vec, False)['h'].shape == (512,)
