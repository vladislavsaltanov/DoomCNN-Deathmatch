
import pytest
import torch

from doomagent.dm.rnn import KINDS, make_rnn, rnn_from_state


@pytest.mark.parametrize('kind', KINDS)
def test_shapes_and_state_size(kind):
    m = make_rnn(kind, 20, 16)
    out, s = m(torch.randn(3, 5, 20))
    assert out.shape == (3, 5, 16) and s.shape == (1, 3, m.state_size)
    assert m.state_size == (32 if kind == 'lstm' else 16)


@pytest.mark.parametrize('kind', KINDS)
def test_window_split_carries_the_state(kind):
    torch.manual_seed(0)
    m = make_rnn(kind, 8, 12).eval()
    x = torch.randn(2, 6, 8)
    whole, s_whole = m(x)
    a, s = m(x[:, :2])
    b, s2 = m(x[:, 2:], s)
    assert torch.allclose(torch.cat([a, b], 1), whole, atol=1e-5) and torch.allclose(s2, s_whole, atol=1e-5)


@pytest.mark.parametrize('kind', KINDS)
def test_zero_state_equals_none(kind):
    m = make_rnn(kind, 8, 12).eval()
    x = torch.randn(2, 4, 8)
    out, _ = m(x)
    out0, _ = m(x, torch.zeros(1, 2, m.state_size))
    assert torch.allclose(out, out0, atol=1e-6)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('hidden', [256, 512])
def test_kind_and_hidden_are_read_back_from_the_weights(kind, hidden):
    m = make_rnn(kind, 40, hidden)
    state = {'gru.' + k: v for k, v in m.state_dict().items()}
    assert rnn_from_state(state) == (kind, hidden)


def test_gru_keeps_the_old_checkpoint_keys():
    assert {'weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0'} == set(make_rnn('gru', 5, 7).state_dict())


def test_linear_decay_is_inside_the_unit_interval_and_spans_time_scales():
    a = torch.sigmoid(make_rnn('linear', 5, 512).lam)
    assert (a > 0).all() and (a < 1).all() and a.min() < 0.6 and a.max() > 0.98


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        make_rnn('mamba', 4, 4)
