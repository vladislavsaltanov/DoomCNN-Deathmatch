import pytest
import torch

from dmfiles import make_match
from doomagent.dm.model import load_model
from doomagent.dm.rnn import make_rnn, rnn_from_state
from doomagent.dm.train import train


def test_mingru_gate_bias_starts_slow():
    torch.manual_seed(0)
    b = make_rnn('mingru', 8, 512).wz.bias
    keep = 1 - torch.sigmoid(b)
    assert b.min() >= -5 and b.max() <= -1 and keep.min() > 0.72 and keep.max() < 0.994


def test_mingru_is_its_recurrence():
    torch.manual_seed(0)
    m = make_rnn('mingru', 5, 7).eval()
    x = torch.randn(3, 9, 5)
    z, cand = torch.sigmoid(m.wz(x)), m.wh(x)
    h, ref = torch.zeros(3, 7), []
    for t in range(9):
        h = (1 - z[:, t]) * h + z[:, t] * cand[:, t]
        ref.append(h)
    out, s = m(x)
    assert torch.allclose(out, torch.stack(ref, 1), atol=1e-6) and torch.allclose(s[0], h, atol=1e-6)


def test_mingru_state_is_a_convex_mix_so_its_scale_ignores_the_length():
    torch.manual_seed(0)
    m = make_rnn('mingru', 8, 16).eval()
    x = torch.randn(2, 1050, 8) * 3
    out, s = m(x)
    bound = m.wh(x).abs().amax(1, keepdim=True)
    assert torch.isfinite(out).all() and (out.abs() <= bound + 1e-5).all()


def test_rg_lru_is_its_recurrence():
    torch.manual_seed(0)
    m = make_rnn('rg_lru', 5, 7).eval()
    x = torch.randn(3, 9, 5)
    r, i = torch.sigmoid(m.wr(x)), torch.sigmoid(m.wi(x))
    a_t = torch.sigmoid(m.lam) ** (8.0 * r)
    u = torch.sqrt(1 - a_t ** 2) * i * m.wx(x)
    h, ref = torch.zeros(3, 7), []
    for t in range(9):
        h = a_t[:, t] * h + u[:, t]
        ref.append(h)
    out, s = m(x)
    assert torch.allclose(out, torch.nn.functional.silu(torch.stack(ref, 1)), atol=1e-5)
    assert torch.allclose(s[0], h, atol=1e-5)


def test_rg_lru_starts_with_the_time_constants_of_the_linear_core_and_stays_finite():
    torch.manual_seed(0)
    lam = make_rnn('rg_lru', 8, 512).lam
    tau = -1 / torch.log(torch.sigmoid(lam))
    assert 0.8 < tau.min() < 3 and 120 < tau.max() < 210
    out, s = make_rnn('rg_lru', 8, 64).eval()(torch.randn(2, 1050, 8) * 4)
    assert torch.isfinite(out).all() and s.abs().max() < 100


def test_rg_lru_gate_can_freeze_the_memory():
    m = make_rnn('rg_lru', 4, 6).eval()
    with torch.no_grad():
        m.wr.weight.zero_()
        m.wr.bias.fill_(-30.0)  # r -> 0: a_t -> 1
        m.wi.weight.zero_()
        m.wi.bias.fill_(-30.0)  # i -> 0: nothing is written
    s0 = torch.randn(1, 2, 6)
    _, s = m(torch.randn(2, 40, 4), s0)
    assert torch.allclose(s, s0, atol=1e-4)


def test_the_two_kinds_are_told_apart_from_linear_by_their_weights():
    for kind in ('mingru', 'rg_lru', 'linear'):
        state = {'gru.' + k: v for k, v in make_rnn(kind, 40, 24).state_dict().items()}
        assert rnn_from_state(state) == (kind, 24)


@pytest.mark.parametrize('kind', ['mingru', 'rg_lru'])
def test_train_with_the_new_core_on_the_g4a_flags_and_the_next_round_keeps_it(kind, tmp_path):
    for s in range(3):
        make_match(tmp_path / 'd', s, T=70, first_at=(0, 30), aux=True, spatial=True)
    d, out = str(tmp_path / 'd'), str(tmp_path / 'c.pt')
    train('m1', [d], out, epochs=1, val=[], workers=0, batch_steps=64, aux_w=1.0, spatial_w=1.0, rnn=kind,
          rnn_residual=True, memory_dropout=0.15, no_map_pose=True, aug_shift=4)
    m = load_model(out)
    assert (m.rnn_kind, m.hidden, m.residual) == (kind, 512, True)
    out2 = str(tmp_path / 'c2.pt')
    train('m1', [d], out2, epochs=1, val=[], workers=0, batch_steps=64, aux_w=1.0, spatial_w=1.0, init=out,
          aug_shift=4)
    assert load_model(out2).rnn_kind == kind
