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


def test_the_two_kinds_are_told_apart_from_linear_by_their_weights():
    for kind in ('mingru', 'linear'):
        state = {'gru.' + k: v for k, v in make_rnn(kind, 40, 24).state_dict().items()}
        assert rnn_from_state(state) == (kind, 24)


@pytest.mark.parametrize('kind', ['mingru'])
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
