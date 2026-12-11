"""Aim-turn residual tests: off-equivalence, zero-init effect, checkpoint roundtrip."""
import os

import torch

from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.model import load_model, save_model

PARENT_CKPT = 'runs/dm/stage4_v1_ppo2/best.pt'


def _h_p(B=2, T=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = CorticalLoop(tracker_on=False, aim_on=False)
    h = torch.randn(B, T, m.hidden, generator=g)
    p = torch.randn(B, T, m.d_plan, generator=g)
    return m, h, p


def test_aim_off_equivalence_with_parent_ckpt():
    assert os.path.exists(PARENT_CKPT), PARENT_CKPT
    m = load_model(PARENT_CKPT, map_location='cpu')
    assert m.aim_on is False


def test_aim_zero_init_identical_logits():
    m, h, p = _h_p()
    m.eval()
    with torch.no_grad():
        off = m.decode_logits(h, p_pre=p, zero_plan=False)
        m.aim_on = True
        on_zero = m.decode_logits(h, p_pre=p, zero_plan=False)
    assert torch.equal(off, on_zero)


def test_aim_residual_turn_only_effect():
    m, h, p = _h_p()
    m.eval()
    with torch.no_grad():
        m.aim_res.weight.fill_(0.1)
        base = m.decode_logits(h, p_pre=p, zero_plan=False)
        m.aim_on = True
        shifted = m.decode_logits(h, p_pre=p, zero_plan=False)
        expect = m.aim_res(p)
    assert torch.allclose(shifted[:, :, 9:24], base[:, :, 9:24] + expect)
    assert torch.equal(shifted[:, :, :9], base[:, :, :9])
    assert torch.equal(shifted[:, :, 24:], base[:, :, 24:])


def test_aim_ckpt_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = CorticalLoop(aim_on=True).eval()
    with torch.no_grad():
        m.aim_res.weight.fill_(0.05)
    path = str(tmp_path / 'aim.pt')
    save_model(m, path)
    m2 = load_model(path, map_location='cpu')
    assert m2.aim_on is True
    assert torch.equal(m2.aim_res.weight, m.aim_res.weight)


def test_aim_off_save_strips_keys(tmp_path):
    m = CorticalLoop(aim_on=False).eval()
    path = str(tmp_path / 'plain.pt')
    save_model(m, path)
    d = torch.load(path, map_location='cpu')
    assert not any(k.startswith('aim_res.') for k in d['state'])
    assert load_model(path, map_location='cpu').aim_on is False
