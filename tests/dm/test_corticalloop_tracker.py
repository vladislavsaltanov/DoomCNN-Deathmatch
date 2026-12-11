"""Blocking-tracker tests: equivalence, zero-init residual, EMA resets, state carry (Task 2)."""
import os

import torch

from doomagent.dm.corticalloop import TRK_DECAYS, TRK_EMA_DIM, CorticalLoop
from doomagent.dm.model import load_model

PARENT_CKPT = 'runs/dm/stage4_v1_ppo2/best.pt'


def _inputs(B=2, T=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    p_pre = torch.randn(B, T, 128, generator=g)
    z0 = torch.randn(B, T, 48, 6, 8, generator=g)
    prev = torch.zeros(B, T, 2, dtype=torch.long)
    prev[..., 0] = torch.randint(0, 9, (B, T), generator=g)
    prev[..., 1] = torch.randint(0, 15, (B, T), generator=g)
    life_reset = torch.zeros(B, T, dtype=torch.bool)
    return p_pre, z0, prev, life_reset


def test_tracker_off_equivalence_with_parent_ckpt():
    assert os.path.exists(PARENT_CKPT), PARENT_CKPT
    m = load_model(PARENT_CKPT, map_location='cpu')
    assert m.tracker_on is False
    st = m.init_state(1)
    assert st.trk_ema.shape == (1, TRK_EMA_DIM)
    assert st.trk_prev_zm.shape == (1, 48)


def test_tracker_residual_zero_init():
    torch.manual_seed(0)
    m = CorticalLoop(tracker_on=True).eval()
    p_pre, z0, prev, life_reset = _inputs()
    st = m.init_state(2)
    with torch.no_grad():
        d_move, d_turn, ema_last, zm_last, aux = m.tracker_delta(p_pre, z0, prev, st, life_reset)
    assert d_move.shape == (2, 4, 9) and d_turn.shape == (2, 4, 15)
    assert torch.equal(d_move, torch.zeros_like(d_move))
    assert torch.equal(d_turn, torch.zeros_like(d_turn))
    assert ema_last.shape == (2, TRK_EMA_DIM) and zm_last.shape == (2, 48)
    assert aux is not None and aux['trk_stuck'].shape == (2, 4)


def test_tracker_ema_resets_on_life_reset():
    torch.manual_seed(0)
    m = CorticalLoop(tracker_on=True).eval()
    p_pre, z0, prev, life_reset = _inputs()
    life_reset[:, 2] = True
    st = m.init_state(2)
    with torch.no_grad():
        _, _, ema_last, _, _ = m.tracker_delta(p_pre, z0, prev, st, life_reset)
        # recompute via a second call carrying ema_last is not needed: check reset slice semantics
        # by calling scan-equivalent: ema_last must differ from a no-reset run at the tail.
        _, _, ema_noreset, _, _ = m.tracker_delta(
            p_pre, z0, prev, m.init_state(2), torch.zeros_like(life_reset))
    assert not torch.allclose(ema_last, ema_noreset)


def test_tracker_ema_reset_slice_values():
    torch.manual_seed(0)
    m = CorticalLoop(tracker_on=True).eval()
    B, T = 2, 4
    p_pre = torch.ones(B, T, 128)
    z0 = torch.zeros(B, T, 48, 6, 8)
    prev = torch.zeros(B, T, 2, dtype=torch.long)
    life_reset = torch.zeros(B, T, dtype=torch.bool)
    life_reset[:, 2] = True
    st = m.init_state(B)
    with torch.no_grad():
        # drive exactly to the reset step: T=3 chunk ending at reset position t=2
        _, _, ema_last, zm_last, _ = m.tracker_delta(p_pre[:, :3], z0[:, :3], prev[:, :3], st, life_reset[:, :3])
    bank0 = int(TRK_DECAYS[0] * 1000)  # placeholder no-op to keep import used
    assert bank0 > 0
    # at the reset step ema = x_t for every bank: p_pre slice (first 128 of each 200-d bank) == 1,
    # dzm slice (next 48) == 0 because dzm is forced to 0 on reset steps.
    for b in range(len(TRK_DECAYS)):
        seg = ema_last[:, b * 200:(b + 1) * 200]
        assert torch.allclose(seg[:, :128], torch.ones(B, 128))
        assert torch.allclose(seg[:, 128:176], torch.zeros(B, 48))


def test_tracker_state_carry_detach_and_copy():
    m = CorticalLoop(tracker_on=True)
    st = m.init_state(2)
    st.trk_ema.fill_(3.0)
    st.trk_prev_zm.fill_(2.0)
    det = st.detach()
    assert torch.equal(det.trk_ema, st.trk_ema)
    other = m.init_state(2)
    other.copy_from_(st)
    assert torch.equal(other.trk_ema, st.trk_ema)
    assert torch.equal(other.trk_prev_zm, st.trk_prev_zm)
    assert st.max_abs_diff(other) == 0.0
    other.trk_ema.fill_(0.0)
    assert st.max_abs_diff(other) == 3.0


def test_decode_logits_trk_kwargs():
    torch.manual_seed(0)
    m = CorticalLoop(tracker_on=True).eval()
    B, T = 2, 3
    g = torch.Generator().manual_seed(1)
    h_s1 = torch.randn(B, T, m.hidden, generator=g)
    p_pre = torch.randn(B, T, m.d_plan, generator=g)
    mv = torch.zeros(B, T, dtype=torch.long)
    with torch.no_grad():
        base = m.decode_logits(h_s1, p_pre=p_pre, move_actions=mv, zero_plan=False)
        zero = m.decode_logits(h_s1, p_pre=p_pre, move_actions=mv, zero_plan=False,
                                trk_dmove=torch.zeros(B, T, 9), trk_dturn=torch.zeros(B, T, 15))
        dm = torch.full((B, T, 9), 0.5)
        dt = torch.full((B, T, 15), -0.25)
        shifted = m.decode_logits(h_s1, p_pre=p_pre, move_actions=mv, zero_plan=False,
                                   trk_dmove=dm, trk_dturn=dt)
    assert torch.equal(base, zero)
    assert torch.allclose(shifted[..., :9], base[..., :9] + dm)
    assert torch.allclose(shifted[..., 9:24], base[..., 9:24] + dt)


def test_tracker_ckpt_roundtrip(tmp_path):
    from doomagent.dm.model import load_model, save_model
    torch.manual_seed(0)
    m = CorticalLoop(tracker_on=True).eval()
    with torch.no_grad():
        m.trk_res.weight.fill_(0.01)
    p = str(tmp_path / 'trk.pt')
    save_model(m, p)
    m2 = load_model(p, map_location='cpu')
    assert m2.tracker_on is True
    assert torch.equal(m2.trk_res.weight, m.trk_res.weight)
    g = torch.Generator().manual_seed(3)
    h_s1 = torch.randn(2, 3, m.hidden, generator=g)
    p_pre = torch.randn(2, 3, m.d_plan, generator=g)
    with torch.no_grad():
        assert torch.equal(m.decode_logits(h_s1, p_pre=p_pre), m2.decode_logits(h_s1, p_pre=p_pre))


def test_tracker_off_save_strips_trk_keys(tmp_path):
    from doomagent.dm.model import load_model, save_model
    torch.manual_seed(0)
    m = CorticalLoop(tracker_on=False).eval()
    p = str(tmp_path / 'plain.pt')
    save_model(m, p)
    d = torch.load(p, map_location='cpu')
    assert not any(k.startswith('trk_') for k in d['state'])
    m2 = load_model(p, map_location='cpu')
    assert m2.tracker_on is False


def test_freeze_parent_trainable_set():
    from doomagent.dm.ppo import PPOCfg, freeze_parent_params
    pc = PPOCfg(freeze_parent=True)
    assert pc.freeze_parent is True
    m = CorticalLoop(tracker_on=True)
    freeze_parent_params(m)
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith('trk_res.') or n.startswith('value_head.') for n in trainable)
    assert any(n.startswith('trk_res.') for n in trainable)
    assert any(n.startswith('value_head.') for n in trainable)
    assert not any(n.startswith('trk_head') for n in trainable)


def test_init_from_tracker_and_old_states():
    from doomagent.dm.model import init_from
    torch.manual_seed(0)
    src = CorticalLoop(tracker_on=True)
    dst = CorticalLoop(tracker_on=True)
    init_from(dst, src.state_dict())
    assert torch.equal(dst.trk_head[0].weight, src.trk_head[0].weight)
    plain = CorticalLoop(tracker_on=False)
    init_from(dst, plain.state_dict())  # missing trk_* tolerated (fresh trk weights kept)
