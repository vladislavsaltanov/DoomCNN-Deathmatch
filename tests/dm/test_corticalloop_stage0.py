"""Stage 0 contract test suite for CorticalLoop (strictly fp32, deterministic runner).

Tests 7 and 8 (and the deterministic-runner contract) execute immediately on Stage 0 primitives.
Tests 1-6 and 9 encode the Stage 1/2 CorticalLoop contracts and skip until `doomagent.dm.corticalloop` exists.
"""
import pytest
import torch
import numpy as np

from doomagent.dm.actions import HEAD_SIZES, VEC_DIM
from doomagent.dm.corticalloop_ops import (
    build_swa_mask,
    compute_loop_closure_targets,
    deterministic_sdpa,
    valid_horizon_mask,
)

M_T = HEAD_SIZES[0] + HEAD_SIZES[1]


def _require_corticalloop():
    return pytest.importorskip(
        'doomagent.dm.corticalloop',
        reason='Stage 0 checkpoint: CorticalLoop model module is scheduled for Stages 1-2',
    )


def _devices():
    devs = ['cpu']
    if torch.cuda.is_available():
        devs.append('cuda')
    return devs


def _synth_batch(B: int, T: int, seed: int = 0, device: str = 'cpu'):
    g = torch.Generator(device='cpu').manual_seed(seed)
    frames = torch.randint(0, 255, (B, T, 1, 240, 320), generator=g, dtype=torch.uint8).to(device)
    vec = torch.rand(B, T, VEC_DIM, generator=g, dtype=torch.float32).to(device)
    prev_a = torch.stack([torch.randint(0, k, (B, T), generator=g) for k in HEAD_SIZES], -1).to(device)
    first = torch.zeros(B, T, dtype=torch.bool, device=device)
    respawn = torch.zeros(B, T, dtype=torch.bool, device=device)
    return frames, vec, prev_a, first, respawn


def test_s0_0_deterministic_runner_flags():
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    assert not torch.backends.cudnn.benchmark


@pytest.mark.parametrize('device', _devices())
def test_s0_1_t1_vs_t32_equivalence(device):
    cl = _require_corticalloop()
    torch.manual_seed(0)
    m = cl.CorticalLoop().to(device).eval()
    f, v, a, first, respawn = _synth_batch(2, 32, seed=1, device=device)
    first[:, 0] = True
    with torch.no_grad():
        out_chunk, st_chunk = m(f, v, prev_actions=a, first=first, respawn=respawn)
        st = None
        outs = []
        for t in range(32):
            o_t, st = m(f[:, t:t + 1], v[:, t:t + 1], st, prev_actions=a[:, t:t + 1],
                        first=first[:, t:t + 1], respawn=respawn[:, t:t + 1])
            outs.append(o_t)
        out_step = torch.cat(outs, dim=1)
    assert float((out_step - out_chunk).abs().max()) < 1e-5
    assert float((st - st_chunk).abs().max()) < 1e-5


def test_s0_2_first_and_respawn_at_step17_in_t32():
    cl = _require_corticalloop()
    torch.manual_seed(0)
    m = cl.CorticalLoop().eval()
    f, v, a, first, respawn = _synth_batch(2, 32, seed=2)
    first[:, 0] = True
    respawn[:, 17] = True
    with torch.no_grad():
        out_resp, st_resp = m(f, v, prev_actions=a, first=first, respawn=respawn)
        first_only = first.clone()
        first_only[:, 17] = True
        out_match, st_match = m(f, v, prev_actions=a, first=first_only, respawn=torch.zeros_like(respawn))
    # Respawn resets L1, SWA pos/ep_id, W_hot, cnt while preserving W_cold across the match.
    assert not torch.allclose(st_resp.w_cold, m.mem.W0_cold.expand_as(st_resp.w_cold), atol=1e-6)
    assert not torch.allclose(st_resp.w_cold, st_match.w_cold, atol=1e-6)
    assert not torch.allclose(out_resp[:, 17:], out_match[:, 17:], atol=1e-6)


def test_s0_3_carry_nonzero_cnt_and_full_kv_cache_15():
    cl = _require_corticalloop()
    torch.manual_seed(0)
    m = cl.CorticalLoop().eval()
    f, v, a, first, respawn = _synth_batch(2, 32, seed=3)
    first[:, 0] = True
    # 21 steps -> cnt = 21 % 8 = 5, and full SWA prefix cache of length 15.
    with torch.no_grad():
        full_out, full_st = m(f, v, prev_actions=a, first=first, respawn=respawn)
        _, st21 = m(f[:, :21], v[:, :21], prev_actions=a[:, :21], first=first[:, :21], respawn=respawn[:, :21])
        tail_out, tail_st = m(f[:, 21:], v[:, 21:], st21, prev_actions=a[:, 21:],
                              first=first[:, 21:], respawn=respawn[:, 21:])
    assert float((tail_out - full_out[:, 21:]).abs().max()) < 1e-5
    assert float((tail_st - full_st).abs().max()) < 1e-5


@pytest.mark.parametrize('device', _devices())
def test_s0_4_t1_b1_vs_t1_b8(device):
    cl = _require_corticalloop()
    torch.manual_seed(0)
    m = cl.CorticalLoop().to(device).eval()
    f1, v1, a1, first1, resp1 = _synth_batch(1, 4, seed=4, device=device)
    f8, v8, a8, first8, resp8 = _synth_batch(8, 4, seed=5, device=device)
    f8[3], v8[3], a8[3] = f1[0], v1[0], a1[0]
    first1[:, 0] = True
    first8[:, 0] = True
    with torch.no_grad():
        st1, st8 = None, None
        for t in range(4):
            o1, st1 = m(f1[:, t:t + 1], v1[:, t:t + 1], st1, prev_actions=a1[:, t:t + 1],
                        first=first1[:, t:t + 1], respawn=resp1[:, t:t + 1])
            o8, st8 = m(f8[:, t:t + 1], v8[:, t:t + 1], st8, prev_actions=a8[:, t:t + 1],
                        first=first8[:, t:t + 1], respawn=resp8[:, t:t + 1])
            assert float((o1[0] - o8[3]).abs().max()) < 1e-5


@pytest.mark.parametrize('device', _devices())
def test_s0_5_rollout_512_stepwise_vs_chunk32(device):
    cl = _require_corticalloop()
    torch.manual_seed(0)
    m = cl.CorticalLoop().to(device).eval()
    f, v, a, first, respawn = _synth_batch(1, 512, seed=6, device=device)
    first[:, 0] = True
    respawn[:, 173] = True
    with torch.no_grad():
        st_s, outs_s = None, []
        for t in range(512):
            o, st_s = m(f[:, t:t + 1], v[:, t:t + 1], st_s, prev_actions=a[:, t:t + 1],
                        first=first[:, t:t + 1], respawn=respawn[:, t:t + 1])
            outs_s.append(o)
        st_c, outs_c = None, []
        for s in range(0, 512, 32):
            o, st_c = m(f[:, s:s + 32], v[:, s:s + 32], st_c, prev_actions=a[:, s:s + 32],
                        first=first[:, s:s + 32], respawn=respawn[:, s:s + 32])
            outs_c.append(o)
    assert float((torch.cat(outs_s, 1) - torch.cat(outs_c, 1)).abs().max()) < 1e-5


def test_s0_6_w_v_hot_frozen_after_load_state_dict(tmp_path):
    cl = _require_corticalloop()
    m1 = cl.CorticalLoop()
    ckpt = tmp_path / 'cl.pt'
    torch.save(m1.state_dict(), ckpt)
    m2 = cl.CorticalLoop()
    m2.load_state_dict(torch.load(ckpt, weights_only=True))
    assert not m2.mem.proj_v_hot.weight.requires_grad


@pytest.mark.parametrize('device', _devices())
def test_s0_7_sdpa_identical_L16_vs_L47(device):
    g = torch.Generator(device='cpu').manual_seed(7)
    B, H, D = 2, 6, 64
    q = torch.randn(B, H, 1, D, generator=g, dtype=torch.float32).to(device)
    k_win = torch.randn(B, H, 16, D, generator=g, dtype=torch.float32).to(device)
    v_win = torch.randn(B, H, 16, D, generator=g, dtype=torch.float32).to(device)

    # L = 16: single query attending to the 16 keys in the window.
    mask16 = torch.ones(B, 1, 16, dtype=torch.bool, device=device)
    out16 = deterministic_sdpa(q, k_win, v_win, mask16)

    # L = 47 (prefix 15 + chunk 32): query i=31 (u=46) sees only j in [31..46] via build_swa_mask.
    k_pad = (torch.randn(B, H, 31, D, generator=g, dtype=torch.float32) * 100.0).to(device)
    v_pad = (torch.randn(B, H, 31, D, generator=g, dtype=torch.float32) * 100.0).to(device)
    k47 = torch.cat([k_pad, k_win], dim=2)
    v47 = torch.cat([v_pad, v_win], dim=2)

    ep_id = torch.ones(B, 47, dtype=torch.long, device=device)
    swa_mask = build_swa_mask(ep_id, window=16, prefix_len=15)  # (B, 32, 47)
    q_chunk = torch.cat([torch.zeros(B, H, 31, D, device=device), q], dim=2)
    out47 = deterministic_sdpa(q_chunk, k47, v47, swa_mask)[:, :, -1:, :]

    diff = float((out16 - out47).abs().max())
    assert diff < 1e-5, f'SDPA L=16 vs L=47 mismatch on {device}: {diff}'


def test_s0_8_episode_respawn_mask_and_loop_closure():
    # Part A: multi-step target validity mask across episode boundaries and respawns.
    ep_id = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    reset = np.zeros(20, dtype=bool)
    reset[0] = True
    reset[5] = True   # respawn inside episode 0
    reset[10] = True  # new episode 1
    reset[16] = True  # respawn inside episode 1

    m_fwd4 = valid_horizon_mask(ep_id, offset=4, reset=reset)
    expected_fwd4 = np.array([
        True, False, False, False, False,   # 0->4 ok; 1..4 cross respawn at 5
        True, False, False, False, False,   # 5->9 ok; 6..9 cross ep change at 10
        True, True, False, False, False, False,  # 10->14, 11->15 ok; 12..15 cross respawn at 16
        False, False, False, False,         # 16..19 out of bounds
    ])
    assert np.array_equal(m_fwd4, expected_fwd4)

    m_bwd4 = valid_horizon_mask(ep_id, offset=-4, reset=reset)
    expected_bwd4 = np.array([
        False, False, False, False, True,   # 4->0 ok
        False, False, False, False, True,   # 9->5 ok; 5..8 cross respawn at 5
        False, False, False, False, True, True,  # 14->10, 15->11 ok
        False, False, False, False,         # 16..19 cross respawn at 16
    ])
    assert np.array_equal(m_bwd4, expected_bwd4)

    # Part B: loop-closure target logic + boundary isolation.
    # Build a 40-step out-and-back trajectory:
    # t=0..15: move away to x=300 (> 256), t=16..30: return near (0, 0) within R=112.
    T = 80
    xy = np.zeros((T, 2), dtype=np.float64)
    for t in range(1, 12):
        xy[t, 0] = t * 30.0  # peaks at 330 > 256 at t=11
    for t in range(12, 24):
        xy[t, 0] = max(0.0, 330.0 - (t - 11) * 30.0)  # back to 0 at t=22
    # Segment 2 (t=24..49): respawn at t=24 after being at (0,0), short local wiggle < 256 -> must be 0.
    reset_lc = np.zeros(T, dtype=bool)
    reset_lc[0] = True
    reset_lc[24] = True
    xy[24:45, 0] = np.linspace(0.0, 150.0, 21)
    xy[45:50, 0] = 10.0  # close to t=24, but excursion <= 150 < 256 -> False
    # Segment 3 (t=50..79): episode change at t=50, repeat large excursion > 256 then return at t=75 -> True at 75.
    ep_lc = np.zeros(T, dtype=np.int64)
    ep_lc[50:] = 1
    xy[50:62, 0] = np.linspace(0.0, 320.0, 12)
    xy[62:76, 0] = np.linspace(320.0, 10.0, 14)

    lbl, has_hist = compute_loop_closure_targets(xy, ep_lc, reset=reset_lc, radius=112.0, min_excursion=256.0)
    assert lbl[22] and lbl[23]
    assert not lbl[:16].any()
    assert not has_hist[24:40].any()  # 16-step warmup after respawn at t=24
    assert not lbl[24:50].any()       # insufficient excursion and respawn isolation from segment 1
    assert not has_hist[50:66].any()  # 16-step warmup after episode change at t=50
    assert not lbl[50:72].any()
    assert lbl[75]


def test_s0_9_invariant3_fire_and_weapon_bitwise_unchanged_by_p_pre():
    cl = _require_corticalloop()
    torch.manual_seed(0)
    m = cl.CorticalLoop().eval()
    f, v, a, first, respawn = _synth_batch(2, 8, seed=9)
    first[:, 0] = True
    with torch.no_grad():
        out_base = m.forward_logits(f, v, prev_actions=a, first=first, respawn=respawn)
        out_zero_plan = m.forward_logits(f, v, prev_actions=a, first=first, respawn=respawn, zero_plan=True)
    # Bitwise identical fire and weapon logits regardless of System 2 p_pre.
    assert torch.equal(out_base[..., M_T:], out_zero_plan[..., M_T:])
