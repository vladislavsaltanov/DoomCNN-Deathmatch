"""Stage 0 + Stage 1 contract test suite for CorticalLoop (strictly fp32, deterministic runner).

System 1 tests (0, 1, 2-S1, 3-S1, 4, 5, 7, 8, move->turn & W_O=0) run against `CorticalLoop`.
System 2 contracts (6: frozen W_v_hot, 2/9 full W_cold & p_pre) skip cleanly until `model.mem` lands in Stage 2.
"""
import numpy as np
import pytest
import torch

from doomagent.dm.actions import HEAD_SIZES, VEC_DIM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.corticalloop_ops import (
    build_swa_mask,
    compute_loop_closure_targets,
    deterministic_sdpa,
    valid_horizon_mask,
)
from doomagent.dm.model import load_model, save_model

M_T = HEAD_SIZES[0] + HEAD_SIZES[1]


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


def _require_system2(model):
    if not hasattr(model, 'mem'):
        pytest.skip('System 2 (W_hot/W_cold/loop) is scheduled for Stage 2')


def test_s0_0_deterministic_runner_flags():
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    assert not torch.backends.cudnn.benchmark


@pytest.mark.parametrize('device', _devices())
def test_s0_1_t1_vs_t32_equivalence(device):
    torch.manual_seed(0)
    m = CorticalLoop().to(device).eval()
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
    assert st.max_abs_diff(st_chunk) < 1e-5


def test_s0_2_first_and_respawn_at_step17_in_t32():
    torch.manual_seed(0)
    m = CorticalLoop().eval()
    f, v, a, first, respawn = _synth_batch(2, 32, seed=2)
    first[:, 0] = True
    respawn[:, 17] = True
    with torch.no_grad():
        out_resp, st_resp = m(f, v, prev_actions=a, first=first, respawn=respawn)
        # Starting fresh from step 17 onward must match steps 17..31 after respawn at 17 for System 1.
        first_tail = torch.zeros(2, 15, dtype=torch.bool)
        first_tail[:, 0] = True
        out_fresh_tail, st_fresh_tail = m(
            f[:, 17:], v[:, 17:], prev_actions=a[:, 17:], first=first_tail, respawn=torch.zeros_like(first_tail)
        )
    assert float((out_resp[:, 17:] - out_fresh_tail).abs().max()) < 1e-5
    assert float((st_resp.l1_cache - st_fresh_tail.l1_cache).abs().max()) < 1e-5
    assert torch.equal(st_resp.l1_valid, st_fresh_tail.l1_valid)
    assert float((st_resp.k_cache - st_fresh_tail.k_cache).abs().max()) < 1e-5
    assert float((st_resp.v_cache - st_fresh_tail.v_cache).abs().max()) < 1e-5
    assert torch.all(st_resp.step_counter == 15)
    assert torch.all(st_resp.ep_id_cache == 1)
    assert torch.all(st_resp.ep_counter == 1)

    # Also verify respawn at step 20 leaves old ep_id=0 in prefix cache without leaking into outputs 20..31.
    resp20 = torch.zeros_like(respawn)
    resp20[:, 20] = True
    with torch.no_grad():
        out_r20, st_r20 = m(f, v, prev_actions=a, first=first, respawn=resp20)
        f20 = torch.zeros(2, 12, dtype=torch.bool)
        f20[:, 0] = True
        out_f20, _ = m(f[:, 20:], v[:, 20:], prev_actions=a[:, 20:], first=f20, respawn=torch.zeros_like(f20))
    assert float((out_r20[:, 20:] - out_f20).abs().max()) < 1e-5
    assert torch.equal(st_r20.ep_id_cache[:, :3], torch.zeros(2, 3, dtype=torch.long))
    assert torch.equal(st_r20.ep_id_cache[:, 3:], torch.ones(2, 12, dtype=torch.long))

    # Stage 2: respawn at step 17 preserves W_cold from steps 1..16, while first=1 at step 17 resets W_cold.
    first_only = first.clone()
    first_only[:, 17] = True
    with torch.no_grad():
        _, st_match = m(f, v, prev_actions=a, first=first_only, respawn=torch.zeros_like(respawn))
    assert not torch.allclose(st_resp.w_cold, m.mem.W0_cold.expand_as(st_resp.w_cold), atol=1e-6)
    assert not torch.allclose(st_resp.w_cold, st_match.w_cold, atol=1e-6)
    assert torch.all(st_resp.cnt == (31 - 17) % 8)
    assert torch.allclose(st_resp.w_hot, st_match.w_hot, atol=1e-6)

    if hasattr(m, 'mem'):
        first_only = first.clone()
        first_only[:, 17] = True
        _, st_match = m(f, v, prev_actions=a, first=first_only, respawn=torch.zeros_like(respawn))
        assert not torch.allclose(st_resp.w_cold, m.mem.W0_cold.expand_as(st_resp.w_cold), atol=1e-6)
        assert not torch.allclose(st_resp.w_cold, st_match.w_cold, atol=1e-6)


def test_s0_3_carry_nonzero_cnt_and_full_kv_cache_15():
    torch.manual_seed(0)
    m = CorticalLoop().eval()
    f, v, a, first, respawn = _synth_batch(2, 32, seed=3)
    first[:, 0] = True
    # 22 steps: step 0 resets, 21 valid updates -> cnt = 21 % 8 = 5 and full SWA prefix cache of length 15.
    with torch.no_grad():
        full_out, full_st = m(f, v, prev_actions=a, first=first, respawn=respawn)
        _, st22 = m(f[:, :22], v[:, :22], prev_actions=a[:, :22], first=first[:, :22], respawn=respawn[:, :22])
        tail_out, tail_st = m(
            f[:, 22:], v[:, 22:], st22, prev_actions=a[:, 22:],
            first=first[:, 22:], respawn=respawn[:, 22:],
        )
    assert torch.all(st22.cnt == 5)
    assert torch.all(st22.step_counter == 22)
    assert torch.all((st22.ep_id_cache >= 0))
    assert float((tail_out - full_out[:, 22:]).abs().max()) < 1e-5
    assert tail_st.max_abs_diff(full_st) < 1e-5


@pytest.mark.parametrize('device', _devices())
def test_s0_4_t1_b1_vs_t1_b8(device):
    torch.manual_seed(0)
    m = CorticalLoop().to(device).eval()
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
    torch.manual_seed(0)
    m = CorticalLoop().to(device).eval()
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
    assert st_s.max_abs_diff(st_c) < 1e-5


def test_s0_6_w_v_hot_frozen_after_load_state_dict(tmp_path):
    m1 = CorticalLoop()
    _require_system2(m1)
    ckpt = tmp_path / 'cl.pt'
    torch.save(m1.state_dict(), ckpt)
    m2 = CorticalLoop()
    m2.load_state_dict(torch.load(ckpt, weights_only=True))
    assert not m2.mem.proj_v_hot.weight.requires_grad


@pytest.mark.parametrize('device', _devices())
def test_s0_7_sdpa_identical_L16_vs_L47(device):
    g = torch.Generator(device='cpu').manual_seed(7)
    B, H, D = 2, 6, 64
    q = torch.randn(B, H, 1, D, generator=g, dtype=torch.float32).to(device)
    k_win = torch.randn(B, H, 16, D, generator=g, dtype=torch.float32).to(device)
    v_win = torch.randn(B, H, 16, D, generator=g, dtype=torch.float32).to(device)

    mask16 = torch.ones(B, 1, 16, dtype=torch.bool, device=device)
    out16 = deterministic_sdpa(q, k_win, v_win, mask16)

    k_pad = (torch.randn(B, H, 31, D, generator=g, dtype=torch.float32) * 100.0).to(device)
    v_pad = (torch.randn(B, H, 31, D, generator=g, dtype=torch.float32) * 100.0).to(device)
    k47 = torch.cat([k_pad, k_win], dim=2)
    v47 = torch.cat([v_pad, v_win], dim=2)

    ep_id = torch.ones(B, 47, dtype=torch.long, device=device)
    swa_mask = build_swa_mask(ep_id, window=16, prefix_len=15)
    q_chunk = torch.cat([torch.zeros(B, H, 31, D, device=device), q], dim=2)
    out47 = deterministic_sdpa(q_chunk, k47, v47, swa_mask)[:, :, -1:, :]

    diff = float((out16 - out47).abs().max())
    assert diff < 1e-5, f'SDPA L=16 vs L=47 mismatch on {device}: {diff}'


def test_s0_8_episode_respawn_mask_and_loop_closure():
    ep_id = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    reset = np.zeros(20, dtype=bool)
    reset[0] = True
    reset[5] = True
    reset[10] = True
    reset[16] = True

    m_fwd4 = valid_horizon_mask(ep_id, offset=4, reset=reset)
    expected_fwd4 = np.array([
        True, False, False, False, False,
        True, False, False, False, False,
        True, True, False, False, False, False,
        False, False, False, False,
    ])
    assert np.array_equal(m_fwd4, expected_fwd4)

    m_bwd4 = valid_horizon_mask(ep_id, offset=-4, reset=reset)
    expected_bwd4 = np.array([
        False, False, False, False, True,
        False, False, False, False, True,
        False, False, False, False, True, True,
        False, False, False, False,
    ])
    assert np.array_equal(m_bwd4, expected_bwd4)

    T = 80
    xy = np.zeros((T, 2), dtype=np.float64)
    for t in range(1, 12):
        xy[t, 0] = t * 30.0
    for t in range(12, 24):
        xy[t, 0] = max(0.0, 330.0 - (t - 11) * 30.0)
    reset_lc = np.zeros(T, dtype=bool)
    reset_lc[0] = True
    reset_lc[24] = True
    xy[24:45, 0] = np.linspace(0.0, 150.0, 21)
    xy[45:50, 0] = 10.0
    ep_lc = np.zeros(T, dtype=np.int64)
    ep_lc[50:] = 1
    xy[50:62, 0] = np.linspace(0.0, 320.0, 12)
    xy[62:76, 0] = np.linspace(320.0, 10.0, 14)

    lbl, has_hist = compute_loop_closure_targets(xy, ep_lc, reset=reset_lc, radius=112.0, min_excursion=256.0)
    assert lbl[22] and lbl[23]
    assert not lbl[:16].any()
    assert not has_hist[24:40].any()
    assert not lbl[24:50].any()
    assert not has_hist[50:66].any()
    assert not lbl[50:72].any()
    assert lbl[75]


def test_s0_9_invariant3_fire_and_weapon_bitwise_unchanged():
    torch.manual_seed(0)
    m = CorticalLoop().eval()
    with torch.no_grad():
        m.w_nav.weight.normal_(0.5)
    f, v, a, first, respawn = _synth_batch(2, 8, seed=9)
    first[:, 0] = True
    with torch.no_grad():
        # Fire & weapon must stay bitwise invariant to move_actions conditioning and non-zero p_pre.
        out_m0 = m.forward_logits(f, v, prev_actions=a, first=first, respawn=respawn,
                                  move_actions=torch.zeros(2, 8, dtype=torch.long), zero_plan=False)
        out_m5 = m.forward_logits(f, v, prev_actions=a, first=first, respawn=respawn,
                                  move_actions=torch.full((2, 8), 5, dtype=torch.long), zero_plan=False)
        assert torch.equal(out_m0[..., M_T:], out_m5[..., M_T:])
        assert not torch.equal(out_m0[..., HEAD_SIZES[0]:M_T], out_m5[..., HEAD_SIZES[0]:M_T])

        out_base = m.forward_logits(f, v, prev_actions=a, first=first, respawn=respawn, zero_plan=False)
        out_zero = m.forward_logits(f, v, prev_actions=a, first=first, respawn=respawn, zero_plan=True)
    assert not torch.equal(out_base[..., :M_T], out_zero[..., :M_T])
    assert torch.equal(out_base[..., M_T:], out_zero[..., M_T:])


def test_s1_zero_w_o_identity_and_full_grad_and_save_load(tmp_path):
    torch.manual_seed(0)
    m = CorticalLoop(aux=True, aux_chunk=True).train()
    assert torch.count_nonzero(m.swa.w_o.weight) == 0
    f, v, a, first, respawn = _synth_batch(2, 8, seed=10)
    first[:, 0] = True
    logits, st, aux = m.forward_aux(
        f, v, prev_actions=a, first=first, respawn=respawn, move_actions=a[..., 0], collect_diag=True
    )
    assert m.last_diag['swa_o_ratio'] == 0.0
    assert 'aux_chunk' in aux and aux['aux_chunk'].shape == (2, 8, 4 * (HEAD_SIZES[0] + HEAD_SIZES[1]))
    m.zero_grad(set_to_none=True)
    logits.sum().backward()
    assert float(m.swa.w_o.weight.grad.abs().sum()) > 0.0

    p = tmp_path / 'cl_s1.pt'
    save_model(m.eval(), str(p))
    m2 = load_model(str(p)).eval()
    with torch.no_grad():
        l1, _ = m(f, v, prev_actions=a, first=first, respawn=respawn)
        l2, _ = m2(f, v, prev_actions=a, first=first, respawn=respawn)
    assert torch.equal(l1, l2)


def test_s2_loop_depth_stability_k1_to_k8_and_slot_mass():
    torch.manual_seed(0)
    m = CorticalLoop().eval()
    assert torch.count_nonzero(m.value_head.weight[:, m.hidden:]) == 0
    assert torch.count_nonzero(m.w_nav.weight) == 0
    f, v, a, first, respawn = _synth_batch(2, 16, seed=11)
    first[:, 0] = True
    with torch.no_grad():
        for k in range(1, 9):
            logits, st, aux = m.forward_aux(
                f, v, prev_actions=a, first=first, respawn=respawn, num_loops=k, collect_diag=True
            )
            assert torch.isfinite(logits).all()
            x_norms = m.last_xray['x_norms']
            z_norms = m.last_xray['z_norms']
            assert len(x_norms) == k and len(z_norms) == k
            assert max(x_norms) < 20.0 and max(z_norms) < 250.0
            assert z_norms[-1] / max(z_norms[0], 1e-6) <= k + 1.0
            assert m.last_diag['slot_mass_min'] > (1.0 / 16.0)


def test_s2_gradient_isolation_and_value_head_zero_init():
    from doomagent.dm.fastloop_v6 import plan_vicreg_loss
    torch.manual_seed(0)
    m = CorticalLoop(aux=True, aux_chunk=True).train()
    f, v, a, first, respawn = _synth_batch(2, 8, seed=12)
    first[:, 0] = True
    logits, st, aux = m.forward_aux(f, v, prev_actions=a, first=first, respawn=respawn, move_actions=a[..., 0])
    lv, ldc = plan_vicreg_loss(aux['p_pre'].reshape(-1, m.d_plan))
    loss = m.last_ttt_loss + lv + ldc
    m.zero_grad(set_to_none=True)
    loss.backward()
    for mod in (m.backbone, m.l1, m.swa, m.head_move, m.head_turn, m.head_fire, m.head_weapon):
        assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in mod.parameters())
    assert float(m.mem.W0_hot.grad.abs().sum()) > 0.0
    assert float(m.mem.W0_cold.grad.abs().sum()) > 0.0
    assert float(m.loop.w_init.weight.grad.abs().sum()) > 0.0


def test_s2_xray_probe_ablations_and_stage1_compat(tmp_path):
    from doomagent.dm import xray
    torch.manual_seed(0)
    m = CorticalLoop(aux=True, aux_chunk=True).eval()
    p = xray.Probe(m)
    f, v, a, first, respawn = _synth_batch(1, 8, seed=13)
    first[:, 0] = True
    p.begin(0, 8)
    with torch.no_grad():
        logits, h, _ = m.forward_aux(f, v, prev_actions=a, first=first, respawn=respawn)
    p.capture_plan(m)
    arrays, scalars = xray.live_snapshot(m, p, h)
    p.end()
    assert not m.collect_diag
    assert arrays['swa_attn'].shape == (6, 16)
    assert arrays['s_map'].shape == (8, 6, 8)
    assert arrays['attention_overlay'].shape == (6, 8)
    assert 'erank' in scalars and 'decision_flip_rate' in scalars and 'attn_entropy' in scalars

    # Verify ablations run cleanly and affect output when w_nav is active.
    with torch.no_grad():
        m.w_nav.weight.normal_(0.2)
        base, _ = m(f, v, prev_actions=a, first=first, respawn=respawn)
        for flag in ('freeze_topdown', 'shuffle_slots', 'recall_once', 'zero_aimstrip'):
            setattr(m, flag, True)
            out_ab, _ = m(f, v, prev_actions=a, first=first, respawn=respawn)
            assert torch.isfinite(out_ab).all()
            setattr(m, flag, False)
        m.plan_noise_std = 0.5
        out_n, _ = m(f, v, prev_actions=a, first=first, respawn=respawn)
        assert not torch.equal(base[..., :M_T], out_n[..., :M_T])
        m.plan_noise_std = 0.0

    # Stage 1 checkpoint compatibility (if bc_s1.pt exists, verify clean load into Stage 2).
    import os
    s1_ckpt = 'runs/dm/corticalloop_s1/bc_s1.pt'
    if os.path.exists(s1_ckpt):
        m_s1 = load_model(s1_ckpt).eval()
        assert m_s1.zero_plan and m_s1.arch_version == 2


def test_s1_bc_weights_filter_and_fut_chunk_hflip(tmp_path):
    from doomagent.dm.actions import MOVE_MIRROR, TURN_MIRROR
    from doomagent.dm.corticalloop_ops import (
        aux_chunk_loss,
        compute_bc_sample_weights,
        filter_top_episodes,
        future_action_targets,
    )
    from doomagent.dm.data import SequentialMatchLoader, mirror_batch

    # 1. filter_top_episodes drops bottom 25% by net_frags (ties by hits).
    files = []
    for i, (fr, de, hi) in enumerate([(1, 5, 10), (5, 2, 50), (8, 1, 80), (4, 4, 40)]):
        p = tmp_path / f'ep_test_{30000 + i}.npz'
        cnt = np.zeros((10, 3), dtype=np.float32)
        cnt[-1] = (fr, de, hi)
        np.savez(p, counters=cnt)
        files.append(str(p))
    kept = filter_top_episodes(files, drop_bottom_share=0.25)
    assert len(kept) == 3 and files[0] not in kept

    # 2. compute_bc_sample_weights downweights stuck_no_fire and boosts combat/switch/damage/unstuck windows.
    T = 40
    first = np.zeros(T, dtype=bool)
    first[0] = True
    executed = np.zeros((T, 4), dtype=np.int64)
    pose = np.zeros((T, 3), dtype=np.float32)
    stats = np.full((T, 4), 100.0, dtype=np.float32)
    counters = np.zeros((T, 3), dtype=np.float32)
    bot_vis = np.zeros(T, dtype=bool)
    weapon = np.full(T, 3, dtype=np.int8)

    # t=0..20 stationary stuck without enemy -> t=17..20 get stuck_w=0.15; t=35 fires -> t=25..35 boosted to 3.0.
    executed[35, 2] = 1
    w = compute_bc_sample_weights(first, executed, pose, stats, counters, bot_vis, weapon, stuck_w=0.15, boost=3.0, window=10)
    assert w[18] == pytest.approx(0.15)
    assert np.allclose(w[25:36], 3.0)

    # 3. future_action_targets masks across first=1 and match end; mirror_batch mirrors fut_act accurately.
    actions = np.zeros((10, 4), dtype=np.int64)
    actions[:, 0] = 3  # STRAFE_LEFT
    actions[:, 1] = 1  # +1 deg
    f_ep = np.zeros(10, dtype=bool)
    f_ep[0] = True
    f_ep[6] = True
    fa, fok = future_action_targets(actions, f_ep, k=4)
    assert fok[1, 3] and not fok[2, 3]  # t=2+4=6 crosses respawn at 6 -> masked out
    assert not fok[9, 0]

    b = dict(
        frames=torch.zeros(1, 10, 1, 4, 4, dtype=torch.uint8),
        action=torch.from_numpy(actions)[None],
        fut_act=torch.from_numpy(fa)[None],
        fut_ok=torch.from_numpy(fok)[None],
    )
    mb = mirror_batch(b)
    assert int(mb['fut_act'][0, 1, 0, 0]) == MOVE_MIRROR[3]
    assert int(mb['fut_act'][0, 1, 0, 1]) == TURN_MIRROR[1]

    lg_chk = torch.zeros(1, 10, 4 * (HEAD_SIZES[0] + HEAD_SIZES[1]))
    loss_chk, _ = aux_chunk_loss(lg_chk, b['fut_act'], b['fut_ok'], torch.ones(1, 10, dtype=torch.bool))
    assert torch.isfinite(loss_chk) and float(loss_chk) > 0.0
    _ = SequentialMatchLoader  # import sanity check
