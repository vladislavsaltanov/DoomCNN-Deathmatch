"""Contract and hygiene tests for CorticalLoop Stage 3 System 2 BC & cached splits."""
import math

import numpy as np
import pytest
import torch

from doomagent.dm.actions import HEAD_SIZES, VEC_DIM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.corticalloop_s3 import (
    Stage3Config,
    Stage3Heads,
    build_s3_splits,
    compute_quadrants_z0,
    compute_stage3_loss,
)


def test_encode_s2_from_cache_matches_encode_trunk_across_respawn_and_fp16():
    torch.manual_seed(0)
    m = CorticalLoop().eval()
    B, T = 2, 32
    frames = torch.randint(0, 255, (B, 64, 1, 240, 320), dtype=torch.uint8)
    vec = torch.rand(B, 64, VEC_DIM)
    prev_act = torch.stack([torch.randint(0, k, (B, 64)) for k in HEAD_SIZES], -1)
    first = torch.zeros(B, 64, dtype=torch.bool)
    first[:, 0] = True
    first[0, 38] = True  # Respawn inside chunk 1 (match_first stays False!)
    match_first = torch.zeros(B, 64, dtype=torch.bool)
    match_first[:, 0] = True

    with torch.no_grad():
        _, p_ref0, st_ref0, z0_0, m0_0, _dm, _dt, _aux= m.encode_trunk(
            frames[:, :32], vec[:, :32], prev_actions=prev_act[:, :32],
            first=first[:, :32], match_first=match_first[:, :32], num_loops=4,
        )
        _, p_ref1, st_ref1, z0_1, m0_1, _dm, _dt, _aux= m.encode_trunk(
            frames[:, 32:], vec[:, 32:], state=st_ref0, prev_actions=prev_act[:, 32:],
            first=first[:, 32:], match_first=match_first[:, 32:], num_loops=4,
        )

        # Feed cached fp32 (from exact fp32 features) sequentially -> must match < 1e-5 including W_cold across respawn.
        p_c0, st_c0, _, _dm, _dt, _aux= m.encode_s2_from_cache(
            z0_0, m0_0, prev_actions=prev_act[:, :32],
            first=first[:, :32], match_first=match_first[:, :32], num_loops=4,
        )
        p_c1, st_c1, diag1, _dm, _dt, _aux= m.encode_s2_from_cache(
            z0_1, m0_1, state=st_c0, prev_actions=prev_act[:, 32:],
            first=first[:, 32:], match_first=match_first[:, 32:], num_loops=4, collect_diag=True,
        )

    assert float((p_c0 - p_ref0).abs().max()) < 1e-5
    assert float((p_c1 - p_ref1).abs().max()) < 1e-5
    assert float((st_c1.w_cold - st_ref1.w_cold).abs().max()) < 1e-5
    assert float((st_c1.w_hot - st_ref1.w_hot).abs().max()) < 1e-5
    # Verify fp16 inputs are auto-cast to fp32 inside encode_s2_from_cache.
    p_fp16, st_fp16, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0_0.half(), m0_0.half(), first=first[:, :32], match_first=match_first[:, :32])
    assert p_fp16.dtype == torch.float32
    assert st_fp16.w_cold.dtype == torch.float32
    assert diag1 is not None and diag1['slot_mass_min'] > 0.0


def test_stage3_loss_freezes_system1_and_trains_w_nav_and_heads():
    torch.manual_seed(1)
    m = CorticalLoop()
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True, s1_drop_p=0.25, s1_temp=1.5)

    B, T = 2, 32
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    h_s1 = torch.randn(B, T, 384)
    p_pre, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, first=torch.zeros(B, T, dtype=torch.bool), num_loops=3)

    quad = torch.from_numpy(compute_quadrants_z0(z0.reshape(B * T, 96, 6, 8).numpy())).view(B, T, 768)
    batch = {
        'action': torch.stack([torch.randint(0, k, (B, T)) for k in HEAD_SIZES], -1),
        'valid': torch.ones(B, T, dtype=torch.bool),
        'sample_weight': torch.ones(B, T),
        'fut_act': torch.zeros(B, T, 4, 2, dtype=torch.long),
        'fut_ok': torch.ones(B, T, 4, dtype=torch.bool),
        'fut4_tgt': quad,
        'fut4_ok': torch.ones(B, T, dtype=torch.bool),
        'fut16_tgt': quad,
        'fut16_ok': torch.ones(B, T, dtype=torch.bool),
        'retro32_tgt': quad,
        'retro32_ok': torch.ones(B, T, dtype=torch.bool),
        'pos_stuck': torch.zeros(B, T, dtype=torch.bool),
        'lc_label': torch.zeros(B, T, dtype=torch.bool),
        'lc_ok': torch.ones(B, T, dtype=torch.bool),
    }

    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    loss.backward()

    assert m.w_nav.weight.grad is not None and float(m.w_nav.weight.grad.norm()) > 0.0
    assert m.z_adapt.weight.grad is not None and float(m.z_adapt.weight.grad.norm()) > 0.0
    assert heads.retro32.weight.grad is not None and float(heads.retro32.weight.grad.norm()) > 0.0
    assert m.backbone.conv1.weight.grad is None
    assert m.swa.w_q.weight.grad is None
    assert m.mem.proj_v_hot.weight.grad is None and not m.mem.proj_v_hot.weight.requires_grad
    assert m.mem.proj_v_cold.weight.grad is None and not m.mem.proj_v_cold.weight.requires_grad
    assert metrics['total'] > 0.0


def test_build_s3_splits_strict_holdout_disjoint():
    import os
    cache_dir = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16'
    if not os.path.isdir(cache_dir):
        pytest.skip('Stage 3 fp16 cache not present')
    tr, va = build_s3_splits()
    tr_set = {it['npz'] for it in tr}
    va_set = {it['npz'] for it in va}
    assert len(va) == 24
    assert tr_set.isdisjoint(va_set)
    assert all(it['dir'] == 'r0' for it in va)


def test_loop_norms_plateau_k1_to_k8():
    torch.manual_seed(0)
    m = CorticalLoop().eval()
    m.loop.rms_rescale = True  # plateau is the opt-in rescale behavior (default off since v3 NO-GO)
    B, T = 2, 32
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    with torch.no_grad():
        _, _, d8, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, first=first, num_loops=8, collect_diag=True)
    xn, zn = d8['x_norms'], d8['z_norms']
    assert len(xn) == 8 and len(zn) == 8
    assert max(xn) / min(xn) < 1.3 and max(zn) / min(zn) < 1.3
    assert all(math.isfinite(v) and v > 0 for v in xn + zn)


def test_stage3_config_v2_weights():
    cfg = Stage3Config()
    assert (cfg.plan_var_w, cfg.plan_dc_w, cfg.plan_cov_w) == (0.40, 0.40, 0.05)


def test_slot_ortho_loss_trains_loop_and_spares_system1():
    torch.manual_seed(1)
    m = CorticalLoop()
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True)
    B, T = 2, 32
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    h_s1 = torch.randn(B, T, 384)
    p_pre, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, first=torch.zeros(B, T, dtype=torch.bool), num_loops=3)
    quad = torch.from_numpy(compute_quadrants_z0(z0.reshape(B * T, 96, 6, 8).numpy())).view(B, T, 768)
    batch = {
        'action': torch.zeros(B, T, 4, dtype=torch.long),
        'valid': torch.ones(B, T, dtype=torch.bool),
        'sample_weight': torch.ones(B, T),
        'fut_act': torch.zeros(B, T, 4, 2, dtype=torch.long),
        'fut_ok': torch.ones(B, T, 4, dtype=torch.bool),
        'fut4_tgt': quad, 'fut4_ok': torch.ones(B, T, dtype=torch.bool),
        'fut16_tgt': quad, 'fut16_ok': torch.ones(B, T, dtype=torch.bool),
        'retro32_tgt': quad, 'retro32_ok': torch.ones(B, T, dtype=torch.bool),
        'pos_stuck': torch.zeros(B, T, dtype=torch.bool),
        'lc_label': torch.zeros(B, T, dtype=torch.bool),
        'lc_ok': torch.ones(B, T, dtype=torch.bool),
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['slot_ortho'] > 0.0
    loss.backward()
    assert m.loop.mem_q_hot.weight.grad is not None and float(m.loop.mem_q_hot.weight.grad.norm()) > 0.0
    assert m.backbone.conv1.weight.grad is None


def test_mem_distill_loss_trains_mem_and_loader_roundtrip(tmp_path):
    import numpy as np
    import torch
    from doomagent.dm.corticalloop_s3 import load_cached_episode, _pad_chunk
    # Loader roundtrip: synthetic cache with e_*_tgt survives load + padding.
    T = 10
    cache_p = tmp_path / 'cache' / 'ep_x.npz'
    cache_p.parent.mkdir()
    np.savez(cache_p, z0=np.random.randn(T, 96, 6, 8).astype(np.float16),
             m0=np.random.randn(T, 32, 6, 8).astype(np.float16),
             h_s1=np.random.randn(T, 384).astype(np.float16),
             e_hot_t=np.ones((T, 64), dtype=np.float16), e_cold_t=np.full((T, 128), 0.5, dtype=np.float16))
    npz_p = tmp_path / 'ep_x.npz'
    first = np.zeros(T, dtype=bool); first[0] = True
    np.savez(npz_p, actions=np.zeros((T, 4), dtype=np.int64), executed=np.zeros((T, 4), dtype=np.int64),
             first=first, pose=np.zeros((T, 3)), stats=np.zeros((T, 4)), counters=np.zeros((T, 3)),
             bot_visible=np.zeros(T, dtype=bool), weapon=np.zeros(T, dtype=np.int8))
    ep = load_cached_episode({'npz': str(npz_p), 'cache': str(cache_p), 'dir': 'x', 'weight': 1.0})
    assert ep['e_hot_tgt'].shape == (T, 64) and float(ep['e_hot_tgt'][0, 0]) == 1.0
    ch = _pad_chunk(ep, 0, 32, is_chunk0=True)
    assert ch['e_hot_tgt'].shape == (32, 64) and float(ch['e_cold_tgt'][9, 0]) == 0.5


def test_mem_distill_loss_positive_and_grads_to_mem():
    import torch
    from doomagent.dm.actions import HEAD_SIZES
    from doomagent.dm.corticalloop import CorticalLoop
    from doomagent.dm.corticalloop_s3 import Stage3Config, Stage3Heads, compute_quadrants_z0, compute_stage3_loss
    torch.manual_seed(1)
    m = CorticalLoop().train()
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True, mem_distill_w=0.5, plan_var_w=0.1, plan_dc_w=0.1,
                       plan_cov_w=0.02, slot_ortho_w=0.0)
    B, T = 2, 8
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    h_s1 = torch.randn(B, T, 384)
    p_pre, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    quad = torch.from_numpy(compute_quadrants_z0(z0.reshape(B * T, 96, 6, 8).numpy())).view(B, T, 768)
    batch = {
        'action': torch.zeros(B, T, 4, dtype=torch.long), 'valid': torch.ones(B, T, dtype=torch.bool),
        'sample_weight': torch.ones(B, T),
        'fut_act': torch.zeros(B, T, 4, 2, dtype=torch.long), 'fut_ok': torch.ones(B, T, 4, dtype=torch.bool),
        'fut4_tgt': quad, 'fut4_ok': torch.ones(B, T, dtype=torch.bool),
        'fut16_tgt': quad, 'fut16_ok': torch.ones(B, T, dtype=torch.bool),
        'retro32_tgt': quad, 'retro32_ok': torch.ones(B, T, dtype=torch.bool),
        'pos_stuck': torch.zeros(B, T, dtype=torch.bool),
        'lc_label': torch.zeros(B, T, dtype=torch.bool), 'lc_ok': torch.ones(B, T, dtype=torch.bool),
        'e_hot_tgt': torch.zeros(B, T, 64), 'e_cold_tgt': torch.zeros(B, T, 128),
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['mem_distill'] > 0.0
    loss.backward()
    assert m.mem.W0_hot.grad is not None and float(m.mem.W0_hot.grad.norm()) > 0.0


def test_disp_ego_labels_rotation_respawn_and_egomap_pool(tmp_path):
    import numpy as np
    from doomagent.dm.corticalloop_s3 import load_episode_labels
    T = 6
    pose = np.zeros((T, 3))
    pose[:, 2] = 90.0  # heading north (+y): forward motion is +y world
    pose[:, 1] = np.arange(T) * 30.0
    first = np.zeros(T, dtype=bool); first[0] = True; first[3] = True  # respawn at t=3
    ego = np.zeros((T, 16, 16), dtype=bool); ego[:, :8, :8] = True  # one quadrant walkable
    p = tmp_path / 'ep_t.npz'
    np.savez(p, actions=np.zeros((T, 4), dtype=np.int64), executed=np.zeros((T, 4), dtype=np.int64),
             first=first, pose=pose, stats=np.zeros((T, 4)), counters=np.zeros((T, 3)),
             bot_visible=np.zeros(T, dtype=bool), weapon=np.zeros(T, dtype=np.int8), egomap=ego)
    lbl = load_episode_labels({'npz': str(p)})
    assert lbl['disp_ego'].shape == (T, 3)
    assert abs(float(lbl['disp_ego'][1, 0]) - 30.0) < 1e-3 and abs(float(lbl['disp_ego'][1, 1])) < 1e-3  # forward=north
    assert not lbl['disp_ok'][3] and lbl['disp_ok'][1] and not lbl['disp_ok'][0]  # respawn transition masked
    assert lbl['egomap8'].shape == (T, 64) and float(lbl['egomap8'][0, 0]) == 1.0 and float(lbl['egomap8'][0, 63]) == 0.0
    assert bool(lbl['egomap_ok'][0])


def test_odo_egomap_loss_terms_and_grads():
    import torch
    from doomagent.dm.corticalloop import CorticalLoop
    from doomagent.dm.corticalloop_s3 import Stage3Config, Stage3Heads, compute_quadrants_z0, compute_stage3_loss
    torch.manual_seed(1)
    m = CorticalLoop().train()
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True, odo_w=0.25, egomap_w=0.25)
    B, T = 2, 8
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    h_s1 = torch.randn(B, T, 384)
    p_pre, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    quad = torch.from_numpy(compute_quadrants_z0(z0.reshape(B * T, 96, 6, 8).numpy())).view(B, T, 768)
    batch = {
        'action': torch.zeros(B, T, 4, dtype=torch.long), 'valid': torch.ones(B, T, dtype=torch.bool),
        'sample_weight': torch.ones(B, T),
        'fut_act': torch.zeros(B, T, 4, 2, dtype=torch.long), 'fut_ok': torch.ones(B, T, 4, dtype=torch.bool),
        'fut4_tgt': quad, 'fut4_ok': torch.ones(B, T, dtype=torch.bool),
        'fut16_tgt': quad, 'fut16_ok': torch.ones(B, T, dtype=torch.bool),
        'retro32_tgt': quad, 'retro32_ok': torch.ones(B, T, dtype=torch.bool),
        'pos_stuck': torch.zeros(B, T, dtype=torch.bool),
        'lc_label': torch.zeros(B, T, dtype=torch.bool), 'lc_ok': torch.ones(B, T, dtype=torch.bool),
        'disp_ego': torch.randn(B, T, 3), 'disp_ok': torch.ones(B, T, dtype=torch.bool),
        'egomap8': torch.rand(B, T, 64), 'egomap_ok': torch.ones(B, T, dtype=torch.bool),
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['odo_mse'] > 0.0 and metrics['egomap_bce'] > 0.0
    loss.backward()
    assert float(heads.odo.weight.grad.norm()) > 0.0 and float(heads.egomap.weight.grad.norm()) > 0.0


def test_slot_ortho_skipped_without_encode():
    m = CorticalLoop()
    assert m.last_slots is None
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True)
    B, T = 1, 8
    h_s1 = torch.randn(B, T, 384)
    p_pre = torch.randn(B, T, 128)
    batch = {
        'action': torch.zeros(B, T, 4, dtype=torch.long),
        'valid': torch.ones(B, T, dtype=torch.bool),
        'sample_weight': torch.ones(B, T),
        'fut_act': torch.zeros(B, T, 4, 2, dtype=torch.long),
        'fut_ok': torch.ones(B, T, 4, dtype=torch.bool),
        'fut4_tgt': torch.randn(B, T, 768), 'fut4_ok': torch.ones(B, T, dtype=torch.bool),
        'fut16_tgt': torch.randn(B, T, 768), 'fut16_ok': torch.ones(B, T, dtype=torch.bool),
        'retro32_tgt': torch.randn(B, T, 768), 'retro32_ok': torch.ones(B, T, dtype=torch.bool),
        'pos_stuck': torch.zeros(B, T, dtype=torch.bool),
        'lc_label': torch.zeros(B, T, dtype=torch.bool),
        'lc_ok': torch.ones(B, T, dtype=torch.bool),
    }
    _, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['slot_ortho'] == 0.0
