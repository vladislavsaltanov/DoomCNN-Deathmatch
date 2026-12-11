"""MS-CCL contract tests: channel Z-anchor, multi-scale slot gate, scale-free pool, contract hinge.

Default mode must stay bit-identical v1-noRMS (no new params). New params live under loop.* only.
"""
import math
import os

import pytest
import torch
import torch.nn.functional as F

from doomagent.dm.corticalloop import CorticalLoop, contract_hinge_loss, softmin_loss


def _z_anchor_a(loop):
    return torch.exp(-F.softplus(loop.z_anchor_u.detach()))


def _gate_g_init(loop):
    lam = torch.exp(loop.gate_log_lambda.detach())
    delta = F.softplus(loop.gate_bias.detach())
    return torch.exp(-lam * delta)


def test_ms_ccl_default_none_has_no_new_params():
    m = CorticalLoop()
    assert m.loop.contractive_mode == 'none'
    keys = set(m.state_dict())
    assert not any(k in keys for k in ('loop.z_anchor_u', 'loop.pool_tau', 'loop.gate_proj.weight',
                                      'loop.gate_log_lambda'))


def test_ms_ccl_init_ranges_anchor_gate_tau():
    m = CorticalLoop(contractive_mode='ms_ccl')
    a = _z_anchor_a(m.loop)
    assert a.shape == (96,) and float(a.min()) >= 0.64 and float(a.max()) <= 0.96
    g = _gate_g_init(m.loop)
    assert g.shape == (8,) and torch.allclose(g, torch.full_like(g, 0.70), atol=0.02), g
    assert float(m.loop.pool_tau.detach()) == pytest.approx(0.78, abs=0.05)
    assert torch.count_nonzero(m.loop.gate_proj.weight.detach()) == 0  # soft start: W_delta = 0


def test_ms_ccl_lite_has_anchor_and_pool_but_no_gate():
    m = CorticalLoop(contractive_mode='ms_ccl_lite')
    assert hasattr(m.loop, 'z_anchor_u') and hasattr(m.loop, 'pool_tau')
    assert not hasattr(m.loop, 'gate_proj')
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    p, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.isfinite(p).all()


def test_contract_hinge_zero_when_shrinking_positive_when_growing():
    shrink = torch.tensor([[10.0, 5.0, 2.5]])
    assert float(contract_hinge_loss(shrink, rho=0.85)) == pytest.approx(0.0, abs=1e-9)
    grow = torch.tensor([[10.0, 20.0, 20.0]])
    expect = ((2.0 - 0.85) ** 2 + (1.0 - 0.85) ** 2) / 2.0
    assert float(contract_hinge_loss(grow, rho=0.85)) == pytest.approx(expect, rel=1e-4)
    one = torch.tensor([[3.0]])
    assert float(contract_hinge_loss(one, rho=0.85)) == 0.0  # K=1: no ratio term


def test_ms_ccl_k32_norms_bounded_no_explosion():
    torch.manual_seed(0)
    m = CorticalLoop(contractive_mode='ms_ccl').eval()
    B, T = 2, 8
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    with torch.no_grad():
        _, _, d, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, first=first, num_loops=32, collect_diag=True)
    xn, zn = d['x_norms'], d['z_norms']
    assert len(xn) == 32 and len(zn) == 32
    assert all(math.isfinite(v) for v in xn + zn)
    assert max(xn) / xn[0] < 3.0, xn
    assert max(zn) / zn[0] < 4.5, zn  # slow a_c~0.95 channels approach a finite asymptote, not linear blow-up
    assert zn[-1] - zn[-2] < 0.5 * (zn[1] - zn[0]), zn  # increments decay (geometric anchor), unlike v1


def test_ms_ccl_grads_flow_to_anchor_gate_tau_and_pool():
    torch.manual_seed(1)
    m = CorticalLoop(contractive_mode='ms_ccl').train()
    B, T = 2, 8
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    p, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    loss = p.pow(2).mean() + 0.05 * contract_hinge_loss(m.last_step_norms, rho=0.85, mask=None)
    loss.backward()
    for name, par in (('z_anchor_u', m.loop.z_anchor_u), ('gate_log_lambda', m.loop.gate_log_lambda),
                      ('gate_bias', m.loop.gate_bias), ('pool_tau', m.loop.pool_tau)):
        assert par.grad is not None and float(par.grad.norm()) > 0.0, name
    assert m.last_g_mean is not None and 0.0 < float(m.last_g_mean.detach()) < 1.0


def test_ms_ccl_stage3_loss_contract_term_and_metrics():
    from doomagent.dm.corticalloop_s3 import Stage3Config, Stage3Heads, compute_quadrants_z0, compute_stage3_loss
    torch.manual_seed(1)
    m = CorticalLoop(contractive_mode='ms_ccl').train()
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True, contract_w=0.05, contract_rho=0.85,
                       plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0)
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
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['contract'] >= 0.0 and 0.0 < metrics['g_mean'] < 1.0
    loss.backward()
    assert float(m.loop.z_anchor_u.grad.norm()) > 0.0
    assert float(m.loop.gate_log_lambda.grad.norm()) > 0.0


def test_ms_ccl_t1_vs_tchunk_equivalence_from_cache():
    torch.manual_seed(0)
    m = CorticalLoop(contractive_mode='ms_ccl').eval()
    B, T = 2, 8
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    with torch.no_grad():
        p_chunk, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, first=first, num_loops=4)
        st, outs = None, []
        for t in range(T):
            p_t, st, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0[:, t:t + 1], m0[:, t:t + 1], state=st,
                                                first=first[:, t:t + 1], num_loops=4)
            outs.append(p_t)
    assert float((torch.cat(outs, dim=1) - p_chunk).abs().max()) < 1e-5


def test_screen_flags_default_identity_and_effects():
    torch.manual_seed(0)
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    m = CorticalLoop(contractive_mode='ms_ccl_lite').eval()
    with torch.no_grad():
        p_def, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
        m.z_anchor_pull = False
        p_np, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
        m.z_anchor_pull = True
        m.x0_reinject = 0.25
        p_re, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
        m.x0_reinject = 0.0
        m.retract_target_rms = 0.777
        p_rt, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
        m.retract_target_rms = None
        p_def2, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    for p in (p_np, p_re, p_rt):
        assert torch.isfinite(p).all() and not torch.equal(p, p_def)
    assert torch.equal(p_def2, p_def)  # defaults are identity


def test_edc_init_eps_buffer_and_no_anchor_gate():
    m = CorticalLoop(contractive_mode='edc')
    eps = m.loop.slot_eps.detach()
    assert eps.shape == (8,) and float(eps.mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(eps[0]) < float(eps[-1]) and not hasattr(m.loop, 'z_anchor_u') and not hasattr(m.loop, 'gate_proj')
    assert hasattr(m.loop, 'pool_tau')


def test_edc_damping_bounds_x_norms_vs_none_same_weights():
    torch.manual_seed(0)
    m_none = CorticalLoop(contractive_mode='none').eval()
    torch.manual_seed(0)
    m_edc = CorticalLoop(contractive_mode='edc').eval()
    # EDC creation consumes no extra RNG draws: shared weights identical to none twin.
    assert torch.equal(m_none.loop.pool_q.detach(), m_edc.loop.pool_q.detach())
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    with torch.no_grad():
        _, _, d_none, _dm, _dt, _aux= m_none.encode_s2_from_cache(z0, m0, num_loops=8, collect_diag=True)
        _, _, d_edc, _dm, _dt, _aux= m_edc.encode_s2_from_cache(z0, m0, num_loops=8, collect_diag=True)
    assert d_edc['x_norms'][-1] < d_none['x_norms'][-1], (d_edc['x_norms'], d_none['x_norms'])
    assert d_edc['z_norms'][-1] < d_none['z_norms'][-1]


def test_edc_every_depth_readouts_and_stage3_loss():
    from doomagent.dm.corticalloop_s3 import Stage3Config, Stage3Heads, compute_quadrants_z0, compute_stage3_loss
    torch.manual_seed(1)
    m = CorticalLoop(contractive_mode='edc').train()
    m.every_depth = True
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True, contractive_mode='edc', every_depth=True, contract_w=0.0,
                       plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0)
    B, T = 2, 8
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    h_s1 = torch.randn(B, T, 384)
    p_pre, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=8)
    assert m.last_p_pre_all is not None and m.last_p_pre_all.shape == (B, T, 8, 128)
    assert torch.allclose(m.last_p_pre_all[:, :, -1], p_pre.detach(), atol=1e-6)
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
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['bc_last'] > 0.0 and metrics['bc_nav'] > 0.0
    loss.backward()
    assert float(m.loop.pool_q.grad.norm()) > 0.0


def test_softmin_loss_properties():
    ce = torch.tensor([[1.0, 2.0, 4.0]])
    assert float(softmin_loss(ce, tau=0.05)) == pytest.approx(1.0, abs=0.1)  # tau->0 recovers min
    assert float(softmin_loss(ce, tau=0.5)) < 1.0  # softmin <= min
    assert float(softmin_loss(ce, tau=0.5)) > float(softmin_loss(ce, tau=2.0))  # decreasing in tau


def test_delib_init_forward_stash_and_roundtrip(tmp_path):
    from doomagent.dm.model import load_model, save_model
    torch.manual_seed(0)
    m = CorticalLoop(contractive_mode='delib').train()
    assert hasattr(m.loop, 'score_head') and m.loop.score_head.weight.shape == (1, 128)
    assert not hasattr(m.loop, 'z_anchor_u') and not hasattr(m.loop, 'gate_proj') and not hasattr(m.loop, 'slot_eps')
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    p, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.isfinite(p).all()
    assert m.last_p_slots is not None and m.last_p_slots.shape == (B, T, 8, 128)
    assert m.last_slot_scores is not None and m.last_slot_scores.shape == (B, T, 8)
    m.eval()
    with torch.no_grad():
        p_ev, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.isfinite(p_ev).all() and m.last_p_slots is None  # no stash in eval/graph mode
    path = str(tmp_path / 'delib.pt')
    save_model(m, path)
    m2 = load_model(path).eval()
    assert m2.loop.contractive_mode == 'delib'
    with torch.no_grad():
        p2, _, _, _dm, _dt, _aux= m2.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.equal(p.to('cpu'), p2.to('cpu'))


def test_delib_stage3_loss_slot_metrics_and_grads():
    from doomagent.dm.corticalloop_s3 import Stage3Config, Stage3Heads, compute_quadrants_z0, compute_stage3_loss
    torch.manual_seed(1)
    m = CorticalLoop(contractive_mode='delib').train()
    m.freeze_system1()
    heads = Stage3Heads()
    cfg = Stage3Config(memory_forcing=True, contractive_mode='delib', deliberative=True,
                       plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0)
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
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert 0.0 <= metrics['slot_score_acc'] <= 1.0 and metrics['bc_slot_min'] >= 0.0
    loss.backward()
    assert float(m.loop.score_head.weight.grad.norm()) > 0.0


def test_delib_phaseb_stuck_head_stash_and_tau_schedule():
    from doomagent.dm.corticalloop_s3 import tau_at_epoch
    assert tau_at_epoch(1, 4, 0.5) == pytest.approx(0.5)
    assert tau_at_epoch(4, 4, 0.5) == pytest.approx(0.25)
    assert tau_at_epoch(2, 4, 0.5) > tau_at_epoch(3, 4, 0.5) > tau_at_epoch(4, 4, 0.5)
    assert tau_at_epoch(1, 1, 0.5) == pytest.approx(0.5)
    torch.manual_seed(0)
    m = CorticalLoop(contractive_mode='delib').train()
    assert hasattr(m.loop, 'stuck_head') and m.loop.stuck_head.weight.shape == (1, 128)
    assert float(m.loop.score_stuck_mix.detach()) == 0.0
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    p, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.isfinite(p).all()
    assert m.last_slot_stuck is not None and m.last_slot_stuck.shape == (B, T, 8)


def test_delib_phaseb_selected_bc_grad_and_metrics():
    from doomagent.dm.corticalloop_s3 import Stage3Config, Stage3Heads, compute_quadrants_z0, compute_stage3_loss
    torch.manual_seed(1)
    m = CorticalLoop(contractive_mode='delib').train()
    m.freeze_system1()
    heads = Stage3Heads()
    # delib_score_w=0: scorer must still learn via selected-plan BC + MF task gradient (MoR mechanism)
    cfg = Stage3Config(memory_forcing=True, contractive_mode='delib', deliberative=True,
                       delib_score_w=0.0, delib_sel_w=1.0, delib_bal_w=0.01, stuck_w=0.1,
                       plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, slot_ortho_w=0.0)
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
    }
    loss, metrics = compute_stage3_loss(m, heads, h_s1, p_pre, batch, cfg)
    assert metrics['bc_sel'] > 0.0 and metrics['slot_balance'] >= 0.0 and metrics['slot_stuck_bce'] >= 0.0
    assert 0.0 <= metrics['slot_sel_entropy'] <= 2.08  # <= ln(8) for 8 slots
    loss.backward()
    assert float(m.loop.score_head.weight.grad.norm()) > 0.0
    assert float(m.loop.stuck_head.weight.grad.norm()) > 0.0


def test_delib_pre_stuck_checkpoint_loads_with_fresh_zero_stuck(tmp_path):
    # Phase A delib checkpoints predate stuck_head/score_stuck_mix: zero-init makes fallback exact.
    from doomagent.dm.model import load_model, save_model
    torch.manual_seed(0)
    m = CorticalLoop(contractive_mode='delib').eval()
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    with torch.no_grad():
        p0, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    path = str(tmp_path / 'delib_pre_stuck.pt')
    save_model(m, path)
    d = torch.load(path, map_location='cpu')
    for k in ('loop.stuck_head.weight', 'loop.stuck_head.bias', 'loop.score_stuck_mix'):
        d['state'].pop(k)
    torch.save(d, path)
    m2 = load_model(path).eval()
    assert m2.loop.contractive_mode == 'delib'
    with torch.no_grad():
        p2, _, _, _dm, _dt, _aux= m2.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.equal(p0, p2)  # zero-init stuck head + mix=0 -> adj scores unchanged


def test_ms_ccl_checkpoint_roundtrip_and_bc_s1_init(tmp_path):
    from doomagent.dm.model import load_model, save_model
    torch.manual_seed(0)
    m = CorticalLoop(contractive_mode='ms_ccl').eval()
    B, T = 1, 4
    z0 = torch.randn(B, T, 96, 6, 8)
    m0 = torch.randn(B, T, 32, 6, 8)
    with torch.no_grad():
        p1, _, _, _dm, _dt, _aux= m.encode_s2_from_cache(z0, m0, num_loops=4)
    path = str(tmp_path / 'msccl.pt')
    save_model(m, path)
    m2 = load_model(path).eval()
    assert m2.loop.contractive_mode == 'ms_ccl'
    with torch.no_grad():
        p2, _, _, _dm, _dt, _aux= m2.encode_s2_from_cache(z0, m0, num_loops=4)
    assert torch.equal(p1, p2)
    s1 = 'runs/dm/corticalloop_s1/bc_s1.pt'
    if os.path.exists(s1):
        m3 = load_model(s1, contractive_mode='ms_ccl')
        assert m3.loop.contractive_mode == 'ms_ccl' and hasattr(m3.loop, 'z_anchor_u')
    # Plain v1 checkpoint (full state, no ms_ccl keys) into explicit ms_ccl architecture via init_from fallback.
    m_none = CorticalLoop().eval()
    p_none = str(tmp_path / 'v1.pt')
    save_model(m_none, p_none)
    m4 = load_model(p_none, contractive_mode='ms_ccl')
    assert m4.loop.contractive_mode == 'ms_ccl'
    assert torch.equal(m4.loop.pool_q.detach(), m_none.loop.pool_q.detach())
    assert torch.equal(m4.w_nav.weight.detach(), m_none.w_nav.weight.detach())
