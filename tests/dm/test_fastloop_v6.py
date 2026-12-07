"""FastLoopNet v6: step/chunk equivalence, memory lifecycle, gradient boundaries, ablations, plan-gate LR."""
import math
import os

import pytest
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, N_LOGITS, VEC_DIM
from doomagent.dm.config import DM
from doomagent.dm.fastloop_v6 import FastLoopNetV6

M_T = HEAD_SIZES[0] + HEAD_SIZES[1]


def _v6(**kw):
    m = FastLoopNetV6(DM, aux=True, spatial=True, **kw)
    return m


def _batch(B=2, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, 255, (B, T, DM.stack, DM.height, DM.width), generator=g, dtype=torch.uint8)
    v = torch.rand(B, T, VEC_DIM, generator=g)
    a = torch.stack([torch.randint(0, k, (B, T), generator=g) for k in HEAD_SIZES], -1)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    mf = torch.zeros(B, T, dtype=torch.bool)
    mf[:, 0] = True
    return f, v, a, first, mf


def _zero(m):
    m.zero_grad(set_to_none=True)


def _grad(p):
    return 0.0 if p.grad is None else float(p.grad.abs().sum())


def _state_parts(m, h):
    B = h.shape[1]
    hv = h.reshape(B, -1)
    o1, o2, o3, o4, o5, o6 = m._offsets()
    return dict(h=h[:, :o1], buf=hv[:, o1:o2], w_hot=hv[:, o2:o3], w_cold=hv[:, o3:o4],
                s_cold=hv[:, o4:o5], m_buf=hv[:, o5:o6], cnt=hv[:, o6:o6 + 1])


def _run_chunks(m, f, v, a, first, mf, chunks):
    h, outs = None, []
    with torch.no_grad():
        for s, e in chunks:
            z, h = m.trunk(f[:, s:e], v[:, s:e], h, first=first[:, s:e], match_first=mf[:, s:e],
                           prev_actions=a[:, s:e])
            outs.append(m.policy_logits(z))
    return torch.cat(outs, 1), h


def _run_stepwise(m, f, v, a, first, mf):
    h, outs = None, []
    with torch.no_grad():
        for t in range(f.shape[1]):
            z, h = m.trunk(f[:, t:t + 1], v[:, t:t + 1], h, first=first[:, t:t + 1],
                           match_first=mf[:, t:t + 1], prev_actions=a[:, t:t + 1])
            outs.append(m.policy_logits(z))
    return torch.cat(outs, 1), h


def test_v6_stepwise_equals_chunked_with_respawn_and_new_match():
    torch.manual_seed(0)
    m = _v6().eval()
    B, T = 2, 40
    f, v, a, first, mf = _batch(B, T, seed=3)
    first[:, 17] = True           # a respawn inside the run
    first[:, 29] = True           # a new match
    mf[:, 29] = True
    step, h_step = _run_stepwise(m, f, v, a, first, mf)
    full, h_full = _run_chunks(m, f, v, a, first, mf, [(0, 40)])
    half, h_half = _run_chunks(m, f, v, a, first, mf, [(0, 20), (20, 40)])
    assert float((step - full).abs().max()) < 1e-5
    assert float((half - full).abs().max()) < 1e-5
    for k, x in _state_parts(m, h_full).items():
        assert float((x - _state_parts(m, h_step)[k]).abs().max()) < 1e-5, k
        assert float((x - _state_parts(m, h_half)[k]).abs().max()) < 1e-5, k


def test_v6_memory_lifecycle():
    torch.manual_seed(0)
    m = _v6().eval()
    B, T = 1, 20
    f, v, a, first, mf = _batch(B, T, seed=4)
    first[:, 10] = True           # respawn
    first[:, 15] = True           # new match
    mf[:, 15] = True

    def state_at(t):
        _, h = _run_chunks(m, f[:, :t], v[:, :t], a[:, :t], first[:, :t], mf[:, :t], [(0, t)])
        return _state_parts(m, h)

    w0_hot = m.mem.W0_hot.reshape(1, -1)
    w0_cold = m.mem.W0_cold.reshape(1, -1)
    before = state_at(10)  # W_cold has had one 8-step chunk and is not W0
    assert not torch.allclose(before['w_cold'], w0_cold, atol=1e-6)
    after_respawn = state_at(11)  # the respawn step was just processed
    assert torch.allclose(after_respawn['w_hot'], w0_hot, atol=1e-6)
    assert not torch.allclose(after_respawn['w_cold'], w0_cold, atol=1e-6)  # the map survives a respawn
    assert float(after_respawn['s_cold'].abs().max()) == 0.0
    assert float(after_respawn['m_buf'].abs().max()) == 0.0
    assert float(after_respawn['cnt'].max()) == 0.0
    after_match = state_at(16)  # the new match step was just processed
    assert torch.allclose(after_match['w_hot'], w0_hot, atol=1e-6)
    assert torch.allclose(after_match['w_cold'], w0_cold, atol=1e-6)


def test_v6_l1_resets_and_zero_dynamics():
    torch.manual_seed(0)
    m = _v6().eval()
    f, v, a, first, mf = _batch(1, 6, seed=5)
    first[:, 3] = True             # respawn
    mf[:, 3] = False
    feat = m.encode(f.reshape(6, *f.shape[2:])).detach().float()
    _, h = _run_chunks(m, f, v, a, first, mf, [(0, 4)])  # right after the respawn step
    buf = _state_parts(m, h)['buf'].reshape(4, 512)
    assert torch.allclose(buf, feat[3].expand(4, -1), atol=1e-6)  # four slots hold the respawn frame

    m.zero_l1 = True
    _, h0 = _run_chunks(m, f, v, a, first, mf, [(0, 6)])
    m.zero_l1 = False
    buf0 = _state_parts(m, h0)['buf'].reshape(4, 512)
    assert torch.allclose(buf0, feat[5].expand(4, -1), atol=1e-6)


def test_v6_ttt_loss_trains_only_the_memories():
    torch.manual_seed(0)
    m = _v6()
    m.train()
    f, v, a, first, mf = _batch(1, 18, seed=6)  # 17 valid steps -> two cold chunk updates
    m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
    ttt = m.last_ttt_loss
    assert ttt is not None and ttt.requires_grad
    _zero(m)
    ttt.backward()
    assert _grad(m.body[0].weight) == 0 and _grad(m.fc[0].weight) == 0
    for p in (m.mem.W0_hot, m.mem.W0_cold, m.mem.proj_k_hot.weight, m.mem.proj_k_cold.weight,
              m.mem.gate_alpha_hot.bias, m.mem.gate_alpha_cold.bias, m.mem.gate_eta_hot.bias,
              m.mem.gate_eta_cold.bias, m.mem.gate_beta_cold.bias):
        assert _grad(p) > 0
    assert all(not p.requires_grad for p in m.mem.proj_v_hot.parameters())
    assert all(not p.requires_grad for p in m.mem.proj_v_cold.parameters())


def test_v6_fire_and_weapon_are_isolated_from_system2():
    torch.manual_seed(0)
    m = _v6()
    m.train()
    f, v, a, first, mf = _batch(1, 8, seed=7)
    z, _ = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
    _zero(m)
    m.policy_logits(z)[..., M_T:].sum().backward()
    assert _grad(m.body[0].weight) > 0
    for mod in (m.planner, m.mem, m.l1):
        assert all(_grad(p) == 0 for p in mod.parameters())
    assert _grad(m.plan_gate) == 0 and _grad(m.plan_nav_head.weight) == 0


def test_v6_plan_reaches_the_cnn_only_through_the_reflex_path():
    torch.manual_seed(0)
    m = _v6()
    m.train()
    f, v, a, first, mf = _batch(1, 8, seed=8)
    z, _ = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
    _zero(m)
    m.plan_nav_head(z[..., m.hidden:]).sum().backward()
    assert _grad(m.body[0].weight) == 0 and _grad(m.fc[0].weight) == 0
    for p in (m.plan_nav_head.weight, m.plan_gate, m.mem.W0_hot, m.mem.W0_cold, m.planner.inj_proj.weight,
              m.l1.proj.weight, m.proj_z.weight):
        assert _grad(p) > 0


def test_v6_policy_move_turn_trains_both_systems():
    torch.manual_seed(0)
    m = _v6()
    m.train()
    f, v, a, first, mf = _batch(1, 8, seed=9)
    z, _ = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
    _zero(m)
    m.policy_logits(z)[..., :M_T].sum().backward()
    for p in (m.body[0].weight, m.mem.W0_hot, m.mem.W0_cold, m.plan_gate, m.plan_nav_head.bias,
              m.planner.inj_proj.weight, m.l1.proj.weight):
        assert _grad(p) > 0


def test_v6_freeze_system1_keeps_system1_bit_equal():
    torch.manual_seed(0)
    m = _v6()
    m.train()
    assert m.freeze_system1() == ['body', 'fc', 'gru', 'head', 'aux']
    frozen = {n: p.detach().clone() for n, p in m.named_parameters()
              if n.startswith(('body.', 'fc.', 'gru.', 'head.', 'aux.'))}
    live = {n: p.detach().clone() for n, p in m.named_parameters()
            if p.requires_grad and n.startswith(('l1.', 'mem.', 'planner.', 'plan_nav_head.', 'plan_gate'))}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    f, v, a, first, mf = _batch(1, 18, seed=14)  # 17 valid steps -> cold chunk gates also move
    z, _ = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
    loss = m.policy_logits(z)[..., :M_T].sum() + m.last_ttt_loss
    opt.zero_grad()
    loss.backward()
    opt.step()
    now = dict(m.named_parameters())
    assert all(torch.equal(now[n], p) for n, p in frozen.items())
    assert all(not torch.equal(now[n], p) for n, p in live.items())


def test_v6_zero_plan_removes_the_whole_nav_head():
    torch.manual_seed(0)
    m = _v6().eval()
    f, v, a, first, mf = _batch(1, 4, seed=10)
    with torch.no_grad():
        z, _ = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
        base = m.policy_logits(z)
        m.zero_plan = True
        z0, _ = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
        zero = m.policy_logits(z0)
        reflex = m.reflex_logits(z0)
        m.zero_plan = False
    assert torch.equal(zero, reflex)  # bias included: no residual, not a constant shift
    assert not torch.equal(base[..., :M_T], zero[..., :M_T])
    assert torch.equal(base[..., M_T:], zero[..., M_T:])


def test_v6_freeze_contracts():
    torch.manual_seed(0)
    m = _v6().eval()
    f, v, a, first, mf = _batch(1, 14, seed=11)
    first[:, 10] = True
    w0_hot, w0_cold = m.mem.W0_hot.reshape(1, -1), m.mem.W0_cold.reshape(1, -1)
    with torch.no_grad():
        _, h = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
        parts = _state_parts(m, h)
        assert not torch.allclose(parts['w_hot'], w0_hot, atol=1e-6)
        assert not torch.allclose(parts['w_cold'], w0_cold, atol=1e-6)
        m.freeze_hot = True
        _, h = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
        parts = _state_parts(m, h)
        assert torch.allclose(parts['w_hot'], w0_hot, atol=1e-6)
        assert not torch.allclose(parts['w_cold'], w0_cold, atol=1e-6)
        m.freeze_hot, m.freeze_cold = False, True
        _, h = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
        parts = _state_parts(m, h)
        assert not torch.allclose(parts['w_hot'], w0_hot, atol=1e-6)
        assert torch.allclose(parts['w_cold'], w0_cold, atol=1e-6)
        assert float(parts['cnt'].max()) == 0.0
        m.frozen_memory = True  # the v5 flag freezes both
        _, h = m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
        parts = _state_parts(m, h)
        assert torch.allclose(parts['w_hot'], w0_hot, atol=1e-6)
        assert torch.allclose(parts['w_cold'], w0_cold, atol=1e-6)


def test_v6_plan_gate_param_group_and_lr_schedule():
    from doomagent.dm.ppo import PPOCfg, policy_param_groups, schedule
    m = _v6()
    groups = policy_param_groups(m, plan_gate_lr_mult=50.0)
    assert len(groups) == 2
    assert {id(p) for p in groups[1]['params']} == {id(m.plan_gate)}
    assert id(m.body[0].weight) in {id(p) for p in groups[0]['params']}
    opt = torch.optim.Adam(groups, lr=1e-5)
    pc = PPOCfg(lr=1e-5, lr_end=1.0, warmup=0, steps=1000)
    lr, _, _, _ = schedule(pc, 0)
    for g in opt.param_groups:
        g['lr'] = lr * g.get('lr_mult', 1.0)
    assert opt.param_groups[1]['lr'] == pytest.approx(lr * 50.0)
    assert opt.param_groups[0]['lr'] == pytest.approx(lr)


def test_v6_save_load_and_warm_start():
    import tempfile

    from doomagent.dm.model import init_from, load_model, save_model

    torch.manual_seed(0)
    m = _v6().eval()
    d = tempfile.mkdtemp(dir='runs/dm')
    try:
        p = os.path.join(d, 'v6.pt')
        save_model(m, p)
        m2 = load_model(p).eval()
        assert getattr(m2, 'arch_version', 0) == 6 and m2.d_hot == 64 and m2.d_cold == 128
        assert m2.d_plan == 128 and m2.mem.chunk == 8
        add = lambda a, b: float((a - b).abs().max())  # noqa: E731
        f, v, a, first, mf = _batch(1, 3, seed=12)
        with torch.no_grad():
            assert add(m.trunk(f, v, prev_actions=a, first=first, match_first=mf)[0],
                       m2.trunk(f, v, prev_actions=a, first=first, match_first=mf)[0]) == 0.0
    finally:
        if os.path.exists(os.path.join(d, 'v6.pt')):
            os.remove(os.path.join(d, 'v6.pt'))
        os.rmdir(d)
    ref = 'runs/dm/fastloop_bc_v5_ep6.pt'
    if not os.path.exists(ref):
        pytest.skip(f'{ref} is not in this checkout')
    v5 = load_model(ref)
    m = FastLoopNetV6(DM, aux=True, spatial=True)
    init_from(m, v5.state_dict())
    assert torch.equal(m.head.weight, v5.head.weight)
    assert torch.equal(m.body[0].weight, v5.body[0].weight)
    assert torch.equal(m.gru.wr.weight, v5.gru.wr.weight)


def test_v6_1050_steps_stay_finite_and_in_range():
    torch.manual_seed(0)
    m = _v6().eval()
    g = torch.Generator().manual_seed(13)
    total, chunk, B = 1050, 32, 1
    h = None
    for s in range(0, total, chunk):
        n = min(chunk, total - s)
        if s in (0, 150, 300, 450, 600, 750, 900):  # drive it through a write burst now and then
            f = torch.full((B, n, DM.stack, DM.height, DM.width), 255, dtype=torch.uint8)
        else:
            f = torch.randint(0, 255, (B, n, DM.stack, DM.height, DM.width), generator=g, dtype=torch.uint8)
        v = torch.rand(B, n, VEC_DIM, generator=g)
        a = torch.stack([torch.randint(0, k, (B, n), generator=g) for k in HEAD_SIZES], -1)
        first = torch.zeros(B, n, dtype=torch.bool)
        first[:, 0] = s % 150 == 0
        mf = torch.zeros(B, n, dtype=torch.bool)
        mf[:, 0] = s % 300 == 0
        with torch.no_grad():
            z, h = m.trunk(f, v, h, first=first, match_first=mf, prev_actions=a)
            logits = m.policy_logits(z)
        assert torch.isfinite(logits).all() and torch.isfinite(h).all()
        d = m.last_diag
        assert 0.85 <= d['alpha_hot'] <= 0.96 and 0.995 <= d['alpha_cold'] <= 0.9995
        assert 0.0 < d['eta_cold'] <= 0.15 + 1e-9  # the cold update-rate cap
    assert math.isfinite(d['w_hot_norm']) and math.isfinite(d['w_cold_norm'])
    assert d['w_hot_norm'] < 1e3 and d['w_cold_norm'] < 4.0 and d['s_cold_norm'] < 1.0


def test_v6_eta_cold_cap_and_legacy_checkpoint():
    from doomagent.dm.model import net_from_state
    torch.manual_seed(0)
    m = _v6()
    assert m.mem.eta_cold_max == pytest.approx(0.15)
    assert abs(m.reset_cold_eta() - 0.075) < 1e-9
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    sd.pop('mem.eta_cold_max_buf')  # v6 checkpoints before the cold fix have no cap buffer
    legacy = net_from_state(sd)
    assert legacy.mem.eta_cold_max == pytest.approx(0.5)


def test_v6_1_no_plan_bias_stepwise_equals_chunked():
    torch.manual_seed(0)
    m = _v6(no_plan_bias=True).eval()
    assert m.plan_nav_head.bias is None and m.planner.readout_proj.bias is None
    B, T = 2, 40
    f, v, a, first, mf = _batch(B, T, seed=21)
    first[:, 17] = True
    first[:, 29] = True
    mf[:, 29] = True
    step, h_step = _run_stepwise(m, f, v, a, first, mf)
    full, h_full = _run_chunks(m, f, v, a, first, mf, [(0, 40)])
    half, h_half = _run_chunks(m, f, v, a, first, mf, [(0, 20), (20, 40)])
    assert float((step - full).abs().max()) < 1e-5 and float((half - full).abs().max()) < 1e-5
    for k, x in _state_parts(m, h_full).items():
        assert float((x - _state_parts(m, h_step)[k]).abs().max()) < 1e-5, k
        assert float((x - _state_parts(m, h_half)[k]).abs().max()) < 1e-5, k


def test_v6_1_vicreg_gradients_stop_at_system1():
    from doomagent.dm.fastloop_v6 import plan_vicreg_loss
    torch.manual_seed(0)
    m = _v6(no_plan_bias=True)
    m.train()
    f, v, a, first, mf = _batch(1, 8, seed=22)
    m.trunk(f, v, prev_actions=a, first=first, match_first=mf)
    lv, ldc = plan_vicreg_loss(m.last_plan_pre)
    _zero(m)
    (lv + ldc).backward()
    assert _grad(m.body[0].weight) == 0 and _grad(m.fc[0].weight) == 0 and _grad(m.gru.wr.weight) == 0
    assert _grad(m.plan_gate) == 0 and _grad(m.plan_nav_head.weight) == 0
    for p in (m.planner.inj_proj.weight, m.l1.proj.weight, m.mem.W0_hot, m.mem.W0_cold,
              m.mem.proj_k_hot.weight, m.proj_z.weight, m.proj_l1.weight):
        assert _grad(p) > 0


def test_v6_1_anti_collapse_contract():
    from doomagent.dm.fastloop_v6 import plan_vicreg_loss
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.full((32, 128), 0.9) + 0.001 * torch.randn(32, 128))
    opt = torch.optim.Adam([p], lr=0.1)
    for _ in range(30):
        lv, ldc = plan_vicreg_loss(p)
        opt.zero_grad()
        (0.10 * lv + 0.10 * ldc).backward()
        opt.step()
    x = p.detach()
    std = float(x.std(dim=0, unbiased=False).mean())
    dc = float(x.mean(dim=0).pow(2).sum() / (x.pow(2).sum(dim=1).mean() + 1e-8))
    assert std >= 0.7 and dc < 0.10


def test_v6_1_save_load_and_bias_detection():
    import tempfile

    from doomagent.dm.model import load_model, net_from_state, save_model
    torch.manual_seed(0)
    m = _v6(no_plan_bias=True).eval()
    assert 'plan_nav_head.bias' not in m.state_dict() and 'planner.readout_proj.bias' not in m.state_dict()
    d = tempfile.mkdtemp(dir='runs/dm')
    try:
        p = os.path.join(d, 'v61.pt')
        save_model(m, p)
        m2 = load_model(p).eval()
        assert m2.no_plan_bias and m2.plan_nav_head.bias is None and m2.planner.readout_proj.bias is None
        f, v, a, first, mf = _batch(1, 3, seed=23)
        with torch.no_grad():
            assert float((m.trunk(f, v, prev_actions=a, first=first, match_first=mf)[0]
                          - m2.trunk(f, v, prev_actions=a, first=first, match_first=mf)[0]).abs().max()) == 0.0
        old = net_from_state({k: t.clone() for k, t in _v6().state_dict().items()})
        assert not old.no_plan_bias and old.plan_nav_head.bias is not None
    finally:
        if os.path.exists(os.path.join(d, 'v61.pt')):
            os.remove(os.path.join(d, 'v61.pt'))
        os.rmdir(d)
