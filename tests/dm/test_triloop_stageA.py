"""Stage A TRILOOP assembly contracts: 3-pass heterogeneous loop, proximity tokens,
static write coefficients, backward compatibility, auto-detect roundtrip."""
import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.model import net_from_state
from doomagent.dm.proximity import bearing_offsets


def _frames(B=1, T=2):
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, (B, T, DM.stack, DM.height, DM.width), dtype=torch.uint8, generator=g)


def test_triloop_forward_shapes_and_eval_determinism():
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    fr, vec = _frames(), torch.zeros(1, 2, 22)
    with torch.no_grad():
        lg1, _ = m(fr, vec)
        lg2, _ = m(fr, vec)
    assert lg1.shape[0] == 1 and lg1.shape[1] == 2
    assert torch.equal(lg1, lg2)  # train-only noise off at eval: byte-identical


def test_triloop_k_fixed_3_and_coefs_receive_grads():
    m = CorticalLoop(DM, loop_variant='triloop')
    assert m.gates_off is True  # §4 ablation verdict: static gates off by default
    m.gates_off = False          # re-enable to verify coef wiring still gradients
    m.train()
    lg, _ = m(_frames(), torch.zeros(1, 2, 22), num_loops=8)
    lg.sum().backward()
    assert m.pass_coefs.grad is not None and torch.all(torch.isfinite(m.pass_coefs.grad))
    # per-pass readouts collected: exactly 3 passes despite num_loops=8 request
    assert m.last_p_pre_all is not None and m.last_p_pre_all.shape[2] == 3
    assert m.proximity.conv[0].weight.grad is not None


def test_prox_tokenize_flip_consistency():
    import torch.nn.functional as F
    m = CorticalLoop(DM, loop_variant='triloop')
    depth = torch.tensor([[100.0 * (i + 1) for i in range(16)]])
    conf = torch.full_like(depth, 2.0)
    tok = m.prox_tokenize(depth, conf)
    feat = tok - m.prox_bearing_emb
    # wiring pin: features are [std_logdepth, conf_prob, cos, sin] through shared MLP
    std_log = (torch.log(depth.clamp(1.0, 1024.0)) - m.prox_log_mean) / m.prox_log_std
    feats = torch.stack([std_log, torch.sigmoid(conf),
                         m.prox_cos.view(1, 16).expand_as(depth),
                         m.prox_sin.view(1, 16).expand_as(depth)], dim=-1)
    expect = m.prox_out(F.silu(m.prox_in(feats)))
    assert torch.allclose(feat, expect, atol=1e-6)
    # mirrored inputs: sin flips sign (physical), cos is symmetric -> tokens stay consistent
    tok_r = m.prox_tokenize(depth.flip(-1), conf.flip(-1))
    feat_r = tok_r - m.prox_bearing_emb
    feats_r = torch.stack([std_log.flip(-1), torch.sigmoid(conf).flip(-1),
                           m.prox_cos.view(1, 16).expand_as(depth),
                           m.prox_sin.view(1, 16).expand_as(depth)], dim=-1)
    assert torch.allclose(feat_r, m.prox_out(F.silu(m.prox_in(feats_r))), atol=1e-6)
    sin = torch.sin(torch.tensor(bearing_offsets(), dtype=torch.float32) * (np.pi / 180.0))
    assert sin[0] > 0.6 and sin[-1] < -0.6  # leftmost bearing is heading+ side


def test_triloop_cache_path_without_prox_does_not_crash():
    # B1 repro (minimax audit): pass_coefs indexing must not fire when prox absent
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    z0 = torch.zeros(1, 2, 96, 6, 8)
    m0 = torch.zeros(1, 2, 32, 6, 8)
    with torch.no_grad():
        p_pre, _, _, _, _, _ = m.encode_s2_from_cache(z0, m0)
    assert p_pre.shape == (1, 2, 128)


def test_triloop_train_noise_varies_per_call_eval_deterministic():
    # NOTE: fresh-model w_nav is zero-init, so compare p_pre (noise enters there),
    # not final logits (which would be noise-blind until w_nav trains).
    m = CorticalLoop(DM, loop_variant='triloop')
    m.train()
    fr, vec = _frames(), torch.zeros(1, 2, 22)
    p1 = m.encode_trunk(fr, vec)[1]
    p2 = m.encode_trunk(fr, vec)[1]
    assert not torch.allclose(p1, p2)  # seeded train noise differs per call


def test_triloop_branch_independence_and_modes():
    # Owner independence ruling: prox readout must not depend on vision inputs and
    # vice versa (shared memory READ weights only; separate hot/cold per branch).
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    z0 = torch.zeros(1, 2, 96, 6, 8)
    m0 = torch.zeros(1, 2, 32, 6, 8)
    prox = (torch.full((1, 2, 16), 300.0), torch.zeros(1, 2, 16))
    prox2 = (torch.full((1, 2, 16), 900.0), torch.ones(1, 2, 16))
    with torch.no_grad():
        m.encode_s2_from_cache(z0, m0, prox=prox)
        rp1 = m.last_p_pre_all[0, 0, 1].clone()   # prox branch readout
        rv1 = m.last_p_pre_all[0, 0, 0].clone()   # vision branch readout
        # change vision inputs only -> prox readout identical, vision readout changes
        m.encode_s2_from_cache(z0 + 3.0, m0 + 1.0, prox=prox)
        assert torch.allclose(m.last_p_pre_all[0, 0, 1], rp1, atol=1e-5)
        assert not torch.allclose(m.last_p_pre_all[0, 0, 0], rv1, atol=1e-5)
        # change prox inputs only -> vision readout identical, prox changes
        m.encode_s2_from_cache(z0, m0, prox=prox2)
        assert torch.allclose(m.last_p_pre_all[0, 0, 0], rv1, atol=1e-5)
        assert not torch.allclose(m.last_p_pre_all[0, 0, 1], rp1, atol=1e-5)
        # ablation modes run
        p_off = m.encode_s2_from_cache(z0, m0, prox=prox, branch_off='prox')[0]
        p_voff = m.encode_s2_from_cache(z0, m0, prox=prox, branch_off='vision')[0]
        p_none = m.encode_s2_from_cache(z0, m0)[0]
    assert p_off.shape == p_voff.shape == p_none.shape


def test_triloop_branch_grads_and_h3_zero_init():
    m = CorticalLoop(DM, loop_variant='triloop')
    assert float(m.loop.h3_out.weight.abs().sum()) == 0.0  # residual-form soft start
    m.train()
    z0 = torch.zeros(1, 2, 96, 6, 8)
    m0 = torch.zeros(1, 2, 32, 6, 8)
    prox = (torch.full((1, 2, 16), 300.0), torch.zeros(1, 2, 16))
    p_full, *_ = m.encode_s2_from_cache(z0, m0, prox=prox)
    p_full.sum().backward()
    assert m.loop.h3_in.weight.grad is not None
    assert m.loop.vision_readout.weight.grad is not None
    assert m.loop.prox_readout.weight.grad is not None
    assert m.mem_p.proj_k_hot.weight.grad is not None  # prox memory learns its own stream


def test_branch_dropout_masks_per_row():
    m = CorticalLoop(DM, loop_variant='triloop')
    m.branch_drop_p = 1.0  # every row drops exactly one branch (mutually exclusive)
    m.train()
    z0 = torch.zeros(2, 3, 96, 6, 8)
    m0 = torch.zeros(2, 3, 32, 6, 8)
    prox = (torch.full((2, 3, 16), 300.0), torch.zeros(2, 3, 16))
    m.encode_s2_from_cache(z0, m0, prox=prox)
    kv, kp = m.loop._last_branch_mask
    assert kv.shape == (6,) and kp.shape == (6,)
    assert torch.equal(kv | kp, torch.ones(6, dtype=torch.bool))
    assert not (kv & kp).any()


def test_stuck_counter_semantics():
    # v2 signal: EMA log prox-depth vs 17-step-oldest EMA. Constant depth + forward
    # commands -> blocked increments; stay HOLDS (anti-hacking); depth ramp (progress)
    # resets after 3 consecutive progress steps; counter carried in state.
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    prox = (torch.full((1, 8, 16), 300.0), torch.zeros(1, 8, 16))
    z0 = torch.zeros(1, 8, 96, 6, 8)
    m0 = torch.zeros(1, 8, 32, 6, 8)
    fwd = torch.zeros(1, 8, 4, dtype=torch.int64); fwd[..., 0] = 1
    with torch.no_grad():
        _, st1, *_ = m.encode_s2_from_cache(z0, m0, prev_actions=fwd, prox=prox)
        assert float(st1.stk_cnt[0]) >= 6.0  # t0 reset, then blocked steps accrue
        stay = torch.zeros(1, 4, 4, dtype=torch.int64)
        _, st2, *_ = m.encode_s2_from_cache(z0[:, :4], m0[:, :4], state=st1,
                                            prev_actions=stay, prox=(prox[0][:, :4], prox[1][:, :4]))
        assert float(st2.stk_cnt[0]) == float(st1.stk_cnt[0])  # stay holds, no reset
        ramp = torch.tensor([300.0 * (1.6 ** i) for i in range(6)]).view(1, 6, 1).expand(1, 6, 16).contiguous()
        _, st3, *_ = m.encode_s2_from_cache(z0[:, :6], m0[:, :6], state=st2,
                                            prev_actions=fwd[:, :6],
                                            prox=(ramp, prox[1][:, :6]))
        assert float(st3.stk_cnt[0]) == 0.0  # progress streak resets


def test_onboard_escape_engages_and_writes_prev_action():
    # DMAgent escape: constant frames + forced forward policy -> stk_cnt grows ->
    # latch engages -> MOVE replaced by seeded escape moves; _prev_action == executed.
    import torch as _t
    from doomagent.dm.agent import DMAgent
    _t.manual_seed(0)
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    with _t.no_grad():
        m.head_move.bias.zero_()
        m.head_move.bias[1] = 10.0  # always argmax FORWARD
        m.head_fire.bias.fill_(-10.0)
        m.head_fire.bias[0] = 10.0  # never fire (fire veto would block the latch)
    ag = DMAgent(m, escape=True)
    fr = _t.zeros(4, DM.height, DM.width, dtype=_t.uint8)
    vec = _t.zeros(22)
    acts = []
    for i in range(24):
        acts.append(ag.act(fr, vec, first=(i == 0)))
    assert ag._esc_latched or any(a[0] in (2, 3, 4, 5, 6) for a in acts[12:]), acts
    assert int(ag._prev_action.flatten()[0]) == acts[-1][0]


def test_nav_heads_unfreeze_keeps_combat_frozen():
    from doomagent.dm.ppo import partial_unfreeze_system1
    m = CorticalLoop(DM, loop_variant='triloop', spatial_map_on=True)
    partial_unfreeze_system1(m, 'nav_heads', unfreeze_s2=True)
    g = lambda mod: any(p.requires_grad for p in mod.parameters())  # noqa: E731
    for nm in ('head_move', 'head_turn', 'w_nav', 'loop', 'map_mem', 'w_map', 'value_head'):
        assert g(getattr(m, nm)), nm
    for nm in ('head_fire', 'head_weapon', 'backbone', 'aim_strip', 'swa', 'proximity', 'trk_res', 'aim_res',
               'route_proj', 'prox_in', 'prox_out'):
        assert not g(getattr(m, nm)), nm


def test_osc_latch_catches_strafe_oscillation_with_fire():
    # 80010 blind spot: alternating strafe_left/right + turn=0 + continuous fire never hits
    # stay/stk triggers; osc_latch must latch with fire and unlatch when the pattern breaks.
    import torch as _t
    from doomagent.dm.agent import DMAgent
    _t.manual_seed(0)
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    ag = DMAgent(m, escape=True, osc_latch_k=4)
    for i in range(4):
        ag._osc_update((3 if i % 2 == 0 else 4, 0, 1, 0))
    assert ag._esc_latched and ag._esc_source == 'osc' and ag.esc_latch_count == 1
    assert ag._esc_apply((3, 0, 1, 0))[0] in (1, 2, 3, 4, 5, 6)
    ag._osc_update((1, 0, 1, 0))
    assert not ag._esc_latched and ag._esc_source is None
    ag2 = DMAgent(m, escape=True, osc_latch_k=0)
    for i in range(8):
        ag2._osc_update((3 if i % 2 == 0 else 4, 0, 1, 0))
    assert not ag2._esc_latched  # old/off mode unchanged


def test_route_decode_inert_at_init_and_move_only():
    # R1: route_proj zero-init -> decode unchanged; randomizing it moves MOVE only.
    from doomagent.dm.actions import HEAD_SIZES
    torch.manual_seed(0)
    m = CorticalLoop(DM, loop_variant='triloop').eval()
    h = torch.randn(1, 2, 384)
    p = torch.randn(1, 2, 128)
    ma = torch.zeros(1, 2, dtype=torch.long)
    with torch.no_grad():
        base = m.decode_logits(h, p_pre=p, move_actions=ma)
        m.route_proj.weight.normal_(0, 0.5)
        routed = m.decode_logits(h, p_pre=p, move_actions=ma)
    nm = HEAD_SIZES[0]
    assert torch.allclose(base[..., nm:], routed[..., nm:])       # turn/fire/weapon untouched
    assert not torch.allclose(base[..., :nm], routed[..., :nm])  # move shifted


def test_triloop_state_roundtrip_autodetect():
    m = CorticalLoop(DM, loop_variant='triloop')
    m2 = net_from_state(m.state_dict(), DM)
    assert getattr(m2, 'loop_variant', None) == 'triloop'
    m3 = net_from_state(CorticalLoop(DM).state_dict(), DM)
    assert getattr(m3, 'loop_variant', 'none') == 'none'  # older ckpts unchanged


def test_lora_init_parity_and_freeze():
    from doomagent.dm.corticalloop import AimStrip, CorticalLoop
    from doomagent.dm.model import net_from_state
    from doomagent.dm.ppo import partial_unfreeze_system1
    torch.manual_seed(0)
    a = AimStrip(lora_r=0)
    b = AimStrip(lora_r=8)
    b.load_state_dict(a.state_dict(), strict=False)
    x = torch.randn(2, 96, 30, 40)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x))              # zero B -> exact base output at init
    m = CorticalLoop(DM, loop_variant='triloop', spatial_map_on=True, lora_r=8)
    assert m.swa.w_q_lora_B.abs().max() == 0.0 and m.aim_strip.lora_B.abs().max() == 0.0
    assert net_from_state(m.state_dict(), DM).lora_r == 8
    partial_unfreeze_system1(m, 'lora')
    tr = [n for n, p in m.named_parameters() if p.requires_grad]
    assert tr and all('lora' in n or n.startswith('value_head.') for n in tr)
    assert any(n.startswith('swa.w_q_lora_') for n in tr) and 'aim_strip.lora_A' in tr
    assert not m.head_move.weight.requires_grad and not m.head_fire.weight.requires_grad
