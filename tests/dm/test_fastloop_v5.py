"""FastLoopNet v5: backward compatibility, gradient boundaries, sequential W_t, loop-depth stability."""
import os

import pytest
import torch

from doomagent.dm.actions import HEAD_SIZES, MOVE_MIRROR, N_LOGITS, TURN_MIRROR, VEC_DIM
from doomagent.dm.config import DM
from doomagent.dm.fastloop import FastLoopNet, actions_to_onehot

M_T = HEAD_SIZES[0] + HEAD_SIZES[1]


def _batch(B=2, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, 255, (B, T, DM.stack, DM.height, DM.width), generator=g, dtype=torch.uint8)
    v = torch.rand(B, T, VEC_DIM, generator=g)
    a = torch.stack([torch.randint(0, k, (B, T), generator=g) for k in HEAD_SIZES], -1)
    return f, v, a


def _v5(**kw):
    m = FastLoopNet(DM, decoupled_plan=True, **kw)
    m.train()
    return m


def _zero(m):
    m.zero_grad(set_to_none=True)


def _grad(p):
    return 0.0 if p.grad is None else float(p.grad.abs().sum())


def test_v5_fire_and_weapon_are_isolated_from_the_loop():
    m = _v5()
    f, v, a = _batch()
    z, _ = m.trunk(f, v, prev_actions=a)
    _zero(m)
    logits = m.policy_logits(z)
    (logits[..., M_T:].sum() * 1.0).backward()  # fire and weapon only
    assert _grad(m.body[0].weight) > 0  # the reflex path still learns
    for mod in (m.planner, m.fast_mem):
        assert all(_grad(p) == 0 for p in mod.parameters())
    assert _grad(m.plan_gate) == 0


def test_v5_ttt_loss_trains_only_the_memory():
    m = _v5()
    f, v, a = _batch()
    m.trunk(f, v, prev_actions=a)
    ttt = m.last_ttt_loss
    assert ttt is not None and ttt.requires_grad
    _zero(m)
    ttt.backward()
    assert _grad(m.body[0].weight) == 0 and _grad(m.fc[0].weight) == 0
    for p in (m.fast_mem.W0, m.fast_mem.proj_k.weight, m.fast_mem.gate_alpha.weight, m.fast_mem.gate_eta.weight):
        assert _grad(p) > 0


def test_v5_plan_only_reaches_the_loop():
    m = _v5()
    f, v, a = _batch()
    z, _ = m.trunk(f, v, prev_actions=a)
    _zero(m)
    m.plan_nav_head(z[..., m.hidden:]).sum().backward()
    assert _grad(m.body[0].weight) == 0 and _grad(m.fc[0].weight) == 0
    assert _grad(m.plan_nav_head.weight) > 0
    assert _grad(m.fast_mem.W0) > 0 and _grad(m.plan_gate) > 0


def test_v5_policy_trains_both_systems():
    m = _v5()
    f, v, a = _batch()
    z, _ = m.trunk(f, v, prev_actions=a)
    _zero(m)
    m.policy_logits(z)[..., :M_T].sum().backward()  # move and turn (reflex + nav residual)
    for p in (m.body[0].weight, m.fast_mem.W0, m.plan_gate, m.plan_nav_head.weight, m.planner.inj_proj.weight):
        assert _grad(p) > 0


def test_v5_reflex_head_ignores_zero_plan():
    m = _v5().eval()
    f, v, a = _batch()
    with torch.no_grad():
        z, _ = m.trunk(f, v, prev_actions=a)
        base = m.policy_logits(z)
        m.zero_plan = True
        z0, _ = m.trunk(f, v, prev_actions=a)
        zero = m.policy_logits(z0)
        m.zero_plan = False
    assert torch.equal(base[..., M_T:], zero[..., M_T:])  # fire/weapon untouched by the plan
    assert not torch.equal(base[..., :M_T], zero[..., :M_T])


def test_v5_loop_depth_is_scale_stable():
    m = _v5().eval()
    f, v, a = _batch(B=1, T=4)
    norms = []
    with torch.no_grad():
        for k in (2, 4, 6, 8):
            m.num_loops_eval = k
            z, _ = m.trunk(f, v, prev_actions=a)
            plan = z[..., m.hidden:]
            assert torch.isfinite(plan).all()
            norms.append(float(plan.norm(dim=-1).mean()))
    assert max(norms) < 2.5 * min(norms), norms


def test_v5_ttt_loss_decreases_on_a_fixed_batch():
    torch.manual_seed(0)
    m = _v5()
    f, v, a = _batch(B=1, T=8)
    with torch.no_grad():
        m.trunk(f, v, prev_actions=a)
        before = float(m.last_ttt_loss)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(20):
        opt.zero_grad()
        m.trunk(f, v, prev_actions=a)
        m.last_ttt_loss.backward()
        opt.step()
    with torch.no_grad():
        m.trunk(f, v, prev_actions=a)
        after = float(m.last_ttt_loss)
    assert after < before * 0.5, (before, after)


def test_v5_ttt_target_is_frozen_and_diverse():
    import torch.nn.functional as F
    from doomagent.dm.data import SequentialMatchLoader, expand_frames, match_files

    path = 'data/dm/obs_v4_demo_MAP03'
    if not os.path.isdir(path):
        pytest.skip(f'{path} is not in this checkout')
    ld = SequentialMatchLoader(match_files([path]), seg_len=DM.seg_len, stack=DM.stack, bs=1, seed=0)
    chunk = ld.sample(0, 0, 8, 0)
    b = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in chunk.items()}
    f = expand_frames(b)
    m = _v5()
    assert all(not p.requires_grad for p in m.fast_mem.proj_v.parameters())
    w_before = m.fast_mem.proj_v.weight.detach().clone()
    with torch.no_grad():
        feat = m.encode(f.reshape(-1, *f.shape[2:])).view(f.shape[0], f.shape[1], m.d_vis)
        z = F.layer_norm(feat.detach(), (m.d_vis,))
        v = F.normalize(m.fast_mem.proj_v(z).detach(), dim=-1)
        cos = (v @ v.transpose(1, 2))[0]
        off = (cos.sum() - cos.diag().sum()) / (cos.numel() - cos.shape[0])
        m.trunk(f, b['vec'], prev_actions=b['prev_action'])
        before = float(m.last_ttt_loss)
    assert 0.0 < off < 0.99, f'v_all collapsed: off-diagonal cosine {off:.4f}'

    m.zero_grad(set_to_none=True)
    m.trunk(f, b['vec'], prev_actions=b['prev_action'])
    m.last_ttt_loss.backward()
    assert m.fast_mem.proj_v.weight.grad is None and m.fast_mem.proj_v.bias.grad is None

    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(20):
        opt.zero_grad()
        m.trunk(f, b['vec'], prev_actions=b['prev_action'])
        m.last_ttt_loss.backward()
        opt.step()
    assert torch.equal(m.fast_mem.proj_v.weight.detach(), w_before)  # the target projection never moves
    with torch.no_grad():
        m.trunk(f, b['vec'], prev_actions=b['prev_action'])
        after = float(m.last_ttt_loss)
    assert before * 0.5 > after > 1e-5, (before, after)


def test_v5_init_from_v3_with_new_d_fast():
    from doomagent.dm.model import init_from, load_model
    path = 'runs/dm/fastloop_dagger_v3.pt'
    if not os.path.exists(path):
        pytest.skip(f'{path} is not in this checkout')
    ref = load_model(path)
    m = FastLoopNet(DM, aux=True, spatial=True, d_fast=128, decoupled_plan=True)
    init_from(m, ref.state_dict())
    assert m.fast_mem.W0.shape == (1, 128, 128)
    assert all(not p.requires_grad for p in m.fast_mem.proj_v.parameters())
    assert torch.equal(m.head.weight, ref.head.weight[:, :m.hidden])  # CNN/GRU/head warm-start, memory fresh
    assert m.spatial.in_features == m.hidden + m.d_fast


def test_v5_save_load_roundtrip(tmp_path):
    from doomagent.dm.model import load_model, save_model
    m = _v5(aux=True, spatial=True)
    save_model(m, tmp_path / 'v5.pt')
    m2 = load_model(tmp_path / 'v5.pt')
    assert m2.decoupled_plan and m2.plan_gate_on
    assert m2.head.in_features == m.hidden and m2.plan_nav_head.out_features == M_T
    assert isinstance(m2.planner.norm_loop.weight, torch.nn.Parameter)


@pytest.mark.parametrize('path,gate,decoupled', [
    ('runs/dm/fastloop_ppo_v3b/best.pt', False, False),
    ('runs/dm/fastloop_bc_v4.pt', True, False),
])
def test_old_checkpoints_still_load(path, gate, decoupled):
    if not os.path.exists(path):
        pytest.skip(f'{path} is not in this checkout')
    from doomagent.dm.model import load_model
    m = load_model(path).eval()
    assert getattr(m, 'arch', None) == 'fastloop'
    assert m.plan_gate_on is gate and m.decoupled_plan is decoupled
    f, v, a = _batch(B=1, T=2)
    with torch.no_grad():
        logits, _ = m(f, v, prev_actions=a)
    assert torch.isfinite(logits).all() and logits.shape[-1] == N_LOGITS


def test_v5_init_from_v4_slices_the_surprise_column():
    from doomagent.dm.model import init_from
    v4 = FastLoopNet(DM, aux=True, spatial=True, plan_gate_on=True)
    v5 = FastLoopNet(DM, aux=True, spatial=True, decoupled_plan=True)
    init_from(v5, v4.state_dict())
    assert v5.head.weight.shape == (N_LOGITS, v5.hidden)
    assert torch.equal(v5.head.weight, v4.head.weight[:, :v5.hidden])
    assert v5.spatial.in_features == v5.hidden + v5.d_fast
    assert torch.equal(v5.spatial.weight, v4.spatial.weight[:, :v5.hidden + v5.d_fast])


DEMO = 'data/dm/r0/ep_base_30000.npz'


def _loader():
    from doomagent.dm.data import SequentialMatchLoader
    if not os.path.exists(DEMO):
        pytest.skip(f'{DEMO} is not in this checkout')
    return SequentialMatchLoader([DEMO], seg_len=DM.seg_len, stack=DM.stack, bs=1, seed=0)


def test_sequential_loader_tiles_the_match_and_carries_prev_action():
    ld = _loader()
    ep = ld.eps[0]
    c0, c1 = ld._chunk(0, 0, False), ld._chunk(0, 1, False)
    assert c0['match_first'][0] and not c0['match_first'][1:].any()
    assert not c1['match_first'].any()
    assert torch.equal(c0['action'][:32], torch.as_tensor(ep['actions'][:32]))
    assert torch.equal(c1['action'][:32], torch.as_tensor(ep['actions'][32:64]))
    assert torch.equal(c1['prev_action'][0], torch.as_tensor(ep['executed'][31]))
    assert torch.equal(c0['first'], torch.as_tensor(ep['first'][:32]))


def test_sequential_loader_prev_action_uses_executed():
    ld = _loader()
    ep = ld.eps[0]
    s = next(i for i in range(1, len(ep['actions']))
             if not (ep['executed'][i - 1] == ep['actions'][i - 1]).all())
    c = ld.sample(0, s, s + 1, s)
    assert torch.equal(c['prev_action'][0], torch.as_tensor(ep['executed'][s - 1]))
    assert torch.equal(c['action'][0], torch.as_tensor(ep['actions'][s]))


def test_v5_wt_anchors_to_w0_when_alpha_is_low():
    from doomagent.dm.fastloop import FastWeightMemory
    torch.manual_seed(0)
    mem = FastWeightMemory(d_vis=32, d_fast=16, action_dim=8, anchor_w0=True)
    with torch.no_grad():
        mem.gate_alpha.weight.zero_()
        mem.gate_alpha.bias.fill_(-100.0)
        mem.gate_eta.weight.zero_()
        mem.gate_eta.bias.fill_(-100.0)
    B = 2
    W = torch.randn(B, 16, 16) * 2
    zp, ap, zc, done = torch.randn(B, 32), torch.randn(B, 8), torch.randn(B, 32), torch.zeros(B)
    for _ in range(20):
        W, _, _ = mem.step(W, zp, ap, zc, done)
    assert W.flatten(1).norm(dim=-1).min() >= 0.5 * mem.W0.flatten().norm()
    assert torch.allclose(W, mem.W0.expand(B, -1, -1), atol=1e-5)


def test_sequential_loader_flips_every_chunk_of_a_match():
    ld = _loader()
    chunks = list(ld.epoch(seed=3))
    assert len(chunks) == ld._n_chunks(0)
    flipped = []
    for c, batch in enumerate(chunks):
        plain = ld._chunk(0, c, False)
        flipped.append(bool(torch.equal(batch['uframes'][0], torch.flip(plain['uframes'], dims=[-1]))))
        if flipped[-1]:  # the action mirrors with the frames
            want = plain['action'].clone()
            want[:, 0] = torch.tensor(MOVE_MIRROR)[want[:, 0]]
            want[:, 1] = torch.tensor(TURN_MIRROR)[want[:, 1]]
            assert torch.equal(batch['action'][0], want)
    assert all(flipped) or not any(flipped), flipped


def test_sequential_loader_weights_give_occurrences():
    from doomagent.dm.data import SequentialMatchLoader
    if not os.path.exists(DEMO):
        pytest.skip(f'{DEMO} is not in this checkout')
    demo2 = 'data/dm/obs_v4_demo_MAP03/ep_newmap_MAP03_30000.npz'
    if not os.path.exists(demo2):
        pytest.skip(f'{demo2} is not in this checkout')
    ld = SequentialMatchLoader([DEMO, demo2], bs=1, dir_weights={'data/dm/r0': 1.0, 'data/dm/obs_v4_demo_MAP03': 9.0})
    assert ld.schedule.count(0) == 1 and ld.schedule.count(1) == 9


def test_sequential_loader_release_drops_frame_maps():
    ld = _loader()
    ld._chunk(0, 0, False)
    assert ld._mm
    ld.release()
    assert not ld._mm


def test_sequential_loader_releases_a_finished_group():
    ld = _loader()
    list(ld.epoch(1))
    assert not ld._mm


def test_v5_wt_persists_across_chunks_and_skips_respawns():
    from doomagent.dm.data import expand_frames
    ld = _loader()
    m = FastLoopNet(DM, decoupled_plan=True).eval()
    ep = ld.eps[0]

    def parts(c):
        b = {k: v[None] for k, v in c.items() if torch.is_tensor(v)}
        return expand_frames(b), b['vec'], b['action'], b['first'], b['match_first'], b['prev_action']

    def w_of(h):
        return h[0, :, m.hidden:m.hidden + m.d_fast * m.d_fast].clone()

    with torch.no_grad():
        f0, v0, a0, fi0, mf0, pa0 = parts(ld._chunk(0, 0, False))
        _, h1 = m.trunk(f0, v0, None, first=fi0, match_first=mf0, prev_actions=pa0)
        f1, v1, a1, fi1, mf1, pa1 = parts(ld._chunk(0, 1, False))
        _, h2 = m.trunk(f1, v1, h1, first=fi1, match_first=mf1, prev_actions=pa1)
    w0 = m.fast_mem.W0.reshape(1, -1)
    w1, w2 = w_of(h1), w_of(h2)
    assert not torch.allclose(w1, w0, atol=1e-6)  # the first chunk updated W_t
    assert not torch.allclose(w2, w1, atol=1e-6)  # the carry keeps updating it, not resetting it

    # a real respawn inside a chunk: first=1, match_first=0 must leave W_t untouched at that step
    first = ep['first']
    js = [j for j in range(1, len(first)) if first[j]]
    if js:
        j = js[0]
        c = j // DM.seg_len
        t = j % DM.seg_len
        with torch.no_grad():
            h = None
            for k in range(c):
                f, v, a, fi, mf, pa = parts(ld._chunk(0, k, False))
                _, h = m.trunk(f, v, h, first=fi, match_first=mf, prev_actions=pa)
            f, v, a, fi, mf, pa = parts(ld._chunk(0, c, False))
            feat = m.encode(f.reshape(-1, *f.shape[2:])).view(f.shape[0], f.shape[1], m.d_vis)
            _, _, (h1d, w, zp, ap), _ = (None, None, m._unpack_state(h, 1, 'cpu'), None)
            W_all, _, _, _ = m.fast_mem.forward_seq(feat, actions_to_onehot(pa), fi, mf, state=(w, zp))
        before = W_all[0, t - 1] if t > 0 else w
        assert torch.allclose(W_all[0, t], before, atol=1e-6)
        assert not torch.allclose(W_all[0, t], m.fast_mem.W0[0], atol=1e-6)
