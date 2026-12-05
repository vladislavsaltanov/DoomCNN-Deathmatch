"""Unit, sanity, memory-persistence, latency, and VRAM tests for FastLoop."""
import time

import pytest
import torch

from doomagent.dm.actions import HEAD_SIZES, N_LOGITS, VEC_DIM
from doomagent.dm.config import DM
from doomagent.dm.fastloop import FastLoopNet, FastWeightMemory, LoopedFastWeightPlanner


def _rand_batch(B, T, device='cpu', seed=0):
    g = torch.Generator().manual_seed(seed)
    frames = torch.randint(0, 255, (B, T, DM.stack, DM.height, DM.width), generator=g, dtype=torch.uint8).to(device)
    vec = torch.rand(B, T, VEC_DIM, generator=g).to(device)
    actions = torch.stack([torch.randint(0, k, (B, T), generator=g) for k in HEAD_SIZES], -1).to(device)
    return frames, vec, actions


def test_fastloop_shapes_sequence_and_step():
    m = FastLoopNet(DM).eval()
    f, v, a = _rand_batch(4, 16)
    logits, h_out = m(f, v, prev_actions=a)
    assert logits.shape == (4, 16, N_LOGITS)
    assert h_out.shape == (1, 4, m.state_size)

    f1, v1, a1 = _rand_batch(4, 1)
    lg1, h1 = m(f1, v1, h_out, first=torch.zeros(4, 1, dtype=torch.bool),
                match_first=torch.zeros(4, 1, dtype=torch.bool), prev_actions=a1)
    assert lg1.shape == (4, 1, N_LOGITS)
    assert h1.shape == (1, 4, m.state_size)


def test_fast_weight_reset_and_respawn_preservation():
    torch.manual_seed(0)
    mem = FastWeightMemory(d_vis=64, d_fast=32, action_dim=8)
    B = 3
    W_dirty = torch.randn(B, 32, 32)
    z_prev, a_prev, z_curr = torch.randn(B, 64), torch.randn(B, 8), torch.randn(B, 64)

    # 1. done_t=1 (new match): exact reset to W0 (< 1e-6) and surprise == 0
    done = torch.tensor([1.0, 0.0, 1.0])
    W_new, surprise, _ = mem.step(W_dirty, z_prev, a_prev, z_curr, done)
    assert torch.allclose(W_new[0], mem.W0[0], atol=1e-6)
    assert torch.allclose(W_new[2], mem.W0[0], atol=1e-6)
    assert surprise[0].item() == 0.0 and surprise[2].item() == 0.0
    assert not torch.allclose(W_new[1], mem.W0[0], atol=1e-4)

    # 2. Respawn inside same match (first=1, match_first=0): W_t preserved, surprise == 0
    m = FastLoopNet(DM).eval()
    f, v, a = _rand_batch(2, 4)
    first = torch.tensor([[True, False, True, False], [True, False, False, False]])
    match_first = torch.tensor([[True, False, False, False], [True, False, False, False]])
    with torch.no_grad():
        feat = m.encode(f.reshape(-1, *f.shape[2:])).view(2, 4, 512)
        from doomagent.dm.fastloop import actions_to_onehot
        W_all, surp, _, _ = m.fast_mem.forward_seq(feat, actions_to_onehot(a), first, match_first)
    # Row 0 tick 2 is a respawn: W_2 must equal W_1 exactly and surprise_2 == 0
    assert torch.allclose(W_all[0, 2], W_all[0, 1], atol=1e-6)
    assert surp[0, 2].item() == 0.0
    # Tick 0 (match_first=1) must equal W0 exactly
    assert torch.allclose(W_all[0, 0], m.fast_mem.W0[0], atol=1e-6)


def test_fast_weight_norm_stability_500_steps():
    torch.manual_seed(1)
    mem = FastWeightMemory(d_vis=512, d_fast=64, action_dim=N_LOGITS)
    B = 2
    W = mem.W0.detach().expand(B, -1, -1).clone()
    z_prev = torch.randn(B, 512)
    done = torch.zeros(B)
    norms = []
    for _ in range(500):
        z_curr = torch.randn(B, 512)
        a_prev = torch.randn(B, N_LOGITS)
        W, s, _ = mem.step(W, z_prev, a_prev, z_curr, done)
        assert torch.isfinite(W).all() and torch.isfinite(s).all()
        norms.append(W.flatten(1).norm(dim=-1).max().item())
        z_prev = z_curr
    assert max(norms) < 100.0, f'norm exploded: {max(norms)}'


def test_memory_sanity_repeated_pattern_reduces_surprise():
    torch.manual_seed(2)
    mem = FastWeightMemory(d_vis=128, d_fast=64, action_dim=16)
    z_A = torch.randn(1, 128)
    a_0 = torch.randn(1, 16)
    z_B = torch.randn(1, 128)
    W = mem.W0.detach().clone()
    done = torch.zeros(1)
    surprises = []
    for _ in range(10):
        W, s, _ = mem.step(W, z_A, a_0, z_B, done)
        surprises.append(s.item())
    assert all(surprises[i + 1] <= surprises[i] + 1e-6 for i in range(len(surprises) - 1)), surprises
    assert surprises[-1] * 2.0 <= surprises[0], f'surprise did not halve: {surprises[0]} -> {surprises[-1]}'


def test_planner_supports_dynamic_eval_loops():
    torch.manual_seed(3)
    p = LoopedFastWeightPlanner(d_fast=64, n_branches=8, n_heads=4, num_loops=4).eval()
    z = torch.randn(4, 64)
    W = torch.randn(4, 64, 64) * 0.1
    s = torch.rand(4, 1)
    out1 = p(z, W, s, num_loops=1)
    out4 = p(z, W, s, num_loops=4)
    out6 = p(z, W, s, num_loops=6)
    assert out1.shape == out4.shape == out6.shape == (4, 64)
    assert not torch.allclose(out1, out6)


def test_cuda_latency_and_vram_budget():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for latency/VRAM benchmark')
    dev = 'cuda'
    torch.backends.cudnn.benchmark = False  # other tests enable it; the memory budget is measured with one algorithm
    m = FastLoopNet(DM, aux=True, spatial=True).to(dev)
    m.eval()

    lat = {}
    for B in (6, 16):
        f, v, a = _rand_batch(B, 1, device=dev)
        h = m.init_state(B, device=dev)
        first = torch.zeros(B, 1, dtype=torch.bool, device=dev)
        # Warmup
        for _ in range(5):
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _, h = m(f, v, h, first=first, match_first=first, prev_actions=a)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _, h = m(f, v, h, first=first, match_first=first, prev_actions=a)
        torch.cuda.synchronize()
        lat[B] = (time.perf_counter() - t0) * 1000.0 / iters

    # Training peak VRAM at B=16, T=32, K=4 with AMP BF16
    m.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()  # other tests may hold live tensors; measure this test's own peak
    f, v, a = _rand_batch(16, 32, device=dev)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits, _, _ = m.forward_aux(f, v, prev_actions=a)
        loss = logits.pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    peak_gb = (torch.cuda.max_memory_allocated() - base) / 1e9
    print(f'\n[FastLoop Bench] step B=6: {lat[6]:.2f} ms | B=16: {lat[16]:.2f} ms | train peak VRAM (B=16,T=32,K=4): {peak_gb:.3f} GB')
    assert peak_gb < 3.0, f'VRAM exceeded 3.0 GB: {peak_gb:.3f} GB'


def test_save_load_and_agent_respawn_preservation(tmp_path):
    from doomagent.dm.agent import DMAgent
    from doomagent.dm.model import load_model, save_model
    m = FastLoopNet(DM, aux=True, spatial=True).eval()
    p = tmp_path / 'fl.pt'
    save_model(m, p)
    m2 = load_model(p).eval()
    assert getattr(m2, 'arch', None) == 'fastloop'

    agent = DMAgent(m2)
    f, v, _ = _rand_batch(1, 3)
    # Match start (first=True)
    agent.act(f[0, 0].numpy(), v[0, 0].numpy(), True)
    w_after_0 = agent.h[0, :, m2.hidden:m2.hidden + m2.d_fast * m2.d_fast].clone()
    assert torch.allclose(w_after_0, m2.fast_mem.W0.reshape(1, -1), atol=1e-6)
    # Normal step updates W_t
    agent.act(f[0, 1].numpy(), v[0, 1].numpy(), False)
    w_after_1 = agent.h[0, :, m2.hidden:m2.hidden + m2.d_fast * m2.d_fast].clone()
    assert not torch.allclose(w_after_1, w_after_0, atol=1e-5)
    # Respawn inside same match (first=True): W_t preserved, h_1d zeroed
    agent.act(f[0, 2].numpy(), v[0, 2].numpy(), True)
    w_after_2 = agent.h[0, :, m2.hidden:m2.hidden + m2.d_fast * m2.d_fast].clone()
    assert torch.allclose(w_after_2, w_after_1, atol=1e-6)
    # New match reset() -> next step resets W_t -> W0
    agent.reset()
    agent.act(f[0, 0].numpy(), v[0, 0].numpy(), True)
    w_after_reset = agent.h[0, :, m2.hidden:m2.hidden + m2.d_fast * m2.d_fast].clone()
    assert torch.allclose(w_after_reset, m2.fast_mem.W0.reshape(1, -1), atol=1e-6)


def test_eval_ablations_freeze_memory_and_reset_on_death():
    from doomagent.dm.agent import DMAgent
    torch.manual_seed(0)
    m = FastLoopNet(DM).eval()
    f, v, _ = _rand_batch(1, 3)
    w0 = m.fast_mem.W0.reshape(1, -1)
    frozen = DMAgent(m, frozen_memory=True)
    frozen.act(f[0, 0].numpy(), v[0, 0].numpy(), True)
    frozen.act(f[0, 1].numpy(), v[0, 1].numpy(), False)
    w = frozen.h[0, :, m.hidden:m.hidden + m.d_fast * m.d_fast]
    assert torch.allclose(w, w0, atol=1e-6)  # frozen TTT: W_t stays W0
    m2 = FastLoopNet(DM).eval()
    w0_2 = m2.fast_mem.W0.reshape(1, -1)
    reset = DMAgent(m2, reset_on_death=True)
    reset.act(f[0, 0].numpy(), v[0, 0].numpy(), True)
    reset.act(f[0, 1].numpy(), v[0, 1].numpy(), False)
    w = reset.h[0, :, m2.hidden:m2.hidden + m2.d_fast * m2.d_fast]
    assert not torch.allclose(w, w0_2, atol=1e-5)  # live W_t moves
    reset.act(f[0, 2].numpy(), v[0, 2].numpy(), True)  # death -> W_t = W0
    w = reset.h[0, :, m2.hidden:m2.hidden + m2.d_fast * m2.d_fast]
    assert torch.allclose(w, w0_2, atol=1e-6)


def test_plan_gate_drop_and_old_checkpoint(tmp_path):
    from doomagent.dm.model import load_model, save_model
    old = FastLoopNet(DM).eval()
    save_model(old, tmp_path / 'old.pt')
    m_old = load_model(tmp_path / 'old.pt').eval()
    assert not m_old.plan_gate_on  # v3/v3b checkpoints keep the old graph

    m = FastLoopNet(DM, plan_gate_on=True)
    assert m.plan_gate_on and m.plan_gate.shape == (m.d_fast,)
    assert torch.allclose(m.plan_gate, torch.full((m.d_fast,), -2.0))
    assert 0.11 < torch.sigmoid(m.plan_gate).mean().item() < 0.13
    f, v, a = _rand_batch(8, 4)
    m.train()
    m.plan_drop = 0.35
    logits, _ = m(f, v, prev_actions=a)
    logits.float().sum().backward()
    assert m.plan_gate.grad is not None and m.plan_gate.grad.abs().sum() > 0
    assert m.fast_mem.W0.grad is not None and m.body[0].weight.grad is not None
    m.zero_grad(set_to_none=True)
    m.plan_drop = 0.0
    logits2, _ = m(f, v, prev_actions=a)
    assert torch.isfinite(logits2).all()
    save_model(m, tmp_path / 'new.pt')
    m2 = load_model(tmp_path / 'new.pt').eval()
    assert m2.plan_gate_on and torch.allclose(m2.plan_gate, m.plan_gate)


def test_long_horizon_scale_stability_with_respawns():
    torch.manual_seed(4)
    m = FastLoopNet(DM).eval()
    h = m.init_state(2)
    f_const = torch.randint(0, 255, (2, 1, DM.stack, DM.height, DM.width), dtype=torch.uint8)
    v_const = torch.rand(2, 1, VEC_DIM)
    w_norms, plan_stds = [], []
    with torch.no_grad():
        for step in range(500):
            # Smooth repeated observations + respawns at steps 100, 250, 400 (first=1, match_first=0)
            is_respawn = step in (100, 250, 400)
            first = torch.full((2, 1), step == 0 or is_respawn, dtype=torch.bool)
            mfirst = torch.full((2, 1), step == 0, dtype=torch.bool)
            z, h = m.trunk(f_const, v_const, h, first=first, match_first=mfirst)
            if step in (1, 10, 50, 150, 300, 499):
                w_norms.append(m.last_diag['w_norm'])
                plan_stds.append(z[:, 0, m.hidden:m.hidden + m.d_fast].std().item())
    # W_t must not collapse even over 500 mostly-stationary steps, and plan_vec RMS must stay ~1.0
    assert min(w_norms) > 0.25 * max(w_norms), f'w_norm decayed too aggressively: {w_norms}'
    assert 0.3 <= min(plan_stds) and max(plan_stds) <= 2.5, f'plan_std unstable: {plan_stds}'
