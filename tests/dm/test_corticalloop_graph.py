"""Windows 11 / RTX 3060 Ti tests for CorticalLoop CPU sampling and T=1 CUDA Graph."""
import ctypes
import ctypes.wintypes
import json
import os
import shutil
import time

import pytest
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, VEC_DIM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.corticalloop_graph import CorticalLoopRolloutGraph, sample_actions_cpu

LIMIT_55_GB = int(5.5 * (1024 ** 3))


def _rss_bytes() -> int:
    if os.name == 'nt':
        class _PMC(ctypes.Structure):
            _fields_ = [
                ('cb', ctypes.wintypes.DWORD),
                ('PageFaultCount', ctypes.wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PMC),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        proc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    return 0


def test_step1_logits_turn_all_and_cpu_sampling_match_gpu_reference():
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = CorticalLoop().to(dev).eval()
    with torch.no_grad():
        m.w_nav.weight.normal_(0.2)

    B = 8
    g = torch.Generator(device='cpu').manual_seed(101)
    h_s1 = torch.randn(B, 1, m.hidden, generator=g, dtype=torch.float32).to(dev)
    p_pre = torch.randn(B, 1, m.d_plan, generator=g, dtype=torch.float32).to(dev)

    with torch.no_grad():
        lg_m, lg_ta, lg_f, lg_w, val = m.decode_all_turn_logits_step(h_s1, p_pre=p_pre, zero_plan=False)
        for mv in range(HEAD_SIZES[0]):
            mv_t = torch.full((B, 1), mv, dtype=torch.long, device=dev)
            ref = m.decode_logits(h_s1, p_pre=p_pre, move_actions=mv_t, zero_plan=False)[:, 0]
            ref_turn = ref[:, HEAD_SIZES[0]:HEAD_SIZES[0] + HEAD_SIZES[1]]
            torch.testing.assert_close(lg_ta[:, mv], ref_turn, rtol=1e-6, atol=1e-6)
        _, lg_ta_s, _, _, _ = m.decode_all_turn_logits_step(h_s1 * 0.1, p_pre=p_pre * 0.1, zero_plan=False)
        for mv in range(HEAD_SIZES[0]):
            mv_t = torch.full((B, 1), mv, dtype=torch.long, device=dev)
            ref_s = m.decode_logits(h_s1 * 0.1, p_pre=p_pre * 0.1, move_actions=mv_t, zero_plan=False)[:, 0]
            ref_turn_s = ref_s[:, HEAD_SIZES[0]:HEAD_SIZES[0] + HEAD_SIZES[1]]
            assert float((lg_ta_s[:, mv] - ref_turn_s).abs().max()) < 1e-6

    # Compare CPU sampling logp against GPU Categorical reference for temp=0.85 and min_switch_p=0 / 0.25.
    for min_sw in (0.0, 0.25):
        need = [bool(i % 2 == 0) for i in range(B)]
        act, beh_lp, pol_lp = sample_actions_cpu(
            lg_m, lg_ta, lg_f, lg_w, temp=0.85, min_switch_p=min_sw, need_switch=need,
            generator=torch.Generator(device='cpu').manual_seed(7),
        )
        act_dev = act.to(dev)
        with torch.no_grad():
            d_m = torch.distributions.Categorical(logits=lg_m / 0.85)
            d_t = torch.distributions.Categorical(logits=lg_ta[torch.arange(B, device=dev), act_dev[:, 0]] / 0.85)
            d_f = torch.distributions.Categorical(logits=lg_f / 0.85)
            d_w = torch.distributions.Categorical(logits=lg_w / 0.85)
            ref_pol = (
                d_m.log_prob(act_dev[:, 0]) + d_t.log_prob(act_dev[:, 1])
                + d_f.log_prob(act_dev[:, 2]) + d_w.log_prob(act_dev[:, 3])
            ).cpu()
        assert float((pol_lp - ref_pol).abs().max()) < 1e-6
        if min_sw == 0.0:
            assert torch.equal(beh_lp, pol_lp)

    # Microbenchmark CPU sampling at B=8: target <= 1.5 ms/tick.
    lm_c, lta_c, lf_c, lw_c = lg_m.cpu(), lg_ta.cpu(), lg_f.cpu(), lg_w.cpu()
    gen = torch.Generator(device='cpu').manual_seed(9)
    for _ in range(20):
        sample_actions_cpu(lm_c, lta_c, lf_c, lw_c, temp=1.0, min_switch_p=0.0, generator=gen)
    t0 = time.perf_counter()
    iters = 300
    for _ in range(iters):
        sample_actions_cpu(lm_c, lta_c, lf_c, lw_c, temp=1.0, min_switch_p=0.0, generator=gen)
    ms_per_tick = (time.perf_counter() - t0) / iters * 1000.0
    assert ms_per_tick <= 1.5, f'CPU sampling too slow: {ms_per_tick:.3f} ms/tick'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for CUDA Graph tests')
def test_step2_cuda_graph_64steps_resets_and_optimizer_step_equivalence():
    assert shutil.disk_usage('C:\\').free >= 8 * (1024 ** 3)
    torch.manual_seed(0)
    dev = torch.device('cuda')
    B = 8

    m_eager = CorticalLoop().to(dev)
    with torch.no_grad():
        m_eager.w_nav.weight.normal_(0.1)
    m_graph = CorticalLoop().to(dev)
    m_graph.load_state_dict(m_eager.state_dict())

    opt_e = torch.optim.AdamW(m_eager.parameters(), lr=1e-3)
    opt_g = torch.optim.AdamW(m_graph.parameters(), lr=1e-3)

    g = torch.Generator(device='cpu').manual_seed(42)
    frames = torch.randint(0, 255, (64, B, 1, 240, 320), generator=g, dtype=torch.uint8)
    vecs = torch.rand(64, B, VEC_DIM, generator=g, dtype=torch.float32)
    prev_acts = torch.stack([torch.randint(0, k, (64, B), generator=g) for k in HEAD_SIZES], -1)
    firsts = torch.zeros((64, B, 1), dtype=torch.bool)
    mfirsts = torch.zeros((64, B, 1), dtype=torch.bool)
    firsts[0, :, 0] = True
    mfirsts[0, :, 0] = True
    firsts[17, :, 0] = True     # new match on step 17
    mfirsts[17, :, 0] = True
    firsts[33, :, 0] = True     # respawn inside match on step 33 (W_cold kept)
    mfirsts[33, :, 0] = False

    torch.cuda.reset_peak_memory_stats(dev)
    with (
        CorticalLoopRolloutGraph(m_eager, batch_size=B, num_loops=4, zero_plan=False, device=dev, use_cuda_graph=False) as run_e,
        CorticalLoopRolloutGraph(m_graph, batch_size=B, num_loops=4, zero_plan=False, device=dev, use_cuda_graph=True) as run_g,
    ):
        # 10-step safety dry-run check before full 64-step equivalence.
        for t in range(10):
            run_g.step(frames[t], vecs[t], prev_acts[t], firsts[t], mfirsts[t])
        assert torch.cuda.memory_reserved(dev) < LIMIT_55_GB
        run_g.reset()

        max_logit_diff = 0.0
        max_val_diff = 0.0
        for t in range(64):
            if t == 40:
                # Apply identical in-place AdamW weight updates to both models without recapturing the graph.
                for mod, opt in ((m_eager, opt_e), (m_graph, opt_g)):
                    mod.train()
                    opt.zero_grad()
                    lg, _ = mod(frames[:1, :4].to(dev), vecs[:1, :4].to(dev),
                                prev_actions=prev_acts[:1, :4].to(dev),
                                first=torch.ones(1, 4, dtype=torch.bool, device=dev))
                    lg.pow(2).mean().backward()
                    opt.step()
                    mod.eval()

            oe = run_e.step(frames[t], vecs[t], prev_acts[t], firsts[t], mfirsts[t])
            og = run_g.step(frames[t], vecs[t], prev_acts[t], firsts[t], mfirsts[t])
            for a_t, b_t in zip(oe[:-1], og[:-1]):
                max_logit_diff = max(max_logit_diff, float((a_t - b_t).abs().max()))
            max_val_diff = max(max_val_diff, float((oe[-1] - og[-1]).abs().max()))

        state_diff = run_e.state_curr.max_abs_diff(run_g.state_curr)
        assert max_logit_diff < 1e-5, f'logit diff {max_logit_diff}'
        assert max_val_diff < 1e-5, f'val diff {max_val_diff}'
        assert state_diff < 1e-5, f'state diff {state_diff}'
        assert torch.cuda.max_memory_reserved(dev) <= LIMIT_55_GB


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for CUDA Graph benchmark')
def test_step2_cuda_graph_500_replays_memory_and_speedup():
    assert shutil.disk_usage('C:\\').free >= 8 * (1024 ** 3)
    torch.manual_seed(0)
    dev = torch.device('cuda')
    B = 8
    m = CorticalLoop().to(dev).eval()
    g = torch.Generator(device='cpu').manual_seed(99)
    fr = torch.randint(0, 255, (B, 1, 240, 320), generator=g, dtype=torch.uint8)
    vc = torch.rand(B, VEC_DIM, generator=g, dtype=torch.float32)
    pa = torch.zeros(B, 4, dtype=torch.long)
    f0 = torch.zeros(B, 1, dtype=torch.bool)
    mf0 = torch.zeros(B, 1, dtype=torch.bool)

    # Measure eager T=1 B=8 baseline.
    with CorticalLoopRolloutGraph(m, batch_size=B, num_loops=4, device=dev, use_cuda_graph=False) as run_e:
        for _ in range(10):
            run_e.step(fr, vc, pa, f0, mf0)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(100):
            run_e.step(fr, vc, pa, f0, mf0)
        torch.cuda.synchronize(dev)
        eager_ms = (time.perf_counter() - t0) / 100.0 * 1000.0

    # Measure CUDA Graph 500 replays + memory/RSS stability.
    torch.cuda.reset_peak_memory_stats(dev)
    with CorticalLoopRolloutGraph(m, batch_size=B, num_loops=4, device=dev, use_cuda_graph=True) as run_g:
        for _ in range(10):
            run_g.step(fr, vc, pa, f0, mf0)
        rss_after_warmup = _rss_bytes()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(500):
            run_g.step(fr, vc, pa, f0, mf0)
        torch.cuda.synchronize(dev)
        graph_ms = (time.perf_counter() - t0) / 500.0 * 1000.0
        rss_after_500 = _rss_bytes()
        max_alloc_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        max_res_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)

    assert max_res_gb <= 5.5, f'VRAM reserved {max_res_gb:.3f} GB > 5.5 GB'
    if rss_after_warmup > 0 and rss_after_500 > 0:
        assert rss_after_500 - rss_after_warmup < 64 * (1024 ** 2), 'RSS grew during 500 graph replays'
    assert graph_ms < eager_ms

    # Benchmark CPU sampling at B=8 to record end-to-end rollout forward+sample numbers.
    lg_m = torch.randn(B, HEAD_SIZES[0])
    lg_ta = torch.randn(B, HEAD_SIZES[0], HEAD_SIZES[1])
    lg_f = torch.randn(B, HEAD_SIZES[2])
    lg_w = torch.randn(B, HEAD_SIZES[3])
    gen = torch.Generator(device='cpu').manual_seed(1)
    t0 = time.perf_counter()
    for _ in range(500):
        sample_actions_cpu(lg_m, lg_ta, lg_f, lg_w, generator=gen)
    cpu_sample_ms = (time.perf_counter() - t0) / 500.0 * 1000.0

    os.makedirs('reports/dm', exist_ok=True)
    with open('reports/dm/corticalloop_win11_bench.json', 'w', encoding='utf-8') as fh:
        json.dump({
            'B': B,
            'eager_t1_ms': round(eager_ms, 3),
            'cuda_graph_t1_ms': round(graph_ms, 3),
            'speedup': round(eager_ms / max(graph_ms, 1e-6), 2),
            'cpu_sample_ms': round(cpu_sample_ms, 3),
            'max_vram_allocated_gb': round(max_alloc_gb, 3),
            'max_vram_reserved_gb': round(max_res_gb, 3),
            'rss_delta_mb': round((rss_after_500 - rss_after_warmup) / (1024 ** 2), 2),
        }, fh, indent=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for tracker graph test')
def test_graph_tracker_matches_manual_reference_multi_step():
    torch.manual_seed(0)
    dev = torch.device('cuda')
    B, T = 4, 8
    m_ref = CorticalLoop(tracker_on=True).to(dev).eval()
    with torch.no_grad():
        m_ref.trk_res.weight.fill_(0.05)
        m_ref.trk_stuck.bias.fill_(2.0)  # gate mostly open so the residual actually fires
    m_g = CorticalLoop(tracker_on=True).to(dev).eval()
    m_g.load_state_dict(m_ref.state_dict())

    g = torch.Generator(device='cpu').manual_seed(7)
    frames = torch.randint(0, 255, (T, B, 1, 240, 320), generator=g, dtype=torch.uint8)
    vecs = torch.rand(T, B, VEC_DIM, generator=g, dtype=torch.float32)
    prev_acts = torch.stack([torch.randint(0, k, (T, B), generator=g) for k in HEAD_SIZES], -1)
    firsts = torch.zeros((T, B, 1), dtype=torch.bool)
    mfirsts = torch.zeros((T, B, 1), dtype=torch.bool)
    firsts[0, :, 0] = True
    mfirsts[0, :, 0] = True
    firsts[5, :, 0] = True  # respawn mid-run: tracker EMA must reset in both paths

    max_diff = 0.0
    with torch.no_grad():
        st = m_ref.init_state(B, device=dev)
        refs = []
        for t in range(T):
            h, p, st, _z, _m, dm, dt, _aux = m_ref.encode_trunk(
                frames[t].unsqueeze(1).to(dev), vecs[t].unsqueeze(1).to(dev), state=st,
                prev_actions=prev_acts[t].unsqueeze(1).to(dev),
                first=firsts[t].to(dev), match_first=mfirsts[t].to(dev),
                collect_diag=False)
            refs.append(m_ref.decode_all_turn_logits_step(
                h, p_pre=p, zero_plan=False, trk_dmove=dm, trk_dturn=dt))
        with CorticalLoopRolloutGraph(m_g, batch_size=B, num_loops=4, zero_plan=False,
                                      device=dev, use_cuda_graph=True) as run_g:
            for t in range(T):
                og = run_g.step(frames[t], vecs[t], prev_acts[t], firsts[t], mfirsts[t])
                for a_t, b_t in zip(refs[t], og):
                    max_diff = max(max_diff, float((a_t.cpu() - b_t).abs().max()))
            state_diff = run_g.state_curr.max_abs_diff(st)
    assert max_diff < 1e-4, f'tracker graph logit diff {max_diff}'
    assert state_diff < 1e-4, f'tracker graph state diff {state_diff}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for Collector CUDA Graph test')
def test_step4_collector_corticalloop_uint8_fbuf_and_graph():
    from dataclasses import replace
    from dmfiles import FakeMatchEnv, StubTeacher, row
    from doomagent.dm.actions import FORWARD
    from doomagent.dm.config import DM
    from doomagent.dm.ppo import REWARD, Collector, batch_tensors, local_envs, minibatch
    from doomagent.variants import BASE

    torch.manual_seed(0)
    cfg = replace(DM, seg_len=8)
    rows = [row(px=float(t), first=(t in (0, 10)), deaths=float(t >= 10), frags=float(t >= 5)) for t in range(30)]
    envs = local_envs(
        2, cfg, [BASE], (7,),
        env_factory=lambda c, v: FakeMatchEnv(rows),
        teacher_factory=lambda: StubTeacher((FORWARD, 0, 1, 0)),
    )
    dev = 'cuda'
    m = CorticalLoop().to(dev)
    col = Collector(envs, 2, cfg, dev, True, use_cuda_graph=True, num_loops=4)
    try:
        roll = col.collect(m, None, 16, REWARD)
        assert roll['fbuf'].dtype == torch.uint8
        assert roll['fbuf'].shape == (2, 16, 240, 320)
        assert roll['last_value'].shape == (2,)
        assert roll['h0'] is None
        b = batch_tensors(roll, dev, L=8)
        mb = minibatch(b, torch.arange(4, device=dev), roll['fbuf'])
        assert mb['frames'].dtype == torch.uint8
        assert mb['frames'].shape == (4, 8, 1, 240, 320)
        assert col._cl_runner is not None and col._cl_runner.graph is not None
    finally:
        col.close()
        envs.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for MS-CCL graph test')
@pytest.mark.parametrize('k', [1, 4, 8])
@pytest.mark.parametrize('mode', ['ms_ccl', 'ms_ccl_lite', 'delib'])
def test_ms_ccl_cuda_graph_t1_equivalence(k, mode):
    torch.manual_seed(0)
    dev = torch.device('cuda')
    B = 4
    m_eager = CorticalLoop(contractive_mode=mode).to(dev).eval()
    m_graph = CorticalLoop(contractive_mode=mode).to(dev).eval()
    m_graph.load_state_dict(m_eager.state_dict())
    g = torch.Generator(device='cpu').manual_seed(43)
    frames = torch.randint(0, 255, (8, B, 1, 240, 320), generator=g, dtype=torch.uint8)
    vecs = torch.rand(8, B, VEC_DIM, generator=g, dtype=torch.float32)
    prev_acts = torch.stack([torch.randint(0, kk, (8, B), generator=g) for kk in HEAD_SIZES], -1)
    firsts = torch.zeros((8, B, 1), dtype=torch.bool)
    mfirsts = torch.zeros((8, B, 1), dtype=torch.bool)
    firsts[0] = True
    mfirsts[0] = True
    with (
        CorticalLoopRolloutGraph(m_eager, batch_size=B, num_loops=k, device=dev, use_cuda_graph=False) as run_e,
        CorticalLoopRolloutGraph(m_graph, batch_size=B, num_loops=k, device=dev, use_cuda_graph=True) as run_g,
    ):
        for t in range(8):
            oe = run_e.step(frames[t], vecs[t], prev_acts[t], firsts[t], mfirsts[t])
            og = run_g.step(frames[t], vecs[t], prev_acts[t], firsts[t], mfirsts[t])
            for a_t, b_t in zip(oe, og):
                assert float((a_t - b_t).abs().max()) < 1e-5, (mode, k, t)
        assert run_e.state_curr.max_abs_diff(run_g.state_curr) < 1e-5
