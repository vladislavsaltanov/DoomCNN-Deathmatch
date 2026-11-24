"""Live probe of RGLRUCore state norms and gates (r_t, i_t, a_t = a^(8*r_t), tau_eff) split by stuck vs non-stuck.

Plays matches on selected maps without modifying doomagent core modules by hooking DMNet.gru during DMAgent._step.

    python scripts/dm/g_probe.py --maps map02 map05 --seeds 50000:50040 --workers 4 --out reports/dm/e9_memory/g6_probe.json
"""
import argparse
import json
import math
import os
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.agent import DMAgent, pick_device
from doomagent.dm.config import DM
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS, nearest_bot
from doomagent.dm.model import load_model

DEFAULT_MODELS = (
    'runs/dm/e9/g4a_rg_lru_h512_w128.pt',
    'runs/dm/e9/e9_rglru_w128_g4a_r1.pt',
    'runs/dm/e9/e9_rglru_w128_g4a_r2.pt',
    'runs/dm/e9/e9_rglru_w128_g4a_r3.pt',
)
BUCKETS = (
    ('0..15', 0, 16),
    ('16..63', 16, 64),
    ('64..127', 64, 128),
    ('128..299', 128, 300),
    ('300..999', 300, 1000),
    ('1000+', 1000, None),
)
MILESTONES = (16, 64, 128, 300)
UNIT_BINS = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
TAU_BINS = np.geomspace(0.5, 1e6, 1001, dtype=np.float64)


def stuck_mask(pos, enemy, first):
    """Query: return per-step bool mask matching evaluate.stuck_steps (no bot/respawn in window, move < STUCK_DIST)."""
    n = len(pos)
    out = [False] * n
    for t in range(STUCK_STEPS, n):
        window = range(t - STUCK_STEPS + 1, t + 1)
        if any(enemy[i] or first[i] for i in window):
            continue
        (x0, y0), (x1, y1) = pos[t - STUCK_STEPS], pos[t]
        out[t] = math.hypot(x1 - x0, y1 - y0) < STUCK_DIST
    return out


def life_ages(first):
    """Query: return step index within the current life (0 on first=True) for each step."""
    ages = np.zeros(len(first), dtype=np.int32)
    cur = 0
    for t, f in enumerate(first):
        cur = 0 if f else cur + 1
        ages[t] = cur
    return ages


def summarize_values(values):
    """Query: return count/mean/p50/p95/max for a 1D float array, or None if empty."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    p50, p95 = np.percentile(arr, [50.0, 95.0])
    return dict(n=int(arr.size), mean=float(arr.mean()), p50=float(p50), p95=float(p95), max=float(arr.max()))


def hist_summary(counts, edges, total_sum, gt_counts=None):
    """Query: estimate mean and quantiles (p5/p50/p95) from histogram bin counts and edges."""
    total = int(counts.sum())
    if total == 0:
        return None
    cdf = np.cumsum(counts)
    mids = 0.5 * (edges[:-1] + edges[1:])
    qs = {}
    for label, q in (('p5', 0.05), ('p50', 0.50), ('p95', 0.95)):
        idx = int(np.searchsorted(cdf, q * total, side='left'))
        qs[label] = float(mids[min(idx, len(mids) - 1)])
    out = dict(n=total, mean=float(total_sum / total), **qs)
    if gt_counts:
        for k, v in gt_counts.items():
            out[k] = float(v / total)
    return out


def _empty_gate_acc():
    return dict(
        r_hist=np.zeros(len(UNIT_BINS) - 1, dtype=np.int64),
        i_hist=np.zeros(len(UNIT_BINS) - 1, dtype=np.int64),
        a_hist=np.zeros(len(UNIT_BINS) - 1, dtype=np.int64),
        tau_hist=np.zeros(len(TAU_BINS) - 1, dtype=np.int64),
        r_sum=0.0, i_sum=0.0, a_sum=0.0, tau_sum=0.0,
        a_gt_099=0, a_gt_0999=0, tau_gt_100=0, tau_gt_1000=0,
    )


def _merge_gate_acc(dst, src):
    for k in ('r_hist', 'i_hist', 'a_hist', 'tau_hist'):
        dst[k] += src[k]
    for k in ('r_sum', 'i_sum', 'a_sum', 'tau_sum', 'a_gt_099', 'a_gt_0999', 'tau_gt_100', 'tau_gt_1000'):
        dst[k] += src[k]


def _update_gate_acc(acc, r_arr, i_arr, a_arr, tau_arr, sel):
    if not np.any(sel):
        return
    rs, is_, as_, ts = r_arr[sel].ravel(), i_arr[sel].ravel(), a_arr[sel].ravel(), tau_arr[sel].ravel()
    acc['r_hist'] += np.histogram(rs, bins=UNIT_BINS)[0]
    acc['i_hist'] += np.histogram(is_, bins=UNIT_BINS)[0]
    acc['a_hist'] += np.histogram(as_, bins=UNIT_BINS)[0]
    acc['tau_hist'] += np.histogram(np.clip(ts, TAU_BINS[0], TAU_BINS[-1]), bins=TAU_BINS)[0]
    acc['r_sum'] += float(rs.sum(dtype=np.float64))
    acc['i_sum'] += float(is_.sum(dtype=np.float64))
    acc['a_sum'] += float(as_.sum(dtype=np.float64))
    acc['tau_sum'] += float(ts.sum(dtype=np.float64))
    acc['a_gt_099'] += int(np.sum(as_ > 0.99))
    acc['a_gt_0999'] += int(np.sum(as_ > 0.999))
    acc['tau_gt_100'] += int(np.sum(ts > 100.0))
    acc['tau_gt_1000'] += int(np.sum(ts > 1000.0))


def _finalize_gate_acc(acc):
    return dict(
        r_t=hist_summary(acc['r_hist'], UNIT_BINS, acc['r_sum']),
        i_t=hist_summary(acc['i_hist'], UNIT_BINS, acc['i_sum']),
        a_t=hist_summary(acc['a_hist'], UNIT_BINS, acc['a_sum'],
                         {'share_gt_0.99': acc['a_gt_099'], 'share_gt_0.999': acc['a_gt_0999']}),
        tau_eff=hist_summary(acc['tau_hist'], TAU_BINS, acc['tau_sum'],
                             {'share_gt_100': acc['tau_gt_100'], 'share_gt_1000': acc['tau_gt_1000']}),
    )


def _slice_stats(h_norm, t_arr, stuck_arr):
    # Query: aggregate ||h_t|| over time buckets and milestone indices, split by stuck vs non-stuck.
    masks = {
        'all': np.ones(len(h_norm), dtype=bool),
        'stuck': stuck_arr,
        'non_stuck': ~stuck_arr,
    }
    buckets = {}
    for label, lo, hi in BUCKETS:
        in_bin = (t_arr >= lo) if hi is None else ((t_arr >= lo) & (t_arr < hi))
        buckets[label] = {k: summarize_values(h_norm[in_bin & m]) for k, m in masks.items()}
    milestones = {}
    for t0 in MILESTONES:
        hit = t_arr == t0
        milestones[str(t0)] = {k: summarize_values(h_norm[hit & m]) for k, m in masks.items()}
    hit_1k = t_arr >= 1000
    milestones['1000+'] = {k: summarize_values(h_norm[hit_1k & m]) for k, m in masks.items()}
    return dict(buckets=buckets, milestones=milestones)


def aggregate_matches(match_records):
    """Query: combine per-match probe records into summary stats for gates and ||h_t|| slices."""
    h_all = np.concatenate([m['h_norm'] for m in match_records])
    stuck_all = np.concatenate([m['stuck'] for m in match_records])
    life_all = np.concatenate([m['life_t'] for m in match_records])
    match_all = np.concatenate([m['match_t'] for m in match_records])
    gate_acc = {k: _empty_gate_acc() for k in ('all', 'stuck', 'non_stuck')}
    for rec in match_records:
        for k in ('all', 'stuck', 'non_stuck'):
            _merge_gate_acc(gate_acc[k], rec['gates'][k])
    return dict(
        matches=len(match_records),
        steps=int(h_all.size),
        stuck_steps=int(stuck_all.sum()),
        stuck_share=float(stuck_all.mean()) if h_all.size else 0.0,
        h_norm={
            'all': summarize_values(h_all),
            'stuck': summarize_values(h_all[stuck_all]),
            'non_stuck': summarize_values(h_all[~stuck_all]),
        },
        h_by_life_t=_slice_stats(h_all, life_all, stuck_all),
        h_by_match_t=_slice_stats(h_all, match_all, stuck_all),
        gates={k: _finalize_gate_acc(v) for k, v in gate_acc.items()},
    )


def probe_match(env, agent, seed):
    """Command: play one match with hooked RGLRUCore and return per-step h_norm, ages, stuck, and gate histograms."""
    model = agent.model
    if not model.memory or model.rnn_kind != 'rg_lru':
        raise ValueError(f'expected rg_lru core, got memory={model.memory} rnn={model.rnn_kind!r}')
    buf = dict(h_norm=[], r=[], i=[], a=[], tau=[])

    def hook(mod, inputs, output):
        with torch.no_grad():
            x = inputs[0]  # (1, 1, D)
            h_raw = output[1][0, 0].float()
            r = torch.sigmoid(mod.wr(x))[0, 0].float()
            i = torch.sigmoid(mod.wi(x))[0, 0].float()
            # Keep softplus(-lam) exact as in RGLRUCore.forward to avoid log(sigmoid) underflow.
            decay = (mod.C * r * F.softplus(-mod.lam.float())).clamp_min(1e-12)
            a_t = torch.exp(-decay)
            tau_eff = 1.0 / decay
            buf['h_norm'].append(float(torch.linalg.vector_norm(h_raw)))
            buf['r'].append(r.cpu().numpy().astype(np.float16))
            buf['i'].append(i.cpu().numpy().astype(np.float16))
            buf['a'].append(a_t.cpu().numpy().astype(np.float16))
            buf['tau'].append(tau_eff.cpu().numpy().astype(np.float32))

    handle = model.gru.register_forward_hook(hook)
    pos, enemy, first = [], [], []
    w = getattr(env, 'cfg', DM).width
    try:
        agent.reset()
        obs = env.reset(seed)
        done = False
        while not done:
            p = env.privileged()
            bot = nearest_bot(p.labels, p.px, p.py, w)
            action = agent.act(obs.frames, obs.vec, obs.first)
            pos.append((p.px, p.py))
            enemy.append(bot is not None)
            first.append(bool(obs.first))
            obs, _, done = env.step(action)
    finally:
        handle.remove()

    stuck = np.asarray(stuck_mask(pos, enemy, first), dtype=bool)
    r_arr = np.stack(buf['r']).astype(np.float32)
    i_arr = np.stack(buf['i']).astype(np.float32)
    a_arr = np.stack(buf['a']).astype(np.float32)
    tau_arr = np.stack(buf['tau']).astype(np.float32)
    gates = {k: _empty_gate_acc() for k in ('all', 'stuck', 'non_stuck')}
    _update_gate_acc(gates['all'], r_arr, i_arr, a_arr, tau_arr, np.ones(len(stuck), dtype=bool))
    _update_gate_acc(gates['stuck'], r_arr, i_arr, a_arr, tau_arr, stuck)
    _update_gate_acc(gates['non_stuck'], r_arr, i_arr, a_arr, tau_arr, ~stuck)
    return dict(
        seed=int(seed),
        h_norm=np.asarray(buf['h_norm'], dtype=np.float32),
        stuck=stuck,
        life_t=life_ages(first),
        match_t=np.arange(len(stuck), dtype=np.int32),
        gates=gates,
    )


def _probe_chunk(state, memory, cfg, variant, seeds):
    dev = pick_device()
    from doomagent.dm.env import DeathmatchEnv
    from doomagent.dm.model import net_from_state
    m = net_from_state(state, cfg, memory)
    m.load_state_dict(state)
    agent = DMAgent(m.to(dev))
    env = DeathmatchEnv(cfg, variant)
    try:
        return [probe_match(env, agent, s) for s in seeds]
    finally:
        env.close()


def probe_model(path, doom_map, pwad, seeds, workers=1):
    """Command: run live rg_lru probe on one model and one map, returning aggregated stats."""
    cfg = replace(DM, map=doom_map)
    from doomagent.variants import BASE, Variant
    var = BASE if doom_map == 'map02' else Variant('newmap_' + doom_map, pwads=(pwad,), split='newmap', kind='map')
    model = load_model(path, cfg)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if workers <= 1:
        records = _probe_chunk(state, model.memory, cfg, var, seeds)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        size = max(1, -(-len(seeds) // workers))
        chunks = [tuple(seeds[i:i + size]) for i in range(0, len(seeds), size)]
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as ex:
            futs = [ex.submit(_probe_chunk, state, model.memory, cfg, var, ch) for ch in chunks]
            records = [r for f in futs for r in f.result()]
    return aggregate_matches(records)


def _fmt_stat(s):
    if s is None:
        return 'n=0'
    return f"mean={s['mean']:.2f} p50={s['p50']:.2f} p95={s['p95']:.2f} max={s['max']:.2f} (n={s['n']})"


def main():
    import vizdoom as vzd
    ap = argparse.ArgumentParser(description='Live probe of rg_lru state norm ||h_t|| and gates r_t/i_t/a_t.')
    ap.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    ap.add_argument('--maps', nargs='+', default=['map02', 'map05'])
    ap.add_argument('--pwad', default=os.path.join(vzd.scenarios_path, 'cig_with_unknown.wad'))
    ap.add_argument('--seeds', default='50000:50040')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='reports/dm/e9_memory/g6_probe.json')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(':'))
    seeds = tuple(range(lo, hi))
    out = {'seeds': a.seeds, 'maps': a.maps, 'results': {}}
    for path in a.models:
        name = os.path.splitext(os.path.basename(path))[0]
        out['results'][name] = {}
        for mp_name in a.maps:
            res = probe_model(path, mp_name, a.pwad, seeds, workers=a.workers)
            out['results'][name][mp_name] = res
            g = res['gates']['all']
            print(f'[{name} | {mp_name}] steps={res["steps"]} stuck={res["stuck_steps"]} ({res["stuck_share"]:.3f})',
                  flush=True)
            print(f'  ||h_t|| all: {_fmt_stat(res["h_norm"]["all"])}', flush=True)
            print(f'  ||h_t|| stuck: {_fmt_stat(res["h_norm"]["stuck"])} | non_stuck: {_fmt_stat(res["h_norm"]["non_stuck"])}',
                  flush=True)
            print(f'  r_t med={g["r_t"]["p50"]:.3f} p5={g["r_t"]["p5"]:.3f} p95={g["r_t"]["p95"]:.3f} | '
                  f'i_t med={g["i_t"]["p50"]:.3f} | '
                  f'a_t med={g["a_t"]["p50"]:.4f} p95={g["a_t"]["p95"]:.4f} (>0.99={g["a_t"]["share_gt_0.99"]:.3f}) | '
                  f'tau_eff med={g["tau_eff"]["p50"]:.1f} p95={g["tau_eff"]["p95"]:.1f} (>100={g["tau_eff"]["share_gt_100"]:.3f})',
                  flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()
