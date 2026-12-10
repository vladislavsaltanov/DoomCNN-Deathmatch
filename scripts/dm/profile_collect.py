"""Post-PPO collect-pipeline profiling.

Part A (no GPU needed): decompose runs/dm/stage4_v1_ppo/log.jsonl into collect_s / update_s /
eval minutes shares per rollout -- where wall-clock actually goes.
Part B (--live, run AFTER PPO finishes): 2 rollouts through a real Collector with timers around
graph step / CPU sampling / env.step IPC / _push, plus cProfile of the main process.
Worker-side py-spy: script prints worker PIDs; attach with `py-spy dump --pid <PID>` during a run
if installed (spawn workers are separate processes).
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import statistics
import time


def part_a(log_path):
    rows = [json.loads(l) for l in open(log_path).read().strip().splitlines()]
    ups = [r for r in rows if r['kind'] == 'update' and 'collect_s' in r]
    evs = [r for r in rows if r['kind'] == 'eval']
    if not ups:
        print('no update rows with collect_s/update_s in', log_path)
        return
    cs = statistics.mean(r['collect_s'] for r in ups)
    us = statistics.mean(r['update_s'] for r in ups)
    steps_per_roll = int(ups[-1].get('step', 0))  # not per-rollout; use horizon*n_envs from config if present
    print(f'update rows={len(ups)} evals={len(evs)} eval_minutes_total={round(sum(r.get("minutes", 0) for r in evs), 1)}')
    print(f'mean collect_s/rollout={cs:.2f} update_s/rollout={us:.2f} collect_share={cs / (cs + us):.1%}')
    # collect sub-step timing is only available from --live below; log also has per-step parts means
    for k in ('step_frag', 'step_stuck', 'step_explore', 'step_linger', 'step_blind_fire', 'step_damage'):
        vals = [r[k] for r in ups if k in r]
        if vals:
            print(f'  {k}: mean/rollout-last20={statistics.mean(vals[-20:]):.4f}')
    print(f"explained_var last20={statistics.mean([r['explained_var'] for r in ups[-20:] if 'explained_var' in r]):.3f}")


def part_b(ckpt, n_envs=8, rollouts=2):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from doomagent.dm.config import DM
    from doomagent.dm.model import load_model
    from doomagent.dm.ppo import Collector, local_envs, REWARD
    from doomagent.variants import Variant

    dev = torch.device('cuda')
    model = load_model(ckpt, DM).to(dev)
    variant = Variant('obs_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='train', kind='map', doom_map='map01')
    envs = local_envs(n_envs, DM, [variant], (60001,))
    print('env worker pids (py-spy dump --pid <pid>):', [p.pid for p in getattr(envs, 'procs', [])], flush=True)
    col = Collector(envs, n_envs, DM, dev, True, use_cuda_graph=True, num_loops=4)
    timers = {'graph_step': 0.0, 'sample_cpu': 0.0, 'env_step': 0.0, 'push_other': 0.0}
    orig_step = col._cl_runner.step if col._cl_runner else None
    # Warm one rollout untimed-ish (also builds the graph), then time the next with wrappers.
    t0 = time.perf_counter()
    col.collect(model, None, 256, REWARD)
    print(f'warmup rollout wall {time.perf_counter() - t0:.1f}s', flush=True)
    import doomagent.dm.corticalloop_graph as gmod
    runner = col._cl_runner
    orig_runner_step = runner.step
    orig_sample = gmod.sample_actions_cpu

    def timed_runner_step(*a, **kw):
        t = time.perf_counter(); out = orig_runner_step(*a, **kw); timers['graph_step'] += time.perf_counter() - t
        return out

    def timed_sample(*a, **kw):
        t = time.perf_counter(); out = orig_sample(*a, **kw); timers['sample_cpu'] += time.perf_counter() - t
        return out

    runner.step = timed_runner_step
    gmod.sample_actions_cpu = timed_sample
    orig_env_step = envs.step

    def timed_env_step(actions):
        t = time.perf_counter(); out = orig_env_step(actions); timers['env_step'] += time.perf_counter() - t
        return out

    envs.step = timed_env_step
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    for _ in range(rollouts):
        col.collect(model, None, 256, REWARD)
    pr.disable()
    wall = time.perf_counter() - t0
    runner.step = orig_runner_step
    gmod.sample_actions_cpu = orig_sample
    envs.step = orig_env_step
    total_steps = rollouts * 256 * n_envs
    print(f'collect wall {wall:.1f}s for {total_steps} env-steps ({total_steps / wall:.0f}/s aggregate)')
    for k, v in timers.items():
        print(f'  {k}: {v:.2f}s ({v / wall:.1%} of wall)')
    print(f"  residual (python loop/stacking/push): {wall - sum(timers.values()):.2f}s")
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(25)
    print(s.getvalue()[:4000])
    col.close()
    envs.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='runs/dm/stage4_v1_ppo/log.jsonl')
    ap.add_argument('--live', action='store_true', help='run part B (needs free GPU; run after PPO)')
    ap.add_argument('--ckpt', default='runs/dm/corticalloop_s3/arm_a_mf.pt')
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--rollouts', type=int, default=2)
    args = ap.parse_args()
    print('== Part A: log decomposition ==', flush=True)
    part_a(args.log)
    if args.live:
        print('== Part B: live collect timings ==', flush=True)
        part_b(args.ckpt, args.n_envs, args.rollouts)


if __name__ == '__main__':
    main()
