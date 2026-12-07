"""Students and the teacher on the same matches: summary per model, paired frag differences with the teacher,
M1 against M0 (every M1 model with every M0 model).

    python scripts/dm/dm_eval.py --models runs/dm/dm2_m0_r0.pt runs/dm/dm2_m1_r0.pt --plan val --teacher --out reports/dm/e4_bc/e4_val.json
"""
import argparse
import json
import os
from dataclasses import replace

from doomagent.dm.config import CONFIRM_SEEDS, DM, fresh_plan, val_plan
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.evaluate import paired_diff_ci


def _frags(results):
    return [r['frags'] for r in sorted(results, key=lambda r: (r['variant'], r['seed']))]


def _ci(m):
    return {'mean': m[0], 'lo': m[1], 'hi': m[2]}


def compare(results, kinds):
    # results: {name: [match results]} on the same plan, 'teacher' optional; kinds: {model name: 'm0' | 'm1'}
    teacher = results.get('teacher')
    t_sum = sum(_frags(teacher)) if teacher else None
    models = {}
    for name, res in results.items():
        s = summarize(res)
        s['share_of_teacher'] = (sum(_frags(res)) / t_sum if t_sum else None) if name != 'teacher' else 1.0
        models[name] = s
    vs_teacher = {n: _ci(paired_diff_ci(_frags(r), _frags(teacher)))
                  for n, r in results.items() if teacher and n != 'teacher'}
    m1_vs_m0 = {f'{b} - {a}': _ci(paired_diff_ci(_frags(results[b]), _frags(results[a])))
                for a, ka in kinds.items() if ka == 'm0' for b, kb in kinds.items() if kb == 'm1'}
    return {'models': models, 'vs_teacher': vs_teacher, 'm1_vs_m0': m1_vs_m0}


if __name__ == '__main__':  # worker processes re-import this file
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=[])
    ap.add_argument('--plan', choices=['val', 'fresh', 'confirm', 'test'], default='val')
    ap.add_argument('--teacher', action='store_true')
    ap.add_argument('--random', action='store_true', help='also the random player (evaluate.RandomChooser)')
    ap.add_argument('--no-memory', nargs='*', default=[], metavar='MODEL',
                    help='also these M1 models with the memory zeroed at every step (named <model>_nomem)')
    ap.add_argument('--reset-every', nargs='*', type=int, default=[], metavar='N',
                    help='also each --models M1 network with the memory emptied every N steps (<model>_reset<N>)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pwad', action='append', default=[],
                    help='extra WAD file (repeatable); enables the newmap plan, --plan is ignored')
    ap.add_argument('--doom-map', default=None, help='MAP name, e.g. map03 (requires --pwad)')
    ap.add_argument('--seeds', default='50000:50040', help='lo:hi seed range for the newmap plan')
    ap.add_argument('--num-loops', type=int, default=None, help='override LoopedFastWeightPlanner K on eval')
    ap.add_argument('--zero-plan', action='store_true', help='zero plan_vec on eval (causal ablation)')
    ap.add_argument('--reset-on-death', action='store_true', help='FastLoop: reset W_t to W_0 at every death')
    ap.add_argument('--freeze-memory', action='store_true', help='FastLoop: static W_0, no online TTT updates')
    ap.add_argument('--freeze-hot', action='store_true', help='v6: freeze W_hot = W0_hot (L1 + W_cold live)')
    ap.add_argument('--freeze-cold', action='store_true', help='v6/cl: freeze W_cold = W0_cold (L1 + W_hot live)')
    ap.add_argument('--zero-l1', action='store_true', help='v6/cl: zero L1 motion features')
    ap.add_argument('--freeze-topdown', action='store_true', help='CorticalLoop: disable top-down spatial FiLM')
    ap.add_argument('--shuffle-slots', action='store_true', help='CorticalLoop: shuffle E_slot embeddings')
    ap.add_argument('--recall-once', action='store_true', help='CorticalLoop: active memory recall on k=1 only')
    ap.add_argument('--zero-aimstrip', action='store_true', help='CorticalLoop: zero Aim Strip features')
    ap.add_argument('--plan-noise-std', type=float, default=0.0, help='CorticalLoop: replace p_pre with Gaussian noise')
    a = ap.parse_args()
    from doomagent.dm.agent import DMChooser
    from doomagent.dm.config import test_plans
    from doomagent.dm.model import load_model
    from doomagent.dm.teacher import DMTeacher
    from doomagent.variants import BASE, Variant
    cfg = replace(DM, map=a.doom_map) if a.doom_map else DM
    if a.pwad:  # zero-shot on a new map: one PWAD variant, seeds far from the repo lists
        lo, hi = map(int, a.seeds.split(':'))
        plan = [(Variant('newmap_' + (a.doom_map or 'map'), pwads=tuple(a.pwad), split='newmap', kind='map'),
                 tuple(range(lo, hi)))]
    else:
        plan = {'val': val_plan, 'fresh': fresh_plan, 'confirm': lambda: [(BASE, CONFIRM_SEEDS)],
                'test': lambda: test_plans()['id'] + test_plans()['ood']}[a.plan]()
    results, kinds = {}, {}
    if a.teacher:
        results['teacher'] = evaluate_plan(plan, DMTeacher(cfg), cfg, workers=a.workers)
    for path in a.models:
        m = load_model(path, cfg)
        name = os.path.splitext(os.path.basename(path))[0]
        kinds[name] = 'm1' if m.memory else 'm0'
        results[name] = evaluate_plan(plan, DMChooser(m.state_dict(), m.memory, cfg, num_loops=a.num_loops,
                                                      zero_plan=a.zero_plan, reset_on_death=a.reset_on_death,
                                                      frozen_memory=a.freeze_memory, freeze_hot=a.freeze_hot,
                                                      freeze_cold=a.freeze_cold, zero_l1=a.zero_l1,
                                                      freeze_topdown=a.freeze_topdown, shuffle_slots=a.shuffle_slots,
                                                      recall_once=a.recall_once, zero_aimstrip=a.zero_aimstrip,
                                                      plan_noise_std=a.plan_noise_std),
                                      cfg, workers=a.workers)
        print(name, 'frags', round(summarize(results[name])['frags']['mean'], 2), flush=True)
    for path in a.no_memory:  # the memory question: the same network with its GRU state zeroed before every step
        m = load_model(path, cfg)
        name = os.path.splitext(os.path.basename(path))[0] + '_nomem'
        kinds[name] = 'm1'
        results[name] = evaluate_plan(plan, DMChooser(m.state_dict(), m.memory, cfg, reset_every_step=True,
                                                      reset_on_death=a.reset_on_death, frozen_memory=a.freeze_memory,
                                                      freeze_hot=a.freeze_hot, freeze_cold=a.freeze_cold,
                                                      zero_l1=a.zero_l1), cfg, workers=a.workers)
        print(name, 'frags', round(summarize(results[name])['frags']['mean'], 2), flush=True)
    for n in a.reset_every:  # the horizon question: each --models M1 network, memory emptied after every n steps
        for path in a.models:
            m = load_model(path, cfg)
            if not m.memory:
                continue
            name = os.path.splitext(os.path.basename(path))[0] + f'_reset{n}'
            kinds[name] = 'm1'
            results[name] = evaluate_plan(plan, DMChooser(m.state_dict(), m.memory, cfg, reset_every_step=n,
                                                          reset_on_death=a.reset_on_death,
                                                          frozen_memory=a.freeze_memory, freeze_hot=a.freeze_hot,
                                                          freeze_cold=a.freeze_cold, zero_l1=a.zero_l1),
                                          cfg, workers=a.workers)
            print(name, 'frags', round(summarize(results[name])['frags']['mean'], 2), flush=True)
    if a.random:
        from doomagent.dm.evaluate import RandomChooser
        results['random'] = evaluate_plan(plan, RandomChooser(), cfg, workers=a.workers)
    out: dict = compare(results, kinds)
    out.update(plan=a.plan, doom_map=a.doom_map, pwads=a.pwad, matches=sum(len(s) for _, s in plan), models_paths=a.models,
               per_match={n: [{'variant': r['variant'], 'seed': r['seed'], 'frags': r['frags'],
                                'deaths': r['deaths'],
                                **{k: r.get(k) for k in ('kills', 'items', 'path', 'stuck_share', 'shots', 'hits',
                                                        'damage')}}
                               for r in res] for n, res in results.items()})
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1, default=float)
    for n, s in out['models'].items():
        share = s['share_of_teacher']
        f = s['frags']
        print(n, f"frags {f['mean']:.2f} [{f['lo']:.2f}, {f['hi']:.2f}]",
              '' if share is None else f'share of teacher {share:.2f}')
