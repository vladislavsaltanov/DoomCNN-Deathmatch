"""DAgger data gate (minimax design): zm-delta distribution by class (moving /
wedged / standing-with-enemy), eps calibration (p95 on moving), counter>=20 and
pos_stuck step counts, teacher-vs-executed agreement inside wedged windows.
-> reports/dm/diag_dagger_gate.json"""
import glob
import json

import numpy as np

from doomagent.dm.corticalloop_s3 import compute_positional_stuck

CACHE = 'data/dm_cache_triloop_fp16/dagger_triloop'
SRC = 'data/dm/dagger_triloop'


def zm_delta(z0):
    zm = z0.astype(np.float32).mean(axis=1).reshape(len(z0), -1)  # (T,48) channel-mean fp16-rounded
    d = np.zeros(len(zm))
    d[1:] = np.linalg.norm(zm[1:] - zm[:-1], axis=1)
    return zm, d


def simulate_counter(delta, executed_move, first, eps):
    cnt = np.zeros(len(delta))
    c = 0.0
    prog = 0.0
    prev_act = np.zeros(len(delta), dtype=int)
    prev_act[1:] = executed_move[:-1]
    for t in range(len(delta)):
        if first[t]:
            c = 0.0
            prog = 0.0
        blocked = prev_act[t] != 0 and delta[t] < eps and not first[t]
        progress = delta[t] >= eps and not first[t]
        prog = prog + 1.0 if progress else 0.0
        if blocked:
            c += 1.0
        elif prog >= 3.0:
            c = 0.0
        cnt[t] = c
    return cnt, prev_act


def main():
    files = sorted(glob.glob(SRC + '/ep_*.npz'))
    deltas = {'moving': [], 'wedged': [], 'enemy': []}
    n_pos_stuck = n_cnt20 = n_steps = 0
    agree_wedged = [0, 0]
    agree_all = [0, 0]
    for f in files:
        name = f.split('/')[-1].split('\\')[-1]
        with np.load(f) as z:
            pose = z['pose'].astype(np.float64)
            first = z['first']
            botvis = z['bot_visible']
            executed = z['executed'] if 'executed' in z.files else z['actions']
            actions = z['actions']
        with np.load(f'{CACHE}/{name}') as c:
            z0 = c['z0']
        _, delta = zm_delta(z0)
        stuck_gt = compute_positional_stuck(first, pose, botvis)
        # enemy in window (last 17 steps)
        ev = botvis.astype(int)
        csum = np.concatenate([[0], np.cumsum(ev)])
        enemy_win = np.array([csum[t + 1] - csum[max(0, t - 16)] > 0 for t in range(len(ev))])
        prev_act = np.zeros(len(delta), dtype=int)
        prev_act[1:] = executed[:-1, 0]
        moving = (prev_act != 0) & ~stuck_gt & ~enemy_win
        enemy_cls = enemy_win & ~stuck_gt
        deltas['moving'].append(delta[moving])
        deltas['wedged'].append(delta[stuck_gt])
        deltas['enemy'].append(delta[enemy_cls])
        n_pos_stuck += int(stuck_gt.sum())
        n_steps += len(delta)
        m = stuck_gt
        agree_wedged[0] += int((actions[m] == executed[m]).all(axis=1).sum())
        agree_wedged[1] += int(m.sum())
        agree_all[0] += int((actions == executed).all(axis=1).sum())
        agree_all[1] += len(delta)
    dm = np.concatenate(deltas['moving'])
    eps = float(np.percentile(dm, 95))
    # counter pass with calibrated eps
    for f in files:
        name = f.split('/')[-1].split('\\')[-1]
        with np.load(f) as z:
            first = z['first']
            executed = z['executed'] if 'executed' in z.files else z['actions']
        with np.load(f'{CACHE}/{name}') as c:
            z0 = c['z0']
        _, delta = zm_delta(z0)
        cnt, _ = simulate_counter(delta, executed[:, 0], first, eps)
        n_cnt20 += int((cnt >= 20).sum())
    out = dict(
        n_eps=len(files), n_steps=n_steps, n_pos_stuck=n_pos_stuck, n_counter_ge20=n_cnt20,
        eps_p95_moving=eps,
        delta_dist={k: dict(p50=float(np.percentile(np.concatenate(v), 50)),
                            p95=float(np.percentile(np.concatenate(v), 95)),
                            frac_below_eps=float((np.concatenate(v) < eps).mean())) for k, v in deltas.items()},
        teacher_agreement_wedged=float(agree_wedged[0] / max(agree_wedged[1], 1)),
        teacher_agreement_all=float(agree_all[0] / max(agree_all[1], 1)),
        gate_data_ok=bool(n_pos_stuck >= 20000 or n_cnt20 >= 20000),
    )
    with open('reports/dm/diag_dagger_gate.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
