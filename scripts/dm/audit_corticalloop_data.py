"""Stage 0 dataset audit for CorticalLoop: schema, pose jumps, first/respawn, W=16, loop-closure, cache size."""
import argparse
import glob
import json
import os

import numpy as np

from doomagent.dm.actions import STAY
from doomagent.dm.corticalloop_ops import compute_loop_closure_targets
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS

REQUIRED_KEYS = (
    'actions', 'executed', 'vec', 'first', 'rewards', 'modes', 'pose',
    'stats', 'counters', 'bot_visible', 'weapon', 'enemy_x',
)
OPTIONAL_KEYS = ('items', 'depth', 'goal', 'egomap', 'burst', 'seed', 'variant', 'scenario')
# Cache elements per step in fp16: Z_0 (96*6*8=4608) + M_0 (32*6*8=1536) + h_s1 (384) = 6528 * 2B
CACHE_BYTES_PER_STEP_FP16 = (96 * 6 * 8 + 32 * 6 * 8 + 384) * 2


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {}
    qs = np.percentile(arr, [0, 10, 25, 30, 50, 75, 90, 99, 100])
    keys = ('min', 'p10', 'p25', 'p30', 'p50', 'p75', 'p90', 'p99', 'max')
    return {k: round(float(v), 4) for k, v in zip(keys, qs)}


def _read_npy_shape(path: str) -> tuple[tuple[int, ...], str] | None:
    if not os.path.exists(path):
        return None
    arr = np.load(path, mmap_mode='r')
    return tuple(int(x) for x in arr.shape), str(arr.dtype)


def _dataset_groups(data_root: str) -> dict[str, list[str]]:
    r0 = sorted(glob.glob(os.path.join(data_root, 'r0', 'ep_*.npz')))
    r1 = sorted(glob.glob(os.path.join(data_root, 'r1', 'ep_*.npz')))
    obs = sorted(glob.glob(os.path.join(data_root, 'obs_v4_demo_*', 'ep_*.npz')))
    return {'r0': r0, 'r1': r1, 'obs_v4_demo': obs}


def _audit_group(name: str, files: list[str]) -> dict:
    key_counts = {k: 0 for k in REQUIRED_KEYS + OPTIONAL_KEYS}
    frame_shapes = {}
    total_steps = 0
    pose_all = []
    step_dists_same_life = []
    step_dists_first = []
    jump_gt96_first0 = 0
    jump_gt112_first0 = 0
    jump_gt256_first0 = 0
    jump_gt96_examples = []

    first0_count = 0
    first_step0_count = 0
    first_mid_count = 0
    first_mid_death_inc = 0
    first_mid_health_100 = 0
    w16_filled_steps = 0
    w16_filled_match_steps = 0

    # Combat/aim/stuck suitability stats
    fire_steps = 0
    hit_inc_steps = 0
    frag_inc_steps = 0
    weapon_switch_steps = 0
    dmg_taken_steps = 0
    bot_vis_steps = 0
    enemy_x_nonneg_steps = 0
    vis_and_enemy_x = 0
    vis_not_enemy_x = 0
    enemy_x_not_vis = 0
    fire_and_vis = 0
    hit_inc_and_vis = 0
    hit_inc_and_fire_window = 0
    pos_stuck_steps = 0
    pos_stuck_eligible = 0

    # Episode quality distributions
    ep_frags = []
    ep_deaths = []
    ep_net_frags = []
    ep_hits = []
    ep_lengths = []
    ep_stay_shares = []
    ep_stuck_shares = []

    # Loop-closure stats across radii (R=112 spec default, plus 64 and 48)
    lc_configs = ((112.0, 256.0, 400), (64.0, 256.0, 400), (48.0, 256.0, 400), (112.0, 256.0, 200))
    lc_pos = {cfg: 0 for cfg in lc_configs}
    lc_hist = {cfg: 0 for cfg in lc_configs}
    lc_per_map = {}

    for path in files:
        frames_path = path[:-4] + '.frames.npy'
        finfo = _read_npy_shape(frames_path)
        if finfo is not None:
            sig = f'{finfo[0][1:]}:{finfo[1]}'
            frame_shapes[sig] = frame_shapes.get(sig, 0) + 1

        with np.load(path) as z:
            zfiles = set(z.files)
            for k in key_counts:
                if k in zfiles:
                    key_counts[k] += 1

            actions = z['actions']
            executed = z['executed'] if 'executed' in zfiles else actions
            first = np.asarray(z['first'], dtype=bool)
            pose = np.asarray(z['pose'], dtype=np.float64)
            stats = np.asarray(z['stats'], dtype=np.float64)
            counters = np.asarray(z['counters'], dtype=np.float64)
            bot_vis = np.asarray(z['bot_visible'], dtype=bool)
            enemy_x = np.asarray(z['enemy_x'], dtype=np.int64)
            weapon = np.asarray(z['weapon'], dtype=np.int64)
            variant = str(z['variant']) if 'variant' in zfiles else 'unknown'

        T = len(actions)
        total_steps += T
        ep_lengths.append(T)
        pose_all.append(pose)

        # 1. first=1 semantics & W=16 fill ratio
        first0_count += int(first.sum())
        if first[0]:
            first_step0_count += 1
        mid_idx = np.flatnonzero(first[1:]) + 1
        first_mid_count += len(mid_idx)
        for idx in mid_idx:
            if counters[idx, 1] > counters[idx - 1, 1]:
                first_mid_death_inc += 1
            if abs(stats[idx, 0] - 100.0) < 1e-3:
                first_mid_health_100 += 1

        # Steps since last life start vs match start
        idx_arr = np.arange(T)
        life_start = np.maximum.accumulate(np.where(first, idx_arr, 0))
        w16_filled_steps += int(((idx_arr - life_start) >= 15).sum())
        w16_filled_match_steps += int((idx_arr >= 15).sum())

        # 2. Pose step deltas and unexpected jumps where first == 0
        if T > 1:
            dxy = np.hypot(pose[1:, 0] - pose[:-1, 0], pose[1:, 1] - pose[:-1, 1])
            f1 = first[1:]
            step_dists_first.append(dxy[f1])
            dxy_f0 = dxy[~f1]
            step_dists_same_life.append(dxy_f0)
            jump_gt96_first0 += int((dxy_f0 > 96.0).sum())
            jump_gt112_first0 += int((dxy_f0 > 112.0).sum())
            jump_gt256_first0 += int((dxy_f0 > 256.0).sum())
            if len(jump_gt96_examples) < 5:
                bad = np.flatnonzero((~f1) & (dxy > 96.0))
                for b in bad[:5 - len(jump_gt96_examples)]:
                    t = int(b + 1)
                    jump_gt96_examples.append({
                        'file': os.path.basename(path),
                        'step': t,
                        'dxy': round(float(dxy[b]), 2),
                        'deaths_prev': float(counters[t - 1, 1]),
                        'deaths_curr': float(counters[t, 1]),
                        'health_prev': float(stats[t - 1, 0]),
                        'health_curr': float(stats[t, 0]),
                    })

        # 3. Combat / aim / stuck suitability
        fire_mask = executed[:, 2] > 0
        fire_steps += int(fire_mask.sum())
        bot_vis_steps += int(bot_vis.sum())
        ex_nn = enemy_x >= 0
        enemy_x_nonneg_steps += int(ex_nn.sum())
        vis_and_enemy_x += int((bot_vis & ex_nn).sum())
        vis_not_enemy_x += int((bot_vis & ~ex_nn).sum())
        enemy_x_not_vis += int((~bot_vis & ex_nn).sum())
        fire_and_vis += int((fire_mask & bot_vis).sum())

        if T > 1:
            hit_inc = np.zeros(T, dtype=bool)
            hit_inc[1:] = counters[1:, 2] > counters[:-1, 2]
            frag_inc = np.zeros(T, dtype=bool)
            frag_inc[1:] = counters[1:, 0] > counters[:-1, 0]
            wep_chg = np.zeros(T, dtype=bool)
            wep_chg[1:] = (weapon[1:] != weapon[:-1]) & (~first[1:])
            dmg_taken = np.zeros(T, dtype=bool)
            dmg_taken[1:] = (stats[1:, 0] < stats[:-1, 0]) & (~first[1:])

            hit_inc_steps += int(hit_inc.sum())
            frag_inc_steps += int(frag_inc.sum())
            weapon_switch_steps += int(wep_chg.sum())
            dmg_taken_steps += int(dmg_taken.sum())
            hit_inc_and_vis += int((hit_inc & bot_vis).sum())
            # Fire may occur 0-2 steps before hitcount increments
            fire_recent = fire_mask.copy()
            fire_recent[1:] |= fire_mask[:-1]
            fire_recent[2:] |= fire_mask[:-2]
            hit_inc_and_fire_window += int((hit_inc & fire_recent).sum())

        # Positional stuck per evaluate.py rule (STUCK_STEPS=17, STUCK_DIST=32)
        ep_stuck = 0
        ep_elig = 0
        if T > STUCK_STEPS:
            # Window [t - STUCK_STEPS + 1 .. t] must have no enemy & no first
            no_bad = (~bot_vis) & (~first)
            csum = np.concatenate([[0], np.cumsum(no_bad.astype(np.int64))])
            win_ok = (csum[STUCK_STEPS + 1:] - csum[1:T - STUCK_STEPS + 1]) == STUCK_STEPS
            disp = np.hypot(pose[STUCK_STEPS:, 0] - pose[:-STUCK_STEPS, 0],
                            pose[STUCK_STEPS:, 1] - pose[:-STUCK_STEPS, 1])
            ep_elig = int(win_ok.sum())
            ep_stuck = int((win_ok & (disp < STUCK_DIST)).sum())
            pos_stuck_eligible += ep_elig
            pos_stuck_steps += ep_stuck

        # 4. Episode quality
        fr = float(counters[-1, 0]) if T > 0 else 0.0
        de = float(counters[-1, 1]) if T > 0 else 0.0
        hi = float(counters[-1, 2]) if T > 0 else 0.0
        ep_frags.append(fr)
        ep_deaths.append(de)
        ep_net_frags.append(fr - de)
        ep_hits.append(hi)
        ep_stay_shares.append(float((actions[:, 0] == STAY).mean()) if T > 0 else 0.0)
        ep_stuck_shares.append(float(ep_stuck / max(ep_elig, 1)) if ep_elig > 0 else 0.0)

        # 5. Loop-closure targets (reset at first=1, same ep_id across episode)
        ep_id = np.zeros(T, dtype=np.int64)
        for cfg in lc_configs:
            r, exc, mlag = cfg
            lbl, has_h = compute_loop_closure_targets(
                pose[:, :2], ep_id, reset=first, radius=r, min_excursion=exc, min_lag=16, max_lag=mlag
            )
            lc_pos[cfg] += int(lbl.sum())
            lc_hist[cfg] += int(has_h.sum())
            if cfg == (112.0, 256.0, 400):
                bucket = lc_per_map.setdefault(variant, {'pos': 0, 'hist': 0, 'total': 0})
                bucket['pos'] += int(lbl.sum())
                bucket['hist'] += int(has_h.sum())
                bucket['total'] += T

    pose_cat = np.concatenate(pose_all, axis=0) if pose_all else np.zeros((0, 3))
    same_d = np.concatenate(step_dists_same_life) if step_dists_same_life else np.zeros(0)
    first_d = np.concatenate(step_dists_first) if step_dists_first else np.zeros(0)

    lc_summary = {}
    for (r, exc, mlag) in lc_configs:
        key = f'R{int(r)}_exc{int(exc)}_lag{mlag}'
        pos_n = lc_pos[(r, exc, mlag)]
        hist_n = lc_hist[(r, exc, mlag)]
        lc_summary[key] = {
            'positive_steps': pos_n,
            'eligible_history_steps': hist_n,
            'rate_over_all': round(pos_n / max(total_steps, 1), 4),
            'rate_over_eligible': round(pos_n / max(hist_n, 1), 4),
        }

    lc_map_rates = {
        m: {
            'rate_over_all': round(v['pos'] / max(v['total'], 1), 4),
            'rate_over_eligible': round(v['pos'] / max(v['hist'], 1), 4),
            'steps': v['total'],
        }
        for m, v in sorted(lc_per_map.items())
    }

    return {
        'dataset': name,
        'episodes': len(files),
        'total_steps': total_steps,
        'frame_npy_signatures': frame_shapes,
        'key_presence': key_counts,
        'pose': {
            'x_quantiles': _quantiles(pose_cat[:, 0]),
            'y_quantiles': _quantiles(pose_cat[:, 1]),
            'angle_quantiles': _quantiles(pose_cat[:, 2]),
            'step_dxy_first0_quantiles': _quantiles(same_d),
            'step_dxy_first1_quantiles': _quantiles(first_d),
            'jumps_first0_gt96': jump_gt96_first0,
            'jumps_first0_gt112': jump_gt112_first0,
            'jumps_first0_gt256': jump_gt256_first0,
            'jump_gt96_examples': jump_gt96_examples,
        },
        'first_and_w16': {
            'first_total': first0_count,
            'first_at_step0': first_step0_count,
            'first_mid_match': first_mid_count,
            'first_mid_with_death_inc': first_mid_death_inc,
            'first_mid_with_hp100': first_mid_health_100,
            'w16_filled_life_share': round(w16_filled_steps / max(total_steps, 1), 4),
            'w16_filled_match_share': round(w16_filled_match_steps / max(total_steps, 1), 4),
        },
        'combat_aim_stuck': {
            'bot_visible_share': round(bot_vis_steps / max(total_steps, 1), 4),
            'enemy_x_nonneg_share': round(enemy_x_nonneg_steps / max(total_steps, 1), 4),
            'vis_and_enemy_x': vis_and_enemy_x,
            'vis_not_enemy_x': vis_not_enemy_x,
            'enemy_x_not_vis': enemy_x_not_vis,
            'fire_share': round(fire_steps / max(total_steps, 1), 4),
            'fire_when_bot_visible_share': round(fire_and_vis / max(fire_steps, 1), 4),
            'hit_inc_steps': hit_inc_steps,
            'hit_inc_when_vis_share': round(hit_inc_and_vis / max(hit_inc_steps, 1), 4),
            'hit_inc_after_fire_share': round(hit_inc_and_fire_window / max(hit_inc_steps, 1), 4),
            'frag_inc_steps': frag_inc_steps,
            'weapon_switch_steps': weapon_switch_steps,
            'dmg_taken_steps': dmg_taken_steps,
            'pos_stuck_share_eligible': round(pos_stuck_steps / max(pos_stuck_eligible, 1), 4),
            'pos_stuck_share_all': round(pos_stuck_steps / max(total_steps, 1), 4),
        },
        'episode_quality': {
            'frags': _quantiles(np.array(ep_frags)),
            'deaths': _quantiles(np.array(ep_deaths)),
            'net_frags': _quantiles(np.array(ep_net_frags)),
            'hits': _quantiles(np.array(ep_hits)),
            'length': _quantiles(np.array(ep_lengths)),
            'stay_share': _quantiles(np.array(ep_stay_shares)),
            'pos_stuck_share': _quantiles(np.array(ep_stuck_shares)),
        },
        'loop_closure': lc_summary,
        'loop_closure_R112_by_variant': lc_map_rates,
        'fp16_cache_gb_all': round(total_steps * CACHE_BYTES_PER_STEP_FP16 / (1024 ** 3), 3),
        'fp16_cache_gb_after_30pct_drop': round(total_steps * 0.70 * CACHE_BYTES_PER_STEP_FP16 / (1024 ** 3), 3),
    }


def main():
    p = argparse.ArgumentParser(description='Audit DoomCNN DM datasets for CorticalLoop Stage 0.')
    p.add_argument('--data-root', default='data/dm')
    p.add_argument('--out', default='reports/dm/corticalloop_stage0_audit.json')
    args = p.parse_args()

    groups = _dataset_groups(args.data_root)
    report = {'groups': {}, 'totals': {}}
    total_steps = 0
    for name, files in groups.items():
        res = _audit_group(name, files)
        report['groups'][name] = res
        total_steps += res['total_steps']

    report['totals'] = {
        'episodes': sum(len(v) for v in groups.values()),
        'total_steps': total_steps,
        'cache_bytes_per_step_fp16': CACHE_BYTES_PER_STEP_FP16,
        'fp16_cache_gb_all': round(total_steps * CACHE_BYTES_PER_STEP_FP16 / (1024 ** 3), 3),
        'fp16_cache_gb_after_30pct_drop': round(total_steps * 0.70 * CACHE_BYTES_PER_STEP_FP16 / (1024 ** 3), 3),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print(f'Wrote {args.out} (episodes={report["totals"]["episodes"]}, steps={total_steps})')


if __name__ == '__main__':
    main()
