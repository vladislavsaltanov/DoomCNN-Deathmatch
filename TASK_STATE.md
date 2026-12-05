# Task
Goal: FastLoopNet v4 — убрать утечку рефлексов в `plan_vec`/`W_t` и расширить тренировочный пул до ~20–24 валидированных Deathmatch-карт OBSIDIAN. Длинное обучение (BC/DAgger/PPO) в этом этапе не запускать.
Status: ALL DONE — Step 0 audit, Step 1 OBSIDIAN pack, Step 2 v4 patch, Step 3 pipeline smoke. No long training was launched.

Affected files and callers:
- `research_log_dm.md` — Step 0 summary (5-model eval with damage, W_t ablation, thirds baseline vs frozen).
- `reports/dm/audit_5models_map02.json`, `reports/dm/audit_5models_map05.json` — 5 models × 12 matches, paired seeds.
- `reports/dm/fastloop_v3b_*.json`, `reports/dm/fastloop_v3b_map05_thirds.json`, `reports/dm/fastloop_v3b_map05_thirds_frozen.json` — v3b eval/ablation/thirds.
- Eval-only code: `scripts/dm/dm_eval.py` (`--reset-on-death`, `--freeze-memory`, hits/damage/per-match extras), `scripts/dm/dm_fastloop_thirds.py`, `src/doomagent/dm/agent.py`, `src/doomagent/dm/fastloop.py`, `src/doomagent/dm/evaluate.py`.
- Step 1 artifacts: `configs/dm/obsidian_gen_v1.cfg`, `configs/dm/obsidian_dm_v1.json`, `scripts/dm/dm_obsidian_pack.py`, `scripts/dm/dm_obsidian_validate.py`, `reports/dm/obsidian_dm_v1_pack.json`, `reports/dm/obsidian_dm_v1_validation.json`.
- Pack itself: `data/dm/obsidian_dm_v1.wad` (gitignored), raw `runs/dm/obsidian_dm_v1.zip` (gitignored).

Verified APIs (source or doc checked):
- `runs/dm/fastloop_ppo_v3b/best.pt` is bitwise identical to `step_00225k.pt` (step 225,280).
- `runs/dm/e9/g4a_rg_lru_h512_w128.pt` is BC-only: 8 epochs, 26,216 batches, holdout CE 2.769, 0 DAgger/PPO steps.
- `src/doomagent/dm/evaluate.py`: damage is the accumulated positive `DAMAGECOUNT` delta (same rule as `rlenv.step_parts`).
- BC/DAgger windows (`MatchSegments`, 32 steps, burn-in 8) call `forward_aux` without `h`, so `W_t` resets every window; PPO stores `h0` at `seg_len` boundaries and carries it across update windows (values continuous, gradients truncated).

Open assumptions:
- OBSIDIAN 21 does not place DM starts; `dm_obsidian_pack.py` strips monsters, adds 12 NavGrid-spread DM starts and a 12/12 ammo/health floor. OBSIDIAN MAP02/MAP05 are excluded from the split to avoid name clash with the classic `cig_with_unknown.wad` final exam.
- Teacher/v3b are OOD on OBSIDIAN layouts (stuck 38–50% even on connected maps with bot activity); `stuck` is reported but not a hard filter. Hard filter: static checks + NavGrid reachability + random-player load/activity.

Plan:
- [x] Step 0: close v3b audit — 5-model eval with `damage`, `frozen W₀` thirds on MAP05, log, commit.
- [x] Step 1: OBSIDIAN 32-map pack, post-processing, validation (31/32), manifest (23 train + 6 val_ood), log, commit.
- [x] Step 2: FastLoopNet v4 analysis + `plan_drop`/gated residual, backward-compatible loading, 61 tests, smoke eval.
- [x] Step 3: `--maps-file` in PPO/DAgger, chunked NavGrid (OOM fix), teacher/PPO/eval smoke on the 23-map pool.

Log:
- Step 0 results: `v3b 225k` MAP02 `5.42` frags / `K/D 2.10` / `damage 666.6`; OOD MAP05 `1.33` / `0.208` / `247.5`. Paired vs g4a: MAP02 `+1.17 [-1.00; +3.25]` ns, MAP05 `-0.42 [-1.67; +0.83]` ns. W_t ablation: MAP02 frozen `2.00` (sig `-3.42`), zero-plan `0.08` (sig `-5.33`), reset-on-death `5.33` ns; MAP05 frozen `1.25` ns, reset `0.92` ns, zero `0.25` sig. Thirds: baseline late surge `0.33 → 0.25 → 0.75` frags and `9 → 24` shots disappears under frozen W₀ (`0.58 → 0.25 → 0.42`, `14 → 7`).
- Step 1 results: 32 MAP01–MAP32 generated (55 s), post-processed to 12 NavGrid-spread DM starts + 12/12 ammo/health, 0 monsters. Validation: 31/32 pass (MAP20 rejected: match length 579); split 23 train + 6 val_ood, OBSIDIAN MAP02/MAP05 excluded from split as final-exam name clash.
- Step 2 results: `plan_gate` (64-d, −4 init) and training-only `plan_drop` added; old v3b loads with `plan_gate_on=False`; 61 tests pass; MAP05 smoke: zero-plan 2.4% hits/shot, frozen TTT 0.6 hits/shot, both run clean. BC/DAgger `W_t` window reset documented as the next gap (sequential state carry deferred).
- Step 3 results: `--maps-file` in `dm_ppo.py`/`e9_dagger.py`; `NavGrid` distance matrix chunked (2.4 GiB → ~0.13 GiB, MAP06 18.8 s); DAgger smoke on MAP03/MAP04 (2 matches each), PPO 2048 steps/4 updates (`clipfrac 0.128`, `plan_std 0.015`, gate mean 0.018, no OOM), eval v4 checkpoint on MAP01 OK (`damage 14`, `stuck 0.027`). Gate is closed at init: next run must start with BC v4/DAgger before long PPO. Temp smoke dirs removed; summary in `reports/dm/obsidian_v4_smoke.json`.
