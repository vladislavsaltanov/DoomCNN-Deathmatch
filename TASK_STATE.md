# Task
Goal: FastLoopNet v4 — убрать утечку рефлексов в `plan_vec`/`W_t` и расширить тренировочный пул до ~20–24 валидированных Deathmatch-карт OBSIDIAN. Длинное обучение (BC/DAgger/PPO) в этом этапе не запускать.
Status: Step 0 DONE (audit closed, committed). Step 1 BLOCKED — OBSIDIAN map generator is not installed; per user decision we are waiting for OBSIDIAN. Steps 2–3 not started.

Affected files and callers:
- `research_log_dm.md` — Step 0 summary (5-model eval with damage, W_t ablation, thirds baseline vs frozen).
- `reports/dm/audit_5models_map02.json`, `reports/dm/audit_5models_map05.json` — 5 models × 12 matches, paired seeds.
- `reports/dm/fastloop_v3b_*.json`, `reports/dm/fastloop_v3b_map05_thirds.json`, `reports/dm/fastloop_v3b_map05_thirds_frozen.json` — v3b eval/ablation/thirds.
- Eval-only code: `scripts/dm/dm_eval.py` (`--reset-on-death`, `--freeze-memory`, hits/damage/per-match extras), `scripts/dm/dm_fastloop_thirds.py`, `src/doomagent/dm/agent.py`, `src/doomagent/dm/fastloop.py`, `src/doomagent/dm/evaluate.py`.
- Step 1 artifacts (not created): `configs/dm/obsidian_dm_v1.json`, generator/validator scripts.

Verified APIs (source or doc checked):
- `runs/dm/fastloop_ppo_v3b/best.pt` is bitwise identical to `step_00225k.pt` (step 225,280).
- `runs/dm/e9/g4a_rg_lru_h512_w128.pt` is BC-only: 8 epochs, 26,216 batches, holdout CE 2.769, 0 DAgger/PPO steps.
- `src/doomagent/dm/evaluate.py`: damage is the accumulated positive `DAMAGECOUNT` delta (same rule as `rlenv.step_parts`).
- BC/DAgger windows (`MatchSegments`, 32 steps, burn-in 8) call `forward_aux` without `h`, so `W_t` resets every window; PPO stores `h0` at `seg_len` boundaries and carries it across update windows (values continuous, gradients truncated).

Open assumptions:
- OBSIDIAN (Doom map generator) must be installed/provided; only the Obsidian note app is present. No repo scripts/configs reference OBSIDIAN.
- Step 2 can be done without the map pack (architecture + smoke tests), but awaits the user's go after the Step 1 stop condition.

Plan:
- [x] Step 0: close v3b audit — 5-model eval with `damage`, `frozen W₀` thirds on MAP05, log, commit.
- [ ] Step 1: OBSIDIAN pack generation/validation — **BLOCKED** (tool missing; do not work around).
- [ ] Step 2: FastLoopNet v4 analysis + minimal `plan_drop`/gated residual changes + unit/smoke tests.
- [ ] Step 3: pipeline smoke tests (teacher/BC/DAgger/PPO on 20+ map pack).

Log:
- Step 0 results: `v3b 225k` MAP02 `5.42` frags / `K/D 2.10` / `damage 666.6`; OOD MAP05 `1.33` / `0.208` / `247.5`. Paired vs g4a: MAP02 `+1.17 [-1.00; +3.25]` ns, MAP05 `-0.42 [-1.67; +0.83]` ns. W_t ablation: MAP02 frozen `2.00` (sig `-3.42`), zero-plan `0.08` (sig `-5.33`), reset-on-death `5.33` ns; MAP05 frozen `1.25` ns, reset `0.92` ns, zero `0.25` sig. Thirds: baseline late surge `0.33 → 0.25 → 0.75` frags and `9 → 24` shots disappears under frozen W₀ (`0.58 → 0.25 → 0.42`, `14 → 7`).
- Step 1 check: no `OBSIDIAN.exe`/CLI/Python package; registry only shows the Obsidian notes app; `grep -ri obsidian` in repo is empty. User chose to wait for OBSIDIAN; Steps 2–3 paused.
