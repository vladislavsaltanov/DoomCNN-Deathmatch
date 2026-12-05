# Task
Goal: FastLoopNet v4 — убрать утечку рефлексов в `plan_vec`/`W_t` и расширить тренировочный пул до ~20–24 валидированных Deathmatch-карт OBSIDIAN. Длинное обучение (BC/DAgger/PPO) в этом этапе не запускать.

Status: Steps 0–5 done — OBSIDIAN pack + v4 patch + teacher-freeze fixes, then v4 Stage 1–3 (teacher demos → BC v4 → gate/zero-plan). DAgger v4 and PPO v4 were NOT launched. BC v4 is not usable on OBSIDIAN yet: it plays on cig MAP02 but is inert on OBSIDIAN maps even in-distribution (see Step 5 log).

Affected files and callers:
- `research_log_dm.md` — Steps 0–4 (5-model eval, W_t ablation, thirds, OBSIDIAN pack, v4, teacher diagnosis).
- `reports/dm/audit_5models_map02.json`, `reports/dm/audit_5models_map05.json` — 5 models × 12 matches, paired seeds.
- `reports/dm/fastloop_v3b_*.json`, `reports/dm/fastloop_v3b_map05_thirds.json`, `reports/dm/fastloop_v3b_map05_thirds_frozen.json` — v3b eval/ablation/thirds.
- Eval-only code: `scripts/dm/dm_eval.py` (`--reset-on-death`, `--freeze-memory`, hits/damage/per-match extras), `scripts/dm/dm_fastloop_thirds.py`, `src/doomagent/dm/agent.py`, `src/doomagent/dm/fastloop.py`, `src/doomagent/dm/evaluate.py`.
- Step 1/4 artifacts: `configs/dm/obsidian_gen_v1.cfg`, `configs/dm/obsidian_dm_v1.json`, `scripts/dm/dm_obsidian_pack.py`, `scripts/dm/dm_obsidian_validate.py`, `reports/dm/obsidian_dm_v1_pack.json`, `reports/dm/obsidian_dm_v1_validation.json`, `reports/dm/obsidian_v4_smoke.json`.
- Pack itself: `data/dm/obsidian_dm_v1.wad` (gitignored), raw `runs/dm/obsidian_dm_v1.zip` (gitignored).
- Step 4 code: `src/doomagent/dm/nav.py` (patrol ring in the largest component; sector-bbox clip), `scripts/dm/dm_obsidian_pack.py` (solid decor, doors, lifts, exits), `scripts/dm/dm_obsidian_validate.py` (teacher pass rule, MAP02/MAP05 exclusion), `scripts/dm/e9_dagger.py` (`--workers`, maps-file `bc_new` fix), `src/doomagent/dm/fastloop.py` (`plan_gate` init −2.0), `tests/dm/test_nav.py`, `tests/test_fastloop.py`.
- Step 5 artifacts (light, committed): `reports/dm/obs_v4_demo_summary.json`, `reports/dm/v4_bc_train.json`, `reports/dm/v4_bc_base.json`, `reports/dm/v4_bc_zero.json`, `reports/dm/v4_bc_frozen.json`, `reports/dm/v4_bc_gate.json`, `reports/dm/v4_bc_sanity.json`.
- Step 5 data/checkpoints (gitignored): `data/dm/obs_v4_demo_MAP*/` (23 dirs, 46 matches), `runs/dm/fastloop_bc_v4.pt`, `runs/dm/v4_bc.log`, `runs/dm/v4_gate_check.log`, `runs/dm/v4_teacher_demos.log`.

Verified APIs (source or doc checked):
- `runs/dm/fastloop_ppo_v3b/best.pt` is bitwise identical to `step_00225k.pt` (step 225,280) and loads with `plan_gate_on=False`, 61 state keys.
- `runs/dm/e9/g4a_rg_lru_h512_w128.pt` is BC-only: 8 epochs, 26,216 batches, holdout CE 2.769, 0 DAgger/PPO steps.
- `src/doomagent/dm/evaluate.py`: damage is the accumulated positive `DAMAGECOUNT` delta (same rule as `rlenv.step_parts`).
- BC/DAgger windows (`MatchSegments`, 32 steps, burn-in 8) call `forward_aux` without `h`, so `W_t` resets every window; PPO stores `h0` at `seg_len` boundaries and carries it across update windows (values continuous, gradients truncated).
- OBSIDIAN 21 keys (source `modules/ui_arch.lua`, `modules/miscellaneous.lua`, `modules/ui_pickups.lua`, `scripts/defs.lua`): themes are `original/epi/jumble/bit_mixed/psycho` (there is no `mixed`); ports are `boom/advanced/edge/zdoom` (there is no `limit_removing`); `float_size` 10–75; `STYLE_CHOICES = none/rare/few/less/some/more/heaps/mixed`. `--printref-json` never returned headless (two processes, no output after 35 min, killed).

Open assumptions:
- OBSIDIAN 21 does not place DM starts; `dm_obsidian_pack.py` strips monsters and solid decor, force-opens prefab doors/lifts, clears exit lines, then adds 12 NavGrid-spread DM starts and a 12/12 ammo/health floor.
- The teacher (10 actions, no "use") froze on 38–50% of steps when its patrol ring crossed disconnected NavGrid components (closed prefab doors/lifts/scenic pockets). The ring now uses only the largest component; the pack opens the connectors. `MAP09`/`MAP32` still fail the strict teacher gate and are excluded.
- ViZDoom reports self-referencing lines once in `sector.lines` (a WAD parse sees them twice), which used to create phantom walkable cells far outside the sector; the sector-bbox clip makes WAD and live NavGrid identical (MAP03: 0 mismatched cells).
- Final split: 23 `train` + 5 `val_ood` of 28/30 teacher-passed maps; OBSIDIAN `MAP02`/`MAP05` excluded as the classic final-exam name clash.

Plan:
- [x] Step 0: close v3b audit — 5-model eval with `damage`, `frozen W₀` thirds on MAP05, log, commit.
- [x] Step 1: OBSIDIAN 32-map pack, post-processing, validation (31/32), manifest (23 train + 6 val_ood), log, commit.
- [x] Step 2: FastLoopNet v4 analysis + `plan_drop`/gated residual, backward-compatible loading, 61 tests, smoke eval.
- [x] Step 3: `--maps-file` in PPO/DAgger, chunked NavGrid (OOM fix), teacher/PPO/eval smoke on the 23-map pool.
- [x] Step 4: diagnose teacher freezes, compact OBSIDIAN profile, door/lift/exit+decor cleanup, teacher validation (28/30), `plan_gate` −2.0, 2048-step PPO smoke.
- [x] Step 5 (this session): audit `v4_dagger.cmd`/`v4_ppo.cmd`, 23-map teacher demos, BC v4 (8 epochs), gate + zero-plan/frozen eval on MAP01. DAgger/PPO intentionally not run.

Log:
- Step 0 results: `v3b 225k` MAP02 `5.42` frags / `K/D 2.10` / `damage 666.6`; OOD MAP05 `1.33` / `0.208` / `247.5`. Paired vs g4a: MAP02 `+1.17 [-1.00; +3.25]` ns, MAP05 `-0.42 [-1.67; +0.83]` ns. W_t ablation: MAP02 frozen `2.00` (sig `-3.42`), zero-plan `0.08` (sig `-5.33`), reset-on-death `5.33` ns; MAP05 frozen `1.25` ns, reset `0.92` ns, zero `0.25` sig. Thirds: baseline late surge `0.33 → 0.25 → 0.75` frags and `9 → 24` shots disappears under frozen W₀ (`0.58 → 0.25 → 0.42`, `14 → 7`).
- Step 1 results: 32 MAP01–MAP32 generated (55 s), post-processed to 12 NavGrid-spread DM starts + 12/12 ammo/health, 0 monsters. Validation: 31/32 pass (MAP20 rejected: match length 579); split 23 train + 6 val_ood, OBSIDIAN MAP02/MAP05 excluded from split as final-exam name clash.
- Step 2 results: `plan_gate` (64-d, −4 init) and training-only `plan_drop` added; old v3b loads with `plan_gate_on=False`; 61 tests pass; MAP05 smoke: zero-plan 2.4% hits/shot, frozen TTT 0.6 hits/shot, both run clean. BC/DAgger `W_t` window reset documented as the next gap (sequential state carry deferred).
- Step 3 results: `--maps-file` in `dm_ppo.py`/`e9_dagger.py`; `NavGrid` distance matrix chunked (2.4 GiB → ~0.13 GiB, MAP06 18.8 s); DAgger smoke on MAP03/MAP04 (2 matches each), PPO 2048 steps/4 updates (`clipfrac 0.128`, `plan_std 0.015`, gate mean 0.018, no OOM), eval v4 checkpoint on MAP01 OK (`damage 14`, `stuck 0.027`). Gate is closed at init: next run must start with BC v4/DAgger before long PPO. Temp smoke dirs removed; summary in `reports/dm/obsidian_v4_smoke.json`.
- Step 4 results:
  - **Diagnosis:** teacher's dominant freeze is the no-path fallback `(STAY, turn 20°)` in `patrol` mode, not blocked movement: MAP07 316/350 stuck steps at one spot, MAP03 190/190. NavGrid had 20 (MAP07) and 9 (MAP03) floor components; the patrol ring mixed them (MAP07 `[2,0,2,2,17,15,14,2]`, MAP03 `[2,0,0,0,2,0,2,2]`), while all DM starts were in the largest. Prefab doors (`special=1`, door sector on the back side with `ceil==floor`), lifts (`103`+tag) and exit lines (`11/52`) survived `doors=none`/`steepness=none`; there were 106 doors, 50 lifts, 66 exit lines and 188 solid decorations over 32 maps.
  - **Fixes:** `NavGrid.patrol_ring` restricted to the largest component; sector-bbox clip removed phantom live cells from self-referencing lines; pack opens door/lift sectors, clears door/lift/exit specials, strips solid decorations (pillars, torches, lamps, trees, corpses on pikes, barrels). WAD/live NavGrid now match exactly (MAP03 13,297 cells, 0 diff). Fresh teacher on MAP03 seed 72000: `stuck 0.743 → 0.000`; MAP07: `stuck 0.334 → 0.001`.
  - **OBSIDIAN profile:** `port=boom` (zdoom = advanced + extra floors/Fragglescript; `limit_removing` not in this build), `theme=bit_mixed` (theme every 3–4 maps), static `float_size=16`, `length=game`, no outdoors/caves/liquids/hallways/teleports/doors/keys/switches/traps/cages/scenics/windows/beams/fences/porches/pictures, minimum brightness 128, monsters 1.0 (stripped afterwards).
  - **Teacher validation (1 match/map, pure teacher = beta 1.0):** 28/30 pass (`damage > 0`, `stuck_share < 0.15`, full length). Mean over passed: `frags 9.82` (median 9.5, min 3, max 24), `damage 1141.6` (median 1038), `stuck 0.002` (max 0.009). Rejected: `MAP09` (`stuck 0.525`, `damage 377`), `MAP32` (`stuck 0.384`, `damage 500`). Split: 23 `train` + 5 `val_ood` (`MAP01, MAP17, MAP23, MAP27, MAP31`); `MAP02`/`MAP05` excluded.
  - **`plan_gate`:** init `−2.0` (`sigmoid ≈ 0.119`, was 0.018); v3b loads unchanged (`plan_gate_on=False`, 61 keys). Unit tests: **74 passed** (`tests/test_fastloop.py`, `tests/dm/test_nav.py`, `test_dm_agent.py`, `test_dm_ppo.py`, `test_dm_evaluate.py`, `-m "not vizdoom"`).
  - **PPO smoke (2048 steps, 4 updates, new pack, hidden desktop):** `fps 42.36 → 41.31 → 40.34 → 41.12` (was 25.8 on the old pack; target 55–68 not reached), `clipfrac` 0.128–0.336, `plan_std 0.089` (was 0.015), gate mean 0.1192, `w_norm 3.44`, `ttt_loss 0.049`, no OOM, no NavGrid rebuild in PPO (map switches are env resets, collect time 9.3–10.7 s per 512 steps). `early_stop` on 2 of 4 updates is the open gate shifting the v3b policy; BC v4 trains the gate from init. Smoke dir removed; summary in `reports/dm/obsidian_v4_smoke.json`.
- Step 5 results:
  - **Audit:** `e9_dagger.py` does not add `--no-map-pose` itself; `runs/dm/v4_dagger.cmd` now passes `--train-extra "--plan-gate --plan-drop 0.35 --no-map-pose"`. PPO `plan_drop` is applied only in `train()`: `Collector.collect()` runs `model.eval()` (no drop) and `update()` runs after `model.train()` (`plan_drop=0.35`), so `old_logp`/`new_logp` would diverge; `runs/dm/v4_ppo.cmd` was switched to `--plan-drop 0.0` (no code change). Bonus: the first BC attempt failed because `v4_bc.cmd` lacked `--val none` (full GPU val game during training → `CUBLAS_STATUS_EXECUTION_FAILED`); fixed and restarted.
  - **Teacher demos:** 23/23 maps, 46 matches, 48,271 steps, no broken matches. Mean per match: `frags 8.80`, `deaths 3.17`, `hits 80.96`, `stuck 0.37%`, `path 26,620`, `length 1049.4`. `damage` is not stored in the BC npz; the same teacher's 1-match validation on the train maps gives `1169.1`.
  - **BC v4:** 8/8 epochs in **43.2 min** (65-min cap not hit), 11,608 batches, checkpoint `runs/dm/fastloop_bc_v4.pt`. Epoch 2 → 8: `holdout_ce 2.514 → 2.374`, `acc 0.341 → 0.375`, `move 0.781 → 0.803`, `turn 0.472 → 0.497`, `fire 0.914 → 0.921`, `ttt_loss 0.352 → 0.410`, `w_norm 7.80 → 8.91`, `plan_std 0.184 → 0.234`. Gate after BC: mean **0.177** (min 0.149, max 0.198), up from init 0.119.
  - **MAP01 (val_ood) baseline vs zero-plan, 12 matches (`K=4`):**

    | metric | baseline | zero-plan | frozen memory |
    |---|---|---|---|
    | frags | 0.000 | 0.167 | 0.083 |
    | kills | 0.000 | 0.167 | 0.083 |
    | deaths | 1.500 | 1.500 | 1.583 |
    | K/D (total) | 0.000 | 0.111 | 0.053 |
    | shots | 0.500 | 6.750 | 4.250 |
    | hits | 0.167 | 2.250 | 0.667 |
    | hits/shot | 0.125 | 0.136 | 0.013 |
    | damage | 2.083 | 22.500 | 7.500 |
    | items | 1.167 | 1.417 | 1.000 |
    | path | 7,098 | 4,756 | 5,681 |
    | stuck | 69.7% | 74.1% | 71.9% |

  - **Critical negative result:** BC v4 is inert on OBSIDIAN even on a **train** map (`MAP03`, 4 matches): `0 frags / 0 shots / damage 0 / stuck 81.6%`; `--zero-plan` on MAP03 is identical (`0 shots / 80.0%`). BC v3 on the same `MAP03` seeds acts (`0.5 frags / 75.5 shots / stuck 22.7%`), and BC v4 plays normally on **cig MAP02** (`3.0 frags / 96 shots / damage 350 / stuck 11.6%`). Offline on the `MAP03` demo, BC v4 predicts move/fire well (`move acc 0.859`, `fire acc 0.911`, fire predicted 646 vs 602 labels), so this is not a data-loading bug; it is BC compounding drift on OBSIDIAN with only 2 teacher matches per map (and a memory that trained worse: `ttt_loss 0.410`, `w_norm 8.91` vs BC v3's 0.061/3.47). Zero-plan removes the plan but does not rescue the OBSIDIAN reflex policy.
  - **Conclusion:** do not use this BC v4 for DAgger/PPO as-is. Next try should either collect substantially more teacher matches per map (8–12, not 2), weight the OBSIDIAN demos, and/or run DAgger from a BC checkpoint that actually plays the new maps; only after that consider PPO with `--plan-drop 0.0`.
  - Artifacts: `reports/dm/obs_v4_demo_summary.json`, `reports/dm/v4_bc_train.json`, `reports/dm/v4_bc_base.json`, `reports/dm/v4_bc_zero.json`, `reports/dm/v4_bc_frozen.json`, `reports/dm/v4_bc_gate.json`, `reports/dm/v4_bc_sanity.json`. Videos (gitignored): `artifacts/dm/v4/bc_v4_cig_map02.mp4` (seed 35002, 4 frags / 3 deaths) and `artifacts/dm/v4/bc_v4_obs_map03.mp4` (seed 50000, 0 frags, inert).
- Next commands (not run; wrap each in `scripts/dm/run_hidden.py`):
  - Teacher demos (23 train maps, 2 matches each, `beta=1.0`, hidden, `--workers 4`):
    `foreach ($map in (Get-Content configs/dm/obsidian_dm_v1.json | ConvertFrom-Json).maps.train) { ... python -m doomagent.dm.dagger --model runs/dm/fastloop_ppo_v3b/best.pt --out data/dm/obs_v4_demo_<map> --round 1 --beta 1.0 --workers 4 --no-live --pwad data/dm/obsidian_dm_v1.wad --doom-map <map> --seeds <lo>:<hi> }`.
  - BC v4: `dm.train m1 data/dm/r0 data/dm/r1 <23 demo dirs> --arch fastloop --init runs/dm/fastloop_dagger_v3.pt --plan-gate --plan-drop 0.35 --epochs 8 --batch-steps 512 --aux 1 --spatial 1 --no-map-pose --no-live --workers 4 --max-minutes 65 --out runs/dm/fastloop_bc_v4.pt`.
  - Gate check: `torch.sigmoid(load_model('runs/dm/fastloop_bc_v4.pt').plan_gate).mean()`; zero-plan vs baseline on `val_ood[0]` with `dm_eval --num-loops 4` twice (`--zero-plan`).
  - DAgger v4: `scripts/dm/e9_dagger.py --tag v4 --start runs/dm/fastloop_bc_v4.pt --maps-file configs/dm/obsidian_dm_v1.json --rounds 2 --epochs 3 --base-matches 8 --map-matches 4 --workers 4 --train-extra "--plan-gate --plan-drop 0.35"`.
  - PPO v4: `dm_ppo.py --init runs/dm/e9/e9_v4_r2.pt --out runs/dm/fastloop_ppo_v4 --arch fastloop --maps-file configs/dm/obsidian_dm_v1.json --plan-gate --plan-drop 0.35 --steps 500000 --warmup 16384 --seg-len 32 --n-envs 8 --horizon 256 --mb-windows 8 --epochs 3 --lr 7e-6 --critic-lr 3e-4 --clip 0.1 --temp 0.5 --prior 0.20 --prior-end 0.12 --ent 0.0005 --no-map-pose --eval-every 50000 --val-matches 4 --eval-workers 3 --ckpt-every 25000 --base-share 0.0 --reward frag=1.4 --reward damage=0.0075 --reward item=0.01 --reward explore=0.01 --reward linger=-0.005 --reward territory=-0.015 --reward blind_fire=-0.002 --reward region=0.15 --reward region_stay=-0.01`.
