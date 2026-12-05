# Task
Goal: FastLoopNet v5 — жёстко разделить System 1 (рефлексы/аим) и System 2 (память карты + петля повторов), убрать backdoor `surprise` из голов политики, честно обучать `W_t` через TTT-лосс и держать её весь матч в BC/DAgger. Длинное обучение (BC/DAgger/PPO) в этом этапе не запускать: довести код, тесты и короткие smoke до готовности.

Status: Steps 0–3 done. Long BC/DAgger/PPO not launched. Follow-up (2026-12-06): fixing the `proj_v`/TTT target collapse and protecting the warm start before the real BC v5 run.

Follow-up progress:
- [x] Fix TTT target collapse: `proj_v` frozen for v5, layer-norm before the projection; test added (`ttt_loss 0.00218 → 4.36e-4` in 20 steps, `v_all` cosine 0.982 → 0.895).
- [x] 1-epoch BC v5 check on the full balanced dataset (v3 init, `d_fast=128`, `lr=1e-4`): 2508 batches / 17.14 min / 3.406 GB, `ttt_loss 0.00488`, `w_norm 2.78`, gate 0.121; live MAP03 4 matches: frags 0.5, shots 54, damage 122.5, stuck 0.336 — alive, not forward-only. Temp checkpoint deleted.
- [ ] Full BC v5 (8 epochs) — **interrupted by the harness at epoch 4 due to low system memory** (not a training failure); checkpoint on disk is epoch 2. `v5_gate_check.cmd` not run. DAgger/PPO intentionally not run.

Progress:
- [x] Step 0: read-only диагностика паралича BC v4 на OBSIDIAN; отчёт и коммит.
- [x] Step 1: FSM выхода из застревания учителя; тесты; валидация OBSIDIAN; коммит.
- [x] Step 2: FastLoopNet v5 (разделение контуров, TTT-лосс, `SequentialMatchLoader`, стабилизация петли); коммит.
- [x] Step 3: расширенные тесты, BC/PPO smoke, `.cmd` для v5; коммит.

Affected files and callers:
- `research_log_dm.md` — Steps 0–3.
- `reports/dm/s0_static.json`, `reports/dm/s0_bc_v4_diagnosis.json` — Step 0 diagnosis.
- `reports/dm/s1_teacher_validation.json` — Step 1 30-map teacher validation (29/30; MAP09 rescued, MAP32 rejected).
- `reports/dm/s3_v5_smoke.json` — BC/PPO v5 smoke and dataset balance.
- Step 2 code: `src/doomagent/dm/fastloop.py` (v5 split, `plan_nav_head`, `norm_loop`, TBPTT depth, gate bias 6.0, frozen `proj_v` + layer-normed TTT target), `model.py` (`init_from` v5 slicing, `d_fast`-change skip, v5 detection), `train.py` (`--decoupled-plan/--seq-matches/--reflex-w/--ttt-w/--d-fast`, h carry, VRAM log), `data.py` (`SequentialMatchLoader`, real `first`/`prev_action`), `ppo.py` (`policy_logits`, critic `z_dim`, `ttt_w`, v5 construction), `agent.py` (`policy_logits`), `scripts/dm/dm_ppo.py` (v5 flags).
- Step 1 code: `src/doomagent/dm/teacher.py` (FSM), `tests/dm/test_dm_teacher.py` (+5 tests).
- Step 3 code: `tests/dm/test_fastloop_v5.py` (15 tests), `tests/test_fastloop.py` (VRAM test isolation).
- Step 3 scripts (gitignored, local): `runs/dm/v5_bc.cmd`, `v5_gate_check.cmd`, `v5_dagger.cmd`, `v5_ppo.cmd`; smoke cmds/logs `_v5_*`.
- Videos (gitignored): `artifacts/dm/v5/bc_v5_from_v4_obs_map03.mp4` (plays), `artifacts/dm/v5/bc_v5_warmstart_obs_map03.mp4` (inert after the 66-batch fine-tune).

Verified APIs (source or run checked):
- Old checkpoints load: `runs/dm/fastloop_ppo_v3b/best.pt` (`plan_gate_on=False`, `decoupled_plan=False`), `runs/dm/fastloop_bc_v4.pt` (`plan_gate_on=True`, `decoupled_plan=False`); v5 saves/loads with `decoupled_plan=True`.
- `init_from(v5, v4.state_dict())` slices `head`/`aux`/`ego` to `hidden` columns and `spatial`/`fwd` to `hidden+d_fast`, dropping the old surprise column; `plan_nav_head`/`norm_loop` stay fresh.
- Full non-vizdoom suite: **501 passed, 64 deselected**. v5 gradient contracts, K-stability, sequential W_t persistence/respawn and hflip tests pass.
- BC v5 smoke (23 OBSIDIAN matches, `d_fast=128`, seq, 66 batches): VRAM **3.41 GB**, `ttt_loss 5.8e-5`, `w_norm 1.65` (pre-`proj_v` fix).
- TTT target fix: `proj_v` frozen, layer-normed targets; `v_all` off-diagonal cosine 0.982 → 0.895; `ttt_loss 0.00218 → 4.36e-4` in 20 steps; `proj_v.grad is None`.
- 1-epoch BC v5 (full data, v3 init, `d_fast=128`, `lr=1e-4`): 2508 batches / 17.14 min / 3.406 GB; `ttt_loss 0.00488`, `w_norm 2.78`, `plan_std 0.097`, holdout move 0.704 / fire 0.894; live MAP03 4 matches: frags 0.5, shots 54, damage 122.5, stuck 0.336, gate 0.121.
- Full BC v5 partial (stopped at epoch 4 ~1900/2508): epoch 2 logged `train_ce 2.656`, `holdout_ce 2.837`, move 0.712 / fire 0.897, `ttt_loss 0.00447`, `w_norm 2.392`, `plan_std 0.104`, gate 0.123; epoch-4 first CE 2.280, move 0.818. Checkpoint `runs/dm/fastloop_bc_v5.pt` is epoch 2, not final.
- PPO v5 smoke (2048 steps, 4 updates, `d_fast=128`, K=4, `ttt_w=0.05`): FPS **50.5/46.3/47.0/46.7**, VRAM **1.13→1.54 GB**, `kl 0.0011/0.0005/0.0003`, `clipfrac 0.040/0.015/0.002`, `w_norm 2.16/1.87/1.64`, `ttt_loss ~2e-6`, no early stop.
- OBSIDIAN dataset: 1,518 demo chunks of 17,754 (8.55%) unweighted; `--weight 11` → 50.7%, `--weight 16` → 59.9%.

Open assumptions and risks:
- The MAP03 collapse is attributed to the raw `surprise` head input + overgrown `W0`; v5 removes both paths. This is supported by the in-memory zero-surprise rescue and by the pure v5 conversion of BC v4: baseline 3 frags / 160 shots / stuck 0.023 on MAP03, zero-plan 1 frag / 50 shots / stuck 0.013.
- **Short fine-tune warning:** 66 seq-BC batches on 3 matches at `lr 3e-4` turned the working conversion into a forward-only policy (`0 shots`, `stuck 0.921`) while offline holdout stayed at `move 0.737` / `fire 0.868`. Offline accuracy does not catch live collapse; run `v5_gate_check.cmd` after BC v5, and if it drifts, lower the lr or freeze the reflex head for the first epoch.
- `v5_bc.cmd` now starts from `fastloop_dagger_v3.pt` with `d_fast=128` and `lr=1e-4`: CNN/GRU/head warm-start, memory/planner/proj_z fresh. The 1-epoch check is alive but stuck is elevated (0.24–0.59 on 4 MAP03 seeds); the gate check decides whether this checkpoint is usable.
- The manifest stays 23 train + 5 val_ood for v4-vs-v5 comparability. MAP09 now passes the teacher gate and may be added to train after collecting 2–4 demos; MAP32 still fails (one-way pit) and stays out.
- Teacher validation does not store `path`, so the before/after `path` comparison is unavailable from that report.
- `v5_gate_check.cmd` and the long scripts were not run in this session.

Log:
- Step 0: no env/data bug; dataset imbalance 91.45/8.55; offline fire P/R 0.822/0.882; live MAP03 forward-only with `surprise 7.46` / `ttt_loss 0.870` / `w_norm 8.86`; zero-surprise rescues (3 frags, 153 shots, stuck 0.092).
- Step 1: stuck-exit FSM (back 6 → turn ~90° to the open side → probe 6; repeat → opposite ~135° + next patrol point). OBSIDIAN validation 29/30: MAP09 `stuck 0.525 → 0.0038`, `damage 377 → 560`; MAP32 still rejected (`stuck 0.683`).
- Step 2: v5 split; `head` reads `h_actor`, `plan_nav_head` shifts move/turn only; stop-grad into memory/planner; `ttt_loss` trains `W0/proj_k/gates`; `SequentialMatchLoader` carries `W_t` across chunks; loop `norm_loop` + random `K∈{2..5}` + 2-step TBPTT; PPO pins K=4.
- Step 3: 501 tests pass; BC smoke 3.41 GB / `ttt_loss 5.8e-5` / `w_norm 1.65`; PPO smoke 46–50 FPS / 1.54 GB / stable KL; demo weight 16 → ~60%.
- Step 3 addendum: pure v5 conversion of BC v4 plays MAP03 (baseline 3 frags/160 shots/stuck 0.023; zero-plan 1 frag/50 shots/stuck 0.013). A 66-batch seq-BC fine-tune drifted to 0 shots/stuck 0.921 with good offline acc — live gate check is mandatory. Videos: `artifacts/dm/v5/bc_v5_from_v4_obs_map03.mp4` (2 frags/1 death in 40 s) and `bc_v5_warmstart_obs_map03.mp4` (inert negative).

Next commands (prepared, not run; wrap ViZDoom runs in `scripts/dm/run_hidden.py`):
1. `runs\dm\v5_bc.cmd` — BC v5 from dagger_v3, `d_fast=128`, `lr=1e-4`, seq matches, demo weight 16, 8 epochs / 240 min (**interrupted by the harness at epoch 4; checkpoint = epoch 2**). Restart only after the user decides between a fresh 8-epoch run and a 6-epoch warm restart from the epoch-2 checkpoint.
2. `runs\dm\v5_gate_check.cmd` — MAP01/MAP03/cig MAP02: baseline/zero-plan/freeze-memory at K=4 and baseline at K=6 (not run; the epoch-2 checkpoint is not the final model).
3. `runs\dm\v5_dagger.cmd` — 2 rounds on the 23-map manifest (intentionally not run this session).
4. `runs\dm\v5_ppo.cmd` — 500k steps, `plan_drop=0`, `ttt_w=0.05`, K=4 (intentionally not run this session).
