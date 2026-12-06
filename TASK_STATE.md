# Task
Goal: FastLoopNet v5 — жёстко разделить System 1 (рефлексы/аим) и System 2 (память карты + петля повторов), убрать backdoor `surprise` из голов политики, честно обучать `W_t` через TTT-лосс и держать её весь матч в BC/DAgger. Длинное обучение (BC/DAgger/PPO) в этом этапе не запускать: довести код, тесты и короткие smoke до готовности.

Status: Steps 0–3 done. Follow-up (2026-12-06): BC v5 6 epochs + gate check, DAgger v5 2 rounds + gate check r2, then pre-PPO diagnosis/fixes. `W_t` collapse and DAgger `prev_actions` are fixed; `v5_ppo.cmd` is prepared for BC v5 ep6 (K=6, output on C:). PPO was not launched.

Follow-up progress:
- [x] Fix TTT target collapse: `proj_v` frozen for v5, layer-norm before the projection; test added (`ttt_loss 0.00218 → 4.36e-4` in 20 steps, `v_all` cosine 0.982 → 0.895).
- [x] 1-epoch BC v5 check on the full balanced dataset (v3 init, `d_fast=128`, `lr=1e-4`): 2508 batches / 17.14 min / 3.406 GB, `ttt_loss 0.00488`, `w_norm 2.78`, gate 0.121; live MAP03 4 matches: frags 0.5, shots 54, damage 122.5, stuck 0.336 — alive, not forward-only. Temp checkpoint deleted.
- [x] RAM fix and resume prep: frame memmaps caused +1.35 GB per 16 matches (old loader could hold all 537); each finished group is now released (1971 → 830 MB) and `release()` runs at epoch end. `--workers 2` in `v5_bc`.
- [x] Dry resume call: `--init runs/dm/fastloop_bc_v5.pt` keeps `d_fast=128`, `decoupled_plan=True`, gate `0.12323 → 0.12324`, `W0 2.7588 → 2.7598`; temp checkpoint deleted.
- [x] Warm restarted BC (4 more epochs, total 6): epoch 4 / total 6, 58.5 min, RSS peak 5.95 GB; holdout CE plateaus at 2.85 (epoch 3 best 2.8519, final 2.8627; delta 0.0108 < 0.05 → final `ep6` used, best copy deleted).
- [x] `v5_gate_check.cmd` on `fastloop_bc_v5_ep6.pt`: 12 runs × 12 matches. Zero-plan no longer collapses, K=6 is stable/helpful; full tables in `reports/dm/v5_gate_check.json` and the log.
- [x] DAgger v5 (2 rounds): audit fixed start ep6, 20 MAP02 + 2/map, all v5 flags, batch-steps 512; `--data-root` added after E: filled. r1 holdout 2.721 / move 0.740, gate 0.1284; r2 holdout 2.647 / move 0.760, gate 0.1450, W0 3.212; r2 collection is weak on OBSIDIAN (0.91 frags / 26 shots / 19.4% stuck).
- [x] Gate-check r2 (14 runs, incl. K=8 on MAP01/cig) + diag: MAP03 2.0 frags, cig 4.42 frags, MAP01 0.25 frags / 6.7 shots (passive); zero-plan healthy, freeze-memory better on MAP01 (1.17), K=4 best; K=6/K=8 no longer help.
- [ ] PPO (`v5_ppo.cmd`) intentionally not run; r2 is **not** recommended as a direct PPO start without addressing the OOD regression / W_t collapse.
- [x] Pre-PPO diagnosis: r2 `alpha` collapsed to **0.014** (ep6 0.986) and `prev_actions` used teacher `actions` (85.5% wrong). r2 STAY: 44.3% labels / 37.1% executed vs 5.8% demos; teacher Phase 2 returned STAY.
- [x] Fixes: v5 `W_t` anchor to `W0` (`alpha*W + (1-alpha)*W0`), planner `w_rms>=1e-2`, `executed` prev_actions, teacher Phase 2 `BACK` while turning; tests (507 passed).
- [x] Patched BC v5 ep6 MAP01: K4 `0.50` frags / `42.6` shots / `102.5` damage / `56.2%` stuck; K6 `0.83` / `26.1` / `127.1` / `60.9%`; `w_norm 2.93–3.45` (mean 3.20). Compatible but slightly weaker than pre-patch ep6.
- [x] PPO audit: init ep6 keeps gate `0.12735`/`W0 2.9462`; `--num-loops` added; 1024-step smoke K4 `41.6 FPS / 1.54 GB`, K6 `40.2 / 1.35`; output moved to `C:/DoomCNN_ppo_v5` because E: has ~2 GB.
- [ ] Next decision: delete `C:/DoomCNN_dagger` (5.0 GB) and run PPO from BC v5 ep6, K=6 (quality) or K=4 (speed). The 2-epoch r2+obs_v4 retrain is not recommended (r2 labels 44.3% STAY).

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
- Step 2 code: `src/doomagent/dm/fastloop.py` (v5 split, `plan_nav_head`, `norm_loop`, TBPTT depth, gate bias 6.0, frozen `proj_v` + layer-normed TTT target), `model.py` (`init_from` v5 slicing, `d_fast`-change skip, v5 detection), `train.py` (`--decoupled-plan/--seq-matches/--reflex-w/--ttt-w/--d-fast`, h carry, VRAM log, `seq.release()` per epoch), `data.py` (`SequentialMatchLoader`, real `first`/`prev_action`, `with np.load` handles, per-group frame-map release), `ppo.py` (`policy_logits`, critic `z_dim`, `ttt_w`, v5 construction), `agent.py` (`policy_logits`), `scripts/dm/dm_ppo.py` (v5 flags).
- Reports: `reports/dm/v5_bc_ep1_check.json` (1-epoch metrics + 4 live matches), `reports/dm/v5_bc_resume_dry.json` (init check), `reports/dm/v5_bc_resume.json` (4 restart epochs, final gate/W0, live diag), `reports/dm/v5_gate_check.json` (BC v5 gate), `reports/dm/v5_dagger_collect_r1.json`, `v5_dagger_collect_r2.json`, `v5_gate_r2.json`, `v5_dagger_r2.json` (DAgger audit/collection/training/gate/diag), `reports/dm/v5_w0fix.json` (pre-PPO diagnosis, fixes, patched ep6, PPO K smoke, disk).
- Pre-PPO code: `src/doomagent/dm/fastloop.py` (`anchor_w0`, `w_rms>=1e-2`, `alpha/eta` diag), `data.py` (`executed` loaded and used for `prev_action`), `train.py`/`ppo.py` (`batch['prev_action']`, `--num-loops`/`evaluate` K), `teacher.py` (Phase 2 `BACK`), tests.
- DAgger code: `scripts/dm/e9_dagger.py` (`--data-root`, default `data/dm`; v5 run used `C:/DoomCNN_dagger` after E: filled).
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
- RAM probe: 16 mapped matches = +1.35 GB working set (623 → 1971 MB); after the group release, moving to the next group drops to 830 MB (16 new maps). The old loader could hold all 537 maps (~41 GB).
- Restart dry call: `--init runs/dm/fastloop_bc_v5.pt` keeps `d_fast 128`, `decoupled_plan True`, gate `0.12323 → 0.12324`, `W0 2.7588 → 2.7598` (not reset); 33 batches, holdout move 0.825 / fire 0.902, `ttt_loss 0.00432`.
- Final BC v5 (after 4 restart epochs, total 6): rows `train_ce 2.426/2.250/2.162/2.106`, `holdout_ce 2.8598/2.8535/2.8519/2.8627`, `move 0.714/0.713/0.714/0.713`, `fire 0.897/0.895/0.897/0.896`, `ttt_loss ~0.0047–0.0049`, `w_norm ~1.5`, `plan_std ~0.11`; final gate `0.12735/0.12290/0.13192`, `W0 2.9462`.
- Gate check (12 matches each): zero-plan no longer collapses — MAP03 1.583 frags (same as baseline), K/D 1.111, h/s 0.261, damage 214.5; MAP01 0.667 frags, h/s 0.279, damage 127.6; cig 3.5 frags, h/s 0.401, damage 544.6. K=6 helps MAP01 (1.167 frags) and cig (6.417 frags), neutral on MAP03 (1.667). Freeze-memory is mixed. Full tables in `reports/dm/v5_gate_check.json`.
- Live diag on the final checkpoint (MAP03, 2 matches): `ttt_loss 0.0038`, `w_norm 1.50`, `surprise 0.674`, `plan_std 0.138`; seed 50000 1 frag / 106 shots / damage 300 / stuck 0.117; seed 50001 3 frags / 48 shots / damage 250 / stuck 0.540.
- DAgger v5 audit: `--start ep6`, 20 MAP02 + 2/map, all v5 flags, `--batch-steps 512`, `--workers 4`, `e9_dagger.py` lr 1e-4 / 3 epochs; dry init kept gate 0.12736 and W0 2.9466; weights 20:2 applied. First run failed on full E: (`frames.npy` write); `--data-root C:/DoomCNN_dagger` and r1-frame deletion after r1 training fixed it.
- DAgger collection: r1 (beta 0.3) MAP02 8.10 frags/175.7 shots/1.4% stuck, OBSIDIAN 5.54/123.7/0.8%; r2 (beta 0, student r1) MAP02 2.85/88.3/23.4%, OBSIDIAN 0.91/26.3/19.4%.
- DAgger training: r1 holdout 2.769→2.721, move 0.723→0.740, ttt 0.0054→0.0064, w_norm 0.984→0.491; r2 holdout 2.661→2.647, move 0.755→0.760, ttt 0.0064→0.0066, w_norm 0.398→0.354. Gate/W0: BC 0.12735/2.946 → r1 0.12843/3.077 → r2 **0.14500/3.212**.
- Gate-check r2: MAP01 0.250 frags / 6.7 shots / 42.9 damage / 30.2% stuck (passive; freeze-memory 1.167/22.8/118.3/41.1%), MAP03 2.000/44.0/223.3/28.5% (zero-plan 2.000/49.0/267.4/25.7%), cig 4.417/138.5/608.0/10.8%. K=4 best (K6 0.250/1.500/4.083; K8 0.417/—/3.833). Diag MAP01 `ttt 0.0069`, `w_norm 0.321`, `plan_std 0.180`; MAP03 `ttt 0.0068`, `w_norm 0.317`, `plan_std 0.180`.
- Pre-PPO diagnosis: ep6 `alpha 0.598/0.9856/1.0`, `eta 0.222/0.4725/0.5`, `w_norm 1.028/1.7216/3.02`, `ttt 0.0017`; r2 `alpha 0.0/0.0138/0.399`, `eta 0.006/0.3388/0.495`, `w_norm 0.044/0.3188/3.212`, `ttt 0.0067`. r2 `executed != actions` 85.5%; STAY labels 44.3% / executed 37.1% vs demos 5.8%.
- Fixes verified: v5 anchor formula, planner clamp, `executed` prev, Phase 2 BACK; 507 tests pass. Patched ep6 MAP01 K4 0.50 frags / 42.6 shots / 102.5 damage / 56.2% stuck; K6 0.833 / 26.1 / 127.1 / 60.9%; `w_norm 2.93–3.45` (mean 3.197), `ttt 0.003`.
- PPO audit: init mirror gate `0.12735`/`W0 2.9462`; `--num-loops` works; K4 smoke 41.55 FPS / 1.54 GB (collect 7.81 s, update 5.71 s, kl 0.0300, clipfrac 0.322); K6 40.24 / 1.35 (9.28, 4.16, 0.0180, 0.220). Disk C: 6.4 GB, E: 2.2 GB, `C:/DoomCNN_dagger` 5.0 GB; deleting → C: ~11.4 GB.
- PPO v5 smoke (2048 steps, 4 updates, `d_fast=128`, K=4, `ttt_w=0.05`): FPS **50.5/46.3/47.0/46.7**, VRAM **1.13→1.54 GB**, `kl 0.0011/0.0005/0.0003`, `clipfrac 0.040/0.015/0.002`, `w_norm 2.16/1.87/1.64`, `ttt_loss ~2e-6`, no early stop.
- OBSIDIAN dataset: 1,518 demo chunks of 17,754 (8.55%) unweighted; `--weight 11` → 50.7%, `--weight 16` → 59.9%.

Open assumptions and risks:
- The MAP03 collapse is attributed to the raw `surprise` head input + overgrown `W0`; v5 removes both paths. This is supported by the in-memory zero-surprise rescue and by the pure v5 conversion of BC v4: baseline 3 frags / 160 shots / stuck 0.023 on MAP03, zero-plan 1 frag / 50 shots / stuck 0.013.
- **Short fine-tune warning:** 66 seq-BC batches on 3 matches at `lr 3e-4` turned the working conversion into a forward-only policy (`0 shots`, `stuck 0.921`) while offline holdout stayed at `move 0.737` / `fire 0.868`. Offline accuracy does not catch live collapse; run `v5_gate_check.cmd` after BC v5, and if it drifts, lower the lr or freeze the reflex head for the first epoch.
- `v5_bc.cmd` starts from `fastloop_dagger_v3.pt` with `d_fast=128` and `lr=1e-4`: CNN/GRU/head warm-start, memory/planner/proj_z fresh. The final BC v5 is alive and zero-plan/K6-safe, but OBSIDIAN val_ood is weak (MAP01 0.67 frags, stuck 48.7%) and holdout CE plateaued at ~2.85, so more BC epochs are unlikely to help.
- **DAgger r2 is mixed:** MAP03/cig improved (frags 1.58→2.00, 3.42→4.42; K/D 0.89→1.08, 1.17→1.62; cig damage 520→608), but OOD MAP01 became passive (frags 0.67→0.25, shots 54→6.7, damage 128→43; stuck 48.7%→30.2%). `--freeze-memory` is much better on MAP01 (1.167 frags / 22.8 shots), so online TTT at r2 is harmful OOD; `w_norm` collapsed 1.52→0.35 and `ttt_loss` rose 0.0049→0.0066. `plan_gate` opened to 0.145 but zero-plan beats baseline on MAP01; K=4 is best, K6/K8 no longer help. PPO from r2 as-is is not recommended.
- **Pre-PPO fixes:** r2 `alpha` had collapsed to 0.014 (ep6 0.986), so the old `alpha*W` decayed `W_t` to zero; the v5 anchor to `W0` restores `w_norm 2.93–3.45`. DAgger `prev_actions` used teacher labels on 85.5% of steps; it now uses `executed`. Teacher Phase 2 no longer stands still. The patched ep6 MAP01 is slightly weaker than pre-patch (K4 frags 0.667→0.500, K6 1.167→0.833; stuck up ~8–18 pp, h/s up); the old checkpoint was trained under the old rule, so PPO should adapt. The 2-epoch r2+obs_v4 retrain is not recommended: r2 labels are 44.3% STAY (gear mode 60%, STAY 51%) and would reinforce passivity.
- The manifest stays 23 train + 5 val_ood for v4-vs-v5 comparability. MAP09 now passes the teacher gate and may be added to train after collecting 2–4 demos; MAP32 still fails (one-way pit) and stays out.
- Teacher validation does not store `path`, so the before/after `path` comparison is unavailable from that report.
- Gate checks and DAgger were run; `v5_ppo.cmd` was not (by instruction).

Log:
- Step 0: no env/data bug; dataset imbalance 91.45/8.55; offline fire P/R 0.822/0.882; live MAP03 forward-only with `surprise 7.46` / `ttt_loss 0.870` / `w_norm 8.86`; zero-surprise rescues (3 frags, 153 shots, stuck 0.092).
- Step 1: stuck-exit FSM (back 6 → turn ~90° to the open side → probe 6; repeat → opposite ~135° + next patrol point). OBSIDIAN validation 29/30: MAP09 `stuck 0.525 → 0.0038`, `damage 377 → 560`; MAP32 still rejected (`stuck 0.683`).
- Step 2: v5 split; `head` reads `h_actor`, `plan_nav_head` shifts move/turn only; stop-grad into memory/planner; `ttt_loss` trains `W0/proj_k/gates`; `SequentialMatchLoader` carries `W_t` across chunks; loop `norm_loop` + random `K∈{2..5}` + 2-step TBPTT; PPO pins K=4.
- Step 3: 501 tests pass; BC smoke 3.41 GB / `ttt_loss 5.8e-5` / `w_norm 1.65`; PPO smoke 46–50 FPS / 1.54 GB / stable KL; demo weight 16 → ~60%.
- Step 3 addendum: pure v5 conversion of BC v4 plays MAP03 (baseline 3 frags/160 shots/stuck 0.023; zero-plan 1 frag/50 shots/stuck 0.013). A 66-batch seq-BC fine-tune drifted to 0 shots/stuck 0.921 with good offline acc — live gate check is mandatory. Videos: `artifacts/dm/v5/bc_v5_from_v4_obs_map03.mp4` (2 frags/1 death in 40 s) and `bc_v5_warmstart_obs_map03.mp4` (inert negative).
- Follow-up final: TTT target fix (`proj_v` frozen + layer-norm, cosine 0.982→0.895), RAM group-release (1971→830 MB), warm restart total 6 epochs (train CE 2.426→2.106, holdout CE plateau 2.85, final gate 0.12735, W0 2.9462). Gate check: zero-plan no collapse (MAP03 1.583 frags, h/s 0.261, damage 214.5; cig 3.5 frags, h/s 0.401; MAP01 0.667 frags), K=6 helps (MAP01 1.167, cig 6.417, MAP03 1.667). BC saturated; DAgger is the next step, PPO directly is not recommended.
- DAgger v5: 2 rounds; r2 holdout 2.647 (from 2.863), move 0.760, gate 0.14500, W0 3.2116; MAP03 2.0 frags / K-D 1.08, cig 4.42 / 1.62. But OOD MAP01 regressed to 0.25 frags / 6.7 shots / 42.9 damage (stuck 30.2%); freeze-memory there is 1.167 / 22.8 / 118.3, so online TTT is harmful OOD; `w_norm` 0.35, K=4 best, K6/K8 no longer help. PPO not launched; r2 not recommended as a direct PPO start.
- Pre-PPO diagnosis/fixes: r2 `alpha 0.014` (ep6 0.986) caused the `W_t` collapse; `prev_actions` used teacher labels on 85.5% of DAgger steps; r2 STAY 44.3% labels/37.1% executed vs 5.8% demos; Phase 2 returned STAY. Fixed with v5 `W0` anchor, `w_rms>=1e-2`, `executed` prev_actions and Phase 2 BACK; 507 tests pass. Patched ep6 MAP01 K4 0.50/42.6/102.5/56.2%, K6 0.83/26.1/127.1/60.9%, `w_norm 2.93–3.45`. PPO smoke K4 41.6 FPS/1.54 GB, K6 40.2/1.35; C: 6.4 GB, E: 2.2 GB, delete C:/DoomCNN_dagger for 5.0 GB. Recommendation: direct PPO from ep6, K=6, output C:; no r2 retrain.

Next commands (not run in this session):
1. **Recommended:** delete `C:/DoomCNN_dagger` (5.0 GB, frees C: to ~11.4 GB) and run `runs\dm\v5_ppo.cmd` — PPO from `BC v5 ep6`, `--num-loops 6` (quality; K4 is the faster fallback), output `C:/DoomCNN_ppo_v5`, `plan_drop=0`, `ttt_w=0.05`, `stuck=-0.01`/`frag=1.4`/`damage=0.0075`/`explore=0.01`, prior `0.20→0.12`.
2. **Not recommended:** 2-epoch retrain on `r2 + obs_v4_demo` — r2 labels are 44.3% STAY (gear 60%, STAY 51%) and would reinforce passivity. If a retrain is needed, use only clean `obs_v4_demo` with the new anchor/executed-prev rule.
3. Gate checks (`v5_gate_check.cmd`, `v5_gate_r2.cmd`) are done; tables in `reports/dm/v5_gate_check.json` and `v5_gate_r2.json`.
