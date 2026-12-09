# Task
Goal: CorticalLoop Stage 3.4: fix the three Stage 3 defects in one `arm_a_mf_v2` retrain (contractive loop, stronger VICReg, slot orthogonality), gate it, then Go/No-Go to Stage 4 (NO Stage 4 PPO yet, NO cig MAP05).
Status: v3 NO-GO (live frags 2.083 / stuck 14.81%, both red; plan worse than zero). RMS rescale closed (flag, default False). Next per user: v1-noRMS 24-match check (-> Stage 4 plan PPO from v1, K=4). NO Stage 4 yet, NO cig MAP05.
Affected files and callers:
- `TASK_STATE.md` (uncommitted tracking)
- `src/doomagent/dm/corticalloop.py` (DONE: Stage 2 System 2 + `clone()` + `encode_s1()` / `_encode_s1()` helper)
- `scripts/dm/build_corticalloop_s3_cache.py` (DONE: precomputed 538 eps / 564,517 steps fp16 `z0`/`m0`/`h_s1` cache on `E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16`)
- `src/doomagent/dm/model.py` (`init_from`, `load_model` backward compatibility for Stage 1 `bc_s1.pt`)
- `src/doomagent/dm/agent.py` (Stage 2 `encode_trunk` / `decode_logits` & ablations)
- `src/doomagent/dm/xray.py` (`CorticalLoop` Probe, `swa_attn`, `s_map`, `attention_overlay`, `loop_dx/dz`, `grad_norms`)
- `scripts/dm/dm_eval.py` (ablations: `--freeze-topdown`, `--shuffle-slots`, `--recall-once`, `--zero-aimstrip`, `--plan-noise-std`)
- `tests/dm/test_corticalloop_stage0.py` (all 9 contract tests + K={1..8} stability & slot_mass > 1/16 + grad isolation + X-Ray/ablations)
- `tests/dm/test_dm_rnn_g3b.py` & `tests/dm/test_dm_ppo.py` (legacy `RGLRU` tests removed)
- `src/doomagent/dm/corticalloop_graph.py` (DONE: `sample_actions_cpu`, `CorticalLoopRolloutGraph` T=1 CUDA Graph)
- `src/doomagent/dm/ppo.py`, `scripts/dm/dm_ppo.py`, `src/doomagent/dm/train.py`, `src/doomagent/dm/rlenv.py` (DONE: uint8 `Collector` + CUDA Graph + CPU sampling, `--no-cuda-graph`, worker/prefetch thread caps)
- `tests/dm/test_corticalloop_graph.py`, `reports/dm/corticalloop_win11_bench.json` (DONE: `<1e-6` CPU sampling, 64-step `<1e-5` eager-vs-graph, 500-replay `8.48x` speedup / `0.178 GB` reserved)
Verified APIs (source or doc checked):
- Stage 1 BC (`runs/dm/corticalloop_s1/bc_s1.pt`, best=epoch 4, `hflip=True`, `B=4 grad_accum=2`, peak VRAM `2.503 GB`): 24-match `OBSIDIAN MAP01`: `frags=2.583`, `stuck=15.38%`, `hits_per_shot=0.480`, `aim_on_fire=9.411°`, `||o_t||/||e_s1||=0.863`.
- Stage 2 verification (`pytest tests/dm/test_corticalloop_stage0.py tests/dm/test_xray.py tests/dm/test_dm_rnn_g3b.py tests/dm/test_dm_ppo.py -q`): **`60 passed` in 68.96s** (0 skipped, 0 failed).
- Legacy test inventory: `RGLRU` tests removed from `test_dm_rnn_g3b.py` and `test_dm_ppo.py`; shape-dependent legacy v3-v6 tests (`test_fastloop.py`, `test_fastloop_v5.py`, `test_fastloop_v6.py`, `test_dm_rnn*.py`, `test_dm_pool.py`); contract ecosystem tests (`test_dm_actions/agent/aim/auxtargets/config/dagger/data/ego/env/eval/evaluate/model/ppo/record/reports/teacher/train/variants/weapons`, `test_xray.py`, `test_corticalloop_stage0.py`).
- `/code-review` Stage 2 findings fixed: `e_slot` orthogonal `gain=0.25` keeps `slot_mass_min ~ 0.11 > 1/16`, `attn_mix` competition share fixed before cell normalization, `_collect_step_diagnostics` extracted, explicit `W_cold` respawn preservation verified in `test_s0_2`.
Open assumptions:
- Max `B=4` for any T=32 GPU work; one GPU process at a time; `reserved <= 5.5 GB`; never touch `cig MAP05` or launch Stage 4 PPO.
Plan:
- [x] Stage 0: Branch, 538-episode dataset audit, determinism runner, 9 contract tests (`e10005f`)
- [x] Stage 1: System 1 (`34eb80b`), 24-match `OBSIDIAN MAP01` Go passed (`d0a845c`)
- [x] Stage 2: System 2 (graph-safe) + X-Ray + RGLRU test cleanup + 9+ contract tests + `/code-review` -> verified: `60 passed`
- [x] Windows 11 Opts: CPU sampling (`logits_turn_all` + single `logp`), `T=1` CUDA Graph (`CorticalLoopRolloutGraph`), BC DataLoader thread/prefetch safety, eager-vs-graph `< 1e-5` & 500-step replay `reserved <= 5.5 GB`, before/after timings + `/code-review` -> verified: `64 passed` (`c892957`)
- [x] Stage 3 Cache (if time permits): Check `E:` space (204.1 GB free), precompute `fp16` `Z_0/M_0/h_s1` cache for Stage 3 -> verified: 538 eps / 564,517 steps / 6.865 GB (`183.22 GB` free), max diff vs fp32 `<= 0.00325` (`b3bc793`), `23 passed` in `test_corticalloop_graph.py` + `stage0`
- [x] Stage 3.1: Add `_encode_s2` / `encode_s2_from_cache` in `src/doomagent/dm/corticalloop.py`, Stage 3 cache loader + memory-forcing module `src/doomagent/dm/corticalloop_s3.py` (strict fp32, train/holdout split, `match_first` vs `first` respawn), and unit tests in `tests/dm/test_corticalloop_s3.py` -> verified: `19 passed` (`stage0`) + `3 passed` (`test_corticalloop_s3.py`)
- [~] Stage 3.2: Train Arm A & Arm B -> DONE (data in `reports/dm/corticalloop_s3_ab_report.json`; Arm A wins probes, MAP01 baseline 4.083)
- [x] Stage 3.3: Structural metrics + leak-free MAP02 probes + MAP01 sanity eval -> DONE in `corticalloop_s3_ab_report.json`; found 3 defects (norm drift K=1..8, weak VICReg, slot collapse)
- [x] Stage 3.4 T0–T5: contractive RMS rescale (`1e88f01`), VICReg 0.4/0.4/0.05 (`1b892d3`), `slot_ortho_w=0.25` (`b272932`), `--arms` + `seed_start`/`modes` (`f25be09`) -> verified: `30 passed`, old ckpt loads `ok 2580466`
- [x] Stage 3.4 T6: retrain done (`3051.1s`, reserved `0.666 GB`) -> PASS: norms ratio `1.000` K=1..8, `dc 0.1119`, `erank 26.51`, `slot_cos 0.1157`, `lc 0.7491>PCA`, `stuck_auc>PCA`, causality frags; FAIL: `pre_std 0.621<0.75`, `slot_mass_min 0.0096<0.0625`, MAP01 `stuck 14.82%`, `frags 3.25` borderline -> **NO-GO** (confirmatory not triggered: other gates red)
- [x] Stage 3.4 T7: verdict in `TASK_STATE.md` + `research_log_dm.md`, report committed; S3 dashboard card built (`0c5c93a`, `b8988d8`, `81d0499`, `a069c9c`, 11 passed)
Later (out of scope, do not do now):
- Stage 4 ACP + PPO (wait for user Go), Stage 5 Gate-check + `cig MAP05`
Log:
- Stage 2 DONE | verified: `60 passed` (`test_corticalloop_stage0.py`, `test_xray.py`, `test_dm_rnn_g3b.py`, `test_dm_ppo.py`) | System 2 graph-safe (`2.45M` params), X-Ray extended, `RGLRU` tests removed, `/code-review` fixes verified.
- Win11 Opts DONE (`c892957`) | verified: `64 passed` (`test_corticalloop_graph.py` + `stage0` + `dm_ppo` + `dm_train`), `8.48x` T=1 speedup (`40.96ms -> 4.83ms`), `cpu_sample=0.403ms`, `reserved=0.178GB`.
- Stage 3 Cache DONE (`b3bc793`) | verified: `23 passed` (`test_corticalloop_graph.py` + `stage0`), 538 eps (`564,517` steps, `6.865 GB`) cached to `E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16` (`183.22 GB` free), fp16 max diff `z0=0.00325`, `m0=0.00188`, `h_s1=0.00181`.
- Stage 3 A/B DONE (report committed) | Arm A `lc_auc 0.7185` > PCA 0.7042, Arm B failed (0.6456); MAP01 12-match baseline 4.083 / stuck 4.45% vs zero 3.0/13.3% vs frozen 1.25/44.8%. Defects: norms drift, weak VICReg, slot collapse.
- Stage 3.4 T0–T5 DONE (`1e88f01`, `1b892d3`, `b272932`, `f25be09`) | self-verified `30 passed in 69.42s`; `arm_a_mf.pt` loads into new arch `ok 2580466` (no new params). History note: `1e88f01` also carries earlier uncommitted `corticalloop.py` changes.
- Stage 3.4 T6 DONE (2026-12-09) | `arm_a_mf_v2` train `3051.1s`, reserved `0.666 GB`; MAP01 baseline `3.25` frags `[2.25, 4.333]` / stuck `14.82%` vs zero `3.0/13.31%` vs freeze `1.75/22.36%`; report `reports/dm/corticalloop_s3_v2_report.json`.
- Stage 3.4 T7 verdict **NO-GO** | PASS: norms `1.000`, dc `0.1119`, erank `26.51`, slot_cos `0.1157`, lc `0.7491`, stuck_auc `0.8223`, causality. FAIL: pre_std `0.621`, slot_mass_min `0.0096`, MAP01 stuck `14.82%`, frags `3.25` borderline (no confirmatory: other gates red). Next: user decision (v1 fallback to Stage 4 vs diagnose v2 vs v3 recipe) — Stage 4 NOT started.
- Diagnosis v1 vs v2 DONE (2026-12-09) | zero_plan bitwise identical per seed (regression in plan/memory weights); live paired: v1 baseline 5.4 frags/stuck 12.48% (plan helps, freeze 0.8/58.5%) vs v2 baseline 2.6/24.92% (plan harms; freeze 3.0 better than baseline); shuffle_slots = no-op ablation for CorticalLoop; slot-mass profiles cache≈live (v2 slot0 dead 0.005 both); stuck episodes: lower flip + pre_std. Choice: Variant 2 (PPO from v1 under RMS code, K=4, after 12-match confirm); v3 RMS-only fallback if confirm fails. Awaiting confirmation.
- Confirm v1-under-RMS RED (2026-12-09) | offline MAP02 intact (lc `0.7242`, stuck_auc `0.8065` > PCA; k4 geometry ≈ historical v1); live MAP01 12 baseline: frags `4.083` PASS / stuck `12.80%` FAIL (<10%), kd_total `1.167`. -> rollback v3 launched (`--recipe v1`: VICReg `0.1/0.1/0.02`, `slot_ortho_w=0`; `runs/dm/corticalloop_s3_v3`). v3 acceptance: live gates only (frags>=3.5, stuck<10%).
- Improvement track fixed with user corrections (2026-12-09): eval = 24 baseline paired / zero_plan 24 once as reference / freeze_memory 12; v3-red -> decide RMS first (rollback v1-noRMS + 24-match check + PPO K=4, or soft-damping A/B), NO scheduled sampling in cache, NO 320x240 in Stage 4 plan. Awaiting v3 final.
- v3 final NO-GO (2026-12-09) | offline best of three (lc `0.7448`, stuck_auc `0.8504`) but live MAP01 baseline `2.083` frags / stuck `14.81%` (zero `3.0/13.31%`, freeze `2.167/24.75%`): both live gates red, plan harms. RMS pattern: every live eval under RMS stuck 12.8-14.8% vs historical v1 4.45%. -> RMS closed behind flag (default off); v1-noRMS 24-match check next.
