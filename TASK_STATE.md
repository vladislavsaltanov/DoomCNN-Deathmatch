# Task
Goal: FastLoopNet v5 — жёстко разделить System 1 (рефлексы/аим) и System 2 (память карты + петля повторов), убрать backdoor `surprise` из голов политики, честно обучать `W_t` через TTT-лосс и держать её весь матч в BC/DAgger. Длинное обучение (BC/DAgger/PPO) в этом этапе не запускать: довести код, тесты и короткие smoke до готовности.

Status: Steps 0–3 in progress. Steps 0–2 done. Step 3 pending.

Progress:
- [x] Step 0: read-only диагностика паралича BC v4 на OBSIDIAN; отчёт и коммит.
- [x] Step 1: FSM выхода из застревания учителя; тесты; валидация OBSIDIAN; коммит.
- [x] Step 2: FastLoopNet v5 (разделение контуров, TTT-лосс, `SequentialMatchLoader`, стабилизация петли); коммит.
- [ ] Step 3: расширенные тесты, BC/PPO smoke, `.cmd` для v5; коммит.

Affected files and callers:
- `research_log_dm.md` — Steps 0–1.
- `reports/dm/s0_static.json`, `reports/dm/s0_bc_v4_diagnosis.json` — Step 0 artifacts.
- `reports/dm/s1_teacher_validation.json` — Step 1 30-map teacher validation (29/30; MAP09 rescued, MAP32 rejected).
- Step 0 probes (gitignored, `runs/dm/`): `_s0_eval.py`, `_s0_static.py`, `_s0_map03_*`, `_s0_cig02_*`.
- Step 1 code: `src/doomagent/dm/teacher.py` (FSM), `tests/dm/test_dm_teacher.py` (+5 tests).
- Step 2 code: `src/doomagent/dm/fastloop.py` (v5 split, `plan_nav_head`, `norm_loop`, TBPTT depth, gate bias 6.0), `model.py` (`init_from` v5 slicing, v5 detection), `train.py` (`--decoupled-plan/--seq-matches/--reflex-w/--ttt-w/--d-fast`, h carry), `data.py` (`SequentialMatchLoader`, real `first`/`prev_action`), `ppo.py` (`policy_logits`, critic `z_dim`, `ttt_w`, v5 construction), `agent.py` (`policy_logits`), `scripts/dm/dm_ppo.py` (v5 flags).

Verified APIs (source or run checked):
- `runs/dm/fastloop_bc_v4.pt` loads as `arch=fastloop`, `plan_gate_on=True`, `decoupled_plan=False`; `fast_mem.W0` norm 8.921 (v3 3.579, v3b 3.555).
- Offline BC v4 on `data/dm/obs_v4_demo_MAP03`: fire precision 0.822 / recall 0.882; move acc 0.859; fire acc 0.911.
- BC v4 dataset: 21,827 r0/r1 windows vs 2,039 OBSIDIAN-demo windows (91.45% / 8.55%); no `--weight` was used in `v4_bc.cmd`.
- Live BC v4 MAP03: forward-only (`move=FORWARD 1050/1050`, `fire=0`), `surprise mean 7.46`, `ttt_loss 0.870`, `w_norm 8.86`; cig MAP02: `surprise 4.0–5.0`, `ttt_loss 0.36–0.47`, 3–4 frags.
- Zeroing `head.weight[:, -1]` (surprise input) in memory rescues MAP03: 3 frags / 153 shots / damage 260 / stuck 0.092.

Open assumptions:
- The live MAP03 collapse is caused by the raw `surprise` input to the shared head plus an overgrown `W0`; the CNN/RGLRU reflexes are intact.
- OBSIDIAN demos must be weighted (unweighted they are 8.55% of BC windows; weight 16 puts them at ~60%).
- The current 23-train/5-val_ood manifest stays fixed for v4-vs-v5 comparability.
- MAP09 now passes the teacher gate; MAP32 still fails (one-way pit) and stays out.

Log:
- Step 0: no env/data bug; dataset imbalance 91.45/8.55; offline fire P/R 0.822/0.882; live MAP03 forward-only with `surprise 7.46` / `ttt_loss 0.870` / `w_norm 8.86`; zero-surprise rescues (3 frags, 153 shots, stuck 0.092). Details in `research_log_dm.md`, `reports/dm/s0_bc_v4_diagnosis.json`.
- Step 1: stuck-exit FSM (back 6 → turn ~90° to the open side → probe 6; repeat → opposite ~135° + next patrol point). 36 teacher tests pass. OBSIDIAN validation 29/30: MAP09 `stuck 0.525 → 0.0038`, `damage 377 → 560`; MAP32 still rejected (`stuck 0.683`). Aggregate over passed essentially unchanged (`frags 9.79`, `damage 1087`, `stuck 0.0018`).
- Step 2: v5 split implemented. `head` reads `h_actor` only; `plan_nav_head` shifts move/turn; fire/weapon isolated; `surprise` only `log1p` inside the planner; stop-grad `feat.detach()` into memory/planner. `ttt_loss` trains `W0/proj_k/gates` (0.2/0.05); `gate_alpha.bias=6.0`. `SequentialMatchLoader` carries `h/W_t` across 32-step chunks with real `first`/`match_first`/`prev_action` and per-match hflip. Loop: `norm_loop`, random `K∈{2..5}`, gradient only through the last 2 iterations; PPO pins `K=4`. Old v3b/v4 checkpoints load; `init_from` slices their heads into v5.
