# Blocking-Tracker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a causal blocking tracker (EMA state + disp/stuck/bot heads + gated zero-init escape residual) to CorticalLoop, pretrain it supervised on DAgger data with the 401k parent frozen, screen it live, then PPO-continue only the residual — without ever changing parent behavior when the tracker is off.

**Architecture:** Tracker features per step are `[p_pre(128), Δz0-mean(48), prev-action one-hot(24)]`; an EMA bank (decays 0.85/0.95/0.99) over a 200-d feature lives in `CorticalLoopState` and resets on `life_reset`. Small heads predict log-disp17 / stuck / bot-visible; a zero-init linear residual adds gated deltas to move/turn logits on all four execution paths (BC-cache decode, PPO update decode, live eval decode, collector CUDA graph). Stage 1 trains tracker-only by supervision + BC on teacher actions; stage 2 (only if the live screen passes) PPO-trains `trk_res` + `value_head` with everything else frozen.

**Tech Stack:** Python 3.12, PyTorch (strict fp32, CUDA), existing CorticalLoop/PPO/eval infrastructure, DAgger cache (`data/dm_cache_cl_fp16/dagger_v1`) + recordings (`data/dm/dagger_v1`).

**Spec:** `reports/dm/tracker_design_2026-12-11.md` (incl. Builder-check resolutions section — resolutions supersede conflicting lines).

## Global Constraints

- Parent (401k) weights frozen in all training stages; residual zero-init so stage starts are exactly the parent policy.
- `tracker_on` default False; old checkpoints (no `trk_*` keys) load and produce **bit-identical** outputs (tested).
- Tracker EMA resets on `life_reset` (`first|respawn|match_first`); Δz0 = 0 on reset steps; disp loss masked within-life.
- Gate = `σ(trk_stuck)·(1−σ(trk_bot))`, **detached** in both stages; detector heads frozen during stage-2 PPO.
- No data-dependent Python branching on GPU tensors in tracker ops (CUDA-graph contract, `collect_diag=False`).
- Live gates strictly OBSIDIAN MAP01: screen seeds 50000–50023, fresh48 seeds 51000–51047; MAP02 offline only; never cig MAP05.
- Kill criteria (from spec): Stage-0 probe AUC < 0.85 → close line. Stage-1b screen frags < 4.2 → close; 4.2–4.5 → one retry at gate scale 0.5.
- Stage-2 recipe = PPO-2's `.cmd` verbatim except the diffs listed in Task 7 (rewards are CLI overrides, not `PPOCfg()` defaults).

## Review Focus

1. **Old checkpoint without `trk_*` keys** (e.g. `runs/dm/stage4_v1_ppo2/best.pt`): must load and give identical logits — pinned by equivalence test in Task 2.
2. **Respawn mid-chunk**: EMA and Δz0 must reset at the reset position, no cross-life pairs in disp loss — synthetic test in Task 2.
3. **Collector CUDA graph silently skipping the residual** (train/live logp desync): graph-vs-eager output equality with tracker on over ≥ 8 steps — test in Task 4.
4. **False escapes during combat** (bot visibly strafing): residual norm ≈ 0 on bot-visible windows — audit metric computed in Task 5's report, asserted in its test.
5. **PPO segment carry dropping tracker state** (`detach`/`copy_from_` hand-enumerated sites): unit test in Task 2 asserts both carry `trk_ema`/`trk_prev_zm`.

## File Structure

- Modify: `src/doomagent/dm/corticalloop.py` — state fields, tracker modules/methods, decode seams, encode return arities.
- Modify: `src/doomagent/dm/model.py` — save/load/init_from tracker awareness (`save_model:359`, `init_from:372`, `net_from_state:415-424`, `load_model:455-474`).
- Modify: `src/doomagent/dm/agent.py` — DMChooser rebuild path (`:160-185` region) must construct tracker-aware models.
- Modify: `src/doomagent/dm/corticalloop_graph.py` — `_step_into_buffers` (`:123-140`) computes/passes tracker delta; `reset` zeroes tracker state.
- Modify: `src/doomagent/dm/corticalloop_s3.py` — the one `encode_s2_from_cache` decode call site passes tracker deltas (only if tracker_on; else unchanged behavior).
- Modify: `src/doomagent/dm/ppo.py` — `PPOCfg.freeze_parent` + freeze logic in `run()` (near `freeze_system1` handling).
- Modify: `scripts/dm/dm_ppo.py` — `--freeze-parent` CLI flag.
- Modify: `scripts/dm/probe_disp17.py` — unpack new `encode_s2_from_cache` arity.
- Modify: `scripts/dm/eval_corticalloop_live.py` — `--tracker-scale` arg, set on model, recorded in output JSON.
- Create: `scripts/dm/train_tracker_bc.py` — stage-1 supervised + BC-residual training, grouped-fold gate metrics, report JSON.
- Create: `tests/dm/test_corticalloop_tracker.py` — unit tests (equivalence, resets, zero-init, carry).
- Modify: `tests/dm/test_corticalloop_graph.py` — tracker-on graph-vs-eager equality test.
- Outputs: `reports/dm/probe_disp17_401k.json`, `reports/dm/corticalloop_tracker_bc_report.json`, `runs/dm/stage4_v1_ppo2_tracker/bc_tracker.pt`, `reports/dm/tracker_select_*.json`, `reports/dm/fresh48_tracker.json`.

### Fixed interfaces (all tasks use these exact names)

- `CorticalLoopState` gains `trk_ema: Tensor (B,600) fp32`, `trk_prev_zm: Tensor (B,48) fp32`.
- Constants in `corticalloop.py`: `TRK_X_DIM = 200` (128 p_pre + 48 Δzm + 24 prev-act one-hot), `TRK_DECAYS = (0.85, 0.95, 0.99)`, `TRK_EMA_DIM = 600`.
- `CorticalLoop.__init__(..., tracker_on: bool = False)`; modules always registered:
  `trk_head = Sequential(Linear(800,128), SiLU())`, `trk_disp/trk_stuck/trk_bot = Linear(128,1)`,
  `trk_res = Linear(128,24)` **zero-init weight and bias**; attribute `trk_scale: float = 1.0`.
- `tracker_features(p_pre, z0, prev_actions) -> Tensor[B,T,200]`: zm = `z0.float().mean(dim=2).reshape(B,T,48)`;
  one-hot from `prev_actions[...,0]` (9) and `[...,1]` (15); Δ part computed inside the scan (needs prev zm).
- `tracker_delta(p_pre, z0, prev_actions, state, life_reset) -> (d_move[B,T,9], d_turn[B,T,15], ema_last[B,600], zm_last[B,48], aux)`
  where `aux = {'trk_disp':[B,T], 'trk_stuck':[B,T], 'trk_bot':[B,T]}` (logits) or `None` when `not tracker_on`
  (then deltas are `None` too). EMA at reset positions = x_t (all banks); gate detached; residual × `self.trk_scale`.
- `encode_trunk` returns 8-tuple `(h_s1, p_pre, next_state, z0, m0, trk_dmove, trk_dturn, trk_aux)`;
  `forward`/`forward_aux` unpack it (`forward_aux` merges `trk_aux` into its aux dict).
- `encode_s2_from_cache` returns `(p_pre, next_state, diag, trk_dmove, trk_dturn, trk_aux)`.
- `decode_logits(..., trk_dmove=None, trk_dturn=None)`: adds `trk_dmove` to move logits and `trk_dturn`
  to turn logits at the same points where `delta_move`/`delta_turn` from `w_nav` are added (`:1486-1496`).
- `decode_all_turn_logits_step(..., trk_dmove=None, trk_dturn=None)`: T=1 shapes; turn delta broadcast
  `unsqueeze(1)` over the 9-move axis like `delta_turn` (`:1528-1529`).
- `model.net_from_state`: corticalloop branch passes `tracker_on=any(k.startswith('trk_') for k in state)`.
- `model.save_model`: when `getattr(model,'tracker_on',False)` is False, strip `trk_*` keys from the saved dict.
- `model.load_model`: corticalloop init_from fallback condition gains `or 'trk_head.0.weight' not in state`.
- `model.init_from`: allowed prefixes gain `'trk_.'`.

---

### Task 1: Stage 0 — re-probe tracker signal on 401k

**Files:**
- Run only (no code change). Output: `reports/dm/probe_disp17_401k.json`

**Interfaces:**
- Consumes: `scripts/dm/probe_disp17.py` as-is (current `encode_s2_from_cache` 3-tuple arity).
- Produces: pass/fail evidence for the whole line.

- [ ] **Step 1: Run the probe on the 401k checkpoint**

Run: `.venv/Scripts/python scripts/dm/probe_disp17.py --ckpt runs/dm/stage4_v1_ppo2/best.pt --out reports/dm/probe_disp17_401k.json`
Expected: JSON with p_pre inputs, `stuck_auc` and `logdisp_r2` (parent reference: 0.9421 / 0.4271).

- [ ] **Step 2: Apply the kill gate**

Pass iff `stuck_auc >= 0.85` and `logdisp_r2 >= 0.30`. If fail: stop, record numbers in `TASK_STATE.md`, close tracker line (no further tasks).

- [ ] **Step 3: Commit the report**

```bash
git add reports/dm/probe_disp17_401k.json TASK_STATE.md
git commit -m "docs(dm): tracker stage0 re-probe on 401k (AUC/R2 vs 0.85/0.30 gate)"
```

### Task 2: Tracker core in CorticalLoop (state, modules, eager decode seams)

**Files:**
- Modify: `src/doomagent/dm/corticalloop.py` (state `:72-140`, `__init__`, `init_state:1035`, constructors, `encode_trunk`, `encode_s2_from_cache:1270`, `decode_logits:1463`, `decode_all_turn_logits_step:1503`, `forward:1542`, `forward_aux:1586`)
- Modify: `src/doomagent/dm/corticalloop_s3.py` (the `encode_s2_from_cache`+decode call site in the Stage-3 loss)
- Modify: `scripts/dm/probe_disp17.py` (unpack site `:49`)
- Test: `tests/dm/test_corticalloop_tracker.py` (create)

**Interfaces:**
- Consumes: fixed interfaces above; existing `HEAD_SIZES`, `_resolve_resets` (life_reset source).
- Produces: `tracker_delta`, new encode arities, `decode_logits/decode_all_turn_logits_step` kwargs — used by Tasks 4–7.

- [ ] **Step 1: Write failing tests**

```python
def test_tracker_off_equivalence_with_parent_ckpt(): ...
    # load runs/dm/stage4_v1_ppo2/best.pt via load_model; record logits on a fixed
    # synthetic batch (seeded); assert model.tracker_on is False and logits unchanged
    # after re-loading with tracker modules present (Task 3 makes this pass).
def test_tracker_residual_zero_init(): ...
    # CorticalLoop(cfg, tracker_on=True, contractive_mode='none'); tracker_delta(...) -> d_move/d_turn all zero.
def test_tracker_ema_resets_on_life_reset(): ...
    # constant x_t sequence, life_reset at t=2: ema at t=2 equals x_2 for every bank; dzm at reset == 0.
def test_tracker_state_carry_detach_and_copy(): ...
    # init_state -> set trk_ema; detach() and copy_from_() preserve trk_ema/trk_prev_zm; max_abs_diff sees them.
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_tracker.py -q`
Expected: FAIL (no `trk_` attributes / signature errors).

- [ ] **Step 3: Implement state fields and plumbing**

Add `trk_ema`, `trk_prev_zm` to the dataclass and **every** hand-enumerated site: `detach()`,
`copy_from_()`, `max_abs_diff()`, `init_state()`, and every `CorticalLoopState(` construction
(find all via `grep -n "CorticalLoopState(" src/doomagent/dm/corticalloop.py` — includes
`encode_s1`, `encode_s2_from_cache:1297`, `encode_trunk` next_state builds). `clone()` is
`fields()`-generic and needs no change. Zero-init in `init_state`.

- [ ] **Step 4: Implement tracker modules and `tracker_delta`**

In `__init__`: always build `trk_head/trk_disp/trk_stuck/trk_bot/trk_res` per fixed interfaces
(zero-init `trk_res`). `tracker_delta`: features → sequential EMA scan over T (reset positions:
ema = x_t, dzm = 0) → trunk → heads → gate `σ(stuck)·(1−σ(bot))` **detached** → residual split
9/15 × gate × `trk_scale`. When `not self.tracker_on`: return `(None, None, state.trk_ema, state.trk_prev_zm, None)` untouched.

- [ ] **Step 5: Wire encode/decode seams (eager paths)**

`encode_trunk`: after `_encode_s2`, call `tracker_delta` with its `life_reset`, write
`ema_last/zm_last` into the constructed `next_state`, extend return to the fixed 8-tuple.
`forward` passes deltas to `decode_logits`; `forward_aux` also merges `trk_aux`.
`encode_s2_from_cache`: same, fixed 6-tuple return. `decode_logits`/`decode_all_turn_logits_step`
gain `trk_dmove/trk_dturn` kwargs per fixed interfaces. Update **all** callers found by
`grep -rn "encode_s2_from_cache(\|encode_trunk(" src scripts tests` (incl. `corticalloop_s3.py`
decode site — pass deltas only when `tracker_on`, else pass `None`).

- [ ] **Step 6: Run tests (tracker + regression)**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_tracker.py tests/dm/test_corticalloop_s3.py tests/dm/test_corticalloop_ms_ccl.py -q`
Expected: PASS (equivalence test may still fail until Task 3 — if so, note and proceed; it must pass after Task 3).

- [ ] **Step 7: Commit**

```bash
git add src/doomagent/dm/corticalloop.py src/doomagent/dm/corticalloop_s3.py scripts/dm/probe_disp17.py tests/dm/test_corticalloop_tracker.py
git commit -m "feat(dm): tracker core - EMA state, heads, gated zero-init residual on eager decode paths"
```

### Task 3: Checkpoint plumbing (save/load/init_from/agent)

**Files:**
- Modify: `src/doomagent/dm/model.py` (`save_model:359`, `init_from:372`, `net_from_state:415-424`, `load_model:455-474`)
- Modify: `src/doomagent/dm/agent.py` (`:160-185` DMChooser rebuild — read first, adapt minimally)
- Test: `tests/dm/test_corticalloop_tracker.py` (append roundtrip tests)

**Interfaces:**
- Consumes: Task 2 modules/flag. Produces: old-ckpt load + tracker-ckpt roundtrip used by Tasks 5–7.

- [ ] **Step 1: Write failing tests**

```python
def test_old_ckpt_loads_identical(): ...        # parent best.pt: tracker_on False, logits == pre-change reference values from Task 2 test
def test_tracker_ckpt_roundtrip(): ...          # tracker_on model -> save_model -> load_model: tracker_on True, trk_res weights equal, logits equal
def test_init_from_tracker_ckpt(): ...           # init_from accepts trk_* (allowlist) without RuntimeError
```

- [ ] **Step 2: Run to verify fail**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_tracker.py -q`
Expected: FAIL (strict-load missing-key errors).

- [ ] **Step 3: Implement per fixed interfaces**

`net_from_state` corticalloop branch: `tracker_on=any(k.startswith('trk_') for k in state)`.
`load_model`: fallback condition gains `or 'trk_head.0.weight' not in state`.
`init_from`: allowed prefixes += `'trk_.'`. `save_model`: strip `trk_*` when not tracker_on.
`agent.py`: ensure the rebuilt model is constructed via `net_from_state`-equivalent detection
(read the site first; smallest change that makes a tracker checkpoint load there).

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_tracker.py tests/dm/test_corticalloop_s3.py -q`
Expected: PASS incl. Task-2 equivalence test.

- [ ] **Step 5: Commit**

```bash
git add src/doomagent/dm/model.py src/doomagent/dm/agent.py tests/dm/test_corticalloop_tracker.py
git commit -m "feat(dm): checkpoint plumbing for tracker (presence detection, trk-tolerant loads, strip-on-save)"
```

### Task 4: Collector CUDA-graph path executes the residual

**Files:**
- Modify: `src/doomagent/dm/corticalloop_graph.py` (`_step_into_buffers:123-140`, `reset:158`)
- Test: `tests/dm/test_corticalloop_graph.py` (append tracker-on equality test)

**Interfaces:**
- Consumes: Task 2 `tracker_delta` + `decode_all_turn_logits_step(trk_dmove=…, trk_dturn=…)`; graph input buffers (z0 zm / prev_action / reset flags already present in `_step_into_buffers` — read `:85-140` first).
- Produces: collect-vs-update logp consistency for stage-2 PPO.

- [ ] **Step 1: Write failing test**

```python
def test_graph_tracker_matches_eager_multi_step(): ...
    # tracker_on model, trk_res set to known non-zero weights; run eager loop 8 steps vs
    # CorticalLoopRolloutGraph 8 steps on same inputs; assert move/turn logits allclose (fp32 tol 1e-5).
```

- [ ] **Step 2: Run to verify fail**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_graph.py -q -k tracker`
Expected: FAIL (graph ignores residual).

- [ ] **Step 3: Implement**

In `_step_into_buffers`: compute `tracker_delta` for the single step (T=1 tensors from the
existing buffers; `life_reset` from the step's first/respawn/match_first buffers), write
`ema_last/zm_last` into the static state buffers (the `copy_from_` path — verify the graph's
state write-back copies the new fields), pass squeezed deltas to
`decode_all_turn_logits_step`. `reset()` must zero `trk_ema/trk_prev_zm` (via `init_state`).
No Python branching on tensor values.

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_graph.py tests/dm/test_corticalloop_tracker.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/doomagent/dm/corticalloop_graph.py tests/dm/test_corticalloop_graph.py
git commit -m "fix(dm): tracker residual executes in collector CUDA graph (graph==eager test)"
```

### Task 5: Stage-1 training script + offline gates

**Files:**
- Create: `scripts/dm/train_tracker_bc.py`
- Output: `reports/dm/corticalloop_tracker_bc_report.json`, `runs/dm/stage4_v1_ppo2_tracker/bc_tracker.pt`

**Interfaces:**
- Consumes: Tasks 2–3 (`tracker_on` model, `encode_s2_from_cache` 6-tuple, `decode_logits(trk_dmove=…)`),
  `_pad_chunk`/`load_cached_episode`/`load_episode_labels` from `corticalloop_s3`, probe chunking pattern from `probe_disp17.py:41-61`.
- Produces: stage-1 checkpoint consumed by Tasks 6–7; gate metrics in the report JSON.

- [ ] **Step 1: Smoke-inspect data keys once**

Run a one-off python snippet printing `list(_pad_chunk(ep,0,32).keys())` and `list(load_episode_labels(it).keys())`
for one dagger episode; confirm teacher move/turn target keys, `pos_stuck`, `bot_visible`, pose source.
Expected: keys identified; if a named key differs, use the real one and note it in the commit body.

- [ ] **Step 2: Write `train_tracker_bc.py`**

CLI: `--ckpt runs/dm/stage4_v1_ppo2/best.pt --folds 01|all --epochs 3 --lr 3e-4 --out runs/dm/stage4_v1_ppo2_tracker/bc_tracker.pt --report reports/dm/corticalloop_tracker_bc_report.json`.
Behavior: load parent, `tracker_on=True`, freeze every parameter except `trk_*`.
Chunk loop exactly like the probe (seg 32, state detach per chunk, `first`=`respawn` array,
`match_first` from chunk). Forward: `encode_s2_from_cache` → `decode_logits(cached h_s1, p_pre, trk_dmove=…, trk_dturn=…)`.
Loss per valid position: `CE(move)+CE(turn)` vs teacher (teacher move conditioning as in s3 loss),
blocked positions (`pos_stuck==1`) weighted ×3.0 on the CE terms; `+ BCE(trk_stuck, pos_stuck)`;
`+ BCE(trk_bot, bot_visible)`; `+ MSE(trk_disp, log1p(disp17))` masked within-life (no pair crossing
a reset). AdamW on tracker params only.
Gate pass (eval mode, no grad, held fold `ep_idx%3==2` when `--folds 01`): stuck AUC ≥ 0.85;
teacher move+turn agreement in `pos_stuck` windows ≥ parent +3pp (parent = same forward with
deltas zeroed); non-blocked agreement drop ≤ 1%; mean |delta| on bot-visible windows ≈ 0
(report value; assert < 10% of mean |delta| on blocked windows). Equivalence: tracker-off logits
vs parent ckpt logits max-diff = 0 on one batch.
`--folds all` retrains on all 46 episodes with identical hyperparams and writes the shipped ckpt
(report records both runs; shipped ckpt = all-folds).

- [ ] **Step 3: Run fold-split training + gates**

Run: `.venv/Scripts/python scripts/dm/train_tracker_bc.py --folds 01 --epochs 3`
Expected: report JSON with gate metrics; all thresholds met or stop and record (kill criteria).

- [ ] **Step 4: Retrain on all folds**

Run: `.venv/Scripts/python scripts/dm/train_tracker_bc.py --folds all --epochs 3`
Expected: `bc_tracker.pt` saved via `save_model` (tracker_on=True, `trk_*` present — verify by reload).

- [ ] **Step 5: Commit**

```bash
git add scripts/dm/train_tracker_bc.py reports/dm/corticalloop_tracker_bc_report.json
git commit -m "feat(dm): stage-1 tracker BC training (frozen parent) + offline gate report"
```

### Task 6: Eval wiring + live screen (stage 1b)

**Files:**
- Modify: `scripts/dm/eval_corticalloop_live.py` (`--tracker-scale` arg; after `load_model`, `model.trk_scale = args.tracker_scale`; include `tracker_scale` in output dict)
- Output: `reports/dm/tracker_select_bc.json`

**Interfaces:**
- Consumes: Task 5 `bc_tracker.pt` (auto-detected `tracker_on` via Task 3). Produces: pass/kill evidence for stage 2.

- [ ] **Step 1: Implement `--tracker-scale`**

Default 1.0; when passed, set attribute on the loaded model. No other eval changes
(freeze-mode semantics unchanged; note in report if freeze is run later).

- [ ] **Step 2: Run live screen**

Run: `.venv/Scripts/python scripts/dm/eval_corticalloop_live.py --ckpt runs/dm/stage4_v1_ppo2_tracker/bc_tracker.pt --ks 4 --n 24 --mode baseline --workers 2 --out reports/dm/tracker_select_bc.json`
Expected (pass): frags ≥ 4.5, stuck ≤ 0.41%, `bad30=[]` (401k reference screen: 4.708/0.41%).
4.2–4.5 frags → one retry with `--tracker-scale 0.5`. Below 4.2 → close line, record verdict, stop.

- [ ] **Step 3: Commit**

```bash
git add scripts/dm/eval_corticalloop_live.py reports/dm/tracker_select_bc.json TASK_STATE.md
git commit -m "docs(dm): tracker stage-1b live screen vs 401k (pass/kill per design)"
```

### Task 7: Stage-2 PPO (freeze-parent) + selection gates

**Files:**
- Modify: `src/doomagent/dm/ppo.py` (`PPOCfg.freeze_parent: bool = False`; in `run()` freeze logic: if `pc.freeze_parent`, `requires_grad_(n.startswith('trk_res.') or n.startswith('value_head.'))` for all named params; assert not both freeze flags)
- Modify: `scripts/dm/dm_ppo.py` (`--freeze-parent` flag → cfg field)
- Create: `runs/dm/stage4_v1_ppo2_tracker/ppo.cmd` (derived from `runs/dm/stage4_v1_ppo2.cmd`)
- Test: `tests/dm/test_corticalloop_tracker.py` (append trainable-set test)

**Interfaces:**
- Consumes: Tasks 2–4 (tracker executes in update + collector graph), Task 6 pass. Produces: stage-2 snapshots for selection.

- [ ] **Step 1: Write failing test**

```python
def test_freeze_parent_trainable_set(): ...
    # build tiny PPOCfg(freeze_parent=True) path via dm_ppo arg parsing or ppo helper:
    # after freeze application, trainable names == trk_res.* + value_head.* only.
```

- [ ] **Step 2: Run to verify fail, implement flag, run to pass**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_tracker.py -q -k freeze_parent`
Expected: FAIL before, PASS after. Also run a 4096-step smoke PPO (`--steps 4096 --out <tmp>`) — must complete without NaN/shape errors (graph collector with tracker on).

- [ ] **Step 3: Launch stage-2 training (background)**

Derive `.cmd` from `runs/dm/stage4_v1_ppo2.cmd` with exactly these diffs:
`--init runs/dm/stage4_v1_ppo2_tracker/bc_tracker.pt`, `--out runs/dm/stage4_v1_ppo2_tracker/ppo`,
`--steps 250000`, `--warmup 4096`, `--lr 5e-6`, `--freeze-parent` (replacing `--freeze-system1`);
everything else identical (warp-p 0.5, prior 0.03→0.02, temp 0.5, rewards, ckpt-every 50000).
Launch training + watcher in parallel:
`.venv/Scripts/python scripts/dm/watch_latest_ckpts.py --dir runs/dm/stage4_v1_ppo2_tracker/ppo --total 250000`
(same background-launch pattern as PPO-2; outputs are per-file, no shared state).

- [ ] **Step 4: Selection screening (after training completes)**

List `step_*.pt` snapshots; screen final + every ~50k snapshot chained workers=2 MAP01-24 K4
(same command shape as PPO-2 screening) → `reports/dm/tracker_ppo_select_<name>.json`.
Pick winner by frags with stuck ≤ 401k's 0.41% preferred; no bad30.

- [ ] **Step 5: Confirmatory gates for the winner**

Serial baseline24 (`--workers 1`) + freeze12 → `reports/dm/tracker_ppo_serial24.json`,
`reports/dm/tracker_ppo_freeze12.json`; paired vs 401k serial episodes (frags/stuck).
Then fresh48 seeds 51000–51047 workers=2 → `reports/dm/fresh48_tracker.json`, paired vs
401k fresh48 (`reports/dm/fresh48_ppo2_401k.json`: 4.125/0.71%).
Success (spec): beats 401k frags paired at gate+fresh, or equal frags with stuck lower and zero bad seeds.

- [ ] **Step 6: Commit**

```bash
git add src/doomagent/dm/ppo.py scripts/dm/dm_ppo.py tests/dm/test_corticalloop_tracker.py reports/dm/tracker_ppo_select_*.json reports/dm/tracker_ppo_serial24.json reports/dm/tracker_ppo_freeze12.json reports/dm/fresh48_tracker.json TASK_STATE.md
git commit -m "docs(dm): tracker stage-2 PPO verdict vs 401k (screen/serial/fresh48)"
```

### Task 8: Records + post-implementation audit

**Files:**
- Modify: `TASK_STATE.md`, `research_log_dm.md`
- Modify (only if trivial): `scripts/dm/mini_dashboard.py` jobs/milestones entries for tracker stages

- [ ] **Step 1: Forced audit vs design doc**

Enumerate every design item (stage gates, freeze sets, gate detach, resets, four-path execution,
kill criteria, gate thresholds) and verify each with grep/run evidence — not memory.
List every deviation explicitly in `TASK_STATE.md`; fix or record-with-reason before reporting done.

- [ ] **Step 2: Record verdicts**

TASK_STATE lines per stage with exact numbers; research-log section for the tracker line
(closed or adopted). If adopted as new best: copy winning ckpt to its folder's `best.pt`
(hash-verify equality, as done for PPO-2 401k).

- [ ] **Step 3: Final test sweep + commit**

Run: `.venv/Scripts/python -m pytest tests/dm/test_corticalloop_tracker.py tests/dm/test_corticalloop_graph.py tests/dm/test_corticalloop_s3.py tests/dm/test_corticalloop_ms_ccl.py -q`
Expected: all PASS. Commit records.

---

## Self-review notes (author, pre-handoff)

- Spec coverage: Stage 0 → Task 1; tracker module/residual/freeze/equivalence → Tasks 2–4;
  BC pretrain + offline gates → Task 5; live screen + kill criteria → Task 6; PPO + selection
  → Task 7; records/audit → Task 8. Bot-gate, detach, life_reset, four-path graphs, reward
  overrides, cache validity — all pinned in Global Constraints / fixed interfaces.
- Each task ends independently testable; no task depends on unverified later work except
  Task 7 Step 3 (correctly gated on Task 6 pass).
