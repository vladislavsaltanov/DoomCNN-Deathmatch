# Blocking-tracker design (staged: supervised pretrain → frozen-parent BC residual → PPO)

Date: 2026-12-11. Origin: architecture review P1 (`reports/dm/architecture_review_2026-12-10.md` §4).
Direction chosen by user: staged build (BC pretrain first, PPO after), parent frozen throughout.

## Intent and why

The policy's plan state contains a strong blocked/stuck signal that inference never uses:
linear probe on p_pre (student DAgger rollouts, grouped CV) gives stuck AUC **0.9421** and
log-disp17 R² **0.4271** (`scripts/dm/probe_disp17.py`, `reports/dm/probe_disp17_dagger.json`,
run on the stage4 parent best). MF stuck-head knowledge exists in p_pre geometry but is
discarded at decode. A tracker module makes "I have barely moved for ~17 steps" an explicit,
online, causal state and lets a gated escape residual perturb move/turn logits only when blocked.

Why now: current best (PPO-2 401k, `runs/dm/stage4_v1_ppo2/best.pt`) is at gate 4.708f /
stuck 0.41% (MAP01-24 serial) and fresh48 4.125f / 0.71%. The stuck ceiling is low, so the
tracker's job is (a) remove residual blocked episodes without paying frags, (b) add robustness
(bad-seed insurance), not to buy frags directly.

## Goals / non-goals / anti-goals

Goals:
- G1: online causal tracker state (EMA over per-step features) that predicts disp17/stuck
  at AUC ≥ 0.85 on held-out DAgger episodes with the **401k** weights (re-probe first).
- G2: escape residual (zero-init, gated) that improves teacher move/turn agreement in blocked
  windows offline without degrading non-blocked agreement.
- G3: live MAP01-24 non-inferiority on frags (≥ 4.5 vs 401k's 4.708) with stuck ≤ 0.41%,
  then fresh48 confirmation; only then a short PPO continuation training the residual by reward.

Non-goals: no MapLoop/odometry state (closed), no S1 changes, no parent retraining, no combat
(fire) residual from P1, no changes to rewards.

Anti-goals (kill criteria):
- Parent behavior changes when tracker is off (equivalence test must pass exactly).
- Residual fires outside blocked states (gate audit on dagger windows + live flip rate).
- Frags drop > 0.3 on screen → stop, tune gate scale down once, else close tracker line.

## Constraints (hard, from measurements)

- **Parent frozen.** BC fine-tune after PPO without anchor previously washed PPO gains and erased
  memory causality (DAgger fine-tune RED). All parent weights stay frozen in stages 1–2;
  the residual is zero-init so stage-1 start = exactly the 401k policy.
- **Default off.** New mode behind a flag (`tracker_on`, default False): old checkpoints load
  and behave bit-identically (unit test). Saving tracker params is automatic (state_dict), but
  loading is **not** (builder-check correction): `load_model` strict-loads, `net_from_state`
  builds a plain model, `init_from` whitelists prefixes, and the live `DMChooser` rebuilds and
  strict-loads — all four paths get the tracker-aware treatment in the resolutions section below.
- **Graph-safe.** Tracker ops are dense tensor ops inside the loop forward; no data-dependent
  Python control flow on GPU tensors; the T=1 CUDA-graph contract (`collect_diag=False`) must
  still hold (extend existing graph tests).
- **Reset semantics.** Tracker EMA state lives in `CorticalLoopState`, resets on
  first/respawn/match_first exactly like other state fields, detaches between PPO segments
  like other state tensors.
- Live gates strictly MAP01 seeds 50000–50023 (screen) / 51000–51047 (fresh48); MAP02 offline only.

## Approaches considered

A. **Inference-only wrapper** (online linear detector on p_pre + scripted escape override in
   eval/live): fastest falsifier (~30 min) but heuristic outside the policy, train/live mismatch,
   cannot improve through learning. Rejected as the build; kept as emergency falsifier only.
B. **BC-only residual** (tracker + residual trained on DAgger teacher actions, parent frozen):
   cheap and offline-measurable, but open-loop imitation of escapes; distribution shift once the
   residual changes behavior. Insufficient alone.
C. **PPO-only from the start** (tracker + residual by RL reward): directly optimizes the stuck
   reward component, but without supervised init the gate/residual must be discovered by RL —
   slower and harder to falsify cheaply first.
D. **Staged (chosen):** supervised tracker pretrain + frozen-parent BC residual (stage 1,
   offline-falsifiable) → live screen → short PPO continuation of tracker/residual only
   (stage 2, closed-loop). Each stage can kill the line cheaply; PPO starts from a sane gate.

## Design (staged)

### Stage 0 — re-probe on 401k (minutes, CPU/GPU)
Run `probe_disp17.py --ckpt runs/dm/stage4_v1_ppo2/best.pt`. Pass: stuck AUC ≥ 0.85 and
logdisp R² ≥ 0.30 (parent was 0.942/0.427). Fail → close tracker line, report numbers.

### Stage 1a — tracker module + supervised pretrain
New modules on `CorticalLoop` (active only when `tracker_on`):
- Per-step tracker input features available inside `encode_trunk`/`forward`:
  `p_pre`, Δz0 summary (z0 channel-mean difference vs previous step), prev-action embedding
  (reuse existing prev-action encoding if present, else one-hot→linear). Exact dims/decays are
  builder choices within: EMA bank over these features, decays in [0.8, 0.99], stored as
  `trk_ema` tensor(s) in `CorticalLoopState`.
- Heads: `trk_disp` → log1p(disp17) regression; `trk_stuck` → stuck logit (same pos_stuck label
  definition as the gate/probe). Optional `trk_bot` gate ("bot visible") **only if** bot-visibility
  labels exist in the DAgger recording (builder checks `data/dm/dagger_v1/*.npz` keys first;
  if absent, gate = sigmoid(trk_stuck) alone — do not invent labels).
- Escape residual: `trk_res` linear → Δmove_logits + Δturn_logits (dims from the existing heads),
  last layer zero-init, output scaled by gate `σ(trk_stuck)` (stop-grad on the gate: builder
  choice, default detached so BC/PPO cannot inflate the gate to cheat the residual path).
  Added after `decode_logits` inputs are computed (builder picks exact seam that works for
  BC, PPO and eval paths alike).

Training (new script `scripts/dm/train_tracker_bc.py`, reusing cache/label loaders from
`corticalloop_s3`/`probe_disp17`):
- Data: DAgger cache (`dagger_v1`, 46 eps) — on-policy states of the parent lineage; poses give
  disp17 targets; `load_episode_labels` gives pos_stuck and teacher actions.
- Frozen: every parent parameter. Trainable: tracker modules only. Optimizer AdamW lr ~1e-4–3e-4.
- Loss: disp MSE + stuck BCE + BC CE(move,turn) on full (residual-added) logits, with blocked
  windows up-weighted (builder-set weight, logged). 2–3 epochs over chunks (seg 32 like probe).
- Offline gates (grouped ep_idx%3 CV): AUC ≥ 0.85; teacher move+turn agreement in pos_stuck
  windows improves vs parent by a clear margin (target ≥ +3pp); non-blocked agreement drop ≤ 1%.
  Plus equivalence test: tracker_off outputs == parent outputs exactly on a fixed batch.

### Stage 1b — live screen
Eval flag to enable tracker in `eval_corticalloop_live.py` (builder: checkpoint-side flag or CLI,
must be explicit in the report JSON). MAP01-24 K=4 workers=2 vs 401k screen (4.708/0.41%).
Pass: frags ≥ 4.5 and stuck ≤ 0.41% and bad30=[]. If frags 4.2–4.5: one retry with gate scale
0.5. Below → close line after stage 1.

### Stage 2 — PPO continuation (only if 1b passes)
From stage-1 checkpoint: parent frozen (all), trainable = tracker modules + critic (fresh init
from stage-1/parent critic as available). New freeze option in the PPO path (`--freeze-parent`:
inverse of `--freeze-system1` semantics; builder implements minimally in `dm_ppo.py`/`ppo.py`).
Prior-KL anchor to the stage-1 reference model (existing mechanism) prevents drift.
Settings: ~200–300k steps, temp 0.5, lr 5e-6 actor / 3e-4 critic, rewards identical to PPO-2,
warp-p 0.5 kept identical to PPO-2 (builder-check corrected: isolate the tracker variable;
rewards/prior/temp read from PPO-2's `config.json`/`.cmd`, NOT `PPOCfg()` defaults), `--no-eval` +
external snapshot watcher from PPO-2 reused for step selection.
Gates: same screening protocol as PPO-2 (spaced snapshots MAP01-24 w2 → serial confirmatory
baseline24 + freeze12 → fresh48). Success: beats 401k on frags at gate+fresh paired, or equal
frags with stuck < 0.41%/0.71% and zero bad seeds. Else 401k remains best and tracker closes.

## Verification plan (per standing rules)
- New unit tests: tracker-off equivalence vs parent checkpoint; EMA reset on first/respawn;
  residual zero at init; CUDA-graph capture with tracker on; state detach between chunks.
- Post-implementation audit vs this doc before any completion claim (grep/run evidence, deviations listed).
- All metrics to `reports/dm/probe_disp17_401k.json`, `corticalloop_tracker_bc_report.json`,
  `tracker_*_select*.json`, `fresh48_tracker.json`; verdicts into `TASK_STATE.md` + research log; commits per stage.

## Risks
- Low stuck ceiling: improvement may be statistically invisible on 24 seeds; fresh48 (48) is the decider.
- False escapes cost frags (combat positioning disturbed) — gate scale screen and kill criteria above.
- EMA burn-in at segment boundaries in PPO (seg_len 32 vs decay 0.99 half-life ~69 steps):
  prefer decays ≤0.97 or accept constructor bias; builder measures grouped-CV with chunking identical to training.
- Distribution shift: tracker was probed on BC/DAgger student states; on 401k live states the
  signal may shift — stage 0 + stage 1b exist precisely to catch this before PPO money is spent.

## Builder-check resolutions (2026-12-11, supersede conflicting lines above)

Fresh builder-check (subagent, read doc + code + data) raised 5 questions; resolutions:

1. **Registration/loading (builder call).** Always-register `trk_*` modules. `net_from_state`
   infers `tracker_on` from `trk_*` key presence. Load paths (`load_model`, `init_from`,
   live `DMChooser` rebuild, PPO prior load) tolerate **missing `trk_*` only** (zero/identity
   init) and stay strict otherwise; `init_from` allowlist gains `trk_.`. Enabled-ness persists
   through checkpoints (no CLI-only state); an explicit CLI scale override may exist for screens.
2. **Stage-2 trainable set (builder call).** Trainable = `trk_res` (+ any residual-scale param)
   + `value_head`. The critic **is** `value_head` (inside CorticalLoop, already trained in 401k,
   inherited unchanged through stage 1) → warm start, critic-only warmup cut to 4096 steps.
   Detector heads (`trk_stuck`/`trk_disp`/`trk_bot`) frozen in stage 2.
3. **Bot gate (in, per P1 sketch).** Labels verified present (`bot_visible`, `enemy_x` in all 46
   dagger npz). Gate = `σ(trk_stuck)·(1−σ(trk_bot))`, **detached in both stages** — stage-2 RL
   shapes only the residual, never the detector semantics (PPO update has no supervised
   stuck/bot loss, so an attached gate would receive only reward gradient and corrupt meaning).
4. **Resets (builder call).** Tracker EMA + stored prev-z0 summary reset on `life_reset`
   (`first|respawn|match_first`, Δz0 = 0 on the reset step) — not match-only like `W_cold`.
   Disp17 loss masked within-life; stuck uses the existing 35-step/`compute_positional_stuck`
   label as provided. EMA bank may span the 35-step horizon (decays to 0.99 permitted).
5. **Cache provenance (verified by measurement).** All 75 non-loop/mem/w_nav/value/aux tensors
   are **byte-identical** between stage4 parent `best.pt` and PPO-2 401k (hash check 2026-12-11),
   so cached z0/m0/h_s1 measure live 401k features. No re-recording needed.

Corrections folded in: the residual must execute on **four** paths (BC cache decode, PPO update
decode, live eval decode, and the PPO collector CUDA graph's `decode_all_turn_logits_step` —
a decode-only seam would desync collection vs update logp); tracker state fields must be added
to every hand-enumerated plumbing site (`detach`, `copy_from_`, `init_state`, three state
constructors), not just the `fields()`-generic ones, with a tracker-on graph-vs-eager output
equality test (the `copy_from_` omission trap freezes EMA inside the graph silently);
stage-2 rewards = PPO-2 CLI overrides (frag 1.4, stuck −0.025, damage 0.0075, item 0.01,
explore 0.01, linger −0.005, territory −0.015, blind_fire −0.002, region 0.15, region_stay −0.01).

## Builder's remaining choices (not partner decisions)
Exact EMA decays/dims and feature concat; gate detach on/off (default detached); BC loss weights
and blocked-window weight; residual seam; freeze-flag plumbing; snapshot cadence in stage 2.
