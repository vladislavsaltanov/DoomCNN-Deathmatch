# Stage A TRILOOP Assembly Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native inline). Steps use checkbox (`- [ ]`) syntax.

**Goal:** Assemble TRILOOP inside CorticalLoop (`loop_variant='triloop'`): S1 vision tract (H2 ckpt) + proximity encoder (H1 run3 ckpt) feeding a shared-weight 3-pass loop (vision → proximity → both/System2), train loop+memory+heads by BC on a rebuilt cache, pass offline bars + live smoke absolute bars.

**Architecture (owner notation + independence ruling 2026-12-12, minimax-audited):** H1 -> H3; H2 -> H3; State-heads + H1 + H2 -> H3 -> Loop, with STRICT branch independence: vision branch (1 iter: FiLM + vision tokens, own hot/cold memory) and proximity branch (1 iter: prox tokens only, NO FiLM, own hot/cold memory + own descriptor, no vision-derived init) compute independent readouts (per-branch readout projections); state-heads = both memories' readouts (e_hot/e_cold x2); H3 fuses branch CONCLUSIONS (residual form, h3_out zero-init) → third shared pass (System-2 smoothing, both token sets + both memories) → p_pre. Static per-pass write coefficients (0.3/0.6/1.0) scale increments per phase. Proximity tokens: standardized log-depth (buffers 5.5070/0.9196) + conf + cos/sin → MLP + bearing embedding. Decode unchanged. Train-only seeded noise (§2.5). (Token-level fusion and sequential routing both superseded — audit F1-F8 applied; divergence MSE replaced by fusion hinge.)

**Tech Stack:** PyTorch (.venv CUDA), existing Stage3 cache/BC machinery adapted; live eval via eval_corticalloop_live.py.

**Spec:** `reports/dm/TRILOOP_plan_2026-12-12.md` §1, §2.4–2.7, §3 Stage A, §4 ablations; ARDwRNI queued entry in TASK_STATE (minimax conditions).

## Global Constraints

- 401k fully discarded: no init/fallback/reference anywhere in assembly or gates (absolute bars only).
- Tracts: H2 vision ckpt + H1 run3 proximity ckpt are the ONLY initializations; frozen during cache BC, thawed small-LR after (plan).
- Decode as base: move/turn from p_pre via w_nav; fire/weapon from h_s1 (Invariant 3). Turn untouched by proximity.
- Cache rebuilt with new tracts (old S3 cache invalid — H2 defect #7 price); dirs r0+r1+obs_v4_demo+h2_round0.
- Commit per task; TASK_STATE at each bar verdict.

## Review Focus

- Old-ckpt loading regression: non-triloop models must load bit-identically (existing tests + stage0 suite).
- Proximity sign/order errors (bearing flip) → token order test vs H1 encoder on synthetic frame batch.
- Cache/live mismatch (stack=1 in cache builder vs live stack=4 — backbone uses last frame only; verify by equality test on one episode).
- Divergence penalty collapsing tracts to same output (walkability heads trivially agree) → fusion AUC bar is the guard, reported per-pass.
- ARDwRNI inclusion creep: ablation only after smoke, with plan §2.5/K-cap amendments as explicit owner gate (minimax conditions).

---

### Task 1: TRILOOP loop variant + proximity integration

**Files:**
- Modify: `src/doomagent/dm/corticalloop.py` (BidirectionalCorticalLoop.forward prox_tokens/pass_coefs; CorticalLoop loop_variant param, proximity module, prox token builder, _encode_s2 triloop branch, encode_s2_from_cache prox args, train-only seeded noise)
- Modify: `src/doomagent/dm/proximity.py` (calibration constants export)
- Modify: `src/doomagent/dm/model.py` (auto-detect `proximity.` keys → triloop)
- Test: `tests/dm/test_triloop_stageA.py` (new), existing stage0/s3 suites must stay green

**Interfaces:**
- Produces: `CorticalLoop(..., loop_variant='triloop')`; `forward` unchanged signature; `encode_s2_from_cache(..., prox=None)` where prox=(depth (B,T,16), conf_logit (B,T,16)) optional.
- Produces: `model.proximity` = ProximityEncoder; `model.prox_tokenize(depth, conf_logit) -> (BT,16,D_LOOP)`.
- Loop: `forward(..., prox_tokens=None, pass_coefs=None)` — prox given ⇒ K=3, pass2 tokens=prox, pass3 tokens=cat[vision,prox], increments scaled by pass_coefs[k].

- [ ] Step 1 (RED): tests — triloop forward train/eval shapes + p_pre; prox token order (flip frame → tokens reversed channels match); pass_coefs grads; old ckpt (v1 state) loads into default model unchanged; triloop state roundtrip via model.save/load (auto-detect); noise off in eval (determinism: two eval forwards identical).
- [ ] Step 2 (GREEN): implement minimal variant per Architecture above.
- [ ] Step 3: run new tests + stage0 + s3 suites. Commit.

### Task 2: New cache build (new tracts)

**Files:** Create `scripts/dm/build_triloop_cache.py` (adapt build_corticalloop_s3_cache: load assemblied host with H2+H1 subset weights, encode z0/m0/h_s1 + prox depth/conf fp16 per episode; dirs r0+r1+obs_v4_demo_*+h2_round0; out `data/dm_cache_triloop_fp16`).
- [ ] Step 1: cache/live equality test on 1 episode (encode_s1 stack1 vs live stack4 last-frame equivalence through backbone).
- [ ] Step 2: build run (~848 eps). Commit script.

### Task 3: Stage A cache BC training

**Files:** Create `scripts/dm/train_triloop_bc.py` (adapt train_corticalloop_s3: frozen tracts inherent in cache; loss = stage3 BC/VICReg/TTT + divergence penalty: walkability heads on pass1/pass2 readouts (loop collect_readouts) vs egomap8 pooled target, penalty=MSE(head1,head2) small weight; tracts frozen).
**Interfaces:** Consumes Task2 cache via corticalloop_s3 cache loader extended with prox arrays. Produces full-model ckpt (S1 subset + trained S2) loadable by load_model(triloop detect).
- [ ] Step 1 (RED): divergence-head wiring test (loss term finite, grads to loop only).
- [ ] Step 2: train 4ep recipe v1-equivalent (VICReg 0.1/0.1/0.02? use s3 default recipe of arm_a_mf_v1: from train_corticalloop_s3 defaults) on cache+dagger? (dagger cache is OLD tract — excluded; cache only this phase).
- [ ] Step 3: offline bars: held-out bc_nav vs v1 reference (reports/dm/corticalloop_s3_ab_report.json bc_nav heldout) within +0.05; fusion walkability AUC ≥ max(pass1,pass2)+0.05 on held eps. Report `reports/dm/TRILOOP_stageA_offline.json`. Commit.

### Task 4: Live smoke (absolute bars)

**Files:** none new (eval_corticalloop_live.py + DMChooser via load_model).
- [ ] Step 1: smoke MAP01-24 + MAP17-24 (workers=2): bars frags ≥3.3 / ≥1.6, catastrophes ≤2/24 each. Freeze12 sanity (memory causality direction).
- [ ] Step 2: TASK_STATE verdict; commit report json.

### Task 5: Thaw fine-tune (redesigned per minimax audit B3/B4)
- Vision S1 CANNOT thaw via encode_trunk (z0.detach() structural): thaw = H2-style frames continuation of rd1 tract (train_h2_vision --init-from) then CACHE REBUILD (Task 2 rerun) then loop retrain-short. Proximity thaw via live forward (grad path exists) with proximity BN frozen in eval mode (cache was encoded eval-mode; BN train stats would shift token distribution).
- Only if Task 4 smoke marginal/fails — else defer to PPO stage decision with owner.

## Audit errata (minimax-m4-low, 2026-12-12; PROCEED-WITH-FIXES applied)
- Fusion bar definition FIXED: fusion = pass3 readout walkability; singles = separate proximity-off (prox=None) and vision-off (prox_all_passes) runs. Divergence penalty = small-weight (0.1) regularizer, not the complementarity mechanism.
- Recorded deviations (not fixed, explicit): D1 noise seeding approximated (ep/step/train-step + layer offset; .item() sync — train path only, graph-incompatible); D2 no per-pass KV caches (SWA window + shared hot/cold memory only; proximity stateless per step); tracts frozen for WHOLE cache phase (plan said first epoch then thaw — thaw is Task 5 separate stage); 648 cache eps before DAgger addition (dagger_v1 appended incrementally after audit).

### Task 6: §4 ablations + ARDwRNI falsifier (queued, gated)
- [ ] Pass3-off / noise-off / proximity-off / static-gates-off on BC ckpt (MAP01+MAP17×24 paired within TRILOOP).
- [ ] ARDwRNI offline falsifier per minimax conditions (oracle blocked-streak trigger, move-only sampling vs state-noise dose sweep, kill criteria) — requires owner-confirmed plan amendments (§2.5 inference-noise exception, K-cap exception for reruns) BEFORE any live test.
