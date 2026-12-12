# H2 Vision Tract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (native inline). Steps use checkbox (`- [ ]`) syntax.

**Goal:** Train the Layer-1 vision tract from scratch on FRAMES (joint action CE + small aux), reaching probe parity with historical bc_s1, as the standalone first-class module Stage A will assemble.

**Architecture:** New training script reuses CorticalLoop's System-1 trunk structure (conv stem + recurrent S1) but trains it standalone on recorded frames with teacher action labels and small aux heads (depth 8x16, egomap), replacing the defective cached-feature regime. Round-0 executor = teacher (401k fully discarded per owner amendment — no student exists yet).

**Tech Stack:** Python, PyTorch (.venv CUDA), ViZDoom recording via `doomagent.dm.record.record_dataset`, pytest.

**Spec:** `reports/dm/TRILOOP_plan_2026-12-12.md` §3 H2 (as amended 75d0c99: round-0 executor = teacher).

## Global Constraints

- Vision tract trained FROM SCRATCH on frames; no 401k weights/init/reference anywhere (owner ruling).
- Sensor unchanged (grayscale 240x320, stack=4 frames input as S1 expects); maps for round 0: OOD MAP17/23/27/31 x8 + train maps (obsidian train list subset) x2, seeds 60000+ (disjoint from gates), depth buffer recorded.
- H1 proximity encoder (run3 ckpt) untouched/frozen; not used in H2.
- Commit per task; TASK_STATE entry at H2 verdict.

## Review Focus

- Training accidentally on cached S1 features instead of frames (the defect being fixed) → dataset reads `.frames.npy` directly; test asserts frame-sourced inputs.
- Teacher-state-only training silently re-creating distribution mismatch → round-0 is teacher by necessity (no student); on-policy rounds move to post-assembly iterations (see Ruling below) — recorded, not hidden.
- Live gate ambiguity (see Ruling) → probe parity is the standalone gate; live smoke belongs to Stage A.

## Rulings (owner approval requested at presentation)

R1. Round-0 executor = teacher; student-state rounds fold into Stage A/P iterations once a TRILOOP BC student exists (401k discard makes the original H2 round structure partially inapplicable — flagged, not silent).
R2. Standalone H2 gate = probe parity (lc/stuck AUC within ±0.02 of historical bc_s1/Arm-A reference values on identical probe protocol) + held-out BC nav loss; the plan's "live gate of the round" is executed at Stage A smoke (absolute bars), since a standalone tract has no loop to play with.

---

### Task 1: Round-0 recording (teacher, frames)

**Files:** Create `scripts/dm/record_h2_round0.py`; Output `data/dm/h2_round0/` (ep_*.npz + .frames.npy via record_dataset, depth=True).
**Interfaces:** Produces episodes in standard record format (frames 240x320, pose, actions=teacher labels, depth aux) consumable by existing loaders.

- [ ] Step 1: Script via record_dataset + TeacherExecutor pattern (cf. record_teacher_ceiling.py): plan = obsidian MAP17/23/27/31 x8 seeds 60000+ + obsidian train-list maps x2 (23 maps x2) — total 78 matches, workers=2, depth=True.
- [ ] Step 2: Smoke 1 match, verify npz keys + frames shape + depth present. Commit script.
- [ ] Step 3: Full recording (background, ~1-2h), verify counts/sizes. Commit (script only; data gitignored).

### Task 2: Vision tract training on frames

**Files:** Create `scripts/dm/train_h2_vision.py`; Test `tests/dm/test_h2_vision.py`; Output `runs/dm/h2_vision/last.pt` + `reports/dm/TRILOOP_H2_report.json`.
**Interfaces:** Consumes Task 1 episodes + r0 teacher episodes (MAP02, more frames). Produces standalone tract state_dict (S1 trunk + action/aux heads) with documented tensor names for Stage A assembly.

- [ ] Step 1 (RED): tests — dataset yields raw frames (not cache); forward shape (B,4,240,320)+vec -> action logits + aux; one training step decreases loss on synthetic batch.
- [ ] Step 2 (GREEN): dataset (episodes stride, stack=4 via life_starts), model = CorticalLoop S1 components extracted as standalone nn.Module (same layer shapes as encode_s1 path), loss = CE(move/turn/fire/weapon) + 0.1*depth BCE-ish/MSE aux + 0.1*egomap aux, AdamW OneCycle, batch by episode windows (seg_len 32 to respect recurrence; carry S1 state within window, reset at life starts).
- [ ] Step 3: train on round0+r0 frames (est 400-600k steps, ~2-4h), epoch logs (bc loss per head, aux).
- [ ] Step 4: held-out eval: BC nav loss + probes (lc/stuck AUC via existing probe protocol on held episodes) vs reference (Arm A lc 0.7185 / stuck_auc ~0.83 territory; exact reference from reports/dm/corticalloop_s3_ab_report.json). Write report JSON with parity verdict (bars: AUCs within ±0.02).
- [ ] Step 5: commit code+report; TASK_STATE H2 entry (PASS -> Stage A assembly planning; FAIL -> §6-style owner ruling).

### Task 3 (only if owner rejects deferred live gate): live host check
Swap trained tract into a fresh BC loop host... — NOT planned unless ruling requires; would be designed separately.
