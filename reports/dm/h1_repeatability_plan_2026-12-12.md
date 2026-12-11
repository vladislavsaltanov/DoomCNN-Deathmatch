# H1 Repeatability Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (native inline execution, per established session workflow). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Diagnose why H1 proximity repeatability plateaus at 99.2u (bar ≤32u), then apply the one targeted fix the diagnosis selects and retrain once in the unchanged setup.

**Architecture:** Task 1 adds measurement only (no training): oracle floor, independence baseline, and geometry decomposition of repeatability error on held_ep with the current checkpoint. Task 2 implements exactly the fix the design's preregistered decision rules select, retrains 8 epochs, and re-evaluates the three unchanged bars.

**Tech Stack:** Python, NumPy, PyTorch (.venv, CUDA), pytest. Existing: `src/doomagent/dm/proximity.py`, `scripts/dm/train_h1_proximity.py`, labels in `data/dm_h1/`.

**Spec:** `reports/dm/h1_repeatability_design_2026-12-12.md`

## Global Constraints

- Setup frozen (owner ruling): grayscale 240×320 sensor, stack=1, train/held_ep/held_map split (`data/dm_h1/manifest.json`), bar numbers 40u / 32u / 64u unchanged.
- Metric redefinition (interp → nearest-bearing) only with explicit owner approval, requested as a stop-and-ask step if D1 floor > 16u.
- 401k discarded entirely: no init, no fallback, no reference weights in any retrain.
- Every task ends with a commit; TASK_STATE.md entry after Task 2 verdict.
- `.venv\Scripts\python.exe` for all runs (system python is CPU-only torch).

## Review Focus

- Diag silently reading train episodes instead of held_ep (split leak) → Task 1 asserts every file ∈ manifest `held_ep`.
- D2 noise resampled with wrong sign/marginal → Task 1 test pins resampled error mean/std to the empirical error distribution.
- Segment ids wrong at wall ties → Task 1 test vs brute-force argmin on synthetic sectors.
- Flip augmentation reversing bearings the wrong way → Task 2 test vs raycast labels of the mirrored pose.
- Retrain overwriting the run-1 verdict report → Task 2 copies `TRILOOP_H1_report.json` to a `_run1` suffix before training.

---

### Task 1: Repeatability diagnostic

**Files:**
- Modify: `src/doomagent/dm/proximity.py` (add `raycast_depths_seg`, `repeatability_detail`)
- Test: `tests/dm/test_proximity_h1.py` (append)
- Create: `scripts/dm/diag_h1_repeatability.py`
- Output: `reports/dm/diag_h1_repeatability.json`

**Interfaces:**
- Produces: `raycast_depths_seg(walls, x, y, angle_deg, max_d=MAX_D) -> (depths (16,), seg (16,))` where `seg` is the argmin wall index or -1 on miss.
- Produces: `repeatability_detail(pose, first, preds, segs=None) -> dict` of equal-length float arrays `err_interp`, `err_nearest`, `dist1`, `dhead`, `off_frac` (0 at bearing centre → 0.5 at edge), and bool `same_seg` (all False when `segs is None`). Same pair selection as `repeatability_errors` (same life, 1≤dt≤30, |Δheading|≥15°, moved ≥1u).
- `repeatability_errors` unchanged (existing tests + train eval keep working).

- [ ] **Step 1: Write failing tests** — seg ids match brute-force argmin on the ROOM fixture (centre pose: east wall segments for centre bearings); `repeatability_detail` with perfect preds: median `err_interp` < 0.5 and median `err_nearest` < 32u (nearest-bearing quantization on perfect preds is the D1 floor estimator; must sit below the bar); `same_seg` True for same-wall pairs in ROOM walk test.
- [ ] **Step 2: Run tests, expect FAIL** (`ImportError: raycast_depths_seg`).
- [ ] **Step 3: Implement** both functions in `proximity.py` (seg: same vectorized math as `raycast_depths`, return `t.argmin(axis=1)` masked by miss).
- [ ] **Step 4: Run tests, expect PASS** (9 tests).
- [ ] **Step 5: Write `diag_h1_repeatability.py`** — loads manifest `held_ep` only (assert), current ckpt `runs/dm/h1_proximity/last.pt` via `ProximityEncoder`, labels + segment labels per episode (seg labels computed on the fly from `data/dm_h1/sectors/<geom>.pkl`), preds strided ×3 as in train eval. Computes:
  - D1: `repeatability_detail` with preds=true labels → medians of both modes.
  - D2: empirical signed errors (pred−label, hit rays) pooled; resample iid per ray (seed 0), preds2 = clip(label + resampled, 1, MAX_D) → median `err_interp`.
  - D3: with real preds: median `err_interp` bucketed by dist1 (≤128/≤512/>512), |dhead| (15–45/45–120/>120), off_frac (≤0.25/>0.25), same_seg (True/False); fraction of pairs same_seg.
  - D4: median depth error by bearing index (16 values) and by true-distance bucket.
  - Writes JSON with all of the above + actual repeatability median (must reproduce 99.2u within stride tolerance — sanity anchor).
- [ ] **Step 6: Run diag**, read JSON, check sanity anchor. Commit (proximity.py, tests, diag script, report JSON).
- [ ] **Step 7 (conditional STOP):** if D1 interp floor > 16u → stop, ask owner about nearest-bearing metric (design gate). If encoder-variant rule fires (fact ≫ D2) → note it in Task 2 step 1 message to owner before retrain. Otherwise proceed silently.

### Task 2: Targeted fix + retrain

**Files:**
- Modify: `scripts/dm/train_h1_proximity.py` (loss changes per selected rule; flip aug in `StepDataset` if rule fires)
- Modify (conditional): `src/doomagent/dm/proximity.py` (`ProximityEncoder` variant only if fact≫D2 rule fires)
- Test: `tests/dm/test_proximity_h1.py` (flip test if aug added)
- Output: `reports/dm/TRILOOP_H1_report.json` (overwrites after `_run1` copy), ckpt `runs/dm/h1_proximity/last.pt`

**Interfaces:**
- Consumes: Task 1 report + design decision rules.
- Produces: final bar evaluation identical format to run 1.

- [ ] **Step 1: Select fix by rule** (design §Правила): copy run-1 report to `TRILOOP_H1_report_run1.json`; state selected rule + values in commit message and chat.
- [ ] **Step 2: Failing test** (if flip aug): `flip_sample(frame, lab)` reverses lab bearings; assert flipped labels equal `labels_for_episode` of mirrored pose on ROOM fixture. (If encoder variant: output-shape test with new pool dims.)
- [ ] **Step 3: Implement** selected changes only: rep-loss weight 2.0 + detached P + pair sampler including small turns (k∈{2,5,10,20,30}, |Δheading|≥5°) and/or same-segment masking (precompute seg labels for train eps like `build_h1_labels.py` if masking fires) and/or flip aug and/or encoder variant (pool (30,16), Linear(128·30→256)).
- [ ] **Step 4: Run full tests** (`test_proximity_h1.py`), expect PASS.
- [ ] **Step 5: Train** 8 epochs same command as run 1; evaluate bars; commit code+report; TASK_STATE entry with verdict vs §6 (H1 PASS → proceed to H2 planning; FAIL → §6 branch to owner).
