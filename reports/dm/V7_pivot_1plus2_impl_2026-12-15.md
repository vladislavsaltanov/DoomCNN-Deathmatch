# V7 pivot 1+2: exploration-PPO + explicit spatial memory (implementation note, 2026-12-15)

Owner decision: combine direction 1 (exploration-shaped PPO with partial unfreezing) and
direction 2 (explicit spatial memory + planner); direction 3 (FOV120/RGB) is excluded.
Deliverable fallback stays `runs/dm/triloop_ppo/step_00602k.pt` + clean-code (`gates_off=True`)
+ escape + STAY-latch k=12; nothing in this branch replaces it unless a fresh paired live gate passes.

## Direction 2: SpatialMapMemory (`src/doomagent/dm/spatial_memory.py`)

- 16×16 egocentric grid, same layout as teacher `dm.spatial.egomap` (row 0 ahead, col 0 left,
  player at the grid centre; cell = 32 map units). State is `(B, 32, 16, 16)` fp32.
- Observation renderer (`render_obs`): 16 proximity rays (`prox_depth`, `prox_conf` logits)
  → per-cell channels `[in_fov, free, wall, (depth-range)/128, conf*in_fov, fwd, left]`.
  Purely local sensor data; teacher egomap/goal are targets only, never inputs.
- Motion update: previous action (move index 0..8, turn index 0..14) indexes a fixed table of
  2×3 affine transforms built from median per-move displacement (forward 25.8u, strafe 12.8u,
  diagonals ~19/11, back −10.4u) and `TURN_DEG`; map is shifted/rotated by `grid_sample`
  (align_corners=True), zeroed on `life_reset`, then conv-GRU update with observation.
  T=1 fixed shapes only; verified with CUDA Graph capture in `CorticalLoopRolloutGraph`.
- Planner: 4 Bellman value-iteration steps over 8 directional shifts (`VIN`-style) on the
  predicted walkability map; q-values in the 2×2 centre cells + centre 4×4 map features feed
  a 128-d readout and a 3-d goal head (sin/cos/log-dist of teacher goal direction).
  Total 136,933 parameters.
- Integration in `CorticalLoop` behind `spatial_map_on=False` default:
  - `CorticalLoopState.map_state` (detach/clone/copy_from_/max_abs_diff/init_state);
  - `_encode_s2` updates the map from `prox_depth/prox_conf`, `prev_actions`, `life_reset`;
  - `p_pre += w_map(map_feat)` with zero-initialized `w_map` (128→128); `fire`/`weapon` heads
    still read strictly `h_s1` (Invariant 3);
  - `net_from_state` detects `map_mem.*` keys for strict checkpoint load;
  - `train_triloop_bc.py --spatial-map --spatial-map-init ...` adds egomap16 BCE + goal SmoothL1;
  - `partial_unfreeze_system1(..., unfreeze_s2=True)` includes `map_mem.*` and `w_map.*`.
- Zero-init parity verified: p_pre(602k) vs p_pre(new model with random map_mem + zero w_map)
  maxdiff 0.0.
- Offline prototype (`scripts/dm/train_spatial_memory.py`, 660 eps from scaling, 2 epochs):
  held AUC 16×16 all 0.8599, in-FOV 0.8896, behind-FOV 0.8522, out-of-FOV 0.8518,
  pooled 8×8 0.8594 (WalkHeads 602k ≈0.84); goal cosine 0.671 (hidden teacher goal is hard).
  Checkpoint: `runs/dm/spatial_memory/last.pt`.

## Safe spatial adapter (`scripts/dm/train_spatial_adapter.py`)

- Frozen base = 602k (S1, S2, heads, tracker, aim_res all frozen). Trainable = `map_mem` +
  `w_map` only (153,317 params), `w_map=0` at start ⇒ live policy bit-identical to 602k.
- Loss: teacher move/turn CE (search modes ×2) + 0.25 egomap16 BCE + 0.05 goal SmoothL1.
  Base p_pre is computed under no_grad; `w_map(map_feat)` is added to p_pre; tracker deltas
  are recomputed from the adapted p_pre to match the live path; held base-vs-adapted CE is
  reported in `reports/dm/spatial_adapter_offline.json`.
- Gate plan: fresh seeds **57100+**, MAP01/23/31 ×24, `stay_latch --escape`, paired against
  602k on the same seeds. Pass bar: pooled ≥ baseline + 0.3 frag, 0 new cats, no map < −0.3f.

## Direction 1: exploration-PPO flags (ready in `ppo.py` / `dm_ppo.py`)

- `--unfreeze-s1 {heads,heads_aim,heads_aim_swa,backbone}` + `--unfreeze-s2` freezes everything
  then unfreezes selected S1 modules (+ value_head, optional S2; S2 prefix list includes
  `map_mem.`/`w_map.`). `--freeze-system1` / `--freeze-parent` unchanged.
- `--cluster-bonus W --cluster-k 128`: `ClusterNovelty` adds count-based cluster novelty
  (8×8 mean-pool frame features, online k-means-ish centres, global + episodic pseudo-count
  bonus; inspired by Just Cluster It / ViZDoom) to the collector reward.
- `--maps-file configs/dm/train_packs.json` builds 110 train variants from 4 WAD packs
  (train-only; v2 gate maps are in the separate v2 WAD and never included); `--collector-seed`
  sets training seed range (planned 100000+); `--prior-steps` anneals prior KL over a fixed
  horizon and holds `prior_end` afterwards (ANCHOR schedule β0=0.05→0.01 over 150k).
- Planned tranche 1 (only after adapter/offline signal): 300k steps, init = adapter if gate
  passes else 602k; `--unfreeze-s1 heads --unfreeze-s2`; reward shaping
  `explore=0.05 region=0.05 item=0.03 weapon=0.10` (+ cluster bonus 0.01); ANCHOR KL to 602k;
  temp 0.5, n_envs 16, horizon 256, lr ~3e-5, ent 0.002, `--no-eval`, `--region-once`;
  gates 59000+/59100+/59200+ and E0-clean 80000+; kill on new cats, MAP01 < base−0.3f,
  hits/shot drop >15–20%, entropy collapse/NaN, or K5 latch explosion.

## Commands used / prepared (2026-12-15)

- Adapter offline training (132 eps subset shown; full run same without `--limit`):
  `python -u scripts/dm/train_spatial_adapter.py --map-init runs/dm/spatial_memory/last.pt --limit 132 --epochs 2 --bs 8 --seg-len 128 --lr 3e-4`
  → `runs/dm/spatial_adapter/last.pt`, `reports/dm/spatial_adapter_offline.json`.
- Fresh paired gate (both checkpoints on same seed block 57100+):
  `python -u scripts/dm/par_eval.py --ckpt <ckpt> --mode stay_latch --map map01 --seed-start 57100 --n 24 --chunks 3 --escape --out reports/dm/geoloop_<tag>_57100_map01_24.json`
  (repeat for map23/map31; baseline tag `base57100`, adapter tag `spadapter_57100`).
- PPO smoke (before tranche 1, validate flags end-to-end):
  `python -u scripts/dm/dm_ppo.py --init runs/dm/triloop_ppo/step_00602k.pt --out runs/dm/_ppo_smoke --steps 256 --n-envs 2 --horizon 32 --warmup 64 --temp 0.5 --no-eval --maps-file configs/dm/train_packs.json --collector-seed 100000 --unfreeze-s1 heads --unfreeze-s2 --cluster-bonus 0.01 --cluster-k 128 --reward explore=0.05 --reward region=0.05 --reward item=0.03 --reward weapon=0.10 --region-once --prior 0.05 --prior-end 0.01 --prior-steps 150000`.
- PPO tranche 1 (launched 2026-12-15 10:26; `--latest-every` is not a CLI flag, default 25000):
  `python -u scripts/dm/dm_ppo.py --init runs/dm/triloop_602k_map_init.pt --out runs/dm/ppo_v7_t1 --steps 300000 --n-envs 16 --horizon 256 --warmup 30000 --lr 3e-5 --critic-lr 3e-4 --ent 0.002 --temp 0.5 --clip 0.1 --epochs 3 --mb-windows 16 --prior 0.05 --prior-end 0.01 --prior-steps 150000 --unfreeze-s1 heads --unfreeze-s2 --cluster-bonus 0.01 --cluster-k 128 --reward explore=0.05 --reward region=0.05 --reward item=0.03 --reward weapon=0.10 --region-once --maps-file configs/dm/train_packs.json --collector-seed 100000 --ckpt-every 100000 --no-eval`
  → `runs/dm/ppo_v7_t1/step_00102k.pt`, `step_00204k.pt`, `step_00303k.pt`; gates via par_eval 59000+/59100+/59200+.
  (`--no-eval` now saves `step_XXXXXk.pt` at ckpt boundary too, commit 3933a1f; smoke of map_init path PASS.)
