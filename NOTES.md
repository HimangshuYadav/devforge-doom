# DevForge "Can It Play DOOM?" — Engineering Notes

Contract version observed: `1.0.0-draft` (`doom_env.CONTRACT_VERSION`).

---

## 1. Environment & Agent Contract

### Entry Point (`submission/agent.py`)
- Class `DoomAgent`:
  - `__init__(self, observation_space, action_space, device: str)` — called once per evaluation run. Load weights relative to `Path(__file__).resolve().parent` onto `device` (`"cuda"` or `"cpu"`). Warm up model here.
  - `reset(self) -> None` — called before every map. Must clear ALL recurrent states, spatial memory grids, and internal trackers.
  - `act(self, observation: dict) -> np.ndarray` — called once per decision step (frame skip = 4 game ticks). Must return an array convertible to `np.ndarray` of shape `(9,)` with integer values in `{0, 1}` (`np.int8`).
- Engine isolation: Evaluation runs `DoomGame` in a separate process via `doom_env.remote` over a Unix domain socket (no `DoomGame` reference, no `privileged_state()`, no network, repo mounted read-only, scratch `/tmp` only up to 2 GB).
- Evaluation settings: `freedoom2.wad`, Skill 3 ("Hurt me plenty"), single player, vanilla unmodified ViZDoom `1.3.3`.

### Observation Space (`env/doom_env/spaces.py`)
`gymnasium.spaces.Dict` with 5 top-level keys:

1. `rgb`: `Box(0, 255, (120, 160, 3), uint8)` — Low-res RGB screen buffer, HUD hidden (`SCREEN_HEIGHT=120, SCREEN_WIDTH=160`).
2. `depth`: `Box(0, 255, (120, 160), uint8)` — Depth buffer aligned with `rgb`.
3. `vitals`: `Box(-inf, inf, (17,), float32)` — Player state vector (`VITALS_FIELDS`):
   - `0`: `health` (0–200)
   - `1`: `armor` (0–200)
   - `2`: `selected_weapon` (weapon slot 0–7)
   - `3`: `selected_weapon_ammo`
   - `4–7`: `ammo_bullets`, `ammo_shells`, `ammo_rockets`, `ammo_cells`
   - `8–13`: `key_blue_card`, `key_yellow_card`, `key_red_card`, `key_blue_skull`, `key_yellow_skull`, `key_red_skull` (`0.0`/`1.0`, sticky once picked up)
   - `14–16`: `vel_forward`, `vel_right`, `vel_up` (velocity in player's ego frame, map units per tic)
4. `rays`: `Dict` (`NUM_RAYS = 64`, `RAY_RANGE = 1024.0` map units, 360° evenly spaced starting straight ahead = index 0, counter-clockwise so index 16 = 90° left, index 32 = behind):
   - `distance`: `Box(0.0, 1.0, (64,), float32)` — hit distance / `1024.0` (`1.0` = nothing hit within 1024 units).
   - `hit_type`: `MultiDiscrete([6] * 64)` — `0` none, `1` wall, `2` door, `3` locked_door, `4` enemy, `5` item.
   - Note: rays stop at movement-blocking walls/steps (>24 up) / low openings (<56 high), closed doors (open doors let rays pass), alive monsters, and items. Corpses/decorations/projectiles do not stop rays.
5. `visible_entities`: `Dict` (`MAX_ENTITIES = 32`, 90° horizontal FOV + line-of-sight up to 4096 units, sorted nearest-first, zero-padded):
   - `features`: `Box(-inf, inf, (32, 5), float32)` — `[distance / 1024.0, sin(rel_angle), cos(rel_angle), rel_vel_forward, rel_vel_right]`. `rel_angle` is 0 ahead, positive left. Velocities are `(entity_vel - player_vel)` in player's ego frame (map units/tic).
   - `entity_type`: `MultiDiscrete([12] * 32)` — `0`: `pad`, `1`: `enemy_melee`, `2`: `enemy_hitscan`, `3`: `enemy_projectile`, `4`: `projectile`, `5`: `health`, `6`: `armor`, `7`: `ammo`, `8`: `weapon`, `9`: `key`, `10`: `barrel`, `11`: `other`.
   - `mask`: `MultiBinary(32)` — `1` = valid entity, `0` = padding.

### Action Space (`env/doom_env/spaces.py`)
`gymnasium.spaces.MultiBinary(9)` (`BUTTONS` order):
- `0`: `MOVE_FORWARD`
- `1`: `MOVE_BACKWARD`
- `2`: `MOVE_LEFT` (strafe)
- `3`: `MOVE_RIGHT` (strafe)
- `4`: `TURN_LEFT`
- `5`: `TURN_RIGHT`
- `6`: `ATTACK`
- `7`: `USE` (doors, switches — edge-triggered on button-down! Holding across steps presses only once; pressing on an already-opening door reverses it!)
- `8`: `SELECT_NEXT_WEAPON` (edge-triggered on button-down)

### Timing & Tick Rules
- `FRAME_SKIP = 4` game ticks per `act()` call (at 35 ticks/sec = 8.75 decisions/sec, ~114 ms of game time per decision).
- Episode tick cap: 2,100–4,200 ticks (525–1,050 decisions).
- Notice on `USE`: because `USE` is edge-triggered and toggles moving doors, the policy/memory must observe whether `USE` was pressed on the previous step (previous action embedding) and wait ~1–2 seconds (~9–18 steps) or observe door opening via rays rather than spamming `USE`.

### Hard Limits & Timeouts (`env/doom_env/limits.py`)
- `MAX_REPO_BYTES = 1 GB` (tracked files incl. Git LFS).
- `INIT_TIMEOUT_S = 60.0 s`
- `RESET_TIMEOUT_S = 10.0 s`
- `FIRST_ACT_TIMEOUT_S = 10.0 s` (per map)
- `ACT_TIMEOUT_S = 5.0 s` (subsequent steps)
- `AGENT_MS_PER_STEP = 40.0 ms` average compute budget per decision step (e.g. 21 s for 2,100-tick map).
- `MAX_VRAM_MB = 2048 MB`
- `MAX_RAM_MB = 8192 MB`
- `CPU_THREADS = 1` (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`).
- Base image includes Python 3.13, `vizdoom==1.3.3`, `gymnasium==1.4.0`, `torch==2.15.0`, `numpy==2.5.5`, `scipy==1.18.1`, `opencv-python-headless==5.1.0.95`, `einops==0.8.2`, `tensorboard==2.21.0`, `tqdm==4.70.1`.

---

## 2. Phase Log & Architecture Decisions

### Phase 0: Baseline Validation & Tooling
- Untouched template `validate.py` PASSED (agent time 0.1s of 21.0s budget, p50 0.2 ms).
- `tests/test_env.py` passed 17/17 tests.
- Measured ViZDoom `TURN_LEFT` / `TURN_RIGHT` angular velocity via `privileged_state()["angle"]`: steady-state `14.0625 deg` (`0.2454 rad`) per 4-tick step.
- Built `RayMemNet` (`models/raymem.py`):
  - `use_grid=False` (Phase 1 baseline): `595,422` params, `0.28 ms` mean / `0.32 ms` p95 on 1 CPU thread.
  - `use_grid=True` (Phase 2+ full RayMem-Net): `692,302` params, `0.58 ms` mean / `0.63 ms` p95 on 1 CPU thread.
  - Depth CNN skipped after verifying ray+entity+vitals+grid already achieve <0.6 ms/step and avoid rendering overhead (`render_buffers=False` during training).
- Built procedural UDMF map generator (`training/mapgen.py`) for Tiers 1–4 + held-out evaluation split (`seed_offset=90000`) + Freedoom2 MAP01-03 inclusion in Tier 4.
- Built custom recurrent PPO + RND + count-based grid exploration (`training/ppo.py`, `training/envs.py`, `training/curriculum.py`, `training/train.py`, `training/eval.py`).

### Phase 1: Combat & Survival Baseline (`use_grid=False, use_rnd=False`)
- Trained ~162k steps total (102.4k initial + 59.4k resumed) on Stage 1 (`combat_survival`, `595,422` params, ~335–370 SPS across 8 CPU workers).
- Rollout trajectory: mean reward improved from `-2.35` (step 20k) to `+8.73` peak (`+5.57` final), exit rate improved from `7.5%` to `72.5%` peak (`52.5%` final), unique cells `9.0 -> 16.5`.
- Held-out Tier 1 eval: `75.0%–100.0%` exit rate, `12.8–13.8` cells, `0.50–1.50` kills, `56.2–63.2` damage taken.
- 1-CPU latency: `0.29 ms` mean, `0.36 ms` p95, `0.46 ms` max.
- Exported `submission/weights/raymem.pt` (2.3 MB via Git LFS).

### Phase 2: Spatial Grid Memory + RND Ablation (Stage 2: Multi-Room Exploration)
- Resumed from `phase1_combat/best.pt` and compared 80k-step Stage 2 runs on held-out T1 & T2 maps:
  - **No-grid / No-RND ablation (`phase2_ablate_nogrid`, 595,422 params, 0.28 ms):**
    - T1 held-out: `50.0%` exit, `22.5` cells, `2.00` kills, `88.8` dmg.
    - T2 held-out: `0.0%` exit, `1.50` doors, `15.8` cells, `0.75` kills, `79.8` dmg (`composite=11.94`).
  - **RayMem-Net (`phase2_grid_rnd`, `SpatialGridMemory` 32×32×6 + RND, 692,302 params, 0.61 ms mean / 0.66 ms p95):**
    - T1 held-out: `75.0%` exit, `22.2` cells, `1.75` kills, `89.2` dmg.
    - T2 held-out: `0.0%` exit, `2.00` doors, `20.0` cells (+26.6%), `1.25` kills, `51.5` dmg (-35.5% damage taken) (`composite=18.13`, +51.8% over no-grid).
- Diagnosis from Phase 2: policy entropy stayed high (`~5.95 / 6.24`) due to `entropy_start=0.035..0.012` over 9 binary actions, causing overly noisy `USE`/`MOVE` toggling in multi-room corridors. Lowering entropy schedule (`0.010 -> 0.002`) for Phase 2 polish + Phase 3/4.

### Phase 3: Keycard / Locked-Door Curriculum (`phase3_keycard`, 120k steps)
- Resumed from `phase2_grid_rnd/best.pt` on Stage 3 (`keycard_locked_door`, T1/T2/T3 mix `10%/30%/60%`) with tuned entropy (`0.008 -> 0.0015`).
- Policy entropy sharpened from `5.86 -> 4.16–4.52`; T2 unique cells rose from `20.0 -> 25.0`, T1 exit stayed `75.0%` (`2.00` kills), T3 held-out reached `22.2` cells / `0.25` keys at 40k (`composite=26.65` at 120k).
- **Honest gap observed:** T3 `locked_doors_opened = 0.00` and T2/T3 `exit = 0.0%`. Diagnosis:
  1. High T3 combat mortality (`dmg = 91.5–109.5`) kills the agent before completing full 6-room keycard→locked-door→exit loops.
  2. Pressing `USE` when no door is nearby or re-closing an opened door wasn't penalized, wasting steps in doorways.
- Plan for Phase 4: add training-only door-close / useless-USE shaping + first-discovery keycard/locked-door shaping in `training/envs.py`, give start-room survivability pickups in `train_tier3` (keeping `eval_heldout` fixed!), and run full Stage 3→4 gauntlet training.

### Phase 4: Full Gauntlet (`phase4_gauntlet_v2`, 200k steps)
- Caught and fixed a reward-shaping bug in initial `phase4_gauntlet`: Doom's auto-closing doors (`arg2=150` tics) dropped below `PLAYER_HEIGHT` after 4.3s and triggered the `-0.35/step` re-close penalty repeatedly (`rew=-119.4`). Removed that per-step check while keeping the `-0.04` non-door `USE` spam penalty, `+0.6/+0.5` first-sighting keycard/locked-door milestones, and `+5.0/+6.0` key/unlock rewards.
- `phase4_gauntlet_v2` (resumed from `phase3_keycard/best.pt`, Stage 4 mix `10%/25%/35%/30%`, `entropy 0.005 -> 0.0008`, includes Freedoom2 `MAP01–03`):
  - Rollout reward climbed from `+3.06` to `+10.55` (`+10.09` final), kills to `2.98`, unique cells to `32.5`, keycards to `0.30`, entropy sharpened to `3.15–3.21`.
  - Best held-out eval (`@ 150,528`, `composite=84.44`, exported to `submission/weights/raymem.pt`):
    - T1: `50.0%` exit, `13.5` cells, `2.00` kills, `59.5` dmg
    - T2: `25.0%` exit, `2.00` doors, `28.5` cells, `2.75` kills, `44.5` dmg
    - T3: `0.0%` exit, `0.75` keycards (`1.00` at 100k), `1.50` doors, `31.2` cells (`36.2` at 100k), `3.00` kills
    - T4: `0.0%` exit, `0.25` keycards, `3.00` doors, `30.2` cells, `3.75` kills, `83.2` dmg
  - 1-CPU Latency: `0.67 ms` mean, `0.73 ms` p95, `1.71 ms` max (`692,302` params).
- **Honest limitation:** Keycard acquisition on unseen T3 reached 75%–100% and multi-room door/combat traversal improved strongly, but backtracking with a held keycard to unlock `RAY_LOCKED` doors (`ldoors=0.00`) and finish T3/T4 exits remains incomplete within the local CPU training budget.

### Phase 4 Refined (`phase4_refined`, 120k steps, post-audit fixes)
- Audited `DoomAgent` action probabilities on `MAP13` and caught three wasted-step bugs:
  1. `moved < 4.0 and action[6] == 0` let holding `ATTACK=1` bypass the idle penalty (`ATTACK=0.914`, `TURN_RIGHT=0.935`).
  2. No penalty for firing without an enemy/barrel in FOV or spamming `SELECT_NEXT_WEAPON=1` (`0.313`).
  3. Uniform room dimensions + single texture theme in `mapgen.py`.
- Fixed `envs.py` (unconditional idle penalty, blind-fire & pointless-weapon-switch penalties, softened `USE` penalty), upgraded `mapgen.py` (randomized per-row/col room dimensions, cover pillars, varied Freedoom wall/floor/ceiling textures & lighting), and fine-tuned 120k steps (`phase4_refined`):
  - **First held-out Tier 3 unlocks & exits (`@ 80,896`, exported to `submission/weights/raymem.pt`):** T3 `25.0%` exit, `0.75` keycards, **`0.50` locked doors unlocked**, `31.8` cells, `3.25` kills, `74.5` dmg; T1 `50%`–`75%` exit; T2 `27.5` cells / `1.75` doors; T4 `0.25` keys / `1.75` doors.
  - 1-CPU Latency: `0.61 ms` mean, `0.68 ms` p95, `1.01 ms` max.
