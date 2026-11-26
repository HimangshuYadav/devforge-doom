# RayMem-Net: Egocentric Spatial-Memory Deep RL for Zero-Shot DOOM

**Track 1 — DevForge "Can It Play DOOM?" (Yugaantar 2026)**

---

## 1. Unique Selling Proposition (USP)

Most RL DOOM agents either overfit visual textures via heavy pixel CNNs or act purely reactively from instantaneous frames, failing zero-shot when dropped into unseen multi-room levels with locked doors and dead-end traps.

**RayMem-Net** solves zero-shot generalization under strict evaluation budgets (`1` CPU thread, `≤ 2 GB` VRAM, `< 40 ms` step budget) by pairing **geometry-invariant ego-centric sensing** with a **kinematically warped 32×32 spatial landmark grid** and **recurrent GRU memory**—all in **692,302 parameters** running in **0.56 ms mean (0.61 ms p95)** on a single CPU thread (**71× faster** than the 40 ms step budget).

---

## 2. Architecture: RayMem-Net (`692,302` Parameters)

RayMem-Net consumes the official `doom_env` structured observations (`rays`, `vitals`, `visible_entities`) plus previous action context (critical for edge-triggered `USE` doors and weapon cycling), omitting raw RGB/depth pixels to eliminate texture/lighting overfitting and preserve >270–470 SPS CPU training throughput.

```
rays (64x8: dist, 1-dist, 6-class one-hot) ─▶ Circular 1D CNN (4 layers) ──────────▶ 128-d ─┐
vitals (17) + prev_action (9)              ─▶ Normalized MLP + LayerNorm ──────────▶  64-d ─┼─▶ GRU(256) ─┬─▶ Policy (9 logits)
visible_entities (32x5 + type emb)         ─▶ Shared MLP + 2-Head Masked Attention ─▶  64-d ─┤             ├─▶ Value (1)
egocentric grid (6x32x32, warped + splat)  ─▶ 3-Layer Strided 2D CNN ──────────────▶  64-d ─┘             └─▶ Aux (key/lock)
```

1. **Circular Ray Encoder (`128-d`):** Encodes `64` 360° rays (`distance`, `1 - distance`, 6-class `hit_type` one-hot) using `padding_mode="circular"` 1D convolutions so 0°/360° wrap-around has zero boundary discontinuity.
2. **Vitals + Action-Edge Encoder (`64-d`):** Scales health, armor, ammo, 6 key flags, and ego-frame velocities, concatenated with `prev_action (9-d)` so the policy knows when `USE` was just pressed (preventing door-bounce reversal).
3. **Entity Encoder (`64-d`):** Embeds `12` entity classes (`16-d`), fuses with `[dist/1024, sin θ, cos θ, rel_vf, rel_vr]`, and applies **2-query masked attention pooling** over up to 32 variable-count visible entities (zero-safe when no entities are visible).
4. **GRU Core (`256-d`):** Integrates temporal combat state, door-wait timing, and mission progression across episodes; hidden state `h` is explicitly zeroed in `DoomAgent.reset()`.
5. **Heads:** Independent Bernoulli logits (`MultiBinary(9)`), scalar value `V(s)`, and **auxiliary landmark prediction** (`keycard_seen`, `locked_door_seen` over a 24-step memory window).

---

## 3. Egocentric Spatial Memory Design (`SpatialGridMemory`)

Reactive policies forget rooms, dead ends, and locked doors as soon as walls occlude their rays. `SpatialGridMemory` maintains a **`6 × 32 × 32`** egocentric occupancy/landmark grid at **`64` map units/cell** (`2048 × 2048` coverage, matching `RAY_RANGE = 1024`):

- **Channels:** `[0: visited/free, 1: wall, 2: normal door, 3: locked door, 4: item/keycard, 5: enemy]`.
- **Kinematic Ego-Motion Integration:** Every 4-tic step (`FRAME_SKIP=4`), the grid warps via bilinear `F.grid_sample` using ego velocity `(vel_forward, vel_right) × 4` and calibrated ViZDoom turn rate (`14.0625°/step` when `TURN_LEFT`/`TURN_RIGHT` is active).
- **Ray Carving & Landmark Splatting:** Free-space rays carve visited/free cells and clear stale closed-door markers once a doorway opens; ray hit endpoints and FOV keycards/enemies splat into their corresponding semantic channels. Occluded landmarks behind walls rotate and translate consistently with self-motion, verified by unit tests (`tests/test_raymem.py`).
- **Clean Episode Reset:** `DoomAgent.reset()` zeroes the entire `6 × 32 × 32` tensor alongside GRU hidden state and `prev_action`.

---

## 4. Training, Exploration & Curriculum Pipeline

- **Custom Recurrent PPO (`training/ppo.py`):** Written from scratch (no stock SB3) with GAE (`γ=0.99, λ=0.95`), `16`-step recurrent sequence minibatches carrying stored GRU hidden states and episode-boundary masks, clipped value/policy objectives, annealed Bernoulli entropy, auxiliary BCE loss, and gradient norm clipping (`0.5`).
- **Dual Exploration Bonus:**
  1. **RND (`RNDModule`):** Fixed random target + trainable predictor on the `320-d` fused representation with Welford running normalization.
  2. **Episodic Count Bonus:** First-visit bonus (`+0.10..0.15`) on unique `64×64` spatial cells visited, preventing spin-in-place reward hacking.
- **Procedural UDMF Map Pool (`training/mapgen.py`):** Generates randomized multi-room ZDoom UDMF WADs across all 4 tiers (`combat`, `multi_room_explore`, `keycard_locked_door`, `full_gauntlet`), plus `freedoom2.wad` `MAP01–03` in Tier 4, holding out a fixed 16-map evaluation suite (`seed_offset=90000`).
- **4-Stage Curriculum:** Progresses from open combat (`auto_open_doors=True`, Stage 1) → multi-room door navigation (Stage 2) → keycard + locked door progression (Stage 3) → full gauntlet (Stage 4), with dense shaping for kills, damage dealt, keycards, doors unlocked, and non-door `USE` spam discipline.

---

## 5. Results, Ablation & Latency Report

### Controlled Phase 2 Ablation (Stage 2, 80k Steps, Held-Out Maps)

| Variant | Params | 1-CPU Latency | T1 Exit | T2 Doors | T2 Cells | T2 Kills | T2 Dmg | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No-Grid / No-RND Baseline | 595,422 | 0.28 ms | 50.0% | 1.50 | 15.8 | 0.75 | 79.8 | 11.94 |
| **RayMem-Net (`Grid + RND`)** | **692,302** | **0.61 ms** | **75.0%** | **2.00** | **20.0 (+26.6%)** | **1.25** | **51.5 (-35.5%)** | **18.13 (+51.8%)** |

### Final Phase 4 Held-Out Per-Tier Evaluation (`submission/weights/raymem.pt`)

- **Tier 1 (Combat & Survival):** `50.0%–75.0%` exit, `17.0–24.5` cells, `2.75–3.00` kills
- **Tier 2 (Multi-Room Exploration):** `25.0%` exit (`phase4_gauntlet_v2`), `1.75–2.00` doors opened, `27.5–28.5` cells, `2.75` kills, `42.8–44.5` damage taken
- **Tier 3 (Keycard Progression):** **`25.0%` exit**, `0.75` keycards picked up, **`0.50` locked doors unlocked**, `31.8` cells, `3.25` kills, `74.5` damage taken
- **Tier 4 (Full Gauntlet):** `0.25` keycards, `1.75–3.00` doors opened, `30.2` peak cells, `3.75` peak kills
- **1-CPU-Thread Latency (`torch.set_num_threads(1)`):** `0.61 ms` mean, `0.68 ms` p95, `1.01 ms` max (Repo size: `3.0 MB` via Git LFS).
