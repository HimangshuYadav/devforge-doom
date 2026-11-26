"""Evaluation & 1-CPU-thread latency benchmark across held-out multi-tier maps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import time

import numpy as np
import torch

from doom_env import make_env
from doom_env.sensors import PLAYER_HEIGHT
from models.raymem import ACTION_DIM, RayMemConfig, RayMemNet
from training.envs import _extract_compact_obs
from training.mapgen import build_map_pack
from training.ppo import obs_numpy_to_torch


def load_model_from_checkpoint(ckpt_path: str | Path, device: torch.device) -> RayMemNet:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = payload["config"]
    cfg = RayMemConfig(**cfg_dict)
    model = RayMemNet(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def evaluate_on_maps(
    model: RayMemNet,
    heldout_pool: dict[int, list[tuple[str, str]]],
    device: torch.device,
    episode_ticks_by_tier: dict[int, int] | None = None,
    deterministic: bool = False,
    seed: int = 123,
) -> dict[int, dict[str, float]]:
    if episode_ticks_by_tier is None:
        episode_ticks_by_tier = {1: 1400, 2: 2100, 3: 2800, 4: 3500}

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.eval()

    tier_metrics: dict[int, dict[str, float]] = {}
    for tier, entries in sorted(heldout_pool.items()):
        ticks = episode_ticks_by_tier.get(tier, 2100)
        exits, keys_list, doors_list, ldoors_list, cells_list, kills_list, dmg_list, steps_list = (
            [], [], [], [], [], [], [], []
        )
        for idx, (wad, map_name) in enumerate(entries):
            env = make_env(wad, map_name, episode_ticks=ticks, render_buffers=False)
            obs, _ = env.reset(seed=seed + tier * 100 + idx)
            st0 = env.privileged_state()
            opened = set()
            if st0["door_lock"] is not None and st0["sector_ceiling"] is not None:
                for sid, lock in enumerate(st0["door_lock"]):
                    if lock >= 0 and st0["sector_ceiling"][sid] >= PLAYER_HEIGHT:
                        opened.add(sid)
            cells = {(int(math.floor(st0["x"] / 64.0)), int(math.floor(st0["y"] / 64.0)))}
            doors_open = 0
            ldoors_open = 0
            state = model.init_state(1, device)
            n_steps = 0

            while True:
                compact = _extract_compact_obs(obs)
                batched = {k: v[None, ...] for k, v in compact.items()}
                t_obs = obs_numpy_to_torch(batched, device)
                logits, _, _, _, next_state = model.step(t_obs, state)
                dist = model.make_dist(logits[0])
                if deterministic:
                    act_t = dist.mode() if hasattr(dist, "mode") else (dist.probs >= 0.5).float()
                else:
                    act_t = dist.sample()
                next_state["prev_action"] = act_t.unsqueeze(0)
                state = next_state
                action = act_t.cpu().numpy().astype(np.int8)

                obs, _, term, trunc, _ = env.step(action)
                n_steps += 1
                st = env.privileged_state()
                cells.add((int(math.floor(st["x"] / 64.0)), int(math.floor(st["y"] / 64.0))))
                if st["door_lock"] is not None and st["sector_ceiling"] is not None:
                    for sid, lock in enumerate(st["door_lock"]):
                        if lock >= 0 and sid not in opened and st["sector_ceiling"][sid] >= PLAYER_HEIGHT:
                            opened.add(sid)
                            if lock > 0:
                                ldoors_open += 1
                            else:
                                doors_open += 1
                if term or trunc:
                    exits.append(float(st["exit_reached"]))
                    keys_list.append(float(np.sum(st["keys"])))
                    doors_list.append(float(doors_open))
                    ldoors_list.append(float(ldoors_open))
                    cells_list.append(float(len(cells)))
                    kills_list.append(float(st["kills"]))
                    dmg_list.append(float(st["damage_taken"]))
                    steps_list.append(float(n_steps))
                    break
            env.close()

        tier_metrics[tier] = {
            "exit_rate": float(np.mean(exits)),
            "keycards": float(np.mean(keys_list)),
            "doors_opened": float(np.mean(doors_list)),
            "locked_doors_opened": float(np.mean(ldoors_list)),
            "unique_cells": float(np.mean(cells_list)),
            "kills": float(np.mean(kills_list)),
            "damage_taken": float(np.mean(dmg_list)),
            "steps": float(np.mean(steps_list)),
        }
    return tier_metrics


@torch.inference_mode()
def benchmark_cpu_latency(model: RayMemNet, num_steps: int = 500) -> dict[str, float]:
    """Measure per-step act() latency on 1 CPU thread."""
    torch.set_num_threads(1)
    cpu_model = RayMemNet(model.cfg).to("cpu")
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()

    dummy = {
        "ray_distance": torch.rand(1, 64),
        "ray_hit_type": torch.randint(0, 6, (1, 64)),
        "vitals": torch.zeros(1, 17),
        "ent_features": torch.zeros(1, 32, 5),
        "ent_type": torch.zeros(1, 32, dtype=torch.long),
        "ent_mask": torch.zeros(1, 32),
    }
    state = cpu_model.init_state(1, torch.device("cpu"))
    for _ in range(20):
        logits, _, _, _, state = cpu_model.step(dummy, state)
        state["prev_action"] = cpu_model.make_dist(logits).sample()

    times_ms = []
    for _ in range(num_steps):
        t0 = time.perf_counter()
        logits, _, _, _, state = cpu_model.step(dummy, state)
        act = cpu_model.make_dist(logits).sample()
        state["prev_action"] = act
        _ = act[0].numpy().astype(np.int8)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
        "params": sum(p.numel() for p in cpu_model.parameters()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--maps-dir", type=str, default="training/generated_maps")
    ap.add_argument("--maps-per-tier", type=int, default=4)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    torch.set_num_threads(1)
    device = torch.device(args.device)
    model = load_model_from_checkpoint(args.checkpoint, device)
    heldout = build_map_pack(
        args.maps_dir,
        tiers=(1, 2, 3, 4),
        maps_per_tier=args.maps_per_tier,
        seed_offset=90000,
        prefix="eval_heldout",
        auto_open_doors=False,
    )
    metrics = evaluate_on_maps(model, heldout, device, deterministic=args.deterministic)
    lat = benchmark_cpu_latency(model)

    print(f"\nModel params: {lat['params']:,}")
    print(
        f"1-CPU Latency: mean={lat['mean_ms']:.2f} ms, p50={lat['p50_ms']:.2f} ms, "
        f"p95={lat['p95_ms']:.2f} ms, p99={lat['p99_ms']:.2f} ms, max={lat['max_ms']:.2f} ms"
    )
    print("\nHeld-out Per-Tier Score Proxies:")
    for tier, m in sorted(metrics.items()):
        print(
            f"  Tier {tier}: exit={m['exit_rate']*100:5.1f}% | keys={m['keycards']:.2f} | "
            f"doors={m['doors_opened']:.2f} | ldoors={m['locked_doors_opened']:.2f} | "
            f"cells={m['unique_cells']:.1f} | kills={m['kills']:.2f} | dmg={m['damage_taken']:.1f}"
        )


if __name__ == "__main__":
    main()
