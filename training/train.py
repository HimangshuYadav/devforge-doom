"""Main PPO training script for RayMem-Net across procedural and Freedoom maps."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from models.raymem import ACTION_DIM, RayMemConfig, RayMemNet
from training.curriculum import STAGES
from training.envs import DoomVecEnv
from training.eval import benchmark_cpu_latency, evaluate_on_maps
from training.mapgen import build_map_pack
from training.ppo import PPOConfig, PPOTrainer, RecurrentRolloutBuffer, obs_numpy_to_torch


def save_checkpoint(model: RayMemNet, path: Path, step: int, metrics: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.cfg),
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "step": step,
            "metrics": metrics or {},
        },
        path,
    )


def load_compatible_weights(model: RayMemNet, ckpt_path: str | Path) -> None:
    """Load weights from a checkpoint, supporting Phase 1 (no-grid) -> Phase 2 (grid) expansion."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = payload["state_dict"]
    dst = model.state_dict()
    loaded = []
    for k, v in dst.items():
        if k not in src:
            continue
        if src[k].shape == v.shape:
            dst[k] = src[k]
            loaded.append(k)
        elif k == "gru.weight_ih_l0" and src[k].shape[0] == v.shape[0] and src[k].shape[1] < v.shape[1]:
            # Expand GRU input weights cleanly (preserve ray+vitals+entity columns, zero/small-init grid cols)
            dst[k][:, : src[k].shape[1]] = src[k]
            loaded.append(f"{k} (expanded {src[k].shape[1]}->{v.shape[1]})")
        elif k == "policy_head.2.weight" and src[k].shape == (9, 128) and v.shape == (12, 128):
            # Map old MultiBinary(9) output layer into factored (12) output layer cleanly
            dst[k][1] = src[k][0]
            dst[k][2] = src[k][1]
            dst[k][4] = src[k][2]
            dst[k][5] = src[k][3]
            dst[k][7] = src[k][4]
            dst[k][8] = src[k][5]
            dst[k][9:12] = src[k][6:9]
            loaded.append(f"{k} (factored 9->12)")
        elif k == "policy_head.2.bias" and src[k].shape == (9,) and v.shape == (12,):
            dst[k][1] = src[k][0]
            dst[k][2] = src[k][1]
            dst[k][4] = src[k][2]
            dst[k][5] = src[k][3]
            dst[k][7] = src[k][4]
            dst[k][8] = src[k][5]
            dst[k][9:12] = src[k][6:9]
            loaded.append(f"{k} (factored 9->12)")
    model.load_state_dict(dst)
    print(f"[resume] Loaded {len(loaded)} tensors from {ckpt_path}")


def compute_composite_score(tier_metrics: dict[int, dict[str, float]], active_tiers: list[int]) -> float:
    score = 0.0
    for t in active_tiers:
        if t not in tier_metrics:
            continue
        m = tier_metrics[t]
        w = float(t)
        score += w * (
            10.0 * m["exit_rate"]
            + 3.0 * m["keycards"]
            + 3.0 * m["locked_doors_opened"]
            + 1.0 * m["doors_opened"]
            + 0.1 * m["unique_cells"]
            + 1.0 * m["kills"]
            - 0.02 * m["damage_taken"]
        )
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, default="phase1_combat")
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--auto-curriculum", action="store_true", help="Advance stages automatically over training")
    ap.add_argument("--use-grid", action="store_true", default=False)
    ap.add_argument("--use-rnd", action="store_true", default=False)
    ap.add_argument("--total-steps", type=int, default=200_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--maps-per-tier", type=int, default=16)
    ap.add_argument("--eval-interval", type=int, default=40_000)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--export-submission", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # Build procedural training & held-out map packs
    maps_dir = Path("training/generated_maps")
    train_pool_normal = build_map_pack(
        maps_dir, tiers=(1, 2, 3, 4), maps_per_tier=args.maps_per_tier, seed_offset=1000, prefix="train", auto_open_doors=False
    )
    train_pool_auto = build_map_pack(
        maps_dir, tiers=(1,), maps_per_tier=args.maps_per_tier, seed_offset=5000, prefix="train_auto", auto_open_doors=True
    )
    heldout_pool = build_map_pack(
        maps_dir, tiers=(1, 2, 3, 4), maps_per_tier=4, seed_offset=90000, prefix="eval_heldout", auto_open_doors=False
    )

    # Optionally include Freedoom2 MAP01-MAP06 (leaving MAP04 unseen!) in Tier 4 pool
    try:
        import vizdoom as vd
        freedoom_wad = os.path.join(os.path.dirname(vd.__file__), "freedoom2.wad")
        if Path(freedoom_wad).is_file():
            for m in ("MAP01", "MAP02", "MAP03", "MAP05", "MAP06"):
                train_pool_normal[4].append((freedoom_wad, m))
    except Exception:
        pass

    def pool_for_stage(stage_id: int):
        st = STAGES[stage_id]
        if st.auto_open_doors and stage_id == 1:
            return {1: train_pool_auto[1]}
        return train_pool_normal

    cur_stage_id = args.stage
    stage = STAGES[cur_stage_id]

    cfg = RayMemConfig(use_grid=args.use_grid)
    model = RayMemNet(cfg)
    if args.resume:
        load_compatible_weights(model, args.resume)

    ppo_cfg = PPOConfig(rollout_steps=args.rollout_steps, seq_len=args.seq_len, lr=args.lr)
    trainer = PPOTrainer(model, ppo_cfg, device, use_rnd=args.use_rnd)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Training '{args.name}' | stage={cur_stage_id} ({stage.name}) | grid={cfg.use_grid} | rnd={args.use_rnd} | params={n_params:,} | device={device} ===")

    vec_env = DoomVecEnv(args.num_envs, pool_for_stage(cur_stage_id), stage, seed=args.seed)
    buf = RecurrentRolloutBuffer(
        args.rollout_steps,
        args.num_envs,
        cfg.gru_hidden_dim,
        use_grid=cfg.use_grid,
        grid_size=cfg.grid_size,
        grid_channels=cfg.grid_channels,
    )

    writer = SummaryWriter(log_dir=f"training/runs/{args.name}")
    ckpt_dir = Path(f"training/checkpoints/{args.name}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    obs_np, aux_np = vec_env.reset()
    state = model.init_state(args.num_envs, device)
    done_before = np.ones(args.num_envs, dtype=np.float32)

    recent_eps: deque[dict] = deque(maxlen=40)
    steps_per_iter = args.num_envs * args.rollout_steps
    num_iters = max(1, args.total_steps // steps_per_iter)
    global_step = 0
    next_eval = args.eval_interval
    best_score = -1e9
    t_start = time.perf_counter()

    try:
        for it in range(1, num_iters + 1):
            frac = min(1.0, global_step / max(1, args.total_steps))

            # Optional automatic 4-stage curriculum schedule across total_steps
            if args.auto_curriculum:
                target_stage = 1 if frac < 0.20 else (2 if frac < 0.45 else (3 if frac < 0.72 else 4))
                if target_stage != cur_stage_id:
                    cur_stage_id = target_stage
                    stage = STAGES[cur_stage_id]
                    vec_env.set_stage(stage, pool_for_stage(cur_stage_id))
                    obs_np, aux_np = vec_env.reset()
                    state = model.init_state(args.num_envs, device)
                    done_before = np.ones(args.num_envs, dtype=np.float32)
                    print(f"\n[curriculum] Advanced to Stage {cur_stage_id}: {stage.name} at step {global_step:,}")

            ent_coef = stage.entropy_start + frac * (stage.entropy_end - stage.entropy_start)

            model.eval()
            for t in range(args.rollout_steps):
                # Reset recurrent state & grid for envs that ended on previous step
                if done_before.any():
                    keep = torch.as_tensor(1.0 - done_before, device=device, dtype=torch.float32)
                    state["h"] = state["h"] * keep.view(1, args.num_envs, 1)
                    state["prev_action"] = state["prev_action"] * keep.view(args.num_envs, 1)
                    if "grid" in state:
                        state["grid"] = state["grid"] * keep.view(args.num_envs, 1, 1, 1)

                h_before_np = state["h"][0].detach().cpu().numpy()
                prev_act_np = state["prev_action"].detach().cpu().numpy()

                with torch.no_grad():
                    obs_t = obs_numpy_to_torch(obs_np, device)
                    logits, value, _, fused, next_state = model.step(obs_t, state)
                    dist = model.make_dist(logits)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t) if model.cfg.factored_policy else dist.log_prob(act_t).sum(dim=-1)
                    next_state["prev_action"] = act_t

                    int_rew = (
                        trainer.rnd.intrinsic_reward(fused) * stage.rnd_coef
                        if trainer.rnd is not None
                        else np.zeros(args.num_envs, dtype=np.float32)
                    )

                act_np = act_t.cpu().numpy().astype(np.int8)
                next_obs_np, ext_rew, done_after, next_aux_np, infos = vec_env.step(act_np)
                total_rew = ext_rew + int_rew

                grid_np = next_state["grid"].detach().cpu().numpy() if "grid" in next_state else None
                buf.add(
                    obs=obs_np,
                    prev_action=prev_act_np,
                    action=act_np.astype(np.float32),
                    logprob=logp_t.cpu().numpy(),
                    value=value.cpu().numpy(),
                    reward=total_rew,
                    done_before=done_before,
                    done_after=done_after,
                    aux_target=aux_np,
                    h_before=h_before_np,
                    grid_after_update=grid_np,
                )

                for info in infos:
                    if "episode" in info:
                        recent_eps.append(info["episode"])

                obs_np = next_obs_np
                aux_np = next_aux_np
                state = next_state
                done_before = done_after
                global_step += args.num_envs

            # Bootstrap value at end of rollout
            with torch.no_grad():
                boot_state = {k: v.clone() for k, v in state.items()}
                if done_before.any():
                    keep = torch.as_tensor(1.0 - done_before, device=device, dtype=torch.float32)
                    boot_state["h"] = boot_state["h"] * keep.view(1, args.num_envs, 1)
                    boot_state["prev_action"] = boot_state["prev_action"] * keep.view(args.num_envs, 1)
                    if "grid" in boot_state:
                        boot_state["grid"] = boot_state["grid"] * keep.view(args.num_envs, 1, 1, 1)
                obs_t = obs_numpy_to_torch(obs_np, device)
                _, last_val, _, _, _ = model.step(obs_t, boot_state)
                last_val_np = last_val.cpu().numpy()

            buf.compute_gae(last_val_np, ppo_cfg.gamma, ppo_cfg.gae_lambda)

            model.train()
            train_stats = trainer.update(buf, ent_coef=ent_coef)

            # Logging
            sps = global_step / max(1e-6, time.perf_counter() - t_start)
            writer.add_scalar("train/pg_loss", train_stats["pg_loss"], global_step)
            writer.add_scalar("train/vf_loss", train_stats["vf_loss"], global_step)
            writer.add_scalar("train/entropy", train_stats["entropy"], global_step)
            writer.add_scalar("train/aux_loss", train_stats["aux_loss"], global_step)
            writer.add_scalar("train/rnd_loss", train_stats["rnd_loss"], global_step)
            writer.add_scalar("train/kl", train_stats["kl"], global_step)
            writer.add_scalar("train/sps", sps, global_step)
            writer.add_scalar("train/stage", cur_stage_id, global_step)

            if recent_eps:
                ep_rew = float(np.mean([e["reward"] for e in recent_eps]))
                ep_exit = float(np.mean([e["exit_reached"] for e in recent_eps]))
                ep_kills = float(np.mean([e["kills"] for e in recent_eps]))
                ep_cells = float(np.mean([e["unique_cells"] for e in recent_eps]))
                ep_keys = float(np.mean([e["keycards"] for e in recent_eps]))
                ep_doors = float(np.mean([e["doors_opened"] + e["locked_doors_opened"] for e in recent_eps]))
                writer.add_scalar("rollout/ep_reward", ep_rew, global_step)
                writer.add_scalar("rollout/exit_rate", ep_exit, global_step)
                writer.add_scalar("rollout/kills", ep_kills, global_step)
                writer.add_scalar("rollout/unique_cells", ep_cells, global_step)
                writer.add_scalar("rollout/keycards", ep_keys, global_step)
                writer.add_scalar("rollout/doors_opened", ep_doors, global_step)
            else:
                ep_rew = ep_exit = ep_kills = ep_cells = ep_keys = ep_doors = 0.0

            if it % 5 == 0 or it == num_iters:
                print(
                    f"[it {it:4d}/{num_iters} | step {global_step:7d} | sps {sps:5.0f}] "
                    f"rew={ep_rew:+6.2f} exit={ep_exit*100:4.1f}% kills={ep_kills:.2f} "
                    f"cells={ep_cells:4.1f} keys={ep_keys:.2f} doors={ep_doors:.2f} "
                    f"ent={train_stats['entropy']:.2f} kl={train_stats['kl']:.4f}"
                )

            if it % 10 == 0:
                save_checkpoint(model, ckpt_dir / "live.pt", global_step)

            if global_step >= next_eval or it == num_iters:
                next_eval += args.eval_interval
                active_tiers = sorted(stage.tier_weights.keys())
                eval_pool = {t: heldout_pool[t] for t in active_tiers}
                eval_metrics = evaluate_on_maps(model, eval_pool, device, deterministic=False)
                comp = compute_composite_score(eval_metrics, active_tiers)
                for t, m in eval_metrics.items():
                    writer.add_scalar(f"eval_tier{t}/exit_rate", m["exit_rate"], global_step)
                    writer.add_scalar(f"eval_tier{t}/keycards", m["keycards"], global_step)
                    writer.add_scalar(f"eval_tier{t}/doors_opened", m["doors_opened"], global_step)
                    writer.add_scalar(f"eval_tier{t}/locked_doors_opened", m["locked_doors_opened"], global_step)
                    writer.add_scalar(f"eval_tier{t}/unique_cells", m["unique_cells"], global_step)
                    writer.add_scalar(f"eval_tier{t}/kills", m["kills"], global_step)
                    writer.add_scalar(f"eval_tier{t}/damage_taken", m["damage_taken"], global_step)
                writer.add_scalar("eval/composite_score", comp, global_step)

                print(f"  -> Held-out Eval @ {global_step:,} (composite={comp:.2f}):")
                for t, m in sorted(eval_metrics.items()):
                    print(
                        f"     T{t}: exit={m['exit_rate']*100:5.1f}% keys={m['keycards']:.2f} "
                        f"doors={m['doors_opened']:.2f} ldoors={m['locked_doors_opened']:.2f} "
                        f"cells={m['unique_cells']:.1f} kills={m['kills']:.2f} dmg={m['damage_taken']:.1f}"
                    )

                save_checkpoint(model, ckpt_dir / "latest.pt", global_step, eval_metrics)
                if comp >= best_score:
                    best_score = comp
                    save_checkpoint(model, ckpt_dir / "best.pt", global_step, eval_metrics)
                    if args.export_submission:
                        save_checkpoint(model, Path("submission/weights/raymem.pt"), global_step, eval_metrics)
                        print("  -> Exported best weights to submission/weights/raymem.pt")

        # Final latency report
        lat = benchmark_cpu_latency(model)
        print(
            f"\n1-CPU Latency: mean={lat['mean_ms']:.2f} ms, p95={lat['p95_ms']:.2f} ms, "
            f"max={lat['max_ms']:.2f} ms, params={lat['params']:,}"
        )
        (ckpt_dir / "summary.json").write_text(
            json.dumps({"best_score": best_score, "latency": lat, "final_step": global_step}, indent=2)
        )
    finally:
        vec_env.close()
        writer.close()


if __name__ == "__main__":
    main()
