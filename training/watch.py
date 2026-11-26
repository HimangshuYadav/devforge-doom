"""Render or live-stream gameplay video (with spatial grid & HUD overlay) of a training run."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import torch

from doom_env import make_env
from doom_env.sensors import PLAYER_HEIGHT
from submission.agent import DoomAgent
from training.envs import _extract_compact_obs
from training.eval import load_model_from_checkpoint
from training.mapgen import build_map_pack, generate_tier_map, write_grid_wad
from training.ppo import obs_numpy_to_torch


def _render_frame(
    rgb: np.ndarray,
    state: dict[str, torch.Tensor],
    st: dict,
    steps: int,
    val: float,
    tag: str = "",
) -> np.ndarray:
    canvas = cv2.resize(rgb, (480, 360), interpolation=cv2.INTER_NEAREST)
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    if "grid" in state:
        g = state["grid"][0].cpu().numpy()  # (6, 32, 32): free, wall, door, locked, item, enemy
        panel = np.zeros((32, 32, 3), dtype=np.uint8)
        panel[..., 0] = np.clip(g[0] * 80 + g[2] * 220 + g[3] * 200, 0, 255)  # blue: free, door, locked (magenta)
        panel[..., 1] = np.clip(g[4] * 255 + g[1] * 140, 0, 255)
        panel[..., 2] = np.clip(g[5] * 255 + g[3] * 255 + g[1] * 140, 0, 255)  # red: enemy (pure red), locked (magenta)
        panel[15:17, 15:17] = (255, 255, 255)
        grid_img = cv2.resize(panel, (360, 360), interpolation=cv2.INTER_NEAREST)
        frame = np.hstack([canvas_bgr, grid_img])
    else:
        frame = canvas_bgr

    hud = (
        f"{tag}Step {steps} | HP {int(st['health'])} | Kills {st['kills']} | "
        f"Keys {int(np.sum(st['keys']))} | V={val:.2f}"
    )
    cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
    return frame


@torch.inference_mode()
def record_episode(
    checkpoint: str | Path,
    wad: str,
    map_name: str,
    out_path: str | Path,
    episode_ticks: int = 1400,
    seed: int = 0,
    show_window: bool = False,
) -> dict:
    device = torch.device("cpu")
    model = load_model_from_checkpoint(checkpoint, device)
    env = make_env(wad, map_name, episode_ticks=episode_ticks, render_buffers=True)
    obs, _ = env.reset(seed=seed)
    state = model.init_state(1, device)

    frames = []
    steps = 0
    while True:
        compact = _extract_compact_obs(obs)
        batched = {k: v[None, ...] for k, v in compact.items()}
        logits, val, _, _, next_state = model.step(obs_numpy_to_torch(batched, device), state)
        act_t = model.make_dist(logits[0], temperature=0.85).sample()
        next_state["prev_action"] = act_t.unsqueeze(0)
        state = next_state
        action = act_t.cpu().numpy().astype(np.int8)

        frame = _render_frame(obs["rgb"], state, env.privileged_state(), steps, float(val.item()))
        frames.append(frame)

        if show_window:
            cv2.imshow("RayMem-Net DOOM", frame)
            if cv2.waitKey(30) & 0xFF == 27:
                break

        obs, _, term, trunc, _ = env.step(action)
        steps += 1
        if term or trunc:
            break

    final_st = env.privileged_state()
    env.close()
    if show_window:
        cv2.destroyAllWindows()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return {
        "video": str(out),
        "steps": steps,
        "exit_reached": final_st["exit_reached"],
        "kills": final_st["kills"],
        "keys": int(np.sum(final_st["keys"])),
    }


def serve_live(
    ckpt_dir: Path,
    tier: int = 1,
    port: int = 6007,
    fps: float = 12.0,
) -> None:
    """Continuously run a spectator ViZDoom episode using latest checkpoints and stream MJPEG over HTTP."""
    latest_jpg = {"bytes": b""}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-type", "multipart/x-mixed-replace; boundary=--frame")
                self.end_headers()
                try:
                    while True:
                        with lock:
                            buf = latest_jpg["bytes"]
                        if buf:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf + b"\r\n")
                        time.sleep(1.0 / fps)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                html = (
                    "<html><body style='background:#111;color:#eee;font-family:sans-serif;text-align:center'>"
                    "<h2>RayMem-Net Live Training Spectator</h2>"
                    "<p>Left: 1st-person DOOM | Right: 32x32 Egocentric Spatial Grid (after Phase 2)</p>"
                    "<img src='/stream.mjpg' style='border:2px solid #444;max-width:95%'/>"
                    "</body></html>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-type", "text/html")
                self.end_headers()
                self.wfile.write(html)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Live DOOM spectator streaming at http://127.0.0.1:{port}/", flush=True)

    pool = build_map_pack("training/generated_maps", tiers=(1, 2, 3, 4), maps_per_tier=4, seed_offset=90000, prefix="eval_heldout")
    device = torch.device("cpu")
    model = None
    last_mtime = 0.0
    ep_idx = 0

    while True:
        # Pick newest checkpoint in ckpt_dir (or any subdir if parent passed)
        cands = [p for p in (ckpt_dir / "live.pt", ckpt_dir / "latest.pt", ckpt_dir / "best.pt") if p.is_file()]
        if not cands:
            cands = sorted(ckpt_dir.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            time.sleep(1.0)
            continue
        ckpt = cands[0]
        mtime = ckpt.stat().st_mtime
        if model is None or mtime > last_mtime:
            try:
                model = load_model_from_checkpoint(ckpt, device)
                last_mtime = mtime
            except Exception:
                time.sleep(0.5)
                continue

        entries = pool[tier]
        wad, mname = entries[ep_idx % len(entries)]
        ep_idx += 1
        env = make_env(wad, mname, episode_ticks=2100, render_buffers=True)
        obs, _ = env.reset(seed=ep_idx)
        state = model.init_state(1, device)
        steps = 0
        with torch.inference_mode():
            while True:
                compact = _extract_compact_obs(obs)
                batched = {k: v[None, ...] for k, v in compact.items()}
                logits, val, _, _, next_state = model.step(obs_numpy_to_torch(batched, device), state)
                act_t = model.make_dist(logits[0], temperature=0.85).sample()
                next_state["prev_action"] = act_t.unsqueeze(0)
                state = next_state
                action = act_t.cpu().numpy().astype(np.int8)

                frame = _render_frame(obs["rgb"], state, env.privileged_state(), steps, float(val.item()), tag=f"T{tier} ")
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    with lock:
                        latest_jpg["bytes"] = jpg.tobytes()

                obs, _, term, trunc, _ = env.step(action)
                steps += 1
                time.sleep(1.0 / fps)
                if term or trunc:
                    break
        env.close()


def eval_random_live(
    num_maps: int = 15,
    seed: int | None = None,
    show_window: bool = True,
    delay_ms: int = 150,
) -> None:
    """Evaluate submission/agent.py across N unseen random maps with a live gameplay + spatial grid window."""
    import math
    import random

    if seed is None:
        seed = random.SystemRandom().randint(1, 2**30)
    print(f"Generating {num_maps} fresh random maps (seed={seed})...", flush=True)
    print(f"  (Re-run with --seed {seed} to replay these exact maps)", flush=True)

    tiers = [((i * 4) // num_maps) + 1 for i in range(num_maps)]
    grids = {}
    for i, tier in enumerate(tiers):
        rng = random.Random(seed + i * 7919)  # large prime stride for more map diversity
        grids[f"MAP{i + 1:02d}"] = generate_tier_map(tier, rng)
    # Include seed in WAD path so each run gets its own file (no cross-run cache)
    wad_path = f"/tmp/doom_eval_{seed}.wad"
    write_grid_wad(wad_path, grids)

    probe = make_env(wad_path, "MAP01", episode_ticks=200, render_buffers=False)
    agent = DoomAgent(probe.observation_space, probe.action_space, "cpu")
    probe.close()

    win_name = f"RayMem-Net Live Gameplay ({num_maps} Random Maps)"
    if show_window:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    results = []
    aborted = False
    for i, tier in enumerate(tiers):
        if aborted:
            break
        mname = f"MAP{i + 1:02d}"
        ticks = 1400 if tier == 1 else (2100 if tier == 2 else (2800 if tier == 3 else 3500))
        env = make_env(wad_path, mname, episode_ticks=ticks, render_buffers=True)
        obs, _ = env.reset(seed=seed + i)
        agent.reset()
        st0 = env.privileged_state()
        dl0 = st0["door_lock"] if st0["door_lock"] is not None else []
        opened = {sid for sid, lock in enumerate(dl0) if lock >= 0 and st0["sector_ceiling"][sid] >= PLAYER_HEIGHT}
        cells = {(int(math.floor(st0["x"] / 64.0)), int(math.floor(st0["y"] / 64.0)))}
        doors = ldoors = steps = 0
        lat = []

        while True:
            t0 = time.perf_counter()
            action = agent.act(obs)
            lat.append((time.perf_counter() - t0) * 1000.0)
            st = env.privileged_state()

            if show_window:
                frame = _render_frame(
                    obs["rgb"],
                    agent._state,
                    st,
                    steps,
                    0.0,
                    tag=f"[{i + 1}/{num_maps} T{tier}] ",
                )
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(delay_ms) & 0xFF
                if key == 27:  # Esc
                    aborted = True
                    break
                if key == ord("n"):  # skip to next map
                    break

            obs, _, term, trunc, _ = env.step(action)
            steps += 1
            st_after = env.privileged_state()
            cells.add((int(math.floor(st_after["x"] / 64.0)), int(math.floor(st_after["y"] / 64.0))))
            dl = st_after["door_lock"] if st_after["door_lock"] is not None else []
            for sid, lock in enumerate(dl):
                if lock >= 0 and sid not in opened and st_after["sector_ceiling"][sid] >= PLAYER_HEIGHT:
                    opened.add(sid)
                    if lock > 0:
                        ldoors += 1
                    else:
                        doors += 1
            if term or trunc:
                break

        st_end = env.privileged_state()
        env.close()
        outcome = "EXIT" if st_end["exit_reached"] else ("DEAD" if st_end["dead"] else "TIMEOUT")
        rec = {
            "map": f"{mname}(T{tier})",
            "tier": tier,
            "outcome": outcome,
            "exit": float(st_end["exit_reached"]),
            "steps": steps,
            "hp": st_end["health"],
            "kills": st_end["kills"],
            "keys": int(np.sum(st_end["keys"])),
            "doors": doors,
            "ldoors": ldoors,
            "cells": len(cells),
            "dmg": st_end["damage_taken"],
            "ms": float(np.mean(lat)) if lat else 0.0,
        }
        results.append(rec)
        print(
            f"[{i + 1:2d}/{num_maps}] T{tier} {mname} | {outcome:7s} | steps={rec['steps']:3d} | "
            f"hp={rec['hp']:4.0f} | kills={rec['kills']:2d} | keys={rec['keys']} | "
            f"doors={rec['doors']} | ldoors={rec['ldoors']} | cells={rec['cells']:2d} | "
            f"dmg={rec['dmg']:3.0f} | {rec['ms']:.2f}ms",
            flush=True,
        )

    if show_window:
        cv2.destroyAllWindows()

    if results:
        print("\n=== 15-Map Summary ===")
        for t in sorted({r["tier"] for r in results}):
            sub = [r for r in results if r["tier"] == t]
            print(
                f"Tier {t} ({len(sub)} maps): exit={100*np.mean([r['exit'] for r in sub]):5.1f}% | "
                f"keys={np.mean([r['keys'] for r in sub]):.2f} | doors={np.mean([r['doors'] for r in sub]):.2f} | "
                f"cells={np.mean([r['cells'] for r in sub]):.1f} | kills={np.mean([r['kills'] for r in sub]):.2f} | "
                f"dmg={np.mean([r['dmg'] for r in sub]):.1f}"
            )
        print(
            f"Overall ({len(results)} maps): exit={100*np.mean([r['exit'] for r in results]):5.1f}% | "
            f"mean_act={np.mean([r['ms'] for r in results]):.2f} ms"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="submission/weights/raymem.pt")
    ap.add_argument("--ckpt-dir", type=str, default="training/checkpoints")
    ap.add_argument("--tier", type=int, default=1, choices=[1, 2, 3, 4])
    ap.add_argument("--map-idx", type=int, default=0)
    ap.add_argument("--wad", type=str, default=None)
    ap.add_argument("--map-name", type=str, default="MAP01")
    ap.add_argument("--out", type=str, default="training/replays/episode.mp4")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=6007)
    ap.add_argument("--eval-random", type=int, default=0, help="Run live evaluation across N random maps")
    ap.add_argument("--seed", type=int, default=None, help="Optional fixed seed (default: random each run)")
    ap.add_argument("--delay-ms", type=int, default=95, help="OpenCV frame delay ms in --eval-random (~95ms = real-time)")
    args = ap.parse_args()

    if args.eval_random > 0:
        eval_random_live(num_maps=args.eval_random, seed=args.seed, show_window=args.show, delay_ms=args.delay_ms)
        return

    if args.serve:
        serve_live(Path(args.ckpt_dir), tier=args.tier, port=args.port)
        return

    if args.wad:
        wad, mname = args.wad, args.map_name
    else:
        pool = build_map_pack("training/generated_maps", tiers=(args.tier,), maps_per_tier=4, seed_offset=90000, prefix="eval_heldout")
        wad, mname = pool[args.tier][args.map_idx]

    res = record_episode(args.checkpoint, wad, mname, args.out, show_window=args.show)
    print("Recorded:", res)


if __name__ == "__main__":
    main()
