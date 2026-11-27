"""Launch the final DoomAgent on 15 fresh random maps with a clean DOOM view + live stats HUD."""

from __future__ import annotations

import argparse
import math
import random

import cv2
import numpy as np

from doom_env import make_env
from doom_env.sensors import PLAYER_HEIGHT
from submission.agent import DoomAgent
from training.mapgen import generate_tier_map, write_grid_wad


def main() -> None:
    ap = argparse.ArgumentParser(description="Watch the final DoomAgent play fresh random DOOM maps.")
    ap.add_argument("--maps", type=int, default=15, help="Number of random maps to play (default: 15)")
    ap.add_argument("--seed", type=int, default=None, help="Optional fixed seed (default: random each run)")
    ap.add_argument("--delay", type=int, default=100, help="Frame delay in ms (default: 100)")
    ap.add_argument("--no-window", action="store_true", help="Run headless without opening a window")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 2**30)
    print(f"Generating {args.maps} fresh random maps (seed={seed}) | Esc=quit, n=next map", flush=True)

    tiers = [((i * 4) // args.maps) + 1 for i in range(args.maps)]
    grids = {f"MAP{i + 1:02d}": generate_tier_map(t, random.Random(seed + i * 7919)) for i, t in enumerate(tiers)}
    wad = f"/tmp/doom_final_{seed}.wad"
    write_grid_wad(wad, grids)

    probe = make_env(wad, "MAP01", episode_ticks=200, render_buffers=False)
    agent = DoomAgent(probe.observation_space, probe.action_space, "cpu")
    probe.close()

    win = "DOOM - Matrix Agent"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    results = []
    aborted = False
    for i, tier in enumerate(tiers):
        if aborted:
            break
        mname = f"MAP{i + 1:02d}"
        ticks = 1400 if tier == 1 else (2100 if tier == 2 else (2800 if tier == 3 else 3500))
        env = make_env(wad, mname, episode_ticks=ticks, render_buffers=not args.no_window)
        obs, _ = env.reset(seed=seed + i)
        agent.reset()

        st0 = env.privileged_state()
        dl0 = st0["door_lock"] if st0["door_lock"] is not None else []
        opened = {sid for sid, lock in enumerate(dl0) if lock >= 0 and st0["sector_ceiling"][sid] >= PLAYER_HEIGHT}
        cells = {(int(math.floor(st0["x"] / 64.0)), int(math.floor(st0["y"] / 64.0)))}
        doors = ldoors = steps = 0

        while True:
            st = env.privileged_state()
            if not args.no_window:
                frame = cv2.cvtColor(cv2.resize(obs["rgb"], (640, 480), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
                bar = np.zeros((34, 640, 3), dtype=np.uint8)
                hud = (
                    f"[{i + 1}/{args.maps} T{tier}] Step {steps} | HP {int(st['health'])} | "
                    f"Armor {int(obs['vitals'][1])} | Kills {st['kills']} | Keys {int(np.sum(st['keys']))} | "
                    f"Doors {doors}+{ldoors}L"
                )
                cv2.putText(bar, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 235, 255), 1, cv2.LINE_AA)
                cv2.imshow(win, np.vstack([bar, frame]))
                key = cv2.waitKey(args.delay) & 0xFF
                if key == 27:
                    aborted = True
                    break
                if key == ord("n"):
                    break

            obs, _, term, trunc, _ = env.step(agent.act(obs))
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
        results.append(float(st_end["exit_reached"]))
        print(
            f"[{i + 1:2d}/{args.maps}] T{tier} {mname} | {outcome:7s} | steps={steps:3d} | "
            f"hp={st_end['health']:4.0f} | kills={st_end['kills']:2d} | keys={int(np.sum(st_end['keys']))} | "
            f"doors={doors} | ldoors={ldoors} | cells={len(cells):2d} | dmg={st_end['damage_taken']:3.0f}",
            flush=True,
        )

    if not args.no_window:
        cv2.destroyAllWindows()
    if results:
        print(f"\nOverall ({len(results)} maps): exit={100 * np.mean(results):.1f}%", flush=True)


if __name__ == "__main__":
    main()
