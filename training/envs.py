"""Vectorized ViZDoom training environments with reward shaping and exploration counts."""

from __future__ import annotations

from collections import OrderedDict
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
from typing import Any

import numpy as np

from doom_env import make_env
from doom_env.sensors import PLAYER_HEIGHT, RAY_LOCKED

from .curriculum import CurriculumStage
from .mapgen import compute_subgoal_bfs


def _extract_compact_obs(obs: dict) -> dict[str, np.ndarray]:
    """Strip rgb/depth during ray+entity+vitals training for fast IPC."""
    return {
        "ray_distance": obs["rays"]["distance"].astype(np.float32, copy=False),
        "ray_hit_type": obs["rays"]["hit_type"].astype(np.int64, copy=False),
        "vitals": obs["vitals"].astype(np.float32, copy=False),
        "ent_features": obs["visible_entities"]["features"].astype(np.float32, copy=False),
        "ent_type": obs["visible_entities"]["entity_type"].astype(np.int64, copy=False),
        "ent_mask": obs["visible_entities"]["mask"].astype(np.int8, copy=False),
    }


class ShapedDoomWorkerEnv:
    """Single-worker manager over a map pool with LRU DoomEnv caching and reward shaping."""

    def __init__(
        self,
        map_pool: dict[int, list[tuple[str, str]]],
        stage: CurriculumStage,
        seed: int = 0,
        max_cached_envs: int = 6,
    ):
        self.map_pool = map_pool
        self.stage = stage
        self.rng = random.Random(seed)
        self.max_cached_envs = max_cached_envs
        self._cache: OrderedDict[tuple[str, str, int], Any] = OrderedDict()

        self._env = None
        self._cur_tier = 1
        self._prev_state: dict | None = None
        self._prev_damage_dealt = 0.0
        self._opened_doors: set[int] = set()
        self._visited_cells: set[tuple[int, int]] = set()
        self._ep_reward = 0.0
        self._ep_ext_reward = 0.0
        self._ep_steps = 0
        self._ep_doors = 0
        self._ep_locked_doors = 0
        self._key_seen_ttl = 0
        self._locked_seen_ttl = 0
        self._saw_key_ep = False
        self._saw_locked_ep = False
        self._meta_cache: dict[str, dict[str, list[str]]] = {}
        self._bfs_cache: dict[tuple[str, str, tuple[bool, bool, bool]], list[list[int]] | None] = {}
        self._cur_wad = ""
        self._cur_map = ""
        self._prev_bfs_dist: float | None = None
        self._prev_hp: float = 100.0
        self._prev_armor: float = 0.0
        self._prev_ammo: float = 0.0
        self._prev_key_dist: float | None = None
        self._prev_health_dist: float | None = None
        self._prev_armor_dist: float | None = None
        self._exit_sighted: bool = False
        self._prev_turn: int = 0
        self._turn_streak: int = 0

    def set_stage(self, stage: CurriculumStage, map_pool: dict[int, list[tuple[str, str]]] | None = None) -> None:
        self.stage = stage
        if map_pool is not None:
            self.map_pool = map_pool
            self.close_cached()

    def close_cached(self) -> None:
        for env in self._cache.values():
            env.close()
        self._cache.clear()
        self._env = None

    def _get_env(self, wad: str, map_name: str, episode_ticks: int):
        key = (wad, map_name, episode_ticks)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        env = make_env(wad, map_name, episode_ticks=episode_ticks, render_buffers=False)
        self._cache[key] = env
        while len(self._cache) > self.max_cached_envs:
            _, old_env = self._cache.popitem(last=False)
            old_env.close()
        return env

    def _sample_map(self) -> tuple[int, str, str]:
        tiers = [t for t, w in self.stage.tier_weights.items() if w > 0 and t in self.map_pool and self.map_pool[t]]
        weights = [self.stage.tier_weights[t] for t in tiers]
        tier = self.rng.choices(tiers, weights=weights, k=1)[0]
        wad, map_name = self.rng.choice(self.map_pool[tier])
        return tier, wad, map_name

    def _read_damage_dealt(self) -> float:
        try:
            import vizdoom as vd
            if hasattr(vd.GameVariable, "DAMAGECOUNT"):
                return float(self._env._game.get_game_variable(vd.GameVariable.DAMAGECOUNT))
        except Exception:
            pass
        return 0.0

    def _update_aux_targets(self, obs: dict) -> np.ndarray:
        ent_mask = obs["visible_entities"]["mask"] > 0
        ent_types = obs["visible_entities"]["entity_type"][ent_mask]
        key_now = bool(np.any(ent_types == 9))  # entity_type 9 = 'key'
        locked_now = bool(np.any(obs["rays"]["hit_type"] == RAY_LOCKED))
        self._key_seen_ttl = 24 if key_now else max(0, self._key_seen_ttl - 1)
        self._locked_seen_ttl = 24 if locked_now else max(0, self._locked_seen_ttl - 1)
        return np.array([float(self._key_seen_ttl > 0), float(self._locked_seen_ttl > 0)], dtype=np.float32)

    def _lookup_subgoal_dist(self, wad: str, map_name: str, st: dict) -> float | None:
        meta_path = Path(wad).with_suffix(".meta.json")
        if wad not in self._meta_cache:
            if meta_path.is_file():
                self._meta_cache[wad] = json.loads(meta_path.read_text())
            else:
                self._meta_cache[wad] = {}
        grid = self._meta_cache[wad].get(map_name)
        if not grid:
            return None
        keys = st["keys"]  # blue, yellow, red, ...
        key_state = (bool(keys[2] > 0.5 or keys[5] > 0.5), bool(keys[0] > 0.5 or keys[3] > 0.5), bool(keys[1] > 0.5 or keys[4] > 0.5))
        ckey = (wad, map_name, key_state)
        if ckey not in self._bfs_cache:
            self._bfs_cache[ckey] = compute_subgoal_bfs(grid, *key_state)
        table = self._bfs_cache[ckey]
        rows, cols = len(grid), len(grid[0])
        c = max(0, min(cols - 1, int(st["x"] // 64.0)))
        r = max(0, min(rows - 1, rows - 1 - int(st["y"] // 64.0)))
        d = table[r][c]
        return None if d >= 9999 else float(d)

    def reset(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        tier, wad, map_name = self._sample_map()
        self._cur_tier = tier
        self._cur_wad = wad
        self._cur_map = map_name
        # Match evaluation tick limits per tier so T1/T2 learn evaluation-pace urgency
        tier_ticks = 1400 if tier == 1 else (2100 if tier == 2 else (2800 if tier == 3 else 3500))
        ep_ticks = min(self.stage.episode_ticks, tier_ticks)
        self._env = self._get_env(wad, map_name, ep_ticks)
        obs, _ = self._env.reset(seed=self.rng.randint(0, 2**30))
        st = self._env.privileged_state()

        self._prev_state = st
        self._prev_damage_dealt = self._read_damage_dealt()
        self._prev_bfs_dist = self._lookup_subgoal_dist(wad, map_name, st)
        self._opened_doors = set()
        if st["door_lock"] is not None and st["sector_ceiling"] is not None:
            for sid, lock in enumerate(st["door_lock"]):
                if lock >= 0 and st["sector_ceiling"][sid] >= PLAYER_HEIGHT:
                    self._opened_doors.add(sid)

        cell = (int(math.floor(st["x"] / 64.0)), int(math.floor(st["y"] / 64.0)))
        self._visited_cells = {cell}
        self._ep_reward = 0.0
        self._ep_ext_reward = 0.0
        self._ep_steps = 0
        self._ep_doors = 0
        self._ep_locked_doors = 0
        self._key_seen_ttl = 0
        self._locked_seen_ttl = 0
        self._saw_key_ep = False
        self._saw_locked_ep = False
        self._prev_hp = float(st.get("health", 100.0))
        self._prev_armor = float(obs["vitals"][1])
        self._prev_ammo = float(np.sum(obs["vitals"][4:8]))
        self._prev_key_dist = None
        self._prev_health_dist = None
        self._prev_armor_dist = None
        self._exit_sighted = False
        self._prev_turn = 0
        self._turn_streak = 0

        aux = self._update_aux_targets(obs)
        return _extract_compact_obs(obs), aux

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, np.ndarray, dict[str, Any]]:
        obs_before = self._env._last_obs
        obs, _, terminated, truncated, _ = self._env.step(action)
        done = bool(terminated or truncated)
        st = self._env.privileged_state()
        prev = self._prev_state
        dmg_dealt_now = self._read_damage_dealt()

        time_frac = float(st["tic"]) / max(1, st["episode_ticks"])  # 0.0 → 1.0 over episode
        # Progressive step penalty: starts mild, ramps to 2.5× at end → urgency to exit
        step_penalty = -(0.006 + 0.009 * time_frac)
        reward = step_penalty
        self._ep_steps += 1

        # Exit & death
        if st["exit_reached"]:
            rem_frac = max(0.0, 1.0 - st["tic"] / max(1, st["episode_ticks"]))
            reward += 20.0 + 5.0 * rem_frac
        elif st["dead"]:
            reward -= 10.0  # strongly penalize dying so agent never suicide-trades in combat

        # Keys picked up
        keys_now = float(np.sum(st["keys"]))
        keys_prev = float(np.sum(prev["keys"]))
        if keys_now > keys_prev:
            reward += 8.0 * (keys_now - keys_prev)
            self._prev_key_dist = None

        # Health / medkit / stimpack, armor, ammo, and general item pickups
        hp_now = float(st["health"])
        dhealth = max(0.0, hp_now - self._prev_hp)
        if dhealth > 0.0:
            # Bigger reward when critically injured: +0.25/hp at <30, +0.18 at <60, +0.10 above
            if self._prev_hp < 30.0:
                hp_mult = 0.25
            elif self._prev_hp < 60.0:
                hp_mult = 0.18
            else:
                hp_mult = 0.10
            reward += min(5.0, hp_mult * dhealth)
            self._prev_health_dist = None

        armor_now = float(obs["vitals"][1])
        darmor = max(0.0, armor_now - self._prev_armor)
        if darmor > 0.0:
            reward += min(5.0, 0.05 * darmor)
            self._prev_armor_dist = None

        ammo_now = float(np.sum(obs["vitals"][4:8]))
        dammo = max(0.0, ammo_now - self._prev_ammo)
        if dammo > 0.0:
            reward += min(1.5, 0.05 * dammo)

        ditems = max(0, int(st["items"]) - int(prev["items"]))
        if ditems > 0:
            reward += 0.30 * ditems

        # First-sighting milestone + approach shaping for visible keycards & medkits
        if not done:
            em = obs["visible_entities"]["mask"] > 0
            etypes = obs["visible_entities"]["entity_type"][em]
            efeats = obs["visible_entities"]["features"][em]
            key_mask = etypes == 9
            if np.any(key_mask):
                if not self._saw_key_ep:
                    self._saw_key_ep = True
                    reward += 0.6
                cur_kdist = float(np.min(efeats[key_mask, 0]))
                if self._prev_key_dist is not None:
                    # features[:, 0] is distance / 1024, so 1 cell (64u) = 0.0625; *6.0 = +0.375/cell
                    reward += 6.0 * float(np.clip(self._prev_key_dist - cur_kdist, -0.15, 0.15))
                self._prev_key_dist = cur_kdist
            else:
                self._prev_key_dist = None

            health_mask = etypes == 5
            # Seek health items whenever below 95 (always worth grabbing), scale approach pull by urgency
            if np.any(health_mask):
                hp_urgency = max(1.0, (95.0 - hp_now) / 30.0)  # 1.0 at 65hp → 3.0 at ≤5hp
                cur_hdist = float(np.min(efeats[health_mask, 0]))
                if self._prev_health_dist is not None and hp_now < 95.0:
                    reward += min(1.2, 8.0 * hp_urgency * float(np.clip(self._prev_health_dist - cur_hdist, -0.15, 0.15)))
                self._prev_health_dist = cur_hdist
            else:
                self._prev_health_dist = None

            armor_mask = etypes == 6
            if armor_now < 50.0 and np.any(armor_mask):
                cur_adist = float(np.min(efeats[armor_mask, 0]))
                if self._prev_armor_dist is not None:
                    reward += 6.0 * float(np.clip(self._prev_armor_dist - cur_adist, -0.15, 0.15))
                self._prev_armor_dist = cur_adist
            else:
                self._prev_armor_dist = None

            if not self._saw_locked_ep and np.any(obs["rays"]["hit_type"] == RAY_LOCKED):
                self._saw_locked_ep = True
                reward += 0.5

        # Doors / locked doors opened
        opened_locked_this_step = False
        if st["door_lock"] is not None and st["sector_ceiling"] is not None:
            for sid, lock in enumerate(st["door_lock"]):
                if lock >= 0 and sid not in self._opened_doors and st["sector_ceiling"][sid] >= PLAYER_HEIGHT:
                    self._opened_doors.add(sid)
                    if lock > 0:
                        reward += 6.0
                        self._ep_locked_doors += 1
                        opened_locked_this_step = True
                    else:
                        reward += 1.0
                        self._ep_doors += 1

        # Discourage spamming USE when no usable door is within actual Doom USE reach (~92 units)
        # Also penalize trying to open or push into a locked gate without the matching key!
        if obs_before is not None:
            ht = obs_before["rays"]["hit_type"]
            hd = obs_before["rays"]["distance"]
            near_unlocked = bool(np.any((ht == 2) & (hd < 0.09)))
            near_locked = bool(np.any((ht == 3) & (hd < 0.09)))
            if action[7] == 1:
                if near_locked and not opened_locked_this_step:
                    reward -= 0.08  # trying to open locked gate without matching key
                elif not near_unlocked and not near_locked:
                    reward -= 0.04  # USE spam away from doors
            if near_locked and keys_prev <= 0.0 and action[0] == 1:
                reward -= 0.05  # pushing forward into a locked gate with 0 keys

        # Discourage blind wall/door shooting, pointless weapon switching, backward wandering, and turn jitter
        enemy_in_fov = False
        if obs_before is not None:
            em = obs_before["visible_entities"]["mask"] > 0
            et = obs_before["visible_entities"]["entity_type"][em]
            enemy_in_fov = bool(np.any(((et >= 1) & (et <= 3)) | (et == 10)))
            if action[6] == 1 and not enemy_in_fov:
                reward -= 0.03
            if action[8] == 1 and obs_before["vitals"][3] > 0:
                reward -= 0.02
            # Only penalise BACK when no enemy seen AND health is above 40 (earlier retreat allowed)
            if not enemy_in_fov and action[1] == 1 and self._prev_hp > 40.0:
                reward -= 0.02

        turn_now = 1 if (action[4] == 1 and action[5] == 0) else (-1 if (action[5] == 1 and action[4] == 0) else 0)
        if turn_now != 0 and turn_now == self._prev_turn:
            self._turn_streak += 1
        elif turn_now != 0:
            self._turn_streak = 1
        else:
            self._turn_streak = 0
        if not enemy_in_fov and turn_now != 0 and turn_now == -self._prev_turn:
            reward -= 0.02  # was 0.015: stronger turn-oscillation discouragement
        self._prev_turn = turn_now

        # Combat: kills & damage dealt & damage taken (stronger penalty when low HP)
        dkills = max(0, st["kills"] - prev["kills"])
        if dkills > 0:
            reward += 1.5 * dkills
        ddmg_dealt = max(0.0, dmg_dealt_now - self._prev_damage_dealt)
        if ddmg_dealt > 0:
            reward += min(1.5, 0.015 * ddmg_dealt)
            # Small bonus for using Shotgun/Chaingun (slot >= 3) effectively in combat
            if enemy_in_fov and float(obs["vitals"][2]) >= 3.0:
                reward += 0.05

        ddmg_taken = max(0.0, st["damage_taken"] - prev["damage_taken"])
        if ddmg_taken > 0:
            dmg_pen = 0.08 if self._prev_hp < 40.0 else 0.05
            reward -= min(5.0, dmg_pen * ddmg_taken)

        # Reward active strafe-dodging during combat when avoiding damage
        if enemy_in_fov and (action[2] == 1 or action[3] == 1) and ddmg_taken == 0:
            reward += 0.02

        # Exploration count bonus (first visit to 64x64 cell); keep full bonus up to 50 cells when searching for keys (T3: <1, T4: <2)
        need_more_keys = (self._cur_tier == 3 and keys_now < 1.0) or (self._cur_tier == 4 and keys_now < 2.0)
        cell_cap = 50 if need_more_keys else 25
        cell = (int(math.floor(st["x"] / 64.0)), int(math.floor(st["y"] / 64.0)))
        if cell not in self._visited_cells:
            self._visited_cells.add(cell)
            cell_bonus = self.stage.count_bonus if len(self._visited_cells) <= cell_cap else self.stage.count_bonus * 0.3
            reward += cell_bonus

        # Idling / spinning-in-place penalty (exempt deliberate 180-deg turn-arounds <= 14 steps)
        moved = math.hypot(st["x"] - prev["x"], st["y"] - prev["y"])
        if moved < 4.0 and not (1 <= self._turn_streak <= 14):
            reward -= 0.04

        # --- BFS exit-seeking with time-scaled + close-range weight ---
        # BFS weight ramps from 0.40 → 0.65 in the second half of the episode,
        # and boosts 2.5x when within 3 cells of the active subgoal (exit/key) so agent never misses E right in front of it.
        bfs_weight = 0.40 + 0.25 * max(0.0, 2.0 * time_frac - 1.0)
        cur_bfs_dist = self._lookup_subgoal_dist(self._cur_wad, self._cur_map, st)
        if cur_bfs_dist is not None and self._prev_bfs_dist is not None:
            if keys_now > keys_prev:
                self._prev_bfs_dist = cur_bfs_dist
            else:
                local_mult = 2.5 if cur_bfs_dist <= 3.0 else 1.0
                delta_bfs = np.clip(self._prev_bfs_dist - cur_bfs_dist, -2.0, 2.0)
                reward += bfs_weight * local_mult * float(delta_bfs)
        if not self._exit_sighted and cur_bfs_dist is not None and cur_bfs_dist <= 2.0:
            if self._cur_tier <= 2 or keys_now > 0:
                self._exit_sighted = True
                reward += 0.5
        self._prev_bfs_dist = cur_bfs_dist

        self._prev_state = st
        self._prev_hp = hp_now
        self._prev_armor = armor_now
        self._prev_ammo = ammo_now
        self._prev_damage_dealt = dmg_dealt_now
        self._ep_reward += reward
        self._ep_ext_reward += reward

        info: dict[str, Any] = {}
        if done:
            info["episode"] = {
                "reward": self._ep_reward,
                "steps": self._ep_steps,
                "tier": self._cur_tier,
                "exit_reached": float(st["exit_reached"]),
                "dead": float(st["dead"]),
                "keycards": float(np.sum(st["keys"])),
                "doors_opened": float(self._ep_doors),
                "locked_doors_opened": float(self._ep_locked_doors),
                "unique_cells": float(len(self._visited_cells)),
                "kills": float(st["kills"]),
                "damage_taken": float(st["damage_taken"]),
            }
            next_obs, aux = self.reset()
        else:
            aux = self._update_aux_targets(obs)
            next_obs = _extract_compact_obs(obs)

        return next_obs, float(reward), done, aux, info


def _worker_loop(conn, map_pool, stage, seed: int):
    worker = ShapedDoomWorkerEnv(map_pool, stage, seed=seed)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, aux = worker.reset()
                conn.send((obs, aux))
            elif cmd == "step":
                conn.send(worker.step(payload))
            elif cmd == "set_stage":
                new_stage, new_pool = payload
                worker.set_stage(new_stage, new_pool)
                conn.send(True)
            elif cmd == "close":
                worker.close_cached()
                conn.close()
                break
    except EOFError:
        worker.close_cached()


class DoomVecEnv:
    """Multiprocess vectorized Doom environment."""

    def __init__(
        self,
        num_envs: int,
        map_pool: dict[int, list[tuple[str, str]]],
        stage: CurriculumStage,
        seed: int = 42,
    ):
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for i in range(num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(child_conn, map_pool, stage, seed + i * 97),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

    def reset(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        for c in self._conns:
            c.send(("reset", None))
        results = [c.recv() for c in self._conns]
        obs_list = [r[0] for r in results]
        aux_list = [r[1] for r in results]
        return _stack_obs(obs_list), np.stack(aux_list, axis=0)

    def step(self, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        for i, c in enumerate(self._conns):
            c.send(("step", actions[i]))
        results = [c.recv() for c in self._conns]
        obs = _stack_obs([r[0] for r in results])
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=np.float32)
        aux = np.stack([r[3] for r in results], axis=0)
        infos = [r[4] for r in results]
        return obs, rewards, dones, aux, infos

    def set_stage(self, stage: CurriculumStage, map_pool: dict[int, list[tuple[str, str]]] | None = None) -> None:
        for c in self._conns:
            c.send(("set_stage", (stage, map_pool)))
        for c in self._conns:
            c.recv()

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except OSError:
                pass
        for p in self._procs:
            p.join(timeout=3)
            if p.is_alive():
                p.kill()


def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = obs_list[0].keys()
    return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}
