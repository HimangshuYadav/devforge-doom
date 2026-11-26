"""Unit tests for RayMemNet, SpatialGridMemory ego-motion, and procedural mapgen."""

from __future__ import annotations

import math
import random

import numpy as np
import torch

from models.raymem import FactoredActionDist, RayMemConfig, RayMemNet, SpatialGridMemory
from training.mapgen import compute_subgoal_bfs, generate_tier_map, grid_to_udmf


def _dummy_obs(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "ray_distance": torch.rand(batch_size, 64),
        "ray_hit_type": torch.randint(0, 6, (batch_size, 64)),
        "vitals": torch.zeros(batch_size, 17),
        "ent_features": torch.zeros(batch_size, 32, 5),
        "ent_type": torch.zeros(batch_size, 32, dtype=torch.long),
        "ent_mask": torch.zeros(batch_size, 32),
    }


def test_raymem_no_nan_with_empty_entities():
    for use_grid in (False, True):
        model = RayMemNet(RayMemConfig(use_grid=use_grid))
        state = model.init_state(2, torch.device("cpu"))
        obs = _dummy_obs(2)
        logits, val, aux, fused, next_state = model.step(obs, state)
        assert logits.shape == (2, 12)
        assert val.shape == (2,)
        assert aux.shape == (2, 2)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(val).all()
        assert torch.isfinite(aux).all()
        assert torch.isfinite(fused).all()


def test_factored_action_dist_never_cancels():
    logits = torch.randn(32, 12)
    dist = FactoredActionDist(logits)
    act = dist.sample()
    assert act.shape == (32, 9)
    assert ((act[:, 0] + act[:, 1]) <= 1.0).all()
    assert ((act[:, 2] + act[:, 3]) <= 1.0).all()
    assert ((act[:, 4] + act[:, 5]) <= 1.0).all()
    lp = dist.log_prob(act)
    ent = dist.entropy()
    assert lp.shape == (32,) and torch.isfinite(lp).all()
    assert ent.shape == () or ent.shape == (32,)


def test_subgoal_bfs_key_then_exit():
    grid = [
        "#######",
        "#P.r.R#",
        "#####.#",
        "#....E#",
        "#######",
    ]
    d_nokey = compute_subgoal_bfs(grid, has_r=False, has_b=False, has_y=False)
    d_withkey = compute_subgoal_bfs(grid, has_r=True, has_b=False, has_y=False)
    # Without key, player at (1,1) is guided to red key at (1,3) -> dist = 2
    assert d_nokey[1][1] == 2 and d_nokey[1][3] == 0
    # With key, player at (1,3) is guided through R(1,5) to E(3,5) -> dist = 4
    assert d_withkey[1][3] == 4 and d_withkey[3][5] == 0


def test_spatial_grid_forward_shift_and_turn():
    mem = SpatialGridMemory(grid_size=32, cell_size=64.0, turn_step_rad=math.pi / 2)
    grid = mem.init_grid(1, torch.device("cpu"))
    # Splat a locked door straight ahead at distance = 256 units (4 cells ahead -> row 16 - 4 = 12, col 15..16)
    ray_dist = torch.ones(1, 64)
    ray_hit = torch.zeros(1, 64, dtype=torch.long)
    ray_dist[0, 0] = 256.0 / 1024.0
    ray_hit[0, 0] = 3  # locked_door

    vitals = torch.zeros(1, 17)
    prev_act = torch.zeros(1, 9)
    grid = mem.update_grid(grid, vitals, prev_act, ray_dist, ray_hit)
    assert grid[0, mem.CH_LOCKED, 12, 16] > 0.9

    # Now player turns 90 deg left (TURN_LEFT=1) behind an occluding wall at dist=128:
    # the remembered locked door at 256 should rotate 90 deg to the player's RIGHT (row ~15..16, col ~19..20)
    prev_act[0, 4] = 1.0  # TURN_LEFT
    ray_dist_occ = torch.full((1, 64), 128.0 / 1024.0)
    ray_hit_occ = torch.ones(1, 64, dtype=torch.long)  # wall at 128
    grid2 = mem.update_grid(grid, vitals, prev_act, ray_dist_occ, ray_hit_occ)
    # Peak of CH_LOCKED should now be on the right half (col >= 19) near center row (14..17)
    locked_map = grid2[0, mem.CH_LOCKED]
    r_max, c_max = divmod(int(locked_map.argmax().item()), 32)
    assert locked_map[r_max, c_max] > 0.5
    assert 14 <= r_max <= 17 and 18 <= c_max <= 22


def test_mapgen_all_tiers_valid_udmf():
    rng = random.Random(7)
    for tier in (1, 2, 3, 4):
        grid, ang = generate_tier_map(tier, rng)
        textmap = grid_to_udmf(grid, player_angle=ang)
        assert 'namespace = "zdoom";' in textmap
        assert "special = 243" in textmap  # exit present
        if tier in (3, 4):
            assert "special = 13" in textmap  # locked door present
