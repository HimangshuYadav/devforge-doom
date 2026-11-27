"""Curriculum schedule across the 4 hackathon tiers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    stage_id: int
    tier_weights: dict[int, float]
    auto_open_doors: bool
    episode_ticks: int
    rnd_coef: float
    count_bonus: float
    entropy_start: float
    entropy_end: float


STAGES: dict[int, CurriculumStage] = {
    1: CurriculumStage(
        name="combat_survival",
        stage_id=1,
        tier_weights={1: 1.0},
        auto_open_doors=True,
        episode_ticks=1400,
        rnd_coef=0.02,
        count_bonus=0.10,
        entropy_start=0.015,
        entropy_end=0.003,
    ),
    2: CurriculumStage(
        name="multi_room_explore",
        stage_id=2,
        tier_weights={1: 0.25, 2: 0.75},
        auto_open_doors=False,
        episode_ticks=2100,
        rnd_coef=0.04,
        count_bonus=0.15,
        entropy_start=0.010,
        entropy_end=0.002,
    ),
    3: CurriculumStage(
        name="keycard_locked_door",
        stage_id=3,
        tier_weights={1: 0.10, 2: 0.30, 3: 0.60},
        auto_open_doors=False,
        episode_ticks=2800,
        rnd_coef=0.04,
        count_bonus=0.15,
        entropy_start=0.008,
        entropy_end=0.0015,
    ),
    4: CurriculumStage(
        name="full_gauntlet",
        stage_id=4,
        tier_weights={1: 0.10, 2: 0.25, 3: 0.35, 4: 0.30},
        auto_open_doors=False,
        episode_ticks=3500,
        rnd_coef=0.03,
        count_bonus=0.14,
        entropy_start=0.005,
        entropy_end=0.0008,
    ),
    5: CurriculumStage(
        name="keycard_gauntlet",
        stage_id=5,
        tier_weights={1: 0.10, 2: 0.25, 3: 0.40, 4: 0.25},
        auto_open_doors=False,
        episode_ticks=3500,
        rnd_coef=0.015,
        count_bonus=0.06,
        entropy_start=0.003,
        entropy_end=0.0005,
    ),
    6: CurriculumStage(
        name="t4_gauntlet",
        stage_id=6,
        tier_weights={1: 0.05, 2: 0.15, 3: 0.25, 4: 0.55},
        auto_open_doors=False,
        episode_ticks=3500,
        rnd_coef=0.015,
        count_bonus=0.06,
        entropy_start=0.0025,
        entropy_end=0.0005,
    ),
    7: CurriculumStage(
        name="t4_mastery",
        stage_id=7,
        tier_weights={1: 0.05, 2: 0.10, 3: 0.15, 4: 0.70},
        auto_open_doors=False,
        episode_ticks=3500,
        rnd_coef=0.015,
        count_bonus=0.06,
        entropy_start=0.0025,
        entropy_end=0.0005,
    ),
}
