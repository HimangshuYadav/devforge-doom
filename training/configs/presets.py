"""Preset configurations for Phases 1-4 training and ablations."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrainPreset:
    name: str
    stage: int
    auto_curriculum: bool
    use_grid: bool
    use_rnd: bool
    total_steps: int
    num_envs: int
    rollout_steps: int
    seq_len: int
    lr: float
    eval_interval: int


PHASE1_COMBAT_BASELINE = TrainPreset(
    name="phase1_combat_baseline",
    stage=1,
    auto_curriculum=False,
    use_grid=False,
    use_rnd=False,
    total_steps=160_000,
    num_envs=8,
    rollout_steps=128,
    seq_len=16,
    lr=3e-4,
    eval_interval=40_000,
)

PHASE2_ABLATION_NOGRID = TrainPreset(
    name="phase2_ablate_nogrid",
    stage=2,
    auto_curriculum=False,
    use_grid=False,
    use_rnd=False,
    total_steps=160_000,
    num_envs=8,
    rollout_steps=128,
    seq_len=16,
    lr=3e-4,
    eval_interval=40_000,
)

PHASE2_GRID_RND = TrainPreset(
    name="phase2_grid_rnd",
    stage=2,
    auto_curriculum=False,
    use_grid=True,
    use_rnd=True,
    total_steps=160_000,
    num_envs=8,
    rollout_steps=128,
    seq_len=16,
    lr=3e-4,
    eval_interval=40_000,
)

PHASE3_KEYCARD = TrainPreset(
    name="phase3_keycard",
    stage=3,
    auto_curriculum=False,
    use_grid=True,
    use_rnd=True,
    total_steps=240_000,
    num_envs=8,
    rollout_steps=128,
    seq_len=16,
    lr=2.5e-4,
    eval_interval=40_000,
)

PHASE4_GAUNTLET = TrainPreset(
    name="phase4_gauntlet",
    stage=4,
    auto_curriculum=False,
    use_grid=True,
    use_rnd=True,
    total_steps=320_000,
    num_envs=8,
    rollout_steps=128,
    seq_len=16,
    lr=2e-4,
    eval_interval=40_000,
)

PRESETS = {
    p.name: asdict(p)
    for p in (
        PHASE1_COMBAT_BASELINE,
        PHASE2_ABLATION_NOGRID,
        PHASE2_GRID_RND,
        PHASE3_KEYCARD,
        PHASE4_GAUNTLET,
    )
}
