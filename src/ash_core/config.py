"""Simulation mode, curriculum, teammate-visibility ablation, and reward configuration models."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic import model_validator

from ash_core.loadouts import resolve_diy_config, resolve_loadout_config


SP_ROOT = Path(__file__).resolve().parents[3] / "sp"


class DifficultyMode(StrEnum):
    """Stronghold Protocol difficulty protocol."""

    FAST = "fast"
    STANDARD = "standard"
    HAZARD = "hazard"
    EXTREME = "extreme"
    ULTIMATE = "ultimate"


class MatchFormat(StrEnum):
    """Single-player vs co-op Alliance match format."""

    SOLO_RAPID = "solo_rapid"
    SOLO_STANDARD = "solo_standard"
    ALLIANCE = "alliance"


class TeammateVisibility(StrEnum):
    """Controlled ablation switch for Alliance teammate observability."""

    VISIBLE = "visible"
    FULL = "full"
    BLIND = "blind"


class TickRateConfig(BaseModel):
    """Logic frame-rate configuration supporting normal 30 FPS and Boss 20 FPS."""

    model_config = ConfigDict(frozen=True)

    normal_fps: int = Field(default=30, ge=10, le=60)
    boss_fps: int = Field(default=20, ge=10, le=60)
    targeting_scan_interval_frames: int = Field(default=3, ge=1, le=15)
    enable_boss_frame_drop_jitter: bool = False
    jitter_min_fps: int = Field(default=15, ge=5, le=30)


class RewardConfig(BaseModel):
    """Victory-gated cooperative-competitive reward configuration with annealed shaping.

    Cooperative gate: the team MUST clear the Final Assault (``victory=True``) before any
    adversarial Boss DPS share or MVP ranking bonus is awarded. On defeat, competitive
    bonuses are strictly zero so agents never grief teammates into a team wipe.

    Early exploration shaping (expiring-gold usage, golden merges) is scaled by
    ``shaping_scale`` (1.0 -> 0.0 over curriculum/training) so late-stage RL optimizes
    purely for Victory + Zero-Sum Boss DPS Share MVP.
    """

    model_config = ConfigDict(frozen=True)

    round_clear_bonus: float = Field(default=0.16, ge=0.0)
    round_clear_convex: bool = True
    perfect_round_bonus: float = Field(default=0.0, ge=0.0)
    lp_loss_penalty: float = Field(default=0.0, ge=0.0)
    elimination_penalty: float = Field(default=0.0, ge=0.0)
    victory_base_bonus: float = Field(default=6.0, ge=0.0)
    defeat_boss_progress_weight: float = Field(default=1.5, ge=0.0)
    adversarial_boss_share_weight: float = Field(default=4.0, ge=0.0)
    adversarial_rank_bonuses: tuple[float, float, float, float] = (1.2, 0.3, -0.3, -1.2)
    shaping_scale: float = Field(default=1.0, ge=0.0, le=1.0)
    shaping_merge_bonus: float = Field(default=0.0, ge=0.0)
    shaping_unspent_gold_penalty: float = Field(default=0.005, ge=0.0)
    kill_ratio_bonus: float = Field(default=0.0, ge=0.0)
    low_hp_danger_scale: float = Field(default=0.0, ge=0.0)
    prep_waste_penalty: float = Field(default=0.0, ge=0.0)


class MultiEnvSlice(BaseModel):
    """Weighted environment slice for heterogeneous multi-environment PPO training."""

    model_config = ConfigDict(frozen=True)

    label: str
    weight: float = Field(gt=0.0)
    match_format: MatchFormat
    difficulty: DifficultyMode
    mode_id: str | None = None
    num_seats: int = Field(default=4, ge=1, le=4)


DEFAULT_MULTI_ENV_PHASE1: tuple[MultiEnvSlice, ...] = (
    MultiEnvSlice(
        label="solo_rapid",
        weight=0.20,
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
    ),
    MultiEnvSlice(
        label="solo:hazard",
        weight=0.25,
        match_format=MatchFormat.SOLO_STANDARD,
        difficulty=DifficultyMode.HAZARD,
        mode_id="mode_single_8",
        num_seats=1,
    ),
    MultiEnvSlice(
        label="solo:extreme",
        weight=0.25,
        match_format=MatchFormat.SOLO_STANDARD,
        difficulty=DifficultyMode.EXTREME,
        mode_id="mode_single_14",
        num_seats=1,
    ),
    MultiEnvSlice(
        label="solo:ultimate",
        weight=0.15,
        match_format=MatchFormat.SOLO_STANDARD,
        difficulty=DifficultyMode.ULTIMATE,
        mode_id="mode_single_20",
        num_seats=1,
    ),
    MultiEnvSlice(
        label="alliance:ultimate",
        weight=0.15,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.ULTIMATE,
        num_seats=4,
    ),
)

DEFAULT_MULTI_ENV_PHASE2: tuple[MultiEnvSlice, ...] = (
    MultiEnvSlice(
        label="alliance:ultimate",
        weight=0.50,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.ULTIMATE,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="solo:ultimate",
        weight=0.20,
        match_format=MatchFormat.SOLO_STANDARD,
        difficulty=DifficultyMode.ULTIMATE,
        mode_id="mode_single_20",
        num_seats=1,
    ),
    MultiEnvSlice(
        label="alliance:extreme",
        weight=0.15,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.EXTREME,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="alliance:hazard",
        weight=0.10,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.HAZARD,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="solo_rapid",
        weight=0.05,
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
    ),
)


class CurriculumStage(BaseModel):
    """Single stage in the zero-prior automatic difficulty ladder."""

    model_config = ConfigDict(frozen=True)

    name: str
    match_format: MatchFormat
    difficulty: DifficultyMode
    mode_id: str | None = None
    num_seats: int = Field(default=4, ge=1, le=4)
    promote_win_rate: float = Field(default=0.55, ge=0.0, le=1.0)
    min_episodes: int = Field(default=24, ge=1)


DEFAULT_CURRICULUM_STAGES: tuple[CurriculumStage, ...] = (
    CurriculumStage(
        name="stage0_solo_rapid",
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
        promote_win_rate=0.60,
        min_episodes=24,
    ),
    CurriculumStage(
        name="stage1_alliance_standard",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.STANDARD,
        num_seats=4,
        promote_win_rate=0.60,
        min_episodes=32,
    ),
    CurriculumStage(
        name="stage2_alliance_hazard",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.HAZARD,
        num_seats=4,
        promote_win_rate=0.55,
        min_episodes=32,
    ),
    CurriculumStage(
        name="stage3_alliance_extreme",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.EXTREME,
        num_seats=4,
        promote_win_rate=0.50,
        min_episodes=40,
    ),
    CurriculumStage(
        name="stage4_alliance_ultimate",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.ULTIMATE,
        num_seats=4,
        promote_win_rate=1.0,
        min_episodes=100,
    ),
)


DEFAULT_GAME_VERSION = "act3autochess@V3_1_1"


def _mumu_roster() -> dict[str, Any]:
    """Pin the controlled seats even when a training CLI requests the legacy meta preset."""
    import json

    root = SP_ROOT.parent / "loadouts" / "mumu-v3_1_1"
    loadout = json.loads((root / "loadout.json").read_text(encoding="utf8"))
    diy = json.loads((root / "diy.json").read_text(encoding="utf8"))
    if len(loadout) != 142 or len(diy) != 4 or any(
        set(entry) != {"skill", "module"} or entry["skill"] not in (0, 1, 2)
        or not entry["module"] for entry in loadout.values()
    ):
        raise ValueError("Incomplete MuMu roster for V3_1_1")
    return dict(
        loadout_preset="default", diy_preset="none", loadout_overrides=loadout, diy_overrides=diy
    )


class ModeConfig(BaseModel):
    """Rule parameters for Ultimate & Alliance Stronghold Protocol simulations."""

    model_config = ConfigDict(frozen=True)

    game_version: str = DEFAULT_GAME_VERSION
    mode_id: str | None = None
    difficulty: DifficultyMode = DifficultyMode.ULTIMATE
    match_format: MatchFormat = MatchFormat.ALLIANCE
    num_seats: int = Field(default=4, ge=1, le=4)
    total_rounds: int = Field(default=14, ge=9, le=20)
    regulation_level: int = Field(default=20, ge=0, le=20)
    prep_seconds: float = Field(default=70.0, gt=0.0)
    draft_choices_count: int = Field(default=6, ge=1)
    draft_first_seconds: float = Field(default=30.0, gt=0.0)
    draft_other_seconds: float = Field(default=16.0, gt=0.0)
    ultimate_speed_scale_from_round: int = Field(default=3, ge=1)
    ultimate_enemy_speed_multiplier: float = Field(default=1.30, ge=1.0)
    coop_defense_grants_bond_stacks: bool = False
    merge_team_hp_on_final_boss: bool = True
    auto_assist_on_ready: bool = True
    teammate_strategies: tuple[str, ...] = ("legacy",)
    teammate_visibility: TeammateVisibility = TeammateVisibility.FULL
    loadout_preset: str = "default"
    diy_preset: str = "none"
    loadout_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    diy_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tick_rate: TickRateConfig = Field(default_factory=TickRateConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)

    @model_validator(mode="before")
    @classmethod
    def use_workspace_roster(cls, values: Any) -> Any:
        if isinstance(values, dict) and (
            values.get("game_version", DEFAULT_GAME_VERSION) == "act3autochess@V3_1_1"
        ):
            return {**values, **_mumu_roster()}
        return values

    def resolved_loadout(self) -> dict[str, dict[str, Any]]:
        """Return effective operator skill/module loadout map passed to Stronghold-Protocol."""
        return resolve_loadout_config(
            self.loadout_preset, self.loadout_overrides, self.game_version
        )

    def resolved_diy(self) -> dict[str, dict[str, Any]]:
        """Return effective 5★/6★ DIY outer-aid slot map passed to Stronghold-Protocol."""
        return resolve_diy_config(self.diy_preset, self.diy_overrides, self.game_version)

    def enemy_speed_multiplier(self, round_index: int) -> float:
        """Return effective enemy movement-speed multiplier for a round."""
        if (
            self.difficulty == DifficultyMode.ULTIMATE
            and round_index >= self.ultimate_speed_scale_from_round
        ):
            return self.ultimate_enemy_speed_multiplier
        return 1.0


def allocate_multi_env_modes(
    base_mode: ModeConfig,
    num_envs: int,
    *,
    slices: tuple[MultiEnvSlice, ...] = DEFAULT_MULTI_ENV_PHASE1,
    rank: int = 0,
    world_size: int = 1,
    shaping_scale: float | None = None,
) -> list[tuple[str, ModeConfig]]:
    """Deterministically assign weighted multi-env ModeConfigs across parallel workers."""
    total_workers = max(1, num_envs * max(1, world_size))
    weight_sum = sum(s.weight for s in slices)
    raw = [total_workers * (s.weight / weight_sum) for s in slices]
    counts = [int(x) for x in raw]
    rem = total_workers - sum(counts)
    remainders = sorted(
        range(len(slices)),
        key=lambda i: (raw[i] - counts[i], slices[i].weight),
        reverse=True,
    )
    for i in range(rem):
        counts[remainders[i % len(slices)]] += 1

    # Interleave slices across global worker slots so every DDP rank gets a balanced mix.
    global_slots: list[MultiEnvSlice] = []
    left = list(counts)
    while len(global_slots) < total_workers:
        progressed = False
        for i, sl in enumerate(slices):
            if left[i] > 0:
                global_slots.append(sl)
                left[i] -= 1
                progressed = True
        if not progressed:
            break

    reward_cfg = (
        base_mode.reward.model_copy(update={"shaping_scale": shaping_scale})
        if shaping_scale is not None
        else base_mode.reward
    )
    assigned: list[tuple[str, ModeConfig]] = []
    for local_i in range(num_envs):
        slot_idx = (rank + local_i * max(1, world_size)) % len(global_slots)
        sl = global_slots[slot_idx]
        m = base_mode.model_copy(
            update={
                "match_format": sl.match_format,
                "difficulty": sl.difficulty,
                "mode_id": sl.mode_id,
                "num_seats": sl.num_seats,
                "reward": reward_cfg,
            }
        )
        assigned.append((sl.label, m))
    return assigned
