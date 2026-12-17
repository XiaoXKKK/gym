"""Gymnasium access to the exact tactical simulator for external agents."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_core.config import MatchFormat, ModeConfig, TeammateVisibility, TickRateConfig
from ash_sim.tactical_env import ExactRuntime, StrongholdTacticalEnv

Scenario = Literal["solo", "alliance"]
Observation = dict[str, NDArray[Any]]

# All parameter-free primaries occur once, with target and direction zero.
# Only the two conditional heads expand. This avoids invalid cross products
# and makes the mask compatible with Discrete.sample and MaskablePPO.
_EQUIP = tac.TACTICAL_EQUIP_BASE
_PLACE = _EQUIP + tac.TACTICAL_NUM_EQUIP * tac.TACTICAL_NUM_PLACE_UNITS
_RETREAT = _PLACE + tac.TACTICAL_NUM_PLACE_UNITS * tac.TACTICAL_NUM_TILES * tac.TACTICAL_NUM_DIRS
NUM_ACTIONS = _RETREAT + tac.TACTICAL_NUM_PRIMARY - tac.TACTICAL_RETREAT_BASE


def decode_action(action: int) -> tuple[int, int, int]:
    """Translate a public Discrete action to (primary, target, facing)."""
    action = operator.index(action)
    if not 0 <= action < NUM_ACTIONS:
        raise ValueError(f"Out of range action {action}")
    if action < _EQUIP:
        return action, 0, 0
    if action < _PLACE:
        item, unit = divmod(action - _EQUIP, tac.TACTICAL_NUM_PLACE_UNITS)
        return tac.TACTICAL_EQUIP_BASE + item, unit, 0
    if action < _RETREAT:
        pair, direction = divmod(action - _PLACE, tac.TACTICAL_NUM_DIRS)
        unit, tile = divmod(pair, tac.TACTICAL_NUM_TILES)
        return tac.TACTICAL_PLACE_BASE + unit, tile, direction
    return tac.TACTICAL_RETREAT_BASE + action - _RETREAT, 0, 0


def encode_action(primary: int, target: int = 0, facing: int = 0) -> int:
    """Inverse of decode_action. Reject aliased or out-of-range parameters."""
    p, t, d = map(operator.index, (primary, target, facing))
    if tac.is_equip_primary(p):
        action = _EQUIP + (p - tac.TACTICAL_EQUIP_BASE) * tac.TACTICAL_NUM_PLACE_UNITS + t
    elif tac.is_place_primary(p):
        pair = (p - tac.TACTICAL_PLACE_BASE) * tac.TACTICAL_NUM_TILES + t
        action = _PLACE + pair * tac.TACTICAL_NUM_DIRS + d
    else:
        action = p if p < _EQUIP else _RETREAT + p - tac.TACTICAL_RETREAT_BASE
    if decode_action(action) != (p, t, d):
        raise ValueError(f"Invalid tactical action {(p, t, d)}")
    return action


def _action_mask(obs: Observation) -> NDArray[np.int8]:
    primary = obs["primary_mask"]
    mask = np.empty(NUM_ACTIONS, dtype=np.int8)
    mask[:_EQUIP] = primary[:_EQUIP]
    # Check both masks even though current encoders clear invalid child rows.
    items = mask[_EQUIP:_PLACE].reshape(tac.TACTICAL_NUM_EQUIP, -1)
    items[:] = obs["equip_target_mask"] * primary[_EQUIP : tac.TACTICAL_PLACE_BASE, None]
    tiles = mask[_PLACE:_RETREAT].reshape(tac.TACTICAL_NUM_PLACE_UNITS, -1, tac.TACTICAL_NUM_DIRS)
    tiles[:] = (
        obs["place_tile_mask"] * primary[tac.TACTICAL_PLACE_BASE : tac.TACTICAL_RETREAT_BASE, None]
    )[:, :, None]
    mask[_RETREAT:] = primary[tac.TACTICAL_RETREAT_BASE :]
    return mask


def _observation_space() -> spaces.Dict:
    entries: dict[str, gym.Space[Any]] = {}
    for name in tac.TACTICAL_DTYPE.names or ():
        field = tac.TACTICAL_DTYPE[name]
        if field.base == np.int8:
            entries[name] = spaces.MultiBinary(field.shape)
        elif field.base == np.int32:
            ids = np.iinfo(np.int32)
            entries[name] = spaces.Box(ids.min, ids.max, field.shape, np.int32)
        else:
            bound = float(np.finfo(np.float32).max)
            entries[name] = spaces.Box(-bound, bound, field.shape, np.float32)
    entries["active_seat"] = spaces.Box(0, 3, (1,), np.int8)
    for name in ("prep_total_s", "prep_remaining_s"):
        entries[name] = spaces.Box(0, float(np.finfo(np.float32).max), (1,), np.float32)
    entries["action_mask"] = spaces.MultiBinary(NUM_ACTIONS)
    return spaces.Dict(entries)


def ai_mode(scenario: Scenario = "alliance") -> ModeConfig:
    """Pinned, player-visible rules. The alliance settings match the evaluation gate."""
    if scenario not in ("solo", "alliance"):
        raise ValueError("Choose solo or alliance")
    solo = scenario == "solo"
    return ModeConfig(
        match_format=MatchFormat.SOLO_STANDARD if solo else MatchFormat.ALLIANCE,
        mode_id="mode_single_20" if solo else None,
        num_seats=1 if solo else 4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.VISIBLE,
        game_version="act3autochess@V3_1_1",
        tick_rate=TickRateConfig(boss_fps=30),
    )


class StrongholdEnv(gym.Env[dict[str, Any], np.int64]):
    """One complete game. Multiple controlled seats take turns under one policy.

    Feed only the observation to the policy. Info contains evaluation metadata.
    The reward belongs to the acting seat. The next observation is for the
    active seat. Team victory is read from the final info, never from reward.
    """

    def __init__(
        self,
        scenario: Scenario = "alliance",
        *,
        controlled_seats: Sequence[int] = (0,),
        runtime: ExactRuntime = "fast",
        field_threads: int | None = None,
        protocol_root: Path | None = None,
        command_actions: bool = True,
    ) -> None:
        super().__init__()
        self.mode = ai_mode(scenario)
        seats = tuple(operator.index(seat) for seat in controlled_seats)
        if (
            not seats
            or len(seats) != len(set(seats))
            or not all(0 <= seat < self.mode.num_seats for seat in seats)
        ):
            raise ValueError("Specify distinct controlled seats belonging to the selected scenario")
        if runtime not in ("fast", "reference"):
            raise ValueError("Choose fast or reference")
        if field_threads is None:
            field_threads = 2 if scenario == "alliance" and runtime == "fast" else 0
        if type(field_threads) is not int or field_threads not in (0, 2, 4):
            raise ValueError("field_threads must be 0, 2 or 4")
        if runtime == "reference" and field_threads:
            raise ValueError("Reference must run without acceleration")
        if scenario == "solo" and field_threads:
            raise ValueError("Solo games have no parallel fields")
        self.controlled_seats = seats
        self.field_threads = field_threads
        self.command_actions = command_actions
        self._game = StrongholdTacticalEnv(
            self.mode,
            controlled_seats=seats,
            runtime=runtime,
            protocol_root=protocol_root,
            parallel_fields=field_threads,
            wait_full_match=True,
            command_actions=command_actions,
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = _observation_space()
        self._mask: NDArray[np.int8] | None = None
        self._seat = 0
        self._frame = np.empty(0, dtype=np.uint8)
        self._round = 0

    @property
    def runtime_info(self) -> dict[str, Any]:
        """Runtime identity and settings, separate from policy observations."""
        return {
            **self._game.runtime_info,
            "controlled_seats": self.controlled_seats,
            "field_threads": self.field_threads,
            "command_actions": self.command_actions,
            "mode": self.mode.model_dump(mode="json"),
        }

    def _observe(self, terminal: bool = False) -> Observation:
        # Keep the current frame private. Even rejected actions must return
        # independent arrays if an agent retains or edits an earlier observation.
        obs = tac.unpack_tactical_observation(self._frame.copy())
        obs["active_seat"] = np.array([self._seat], dtype=np.int8)
        # The same clock is visible to policies consuming the packed training frame.
        for col, name in enumerate(("prep_total_s", "prep_remaining_s"), start=62):
            seconds = round(float(obs["global_vec"][col]) * 100, 3)
            obs[name] = np.array([seconds], dtype=np.float32)
        if terminal:
            # The internal bridge puts a dummy Ready in the last observation.
            # A terminal Gymnasium state has no available action.
            for key in ("primary_mask", "place_tile_mask", "equip_target_mask"):
                obs[key] = np.zeros_like(obs[key])
        mask = _action_mask(obs)
        if not terminal and not mask.any():
            raise RuntimeError("The referee returned a decision without an available action")
        obs["action_mask"] = mask
        self._mask = None if terminal else mask.copy()
        return obs

    def action_masks(self) -> NDArray[np.bool_]:
        """Valid actions for libraries using a separate boolean action mask."""
        if self._mask is None:
            raise gym.error.ResetNeeded("Call reset before requesting the action mask")
        return self._mask.astype(np.bool_)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        if options:
            raise ValueError("Use constructor arguments to configure the game")
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(1, 2**32))
        if not 0 <= seed < 2**32:
            raise ValueError("Match seeds must be unsigned 32-bit integers")
        self._mask = None
        self._frame, self._seat, info = self._game.reset(seed)
        self._round = info["round"]
        return self._observe(), {**info, "active_seat": self._seat}

    def step(self, action: int | np.int64) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._mask is None:
            raise gym.error.ResetNeeded("Call reset before stepping the environment")
        choice = operator.index(action)
        triple = decode_action(choice)
        if not self._mask[choice]:
            # An unmasked library may sample any action in Discrete. Never
            # substitute another action or advance the preparation clock.
            obs = self._observe()
            return (
                obs,
                0.0,
                False,
                False,
                {
                    "exec_ok": False,
                    "exec_error": "MASKED_ACTION",
                    "prep_total_s": round(float(obs["prep_total_s"][0]), 3),
                    "prep_remaining_s": round(float(obs["prep_remaining_s"][0]), 3),
                    "prep_action_s": 0.0,
                    "prep_timed_out": False,
                    "acting_seat": self._seat,
                    "active_seat": self._seat,
                    "round": self._round,
                },
            )
        self._mask = None
        self._frame, self._seat, reward, done, info = self._game.step(*triple)
        self._round = info["round"]
        if done and (
            not info.get("has_full_summary")
            or not info.get("exact_engine")
            or info.get("surrogate_battles") != 0
            or any(info.get(k) for k in ("sim_errors", "match_errors", "handler_errors"))
        ):
            raise RuntimeError(f"Incomplete or invalid referee result: {info!r}")
        return self._observe(done), reward, done, False, {**info, "active_seat": self._seat}

    def close(self) -> None:
        self._mask = None
        self._game.close()
