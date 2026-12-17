"""Pluggable simulation backend protocol and Node.js IPC worker bridge."""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Protocol

from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig
from ash_core.schema import ActionKind, GamePhase, StrongholdAction, StrongholdState
from ash_sim.referees import installed_protocol, solo_twenty


class SimBackend(Protocol):
    """Abstract headless backend decoupling RL loops from JS/Rust/Python sim internals."""

    def reset(
        self,
        *,
        seed: int,
        mode: ModeConfig,
    ) -> tuple[StrongholdState, dict[ActionKind, bool]]:
        """Reset simulation episode with deterministic RNG seed."""

    def step(
        self,
        action: StrongholdAction,
    ) -> tuple[StrongholdState, float, bool, dict[ActionKind, bool], dict[str, Any]]:
        """Advance simulation by one discrete decision step."""

    def close(self) -> None:
        """Release worker resources."""


class NodeIpcBackend:
    """JSON-line stdin/stdout IPC bridge to a headless Node.js deterministic sim worker.

    Designed to host the UI-stripped deterministic core (e.g., ``Stronghold-Protocol``
    ``server/sim/``) with ~0.5 GB RAM per worker process.
    """

    def __init__(
        self,
        worker_script: Path | None = None,
        node_binary: str = "node",
        game_version: str = DEFAULT_GAME_VERSION,
    ) -> None:
        self._worker_script = worker_script or default_rl_bridge_script()
        self._solo_twenty = False
        self._node_binary = node_binary
        self._game_version = game_version
        self._proc: subprocess.Popen[bytes] | None = None

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self._worker_script.exists():
            msg = f"Node simulation worker script not found: {self._worker_script}"
            raise FileNotFoundError(msg)
        env = os.environ.copy()
        env["ASH_GAME_VERSION"] = self._game_version
        command = [self._node_binary]
        if self._worker_script == default_rl_bridge_script():
            env["ASH_PROTOCOL_ROOT"] = str(installed_protocol(self._solo_twenty))
            loader = self._worker_script.with_name("solo_rules.mjs")
            command.append("--import=" + loader.resolve().as_uri())
        self._proc = subprocess.Popen(
            [*command, str(self._worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=65536,
            env=env,
        )
        return self._proc

    @staticmethod
    def _read_exact(stream: io.BufferedReader, n_bytes: int) -> bytearray:
        buf = bytearray(n_bytes)
        view = memoryview(buf)
        got = 0
        while got < n_bytes:
            chunk = stream.read(n_bytes - got)
            if not chunk:
                msg = f"Unexpected EOF reading binary IPC payload ({got}/{n_bytes} bytes)."
                raise RuntimeError(msg)
            end = got + len(chunk)
            view[got:end] = chunk
            got = end
        return buf

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Upstream binds kits and sim data at import time, once per Node process.
        game_version = payload.get("mode", {}).get("game_version", self._game_version)
        solo = solo_twenty(payload["mode"]) if "mode" in payload else self._solo_twenty
        if game_version != self._game_version or solo != self._solo_twenty:
            self.close()
            self._game_version = game_version
            self._solo_twenty = solo
        proc = self._ensure_started()
        assert proc.stdin is not None
        assert proc.stdout is not None
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        proc.stdin.write(encoded)
        proc.stdin.flush()
        raw_line = proc.stdout.readline()
        if not raw_line:
            stderr_text = (
                proc.stderr.read().decode("utf-8", errors="replace")
                if proc.stderr is not None
                else ""
            )
            msg = f"Node simulation worker terminated unexpectedly. stderr={stderr_text.strip()}"
            raise RuntimeError(msg)
        response: dict[str, Any] = json.loads(raw_line)
        if "error" in response:
            msg = f"Node worker error: {response['error']}"
            raise RuntimeError(msg)
        bin_bytes = response.get("bin_obs_bytes")
        if bin_bytes is not None:
            response["obs_bin"] = self._read_exact(proc.stdout, int(bin_bytes))  # type: ignore[arg-type]
        return response

    def rpc_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Public raw JSON-line RPC call for rich-tensor and multi-seat environments."""
        return self._rpc(payload)

    def reset(
        self,
        *,
        seed: int,
        mode: ModeConfig,
    ) -> tuple[StrongholdState, dict[ActionKind, bool]]:
        resp = self._rpc(
            {
                "cmd": "reset",
                "seed": seed,
                "mode": mode.model_dump(),
                "loadout": mode.resolved_loadout(),
                "diy": mode.resolved_diy(),
            }
        )
        state = StrongholdState.model_validate(resp["state"])
        mask = {ActionKind(k): bool(v) for k, v in resp["action_mask"].items()}
        return state, mask

    def step(
        self,
        action: StrongholdAction,
    ) -> tuple[StrongholdState, float, bool, dict[ActionKind, bool], dict[str, Any]]:
        resp = self._rpc({"cmd": "step", "action": action.model_dump()})
        state = StrongholdState.model_validate(resp["state"])
        mask = {ActionKind(k): bool(v) for k, v in resp["action_mask"].items()}
        info: dict[str, Any] = resp.get("info", {})
        return state, float(resp["reward"]), bool(resp["terminated"]), mask, info

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(b'{"cmd":"close"}\n')
                    self._proc.stdin.flush()
            except OSError:
                pass
            self._proc.terminate()
            self._proc.wait(timeout=5)
        self._proc = None


def default_rl_bridge_script() -> Path:
    """Return the bundled Node.js headless RL bridge script path."""
    return Path(__file__).resolve().parent / "node_worker" / "rl_bridge.mjs"


class InMemoryMockBackend:
    """Fast deterministic stub backend used in M0 unit & invariant tests."""

    def __init__(self) -> None:
        self._mode = ModeConfig()
        self._state = StrongholdState(round_index=1, gold=10, hp=20, team_hp_total=80)

    def _mask_for(self, state: StrongholdState) -> dict[ActionKind, bool]:
        return {
            ActionKind.NOOP: True,
            ActionKind.REFRESH_SHOP: state.gold >= 2 and state.phase == GamePhase.PREP,
            ActionKind.UPGRADE_SHOP: state.gold >= state.upgrade_cost
            and state.shop_level < 6
            and state.phase == GamePhase.PREP,
            ActionKind.START_BATTLE: state.phase == GamePhase.PREP,
        }

    def reset(
        self,
        *,
        seed: int,
        mode: ModeConfig,
    ) -> tuple[StrongholdState, dict[ActionKind, bool]]:
        _ = seed
        self._mode = mode
        self._state = StrongholdState(
            round_index=1,
            regulation_level=mode.regulation_level,
            is_ultimate=mode.difficulty.value == "ultimate",
            is_alliance=mode.match_format.value == "alliance",
            phase=GamePhase.PREP,
            is_boss_round=False,
            gold=10,
            shop_level=1,
            upgrade_cost=4,
            hp=20,
            team_hp_total=20 * mode.num_seats,
            remaining_seconds=mode.prep_seconds,
        )
        return self._state, self._mask_for(self._state)

    def step(
        self,
        action: StrongholdAction,
    ) -> tuple[StrongholdState, float, bool, dict[ActionKind, bool], dict[str, Any]]:
        s = self._state
        reward = 0.0
        terminated = False

        if action.kind == ActionKind.REFRESH_SHOP and s.gold >= 2:
            s = s.model_copy(update={"gold": s.gold - 2})
        elif (
            action.kind == ActionKind.UPGRADE_SHOP and s.gold >= s.upgrade_cost and s.shop_level < 6
        ):
            s = s.model_copy(
                update={
                    "gold": s.gold - s.upgrade_cost,
                    "shop_level": s.shop_level + 1,
                    "upgrade_cost": s.upgrade_cost + 4,
                }
            )
        elif action.kind == ActionKind.START_BATTLE:
            next_round = s.round_index + 1
            terminated = next_round > self._mode.total_rounds
            reward = 1.0 if terminated else 0.1
            s = s.model_copy(
                update={
                    "round_index": min(next_round, self._mode.total_rounds),
                    "is_boss_round": next_round in (7, self._mode.total_rounds),
                    "gold": s.gold + 6,
                    "phase": GamePhase.MATCH_END if terminated else GamePhase.PREP,
                }
            )

        self._state = s
        return (
            s,
            reward,
            terminated,
            self._mask_for(s),
            {"enemy_speed": self._mode.enemy_speed_multiplier(s.round_index)},
        )

    def close(self) -> None:
        return None
