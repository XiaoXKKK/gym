"""v4 End-to-End Tactical Environment, Coalesced GPU Surrogate Server & Dyna Audit Pool.

Drives ``tactical_bridge.mjs`` workers with zero ``bot.js`` assistance at combat start,
coalesces ``need_surrogate`` requests across 32-64 Node workers into batched GPU BF16
``BattleSurrogateNet`` inference (0-tick settlement on 80% normal rounds), and collects
real ``Battle.js`` audit samples (20% normal rounds + 100% Boss rounds) for online Dyna
fine-tuning to prevent reward hacking.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig, TeammateVisibility
from ash_core.surrogate_schema import (
    SURROGATE_BIN_BYTES,
    SURROGATE_META_DIM,
    SURROGATE_TARGET_DIM,
)
from ash_core.tactical_schema import TACTICAL_BIN_BYTES
from ash_sim.native_opening import (
    NativeFrames,
    NativeOpeningBackend,
    OpeningFieldPool,
    PreparationPool,
)
from ash_sim.referees import installed_protocol, solo_twenty


def tactical_mode(mode: ModeConfig) -> ModeConfig:
    if "teammate_visibility" in mode.model_fields_set:
        return mode
    return mode.model_copy(update={"teammate_visibility": TeammateVisibility.VISIBLE})


class SurrogatePredictor(Protocol):
    """Headless structural interface for Dyna Battle Surrogate predictors."""

    def predict(self, raw_batch: NDArray[np.uint8]) -> list[dict[str, float]]: ...


class TacticalWorkerDisconnectedError(RuntimeError):
    """The exact state of the current match was lost in transport."""


class TacticalBackend(Protocol):
    def rpc_raw(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


ExactRuntime = Literal["fast", "reference"]


class TacticalNodeBackend:
    """Dedicated Node.js IPC client for ``tactical_bridge.mjs`` (v4 zero-crutch)."""

    def __init__(
        self,
        *,
        node_bin: str | None = None,
        game_version: str = DEFAULT_GAME_VERSION,
        match_library: Path | None = None,
        command_actions: bool = False,
        omit_renderer: bool = False,
        parallel_fields: int = 0,
        runtime: ExactRuntime | None = None,
        protocol_root: Path | None = None,
        arena_events: Path | None = None,
    ) -> None:
        self._node_bin = node_bin or shutil.which("node") or "node"
        self._game_version = game_version
        self._solo_twenty = False
        self._match_library = match_library
        self._command_actions = command_actions
        if runtime not in (None, "fast", "reference"):
            raise ValueError("Expected fast or reference runtime")
        if runtime is None and protocol_root is not None:
            raise ValueError("protocol_root requires a verified runtime")
        if runtime is not None and (match_library or game_version != DEFAULT_GAME_VERSION):
            raise ValueError("A verified runtime requires the supported exact Node engine")
        if runtime == "reference" and (omit_renderer or parallel_fields):
            raise ValueError("Reference must run without acceleration")
        self._runtime = runtime
        self._protocol_root = protocol_root
        if arena_events is not None and (runtime is None or command_actions):
            raise ValueError("S01 requires a verified four-seat runtime without command macros")
        self._arena_events = arena_events
        self.work_report: Path | None = None
        self.runtime_info: dict[str, Any] = {}
        if parallel_fields is True:
            parallel_fields = 2
        if parallel_fields not in (0, 2, 4):
            raise ValueError("Expected 0, 2 or 4 parallel field threads")
        if parallel_fields and match_library is not None:
            raise ValueError("Parallel fields require a pure Node worker")
        self._omit_renderer = omit_renderer or bool(parallel_fields)
        self._parallel_fields = parallel_fields
        self._script = Path(__file__).resolve().parent / "node_worker" / "tactical_bridge.mjs"
        self._proc: subprocess.Popen[bytes] | None = None

    def _ensure_started(self, *, continuing_match: bool = False) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if continuing_match:
            raise TacticalWorkerDisconnectedError("Tactical worker exited during a match")
        env = os.environ.copy()
        env["ASH_GAME_VERSION"] = self._game_version
        command = [self._node_bin]
        if self._runtime is not None:
            root = installed_protocol(self._solo_twenty, self._protocol_root)
            env.pop("ASH_EXPECTED_PIN", None)
            env.pop("ASH_MATCH_LIBRARY", None)
            env.pop("NODE_OPTIONS", None)
            env.pop("OPEN32_EVENTS", None)
            if self._arena_events is not None:
                env["OPEN32_EVENTS"] = str(self._arena_events.resolve())
                env["ASH_EXPECTED_PIN"] = "f25db976"
            env.pop("ASH_WORK_REPORT", None)
            if self.work_report is not None:
                env["ASH_WORK_REPORT"] = str(self.work_report.resolve())
            env["ASH_AI_RUNTIME"] = self._runtime
            env["ASH_PROTOCOL_ROOT"] = str(root.resolve())
            env["ASH_EXACT_FIELD_THREADS"] = str(self._parallel_fields)
        else:
            env["ASH_PROTOCOL_ROOT"] = str(installed_protocol(self._solo_twenty))
            command.append("--import=" + self._script.with_name("solo_rules.mjs").as_uri())
        if self._command_actions:
            command += ["--import", self._script.with_name("command_loader.mjs").as_uri()]
        if self._match_library is not None:
            if self._game_version != DEFAULT_GAME_VERSION:
                raise ValueError("Native match requires the frozen default game version")
            env["ASH_MATCH_LIBRARY"] = str(self._match_library.resolve(strict=True))
            command += ["--import", self._script.with_name("native_match.mjs").as_uri()]
        if self._runtime is not None:
            command.append("--import=" + self._script.with_name("ai_runtime.mjs").as_uri())
        elif self._parallel_fields:
            # The independent normal-field worker also inherits this environment.
            env.pop("ASH_MATCH_LIBRARY", None)
            env["ASH_EXACT_FIELD_THREADS"] = str(self._parallel_fields)
            command += ["--import", self._script.with_name("parallel_exact.mjs").as_uri()]
        elif self._omit_renderer:
            command += ["--import", self._script.with_name("headless_exact.mjs").as_uri()]
        command.append(str(self._script))
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=65536,
            env=env,
        )
        if self._runtime is not None:
            try:
                self.runtime_info = self._read_header(self._proc)
                if self.runtime_info.get("profile") != self._runtime:
                    raise TacticalWorkerDisconnectedError("Invalid simulator handshake")
            except Exception:
                self.close()
                raise
        return self._proc

    @staticmethod
    def _read_exact(stream: io.BufferedReader, n_bytes: int) -> bytearray:
        buf = bytearray(n_bytes)
        view = memoryview(buf)
        got = 0
        while got < n_bytes:
            chunk = stream.read(n_bytes - got)
            if not chunk:
                msg = f"Unexpected EOF reading tactical binary IPC ({got}/{n_bytes} bytes)."
                raise TacticalWorkerDisconnectedError(msg)
            end = got + len(chunk)
            view[got:end] = chunk
            got = end
        return buf

    @staticmethod
    def _read_header(proc: subprocess.Popen[bytes]) -> dict[str, Any]:
        assert proc.stdout is not None
        raw_line = proc.stdout.readline()
        if not raw_line:
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise TacticalWorkerDisconnectedError(
                f"Tactical Node worker exited unexpectedly. stderr={stderr.strip()}"
            )
        resp: dict[str, Any] = json.loads(raw_line)
        if "error" in resp:
            raise RuntimeError(f"Tactical Node worker error: {resp['error']}")
        return resp

    def rpc_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Upstream binds kits and sim data at import time, once per Node process.
        game_version = payload.get("mode", {}).get("game_version", self._game_version)
        if self._runtime is not None and (
            game_version != DEFAULT_GAME_VERSION
            or (payload.get("cmd") == "reset" and not payload.get("exact_engine"))
        ):
            raise ValueError("Verified runtimes require a supported exact match")
        solo = solo_twenty(payload["mode"]) if "mode" in payload else self._solo_twenty
        if game_version != self._game_version or solo != self._solo_twenty:
            self.close()
            self._game_version = game_version
            self._solo_twenty = solo
        proc = self._ensure_started(continuing_match=payload.get("cmd") == "step")
        assert proc.stdin is not None
        assert proc.stdout is not None
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        proc.stdin.write(encoded)
        proc.stdin.flush()
        resp = self._read_header(proc)
        bin_bytes = resp.get("bin_obs_bytes")
        if bin_bytes is not None and int(bin_bytes) > 0:
            resp["obs_bin"] = self._read_exact(proc.stdout, int(bin_bytes))  # type: ignore[arg-type]
        return resp

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            with contextlib.suppress(Exception):
                assert self._proc.stdin is not None
                self._proc.stdin.write(b'{"cmd":"close"}\n')
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=3.0)
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                # On Windows, closing buffered stdin can retry a failed flush
                # after the child has exited. Preserve the original worker error.
                with contextlib.suppress(OSError):
                    pipe.close()
        self._proc = None


class OnlineAuditBuffer:
    """Thread-safe ring buffer of real ``Battle.js`` audit samples for online Dyna fine-tuning."""

    def __init__(self, max_samples: int = 32_768) -> None:
        self._lock = threading.Lock()
        self._obs: deque[NDArray[np.uint8]] = deque(maxlen=max_samples)
        self._tgt: deque[NDArray[np.float32]] = deque(maxlen=max_samples)
        self._meta: deque[NDArray[np.int32]] = deque(maxlen=max_samples)
        self.total_added = 0

    def add_batch(
        self,
        obs_bin: NDArray[np.uint8],
        targets: NDArray[np.float32],
        meta: NDArray[np.int32],
    ) -> None:
        n = int(obs_bin.shape[0])
        if n <= 0:
            return
        with self._lock:
            for i in range(n):
                self._obs.append(obs_bin[i].copy())
                self._tgt.append(targets[i].copy())
                self._meta.append(meta[i].copy())
            self.total_added += n

    def __len__(self) -> int:
        with self._lock:
            return len(self._obs)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.int32]] | None:
        with self._lock:
            n = len(self._obs)
            if n < batch_size:
                return None
            idx = rng.choice(n, size=batch_size, replace=False)
            obs = np.stack([self._obs[int(i)] for i in idx], axis=0)
            tgt = np.stack([self._tgt[int(i)] for i in idx], axis=0)
            meta = np.stack([self._meta[int(i)] for i in idx], axis=0)
            return obs, tgt, meta


def _split_obs_and_audit(
    resp: dict[str, Any],
    audit_buffer: OnlineAuditBuffer | None,
) -> NDArray[np.uint8]:
    """Separate main 20,303-byte tactical obs from optional trailing real-battle audit samples."""
    raw = np.frombuffer(resp["obs_bin"], dtype=np.uint8)
    obs_bytes = int(resp.get("obs_bytes", TACTICAL_BIN_BYTES))
    obs_u8 = np.array(raw[:obs_bytes], dtype=np.uint8, copy=True)
    audit_cnt = int(resp.get("audit_count", 0))
    if audit_cnt > 0 and audit_buffer is not None:
        expected = audit_cnt * SURROGATE_BIN_BYTES
        audit_raw = np.array(raw[obs_bytes : obs_bytes + expected], dtype=np.uint8, copy=True)
        if audit_raw.size == expected:
            audit_obs = audit_raw.reshape(audit_cnt, SURROGATE_BIN_BYTES)
            audit_tgt = np.asarray(resp["audit_targets"], dtype=np.float32).reshape(
                audit_cnt, SURROGATE_TARGET_DIM
            )
            audit_meta = np.asarray(resp["audit_meta"], dtype=np.int32).reshape(
                audit_cnt, SURROGATE_META_DIM
            )
            audit_buffer.add_batch(audit_obs, audit_tgt, audit_meta)
    return obs_u8


def _resolve_surrogate_pauses(
    backend: TacticalBackend,
    resp: dict[str, Any],
    surrogate_server: SurrogatePredictor | None,
) -> dict[str, Any]:
    """Handle any ``need_surrogate`` pauses transparently until a decision or terminal state."""
    while resp.get("status") == "need_surrogate":
        if surrogate_server is None:
            msg = "Node worker requested surrogate eval, but surrogate_server is None."
            raise RuntimeError(msg)
        cnt = int(resp["count"])
        raw = np.frombuffer(resp["obs_bin"], dtype=np.uint8).reshape(cnt, SURROGATE_BIN_BYTES)
        preds = surrogate_server.predict(raw)
        resp = backend.rpc_raw({"cmd": "surrogate_results", "results": preds})
    return resp


class StrongholdTacticalEnv:
    """Single-worker v4 Tactical Env (supports 1-seat or 4-seat eval & Dyna surrogate)."""

    def __init__(
        self,
        mode: ModeConfig | None = None,
        *,
        controlled_seats: Sequence[int] = (0,),
        surrogate_server: SurrogatePredictor | None = None,
        surrogate_prob: float = 0.0,
        collect_audit: bool = False,
        audit_buffer: OnlineAuditBuffer | None = None,
        bot_rehearsal: int = 0,
        band_explore_prob: float = 0.0,
        band_explore_k: int = 6,
        wait_full_match: bool = False,
        start_round: int | None = None,
        endgame_sandbox: bool = False,
        exact_engine: bool = False,
        training_worker: bool = False,
        omit_renderer: bool = False,
        parallel_fields: int = 0,
        match_library: Path | None = None,
        command_actions: bool = False,
        native_opening: bool = False,
        native_field_pool: OpeningFieldPool | None = None,
        runtime: ExactRuntime | None = None,
        protocol_root: Path | None = None,
        arena_events: Path | None = None,
    ) -> None:
        if runtime is not None:
            exact_engine = True
            if native_opening:
                raise ValueError("Verified runtime requires the exact Node engine")
        elif protocol_root is not None:
            raise ValueError("protocol_root requires a verified runtime")
        if native_field_pool is not None and not native_opening:
            raise ValueError("native_field_pool requires native_opening=True")
        self._mode = tactical_mode(mode or ModeConfig())
        if (omit_renderer or parallel_fields) and (
            not exact_engine or native_opening or self._mode.game_version != DEFAULT_GAME_VERSION
        ):
            raise ValueError("Omitting rendering requires the frozen exact Node backend")
        self._seats = tuple(controlled_seats)
        if arena_events is not None and (
            runtime is None or self._seats != (0, 1, 2, 3) or not wait_full_match
        ):
            raise ValueError("S01 requires four controlled seats and complete matches")
        self._surrogate_server = surrogate_server
        self._surrogate_prob = surrogate_prob if surrogate_server is not None else 0.0
        self._collect_audit = bool(collect_audit or audit_buffer is not None)
        self._audit_buffer = audit_buffer
        self._bot_rehearsal = bot_rehearsal
        self._band_explore_prob = band_explore_prob
        self._band_explore_k = band_explore_k
        self._training_worker = training_worker
        if command_actions and self._mode.game_version != DEFAULT_GAME_VERSION:
            raise ValueError("Command action profile requires the frozen default version")
        self._exact_engine = exact_engine
        if exact_engine and (self._surrogate_prob or self._collect_audit):
            raise ValueError("Exact evaluation requires native battle settlement.")
        self._wait_full_match = wait_full_match
        self._start_round = max(
            1, start_round if start_round is not None else (11 if endgame_sandbox else 1)
        )
        self._backend: TacticalBackend
        if native_opening:
            if match_library is not None or command_actions:
                raise ValueError("native opening accepts the standard tactical action encoding")
            self._backend = NativeOpeningBackend(native_field_pool)
        else:
            self._backend = TacticalNodeBackend(
                game_version=self._mode.game_version,
                match_library=match_library,
                command_actions=command_actions,
                omit_renderer=omit_renderer,
                parallel_fields=parallel_fields,
                runtime=runtime,
                protocol_root=protocol_root,
                arena_events=arena_events,
            )

    @property
    def runtime_info(self) -> dict[str, Any]:
        """Verified protocol and runtime details, available after first reset."""
        if isinstance(self._backend, TacticalNodeBackend):
            return dict(self._backend.runtime_info)
        return {}

    def reset(self, seed: int = 0) -> tuple[NDArray[np.uint8], int, dict[str, Any]]:
        mode_dict = self._mode.model_dump()
        mode_dict["band_explore_prob"] = self._band_explore_prob
        mode_dict["band_explore_k"] = self._band_explore_k
        resp = self._backend.rpc_raw(
            {
                "cmd": "reset",
                "seed": int(seed),
                "mode": mode_dict,
                "loadout": self._mode.resolved_loadout(),
                "diy": self._mode.resolved_diy(),
                "controlled_seats": list(self._seats),
                "surrogate_prob": self._surrogate_prob,
                "collect_audit": self._collect_audit,
                "bot_rehearsal": self._bot_rehearsal,
                "exact_engine": self._exact_engine,
                "training_worker": self._training_worker,
                "wait_full_match": self._wait_full_match,
                "start_round": self._start_round,
            }
        )
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        return obs, int(resp.get("active_seat", 0)), dict(resp.get("info", {}))

    def step(
        self,
        primary: int,
        arg_slot: int = 0,
        arg_dir: int = 0,
    ) -> tuple[NDArray[np.uint8], int, float, bool, dict[str, Any]]:
        resp = self._backend.rpc_raw(
            {
                "cmd": "step",
                "primary": int(primary),
                "arg_slot": int(arg_slot),
                "arg_dir": int(arg_dir),
            }
        )
        resp = _resolve_surrogate_pauses(self._backend, resp, self._surrogate_server)
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        return (
            obs,
            int(resp.get("active_seat", 0)),
            float(resp["reward"]),
            bool(resp["terminated"]),
            dict(resp.get("info", {})),
        )

    def decision_state(self) -> dict[str, Any]:
        """Read the exact match digest and scoring views at a decision boundary."""
        return self._backend.rpc_raw({"cmd": "decision_state"})

    def save_state(self) -> bytes:
        """Save the native match and the state needed for its next Gym decision."""
        if not isinstance(self._backend, NativeOpeningBackend):
            raise NotImplementedError("tactical checkpoints require a native backend")
        return self._backend.save_state()

    def restore_state(self, snapshot: bytes) -> None:
        if not isinstance(self._backend, NativeOpeningBackend):
            raise NotImplementedError("tactical checkpoints require a native backend")
        self._backend.restore_state(snapshot)

    def close(self) -> None:
        self._backend.close()


@dataclass(frozen=True)
class TacticalMatchSpec:
    """Episode configuration returned by ``spec_factory`` for each async tactical worker."""

    mode_label: str
    mode: ModeConfig
    controlled_seats: tuple[int, ...]
    surrogate_prob: float
    bot_rehearsal: int
    band_explore_prob: float
    start_round: int = 1


@dataclass(frozen=True)
class TacticalStepResult:
    """Async turn completion returned by one v4 tactical Node worker."""

    env_idx: int
    acting_seat: int
    next_seat: int
    next_obs_u8: NDArray[np.uint8]
    reward: float
    coop_reward: float
    comp_reward: float
    terminated: bool
    info: dict[str, Any]
    prev_spec: TacticalMatchSpec
    next_spec: TacticalMatchSpec


class TacticalBatchError(RuntimeError):
    """Failed steps by environment. Collect successful steps with recv_ready before resubmitting."""

    def __init__(self, failures: dict[int, Exception]) -> None:
        self.failures = failures
        details = "; ".join(f"env {idx}: {error}" for idx, error in failures.items())
        super().__init__(f"Tactical step failed: {details}")


class AsyncTacticalVecEnv:
    """Async tactical environment pool with one independent backend per match."""

    def __init__(
        self,
        num_envs: int,
        spec_factory: Callable[[int, int], TacticalMatchSpec],
        *,
        game_version: str = DEFAULT_GAME_VERSION,
        base_seed: int = 1,
        surrogate_server: SurrogatePredictor | None = None,
        audit_buffer: OnlineAuditBuffer | None = None,
        coalesce_timeout_s: float = 0.001,
        native_opening: bool = False,
        native_field_pool: OpeningFieldPool | None = None,
        native_prep_pool: PreparationPool | None = None,
    ) -> None:
        if native_field_pool is not None and not native_opening:
            raise ValueError("native_field_pool requires native_opening=True")
        if native_prep_pool is not None and not native_opening:
            raise ValueError("native_prep_pool requires native_opening=True")
        if native_prep_pool is not None and not hasattr(native_prep_pool, "step_preparations"):
            raise ImportError("Rebuild the extension with python scripts/v7/install_native.py")
        self._prep_pool = native_prep_pool
        self.num_envs = max(1, num_envs)
        self._spec_factory = spec_factory
        self._base_seed = base_seed
        self._episode_counter = 0
        self._surrogate_server = surrogate_server
        self._audit_buffer = audit_buffer
        self._coalesce_timeout_s = max(0.0, float(coalesce_timeout_s))
        self._backends: list[TacticalBackend]
        if native_opening:
            self._backends = [NativeOpeningBackend(native_field_pool) for _ in range(self.num_envs)]
        else:
            self._backends = [
                TacticalNodeBackend(game_version=game_version) for _ in range(self.num_envs)
            ]
        self._specs: list[TacticalMatchSpec | None] = [None for _ in range(self.num_envs)]
        self._active_seat: list[int] = [0 for _ in range(self.num_envs)]
        self._pool = ThreadPoolExecutor(max_workers=self.num_envs)
        self._pending: dict[Future[TacticalStepResult], int] = {}

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def has_native_prep_pool(self) -> bool:
        return self._prep_pool is not None

    def _next_seed(self) -> int:
        s = self._base_seed + self._episode_counter
        self._episode_counter += 1
        return s

    def _reset_payload(self, spec: TacticalMatchSpec, seed: int) -> dict[str, Any]:
        mode_dict = tactical_mode(spec.mode).model_dump()
        mode_dict["band_explore_prob"] = spec.band_explore_prob
        mode_dict["band_explore_k"] = 6
        s_prob = spec.surrogate_prob if self._surrogate_server is not None else 0.0
        return {
            "cmd": "reset",
            "seed": seed,
            "mode": mode_dict,
            "loadout": spec.mode.resolved_loadout(),
            "diy": spec.mode.resolved_diy(),
            "controlled_seats": list(spec.controlled_seats),
            "surrogate_prob": s_prob,
            "collect_audit": self._audit_buffer is not None,
            "training_worker": True,
            "bot_rehearsal": spec.bot_rehearsal,
            "start_round": spec.start_round,
        }

    def _reset_worker(
        self, idx: int, seed: int, spec: TacticalMatchSpec | None = None
    ) -> tuple[int, int, NDArray[np.uint8], dict[str, Any], TacticalMatchSpec]:
        if spec is None:
            spec = self._spec_factory(idx, seed)
        resp = self._backends[idx].rpc_raw(self._reset_payload(spec, seed))
        return self._accept_reset(idx, spec, resp)

    def _accept_reset(
        self, idx: int, spec: TacticalMatchSpec, resp: dict[str, Any]
    ) -> tuple[int, int, NDArray[np.uint8], dict[str, Any], TacticalMatchSpec]:
        self._specs[idx] = spec
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        seat = int(resp.get("active_seat", spec.controlled_seats[0]))
        self._active_seat[idx] = seat
        info = dict(resp.get("info", {}))
        info["env_label"] = spec.mode_label
        return idx, seat, obs, info, spec

    def reset_all(
        self,
    ) -> list[tuple[int, int, NDArray[np.uint8], dict[str, Any], TacticalMatchSpec]]:
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        seeds = [self._next_seed() for _ in range(self.num_envs)]
        indices = range(self.num_envs)
        if self._prep_pool is not None and hasattr(self._prep_pool, "reset_openings") and seeds:
            specs = [self._spec_factory(i, seed) for i, seed in enumerate(seeds)]
            first = specs[0]
            # The mode's explicit fields affect visibility. Reuse only the same
            # frozen mode object, and still call the factory once for each seed.
            if all(spec.mode is first.mode and spec == first for spec in specs):
                rows = NativeOpeningBackend.reset_batch(
                    self._prep_pool,
                    cast(list[NativeOpeningBackend], self._backends),
                    self._reset_payload(first, seeds[0]),
                    seeds,
                )
                return [self._accept_reset(i, specs[i], row) for i, row in enumerate(rows)]
            return list(self._pool.map(self._reset_worker, indices, seeds, specs))
        return list(self._pool.map(self._reset_worker, indices, seeds))

    def _step_one(self, idx: int, primary: int, arg_slot: int, arg_dir: int) -> TacticalStepResult:
        resp = self._backends[idx].rpc_raw(
            {
                "cmd": "step",
                "primary": primary,
                "arg_slot": arg_slot,
                "arg_dir": arg_dir,
            }
        )
        resp = _resolve_surrogate_pauses(self._backends[idx], resp, self._surrogate_server)
        return self._finish_step(idx, resp)

    def _finish_step(self, idx: int, resp: dict[str, Any]) -> TacticalStepResult:
        prev_spec = self._specs[idx]
        assert prev_spec is not None
        acting_seat = self._active_seat[idx]
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        terminated = bool(resp["terminated"])
        reward = float(resp["reward"])
        info = dict(resp.get("info", {}))
        coop_r = float(info.get("coop_reward", reward))
        comp_r = float(info.get("comp_reward", 0.0))
        info["env_label"] = prev_spec.mode_label

        if terminated:
            final_info = dict(info)
            _, next_seat, new_obs, reset_info, new_spec = self._reset_worker(idx, self._next_seed())
            reset_info["final_info"] = final_info
            return TacticalStepResult(
                env_idx=idx,
                acting_seat=acting_seat,
                next_seat=next_seat,
                next_obs_u8=new_obs,
                reward=reward,
                coop_reward=coop_r,
                comp_reward=comp_r,
                terminated=True,
                info=reset_info,
                prev_spec=prev_spec,
                next_spec=new_spec,
            )

        next_seat = int(resp.get("active_seat", prev_spec.controlled_seats[0]))
        self._active_seat[idx] = next_seat
        return TacticalStepResult(
            env_idx=idx,
            acting_seat=acting_seat,
            next_seat=next_seat,
            next_obs_u8=obs,
            reward=reward,
            coop_reward=coop_r,
            comp_reward=comp_r,
            terminated=False,
            info=info,
            prev_spec=prev_spec,
            next_spec=prev_spec,
        )

    def submit_actions(
        self,
        env_indices: Sequence[int],
        actions_3: NDArray[np.int64],
    ) -> None:
        self._submit_actions(self._jobs(env_indices, actions_3))

    def _jobs(
        self, env_indices: Sequence[int], actions_3: NDArray[np.int64]
    ) -> list[tuple[int, int, int, int]]:
        indices = [int(i) for i in env_indices]
        if len(set(indices)) != len(indices) or any(i < 0 or i >= self.num_envs for i in indices):
            raise ValueError("each batch index must identify a distinct environment")
        if set(indices).intersection(self._pending.values()):
            raise RuntimeError("collect the outstanding step before acting in that environment")
        if actions_3.shape != (len(indices), 3):
            raise ValueError("expected one three-component action per environment")
        return [
            (idx, int(a[0]), int(a[1]), int(a[2]))
            for idx, a in zip(indices, actions_3, strict=True)
        ]

    def _submit_actions(
        self, jobs: list[tuple[int, int, int, int]]
    ) -> list[Future[TacticalStepResult]]:
        futures = [self._pool.submit(self._step_one, *job) for job in jobs]
        self._pending.update((future, job[0]) for future, job in zip(futures, jobs, strict=True))
        return futures

    def step_batch(
        self, env_indices: Sequence[int], actions_3: NDArray[np.int64]
    ) -> list[TacticalStepResult]:
        """Wait for the selected environments and return results in input order."""
        replies = self._step_batch(env_indices, actions_3, frames_only=False)
        assert isinstance(replies, list)
        return replies

    def step_observations(
        self, env_indices: Sequence[int], actions_3: NDArray[np.int64]
    ) -> list[NDArray[np.uint8]]:
        """Advance an inference-only step. The returned frames may be read-only."""
        replies = self._step_batch(env_indices, actions_3, frames_only=True)
        if isinstance(replies, list):
            return [result.next_obs_u8 for result in replies]
        frames = []
        for idx, (wire, seat) in zip(env_indices, replies, strict=True):
            self._active_seat[idx] = seat
            frames.append(np.frombuffer(wire, dtype=np.uint8))
        return frames

    def _step_batch(
        self, env_indices: Sequence[int], actions_3: NDArray[np.int64], *, frames_only: bool
    ) -> list[TacticalStepResult] | NativeFrames:
        jobs = self._jobs(env_indices, actions_3)
        if self._prep_pool is not None:
            replies = NativeOpeningBackend.try_prep_batch(
                self._prep_pool,
                [cast(NativeOpeningBackend, self._backends[job[0]]) for job in jobs],
                [job[1:] for job in jobs],
                frames_only=frames_only and self._audit_buffer is None,
            )
            if isinstance(replies, tuple):
                return replies
            if replies is not None:
                results = []
                failures: dict[int, Exception] = {}
                for job, reply in zip(jobs, replies, strict=True):
                    if isinstance(reply, ValueError):
                        failures[job[0]] = reply
                    else:
                        results.append(self._finish_step(job[0], reply))
                if failures:
                    for result in results:
                        completed: Future[TacticalStepResult] = Future()
                        completed.set_result(result)
                        self._pending[completed] = result.env_idx
                    raise TacticalBatchError(failures) from next(iter(failures.values()))
                return results
        futures = self._submit_actions(jobs)
        wait(futures)
        return self._collect(futures)

    def _collect(self, futures: Sequence[Future[TacticalStepResult]]) -> list[TacticalStepResult]:
        failures: dict[int, Exception] = {}
        results: list[TacticalStepResult] = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as error:
                failures[self._pending.pop(future)] = error
        if failures:
            raise TacticalBatchError(failures) from next(iter(failures.values()))
        for future in futures:
            self._pending.pop(future)
        return results

    def recv_ready(
        self,
        *,
        target_batch: int = 1,
        wait_all: bool = False,
    ) -> list[TacticalStepResult]:
        if not self._pending:
            return []
        if wait_all:
            done_futs, _ = wait(self._pending.keys(), return_when=ALL_COMPLETED)
        else:
            done_futs, not_done = wait(self._pending.keys(), return_when=FIRST_COMPLETED)
            if self._coalesce_timeout_s > 0.0 and len(done_futs) < target_batch and not_done:
                extra, _ = wait(
                    not_done,
                    timeout=self._coalesce_timeout_s,
                    return_when=ALL_COMPLETED,
                )
                if extra:
                    done_futs = done_futs | extra

        return self._collect(sorted(done_futs, key=self._pending.__getitem__))

    def close(self) -> None:
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        for b in self._backends:
            b.close()
        self._pool.shutdown(wait=True)
