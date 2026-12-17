"""Resolve upstream rules before starting a worker. Never mix two versions in one process."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ash_core.config import DEFAULT_GAME_VERSION, SP_ROOT


def solo_twenty(mode: dict[str, Any]) -> bool:
    return (
        mode.get("game_version", DEFAULT_GAME_VERSION) == DEFAULT_GAME_VERSION
        and mode.get("mode_id") == "mode_single_20"
    )


def protocol_directory(solo: bool = False) -> Path:
    return SP_ROOT.resolve()


def installed_protocol(solo: bool, explicit: Path | None = None) -> Path:
    root = protocol_directory(solo)
    if explicit is not None and explicit.resolve() != root:
        raise ValueError(f"This workspace requires the shared Stronghold-Protocol at {root}")
    if not (root / "server/match/Match.js").is_file():
        raise FileNotFoundError(f"Missing shared Stronghold-Protocol at {root}")
    return root
