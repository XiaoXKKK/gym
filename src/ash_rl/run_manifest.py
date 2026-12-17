"""Reproducible provenance for tactical checkpoints and gate records."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from ash_core.config import SP_ROOT, ModeConfig
from ash_core.shard_metadata import TACTICAL_ENCODING
from ash_rl.tactical_eval import rule_fingerprint

ROOT = Path(__file__).resolve().parents[2]
ENGINE = SP_ROOT
BC_FILES = ("meta.json", "rows.jsonl", "obs_bin.u8", "actions.i64", "ret_comp.f32", "ret_coop.f32")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_root() -> Path:
    directory = ROOT / "src"
    return directory if directory.is_dir() else Path(__file__).resolve().parents[1]


def headless_hash() -> str:
    loader = _source_root() / "ash_sim/node_worker/headless_exact.mjs"
    return hashlib.sha256(loader.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# Only this original release formatting change preserves the Python AST.
# The RC3 field worker changes its preload behavior and must retain a new hash.
_FORMAT_EQUIVALENTS = {
    (
        "ash_rl/live_observation.py",
        "8d2ff705540e2127438b2420b2dd5cf1c0ae8d6e03ff2fdbe7ddb1e0bac95f86",
    ): "3f310de7f66e281135768223f7f22f085400bf7ad03d3dcb8bcafc1a723493e5",
}


def _compatible_source_hash(relative: str) -> str:
    raw = (_source_root() / relative).read_bytes().replace(b"\r\n", b"\n")
    actual = hashlib.sha256(raw).hexdigest()
    return _FORMAT_EQUIVALENTS.get((relative, actual), actual)


def parallel_fields_hash() -> str:
    return digest(
        {
            name: _compatible_source_hash("ash_sim/node_worker/" + name)
            for name in (
                "parallel_exact.mjs",
                "parallel_fields.mjs",
                "normal_field_trace.mjs",
                "normal_field_worker.mjs",
            )
        }
    )


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _git(directory: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(directory), *args])


def encoding_hash(command_actions: bool = False) -> str:
    paths: tuple[str, ...] = (
        "ash_core/tactical_schema.py",
        "ash_core/tactical_visibility.json",
        "ash_sim/node_worker/tactical_encoding.mjs",
        "ash_rl/live_observation.py",
    )
    if command_actions:
        paths += (
            "ash_sim/node_worker/command_actions.mjs",
            "ash_sim/node_worker/command_intent.mjs",
            "ash_sim/node_worker/command_loader.mjs",
        )
    return digest(
        [
            TACTICAL_ENCODING,
            [_compatible_source_hash(p) for p in paths],
        ]
    )


def _dirty(directory: Path) -> dict[str, str | None]:
    raw = _git(
        directory, "ls-files", "-z", "--modified", "--deleted", "--others", "--exclude-standard"
    )
    staged = _git(directory, "diff", "--cached", "--name-only", "--no-renames", "-z")
    names = {name.decode("utf-8") for name in (raw + staged).split(b"\0") if name}
    return {
        name: file_hash(directory / name) if (directory / name).is_file() else None
        for name in sorted(names)
    }


def bench_hash() -> str:
    suite = Path(__file__).with_name("stronghold_bench.json")
    scoring = suite.with_suffix(".py").read_bytes().replace(b"\r\n", b"\n")
    return digest([json.loads(suite.read_bytes()), hashlib.sha256(scoring).hexdigest()])


def build_manifest(
    parent: Path | None,
    data: tuple[Path, ...],
    *,
    mode: ModeConfig,
    inputs: dict[str, Any],
    command_actions: bool = False,
) -> dict[str, Any]:
    shards = [{name: file_hash(d / name) for name in BC_FILES} for d in data]
    sources = {"shards": shards, "inputs": inputs}
    rules = rule_fingerprint(mode)
    result = {
        "format": 1,
        "parent_checkpoint": {"name": parent.name, "sha256": file_hash(parent)} if parent else None,
        "repository_sha": _git(ROOT, "rev-parse", "HEAD").decode().strip(),
        "submodule_sha": _git(ENGINE, "rev-parse", "HEAD").decode().strip(),
        "dirty": _dirty(ROOT),
        "submodule_dirty": _dirty(ENGINE),
        "data": sources,
        "shard_paths": [str(d.resolve()) for d in data],
        "data_fingerprint": digest(sources),
        "encoding_fingerprint": encoding_hash(command_actions),
        "rules_mode": mode.model_dump(mode="json"),
        "rules_fingerprint": rules,
        "evaluation_set": {"suite": "stronghold_bench", "sha256": bench_hash()},
    }
    if command_actions:
        result["command_actions"] = True
    return result


def register(base: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    content = base | {"evaluation": evaluation}
    return content | {"manifest_hash": digest(content)}


def validate(manifest: dict[str, Any]) -> None:
    content = dict(manifest)
    checksum = content.pop("manifest_hash", None)
    if checksum != digest(content) or content.get("format") != 1:
        raise ValueError("Missing or inconsistent run_manifest checksum")
    if (
        not content.get("repository_sha")
        or not content.get("submodule_sha")
        or "dirty" not in content
        or "parent_checkpoint" not in content
    ):
        raise ValueError("Incomplete run_manifest provenance")
    current_sha = _git(ENGINE, "rev-parse", "HEAD").decode().strip()
    if content.get("submodule_sha") != current_sha:
        raise ValueError(
            f"Submodule fingerprint mismatch: checkpoint {content.get('submodule_sha')}, "
            f"installed {current_sha}"
        )
    if content.get("data_fingerprint") != digest(content.get("data")):
        raise ValueError("Data fingerprint mismatch")
    paths = content.get("shard_paths")
    shards = content["data"].get("shards", [])
    if not isinstance(paths, list) or len(paths) != len(shards):
        raise ValueError("Missing shard path registration")
    for path, expected in zip(paths, shards, strict=True):
        directory = Path(path)
        if directory.exists() and any(
            not (directory / name).is_file() or file_hash(directory / name) != expected.get(name)
            for name in BC_FILES
        ):
            raise ValueError(f"Training shard fingerprint mismatch: {directory}")
    if content.get("encoding_fingerprint") != encoding_hash(content.get("command_actions", False)):
        raise ValueError("Encoding fingerprint mismatch")
    if content.get("rules_fingerprint") != rule_fingerprint(
        ModeConfig.model_validate(content.get("rules_mode"))
    ):
        raise ValueError("Training rules fingerprint mismatch")
    if content.get("evaluation_set") != {"suite": "stronghold_bench", "sha256": bench_hash()}:
        raise ValueError("Registered evaluation set mismatch")
    evaluation = content.get("evaluation")
    if not isinstance(evaluation, dict) or evaluation.get("passed") is not True:
        raise ValueError("Missing or failed training registration")


def receipt(
    manifest: dict[str, Any] | None,
    checkpoint: str,
    records: list[dict[str, Any]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    content = {
        "run_manifest": manifest,
        "checkpoint_sha256": checkpoint,
        "plan": plan,
        "records_sha256": digest(records),
    }
    return content | {"receipt_sha256": digest(content)}


def check_receipt(
    value: dict[str, Any], records: list[dict[str, Any]], plan: dict[str, Any]
) -> None:
    if not isinstance(value, dict):
        raise ValueError("Invalid evaluation registration")
    manifest = value.get("run_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("Missing run_manifest")
    validate(manifest)
    checkpoint = value.get("checkpoint_sha256")
    if (
        not isinstance(checkpoint, str)
        or len(checkpoint) != 64
        or value != receipt(manifest, checkpoint, records, plan)
    ):
        raise ValueError("Checkpoint, evaluation plan or record fingerprint mismatch")
