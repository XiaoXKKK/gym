from __future__ import annotations

import base64
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
import torch

from ash_core import surrogate_schema as sur
from ash_core import tactical_schema as tac
from ash_core.shard_metadata import CONTENT_IDS
from ash_rl.human_replay_import import convert
from ash_rl.surrogate import _load_surrogate_shards
from ash_rl.tactical_bc import _load_tactical_bc_shards


def _assert_bond_columns(raw: np.ndarray, spec: dict[str, Any], pid: str) -> None:
    batch = sur.unpack_surrogate_binary_batch(raw.reshape(1, -1), torch.device("cpu"))
    columns = batch["bond_tokens"][0, :, 1:4].numpy()
    bonds = next(p["bonds"] for p in spec["players"] if p["playerId"] == pid)
    expected = {}
    for name, state in bonds.items():
        h = 2166136261
        for char in name:
            h = ((h ^ ord(char)) * 16777619) & 0xFFFFFFFF
        expected[2 + h % 2046] = [
            min(1, state["count"] / 10),
            min(1, state["tier"] / 4),
            tac.symlog(max(0, state["layers"])) / tac.LAYER_SYMLOG_SCALE,
        ]
    ids = batch["bond_ids"][0].tolist()
    assert len(expected) == len(ids) == len(bonds)
    np.testing.assert_array_equal(columns, np.asarray([expected[i] for i in ids], dtype=np.float32))


def test_object_and_array_bond_encoding_and_settlement() -> None:
    fixtures = Path(__file__).parent / "fixtures"
    spec = json.loads((fixtures / "r14_boss.json").read_bytes())
    raw = subprocess.check_output(["node", str(fixtures / "check_surrogate_bonds.mjs")])
    _assert_bond_columns(np.frombuffer(raw, np.uint8), spec, "seat0")


def test_recorded_bond_migration_and_legacy_shards(tmp_path: Path) -> None:
    journal = os.environ.get("ASH_TEST_HUMAN_JOURNAL")
    if not journal:
        pytest.skip("set ASH_TEST_HUMAN_JOURNAL to the optional 15-battle solo journal")
    files = [Path(journal)]
    out = tmp_path / "dataset"
    with files[0].open(encoding="utf8") as stream:
        header = json.loads(stream.readline())
    if header["cs"] != CONTENT_IDS[header["version"]]:
        with pytest.raises(ValueError, match=f"rules fingerprint mismatch.*{header['cs']}"):
            convert(files, out)
        assert not out.exists()
        return
    report = convert(files, out)
    assert report["surrogate_rows"] == 15
    assert report["bc_rows"] == 292
    assert report["recovered_actions"] == {
        "g.move": 27,
        "g.equip": 18,
        "g.freeze": 1,
        "g.sell": 2,
        "g.buy": 1,
    }
    assert report["raw_prep_reasons"] == {
        "hand_reorder_or_swap": 8,
        "retreat_to_specific_slot": 4,
        "equipment_row_reorder": 4,
    }
    obs, acts, coop, comp = _load_tactical_bc_shards((out / "bc",))
    seqs = [json.loads(r)[2] for r in (out / "bc/rows.jsonl").read_bytes().splitlines()]
    for seq, action in {
        1435: [35, 7, 0],
        1539: [33, 10, 0],
        260: [52, 22, 2],
        1914: [10, 0, 0],
        1918: [127, 0, 0],
    }.items():
        np.testing.assert_array_equal(acts[seqs.index(seq)], action)
    masks = tac.unpack_tactical_binary_batch(obs[seqs.index(1435)][None], torch.device("cpu"))
    assert masks["equip_target_mask"][0, 3, 7] and masks["equip_target_mask"][0, 3].sum() > 1
    end = json.loads(files[0].read_bytes().splitlines()[-1])
    for seq, rc, rk in next(iter(end["returns"].values())):
        assert (coop[seqs.index(seq)], comp[seqs.index(seq)]) == (rc, rk)
    shard = out / "surrogate"
    raw, _, _ = _load_surrogate_shards((shard,))
    with files[0].open(encoding="utf8") as stream:
        specs = {
            s["battleId"]: s
            for line in stream
            if (r := json.loads(line))["type"] == "battle" and (s := r["spec"])
        }
    for obs, row in zip(raw, (shard / "rows.jsonl").read_bytes().splitlines(), strict=True):
        _, pid, bid = json.loads(row)
        _assert_bond_columns(obs, specs[bid], pid)
        rd = specs[bid]["round"]
        if rd in (1, 14):
            cols = sur.unpack_surrogate_binary_batch(obs[None], torch.device("cpu"))["bond_tokens"]
            assert int((cols[0, :, 1] > 0).sum()) == (2 if rd == 1 else 10)
    for meta in ({}, {"schema_version": "surrogate_v4_1"}):
        (shard / "meta.json").write_text(json.dumps(meta), encoding="utf8")
        with pytest.raises(ValueError, match="expected encoding"):
            _load_surrogate_shards((shard,))
        with pytest.raises(ValueError, match="missing source rules fingerprint"):
            _load_surrogate_shards((shard,), allow_legacy=True)


def test_partial_journal_and_invalid_mask(tmp_path: Path) -> None:
    path = tmp_path / "partial.jsonl"
    header = {"type": "match", "seq": 0, "schema": "stronghold.human.v1", "matchId": "test"}
    path.write_bytes(json.dumps(header).encode() + b'\n{"seq":1')
    assert convert([path], tmp_path / "partial")["unfinished_matches"] == 1
    action = {
        "seq": 1,
        "type": "action",
        "ok": True,
        "playerId": "p1",
        "tactical": {
            "action": [63, 0, 0],
            "obs": base64.b64encode(bytes(tac.TACTICAL_BIN_BYTES)).decode(),
        },
    }
    path.write_text(json.dumps(header) + "\n" + json.dumps(action) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts with the recorded v4 masks"):
        convert([path], tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_human_match_over_websocket(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    game = Path(os.environ.get("SP_DEV_PLAY_ROOT", root.parent / "stronghold-dev-play"))
    if not (game / "server/match/humanTrajectory.js").is_file():
        pytest.skip("the recorded Stronghold dev deployment is not installed")
    # A unique seat name identifies only our files, even when someone is playing concurrently.
    replay_dir = Path(os.environ.get("SP_HUMAN_REPLAY_DIR", game.parent / "human_replays"))
    replay_dir.mkdir(parents=True, exist_ok=True)
    name = "BC" + uuid4().hex[:10]
    recordings: list[Path] = []
    try:
        try:
            subprocess.run(
                ["node", str(root / "tests/fixtures/play_human_match.mjs"), str(game), name],
                check=True,
                timeout=100,
                env=os.environ | {"SP_HUMAN_REPLAY_DIR": str(replay_dir)},
            )
        finally:
            for path in replay_dir.glob("*.jsonl"):
                with path.open("rb") as stream:
                    line = stream.readline()
                if not line.endswith(b"\n"):
                    continue
                header = json.loads(line)
                if any(s["name"] == name for s in header.get("seats", [])):
                    recordings.append(path)
        assert len(recordings) == 1
        rows = [json.loads(line) for line in recordings[0].read_bytes().splitlines()]
        header, end = rows[0], rows[-1]
        assert header["version"] == "act3autochess@V3_1_1"
        assert header["humanSeats"] == [header["seats"][0]["playerId"]]
        assert end["type"] == "result" and end["simErrors"] == end["encoderErrors"] == 0
        actions = [r for r in rows if r["type"] == "action"]
        assert sum(r["intent"]["t"] == "g.buy" for r in actions) == 1  # rejected buy excluded
        move = next(r for r in actions if r["intent"]["t"] == "g.move")
        state = move["state"]
        assert any(p and p["uid"] == move["intent"]["uid"] for p in state["hand"])
        assert {"round", "phase", "offers", "temp", "board", "layers"} <= state.keys()
        assert {"lp", "funds", "bonds", "shop", "personalChoice"} <= state["own"].keys()
        assert move["tactical"]["action"][2] == tac.TACTICAL_DIRS.index("UP")
        battles = {r["spec"]["battleId"]: r for r in rows if r["type"] == "battle"}
        results = [r for r in rows if r["type"] == "battleResult"]
        assert battles and battles.keys() == {r["battleId"] for r in results}
        settlements = [r for r in rows if r["type"] == "settlement"]
        assert {r["round"] for r in settlements} == {r["spec"]["round"] for r in battles.values()}
        assert any(p["lpDelta"] < 0 for r in settlements for p in r["players"])
        out = tmp_path / "dataset"
        if header["cs"] != CONTENT_IDS[header["version"]]:
            with pytest.raises(ValueError, match=f"rules fingerprint mismatch.*{header['cs']}"):
                convert(recordings, out)
            assert not out.exists()
            return
        report = convert(recordings, out)
        labels = [r["tactical"] for r in actions if r["tactical"] and r["tactical"]["action"]]
        assert report["bc_rows"] == len(labels) > 0
        assert report["surrogate_rows"] == len(results) > 0
        obs, acts, coop, comp = _load_tactical_bc_shards((out / "bc",))
        assert obs.shape == (len(labels), 20303)
        assert obs.tobytes() == b"".join(base64.b64decode(v["obs"]) for v in labels)
        np.testing.assert_array_equal(acts, [v["action"] for v in labels])
        decoded = tac.unpack_tactical_binary_batch(obs.copy(), torch.device("cpu"))
        assert all(decoded["primary_mask"][i, p] for i, (p, _, _) in enumerate(acts))
        rewards = end["returns"][header["humanSeats"][0]]
        np.testing.assert_array_equal(coop, [r[1] for r in rewards])
        np.testing.assert_array_equal(comp, [r[2] for r in rewards])
        so, targets, meta = _load_surrogate_shards((out / "surrogate",))
        assert so.shape == (len(results), 9790)
        assert Counter(meta[:, 1]) == Counter(r["spec"]["round"] for r in battles.values())
        for i, r in enumerate(results):
            pid = header["humanSeats"][0]
            assert so[i].tobytes() == base64.b64decode(battles[r["battleId"]]["observations"][pid])
            np.testing.assert_array_equal(targets[i], np.array(r["targets"][pid], dtype="<f4"))
        # Closing the browser or killing the host before terminal still leaves usable battle rows.
        partial = tmp_path / "interrupted.jsonl"
        partial.write_bytes(b"\n".join(recordings[0].read_bytes().splitlines()[:-1]) + b"\n")
        incomplete = convert([partial], tmp_path / "partial_dataset")
        assert incomplete["actor_only_rows"] == len(labels)
        assert incomplete["bc_rows"] == 0 and incomplete["surrogate_rows"] == len(results)
    finally:
        for path in recordings:
            path.unlink()
