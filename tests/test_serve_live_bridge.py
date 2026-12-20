"""Exercise the live wire contract with real HTTP sockets, data and checkpoint loaders."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest
import torch

from ash_core import tactical_schema as tac
from ash_rl.live_observation import VISIBILITY, LivePosition, encode_surrogate, encode_tactical
from ash_rl.live_state import StrongholdState, hash_entity_id
from ash_rl.serve_live_bridge import LiveBridgeEngine, LiveNameCatalog, create_bridge_server
from ash_rl.surrogate import BattleSurrogateNet
from ash_rl.tactical_model import StrongholdTacticalPolicy

_PREDICT = "/v1/predict_winrate"
_SELECT = "/v1/select_action"
_MINIMAL = {"round_index": 1, "hp": 24, "gold": 4}
_UNIT = {
    "instance_id": "u7",
    "operator_id": "char_325_bison",
    "tier": 1,
    "is_deployed": True,
    "tile_y": 3,
    "tile_x": 7,
    "direction": "left",
    "equipment_ids": ["源石溶剂"],
    "is_golden": False,
    "hp_ratio": 0.9,
}
_SHOP = [
    {"slot_index": 3, "entity_id": "烈夏", "cost": 2},
    {"slot_index": 1, "entity_id": "拜松", "cost": 2},
    {"slot_index": 0, "entity_id": "源石溶剂", "is_equipment": True, "cost": 1},
    {"slot_index": 4, "entity_id": "char_194_leto", "cost": 2},
    {"slot_index": 2, "entity_id": "烈夏", "cost": 2, "is_sold": True},
]
_STATE = dict(
    **_MINIMAL,
    regulation_level=20,
    is_ultimate=True,
    is_alliance=True,
    phase="prep",
    is_boss_round=False,
    shop_level=2,
    upgrade_cost=5,
    shield=2,
    team_hp_total=90,
    deploy_limit=8,
    remaining_seconds=24.5,
    shop_slots=_SHOP,
    bench_units=[],
    board_units=[_UNIT],
    item_inventory=["源石溶剂"],
    active_bonds={"乌萨斯": 3},
    active_bond_layers={"bond_ursus": 9},
    adaptation_choices=[],
    teammates=[{"seat_index": 1, "hp": 30, "primary_bond": "乌萨斯", "is_eliminated": False}],
    band_id="歌利亚",
    stage_id="act3autochess_m01",
    deploy_count=1,
    overflow_stash_count=0,
    enemy_wave_hint=["enemy_1001_bigbo", "enemy_1001_bigbo"],
    has_popup=False,
    shop_expanded=None,
    future_field={"ignored": True},
)


@contextmanager
def _serving(engine: LiveBridgeEngine) -> Iterator[int]:
    with create_bridge_server(engine, port=0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def _request(
    port: int, method: str, path: str, body: object = None, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, Any]]:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        conn.request(method, path, data, headers or {})
        response = conn.getresponse()
        assert response.getheader("Content-Type", "").startswith("application/json")
        raw = response.read()
        assert len(raw) == int(response.getheader("Content-Length", "-1"))
        return response.status, json.loads(raw)
    finally:
        conn.close()


def _select(port: int, state: dict[str, Any], mask: dict[str, bool]) -> dict[str, Any]:
    status, advice = _request(port, "POST", _SELECT, {"state": state, "action_mask": mask})
    assert status == 200, advice
    assert advice["action"] == advice["top_actions"][0][0]
    probs = [p for _, p in advice["top_actions"]]
    assert all(0 < p <= 1 for p in probs)
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) <= 1.00001
    assert math.isfinite(advice["latency_ms"]) and advice["latency_ms"] >= 0
    assert math.isfinite(advice["value_comp"]) and math.isfinite(advice["value_coop"])
    for action, _ in advice["top_actions"]:
        if mask and action["kind"] != "noop":
            assert mask.get(action["kind"])
        assert set(action) == {
            "kind",
            "slot_index",
            "unit_index",
            "item_index",
            "target_unit_index",
            "tile_x",
            "tile_y",
            "direction",
        }
    return advice


def _estimate(estimate: dict[str, Any], tag: str) -> None:
    assert estimate["model_tag"] == tag
    assert math.isfinite(estimate["latency_ms"]) and estimate["latency_ms"] >= 0
    assert 0 <= estimate["perfect_prob"] <= 1
    probs = estimate["lp_distribution"]
    assert len(probs) == 31 and sum(probs) == pytest.approx(1)
    assert all(isinstance(p, float) and math.isfinite(p) and p >= 0 for p in probs)
    assert estimate["expected_lp_loss"] == pytest.approx(sum(i * p for i, p in enumerate(probs)))
    assert estimate["p90_lp_loss"] == np.searchsorted(np.cumsum(probs), 0.90)


@pytest.fixture(scope="module")
def engine() -> LiveBridgeEngine:
    return LiveBridgeEngine(device="cpu")


@pytest.fixture(scope="module")
def port(engine: LiveBridgeEngine) -> Iterator[int]:
    with _serving(engine) as bound_port:
        yield bound_port


def test_recorded_harness_hp_dropout_over_http(port: int, caplog: pytest.LogCaptureFixture) -> None:
    fixture = Path(__file__).parent / "fixtures/harness_ocr_frames.jsonl"
    requests = [json.loads(line) for line in fixture.read_text().splitlines()]
    assert [body["state"]["hp"] for body in requests] == [16, 16]
    with caplog.at_level(logging.INFO, logger="ash_rl.serve_live_bridge"):
        for body in requests:
            assert _request(port, "POST", _SELECT, body)[0] == 200
    events = [json.loads(r.message) for r in caplog.records if r.name == "ash_rl.serve_live_bridge"]
    assert len(events) == 2
    first, second = [set(event["ocr_missing_fields"]) for event in events]
    assert "hp" not in first and second == first | {"hp"}
    assert second <= VISIBILITY["fields"].keys()
    assert all("hp" not in event["missing_wire_fields"] for event in events)


def test_v3_catalog(engine: LiveBridgeEngine) -> None:
    c: LiveNameCatalog = engine.catalog
    for aliases, kind, key, cost, bucket in [
        (["拜松", "Ｂｉｓｏｎ", "char_325_bison"], "operator", "chess_char_1_14_a", 2, 424),
        (["烈夏", " 　烈 夏! ", "Leto", "char_194_leto"], "operator", "chess_char_1_16_a", 2, 1716),
        (
            ["源石溶剂", "Originium Solvent", "equip_originium_solvent"],
            "equipment",
            "chess_item_1_05_e_a",
            1,
            701,
        ),
        (["乌萨斯", "Ursus", "bond_ursus"], "bond", "ursusShip", 0, 65),
        (["歌利亚", "Goliath", "萨卡兹"], "band", "band_sarkazb", 0, 767),
    ]:
        for alias in [key, *aliases]:
            entity = c.resolve(alias)
            assert (entity.canonical_id, entity.kind, entity.cost, entity.vocab_id) == (
                key,
                kind,
                cost,
                bucket,
            )
            assert c.resolve(alias, kind) == entity
        assert hash_entity_id(key) == bucket
    assert c.resolve("拜松", "band").canonical_id == "band_closeout"
    assert c.resolve("chess_char_1_16_b").vocab_id == 1716
    assert c.resolve("烈夏").tier == 1
    assert c.resolve("烈X夏?").vocab_id == c.resolve("???").vocab_id == 1
    assert c.resolve(None).vocab_id == c.resolve(" ").vocab_id == 0


def test_feature_layouts(engine: LiveBridgeEngine) -> None:
    pos = LivePosition(StrongholdState.model_validate(_STATE), engine.catalog)
    mask = {"equip_item": True, "buy_slot": True}
    t = encode_tactical(pos, pos.legal_moves(mask), engine.device)
    b = encode_surrogate(pos, engine.device)
    assert t["global_vec"][0, 10].item() == pytest.approx(tac.symlog(4) / tac.FUNDS_SYMLOG_SCALE)
    assert b["global_vec"][0, 6].item() == pytest.approx(24 / 45)
    for obs in (t, b):
        assert obs["global_ids"][0, 2].item() == 767
        assert obs["tile_tokens"][0, 34, [0, 1, 21]].tolist() == [1, 7 / 8, 1]
        assert obs["bond_ids"][0, 7].item() == 65
        assert obs["bond_tokens"][0, 7, [1, 2, 3]].tolist() == pytest.approx(
            [0.3, 0.25, tac.symlog(9) / tac.LAYER_SYMLOG_SCALE]
        )
        assert obs["wave_tokens"][0, 0, 1].item() == pytest.approx(0.1)
        assert obs["wave_mask"].sum().item() == 1
    assert b["global_ids"][0, 3].item() == hash_entity_id("r1")
    assert t["global_ids"][0, 3].item() == 0
    assert t["shop_ids"][0].tolist() == [701, 424, 0, 1716, 1716]
    assert t["shop_tokens"][0, 0, :7].tolist() == pytest.approx([1, 0, 1, 0.1, 1 / 6, 0, 1])
    assert b["board_ids"][0, 0].item() == t["unit_ids"][0, 10].item() == 424
    assert (
        b["board_item_ids"][0, 0].tolist() == t["unit_item_ids"][0, 10].tolist() == [701, 0, 0, 0]
    )
    assert t["unit_tokens"][0, 10, 9:15].tolist() == [1, 7 / 8, 0, 0, 0, 1]
    assert b["board_tokens"][0, 0, 7:13].tolist() == [1, 7 / 8, 0, 0, 0, 1]
    assert t["teammate_ids"][0, 0].item() == 65
    assert t["primary_mask"].nonzero()[:, 1].tolist() == [0, 1, 3, 4, tac.TACTICAL_EQUIP_BASE]
    assert t["equip_target_mask"].nonzero().tolist() == [[0, 0, 10]]
    assert not t["place_tile_mask"].any()


def test_heuristic_live_round_one(port: int) -> None:
    assert _request(port, "GET", "/health") == (
        200,
        {
            "status": "ok",
            "ok": True,
            "surrogate_loaded": False,
            "policy_loaded": False,
            "model_tag": "heuristic_fallback",
        },
    )
    status, estimate = _request(port, "POST", _PREDICT, _STATE)
    assert status == 200
    _estimate(estimate, "heuristic_fallback")
    weak = _STATE | {"board_units": [], "deploy_count": 0, "hp": 1, "active_bonds": {}}
    status, weaker = _request(port, "POST", _PREDICT, weak)
    assert status == 200 and weaker["perfect_prob"] < estimate["perfect_prob"]
    assert weaker["expected_lp_loss"] > estimate["expected_lp_loss"]
    mask = {"buy_slot": True, "refresh_shop": True, "start_battle": True, "upgrade_shop": False}
    advice = _select(port, _STATE, mask)
    assert advice["action"]["kind"] == "buy_slot" and advice["action"]["slot_index"] == 3
    assert len(advice["top_actions"]) == 3
    assert advice["top_actions"][1][0]["slot_index"] == 4
    _estimate(advice["winrate"], "heuristic_fallback")
    advice = _select(port, _STATE | {"gold": 1}, {"buy_slot": True})
    assert advice["action"]["slot_index"] == 0 and len(advice["top_actions"]) == 1


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ({"buy_slot": False, "start_battle": False}, "noop"),
        ({"noop": False, "future_kind": True}, "noop"),
        ({"noop": True, "buy_slot": False}, "noop"),
        ({"start_battle": True}, "start_battle"),
        ({"refresh_shop": True}, "refresh_shop"),
        ({"deploy_unit": False, "equip_item": True}, "equip_item"),
    ],
)
def test_partial_masks(port: int, mask: dict[str, bool], expected: str) -> None:
    advice = _select(port, _STATE, mask)
    assert [(a["kind"], p) for a, p in advice["top_actions"]] == [(expected, 1.0)]
    if expected == "equip_item":
        assert advice["action"]["target_unit_index"] == 44


def test_economy_and_choices(port: int) -> None:
    econ = {"upgrade_shop": True, "refresh_shop": True, "start_battle": True}
    for gold, expected in [(0, "start_battle"), (4, "refresh_shop"), (12, "upgrade_shop")]:
        assert _select(port, _STATE | {"gold": gold}, econ)["action"]["kind"] == expected
    for phase, kind in [
        ("strategy_select", "pick_band"),
        ("round_result", "pick_reward"),
        ("adaptation_draft", "pick_adaptation"),
    ]:
        a = _select(port, _STATE | {"phase": phase, "adaptation_choices": ["A", "B"]}, {kind: True})
        assert [action["slot_index"] for action, _ in a["top_actions"]] == [0, 1]
    assert _select(port, _STATE | {"has_popup": True}, {})["action"]["kind"] == "noop"


def test_owned_triple_and_physical_addresses(port: int) -> None:
    bench = {"instance_id": "b1", "operator_id": "Bison"}
    state = _STATE | {"bench_units": [bench], "gold": 8}
    advice = _select(port, state, {"buy_slot": True})
    assert advice["action"]["slot_index"] == 1  # Owned on board and bench, third copy in shop.
    advice = _select(port, state, {"sell_unit": True})
    assert {a["unit_index"] for a, _ in advice["top_actions"]} == {0, 44}
    advice = _select(port, state, {"retreat_unit": True})
    assert advice["action"]["slot_index"] == 1
    unread = _STATE | {"board_units": [_UNIT | {"tile_x": None}]}
    assert _select(port, unread, {"sell_unit": True})["action"]["kind"] == "noop"
    assert (
        _select(port, state | {"shop_expanded": False}, {"buy_slot": True})["action"]["kind"]
        == "noop"
    )


def test_concurrent_masks(port: int) -> None:
    kinds = ["buy_slot", "start_battle", "refresh_shop", "noop", "equip_item", "sell_unit"]

    def select(kind: str) -> str:
        advice = _select(port, _STATE, {kind: True})
        return str(advice["action"]["kind"])

    with ThreadPoolExecutor(max_workers=len(kinds)) as pool:
        assert list(pool.map(select, kinds)) == kinds


@pytest.fixture
def checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    surrogate = BattleSurrogateNet(preset="tiny_1m")
    policy = StrongholdTacticalPolicy(
        preset=None, d_model=32, nhead=2, num_layers=1, dim_feedforward=64, id_emb_dim=8
    )
    paths = (tmp_path / "surrogate.pt", tmp_path / "policy.pt")
    torch.save(
        {"arch_cfg": surrogate.arch_config(), "model_state_dict": surrogate.state_dict()}, paths[0]
    )
    torch.save(
        {"arch_cfg": policy.arch_config(), "model_state_dict": policy.state_dict()}, paths[1]
    )
    return paths


@pytest.mark.parametrize(
    ("use_surrogate", "use_policy"), [(True, True), (False, True), (True, False)]
)
def test_checkpoint_http(
    checkpoints: tuple[Path, Path], use_surrogate: bool, use_policy: bool
) -> None:
    engine = LiveBridgeEngine(
        surrogate_checkpoint=checkpoints[0] if use_surrogate else None,
        policy_checkpoint=checkpoints[1] if use_policy else None,
        device="cpu",
        top_k=200,
    )
    tag = "tiny_1m" if use_surrogate else "heuristic_fallback"
    with _serving(engine) as port:
        assert _request(port, "GET", "/health") == (
            200,
            {
                "ok": True,
                "status": "ok",
                "surrogate_loaded": use_surrogate,
                "policy_loaded": use_policy,
                "model_tag": tag,
            },
        )
        status, estimate = _request(port, "POST", _PREDICT, _STATE)
        assert status == 200
        _estimate(estimate, tag)
        for kind, key, idx in [
            ("sell_unit", "unit_index", 44),
            ("retreat_unit", "unit_index", 44),
            ("equip_item", "target_unit_index", 44),
            ("destroy_equip", "item_index", 0),
        ]:
            advice = _select(port, _STATE, {kind: True, "noop": False})
            assert advice["action"]["kind"] == kind and advice["action"][key] == idx
            assert len(advice["top_actions"]) == 1
            _estimate(advice["winrate"], tag)
        advice = _select(port, _STATE, {"buy_slot": True})
        assert {a["slot_index"] for a, _ in advice["top_actions"]} == {0, 1, 3, 4}
        assert sum(p for _, p in advice["top_actions"]) == pytest.approx(1)
        no_actions = _select(port, _STATE, {"buy_slot": False})
        assert no_actions["action"]["kind"] == "noop" and len(no_actions["top_actions"]) == 1
        mask = {"deploy_unit": True}
        advice = _select(port, _STATE, mask)
        for a, _ in advice["top_actions"]:
            assert a["kind"] == "deploy_unit" and a["unit_index"] == 44
            assert 0 <= a["tile_y"] < 4 and 0 <= a["tile_x"] < 9
            assert a["direction"] in ("right", "down", "left", "up")
        if engine.policy is not None:
            # Compare the decoded action, joint probability and critics with the training API.
            pos = LivePosition(StrongholdState.model_validate(_STATE), engine.catalog)
            obs = encode_tactical(pos, pos.legal_moves(mask), engine.device)
            a, probability = advice["top_actions"][0]
            action = torch.tensor(
                [
                    [
                        tac.TACTICAL_PLACE_BASE + 10,
                        a["tile_y"] * 9 + a["tile_x"],
                        tac.TACTICAL_DIRS.index(a["direction"].upper()),
                    ]
                ]
            )
            with torch.inference_mode():
                _, logp, _, coop, comp, _, _ = engine.policy(obs, action)
            assert probability == pytest.approx(logp.exp().item(), rel=1e-5)
            assert advice["value_coop"] == pytest.approx(coop.item(), abs=1e-6)
            assert advice["value_comp"] == pytest.approx(comp.item(), abs=1e-6)
            assert sum(p for _, p in advice["top_actions"]) == pytest.approx(1)


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (_PREDICT, b"{broken"),
        (_PREDICT, b"\xff"),
        (_PREDICT, []),
        (_PREDICT, {}),
        (_PREDICT, _MINIMAL | {"gold": True}),
        (_PREDICT, _MINIMAL | {"regulation_level": 21}),
        (_PREDICT, _MINIMAL | {"phase": "downtime"}),
        (_PREDICT, _MINIMAL | {"is_alliance": 1}),
        (_PREDICT, _MINIMAL | {"shop_slots": [{"slot_index": "3"}]}),
        (_PREDICT, _MINIMAL | {"board_units": [_UNIT | {"hp_ratio": 1.5}]}),
        (_PREDICT, _MINIMAL | {"teammates": ["A"]}),
        (_PREDICT, _MINIMAL | {"item_inventory": [1]}),
        (_PREDICT, _MINIMAL | {"active_bonds": {"X": False}}),
        (_PREDICT, b'{"round_index":1,"gold":0,"hp":1,"remaining_seconds":NaN}'),
        (_PREDICT, b'{"round_index":1,"gold":0,"hp":1,"remaining_seconds":1e999}'),
        (_SELECT, {"state": _MINIMAL, "action_mask": {"buy_slot": "false"}}),
        (_SELECT, {"state": _MINIMAL}),
        (_SELECT, {"state": [], "action_mask": {}}),
    ],
)
def test_invalid_request(port: int, path: str, body: object) -> None:
    status, error = _request(port, "POST", path, body)
    assert status == 400 and error["error"]


def test_http_errors(port: int, engine: LiveBridgeEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    for method, path, status in [
        ("GET", "/missing", 404),
        ("POST", "/missing", 404),
        ("GET", _SELECT, 405),
        ("POST", "/health", 405),
        ("DELETE", _PREDICT, 405),
        ("CUSTOM", "/health", 405),
    ]:
        code, error = _request(port, method, path)
        assert code == status and error["error"]
    for length, status in [("-2", 400), ("oops", 400), (str(2 * 1024 * 1024 + 1), 413)]:
        code, error = _request(port, "POST", _PREDICT, b"", {"Content-Length": length})
        assert code == status and error["error"]
    monkeypatch.setattr(engine, "predict_winrate", lambda _: {"perfect_prob": math.inf})
    status, error = _request(port, "POST", _PREDICT, _MINIMAL)
    assert status == 500 and error["error"]
    assert _request(port, "GET", "/health")[0] == 200
