"""Canonical v4 End-to-End Tactical Observation & Factorized Action Schema.

Unifies strategic economy/draft decisions with atomic tile-level unit placement,
facing direction, board swapping, retreat, and unit-targeted item equipment —
with zero ``bot.js`` assistance at combat start.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

LAYER_SYMLOG_SCALE = 5.0
FUNDS_SYMLOG_SCALE = 4.0
BOND_HITS_SYMLOG_SCALE = 3.0


def symlog(x: float) -> float:
    """SpireNet-style symmetric log transform for unbounded game counters."""
    v = float(x)
    if not math.isfinite(v) or v == 0.0:
        return 0.0
    return math.copysign(math.log1p(abs(v)), v)


def symexp(y: float) -> float:
    """Exact inverse of symlog."""
    v = float(y)
    if not math.isfinite(v) or v == 0.0:
        return 0.0
    return math.copysign(math.expm1(abs(v)), v)

from ash_core.surrogate_schema import (
    SURROGATE_BOND_FEAT_DIM,
    SURROGATE_MAX_UNIT_ITEMS,
    SURROGATE_NUM_BONDS,
    SURROGATE_NUM_TILES,
    SURROGATE_NUM_WAVES,
    SURROGATE_TILE_FEAT_DIM,
    SURROGATE_UNIT_FEAT_DIM,
    SURROGATE_WAVE_FEAT_DIM,
)

if TYPE_CHECKING:
    import torch

# Entity token sequence (174 tokens total):
#   1 global + 36 tiles + 26 bonds + 5 shop + 23 units + 64 choices + 3 teammates + 16 waves
TACTICAL_GLOBAL_DIM = 64
TACTICAL_NUM_GLOBAL_IDS = 4  # [stage_id, boss_id, band_id, cmd_id]
TACTICAL_NUM_TILES = SURROGATE_NUM_TILES  # 36 (4x9 own deploy field, rows 9..12 cols 2..10)
TACTICAL_TILE_FEAT_DIM = SURROGATE_TILE_FEAT_DIM  # 28
TACTICAL_NUM_BONDS = SURROGATE_NUM_BONDS  # 26
TACTICAL_BOND_FEAT_DIM = SURROGATE_BOND_FEAT_DIM  # 18
TACTICAL_NUM_SHOP = 5
TACTICAL_SHOP_FEAT_DIM = 28
TACTICAL_NUM_BENCH = 10
TACTICAL_NUM_BOARD = 8
TACTICAL_NUM_EQUIP = 5
TACTICAL_NUM_PLACE_UNITS = TACTICAL_NUM_BENCH + TACTICAL_NUM_BOARD  # 18
TACTICAL_NUM_UNITS = TACTICAL_NUM_PLACE_UNITS + TACTICAL_NUM_EQUIP  # 23
TACTICAL_UNIT_FEAT_DIM = SURROGATE_UNIT_FEAT_DIM  # 44
TACTICAL_MAX_UNIT_ITEMS = SURROGATE_MAX_UNIT_ITEMS  # 4
TACTICAL_NUM_CHOICES = 64
TACTICAL_CHOICE_FEAT_DIM = 24
TACTICAL_NUM_TEAMMATES = 3
TACTICAL_TEAMMATE_FEAT_DIM = 24
TACTICAL_NUM_WAVES = SURROGATE_NUM_WAVES  # 16
TACTICAL_WAVE_FEAT_DIM = SURROGATE_WAVE_FEAT_DIM  # 16
TACTICAL_NUM_DIRS = 4  # 0=RIGHT, 1=UP, 2=DOWN, 3=LEFT

# Canonical 128 primary discrete actions (factorized 3-tuple: primary, arg_slot, arg_dir):
#   0..4    : buy shop slot 0..4             (Pointer -> shop_tokens[0..4])
#   5       : refresh shop                   (Global)
#   6       : upgrade shop level             (Global)
#   7       : toggle shop freeze             (Global)
#   8..17   : sell bench slot 0..9           (Pointer -> unit_tokens[0..9])
#   18..25  : sell board slot 0..7           (Pointer -> unit_tokens[10..17])
#   26..30  : destroy equip slot 0..4        (Pointer -> unit_tokens[18..22])
#   31      : use Regulation command         (Global)
#   32..36  : equip item slot 0..4           (Pointer -> unit_tokens[18..22], arg_slot=0..17)
#   37..54  : place/move/swap unit 0..17     (Pointer -> unit_tokens[0..17], tile 0..35, dir 0..3)
#   55..62  : retreat board slot 0..7        (Pointer -> unit_tokens[10..17])
#   63      : ready / start combat           (Global — ZERO bot.js arrange/equip crutch)
#   64..127 : pick choice/option 0..63       (Pointer -> choice_tokens[0..63])
TACTICAL_BUY_BASE = 0
TACTICAL_REFRESH = 5
TACTICAL_UPGRADE = 6
TACTICAL_FREEZE = 7
TACTICAL_SELL_BENCH_BASE = 8
TACTICAL_SELL_BOARD_BASE = 18
TACTICAL_DESTROY_EQUIP_BASE = 26
TACTICAL_USE_COMMAND = 31
TACTICAL_EQUIP_BASE = 32
TACTICAL_PLACE_BASE = 37
TACTICAL_RETREAT_BASE = 55
TACTICAL_READY = 63
TACTICAL_PICK_OPTION_BASE = 64
TACTICAL_EXTRA_SHOP = TACTICAL_PICK_OPTION_BASE + TACTICAL_NUM_CHOICES - 1
TACTICAL_NUM_PRIMARY = 128

TACTICAL_DIRS: tuple[str, ...] = ("RIGHT", "UP", "DOWN", "LEFT")

# Zero-copy binary layout
TACTICAL_F32_COUNT = (
    TACTICAL_GLOBAL_DIM
    + TACTICAL_NUM_TILES * TACTICAL_TILE_FEAT_DIM
    + TACTICAL_NUM_BONDS * TACTICAL_BOND_FEAT_DIM
    + TACTICAL_NUM_SHOP * TACTICAL_SHOP_FEAT_DIM
    + TACTICAL_NUM_UNITS * TACTICAL_UNIT_FEAT_DIM
    + TACTICAL_NUM_CHOICES * TACTICAL_CHOICE_FEAT_DIM
    + TACTICAL_NUM_TEAMMATES * TACTICAL_TEAMMATE_FEAT_DIM
    + TACTICAL_NUM_WAVES * TACTICAL_WAVE_FEAT_DIM
)  # 4556
TACTICAL_I32_COUNT = (
    TACTICAL_NUM_GLOBAL_IDS
    + TACTICAL_NUM_TILES
    + TACTICAL_NUM_BONDS
    + TACTICAL_NUM_SHOP
    + TACTICAL_NUM_UNITS
    + TACTICAL_NUM_UNITS * TACTICAL_MAX_UNIT_ITEMS
    + TACTICAL_NUM_CHOICES
    + TACTICAL_NUM_TEAMMATES
    + TACTICAL_NUM_WAVES
)  # 269
TACTICAL_I8_COUNT = (
    TACTICAL_NUM_BONDS
    + TACTICAL_NUM_SHOP
    + TACTICAL_NUM_UNITS
    + TACTICAL_NUM_CHOICES
    + TACTICAL_NUM_TEAMMATES
    + TACTICAL_NUM_WAVES
    + TACTICAL_NUM_PRIMARY
    + TACTICAL_NUM_PLACE_UNITS * TACTICAL_NUM_TILES
    + TACTICAL_NUM_EQUIP * TACTICAL_NUM_PLACE_UNITS
)  # 1003

TACTICAL_I32_BYTE_OFF = TACTICAL_F32_COUNT * 4  # 18224
TACTICAL_I8_BYTE_OFF = TACTICAL_I32_BYTE_OFF + TACTICAL_I32_COUNT * 4  # 19300
TACTICAL_BIN_BYTES = TACTICAL_I8_BYTE_OFF + TACTICAL_I8_COUNT  # 20303


def is_place_primary(primary: int) -> bool:
    return TACTICAL_PLACE_BASE <= primary < TACTICAL_RETREAT_BASE


def is_equip_primary(primary: int) -> bool:
    return TACTICAL_EQUIP_BASE <= primary < TACTICAL_PLACE_BASE


def describe_tactical_action(primary: int, arg_slot: int = 0, arg_dir: int = 0) -> str:
    """Human-readable label for a factorized v4 tactical 3-tuple action."""
    if 0 <= primary < 5:
        return f"buy_slot_{primary}"
    if primary == TACTICAL_REFRESH:
        return "refresh_shop"
    if primary == TACTICAL_UPGRADE:
        return "upgrade_shop"
    if primary == TACTICAL_FREEZE:
        return "toggle_freeze"
    if TACTICAL_SELL_BENCH_BASE <= primary < TACTICAL_SELL_BOARD_BASE:
        return f"sell_bench_{primary - TACTICAL_SELL_BENCH_BASE}"
    if TACTICAL_SELL_BOARD_BASE <= primary < TACTICAL_DESTROY_EQUIP_BASE:
        return f"sell_board_{primary - TACTICAL_SELL_BOARD_BASE}"
    if TACTICAL_DESTROY_EQUIP_BASE <= primary < TACTICAL_USE_COMMAND:
        return f"destroy_equip_{primary - TACTICAL_DESTROY_EQUIP_BASE}"
    if primary == TACTICAL_USE_COMMAND:
        return "use_command"
    if is_equip_primary(primary):
        return f"equip_{primary - TACTICAL_EQUIP_BASE}->unit_{arg_slot}"
    if is_place_primary(primary):
        u = primary - TACTICAL_PLACE_BASE
        r = 9 + (arg_slot // 9)
        c = 2 + (arg_slot % 9)
        d = TACTICAL_DIRS[arg_dir % 4]
        src = f"bench_{u}" if u < TACTICAL_NUM_BENCH else f"board_{u - TACTICAL_NUM_BENCH}"
        return f"place_{src}@({r},{c},{d})"
    if TACTICAL_RETREAT_BASE <= primary < TACTICAL_READY:
        return f"retreat_board_{primary - TACTICAL_RETREAT_BASE}"
    if primary == TACTICAL_READY:
        return "ready_start_battle"
    if TACTICAL_PICK_OPTION_BASE <= primary < TACTICAL_NUM_PRIMARY:
        return f"pick_option_{primary - TACTICAL_PICK_OPTION_BASE}"
    return f"unknown_{primary}"


# One little-endian, unaligned view for NumPy agents. The GPU batch decoder
# below copies three contiguous segments before transfer and keeps the same order.
TACTICAL_DTYPE = np.dtype(
    [
        ("global_vec", "<f4", (TACTICAL_GLOBAL_DIM,)),
        ("tile_tokens", "<f4", (TACTICAL_NUM_TILES, TACTICAL_TILE_FEAT_DIM)),
        ("bond_tokens", "<f4", (TACTICAL_NUM_BONDS, TACTICAL_BOND_FEAT_DIM)),
        ("shop_tokens", "<f4", (TACTICAL_NUM_SHOP, TACTICAL_SHOP_FEAT_DIM)),
        ("unit_tokens", "<f4", (TACTICAL_NUM_UNITS, TACTICAL_UNIT_FEAT_DIM)),
        ("choice_tokens", "<f4", (TACTICAL_NUM_CHOICES, TACTICAL_CHOICE_FEAT_DIM)),
        ("teammate_tokens", "<f4", (TACTICAL_NUM_TEAMMATES, TACTICAL_TEAMMATE_FEAT_DIM)),
        ("wave_tokens", "<f4", (TACTICAL_NUM_WAVES, TACTICAL_WAVE_FEAT_DIM)),
        ("global_ids", "<i4", (TACTICAL_NUM_GLOBAL_IDS,)),
        ("tile_ids", "<i4", (TACTICAL_NUM_TILES,)),
        ("bond_ids", "<i4", (TACTICAL_NUM_BONDS,)),
        ("shop_ids", "<i4", (TACTICAL_NUM_SHOP,)),
        ("unit_ids", "<i4", (TACTICAL_NUM_UNITS,)),
        ("unit_item_ids", "<i4", (TACTICAL_NUM_UNITS, TACTICAL_MAX_UNIT_ITEMS)),
        ("choice_ids", "<i4", (TACTICAL_NUM_CHOICES,)),
        ("teammate_ids", "<i4", (TACTICAL_NUM_TEAMMATES,)),
        ("wave_ids", "<i4", (TACTICAL_NUM_WAVES,)),
        ("bond_mask", "i1", (TACTICAL_NUM_BONDS,)),
        ("shop_mask", "i1", (TACTICAL_NUM_SHOP,)),
        ("unit_mask", "i1", (TACTICAL_NUM_UNITS,)),
        ("choice_mask", "i1", (TACTICAL_NUM_CHOICES,)),
        ("teammate_mask", "i1", (TACTICAL_NUM_TEAMMATES,)),
        ("wave_mask", "i1", (TACTICAL_NUM_WAVES,)),
        ("primary_mask", "i1", (TACTICAL_NUM_PRIMARY,)),
        ("place_tile_mask", "i1", (TACTICAL_NUM_PLACE_UNITS, TACTICAL_NUM_TILES)),
        ("equip_target_mask", "i1", (TACTICAL_NUM_EQUIP, TACTICAL_NUM_PLACE_UNITS)),
    ]
)


def unpack_tactical_observation(raw: NDArray[np.uint8]) -> dict[str, NDArray[np.generic]]:
    """View a single contiguous observation without copying or importing PyTorch."""
    if raw.shape != (TACTICAL_BIN_BYTES,) or raw.dtype != np.uint8 or not raw.flags.c_contiguous:
        raise ValueError(f"Expected one contiguous uint8 frame of {TACTICAL_BIN_BYTES} bytes")
    record = raw.view(TACTICAL_DTYPE)[0]
    return {name: record[name] for name in TACTICAL_DTYPE.names or ()}


def pack_tactical_binary_obs(obs: dict[str, torch.Tensor]) -> bytes:
    """Pack one live encoder observation in the Node collector's little-endian field order."""
    raw = b"".join(
        obs[name].detach().cpu().numpy().astype(TACTICAL_DTYPE[name].base, copy=False).tobytes()
        for name in TACTICAL_DTYPE.names or ()
    )
    if len(raw) != TACTICAL_BIN_BYTES:
        raise ValueError(f"Expected one tactical observation ({TACTICAL_BIN_BYTES} bytes)")
    return raw


def unpack_tactical_binary_batch(
    raw_batch: NDArray[np.uint8],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Zero-loop unpack of ``(B, TACTICAL_BIN_BYTES)`` uint8 buffer onto ``device``."""
    import torch

    if raw_batch.ndim != 2 or int(raw_batch.shape[1]) != TACTICAL_BIN_BYTES:
        msg = f"Expected shape (B, {TACTICAL_BIN_BYTES}), got {tuple(raw_batch.shape)}"
        raise ValueError(msg)
    bsz = int(raw_batch.shape[0])

    f32 = (
        np.array(raw_batch[:, :TACTICAL_I32_BYTE_OFF], dtype=np.uint8, copy=True, order="C")
        .view("<f4")
        .reshape(bsz, TACTICAL_F32_COUNT)
    )
    ids = (
        np.array(
            raw_batch[:, TACTICAL_I32_BYTE_OFF:TACTICAL_I8_BYTE_OFF],
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        .view("<i4")
        .reshape(bsz, TACTICAL_I32_COUNT)
        .astype(np.int64)
    )
    masks = (
        np.array(
            raw_batch[:, TACTICAL_I8_BYTE_OFF:TACTICAL_BIN_BYTES],
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        .view(np.int8)
        .reshape(bsz, TACTICAL_I8_COUNT)
    )

    use_cuda = device.type == "cuda"
    if use_cuda:
        t_f32 = torch.from_numpy(f32).pin_memory().to(device, non_blocking=True)
        t_ids = torch.from_numpy(ids).pin_memory().to(device, non_blocking=True)
        t_msk = torch.from_numpy(masks).pin_memory().to(device, non_blocking=True)
    else:
        t_f32 = torch.from_numpy(f32).to(device)
        t_ids = torch.from_numpy(ids).to(device)
        t_msk = torch.from_numpy(masks).to(device)

    o_tile_f = TACTICAL_GLOBAL_DIM
    o_bond_f = o_tile_f + TACTICAL_NUM_TILES * TACTICAL_TILE_FEAT_DIM
    o_shop_f = o_bond_f + TACTICAL_NUM_BONDS * TACTICAL_BOND_FEAT_DIM
    o_unit_f = o_shop_f + TACTICAL_NUM_SHOP * TACTICAL_SHOP_FEAT_DIM
    o_choice_f = o_unit_f + TACTICAL_NUM_UNITS * TACTICAL_UNIT_FEAT_DIM
    o_mate_f = o_choice_f + TACTICAL_NUM_CHOICES * TACTICAL_CHOICE_FEAT_DIM
    o_wave_f = o_mate_f + TACTICAL_NUM_TEAMMATES * TACTICAL_TEAMMATE_FEAT_DIM

    o_tile_i = TACTICAL_NUM_GLOBAL_IDS
    o_bond_i = o_tile_i + TACTICAL_NUM_TILES
    o_shop_i = o_bond_i + TACTICAL_NUM_BONDS
    o_unit_i = o_shop_i + TACTICAL_NUM_SHOP
    o_uitem_i = o_unit_i + TACTICAL_NUM_UNITS
    o_choice_i = o_uitem_i + TACTICAL_NUM_UNITS * TACTICAL_MAX_UNIT_ITEMS
    o_mate_i = o_choice_i + TACTICAL_NUM_CHOICES
    o_wave_i = o_mate_i + TACTICAL_NUM_TEAMMATES

    o_shop_m = TACTICAL_NUM_BONDS
    o_unit_m = o_shop_m + TACTICAL_NUM_SHOP
    o_choice_m = o_unit_m + TACTICAL_NUM_UNITS
    o_mate_m = o_choice_m + TACTICAL_NUM_CHOICES
    o_wave_m = o_mate_m + TACTICAL_NUM_TEAMMATES
    o_prim_m = o_wave_m + TACTICAL_NUM_WAVES
    o_place_m = o_prim_m + TACTICAL_NUM_PRIMARY
    o_equip_m = o_place_m + TACTICAL_NUM_PLACE_UNITS * TACTICAL_NUM_TILES

    return {
        "global_vec": t_f32[:, :o_tile_f],
        "tile_tokens": t_f32[:, o_tile_f:o_bond_f].view(
            bsz, TACTICAL_NUM_TILES, TACTICAL_TILE_FEAT_DIM
        ),
        "bond_tokens": t_f32[:, o_bond_f:o_shop_f].view(
            bsz, TACTICAL_NUM_BONDS, TACTICAL_BOND_FEAT_DIM
        ),
        "shop_tokens": t_f32[:, o_shop_f:o_unit_f].view(
            bsz, TACTICAL_NUM_SHOP, TACTICAL_SHOP_FEAT_DIM
        ),
        "unit_tokens": t_f32[:, o_unit_f:o_choice_f].view(
            bsz, TACTICAL_NUM_UNITS, TACTICAL_UNIT_FEAT_DIM
        ),
        "choice_tokens": t_f32[:, o_choice_f:o_mate_f].view(
            bsz, TACTICAL_NUM_CHOICES, TACTICAL_CHOICE_FEAT_DIM
        ),
        "teammate_tokens": t_f32[:, o_mate_f:o_wave_f].view(
            bsz, TACTICAL_NUM_TEAMMATES, TACTICAL_TEAMMATE_FEAT_DIM
        ),
        "wave_tokens": t_f32[:, o_wave_f:].view(bsz, TACTICAL_NUM_WAVES, TACTICAL_WAVE_FEAT_DIM),
        "global_ids": t_ids[:, :o_tile_i],
        "tile_ids": t_ids[:, o_tile_i:o_bond_i],
        "bond_ids": t_ids[:, o_bond_i:o_shop_i],
        "shop_ids": t_ids[:, o_shop_i:o_unit_i],
        "unit_ids": t_ids[:, o_unit_i:o_uitem_i],
        "unit_item_ids": t_ids[:, o_uitem_i:o_choice_i].view(
            bsz, TACTICAL_NUM_UNITS, TACTICAL_MAX_UNIT_ITEMS
        ),
        "choice_ids": t_ids[:, o_choice_i:o_mate_i],
        "teammate_ids": t_ids[:, o_mate_i:o_wave_i],
        "wave_ids": t_ids[:, o_wave_i:],
        "bond_mask": t_msk[:, :o_shop_m],
        "shop_mask": t_msk[:, o_shop_m:o_unit_m],
        "unit_mask": t_msk[:, o_unit_m:o_choice_m],
        "choice_mask": t_msk[:, o_choice_m:o_mate_m],
        "teammate_mask": t_msk[:, o_mate_m:o_wave_m],
        "wave_mask": t_msk[:, o_wave_m:o_prim_m],
        "primary_mask": t_msk[:, o_prim_m:o_place_m],
        "place_tile_mask": t_msk[:, o_place_m:o_equip_m].view(
            bsz, TACTICAL_NUM_PLACE_UNITS, TACTICAL_NUM_TILES
        ),
        "equip_target_mask": t_msk[:, o_equip_m:].view(
            bsz, TACTICAL_NUM_EQUIP, TACTICAL_NUM_PLACE_UNITS
        ),
    }
