// Shared by the training worker and the live match recorder. A live host supplies
// its protocol root so all helpers use that version's installed game data.
import path from 'node:path';
import { readFileSync } from 'node:fs';

const visibility = JSON.parse(readFileSync(new URL('../../ash_core/tactical_visibility.json', import.meta.url), 'utf8'));
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = new URL(import.meta.url).searchParams.get('protocol') ||
  fileURLToPath(new URL('../../../third_party/stronghold-protocol/', import.meta.url));
const modUrl = (rel) => pathToFileURL(path.join(root, rel)).href;
const { FIELD, fieldTile, boardTileOf, tileKey, parseKey, pieceDir } = await import(modUrl('server/match/board.js'));
const { fieldModel } = await import(modUrl('server/match/bot.js'));
const { aiDigest } = await import(modUrl('server/match/aiDigest.js'));
const { commandView } = await import(modUrl('server/match/bandCommands.js'));
const { dirVec, rotateOffset, normDir } = await import(modUrl('server/sim/dir.js'));
const { COLS: SIM_COLS } = await import(modUrl('server/sim/constants.js'));
const { bodyKeys, normHitArea } = await import(modUrl('server/sim/body.js'));
const { SELF_BOUND, PLUS_STRIKE, REGULATION_SELF_BOUND } = await import(modUrl('server/sim/content/bosses.js'));
const { HOVER_KEYS } = await import(modUrl('server/sim/content/enemies.js'));
const { meleeOnHighGround } = await import(modUrl('shared/highGround.js'));
const { attackRangeGrid, loadoutRecord } = await import(modUrl('shared/loadoutRecord.js'));

// ---- Canonical v4 Tactical Constants (must match ash_core/tactical_schema.py bit-for-bit) ----
const GLOBAL_DIM = 64;
const NUM_GLOBAL_IDS = 4;
const NUM_TILES = 36;
const TILE_FEAT_DIM = 28;
const NUM_BONDS = 26;
const BOND_FEAT_DIM = 18;
const NUM_SHOP = 5;
const SHOP_FEAT_DIM = 28;
const NUM_BENCH = 10;
const NUM_BOARD = 8;
const NUM_EQUIP = 5;
const NUM_PLACE_UNITS = NUM_BENCH + NUM_BOARD; // 18
const NUM_UNITS = NUM_PLACE_UNITS + NUM_EQUIP; // 23
const UNIT_FEAT_DIM = 44;
const MAX_UNIT_ITEMS = 4;
const NUM_CHOICES = 64;
// A level IV+ shop can have five chess plus an item. Keep all old BUY indices and
// use the last choice in prep for that sixth physical slot.
const EXTRA_SHOP_CHOICE = NUM_CHOICES - 1;
const CHOICE_FEAT_DIM = 24;
const NUM_TEAMMATES = 3;
const TEAMMATE_FEAT_DIM = 24;
const NUM_WAVES = 16;
const WAVE_FEAT_DIM = 16;

const BUY_BASE = 0;
const REFRESH = 5;
const UPGRADE = 6;
const FREEZE = 7;
const SELL_BENCH_BASE = 8;
const SELL_BOARD_BASE = 18;
const DESTROY_EQUIP_BASE = 26;
const USE_COMMAND = 31;
const EQUIP_BASE = 32;
const PLACE_BASE = 37;
const RETREAT_BASE = 55;
const READY = 63;
const PICK_OPTION_BASE = 64;
const NUM_PRIMARY = 128;

const DIRS = ['RIGHT', 'UP', 'DOWN', 'LEFT'];
const DIR_TO_IDX = { RIGHT: 0, UP: 1, DOWN: 2, LEFT: 3 };
const STEP_FEATURE_SCALE = 28;
const MAX_MOVES_PER_UNIT_PER_ROUND = 2;
const LAYER_SYMLOG_SCALE = 5.0;
const FUNDS_SYMLOG_SCALE = 4.0;
const BOND_HITS_SYMLOG_SCALE = 3.0;

function symlog(x) {
  const v = Number(x);
  if (!Number.isFinite(v) || v === 0) return 0.0;
  return Math.sign(v) * Math.log1p(Math.abs(v));
}

function extractItemStatDelta(irec, baseStats) {
  const p = { ...(irec?.params || {}) };
  for (const bf of irec?.buffs || []) {
    const bb = bf?.bb;
    if (bb && typeof bb === 'object') {
      for (const [k, v] of Object.entries(bb)) {
        if (typeof v === 'number' && Number.isFinite(v) && !(k in p)) p[k] = v;
      }
    }
  }
  const pick = (...keys) => {
    for (const k of keys) {
      const v = p[k];
      if (typeof v === 'number' && Number.isFinite(v)) return v;
    }
    return 0;
  };
  const rawAtk = pick('atk', 'ATK', 'atk_scale');
  const rawHp = pick('max_hp', 'maxHp', 'MAX_HP');
  const rawAspd = pick('attack_speed', 'attackSpeed', 'ASPD');
  const rawDef = pick('def', 'DEF');
  const rawRes = pick('magic_resistance', 'res', 'RES');
  const baseAtk = Number(baseStats?.atk || 0);
  const baseHp = Number(baseStats?.maxHp || 0);
  const baseDef = Number(baseStats?.def || 0);
  return {
    atk: Math.abs(rawAtk) <= 5 ? baseAtk * rawAtk : rawAtk,
    hp: Math.abs(rawHp) <= 5 ? baseHp * rawHp : rawHp,
    aspd: rawAspd,
    def: Math.abs(rawDef) <= 5 ? baseDef * rawDef : rawDef,
    res: Math.abs(rawRes) <= 2 ? rawRes * 100 : rawRes,
  };
}

const F32_COUNT =
  GLOBAL_DIM +
  NUM_TILES * TILE_FEAT_DIM +
  NUM_BONDS * BOND_FEAT_DIM +
  NUM_SHOP * SHOP_FEAT_DIM +
  NUM_UNITS * UNIT_FEAT_DIM +
  NUM_CHOICES * CHOICE_FEAT_DIM +
  NUM_TEAMMATES * TEAMMATE_FEAT_DIM +
  NUM_WAVES * WAVE_FEAT_DIM; // 4556
const I32_COUNT =
  NUM_GLOBAL_IDS +
  NUM_TILES +
  NUM_BONDS +
  NUM_SHOP +
  NUM_UNITS +
  NUM_UNITS * MAX_UNIT_ITEMS +
  NUM_CHOICES +
  NUM_TEAMMATES +
  NUM_WAVES; // 269
const I8_COUNT =
  NUM_BONDS +
  NUM_SHOP +
  NUM_UNITS +
  NUM_CHOICES +
  NUM_TEAMMATES +
  NUM_WAVES +
  NUM_PRIMARY +
  NUM_PLACE_UNITS * NUM_TILES +
  NUM_EQUIP * NUM_PLACE_UNITS; // 1003
const TACTICAL_BIN_BYTES = F32_COUNT * 4 + I32_COUNT * 4 + I8_COUNT; // 20303

const PROF_INDEX = {
  PIONEER: 1,
  WARRIOR: 2,
  TANK: 3,
  SNIPER: 4,
  CASTER: 5,
  MEDIC: 6,
  SUPPORT: 7,
  SPECIAL: 8,
};
const FACTION_KEYS = ['FLY', 'TIMES', 'ELEMENT', 'DOT', 'INVISIBLE', 'REFLECTION', 'CRITIC', 'REBORN'];
const SELF_BOUND_SET = new Set([...SELF_BOUND, ...Object.keys(REGULATION_SELF_BOUND)]);
const PLUS_STRIKE_SET = new Set(PLUS_STRIKE);
const HOVER_SET = new Set(HOVER_KEYS);

function traceLine(points) {
  const out = [];
  for (let i = 0; i + 1 < points.length; i++) {
    const [r0, c0] = points[i];
    const [r1, c1] = points[i + 1];
    const n = Math.max(1, Math.abs(r1 - r0), Math.abs(c1 - c0));
    for (let k = 0; k <= n; k++) {
      const t = [Math.round(r0 + ((r1 - r0) * k) / n), Math.round(c0 + ((c1 - c0) * k) / n)];
      const last = out[out.length - 1];
      if (!last || last[0] !== t[0] || last[1] !== t[1]) out.push(t);
    }
  }
  return out;
}

function gateStartRC(gate, isBossRound, bossSide, start = null) {
  if (Array.isArray(start) && start.length >= 2 && Number.isFinite(start[0]) && Number.isFinite(start[1])) {
    const sr = Number(start[0]);
    const sc = Number(start[1]);
    return [sr, isBossRound && bossSide === 'R' && sc < 10 ? 20 - sc : sc];
  }
  const upper = gate === 'upper';
  if (isBossRound) return [upper ? 5 : 2, 10];
  return [upper ? 12 : 9, 10];
}

function staticVisiblePath(gpaths, deployField, gate, fly) {
  const upper = gate === 'upper';
  if (deployField === 'normal') {
    const start = upper ? [12, 10] : [9, 10];
    const end = [9, 2];
    if (fly) return traceLine([start, end]);
    const key = `${start[0]},${start[1]}->${end[0]},${end[1]}`;
    return Array.isArray(gpaths[key]) ? gpaths[key] : traceLine([start, end]);
  }
  const right = deployField === 'bossR';
  const start = upper ? [5, 10] : [2, 10];
  const end = right ? [2, 18] : [2, 2];
  if (fly) return traceLine([start, end]);
  const keyPrimary = `${start[0]},${start[1]}->${end[0]},${end[1]}`;
  const keyAlt = right ? `${start[0]},${start[1]}->1,17` : `${start[0]},${start[1]}->1,3`;
  if (Array.isArray(gpaths[keyPrimary])) return gpaths[keyPrimary];
  if (Array.isArray(gpaths[keyAlt])) return gpaths[keyAlt];
  return traceLine([start, end]);
}

function resolveDisabledBonds(mObj, pub) {
  if (Array.isArray(pub?.disabledBonds)) return new Set(pub.disabledBonds);
  return new Set([
    ...(Array.isArray(mObj?.disabledBonds) ? mObj.disabledBonds : []),
    ...(Array.isArray(mObj?.disabledBonds?.drawn) ? mObj.disabledBonds.drawn : []),
    ...(Array.isArray(mObj?.disabledBonds?.staticOff) ? mObj.disabledBonds.staticOff : []),
    ...(Array.isArray(mObj?.staticInactiveBonds) ? mObj.staticInactiveBonds : []),
  ]);
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const _CATALOG_VOCAB_CACHE = new WeakMap();

function lexCmp(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function makeIndexMap(keys) {
  const m = new Map();
  for (let i = 0; i < keys.length; i++) m.set(keys[i], 2 + i);
  return m;
}

function getCatalogVocab(gd) {
  const raw = gd?.raw || {};
  let cached = _CATALOG_VOCAB_CACHE.get(raw);
  if (cached) return cached;

  const chessBases = new Set();
  for (const rec of Object.values(raw.chess || {})) {
    if (rec && typeof rec.baseId === 'string' && rec.baseId) chessBases.add(rec.baseId);
  }
  const chessMap = makeIndexMap([...chessBases].sort(lexCmp));
  const itemMap = makeIndexMap(Object.keys(raw.items || {}).sort(lexCmp));
  const tokenMap = makeIndexMap(Object.keys(raw.tokens || {}).sort(lexCmp));
  const bandMap = makeIndexMap(Object.keys(raw.bands || {}).sort(lexCmp));
  const bondIds = Array.isArray(gd?.bondIds)
    ? [...gd.bondIds]
    : Object.keys(raw.bonds || {}).sort((a, b) => {
        const ia = Number(raw.bonds[a]?.identifier ?? 99);
        const ib = Number(raw.bonds[b]?.identifier ?? 99);
        return ia - ib || lexCmp(a, b);
      });
  const bondMap = makeIndexMap(bondIds);
  const enemyMap = makeIndexMap(Object.keys(raw.enemies || {}).sort(lexCmp));
  const stageMap = makeIndexMap(Object.keys(raw.stages || {}).sort(lexCmp));
  const bossMap = makeIndexMap(Object.keys(raw.bosses || {}).sort(lexCmp));

  const tileKeys = new Set(['tile_forbidden']);
  for (const st of Object.values(raw.stages || {})) {
    for (const tdef of Object.values(st?.tiles || {})) {
      if (tdef && tdef.tileKey) tileKeys.add(String(tdef.tileKey));
    }
  }
  const tileMap = makeIndexMap([...tileKeys].sort(lexCmp));

  const cardKeys = new Set(Object.keys(raw.effects || {}));
  const walkChoices = (obj) => {
    if (Array.isArray(obj)) {
      for (const x of obj) walkChoices(x);
    } else if (obj && typeof obj === 'object') {
      for (const [k, v] of Object.entries(obj)) {
        if ((k === 'id' || k === 'effectId' || k === 'choiceId') && typeof v === 'string' && v) {
          cardKeys.add(v);
        }
        walkChoices(v);
      }
    }
  };
  walkChoices(raw.choices || {});
  for (const b of Object.values(raw.bands || {})) {
    if (b?.effectId) cardKeys.add(String(b.effectId));
    for (const sk of b?.skills || []) {
      if (sk?.effectId) cardKeys.add(String(sk.effectId));
    }
  }
  const cardMap = makeIndexMap([...cardKeys].sort(lexCmp));

  const lookup = (map) => (rawId) => {
    if (!rawId) return 0;
    const hit = map.get(String(rawId));
    return hit !== undefined ? hit : 1;
  };
  cached = {
    chess: lookup(chessMap),
    item: lookup(itemMap),
    token: lookup(tokenMap),
    band: lookup(bandMap),
    bond: lookup(bondMap),
    enemy: lookup(enemyMap),
    tile: lookup(tileMap),
    stage: lookup(stageMap),
    boss: lookup(bossMap),
    card: lookup(cardMap),
  };
  _CATALOG_VOCAB_CACHE.set(raw, cached);
  return cached;
}

function tileIndex(r, c) {
  if (r < FIELD.r0 || r > FIELD.r1 || c < FIELD.c0 || c > FIELD.c1) return -1;
  return (r - FIELD.r0) * (FIELD.c1 - FIELD.c0 + 1) + (c - FIELD.c0);
}

function indexToRC(ti) {
  const cols = FIELD.c1 - FIELD.c0 + 1;
  return [FIELD.r0 + Math.floor(ti / cols), FIELD.c0 + (ti % cols)];
}

function resolvePieceRec(gd, ps, p) {
  if (!p) return null;
  if (p.kind === 'token') return gd.token(p.id) || null;
  if (p.kind === 'item') return gd.item(p.id) || null;
  let raw = gd.chess(p.id);
  if (!raw) return null;
  if (ps && typeof ps.fieldRecord === 'function') {
    try {
      raw = ps.fieldRecord(raw) || raw;
    } catch {
      // Keep base record if stand-in lookup fails
    }
  }
  if (ps && typeof ps.loadoutFor === 'function') {
    try {
      return loadoutRecord(raw, ps.loadoutFor(raw)) || raw;
    } catch {
      return raw;
    }
  }
  return raw;
}

function rangeSummary(rec) {
  const grid = attackRangeGrid(rec) || rec?.rangeGrid || [[0, 0]];
  let fwd = 0;
  let back = 0;
  let side = 0;
  let selfOnly = grid.length === 1;
  for (const pt of grid) {
    if (!Array.isArray(pt) || pt.length < 2) continue;
    const dr = Number(pt[0]) || 0;
    const dc = Number(pt[1]) || 0;
    if (dr !== 0 || dc !== 0) selfOnly = false;
    if (dc > fwd) fwd = dc;
    if (-dc > back) back = -dc;
    if (Math.abs(dr) > side) side = Math.abs(dr);
  }
  return { grid, size: grid.length, fwd, back, side, selfOnly: selfOnly ? 1.0 : 0.0 };
}

function canHighGroundRec(rec) {
  if (!rec) return false;
  if (rec.position === 'RANGED' || rec.position === 'ALL') return true;
  try {
    return Boolean(meleeOnHighGround(rec));
  } catch {
    return false;
  }
}

function isBlockerRec(rec) {
  return Boolean(rec && rec.position !== 'RANGED' && Number(rec.stats?.blockCnt || 0) > 0);
}

function isHealerRec(rec) {
  return Boolean(rec && (rec.dmgType === 'heal' || rec.profession === 'MEDIC'));
}

function hitsFlyRec(rec) {
  return Boolean(rec && (rec.canHitFly || rec.position === 'RANGED'));
}

function buildOptionIntents(kind, actions) {
  if (kind === 'band') {
    return actions.filter((a) => a.intent?.t === 'g.band').slice(0, NUM_CHOICES);
  }
  if (kind === 'card') {
    return actions.filter((a) => a.intent?.t === 'g.choice').slice(0, NUM_CHOICES);
  }
  return actions
    .filter(
      (a) =>
        a.intent?.t === 'g.reward' ||
        a.intent?.t === 'g.choice' ||
        a.intent?.t === 'g.offer' ||
        a.intent?.t === 'g.commandChoice'
    )
    .slice(0, NUM_CHOICES);
}

function seatStateKey(ps, round) {
  const handCount = (ps?.hand || []).filter(Boolean).length;
  const tempCount = (ps?.temp || []).filter(Boolean).length;
  return `${round || 0}:${ps?.funds || 0}:${ps?.board?.size || 0}:${handCount}:${tempCount}`;
}

function shopSnapshotKey(own, round) {
  const slots = (own?.shop?.slots || [])
    .map((s) => (s ? `${s.id}:${s.sold ? 1 : 0}:${s.frozen ? 1 : 0}` : '_'))
    .join(',');
  return `${round || 0}:${slots}`;
}

function packTacticalBinary(spec) {
  const buf = Buffer.allocUnsafe(TACTICAL_BIN_BYTES);
  let off = 0;
  const wf = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      buf.writeFloatLE(Number.isFinite(v) ? v : 0.0, off);
      off += 4;
    }
  };
  const wi32 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      buf.writeInt32LE(arr[i] | 0, off);
      off += 4;
    }
  };
  const wi8 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      buf.writeInt8(arr[i] ? 1 : 0, off);
      off += 1;
    }
  };

  wf(spec.globalVec);
  for (const r of spec.tileTokens) wf(r);
  for (const r of spec.bondTokens) wf(r);
  for (const r of spec.shopTokens) wf(r);
  for (const r of spec.unitTokens) wf(r);
  for (const r of spec.choiceTokens) wf(r);
  for (const r of spec.teammateTokens) wf(r);
  for (const r of spec.waveTokens) wf(r);

  wi32(spec.globalIds);
  wi32(spec.tileIds);
  wi32(spec.bondIds);
  wi32(spec.shopIds);
  wi32(spec.unitIds);
  for (const r of spec.unitItemIds) wi32(r);
  wi32(spec.choiceIds);
  wi32(spec.teammateIds);
  wi32(spec.waveIds);

  wi8(spec.bondMask);
  wi8(spec.shopMask);
  wi8(spec.unitMask);
  wi8(spec.choiceMask);
  wi8(spec.teammateMask);
  wi8(spec.waveMask);
  wi8(spec.primaryMask);
  wi8(spec.placeTileMaskFlat);
  wi8(spec.equipTargetMaskFlat);

  if (off !== TACTICAL_BIN_BYTES) {
    throw new Error(`Tactical binary pack mismatch: ${off} !== ${TACTICAL_BIN_BYTES}`);
  }
  return buf;
}

// These built-in consume effects accept every chess target after the shared equip checks.
const untargetedConsumes = new Set(visibility.equip_consumes);
const { chessIsDiy, itemForbidsDiy } = await import(modUrl('shared/itemRules.js'));

function equipAllowed(ps, rec, target, slot) {
  if (ps.gd.config.version?.rules?.benchEquip === false && slot < NUM_BENCH) return false;
  if (itemForbidsDiy(rec) && chessIsDiy(ps.gd.chess(target.id))) return false;
  if (!ps._slotPolicy().accepts(target.items || [], rec)) return false;
  if (!String(rec.kind || '').startsWith('consume_on_equip')) return true;
  return rec.buffs?.length && rec.buffs.every(({ key }) =>
    untargetedConsumes.has(key) || (['use_equip_upgrade_char', 'equip_round_start_upgrade_char'].includes(key)
      && !ps.gd.isGolden(target.id)));
}

export function tacticalSlots(ps) {
  // Stable bench(0..9), board(10..17), equip(18..22) slot arrays
  const benchSlots = new Array(NUM_BENCH).fill(null);
  for (let i = 0; i < NUM_BENCH; i++) benchSlots[i] = ps.hand?.[i] || null;
  const boardPieces = [...(ps.board?.entries() || [])]
    .sort((a, b) => (a[1].kind === 'token' ? 1 : 0) - (b[1].kind === 'token' ? 1 : 0) || (a[1].uid || 0) - (b[1].uid || 0))
    .slice(0, NUM_BOARD);
  const boardSlots = new Array(NUM_BOARD).fill(null);
  const boardCoords = new Array(NUM_BOARD).fill(null);
  for (let i = 0; i < boardPieces.length; i++) {
    boardSlots[i] = boardPieces[i][1];
    boardCoords[i] = parseKey(boardPieces[i][0]);
  }
  const equipSlots = new Array(NUM_EQUIP).fill(null);
  for (let i = 0; i < NUM_EQUIP; i++) equipSlots[i] = ps.temp?.[i] || null;
  return { benchSlots, boardSlots, boardPieces, boardCoords, equipSlots };

}

export function fillPrepMasks(ps, own, slots, masks, context) {
  const human = !context;
  const pid = ps.playerId;
  const gd = ps.gd;
  const mObj = ps.m;
  const roundIndex = mObj.round;
  const { benchSlots, boardSlots, boardCoords, equipSlots } = slots;
  const placePieces = [...benchSlots, ...boardSlots];
  const { primaryMask, placeTileMaskFlat, equipTargetMaskFlat } = masks;
  // Shop buy / refresh / upgrade / freeze
  for (let slot = 0; slot < NUM_SHOP; slot++) {
    const s = own.shop?.slots?.[slot];
    if (s && !s.sold && s.price <= own.funds && ps.handSlot(s.kind) >= 0) {
      primaryMask[BUY_BASE + slot] = 1;
    }
  }
  if (own.funds >= (own.shop?.refreshPrice ?? 999)) primaryMask[REFRESH] = 1;
  if (
    own.shop &&
    own.shop.level < own.shop.maxLevel &&
    own.funds >= own.shop.upgradePrice &&
    !ps._testShopNext
  ) {
    primaryMask[UPGRADE] = 1;
  }
  const shopKey = shopSnapshotKey(own, mObj.round);
  if (human || context.timedPrep || (context.freezeBlockedShopBySeat.get(pid) !== shopKey && own.shop?.slots?.some((s) => s && !s.sold))) {
    primaryMask[FREEZE] = 1;
  }

  // Sell bench / board & retreat board
  const freeHand = (ps.hand || []).findIndex((p) => !p);
  const totalChessOwned =
    (ps.hand || []).filter((p) => p && p.kind === 'chess').length +
    [...(ps.board?.values() || [])].filter((p) => p && p.kind === 'chess').length;

  for (let i = 0; i < NUM_BENCH; i++) {
    const p = benchSlots[i];
    if (p && p.kind === 'chess' && (human || !(roundIndex === 1 && totalChessOwned <= 1))) {
      primaryMask[SELL_BENCH_BASE + i] = 1;
    }
  }
  for (let i = 0; i < NUM_BOARD; i++) {
    const p = boardSlots[i];
    if (!p) continue;
    if (p.kind === 'chess' && (human || !(roundIndex === 1 && totalChessOwned <= 1))) {
      primaryMask[SELL_BOARD_BASE + i] = 1;
    }
    if (freeHand >= 0) {
      primaryMask[RETREAT_BASE + i] = 1;
    }
  }

  // Destroy & atomic equip_item(0..4) -> target_unit(0..17)
  for (let i = 0; i < NUM_EQUIP; i++) {
    const it = equipSlots[i];
    if (!it || it.kind !== 'item') continue;
    primaryMask[DESTROY_EQUIP_BASE + i] = 1;
    const irec = gd.item(it.id);
    let anyTarget = false;
    if (irec?.itemType === 'EQUIP') {
      for (let u = 0; u < NUM_PLACE_UNITS; u++) {
        const target = placePieces[u];
        if (!target || target.kind !== 'chess') continue;
        if (equipAllowed(ps, irec, target, u)) {
          equipTargetMaskFlat[i * NUM_PLACE_UNITS + u] = 1;
          anyTarget = true;
        }
      }
    }
    if (anyTarget) primaryMask[EQUIP_BASE + i] = 1;
  }

  // Atomic place/move/swap unit(0..17) -> target_tile(0..35) with anti-loop constraints
  const boardFull = ps.deployCount >= ps.deployCap;
  // The clock already bounds repeated moves, rotations and revisits.
  const history = context?.timedPrep ? null : context;
  const seatMoves = history?.moveCountBySeat.get(pid);
  const seatVisited = history?.visitedTilesBySeat.get(pid);
  const seatSelfRot = history?.selfRotatedBySeat.get(pid);
  for (let u = 0; u < NUM_PLACE_UNITS; u++) {
    const piece = placePieces[u];
    if (!piece || (piece.kind !== 'chess' && piece.kind !== 'token')) continue;
    if ((seatMoves?.get(piece.uid) ?? 0) >= MAX_MOVES_PER_UNIT_PER_ROUND) continue;
    const fromBoard = u >= NUM_BENCH;
    const srcRC = fromBoard ? boardCoords[u - NUM_BENCH] : null;
    if (piece.kind === 'token' && ![...(ps.board?.values() || [])].some((o) => o.uid === piece.ownerUid)) {
      continue;
    }
    const visitedSet = seatVisited?.get(piece.uid) || null;
    const alreadyRotated = Boolean(seatSelfRot?.has(piece.uid));
    let anyTile = false;
    for (let ti = 0; ti < NUM_TILES; ti++) {
      const [r, c] = indexToRC(ti);
      if (!ps._legal(piece, r, c)) continue;
      const tKey = tileKey(r, c);
      if (visitedSet && visitedSet.has(tKey)) continue;
      const occ = ps.board.get(tKey) || null;
      if (piece.kind === 'token') {
        if (occ && occ !== piece) continue;
        if (occ === piece && alreadyRotated) continue;
      } else if (fromBoard) {
        if (occ === piece) {
          // Allow in-place facing rotation at most once per round (never after moving/placing)
          if (alreadyRotated) continue;
        } else if (occ) {
          const ownSummon = occ.kind === 'token' && occ.ownerUid === piece.uid;
          if (!ownSummon && (!srcRC || !ps._legal(occ, srcRC[0], srcRC[1]))) continue;
        }
      } else {
        // bench -> board: empty tile requires !boardFull; occupied chess tile allows swap even when full!
        if (!occ) {
          if (boardFull) continue;
        } else if (occ.kind !== 'chess') {
          if (boardFull) continue;
        }
      }
      placeTileMaskFlat[u * NUM_TILES + ti] = 1;
      anyTile = true;
    }
    if (anyTile) primaryMask[PLACE_BASE + u] = 1;
  }
}

function encodeWave(gd, roundIndex, own, waveObj, full, bucket, opts = {}) {
  // ---- Wave tokens (16x16) ----
  const isBossRound = Boolean(opts.isBossRound);
  const bossSide = opts.bossSide === 'R' ? 'R' : 'L';
  const modeKnown = gd.modeId === 'mode_multi_abyss' || /^mode_single_\d+$/.test(gd.modeId);
  const scale = (full || modeKnown) && typeof gd.enemyScale === 'function' ? gd.enemyScale(roundIndex) : null;
  const liveHpMul = Number(scale?.hpMul ?? 1.0);
  const liveAtkMul = Number(scale?.atkMul ?? 1.0);
  const liveSpdMul = Number(scale?.speedMul ?? 1.0);

  const routesArr = full && Array.isArray(waveObj?.routes) ? waveObj.routes : [];
  // In visible mode, read only player-visible preview fields (never hidden wave.spawns timing/mods/bounty).
  const spawnsArr = full
    ? (waveObj?.spawns ?? [])
    : (own.nextEnemies ?? []).map((s) => ({
        enemyKey: s.enemyKey,
        count: s.count,
        gate: s.gate,
        fly: s.fly,
        elite: s.elite,
        boss: s.boss,
        tag: s.tag,
        start: s.start,
      }));
  const wGroups = new Map();
  let totalSpawns = 0;
  let flyCount = 0;
  let eliteCount = 0;
  for (const s of spawnsArr) {
    if (!s || !s.enemyKey || s.tag === 'part') continue;
    const e = gd.enemy(s.enemyKey);
    const est = e?.stats || {};
    const cnt = Math.max(1, Number(s.count || 1));
    const rank = e?.rank ?? e?.levelType;
    const isFly = Boolean(s.fly || e?.isFlyEnemy || est.motion === 'FLY');
    const isBossUnit = Boolean(s.boss || rank === 'BOSS' || s.tag === 'boss');
    const isElite = Boolean(s.elite || rank === 'ELITE' || s.tag === 'elite' || isBossUnit);
    totalSpawns += cnt;
    if (isFly) flyCount += cnt;
    if (isElite) eliteCount += cnt;
    let gk;
    let tSpawn = 0;
    let startPt = [0, 0];
    if (full) {
      const rIdx = Number(s.routeIndex ?? 0);
      gk = `${s.enemyKey}|${rIdx}`;
      tSpawn = Number(s.time ?? s.t ?? 0);
      const rt = routesArr[rIdx];
      startPt = Array.isArray(rt?.start) ? rt.start : [0, 0];
    } else {
      const gateKey = s.gate === 'upper' ? 'upper' : 'lower';
      gk = `${s.enemyKey}|${gateKey}`;
      startPt = gateStartRC(gateKey, isBossRound, bossSide, isBossUnit ? s.start : null);
    }
    let g = wGroups.get(gk);
    if (!g) {
      g = {
        enemyKey: s.enemyKey,
        count: 0,
        hp: Number(est.maxHp || 1000) * liveHpMul * Number(full ? (s.mods?.hpMul ?? 1.0) : 1.0),
        atk: Number(est.atk || 200) * liveAtkMul * Number(full ? (s.mods?.atkMul ?? 1.0) : 1.0),
        def: Number(est.def || 0),
        res: Number(est.res || 0),
        spd: Number(est.moveSpeed || 1.0) * liveSpdMul * Number(full ? (s.mods?.speedMul ?? 1.0) : 1.0),
        isFly: isFly ? 1.0 : 0.0,
        isElite: isElite ? 1.0 : 0.0,
        isBoss: isBossUnit ? 1.0 : 0.0,
        isBounty: full && s.bounty ? 1.0 : 0.0,
        lpReduce: Number(est.lpr ?? est.lifePointReduce ?? 0),
        tMin: tSpawn,
        tMax: tSpawn,
        gateR: Number(startPt[0] || 0),
        gateC: Number(startPt[1] || 0),
      };
      wGroups.set(gk, g);
    }
    g.count += cnt;
    if (tSpawn < g.tMin) g.tMin = tSpawn;
    if (tSpawn > g.tMax) g.tMax = tSpawn;
  }
  const sortedWave = [...wGroups.values()]
    .sort((a, b) => b.isBoss - a.isBoss || b.hp * b.count - a.hp * a.count)
    .slice(0, NUM_WAVES);
  const waveTokens = [];
  const waveIds = [];
  const waveMask = [];
  for (let i = 0; i < NUM_WAVES; i++) {
    const g = sortedWave[i];
    if (!g) {
      waveTokens.push(new Array(WAVE_FEAT_DIM).fill(0.0));
      waveIds.push(0);
      waveMask.push(0);
      continue;
    }
    waveTokens.push([
      1.0,
      Math.min(2.0, g.count / 20.0),
      Math.min(5.0, Math.log1p(Math.max(0, g.hp)) / 14.0),
      Math.min(3.0, g.atk / 3000.0),
      Math.min(2.0, g.def / 2000.0),
      Math.min(1.0, g.res / 100.0),
      Math.min(2.0, g.spd / 2.0),
      g.isFly,
      g.isElite,
      g.isBoss,
      g.isBounty,
      Math.min(1.0, g.lpReduce / 10.0),
      Math.min(2.0, g.tMin / 60.0),
      Math.min(2.0, g.tMax / 60.0),
      Math.min(1.5, g.gateR / 15.0),
      Math.min(1.5, g.gateC / 20.0),
    ]);
    waveIds.push(bucket(g.enemyKey));
    waveMask.push(1);
  }

  return { liveHpMul, liveAtkMul, liveSpdMul, totalSpawns, flyCount, eliteCount, waveTokens, waveMask, waveIds };
}

function encodeTacticalObservation(pid, kind, mObj, context, views = null) {
  const { currentModeCfg, prepStepsBySeat, commandBlockedStateBySeat, bandMaskOverrideBySeat } = context;
  const ps = mObj.players.get(pid);
  const gd = ps?.gd || mObj.gd;
  const vocab = getCatalogVocab(gd);
  const pub = views?.public ?? mObj.publicView();
  const own = views?.own ?? ps.privateView();
  const digest = kind ? aiDigest(mObj, ps, kind, pub, own, null) : { actions: [] };
  const actions = digest.actions || [];
  // SP blocks Ready while a command replacement is pending, but aiDigest
  // omits these cards. Use the same public draft as the manual picker.
  const draft = kind === 'prep' && !ps._gate() ? own.commandDraft : null;
  const optionActions = draft?.cards?.length
    ? draft.cards.slice(0, NUM_CHOICES).map((card, idx) => ({
        intent: { t: 'g.commandChoice', choiceId: draft.id, idx }, text: card.effectId,
      }))
    : kind ? buildOptionIntents(kind, actions) : [];
  const profile = currentModeCfg?.teammate_visibility ?? visibility.default_mode;
  const isBlind = profile === 'blind';
  const full = profile === 'full';

  const roundIndex = Math.max(1, Number(mObj.round || 1));
  const bossRound = Math.max(1, Number(gd.bossRound || 14));
  const hiddenRound = Math.max(bossRound + 1, Number(gd.hiddenRound || 15));
  const isBossRound = roundIndex >= bossRound;
  const activeBossId =
    roundIndex >= hiddenRound
      ? (pub.hiddenBossId || mObj.hiddenBossId || pub.bossId || mObj.bossId)
      : (pub.bossId || mObj.bossId);
  const deployField = mObj.deployFieldOf(ps);
  const bossSide = deployField === 'bossR' ? 'R' : 'L';
  const deployMap = ps.deployMap();

  const waveObj = full ? mObj.wave || mObj.bossGroupOf?.(ps)?.wave : null;
  const { liveHpMul, liveAtkMul, liveSpdMul, totalSpawns, flyCount, eliteCount, waveTokens, waveMask, waveIds } =
    encodeWave(gd, roundIndex, own, waveObj, full, vocab.enemy, { isBossRound, bossSide });

  const slots = tacticalSlots(ps);
  const { benchSlots, boardSlots, boardPieces, boardCoords, equipSlots } = slots;
  // ---- Build exact primary_mask(128), place_tile_mask(18x36), equip_target_mask(5x18) ----
  const primaryMask = new Uint8Array(NUM_PRIMARY);
  const placeTileMaskFlat = new Uint8Array(NUM_PLACE_UNITS * NUM_TILES);
  const equipTargetMaskFlat = new Uint8Array(NUM_EQUIP * NUM_PLACE_UNITS);
  const prepSteps = prepStepsBySeat.get(pid) ?? 0;
  const canPrepAct = kind === 'prep' && !ps._gate();

  if (kind === 'band') {
    for (let i = 0; i < optionActions.length; i++) primaryMask[PICK_OPTION_BASE + i] = 1;
    // Optional training-time randomized band exploration (subset of K legal bands)
    const expProb = Number(currentModeCfg?.band_explore_prob || 0.0);
    const expK = Math.max(2, Number(currentModeCfg?.band_explore_k || 6));
    if (expProb > 0.0 && optionActions.length > expK) {
      let override = bandMaskOverrideBySeat.get(pid);
      if (!override) {
        const brng = makeRng((Number(mObj.seed || 1) * 2654435761 + Number(ps.seat || 0) * 9973) >>> 0);
        if (brng() < expProb) {
          const allIdx = Array.from({ length: optionActions.length }, (_, k) => k);
          for (let i = allIdx.length - 1; i > 0; i--) {
            const j = Math.floor(brng() * (i + 1));
            const tmp = allIdx[i];
            allIdx[i] = allIdx[j];
            allIdx[j] = tmp;
          }
          override = new Set(allIdx.slice(0, expK));
        } else {
          override = new Set();
        }
        bandMaskOverrideBySeat.set(pid, override);
      }
      if (override.size > 0) {
        for (let i = 0; i < optionActions.length; i++) {
          primaryMask[PICK_OPTION_BASE + i] = override.has(i) ? 1 : 0;
        }
      }
    }
  } else if (kind === 'card') {
    for (let i = 0; i < optionActions.length; i++) primaryMask[PICK_OPTION_BASE + i] = 1;
  } else if (kind === 'prep') {
    if (optionActions.length > 0) {
      for (let i = 0; i < optionActions.length; i++) primaryMask[PICK_OPTION_BASE + i] = 1;
    }
    if (canPrepAct && (views || optionActions.length === 0)) {
      if (!optionActions.length && actions.some((a) => a.intent?.t === 'g.buy' && a.intent.slot === NUM_SHOP)) {
        primaryMask[PICK_OPTION_BASE + EXTRA_SHOP_CHOICE] = 1;
      }
      fillPrepMasks(ps, own, slots, { primaryMask, placeTileMaskFlat, equipTargetMaskFlat }, views ? null : context);
      // Regulation command / active band skill
      const cmdV = ps.command ? commandView(ps) : null;
      if (cmdV && cmdV.ready && commandBlockedStateBySeat.get(pid) !== seatStateKey(ps, mObj.round)) {
        primaryMask[USE_COMMAND] = 1;
      }


    }
    if (own.canReady) {
      primaryMask[READY] = 1;
    }
  }
  if (!primaryMask.some((v) => v === 1)) {
    primaryMask[READY] = 1;
  }

  // ---- Stage geometry, special tiles, devices, routes, Boss zones ----
  const st = mObj.stage || gd.stage?.(mObj.stageId) || null;
  const stageRows = st && Array.isArray(st.rows) ? st.rows : null;
  const legend = st && st.tiles && typeof st.tiles === 'object' ? st.tiles : {};
  const stageDevices = Array.isArray(st?.devices) ? st.devices : [];
  const deviceOverrides = ps.deviceOverrides || {};

  let hasBlower = 0.0;
  let hasCannon = 0.0;
  let hasColdWind = 0.0;
  let hasMire = 0.0;
  let hasGrass = 0.0;
  let hasSpeedup = 0.0;
  let hasInfection = 0.0;
  const tileCrate = new Uint8Array(NUM_TILES);
  const tilePlat = new Uint8Array(NUM_TILES);
  const tileBlowerDx = new Float32Array(NUM_TILES);
  const tileBlowerDy = new Float32Array(NUM_TILES);

  for (const dev of stageDevices) {
    if (!dev) continue;
    const keyStr = String(dev.key || dev.tokenKey || '');
    const roleStr = String(dev.role || '');
    const active =
      dev.alias && Object.prototype.hasOwnProperty.call(deviceOverrides, dev.alias)
        ? Boolean(deviceOverrides[dev.alias])
        : !dev.hidden;
    if (!active) continue;
    if (roleStr === 'coldWind' || keyStr.includes('acblzd')) hasColdWind = 1.0;
    if (roleStr === 'mireController' || keyStr.includes('mire')) hasMire = 1.0;
    if (keyStr.includes('cnnon') || keyStr.includes('cannon')) hasCannon = 1.0;
    if (keyStr.includes('blower') || roleStr === 'blower') {
      hasBlower = 1.0;
      const [dr, dc] = dirVec(normDir(dev.dir || 'RIGHT'));
      const pos = Array.isArray(dev.pos) ? dev.pos : null;
      if (pos) {
        for (let ti = 0; ti < NUM_TILES; ti++) {
          const [r, c] = indexToRC(ti);
          const [sr, sc] = fieldTile(deployField, r, c);
          const sameLine =
            (dr === 0 && sr === pos[0] && (dc > 0 ? sc >= pos[1] : sc <= pos[1])) ||
            (dc === 0 && sc === pos[1] && (dr > 0 ? sr >= pos[0] : sr <= pos[0]));
          if (sameLine) {
            tileBlowerDx[ti] = dc * (deployField === 'bossR' ? -1 : 1);
            tileBlowerDy[ti] = dr;
          }
        }
      }
    }
    if (Array.isArray(dev.pos)) {
      for (let ti = 0; ti < NUM_TILES; ti++) {
        const [r, c] = indexToRC(ti);
        const [sr, sc] = fieldTile(deployField, r, c);
        if (sr === dev.pos[0] && sc === dev.pos[1]) {
          if (roleStr === 'crate' || roleStr === 'mound') tileCrate[ti] = 1;
          if (roleStr === 'platform' || roleStr === 'waterPlatform') tilePlat[ti] = 1;
        }
      }
    }
  }

  const groundFlow = new Float32Array(NUM_TILES);
  const flyFlow = new Float32Array(NUM_TILES);
  const routeProgSum = new Float32Array(NUM_TILES);
  const routeProgCnt = new Float32Array(NUM_TILES);
  const isGroundRoute = new Uint8Array(NUM_TILES);
  const isFlyRoute = new Uint8Array(NUM_TILES);
  const isBossBody = new Uint8Array(NUM_TILES);
  const isBossStrike = new Uint8Array(NUM_TILES);
  try {
    if (full) {
      const fm = fieldModel(mObj, ps, true);
      for (const rt of fm?.routes || []) {
        const tiles = rt.tiles || [];
        const len = Math.max(1, tiles.length - 1);
        const weight = Math.min(5.0, (Number(rt.n || 1) * Number(rt.hp || 1000)) / 50000.0);
        for (let i = 0; i < tiles.length; i++) {
          const [r, c] = parseKey(tiles[i]);
          const ti = tileIndex(r, c);
          if (ti < 0) continue;
          if (rt.fly) {
            isFlyRoute[ti] = 1;
            flyFlow[ti] += weight;
          } else {
            isGroundRoute[ti] = 1;
            groundFlow[ti] += weight;
          }
          routeProgSum[ti] += i / len;
          routeProgCnt[ti] += 1;
        }
      }
      if (fm?.lead?.tiles) {
        for (const k of fm.lead.tiles) {
          const [r, c] = parseKey(k);
          const ti = tileIndex(r, c);
          if (ti >= 0) isBossBody[ti] = 1;
        }
      }
      if (fm?.lead?.strike) {
        for (const k of fm.lead.strike) {
          const [r, c] = parseKey(k);
          const ti = tileIndex(r, c);
          if (ti >= 0) isBossStrike[ti] = 1;
        }
      }
    } else if (st) {
      // Plan-A visible routes & boss zones: computed strictly from static stage geometry,
      // visible enemy previews (gate, fly, count), and active public boss ID — zero wave.spawns access.
      const gpaths = st.groundPathsWithDevices || st.groundPaths || {};
      const pushVisibleRoute = (tilesRC, fly, weight) => {
        const ownTiles = [];
        for (const pt of tilesRC) {
          const [r, c] = boardTileOf(deployField, pt[0], pt[1]);
          if (r >= FIELD.r0 && r <= FIELD.r1 && c >= 0 && c <= FIELD.c1) ownTiles.push([r, c]);
        }
        if (ownTiles.length > 1) ownTiles.pop();
        if (!ownTiles.length) return;
        const denom = Math.max(1, ownTiles.length - 1);
        for (let i = 0; i < ownTiles.length; i++) {
          const ti = tileIndex(ownTiles[i][0], ownTiles[i][1]);
          if (ti < 0) continue;
          if (fly) {
            isFlyRoute[ti] = 1;
            flyFlow[ti] += weight;
          } else {
            isGroundRoute[ti] = 1;
            groundFlow[ti] += weight;
          }
          routeProgSum[ti] += i / denom;
          routeProgCnt[ti] += 1;
        }
      };
      const massByLane = new Map();
      let bossPreview = null;
      for (const s of own.nextEnemies || []) {
        if (!s || !s.enemyKey || s.tag === 'part') continue;
        const e = gd.enemy(s.enemyKey);
        const est = e?.stats || {};
        const rank = e?.rank ?? e?.levelType;
        const isBossUnit = Boolean(s.boss || rank === 'BOSS' || s.tag === 'boss');
        if (isBossUnit && !bossPreview) bossPreview = s;
        if (isBossUnit && SELF_BOUND_SET.has(s.enemyKey)) continue;
        const cnt = Math.max(1, Number(s.count || 1));
        const gateKey = s.gate === 'upper' ? 'upper' : 'lower';
        const isHover = HOVER_SET.has(s.enemyKey);
        const isFly = Boolean(s.fly || e?.isFlyEnemy || est.motion === 'FLY');
        const laneKey = `${gateKey}|${isFly && !isHover ? 'fly' : isHover ? 'hover' : 'ground'}`;
        const hp = isBossUnit ? 40000 : Number(est.maxHp || 1000) * liveHpMul;
        const nEff = isBossUnit ? 10 : cnt;
        massByLane.set(laneKey, (massByLane.get(laneKey) || 0) + nEff * hp);
      }
      let hasGround = false;
      for (const [laneKey, mass] of massByLane.entries()) {
        const [gateKey, kindKey] = laneKey.split('|');
        const weight = Math.min(5.0, mass / 50000.0);
        const path = staticVisiblePath(gpaths, deployField, gateKey, kindKey === 'fly');
        const isAir = kindKey !== 'ground';
        if (!isAir) hasGround = true;
        pushVisibleRoute(path, isAir, weight);
      }
      if (!hasGround && deployField === 'normal') {
        const fallbackW = Math.min(5.0, (3 * 3000) / 50000.0);
        pushVisibleRoute(staticVisiblePath(gpaths, 'normal', 'lower', false), false, fallbackW);
        pushVisibleRoute(staticVisiblePath(gpaths, 'normal', 'upper', false), false, fallbackW);
      }
      if (isBossRound) {
        const bossKey = bossPreview?.enemyKey || (activeBossId ? gd.boss?.(activeBossId)?.enemyKey : null);
        const bRec = bossKey ? gd.enemy(bossKey) : null;
        if (bossKey && bRec && SELF_BOUND_SET.has(bossKey)) {
          const start = gateStartRC('lower', true, bossSide, bossPreview?.start || [3, 10]);
          const area = normHitArea(bRec.hitArea);
          for (const k of bodyKeys({ x: start[1], y: start[0], hitArea: area, side: 'enemy' })) {
            const [r, c] = boardTileOf(deployField, Math.floor(k / SIM_COLS), k % SIM_COLS);
            const ti = tileIndex(r, c);
            if (ti >= 0) isBossBody[ti] = 1;
          }
          if (PLUS_STRIKE_SET.has(bossKey)) {
            const strike = Number(bRec.stats?.rangeRadius) || 0;
            if (strike > 0) {
              const [lr, lc] = boardTileOf(deployField, start[0], start[1]);
              for (let r = FIELD.r0; r <= FIELD.r1; r++) {
                for (let c = FIELD.c0; c <= FIELD.c1; c++) {
                  if ((r - lr) ** 2 + (c - lc) ** 2 <= strike ** 2 + 1e-9) {
                    const ti = tileIndex(r, c);
                    if (ti >= 0) isBossStrike[ti] = 1;
                  }
                }
              }
            }
          }
        }
      }
    }
  } catch {
    // Field model unavailable during band draft
  }

  const tileMeta = new Array(NUM_TILES);
  for (let ti = 0; ti < NUM_TILES; ti++) {
    const [r, c] = indexToRC(ti);
    const [sr, sc] = fieldTile(deployField, r, c);
    const line = stageRows && typeof stageRows[sr] === 'string' ? stageRows[sr] : null;
    const glyph = line ? line[sc] : null;
    const tdef = glyph != null && Object.prototype.hasOwnProperty.call(legend, glyph) ? legend[glyph] : null;
    const tKey = String(tdef?.tileKey || 'tile_forbidden');
    const spec = String(tdef?.special || '');
    const isInf = spec === 'infection' || tKey === 'tile_infection' ? 1.0 : 0.0;
    const isMire = spec === 'mire' || tKey === 'tile_mire' ? 1.0 : 0.0;
    const isGrass = spec === 'duelGrass' || tKey === 'tile_duel_grassland' ? 1.0 : 0.0;
    const isSpd = spec === 'speedup' || tKey === 'tile_speedup' ? 1.0 : 0.0;
    const isFence = tKey === 'tile_fence_bound' ? 1.0 : 0.0;
    if (isInf) hasInfection = 1.0;
    if (isMire) hasMire = 1.0;
    if (isGrass) hasGrass = 1.0;
    if (isSpd) hasSpeedup = 1.0;
    tileMeta[ti] = {
      r,
      c,
      tKey,
      depCls: deployMap.get(tileKey(r, c)) || null,
      isInf,
      isMire,
      isGrass,
      isSpd,
      isFence,
    };
  }

  // ---- Bonds, owned copies, teammate info ----
  const ownedBondMap = new Map();
  let totalLayers = 0;
  let activeLayers = 0;
  let maxBondTier = 0;
  for (const b of own.bonds || []) {
    if (!b?.bondId) continue;
    ownedBondMap.set(b.bondId, b);
    const l = Math.max(0, Number(b.layers || 0));
    totalLayers += l;
    if (Number(b.tier || 0) > 0) activeLayers += l;
    if (Number(b.tier || 0) > maxBondTier) maxBondTier = Number(b.tier || 0);
  }
  const disabledSet = resolveDisabledBonds(mObj, pub);
  // Count ONLY non-golden copies for 3-merge detection (matching live_observation.py and merge rules),
  // and separately track total pool copies held by the player (golden chess = 3, golden item = 2).
  const ownedBaseCounts = new Map();
  const ownHeldChess = new Map();
  const ownHeldItems = new Map();
  for (const p of [...benchSlots, ...boardSlots]) {
    if (!p) continue;
    if (p.kind === 'chess') {
      const b = gd.baseIdOf(p.id);
      const isGold = Boolean(gd.isGolden(p.id));
      if (!isGold) ownedBaseCounts.set(b, (ownedBaseCounts.get(b) || 0) + 1);
      ownHeldChess.set(b, (ownHeldChess.get(b) || 0) + (isGold ? 3 : 1));
    }
    for (const it of p.items || []) {
      const itId = typeof it === 'string' ? it : it?.id || '';
      if (!itId) continue;
      const ib = gd.baseIdOf(itId);
      ownHeldItems.set(ib, (ownHeldItems.get(ib) || 0) + (gd.isGolden(itId) ? 2 : 1));
    }
  }
  for (const it of equipSlots) {
    if (!it || it.kind !== 'item') continue;
    const ib = gd.baseIdOf(it.id);
    ownHeldItems.set(ib, (ownHeldItems.get(ib) || 0) + (gd.isGolden(it.id) ? 2 : 1));
  }

  // Teammates (full vs blind)
  const teammateTokens = [];
  const teammateIds = [];
  const teammateMask = [];
  const teammateBandIds = new Set();
  const teammateBaseCounts = new Map();
  const teammates = (pub.players || []).filter((p) => p.playerId !== pid).slice(0, NUM_TEAMMATES);
  for (let i = 0; i < NUM_TEAMMATES; i++) {
    const tm = teammates[i];
    if (!tm || isBlind) {
      teammateTokens.push(new Array(TEAMMATE_FEAT_DIM).fill(0.0));
      teammateIds.push(0);
      teammateMask.push(0);
      continue;
    }
    if (tm.bandId) teammateBandIds.add(String(tm.bandId));
    const tps = full ? mObj.players.get(tm.playerId) : null;
    const tBoard = tps ? [...tps.board.values()] : [];
    let tGolden = 0;
    let tHighTier = 0;
    for (const u of tBoard) {
      if (u.kind !== 'chess') continue;
      const b = gd.baseIdOf(u.id);
      teammateBaseCounts.set(b, (teammateBaseCounts.get(b) || 0) + 1);
      if (gd.isGolden(u.id)) tGolden++;
      if ((gd.tierOf(u.id) || 1) >= 4) tHighTier++;
    }
    const tBonds = tm.bonds || [];
    const topB = tBonds.slice().sort((a, b) => (b.tier || 0) - (a.tier || 0) || (b.count || 0) - (a.count || 0))[0];
    const tLayers = tBonds.reduce((acc, b) => acc + Number(b.layers || 0), 0);
    teammateTokens.push([
      1.0,
      tm.alive ? 1.0 : 0.0,
      Math.min(2.0, Number(tm.lp || 0) / 45.0),
      Number(tm.shopLevel || tps?.shop?.level || 1) / 6.0,
      tBoard.length / 8.0,
      tGolden / 8.0,
      tHighTier / 8.0,
      Math.min(1.0, Number(topB?.count || 0) / 10.0),
      Math.min(1.0, Number(topB?.tier || 0) / 4.0),
      symlog(Math.max(0, tLayers)) / LAYER_SYMLOG_SCALE,
      Math.min(3.0, Number(tm.stats?.bossDamage || 0) / 1_000_000.0),
      Math.min(3.0, Number(tm.stats?.dmgDealt || 0) / 1_000_000.0),
      tm.bandId === 'band_sarkazb' ? 1.0 : 0.0,
      tm.bandId === 'band_amedic' ? 1.0 : 0.0,
      tm.bandId === 'band_ioleta' ? 1.0 : 0.0,
      tm.bandId === 'band_mech' ? 1.0 : 0.0,
      tm.bandId === 'band_bonus' ? 1.0 : 0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    teammateIds.push(full && tm.bandId ? vocab.band(tm.bandId) : vocab.bond(topB?.bondId));
    teammateMask.push(1);
  }

  // ---- Unit tokens (23x44) + live ally tile coverage from boardSlots ----
  const occPresent = new Uint8Array(NUM_TILES);
  const occBlocker = new Uint8Array(NUM_TILES);
  const occHealer = new Uint8Array(NUM_TILES);
  const occGolden = new Uint8Array(NUM_TILES);
  const allyDpsCover = new Float32Array(NUM_TILES);
  const allyAirCover = new Float32Array(NUM_TILES);
  const allyHealCover = new Float32Array(NUM_TILES);

  const unitTokens = [];
  const unitIds = [];
  const unitItemIds = [];
  const unitMask = [];

  const encodeUnitSlot = (p, areaCode, rc) => {
    if (!p) {
      unitTokens.push(new Array(UNIT_FEAT_DIM).fill(0.0));
      unitIds.push(0);
      unitItemIds.push([0, 0, 0, 0]);
      unitMask.push(0);
      return;
    }
    const isChess = p.kind === 'chess';
    const isToken = p.kind === 'token';
    const rec = resolvePieceRec(gd, ps, p);
    const stats = rec?.stats || {};
    const base = isChess ? gd.baseIdOf(p.id) : p.id;
    const rs = isChess || isToken ? rangeSummary(rec) : { grid: [], size: 0, fwd: 0, back: 0, side: 0, selfOnly: 0 };
    const dir = areaCode === 1 ? normDir(pieceDir(p)) : 'RIGHT';
    const r = rc ? rc[0] : FIELD.r0;
    const c = rc ? rc[1] : FIELD.c0;
    const ti = areaCode === 1 ? tileIndex(r, c) : -1;
    const tm = ti >= 0 ? tileMeta[ti] : null;
    const blocker = isBlockerRec(rec);
    const healer = isHealerRec(rec);
    const airHit = hitsFlyRec(rec);
    const golden = Boolean(rec?.isGolden);

    const itemsArr = Array.isArray(p.items) ? p.items : [];
    let itemAtk = 0;
    let itemHp = 0;
    let itemAspd = 0;
    let itemDef = 0;
    let itemRes = 0;
    let itemGrantBond = 0;
    const hashedItems = [0, 0, 0, 0];
    for (let k = 0; k < itemsArr.length; k++) {
      const itId = typeof itemsArr[k] === 'string' ? itemsArr[k] : itemsArr[k]?.id || '';
      if (k < MAX_UNIT_ITEMS) hashedItems[k] = vocab.item(itId);
      const irec = gd.item(itId);
      const delta = extractItemStatDelta(irec, stats);
      itemAtk += delta.atk;
      itemHp += delta.hp;
      itemAspd += delta.aspd;
      itemDef += delta.def;
      itemRes += delta.res;
      if (irec?.giveBondId || irec?.canGiveBond) itemGrantBond = 1.0;
    }
    const atkVal = Math.max(0, (Number(stats.atk || 0) + itemAtk) * Math.max(0.2, 1.0 + itemAspd / 100.0));
    const batVal = Math.max(0.2, Number(stats.bat || 1.0));
    const approxDps = atkVal / batVal / 1000.0;

    if (areaCode === 1 && ti >= 0) {
      occPresent[ti] = 1;
      if (blocker) occBlocker[ti] = 1;
      if (healer) occHealer[ti] = 1;
      if (golden) occGolden[ti] = 1;
      for (const pt of rs.grid) {
        if (!Array.isArray(pt) || pt.length < 2) continue;
        const [dr, dc] = rotateOffset(Number(pt[0]) || 0, Number(pt[1]) || 0, dir);
        const covIdx = tileIndex(r + dr, c + dc);
        if (covIdx < 0) continue;
        if (healer) allyHealCover[covIdx] += 1.0;
        else {
          allyDpsCover[covIdx] += approxDps;
          if (airHit) allyAirCover[covIdx] += approxDps;
        }
      }
    }

    const bonds = rec?.bonds || [];
    const bondHits = bonds.reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0);
    const maxSlots = gd.equipSlots(p.id);

    unitTokens.push([
      1.0,
      areaCode === 0 ? 1.0 : 0.0,
      areaCode === 1 ? 1.0 : 0.0,
      areaCode === 2 ? 1.0 : 0.0,
      isChess ? 1.0 : isToken ? 0.5 : 0.0,
      Number(isChess ? gd.tierOf(p.id) || 1 : p.kind === 'item' ? rec?.tier || 1 : 1) / 6.0,
      golden ? 1.0 : 0.0,
      Math.min(1.0, itemsArr.length / maxSlots),
      maxSlots / 4.0,
      areaCode === 1 ? (r - FIELD.r0) / 3.0 : 0.0,
      areaCode === 1 ? (c - FIELD.c0) / 8.0 : 0.0,
      areaCode === 1 && dir === 'RIGHT' ? 1.0 : 0.0,
      areaCode === 1 && dir === 'UP' ? 1.0 : 0.0,
      areaCode === 1 && dir === 'DOWN' ? 1.0 : 0.0,
      areaCode === 1 && dir === 'LEFT' ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      airHit ? 1.0 : 0.0,
      rec?.dmgType === 'arts' ? 1.0 : 0.0,
      healer ? 1.0 : 0.0,
      Math.min(3.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(3.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.res || 0) / 100.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      Math.min(2.0, batVal / 2.0),
      Math.min(2.0, rs.size / 20.0),
      Math.min(1.5, rs.fwd / 5.0),
      Math.min(1.5, rs.back / 3.0),
      Math.min(1.5, rs.side / 3.0),
      rs.selfOnly,
      canHighGroundRec(rec) ? 1.0 : 0.0,
      symlog(Math.max(0, bondHits)) / BOND_HITS_SYMLOG_SCALE,
      Math.min(1.0, (ownedBaseCounts.get(base) || 0) / 3.0),
      symlog(itemAtk) / 7.0,
      symlog(itemHp) / 8.0,
      symlog(itemAspd) / 4.0,
      symlog(itemDef) / 6.0,
      itemGrantBond,
      tm ? tm.isInf : 0.0,
      tm ? tm.isMire : 0.0,
      tm ? tm.isGrass : 0.0,
      tm ? tm.isSpd : 0.0,
      ti >= 0 && isGroundRoute[ti] ? 1.0 : 0.0,
    ]);
    unitIds.push(isChess ? vocab.chess(base) : isToken ? vocab.token(p.id) : vocab.item(p.id));
    unitItemIds.push(hashedItems);
    unitMask.push(1);
  };

  for (let i = 0; i < NUM_BENCH; i++) encodeUnitSlot(benchSlots[i], 0, null);
  for (let i = 0; i < NUM_BOARD; i++) encodeUnitSlot(boardSlots[i], 1, boardCoords[i]);
  for (let i = 0; i < NUM_EQUIP; i++) encodeUnitSlot(equipSlots[i], 2, null);

  // ---- Tile tokens (36x28) ----
  const tileTokens = [];
  const tileIds = [];
  for (let ti = 0; ti < NUM_TILES; ti++) {
    const tm = tileMeta[ti];
    const prog = routeProgCnt[ti] > 0 ? routeProgSum[ti] / routeProgCnt[ti] : 0.0;
    tileTokens.push([
      (tm.r - FIELD.r0) / 3.0,
      (tm.c - FIELD.c0) / 8.0,
      tm.depCls === 'melee' ? 1.0 : 0.0,
      tm.depCls === 'ranged' ? 1.0 : 0.0,
      tm.depCls == null ? 1.0 : 0.0,
      tm.isInf,
      tm.isMire,
      tm.isGrass,
      tm.isSpd,
      tm.isFence,
      tileCrate[ti] ? 1.0 : 0.0,
      tilePlat[ti] ? 1.0 : 0.0,
      tileBlowerDx[ti],
      tileBlowerDy[ti],
      isGroundRoute[ti] ? 1.0 : 0.0,
      isFlyRoute[ti] ? 1.0 : 0.0,
      Math.min(5.0, groundFlow[ti]),
      Math.min(5.0, flyFlow[ti]),
      prog,
      isBossBody[ti] ? 1.0 : 0.0,
      isBossStrike[ti] ? 1.0 : 0.0,
      occPresent[ti] ? 1.0 : 0.0,
      occBlocker[ti] ? 1.0 : 0.0,
      occHealer[ti] ? 1.0 : 0.0,
      occGolden[ti] ? 1.0 : 0.0,
      symlog(Math.max(0, allyDpsCover[ti])),
      symlog(Math.max(0, allyAirCover[ti])),
      Math.min(1.0, allyHealCover[ti] / 3.0),
    ]);
    tileIds.push(vocab.tile(tm.tKey));
  }

  // ---- Bond tokens (26x18) ----
  const allBondIds = [...(gd.bondIds || [])].slice(0, NUM_BONDS);
  const bondTokens = [];
  const bondIds = [];
  const bondMask = [];
  for (let i = 0; i < NUM_BONDS; i++) {
    const bId = allBondIds[i];
    if (!bId) {
      bondTokens.push(new Array(BOND_FEAT_DIM).fill(0.0));
      bondIds.push(0);
      bondMask.push(0);
      continue;
    }
    const def = gd.bond(bId) || {};
    const cur = ownedBondMap.get(bId) || {};
    const cnt = Number(cur.count || 0);
    const tier = Number(cur.tier || 0);
    const layers = Number(cur.layers || 0);
    const thresholds = Array.isArray(def.thresholds) ? def.thresholds : [];
    const nextThresh = thresholds.find((th) => th > cnt) ?? 0;
    const gap = nextThresh > 0 ? nextThresh - cnt : 0;
    const maxReached = thresholds.length > 0 && cnt >= thresholds[thresholds.length - 1] ? 1.0 : 0.0;
    const layersSymlog = symlog(Math.max(0, layers)) / LAYER_SYMLOG_SCALE;
    bondTokens.push([
      1.0,
      Math.min(1.0, cnt / 10.0),
      Math.min(1.0, tier / 4.0),
      layersSymlog,
      nextThresh / 10.0,
      gap / 10.0,
      maxReached,
      disabledSet.has(bId) ? 1.0 : 0.0,
      def.isCore ? 1.0 : 0.0,
      def.isFaction ? 1.0 : 0.0,
      tier > 0 ? 1.0 : 0.0,
      cnt > 0 ? 1.0 : 0.0,
      Math.min(1.0, thresholds.length / 4.0),
      tier > 0 ? layersSymlog : 0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    bondIds.push(vocab.bond(bId));
    bondMask.push(1);
  }

  // ---- Shop tokens (5x28) ----
  const shopTokens = [];
  const shopIds = [];
  const shopMask = [];
  for (let i = 0; i < NUM_SHOP; i++) {
    const s = own.shop?.slots?.[i];
    if (!s || s.sold) {
      shopTokens.push(new Array(SHOP_FEAT_DIM).fill(0.0));
      shopIds.push(0);
      shopMask.push(0);
      continue;
    }
    const isChess = s.kind === 'chess';
    const rec = resolvePieceRec(gd, ps, { kind: s.kind, id: s.id }) || (isChess ? gd.chess(s.id) : gd.item(s.id));
    const stats = rec?.stats || {};
    const base = isChess ? gd.baseIdOf(s.id) : s.id;
    const bonds = rec?.bonds || [];
    const ownedCopies = ownedBaseCounts.get(base) || 0;
    const mateCopies = isBlind ? 0 : teammateBaseCounts.get(base) || 0;
    const bondHits = bonds.reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0);
    let poolLeft = 0;
    if (full) {
      if (isChess) {
        poolLeft = mObj.pool?.has?.(base)
          ? Number(mObj.pool.left(base))
          : ps.diyStock?.has?.(base)
            ? Number(ps.diyStock.left(base))
            : 0;
      } else {
        const il = mObj.itemPool?.left?.(s.id);
        poolLeft = Number.isFinite(il) ? Number(il) : 0;
      }
    } else if (isChess) {
      const cap = typeof gd.poolCopies === 'function' ? Number(gd.poolCopies(base) || 0) : 0;
      poolLeft = Math.max(0, cap - (ownHeldChess.get(base) || 0));
    } else {
      const icap = typeof gd.itemPoolCopies === 'function' ? gd.itemPoolCopies(s.id) : null;
      poolLeft = icap != null ? Math.max(0, Number(icap) - (ownHeldItems.get(gd.baseIdOf(s.id)) || 0)) : 0;
    }
    shopTokens.push([
      1.0,
      isChess ? 1.0 : 0.0,
      isChess ? 0.0 : 1.0,
      Number(s.price || 0) / 10.0,
      Number(isChess ? gd.tierOf(s.id) || 1 : rec?.tier || 1) / 6.0,
      s.frozen ? 1.0 : 0.0,
      s.price <= own.funds ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      hitsFlyRec(rec) ? 1.0 : 0.0,
      rec?.dmgType === 'arts' ? 1.0 : 0.0,
      isHealerRec(rec) ? 1.0 : 0.0,
      Math.min(2.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(2.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.res || 0) / 100.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      Math.min(2.0, Number(stats.bat || 1.0) / 2.0),
      Math.min(1.0, ownedCopies / 3.0),
      ownedCopies === 2 ? 1.0 : 0.0,
      symlog(Math.max(0, bondHits)) / BOND_HITS_SYMLOG_SCALE,
      0.0,
      bonds.length / 4.0,
      Math.min(1.0, poolLeft / 12.0),
      rec?.giveBondId || rec?.canGiveBond ? 1.0 : 0.0,
      Math.min(1.0, mateCopies / 6.0),
      primaryMask[BUY_BASE + i],
      0.0,
    ]);
    shopIds.push(isChess ? vocab.chess(base) : vocab.item(s.id));
    shopMask.push(1);
  }

  // ---- Choice tokens (64x24) ----
  const teammateHasGoliath = !isBlind && teammateBandIds.has('band_sarkazb');
  const teammateHasTouch = !isBlind && teammateBandIds.has('band_amedic');
  const choiceTokens = [];
  const choiceIds = [];
  const choiceMask = [];
  for (let i = 0; i < NUM_CHOICES; i++) {
    const act = optionActions[i];
    const extra = i === EXTRA_SHOP_CHOICE && kind === 'prep' && !optionActions.length && own.shop?.slots?.[NUM_SHOP];
    if (extra && !extra.sold) {
      const token = new Array(CHOICE_FEAT_DIM).fill(0);
      token[0] = 1;
      token[10] = extra.price / 10;
      token[11] = (gd.item(extra.id)?.tier || 1) / 6;
      token[18] = primaryMask[PICK_OPTION_BASE + i];
      token[19] = 1.0;
      choiceTokens.push(token);
      choiceIds.push(vocab.item(extra.id));
      choiceMask.push(1);
      continue;
    }
    if (!act) {
      choiceTokens.push(new Array(CHOICE_FEAT_DIM).fill(0.0));
      choiceIds.push(0);
      choiceMask.push(0);
      continue;
    }
    const intent = act.intent || {};
    const t = intent.t || '';
    const isBand = t === 'g.band';
    const bandRec = isBand && intent.bandId ? gd.band(intent.bandId) : null;
    const card =
      kind === 'card'
        ? pub.sp?.cards?.find((c) => c.idx === intent.idx)
        : t === 'g.commandChoice' ? draft?.cards?.[intent.idx] : own.personalChoice?.cards?.[intent.idx];
    const rewardSlot = t === 'g.reward' ? own.shop?.rewardOffer?.slots?.[intent.idx] : null;
    const entityKey = intent.bandId || rewardSlot?.id || card?.effectId || card?.id || act.text || act.id;
    const bandBonds = bandRec?.bondIds || [];
    const bandDisabled = bandBonds.some((b) => disabledSet.has(b)) ? 1.0 : 0.0;
    const synergyFlag =
      !isBlind && isBand && intent.bandId === 'band_amedic' && teammateHasGoliath && !teammateHasTouch
        ? 1.0
        : 0.0;
    const takenFlag = !isBlind && isBand && teammateBandIds.has(String(intent.bandId)) ? 1.0 : 0.0;
    const isItemReward = Boolean(rewardSlot && rewardSlot.kind === 'item');
    const isItemCard = Boolean(card && card.kind === 'item');
    const isItemChoice = isItemReward || isItemCard;
    let rewardMerge = 0.0;
    let rewardBondHits = 0.0;
    if (rewardSlot?.id && !isItemReward) {
      const rBase = gd.baseIdOf(rewardSlot.id);
      if ((ownedBaseCounts.get(rBase) || 0) === 2) rewardMerge = 1.0;
      const rRec = gd.chess(rewardSlot.id);
      const rHits = (rRec?.bonds || []).reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0);
      rewardBondHits = symlog(Math.max(0, rHits)) / BOND_HITS_SYMLOG_SCALE;
    }
    choiceTokens.push([
      1.0,
      isBand ? 1.0 : 0.0,
      t === 'g.choice' && kind === 'card' ? 1.0 : 0.0,
      t === 'g.reward' ? 1.0 : 0.0,
      t === 'g.choice' && kind === 'prep' ? 1.0 : 0.0,
      t === 'g.offer' ? 1.0 : 0.0,
      t === 'g.commandChoice' ? 1.0 : 0.0,
      bandRec ? Math.min(1.5, Number(bandRec.totalHp || 28) / 45.0) : 0.0,
      bandRec?.skills?.length ? 1.0 : 0.0,
      bandDisabled,
      Number(card?.price || 0) / 10.0,
      // The public slot has an ID. The offer's target tier can differ from
      // the actual roll when stock runs out or an effect mixes tiers.
      Number(mObj[Symbol.for('ash.arena.s01')]
        ? (card?.tier || rewardSlot?.tier || 1)
        : rewardSlot?.id
          ? (isItemReward ? (gd.item(rewardSlot.id)?.tier || 1) : gd.tierOf(rewardSlot.id))
          : (isItemCard ? (gd.item(card.id)?.tier || card?.tier || 1) : (card?.tier || 1))) / 6.0,
      Number(card?.killChance ?? 0.5),
      card?.kind === 'bounty' ? 1.0 : 0.0,
      rewardMerge,
      rewardBondHits,
      synergyFlag,
      takenFlag,
      primaryMask[PICK_OPTION_BASE + i],
      isItemChoice ? 1.0 : 0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    const choiceEncId = isBand
      ? vocab.band(intent.bandId)
      : isItemChoice
        ? vocab.item(rewardSlot?.id || card?.id || entityKey)
        : t === 'g.reward' && rewardSlot?.id
          ? vocab.chess(gd.baseIdOf(rewardSlot.id))
          : vocab.card(entityKey);
    choiceIds.push(choiceEncId);
    choiceMask.push(1);
  }

  // ---- Global vec (64) & Global IDs (4) ----
  const alivePlayers = !full ? (pub.players || []).filter(p => p.alive) : typeof mObj.alivePlayers === 'function' ? mObj.alivePlayers() : [];
  const teamHpTotal = isBlind
    ? 0
    : alivePlayers.reduce((acc, p) => acc + Math.max(0, Number(p?.lp || 0)), 0);
  const cmdV = ps.command ? commandView(ps) : null;
  const factionSet = new Set((pub.factions || mObj.factions || []).map(String));
  const spawnDenom = Math.max(1, totalSpawns);
  const boardCount = boardPieces.length;
  const benchCount = benchSlots.filter(Boolean).length;
  const equipCount = equipSlots.filter(Boolean).length;

  const globalIds = [
    vocab.stage(mObj.stageId),
    vocab.boss(activeBossId),
    vocab.band(own.bandId),
    vocab.card(cmdV?.effectId || ''),
  ];
  const globalVec = [
    roundIndex / 15.0,
    isBossRound ? 1.0 : 0.0,
    mObj.difficulty === 'ABYSS' ? 1.0 : 0.0,
    mObj.mode === 'coop' ? 1.0 : 0.0,
    kind === 'band' ? 1.0 : 0.0,
    kind === 'card' ? 1.0 : 0.0,
    kind === 'prep' ? 1.0 : 0.0,
    bossSide === 'R' ? 1.0 : 0.0,
    Math.min(1.0, (isBlind ? Number(ps.alive) : alivePlayers.length) / 4.0),
    0.0,
    symlog(Math.max(0, Number(own.funds || 0))) / FUNDS_SYMLOG_SCALE,
    Number(own.shop?.level || 1) / 6.0,
    Math.min(2.0, Number(own.shop?.upgradePrice || 0) / 15.0),
    Number(own.shop?.refreshPrice ?? 1) / 5.0,
    own.shop?.frozen ? 1.0 : 0.0,
    own.bandId === 'band_cannot' ? 1.0 : 0.0,
    Math.min(2.0, Math.max(0, Number(ps.lp || 0)) / 45.0),
    Math.min(2.0, teamHpTotal / 180.0),
    Math.min(1.0, Number(own.pendingLp || 0) / 10.0),
    boardCount / 8.0,
    Number(ps.deployCap || 8) / 8.0,
    benchCount / 10.0,
    equipCount / 5.0,
    Math.min(1.0, Number(own.stashCount || 0) / 5.0),
    Math.min(1.0, roundIndex / bossRound),
    Math.min(3.0, liveHpMul / 5.0),
    Math.min(3.0, liveAtkMul / 3.0),
    liveSpdMul / 1.5,
    prepSteps / STEP_FEATURE_SCALE,
    primaryMask[USE_COMMAND],
    optionActions.length > 0 ? 1.0 : 0.0,
    own.shop?.rewardOffer ? 1.0 : 0.0,
    Math.min(1.0, (own.bonds || []).filter((b) => (b.tier || 0) > 0).length / 10.0),
    maxBondTier / 4.0,
    symlog(Math.max(0, totalLayers)) / LAYER_SYMLOG_SCALE,
    Math.min(1.0, Number(cmdV?.cooldown || 0) / 5.0),
    ...FACTION_KEYS.map((fk) => (factionSet.has(fk) ? 1.0 : 0.0)),
    Math.min(2.0, totalSpawns / 40.0),
    flyCount / spawnDenom,
    eliteCount / spawnDenom,
    hasBlower,
    hasCannon,
    hasColdWind,
    hasMire,
    hasGrass,
    hasSpeedup,
    hasInfection,
    symlog(Math.max(0, activeLayers)) / LAYER_SYMLOG_SCALE,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ];
  while (globalVec.length < GLOBAL_DIM) globalVec.push(0.0);
  if (globalVec.length > GLOBAL_DIM) globalVec.length = GLOBAL_DIM;

  const meta = {
    options: optionActions,
    benchSlots,
    boardSlots,
    equipSlots,
    primaryMask,
    placeTileMaskFlat,
    equipTargetMaskFlat,
  };

  const binBuf = packTacticalBinary({
    globalVec,
    tileTokens,
    bondTokens,
    shopTokens,
    unitTokens,
    choiceTokens,
    teammateTokens,
    waveTokens,
    globalIds,
    tileIds,
    bondIds,
    shopIds,
    unitIds,
    unitItemIds,
    choiceIds,
    teammateIds,
    waveIds,
    bondMask,
    shopMask,
    unitMask,
    choiceMask,
    teammateMask,
    waveMask,
    primaryMask,
    placeTileMaskFlat,
    equipTargetMaskFlat,
  });
  if (!full) projectVisible(binBuf);
  return { binBuf, meta, primaryMask, placeTileMaskFlat, equipTargetMaskFlat, optionActions };
}

// Float section of the packed contract, in wire order. Apply the same projection on import.
const floatLayout = [
  ['global_vec', 1, GLOBAL_DIM], ['tile_tokens', NUM_TILES, TILE_FEAT_DIM],
  ['bond_tokens', NUM_BONDS, BOND_FEAT_DIM], ['shop_tokens', NUM_SHOP, SHOP_FEAT_DIM],
  ['unit_tokens', NUM_UNITS, UNIT_FEAT_DIM], ['choice_tokens', NUM_CHOICES, CHOICE_FEAT_DIM],
  ['teammate_tokens', NUM_TEAMMATES, TEAMMATE_FEAT_DIM], ['wave_tokens', NUM_WAVES, WAVE_FEAT_DIM],
];
function projectVisible(raw) {
  let offset = 0;
  for (const [name, rows, width] of floatLayout) {
    const columns = visibility.hidden_columns[name];
    for (let row = 0; row < rows; row++) {
      for (const col of columns) raw.writeFloatLE(0, 4 * (offset + col));
      offset += width;
    }
  }
  raw.writeInt32LE(0, 4 * (F32_COUNT + 3));
}

export function projectRecordedVisibility(raw, state, gd, pid) {
  const vocab = getCatalogVocab(gd);
  const roundIndex = Math.max(1, state.round);
  const bossRound = Math.max(1, Number(gd.bossRound || 14));
  const hiddenRound = Math.max(bossRound + 1, Number(gd.hiddenRound || 15));
  const isBossRound = roundIndex >= bossRound;
  const activeBossId =
    roundIndex >= hiddenRound
      ? (state.public?.hiddenBossId || state.public?.bossId)
      : state.public?.bossId;
  const { waveTokens, waveMask, waveIds, flyCount, eliteCount, totalSpawns, liveHpMul, liveAtkMul, liveSpdMul } =
    encodeWave(gd, roundIndex, state.own, null, false, vocab.enemy, { isBossRound, bossSide: 'L' });
  const waveOffset = F32_COUNT - NUM_WAVES * WAVE_FEAT_DIM;
  for (let i = 0; i < NUM_WAVES; i++) {
    for (let j = 0; j < WAVE_FEAT_DIM; j++) raw.writeFloatLE(waveTokens[i][j], 4 * (waveOffset + i * WAVE_FEAT_DIM + j));
    raw.writeInt32LE(waveIds[i], 4 * (F32_COUNT + I32_COUNT - NUM_WAVES + i));
    raw[4 * (F32_COUNT + I32_COUNT) + NUM_BONDS + NUM_SHOP + NUM_UNITS + NUM_CHOICES + NUM_TEAMMATES + i] = waveMask[i];
  }
  raw.writeInt32LE(vocab.boss(activeBossId), 4 * (F32_COUNT + 1));
  raw.writeFloatLE(Math.min(3, liveHpMul / 5), 25 * 4);
  raw.writeFloatLE(Math.min(3, liveAtkMul / 3), 26 * 4);
  raw.writeFloatLE(liveSpdMul / 1.5, 27 * 4);
  raw.writeFloatLE(Math.min(2, totalSpawns / 40), 44 * 4);
  raw.writeFloatLE(flyCount / Math.max(1, totalSpawns), 45 * 4);
  raw.writeFloatLE(eliteCount / Math.max(1, totalSpawns), 46 * 4);
  const mates = state.public.players.filter(p => p.playerId !== pid).slice(0, NUM_TEAMMATES);
  for (let i = 0; i < NUM_TEAMMATES; i++) {
    const bonds = [...(mates[i]?.bonds ?? [])].sort((a,b) => b.tier - a.tier || b.count - a.count);
    raw.writeInt32LE(vocab.bond(bonds[0]?.bondId), 4 * (F32_COUNT + I32_COUNT - NUM_WAVES - NUM_TEAMMATES + i));
  }
  projectVisible(raw);
}

// Some legality bits are also visible as policy features.
export function clearPrepFeature(raw, primary) {
  const shopStart = GLOBAL_DIM + NUM_TILES * TILE_FEAT_DIM + NUM_BONDS * BOND_FEAT_DIM;
  if (primary < NUM_SHOP) {
    raw.writeFloatLE(0, 4 * (shopStart + primary * SHOP_FEAT_DIM + 26));
  } else if (primary === USE_COMMAND) {
    raw.writeFloatLE(0, 4 * 29);
  } else if (primary >= PICK_OPTION_BASE) {
    const choices = shopStart + NUM_SHOP * SHOP_FEAT_DIM + NUM_UNITS * UNIT_FEAT_DIM;
    raw.writeFloatLE(0, 4 * (choices + (primary - PICK_OPTION_BASE) * CHOICE_FEAT_DIM + 18));
  }
}

// Update the action-dependent feature columns alongside the packed masks in v1 journals.
export function restorePrepMasks(raw, ps, state) {
  if (raw.length !== TACTICAL_BIN_BYTES) throw new Error('invalid tactical observation width');
  const equipTargetMaskFlat = raw.subarray(-NUM_EQUIP * NUM_PLACE_UNITS);
  const placeTileMaskFlat = raw.subarray(-(NUM_EQUIP + NUM_TILES) * NUM_PLACE_UNITS, -equipTargetMaskFlat.length);
  const start = raw.length - placeTileMaskFlat.length - equipTargetMaskFlat.length - NUM_PRIMARY;
  const primaryMask = raw.subarray(start, start + NUM_PRIMARY);
  const masks = { primaryMask, placeTileMaskFlat, equipTargetMaskFlat };
  const slots = tacticalSlots(ps);
  const map = new Map();
  for (let ti = 0; ti < NUM_TILES; ti++) {
    const off = 4 * (GLOBAL_DIM + ti * TILE_FEAT_DIM + 2);
    const cls = raw.readFloatLE(off) ? 'melee' : raw.readFloatLE(off + 4) ? 'ranged' : null;
    if (cls) map.set(tileKey(...indexToRC(ti)), cls);
  }
  ps.deployMap = () => map;
  fillPrepMasks(ps, state.own, slots, masks, null);
  const shopStart = GLOBAL_DIM + NUM_TILES * TILE_FEAT_DIM + NUM_BONDS * BOND_FEAT_DIM;
  for (let i = 0; i < NUM_SHOP; i++) raw.writeFloatLE(primaryMask[i], 4 * (shopStart + i * SHOP_FEAT_DIM + 26));
  const extra = state.own.shop.slots[NUM_SHOP];
  // global_vec[30] records whether the dialog occupies the choice bank.
  if (!raw.readFloatLE(30 * 4) && extra && !extra.sold) {
    const p = PICK_OPTION_BASE + EXTRA_SHOP_CHOICE;
    primaryMask[p] = Number(extra.price <= state.own.funds && ps.handSlot(extra.kind) >= 0);
    const off = shopStart + NUM_SHOP * SHOP_FEAT_DIM + NUM_UNITS * UNIT_FEAT_DIM + EXTRA_SHOP_CHOICE * CHOICE_FEAT_DIM;
    raw.writeFloatLE(primaryMask[p], 4 * (off + 18));
  }
  return { ...slots, ...masks, options: [] };
}

function mapBotIntentToTacticalTuple(pid, kind, intent, meta) {
  const t = intent?.t;
  if (!t || !meta) return null;
  if (t === 'g.buy' && Number.isInteger(intent.slot)) {
    if (intent.slot < 0 || intent.slot > NUM_SHOP) return null;
    const p = intent.slot === NUM_SHOP ? PICK_OPTION_BASE + EXTRA_SHOP_CHOICE : BUY_BASE + intent.slot;
    return meta.primaryMask[p] ? [p, 0, 0] : null;
  }
  if (t === 'g.refresh') return meta.primaryMask[REFRESH] ? [REFRESH, 0, 0] : null;
  if (t === 'g.levelUp') return meta.primaryMask[UPGRADE] ? [UPGRADE, 0, 0] : null;
  if (t === 'g.freeze') return meta.primaryMask[FREEZE] ? [FREEZE, 0, 0] : null;
  if (t === 'g.ready') return meta.primaryMask[READY] ? [READY, 0, 0] : null;
  if (t === 'g.sell' && intent.uid != null) {
    const bi = meta.benchSlots.findIndex((x) => x && x.uid === intent.uid);
    if (bi >= 0 && meta.primaryMask[SELL_BENCH_BASE + bi]) return [SELL_BENCH_BASE + bi, 0, 0];
    const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.uid);
    if (bo >= 0 && meta.primaryMask[SELL_BOARD_BASE + bo]) return [SELL_BOARD_BASE + bo, 0, 0];
    return null;
  }
  if (t === 'g.destroy' && intent.uid != null) {
    const ei = meta.equipSlots.findIndex((x) => x && x.uid === intent.uid);
    if (ei >= 0 && meta.primaryMask[DESTROY_EQUIP_BASE + ei]) return [DESTROY_EQUIP_BASE + ei, 0, 0];
    return null;
  }
  if (t === 'g.equip' && intent.itemUid != null && intent.targetUid != null) {
    const ei = meta.equipSlots.findIndex((x) => x && x.uid === intent.itemUid);
    if (ei < 0) return null;
    let u = meta.benchSlots.findIndex((x) => x && x.uid === intent.targetUid);
    if (u < 0) {
      const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.targetUid);
      if (bo >= 0) u = NUM_BENCH + bo;
    }
    if (u >= 0 && meta.primaryMask[EQUIP_BASE + ei] && meta.equipTargetMaskFlat[ei * NUM_PLACE_UNITS + u]) {
      return [EQUIP_BASE + ei, u, 0];
    }
    return null;
  }
  if (t === 'g.move' && intent.uid != null && intent.to) {
    if (intent.to.area === 'hand') {
      const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.uid);
      if (bo >= 0 && meta.primaryMask[RETREAT_BASE + bo]) return [RETREAT_BASE + bo, 0, 0];
      return null;
    }
    if (intent.to.area === 'board') {
      let u = meta.benchSlots.findIndex((x) => x && x.uid === intent.uid);
      if (u < 0) {
        const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.uid);
        if (bo >= 0) u = NUM_BENCH + bo;
      }
      const ti = tileIndex(Number(intent.to.row), Number(intent.to.col));
      const d = DIR_TO_IDX[normDir(intent.dir || intent.to.dir || 'RIGHT')] ?? 0;
      if (u >= 0 && ti >= 0 && meta.primaryMask[PLACE_BASE + u] && meta.placeTileMaskFlat[u * NUM_TILES + ti]) {
        return [PLACE_BASE + u, ti, d];
      }
      return null;
    }
  }
  if (t === 'g.band' || t === 'g.choice' || t === 'g.reward' || t === 'g.offer' || t === 'g.commandChoice') {
    const idx = meta.options.findIndex((o) => {
      const oi = o?.intent;
      if (!oi || oi.t !== t) return false;
      if (t === 'g.band') return oi.bandId === intent.bandId;
      if (t === 'g.reward') return oi.idx === intent.idx;
      if (t === 'g.choice') return oi.idx === intent.idx && (!intent.choiceId || oi.choiceId === intent.choiceId);
      if (t === 'g.offer') return oi.idx === intent.idx && oi.offerId === intent.offerId;
      return oi.idx === intent.idx;
    });
    if (idx >= 0 && meta.primaryMask[PICK_OPTION_BASE + idx]) return [PICK_OPTION_BASE + idx, 0, 0];
  }
  return null;
}

function computeDangerHpPenalty(prevLp, nowLp, dangerScale) {
  if (!(dangerScale > 0) || nowLp >= 20 || prevLp <= nowLp) return 0.0;
  const hi = Math.min(Math.floor(prevLp), 20);
  const lo = Math.max(0, Math.floor(nowLp));
  let pen = 0.0;
  for (let hp = hi; hp > lo; hp--) {
    pen += hp <= 8 ? 0.04 : 0.015;
  }
  return dangerScale * pen;
}

function computeTerminalBossRewards(summaryObj, matchObj, modeCfg) {
  const rc = modeCfg?.reward || {};
  const victoryBase = Number(rc.victory_base_bonus ?? 8.0);
  const elimPenalty = Number(rc.elimination_penalty ?? 0.0);
  const defeatProgW = Number(rc.defeat_boss_progress_weight ?? 3.5);
  const shareW = Number(rc.adversarial_boss_share_weight ?? 4.0);
  const rankTable =
    Array.isArray(rc.adversarial_rank_bonuses) && rc.adversarial_rank_bonuses.length === 4
      ? rc.adversarial_rank_bonuses.map(Number)
      : [1.2, 0.3, -0.3, -1.2];

  const players = Array.isArray(summaryObj?.players) ? summaryObj.players : [];
  const entries = players.map((p) => {
    const ps = matchObj?.players?.get(p.playerId);
    return {
      playerId: String(p.playerId),
      seat: Number(p.seat ?? ps?.seat ?? 0),
      bossDamage: Math.max(0, Number(p.stats?.bossDamage || 0)),
      alive: Boolean(ps ? ps.alive : p.alive),
    };
  });
  const n = entries.length;
  const totalDmg = entries.reduce((acc, e) => acc + e.bossDamage, 0);
  const maxHp = Math.max(1, Number(matchObj?.bossPool?.maxHp || 1));
  const victory = Boolean(summaryObj?.victory);
  const sorted = entries.slice().sort((a, b) => b.bossDamage - a.bossDamage || a.seat - b.seat);
  const rawRanks =
    n <= 1
      ? [0]
      : n === 4
        ? rankTable
        : Array.from({ length: n }, (_, i) => rankTable[0] + ((rankTable[3] - rankTable[0]) * i) / (n - 1));
  const rankByPid = new Map();
  const rankBonusByPid = new Map();
  let idx = 0;
  while (idx < n) {
    const dmgVal = sorted[idx].bossDamage;
    let end = idx + 1;
    while (end < n && Math.abs(sorted[end].bossDamage - dmgVal) < 1e-6) end += 1;
    let sumB = 0;
    for (let k = idx; k < end; k++) sumB += rawRanks[k];
    const avgB = sumB / (end - idx);
    for (let k = idx; k < end; k++) {
      rankByPid.set(sorted[k].playerId, idx + 1);
      rankBonusByPid.set(sorted[k].playerId, avgB);
    }
    idx = end;
  }

  const out = {};
  const meanShare = n > 0 ? 1 / n : 1;
  const teamProgress = Math.min(1.0, totalDmg / maxHp);
  const ownQuota = maxHp / Math.max(1, n);
  for (const e of entries) {
    const share = totalDmg > 0 ? e.bossDamage / totalDmg : 0;
    const rank = rankByPid.get(e.playerId) || n;
    let comp = 0;
    let termReward = 0;
    let isMvp = false;
    if (victory) {
      if (n > 1 && totalDmg > 0) comp = shareW * (share - meanShare) + (rankBonusByPid.get(e.playerId) || 0);
      termReward = victoryBase + comp;
      isMvp = rank === 1 && e.bossDamage > 0;
    } else {
      // v4.1 dual defeat Boss progress: 4/7 team pool progress + 3/7 personal quota progress (<= defeatProgW)
      const ownProgress = Math.min(1.0, e.bossDamage / ownQuota);
      const dualProgress = (4.0 / 7.0) * teamProgress + (3.0 / 7.0) * ownProgress;
      termReward = (e.alive ? 0 : -elimPenalty) + defeatProgW * dualProgress;
    }
    out[e.playerId] = {
      seat: e.seat,
      bossDamage: e.bossDamage,
      bossShare: share,
      bossRank: rank,
      isMvp,
      competitiveBonus: comp,
      terminalReward: termReward,
    };
  }
  return out;
}

function tacticalReturns(recs, term, victory, matchRoundsPassed, bossRound, gamma, currentModeCfg = {}) {
  const rc = currentModeCfg?.reward || {};
  const baseClear = Number(rc.round_clear_bonus ?? 0.12);
  const useConvex = rc.round_clear_convex !== false;
  const killRatioBonus = Number(rc.kill_ratio_bonus ?? 0.03);
  const dangerScale = Number(rc.low_hp_danger_scale ?? 1.0);

  const n = recs.length;
  const rCoop = new Float32Array(n);
  const rComp = new Float32Array(n);
  for (let t = 0; t < n - 1; t++) {
    const rCur = recs[t].round;
    const rNext = recs[t + 1].round;
    if (rNext > rCur) {
      let bonus = 0.0;
      for (let r = rCur + 1; r <= rNext; r++) {
        const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
        bonus += baseClear * w;
      }
      rCoop[t] += bonus + killRatioBonus * Number(recs[t + 1].killRatio || 0);
    }
    const lpCur = Number(recs[t].lp ?? 30);
    const lpNext = Number(recs[t + 1].lp ?? lpCur);
    if (lpNext < lpCur) {
      rCoop[t] -= computeDangerHpPenalty(lpCur, lpNext, dangerScale);
    }
  }
  if (victory && matchRoundsPassed >= recs[n - 1].round) {
    let bonus = 0.0;
    for (let r = recs[n - 1].round + 1; r <= matchRoundsPassed; r++) {
      const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
      bonus += baseClear * w;
    }
    rCoop[n - 1] += bonus;
  }
  rCoop[n - 1] += Number(term.terminalReward || 0) - Number(term.competitiveBonus || 0);
  rComp[n - 1] += Number(term.competitiveBonus || 0);

  const gCoop = new Float32Array(n);
  const gComp = new Float32Array(n);
  let accC = 0.0;
  let accK = 0.0;
  for (let t = n - 1; t >= 0; t--) {
    accC = rCoop[t] + gamma * accC;
    accK = rComp[t] + gamma * accK;
    gCoop[t] = accC;
    gComp[t] = accK;
  }

  return { gCoop, gComp };
}

export function recordTacticalMove(context, pid, uid, fromRC, toRC) {
  const { moveCountBySeat, selfRotatedBySeat, visitedTilesBySeat } = context;
  let mc = moveCountBySeat.get(pid);
  if (!mc) {
    mc = new Map();
    moveCountBySeat.set(pid, mc);
  }
  mc.set(uid, (mc.get(uid) ?? 0) + 1);
  let sr = selfRotatedBySeat.get(pid);
  if (!sr) {
    sr = new Set();
    selfRotatedBySeat.set(pid, sr);
  }
  sr.add(uid);
  if (fromRC && (!toRC || fromRC[0] !== toRC[0] || fromRC[1] !== toRC[1])) {
    let vt = visitedTilesBySeat.get(pid);
    if (!vt) {
      vt = new Map();
      visitedTilesBySeat.set(pid, vt);
    }
    let s = vt.get(uid);
    if (!s) {
      s = new Set();
      vt.set(uid, s);
    }
    s.add(tileKey(fromRC[0], fromRC[1]));
  }
}

export {
  NUM_TILES, NUM_SHOP, NUM_BENCH, EXTRA_SHOP_CHOICE, BUY_BASE,
  REFRESH, UPGRADE, FREEZE, SELL_BENCH_BASE, SELL_BOARD_BASE,
  DESTROY_EQUIP_BASE, USE_COMMAND, EQUIP_BASE, PLACE_BASE, RETREAT_BASE,
  READY, PICK_OPTION_BASE, NUM_PRIMARY, DIRS, TACTICAL_BIN_BYTES,
  makeRng, indexToRC, seatStateKey, shopSnapshotKey, encodeTacticalObservation,
  mapBotIntentToTacticalTuple, computeDangerHpPenalty, computeTerminalBossRewards, tacticalReturns,
};
