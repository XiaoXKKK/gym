// Battle Surrogate encoder & counterfactual dataset collector (ASH-RL v4).
//
// Encodes pre-battle tactical state (36-tile battlefield grid with special tiles,
// active stage devices, enemy routes, Boss zones, live ally coverage + up to 12 units
// with exact (row, col, dir), attack range geometry & up to 4 item IDs + 26 bonds +
// 16 wave enemy groups) into a 9,790-byte zero-copy binary frame, and harvests paired
// clean + tactically perturbed battles via Battle.js without modifying upstream code.

import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..', '..');
const SP_ROOT = new URL(import.meta.url).searchParams.get('protocol') || path.join(REPO_ROOT, 'third_party', 'stronghold-protocol');
const modUrl = (rel) => pathToFileURL(path.join(SP_ROOT, rel)).href;

const { FIELD, fieldTile, legalTiles, tileKey, parseKey } = await import(
  modUrl('server/match/board.js')
);
const { layerGainRoom } = await import(modUrl('shared/constants.js'));
const { fieldModel } = await import(modUrl('server/match/bot.js'));
const { runHeadless } = await import(modUrl('server/match/fields.js'));
const { Battle } = await import(modUrl('server/sim/Battle.js'));
const { SharedBossPool } = await import(modUrl('server/match/finalAssault.js'));
const { DIRS, dirVec, rotateOffset, normDir } = await import(modUrl('server/sim/dir.js'));
const { meleeOnHighGround } = await import(modUrl('shared/highGround.js'));
const { attackRangeGrid, loadoutRecord } = await import(modUrl('shared/loadoutRecord.js'));
const { checkLoadout } = await import(modUrl('shared/protocol.js'));

// Upstream reads lobby loadouts only for human seats. Collectors and sandbox warm-ups
// start with bots, so install their requested presets before any stock or shop is drawn.
export function applyBotPresets(match, seats) {
  for (const seat of seats) {
    if (!seat.isBot) continue;
    const ps = match.players.get(seat.playerId);
    if (seat.loadout) {
      const checked = checkLoadout(seat.loadout, (id) => ps.gd.chess(id));
      if (!checked.ok) throw new Error(checked.detail);
      ps.loadout = Object.freeze(checked.loadout);
    }
    if (seat.diy && !ps.setDiy(seat.diy, { allowBot: true })) {
      throw new Error(`Invalid DIY roster for ${seat.playerId}`);
    }
  }
}

export const SURROGATE_GLOBAL_DIM = 32;
export const SURROGATE_NUM_GLOBAL_IDS = 4;
export const SURROGATE_NUM_TILES = 36;
export const SURROGATE_TILE_FEAT_DIM = 28;
export const SURROGATE_NUM_UNITS = 12;
export const SURROGATE_UNIT_FEAT_DIM = 44;
export const SURROGATE_MAX_UNIT_ITEMS = 4;
export const SURROGATE_NUM_BONDS = 26;
export const SURROGATE_BOND_FEAT_DIM = 18;
export const SURROGATE_NUM_WAVES = 16;
export const SURROGATE_WAVE_FEAT_DIM = 16;
export const SURROGATE_TARGET_DIM = 8;
export const SURROGATE_META_DIM = 4;

const F32_COUNT =
  SURROGATE_GLOBAL_DIM +
  SURROGATE_NUM_TILES * SURROGATE_TILE_FEAT_DIM +
  SURROGATE_NUM_UNITS * SURROGATE_UNIT_FEAT_DIM +
  SURROGATE_NUM_BONDS * SURROGATE_BOND_FEAT_DIM +
  SURROGATE_NUM_WAVES * SURROGATE_WAVE_FEAT_DIM;
const I32_COUNT =
  SURROGATE_NUM_GLOBAL_IDS +
  SURROGATE_NUM_TILES +
  SURROGATE_NUM_UNITS +
  SURROGATE_NUM_UNITS * SURROGATE_MAX_UNIT_ITEMS +
  SURROGATE_NUM_BONDS +
  SURROGATE_NUM_WAVES;
const I8_COUNT = SURROGATE_NUM_UNITS + SURROGATE_NUM_BONDS + SURROGATE_NUM_WAVES;
export const SURROGATE_BIN_BYTES = F32_COUNT * 4 + I32_COUNT * 4 + I8_COUNT;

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

function entityIdBucket(rawId) {
  if (!rawId) return 0;
  const s = String(rawId);
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 2 + ((h >>> 0) % 2046);
}

function tileIndex(r, c) {
  if (r < FIELD.r0 || r > FIELD.r1 || c < FIELD.c0 || c > FIELD.c1) return -1;
  return (r - FIELD.r0) * (FIELD.c1 - FIELD.c0 + 1) + (c - FIELD.c0);
}

function resolveUnitRec(gd, ps, u) {
  if (!u) return null;
  if (u.kind === 'token') return gd.token(u.tokenId || u.id) || null;
  const raw = gd.chess(u.chessId || u.id);
  if (!raw) return null;
  if (ps && typeof ps.loadoutFor === 'function') {
    try {
      const lo = ps.loadoutFor(raw);
      return loadoutRecord(raw, lo) || raw;
    } catch {
      return raw;
    }
  }
  return raw;
}

function rangeSummary(rec) {
  const grid = attackRangeGrid(rec) || rec?.rangeGrid || [[0, 0]];
  let maxFwd = 0;
  let maxBack = 0;
  let maxSide = 0;
  let selfOnly = grid.length === 1;
  for (const pt of grid) {
    if (!Array.isArray(pt) || pt.length < 2) continue;
    const dr = Number(pt[0]) || 0;
    const dc = Number(pt[1]) || 0;
    if (dr !== 0 || dc !== 0) selfOnly = false;
    if (dc > maxFwd) maxFwd = dc;
    if (-dc > maxBack) maxBack = -dc;
    const side = Math.abs(dr);
    if (side > maxSide) maxSide = side;
  }
  return {
    grid,
    size: grid.length,
    fwd: maxFwd,
    back: maxBack,
    side: maxSide,
    selfOnly: selfOnly ? 1.0 : 0.0,
  };
}

function isBlockerRec(rec) {
  if (!rec) return false;
  if (rec.position === 'RANGED') return false;
  return Number(rec.stats?.blockCnt || 0) > 0;
}

function isHealerRec(rec) {
  if (!rec) return false;
  return rec.dmgType === 'heal' || rec.profession === 'MEDIC';
}

function hitsFlyRec(rec) {
  if (!rec) return false;
  return Boolean(rec.canHitFly || rec.position === 'RANGED');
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

function placementClassForUnit(rec, u) {
  if (!rec) return 'melee';
  if (u?.kind === 'token') {
    if (rec.rangedTilesOnly) return 'high';
    if (rec.position === 'MELEE') return 'melee';
    return 'all';
  }
  if (rec.position === 'RANGED' || canHighGroundRec(rec)) return 'all';
  return 'melee';
}

function packSurrogateBinary(spec) {
  const buf = Buffer.allocUnsafe(SURROGATE_BIN_BYTES);
  let off = 0;
  const writeF32 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      buf.writeFloatLE(Number.isFinite(v) ? v : 0.0, off);
      off += 4;
    }
  };
  const writeI32 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      buf.writeInt32LE(arr[i] | 0, off);
      off += 4;
    }
  };
  const writeI8 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      buf.writeInt8(arr[i] ? 1 : 0, off);
      off += 1;
    }
  };

  writeF32(spec.globalVec);
  for (const row of spec.tileTokens) writeF32(row);
  for (const row of spec.boardTokens) writeF32(row);
  for (const row of spec.bondTokens) writeF32(row);
  for (const row of spec.waveTokens) writeF32(row);

  writeI32(spec.globalIds);
  writeI32(spec.tileIds);
  writeI32(spec.boardIds);
  for (const row of spec.boardItemIds) writeI32(row);
  writeI32(spec.bondIds);
  writeI32(spec.waveIds);

  writeI8(spec.boardMask);
  writeI8(spec.bondMask);
  writeI8(spec.waveMask);

  if (off !== SURROGATE_BIN_BYTES) {
    throw new Error(`Surrogate binary pack size mismatch: ${off} !== ${SURROGATE_BIN_BYTES}`);
  }
  return buf;
}

function battleBondMap(bonds) {
  if (Array.isArray(bonds)) {
    return new Map(bonds.filter(b => b?.bondId).map(b => [b.bondId, b]));
  }
  return new Map(Object.entries(bonds || {}));
}

const LAYER_SYMLOG_SCALE = 5.0;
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

function normalizedBond(cur, def) {
  const cnt = Number(cur.count || 0);
  const tier = Number(cur.tier || 0);
  const layers = Number(cur.layers || 0);
  const thresholds = Array.isArray(def.thresholds) ? def.thresholds : [];
  const nextThresh = thresholds.find((th) => th > cnt) ?? 0;
  const gap = nextThresh > 0 ? nextThresh - cnt : 0;
  const maxReached = thresholds.length > 0 && cnt >= thresholds[thresholds.length - 1] ? 1.0 : 0.0;
  return [
    Math.min(1.0, cnt / 10.0),
    Math.min(1.0, tier / 4.0),
    symlog(Math.max(0, layers)) / LAYER_SYMLOG_SCALE,
    nextThresh / 10.0,
    gap / 10.0,
    maxReached,
  ];
}

function deployedUnits(playerInput) {
  const rawUnits = Array.isArray(playerInput?.units) ? playerInput.units : [];
  return rawUnits
    .slice()
    .sort((a, b) => (a.kind === 'token' ? 1 : 0) - (b.kind === 'token' ? 1 : 0) || (a.uid || 0) - (b.uid || 0))
    .slice(0, SURROGATE_NUM_UNITS);
}

function unitBondHits(rec, bonds) {
  const hits = (rec?.bonds || []).reduce((sum, id) => sum + Number(bonds.get(id)?.count || 0), 0);
  return symlog(Math.max(0, hits)) / BOND_HITS_SYMLOG_SCALE;
}

function bondLayerFeature(bonds) {
  let total = 0;
  for (const state of bonds.values()) total += Math.max(0, Number(state.layers || 0));
  return symlog(total) / LAYER_SYMLOG_SCALE;
}

// The prediction is an aggregate. Share it evenly among active, stackable bonds,
// redistributing overflow when a bond reaches the engine cap.
export function predictedLayerGains(input, gd, prediction) {
  const gains = {};
  let remaining = Number.isFinite(prediction) ? Math.max(0, Math.round(prediction)) : 0;
  const active = [...battleBondMap(input.bonds)].filter(([id, b]) =>
    b.tier > 0 && !(gd.regulationLayers && gd.bond(id)?.noStack));
  active.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  while (remaining > 0 && active.length) {
    for (let i = 0; i < active.length && remaining > 0;) {
      const share = Math.ceil(remaining / (active.length - i));
      const [id, b] = active[i];
      const before = Number(b.layers || 0) + (gains[id] || 0);
      const add = layerGainRoom(before, Math.min(share, remaining));
      if (add > 0) gains[id] = (gains[id] || 0) + add;
      remaining -= add;
      if (add < share) active.splice(i, 1);
      else i++;
    }
  }
  return gains;
}

// Historical journals have full match-only features already packed. Recompute every
// bond-dependent float from the authoritative spec while retaining the other bytes.
export function restoreRecordedBonds(raw, gd, input) {
  if (raw.length !== SURROGATE_BIN_BYTES || !input?.bonds) throw Error('Missing recorded bond inputs');
  const bonds = battleBondMap(input.bonds);
  const board = SURROGATE_GLOBAL_DIM + SURROGATE_NUM_TILES * SURROGATE_TILE_FEAT_DIM;
  const bond = board + SURROGATE_NUM_UNITS * SURROGATE_UNIT_FEAT_DIM;
  const ids = F32_COUNT * 4 + 4 * (SURROGATE_NUM_GLOBAL_IDS + SURROGATE_NUM_TILES +
    SURROGATE_NUM_UNITS * (1 + SURROGATE_MAX_UNIT_ITEMS));
  const put = (index, value) => raw.writeFloatLE(value, index * 4);
  put(11, bondLayerFeature(bonds));
  deployedUnits(input).forEach((u, i) => {
    put(board + i * SURROGATE_UNIT_FEAT_DIM + 32, unitBondHits(resolveUnitRec(gd, null, u), bonds));
  });
  for (const [i, id] of gd.bondIds.slice(0, SURROGATE_NUM_BONDS).entries()) {
    if (raw.readInt32LE(ids + 4 * i) !== entityIdBucket(id)) throw Error('Recorded bond ID mismatch');
    const cur = bonds.get(id) || {};
    const offset = bond + i * SURROGATE_BOND_FEAT_DIM;
    normalizedBond(cur, gd.bond(id)).forEach((v, j) => put(offset + 1 + j, v));
    put(offset + 10, Number(cur.tier > 0));
    put(offset + 11, Number(cur.count > 0));
  }
  return raw;
}

/**
 * Encode a complete pre-battle snapshot for one player seat in one battle into a 9,790-byte buffer.
 */
export function encodeSurrogateBattle(matchObj, ps, battleOpts, playerInput) {
  const gd = ps?.gd || matchObj.gd;
  const st = matchObj.stage || gd.stage?.(battleOpts.stageId) || null;
  const isBoss = battleOpts.kind === 'boss' || battleOpts.kind === 'hidden';
  const side = playerInput?.side === 'R' ? 'R' : 'L';
  const deployField = isBoss ? (side === 'R' ? 'bossR' : 'bossL') : 'normal';
  const deployMap = ps?.deployMap ? ps.deployMap() : new Map();
  const deviceOverrides = playerInput?.deviceOverrides || ps?.deviceOverrides || {};
  const roundIndex = Math.max(1, Number(battleOpts.round || matchObj.round || 1));

  // Read stage legend + active devices mapped onto our 4x9 board
  const stageRows = st && Array.isArray(st.rows) ? st.rows : null;
  const legend = st && st.tiles && typeof st.tiles === 'object' ? st.tiles : {};
  const stageDevices = Array.isArray(st?.devices) ? st.devices : [];

  let hasBlowerGlobal = 0.0;
  let hasCannonGlobal = 0.0;
  let hasColdWindGlobal = 0.0;
  let hasMireGlobal = 0.0;
  let hasGrassTile = 0.0;
  let hasSpeedupTile = 0.0;
  let hasInfectionTile = 0.0;

  // Per-board-tile active devices & blower vectors
  const tileCrate = new Uint8Array(SURROGATE_NUM_TILES);
  const tilePlat = new Uint8Array(SURROGATE_NUM_TILES);
  const tileBlowerDx = new Float32Array(SURROGATE_NUM_TILES);
  const tileBlowerDy = new Float32Array(SURROGATE_NUM_TILES);

  for (const dev of stageDevices) {
    if (!dev) continue;
    const keyStr = String(dev.key || dev.tokenKey || '');
    const roleStr = String(dev.role || '');
    const active =
      dev.alias && Object.prototype.hasOwnProperty.call(deviceOverrides, dev.alias)
        ? Boolean(deviceOverrides[dev.alias])
        : !dev.hidden;
    if (!active) continue;
    if (roleStr === 'coldWind' || keyStr.includes('acblzd')) hasColdWindGlobal = 1.0;
    if (roleStr === 'mireController' || keyStr.includes('mire')) hasMireGlobal = 1.0;
    if (keyStr.includes('cnnon') || keyStr.includes('cannon')) hasCannonGlobal = 1.0;
    if (keyStr.includes('blower') || roleStr === 'blower') {
      hasBlowerGlobal = 1.0;
      const [dr, dc] = dirVec(normDir(dev.dir || 'RIGHT'));
      const pos = Array.isArray(dev.pos) ? dev.pos : null;
      if (pos) {
        // Mark affected lane along blower direction across our 4x9 board
        for (let r = FIELD.r0; r <= FIELD.r1; r++) {
          for (let c = FIELD.c0; c <= FIELD.c1; c++) {
            const [sr, sc] = fieldTile(deployField, r, c);
            const sameLine =
              (dr === 0 && sr === pos[0] && (dc > 0 ? sc >= pos[1] : sc <= pos[1])) ||
              (dc === 0 && sc === pos[1] && (dr > 0 ? sr >= pos[0] : sr <= pos[0]));
            if (sameLine) {
              const ti = tileIndex(r, c);
              if (ti >= 0) {
                tileBlowerDx[ti] = dc * (deployField === 'bossR' ? -1 : 1);
                tileBlowerDy[ti] = dr;
              }
            }
          }
        }
      }
    }
    if (Array.isArray(dev.pos)) {
      for (let r = FIELD.r0; r <= FIELD.r1; r++) {
        for (let c = FIELD.c0; c <= FIELD.c1; c++) {
          const [sr, sc] = fieldTile(deployField, r, c);
          if (sr === dev.pos[0] && sc === dev.pos[1]) {
            const ti = tileIndex(r, c);
            if (ti >= 0) {
              if (roleStr === 'crate' || roleStr === 'mound') tileCrate[ti] = 1;
              if (roleStr === 'platform' || roleStr === 'waterPlatform') tilePlat[ti] = 1;
            }
          }
        }
      }
    }
  }

  // Extract route flow & Boss body/strike geometry via bot.js fieldModel
  const groundFlow = new Float32Array(SURROGATE_NUM_TILES);
  const flyFlow = new Float32Array(SURROGATE_NUM_TILES);
  const routeProgSum = new Float32Array(SURROGATE_NUM_TILES);
  const routeProgCnt = new Float32Array(SURROGATE_NUM_TILES);
  const isGroundRoute = new Uint8Array(SURROGATE_NUM_TILES);
  const isFlyRoute = new Uint8Array(SURROGATE_NUM_TILES);
  const isBossBody = new Uint8Array(SURROGATE_NUM_TILES);
  const isBossStrike = new Uint8Array(SURROGATE_NUM_TILES);

  let fModel = null;
  try {
    fModel = fieldModel(matchObj, ps, true);
  } catch {
    fModel = null;
  }
  if (fModel) {
    for (const rt of fModel.routes || []) {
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
    if (fModel.lead?.tiles) {
      for (const k of fModel.lead.tiles) {
        const [r, c] = parseKey(k);
        const ti = tileIndex(r, c);
        if (ti >= 0) isBossBody[ti] = 1;
      }
    }
    if (fModel.lead?.strike) {
      for (const k of fModel.lead.strike) {
        const [r, c] = parseKey(k);
        const ti = tileIndex(r, c);
        if (ti >= 0) isBossStrike[ti] = 1;
      }
    }
  }

  // Pre-read tile terrain & special tile flags
  const tileMeta = new Array(SURROGATE_NUM_TILES);
  for (let r = FIELD.r0; r <= FIELD.r1; r++) {
    for (let c = FIELD.c0; c <= FIELD.c1; c++) {
      const ti = tileIndex(r, c);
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
      if (isInf) hasInfectionTile = 1.0;
      if (isMire) hasMireGlobal = 1.0;
      if (isGrass) hasGrassTile = 1.0;
      if (isSpd) hasSpeedupTile = 1.0;
      const depCls = deployMap.get(tileKey(r, c)) || null;
      tileMeta[ti] = {
        r,
        c,
        tKey,
        depCls,
        isInf,
        isMire,
        isGrass,
        isSpd,
        isFence,
      };
    }
  }

  // Bonds map for unit bond_hits & bond_tokens
  const ownedBondMap = battleBondMap(playerInput?.bonds);
  const disabledSet = new Set([
    ...(Array.isArray(matchObj.disabledBonds) ? matchObj.disabledBonds : []),
    ...(Array.isArray(matchObj.disabledBonds?.drawn) ? matchObj.disabledBonds.drawn : []),
    ...(Array.isArray(matchObj.disabledBonds?.staticOff) ? matchObj.disabledBonds.staticOff : []),
    ...(Array.isArray(matchObj.staticInactiveBonds) ? matchObj.staticInactiveBonds : []),
  ]);

  // Process deployed units (up to 12: chess first, then tokens) & compute live ally tile coverage
  const sortedUnits = deployedUnits(playerInput);

  const occBlocker = new Uint8Array(SURROGATE_NUM_TILES);
  const occHealer = new Uint8Array(SURROGATE_NUM_TILES);
  const occGolden = new Uint8Array(SURROGATE_NUM_TILES);
  const occPresent = new Uint8Array(SURROGATE_NUM_TILES);
  const allyDpsCover = new Float32Array(SURROGATE_NUM_TILES);
  const allyAirCover = new Float32Array(SURROGATE_NUM_TILES);
  const allyHealCover = new Float32Array(SURROGATE_NUM_TILES);

  const boardTokens = [];
  const boardIds = [];
  const boardItemIds = [];
  const boardMask = [];

  for (let i = 0; i < SURROGATE_NUM_UNITS; i++) {
    const u = sortedUnits[i];
    if (!u) {
      boardTokens.push(new Array(SURROGATE_UNIT_FEAT_DIM).fill(0.0));
      boardIds.push(0);
      boardItemIds.push([0, 0, 0, 0]);
      boardMask.push(0);
      continue;
    }
    const isChess = u.kind !== 'token';
    const rawId = isChess ? u.chessId || u.id : u.tokenId || u.id;
    const rec = resolveUnitRec(gd, ps, u);
    const stats = rec?.stats || {};
    const base = isChess && rawId ? gd.baseIdOf(rawId) : rawId || '';
    const r = Number(u.row ?? FIELD.r0);
    const c = Number(u.col ?? FIELD.c0);
    const dir = normDir(u.dir || 'RIGHT');
    const ti = tileIndex(r, c);
    const tm = ti >= 0 ? tileMeta[ti] : null;
    const rs = rangeSummary(rec);
    const blocker = isBlockerRec(rec);
    const healer = isHealerRec(rec);
    const airHit = hitsFlyRec(rec);
    const golden = Boolean(rec?.isGolden);

    const itemIdsRaw = Array.isArray(u.items) ? u.items : [];
    let itemAtk = 0;
    let itemHp = 0;
    let itemAspd = 0;
    let itemDef = 0;
    let itemRes = 0;
    let itemGrantBond = 0;
    const hashedItems = [0, 0, 0, 0];
    for (let k = 0; k < itemIdsRaw.length; k++) {
      const itId = typeof itemIdsRaw[k] === 'string' ? itemIdsRaw[k] : itemIdsRaw[k]?.id || '';
      if (k < SURROGATE_MAX_UNIT_ITEMS) hashedItems[k] = entityIdBucket(itId);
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

    if (ti >= 0) {
      occPresent[ti] = 1;
      if (blocker) occBlocker[ti] = 1;
      if (healer) occHealer[ti] = 1;
      if (golden) occGolden[ti] = 1;
    }
    for (const pt of rs.grid) {
      if (!Array.isArray(pt) || pt.length < 2) continue;
      const [dr, dc] = rotateOffset(Number(pt[0]) || 0, Number(pt[1]) || 0, dir);
      const covIdx = tileIndex(r + dr, c + dc);
      if (covIdx < 0) continue;
      if (healer) {
        allyHealCover[covIdx] += 1.0;
      } else {
        allyDpsCover[covIdx] += approxDps;
        if (airHit) allyAirCover[covIdx] += approxDps;
      }
    }

    const maxSlots = gd.equipSlots(rawId);

    boardTokens.push([
      1.0,
      isChess ? 1.0 : 0.0,
      isChess ? 0.0 : 1.0,
      Number(isChess ? gd.tierOf(rawId) || 1 : 1) / 6.0,
      golden ? 1.0 : 0.0,
      Math.min(1.0, itemIdsRaw.length / maxSlots),
      maxSlots / 4.0,
      (r - FIELD.r0) / 3.0,
      (c - FIELD.c0) / 8.0,
      dir === 'RIGHT' ? 1.0 : 0.0,
      dir === 'UP' ? 1.0 : 0.0,
      dir === 'DOWN' ? 1.0 : 0.0,
      dir === 'LEFT' ? 1.0 : 0.0,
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
      Math.min(1.0, Number(stats.cost || 0) / 35.0),
      Math.min(1.0, Number(stats.respawnTime || 0) / 80.0),
      Math.min(2.0, rs.size / 20.0),
      Math.min(1.5, rs.fwd / 5.0),
      Math.min(1.5, rs.back / 3.0),
      Math.min(1.5, rs.side / 3.0),
      rs.selfOnly,
      canHighGroundRec(rec) ? 1.0 : 0.0,
      unitBondHits(rec, ownedBondMap),
      symlog(itemAtk) / 7.0,
      symlog(itemHp) / 8.0,
      symlog(itemAspd) / 4.0,
      symlog(itemDef) / 6.0,
      Math.min(1.0, itemRes / 100.0),
      itemGrantBond,
      tm ? tm.isInf : 0.0,
      tm ? tm.isMire : 0.0,
      tm ? tm.isGrass : 0.0,
      tm ? tm.isSpd : 0.0,
      ti >= 0 && isGroundRoute[ti] ? 1.0 : 0.0,
    ]);
    boardIds.push(entityIdBucket(base));
    boardItemIds.push(hashedItems);
    boardMask.push(1);
  }

  // Finalize 36 tile_tokens & tile_ids
  const tileTokens = [];
  const tileIds = [];
  for (let ti = 0; ti < SURROGATE_NUM_TILES; ti++) {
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
    tileIds.push(entityIdBucket(tm.tKey));
  }

  // 26 bond_tokens
  const allBondIds = [...(gd.bondIds || [])].slice(0, SURROGATE_NUM_BONDS);
  const bondTokens = [];
  const bondIds = [];
  const bondMask = [];
  for (let i = 0; i < SURROGATE_NUM_BONDS; i++) {
    const bId = allBondIds[i];
    if (!bId) {
      bondTokens.push(new Array(SURROGATE_BOND_FEAT_DIM).fill(0.0));
      bondIds.push(0);
      bondMask.push(0);
      continue;
    }
    const def = gd.bond(bId) || {};
    const cur = ownedBondMap.get(bId) || {};
    const thresholds = Array.isArray(def.thresholds) ? def.thresholds : [];
    const nb = normalizedBond(cur, def);
    bondTokens.push([
      1.0,
      ...nb,
      disabledSet.has(bId) ? 1.0 : 0.0,
      def.isCore ? 1.0 : 0.0,
      def.isFaction ? 1.0 : 0.0,
      cur.tier > 0 ? 1.0 : 0.0,
      cur.count > 0 ? 1.0 : 0.0,
      Math.min(1.0, thresholds.length / 4.0),
      cur.tier > 0 ? nb[2] : 0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    bondIds.push(entityIdBucket(bId));
    bondMask.push(1);
  }

  // 16 wave_tokens grouped by (enemyKey, routeIndex)
  const scale = typeof gd.enemyScale === 'function' ? gd.enemyScale(roundIndex) : null;
  const liveHpMul = Number(scale?.hpMul ?? 1.0);
  const liveAtkMul = Number(scale?.atkMul ?? 1.0);
  const liveSpdMul = Number(scale?.speedMul ?? 1.0);
  const routesArr = Array.isArray(battleOpts.routes) ? battleOpts.routes : [];
  const spawnsArr = Array.isArray(battleOpts.spawns) ? battleOpts.spawns : [];
  const groups = new Map();
  let totalSpawns = 0;
  let flyCount = 0;
  let eliteCount = 0;
  let bossCount = 0;
  let bountyCount = 0;

  for (const s of spawnsArr) {
    if (!s || !s.enemyKey || s.tag === 'part') continue;
    if (s.ownerPlayerId && playerInput?.playerId && s.ownerPlayerId !== playerInput.playerId) continue;
    const e = gd.enemy(s.enemyKey);
    const est = e?.stats || {};
    const cnt = Math.max(1, Number(s.count || 1));
    const isFly = Boolean(e?.isFlyEnemy || est.motion === 'FLY');
    const isElite = Boolean(e?.levelType === 'ELITE' || s.tag === 'elite');
    const isBossUnit = Boolean(e?.levelType === 'BOSS' || s.tag === 'boss');
    const isBounty = Boolean(s.bounty || s.mods?.bountyCoins || s.mods?.bountyId);
    totalSpawns += cnt;
    if (isFly) flyCount += cnt;
    if (isElite) eliteCount += cnt;
    if (isBossUnit) bossCount += cnt;
    if (isBounty) bountyCount += cnt;

    const rIdx = Number(s.routeIndex ?? 0);
    const gk = `${s.enemyKey}|${rIdx}`;
    const hpMul = liveHpMul * Number(s.mods?.hpMul ?? 1.0);
    const atkMul = liveAtkMul * Number(s.mods?.atkMul ?? 1.0);
    const spdMul = liveSpdMul * Number(s.mods?.speedMul ?? 1.0);
    const tSpawn = Number(s.time ?? s.t ?? 0);
    const rt = routesArr[rIdx];
    const startPt = Array.isArray(rt?.start) ? rt.start : [0, 0];

    let grp = groups.get(gk);
    if (!grp) {
      grp = {
        enemyKey: s.enemyKey,
        count: 0,
        hp: Number(est.maxHp || 1000) * hpMul,
        atk: Number(est.atk || 200) * atkMul,
        def: Number(est.def || 0),
        res: Number(est.res || 0),
        spd: Number(est.moveSpeed || 1.0) * spdMul,
        isFly: isFly ? 1.0 : 0.0,
        isElite: isElite ? 1.0 : 0.0,
        isBoss: isBossUnit ? 1.0 : 0.0,
        isBounty: isBounty ? 1.0 : 0.0,
        lpReduce: Number(est.lifePointReduce || 1),
        tMin: tSpawn,
        tMax: tSpawn,
        gateR: Number(startPt[0] || 0),
        gateC: Number(startPt[1] || 0),
      };
      groups.set(gk, grp);
    }
    grp.count += cnt;
    if (tSpawn < grp.tMin) grp.tMin = tSpawn;
    if (tSpawn > grp.tMax) grp.tMax = tSpawn;
  }

  const sortedGroups = [...groups.values()]
    .sort((a, b) => b.isBoss - a.isBoss || b.hp * b.count - a.hp * a.count)
    .slice(0, SURROGATE_NUM_WAVES);

  const waveTokens = [];
  const waveIds = [];
  const waveMask = [];
  for (let i = 0; i < SURROGATE_NUM_WAVES; i++) {
    const g = sortedGroups[i];
    if (!g) {
      waveTokens.push(new Array(SURROGATE_WAVE_FEAT_DIM).fill(0.0));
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
    waveIds.push(entityIdBucket(g.enemyKey));
    waveMask.push(1);
  }

  // 32 global_vec & 4 global_ids
  const alivePlayers = typeof matchObj.alivePlayers === 'function' ? matchObj.alivePlayers() : [];
  const teamLp = alivePlayers.reduce((acc, p) => acc + Math.max(0, Number(p?.lp || 0)), 0);
  const spawnDenom = Math.max(1, totalSpawns);
  const factionSet = new Set((matchObj.factions || []).map(String));
  const factionBits = FACTION_KEYS.slice(0, 4).map((fk) => (factionSet.has(fk) ? 1.0 : 0.0));

  const globalVec = [
    roundIndex / 15.0,
    isBoss ? 1.0 : 0.0,
    matchObj.difficulty === 'ABYSS' ? 1.0 : 0.0,
    matchObj.mode === 'coop' ? 1.0 : 0.0,
    side === 'R' ? 1.0 : 0.0,
    Math.min(1.0, alivePlayers.length / 4.0),
    Math.min(2.0, Math.max(0, Number(ps?.lp || 0)) / 45.0),
    Math.min(2.0, teamLp / 180.0),
    Number(ps?.shop?.level || 1) / 6.0,
    Math.min(1.5, sortedUnits.length / 8.0),
    Math.min(1.5, Number(ps?.deployCap || 8) / 8.0),
    bondLayerFeature(ownedBondMap),
    Math.min(3.0, liveHpMul / 5.0),
    Math.min(3.0, liveAtkMul / 3.0),
    Math.min(2.0, liveSpdMul / 1.5),
    Math.min(2.0, Number(Number.isFinite(battleOpts.timeLimit) ? battleOpts.timeLimit : 120) / 120.0),
    Math.min(2.0, totalSpawns / 40.0),
    flyCount / spawnDenom,
    eliteCount / spawnDenom,
    bossCount / spawnDenom,
    Math.min(1.0, bountyCount / 4.0),
    hasBlowerGlobal,
    hasCannonGlobal,
    hasColdWindGlobal,
    hasMireGlobal,
    hasGrassTile,
    hasSpeedupTile,
    hasInfectionTile,
    ...factionBits,
  ];
  const globalIds = [
    entityIdBucket(battleOpts.stageId || matchObj.stageId),
    entityIdBucket(battleOpts.bossId || matchObj.bossId),
    entityIdBucket(playerInput?.bandId || ps?.bandId),
    entityIdBucket(battleOpts.waveId || `r${roundIndex}`),
  ];

  return packSurrogateBinary({
    globalVec,
    tileTokens,
    boardTokens,
    bondTokens,
    waveTokens,
    globalIds,
    tileIds,
    boardIds,
    boardItemIds,
    bondIds,
    waveIds,
    boardMask,
    bondMask,
    waveMask,
  });
}

export function extractTargets(pp, gd, durationSec) {
  const cap = Number(gd?.lpCapPerRound || 30);
  const counted = (pp?.leaked || []).filter((l) => l && l.counted !== false).length;
  const lpLoss = Math.min(cap, counted);
  const total = Math.max(1, Number(pp?.total || 0));
  const killed = Math.max(0, Number(pp?.killed || 0));
  const perfect = counted === 0 && pp?.perfect !== false ? 1.0 : 0.0;
  const bossDmg = Math.max(0, Number(pp?.bossDamage || 0));
  let layerGainSum = 0;
  for (const v of Object.values(pp?.layerGains || {})) {
    if (Number(v) > 0) layerGainSum += Number(v);
  }
  const coins = Math.max(0, Number(pp?.coins || 0));
  return [
    lpLoss,
    counted,
    perfect,
    Math.min(1.0, killed / total),
    Math.log1p(bossDmg),
    Math.min(3.0, Math.max(0, Number(durationSec || 0)) / 120.0),
    Math.min(5.0, layerGainSum / 20.0),
    Math.min(5.0, coins / 10.0),
  ];
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Create a tactically perturbed copy of `playerInput.units` so the Battle Surrogate learns
 * true causal sensitivity to facing direction, tile placement, unit count, and equipment.
 */
function perturbPlayerInput(gd, ps, playerInput, kind, rng) {
  const units = (playerInput.units || []).map((u) => ({
    ...u,
    items: Array.isArray(u.items) ? [...u.items] : [],
  }));
  const chessIdx = units.map((u, idx) => (u.kind !== 'token' ? idx : -1)).filter((i) => i >= 0);
  if (chessIdx.length === 0) return null;

  const deployMap = ps?.deployMap ? ps.deployMap() : new Map();

  if (kind === 1) {
    // flip_dirs: rotate 2..4 chess units to a different facing direction
    const nFlip = Math.min(chessIdx.length, 2 + Math.floor(rng() * 3));
    const chosen = chessIdx.slice().sort(() => rng() - 0.5).slice(0, nFlip);
    for (const idx of chosen) {
      const cur = normDir(units[idx].dir || 'RIGHT');
      const alts = DIRS.filter((d) => d !== cur);
      units[idx].dir = alts[Math.floor(rng() * alts.length)];
    }
    return { ...playerInput, units };
  }

  if (kind === 2) {
    // shift_tiles: move 1..3 chess units to other free legal tiles
    const occupied = new Set(units.map((u) => tileKey(u.row, u.col)));
    const nMove = Math.min(chessIdx.length, 1 + Math.floor(rng() * 3));
    const chosen = chessIdx.slice().sort(() => rng() - 0.5).slice(0, nMove);
    let moved = 0;
    for (const idx of chosen) {
      const u = units[idx];
      const rec = resolveUnitRec(gd, ps, u);
      const cls = placementClassForUnit(rec, u);
      const legal = legalTiles(deployMap, cls).filter(([r, c]) => !occupied.has(tileKey(r, c)));
      if (legal.length === 0) continue;
      occupied.delete(tileKey(u.row, u.col));
      const [nr, nc] = legal[Math.floor(rng() * legal.length)];
      u.row = nr;
      u.col = nc;
      occupied.add(tileKey(nr, nc));
      moved += 1;
    }
    return moved > 0 ? { ...playerInput, units } : null;
  }

  if (kind === 3) {
    // drop_units: remove 1..3 deployed chess units (and any tokens owned by dropped units)
    if (chessIdx.length <= 1) return null;
    const nDrop = Math.min(chessIdx.length - 1, 1 + Math.floor(rng() * 3));
    const dropped = new Set(
      chessIdx
        .slice()
        .sort(() => rng() - 0.5)
        .slice(0, nDrop)
        .map((idx) => units[idx].uid)
    );
    const kept = units.filter((u) => !dropped.has(u.uid) && !dropped.has(u.ownerUid));
    return { ...playerInput, units: kept };
  }

  if (kind === 4) {
    // strip_items: strip equipped items (or move items onto random other units)
    const itemPool = [];
    for (const idx of chessIdx) {
      for (const it of units[idx].items || []) itemPool.push(it);
    }
    if (itemPool.length === 0) return null;
    const stripAll = rng() < 0.6;
    for (const idx of chessIdx) units[idx].items = [];
    if (!stripAll) {
      for (const it of itemPool) {
        const target = chessIdx[Math.floor(rng() * chessIdx.length)];
        if (units[target].items.length < 2) units[target].items.push(it);
      }
    }
    return { ...playerInput, units };
  }

  if (kind === 5) {
    // random_layout: completely randomize legal (tile, dir) for all chess units
    const occupied = new Set();
    const outUnits = [];
    for (const idx of chessIdx) {
      const u = units[idx];
      const rec = resolveUnitRec(gd, ps, u);
      const cls = placementClassForUnit(rec, u);
      const legal = legalTiles(deployMap, cls).filter(([r, c]) => !occupied.has(tileKey(r, c)));
      if (legal.length === 0) continue;
      const [nr, nc] = legal[Math.floor(rng() * legal.length)];
      occupied.add(tileKey(nr, nc));
      u.row = nr;
      u.col = nc;
      u.dir = DIRS[Math.floor(rng() * DIRS.length)];
      outUnits.push(u);
    }
    return outUnits.length > 0 ? { ...playerInput, units: outUnits } : null;
  }

  return null;
}

/**
 * Run one full bot.js episode and harvest clean + paired perturbed Battle.js samples.
 */
export function collectSurrogateEpisode({
  Match,
  VirtualScheduler,
  SILENT_LOG,
  data,
  gameVersion,
  resolvedModeId,
  resolvedDiff,
  roomMode,
  numSeats,
  seed,
  botRehearsal,
  botStrategySeats,
  loadoutCfg,
  diyCfg,
  tickCfg,
  perturbPerRound,
  maxSamplesPerEpisode,
}) {
  const normalFps = Math.max(10, Math.min(60, Number(tickCfg?.normal_fps ?? 30)));
  const bossFps = Math.max(10, Math.min(60, Number(tickCfg?.boss_fps ?? 20)));
  const rng = makeRng(seed * 2654435761 + 17);
  const samples = []; // { obsBin, targets, meta }
  let pairSeq = (seed & 0x7fff) * 256;
  let matchRef = null;
  let captureErrors = 0;

  class SurrogateCaptureBattle extends Battle {
    constructor(opts = {}) {
      super({ ...opts, recordEvents: false });
      const isBoss = this.kind === 'boss' || this.kind === 'hidden';
      this.dt = 1 / (isBoss ? bossFps : normalFps);
      this._captureOpts = opts;
      this._captured = false;
      this._preEncoded = [];

      // Only capture real (non-preview) normal & boss battles
      const isPreview = Boolean(opts.quiet || String(opts.fieldId || '').startsWith('r'));
      if (!isPreview && (this.kind === 'normal' || isBoss) && matchRef && samples.length < maxSamplesPerEpisode) {
        for (let j = 0; j < (opts.players || []).length; j++) {
          const pIn = opts.players[j];
          const ps = matchRef.players.get(pIn.playerId);
          if (!ps) continue;
          try {
            const obsBin = encodeSurrogateBattle(matchRef, ps, opts, pIn);
            this._preEncoded.push({ j, playerId: pIn.playerId, pIn, ps, obsBin, isBoss });
          } catch {
            captureErrors++;
          }
        }
      }
    }

    result() {
      const res = super.result();
      if (!this._captured && this._preEncoded.length > 0 && matchRef && !res?.synthetic) {
        this._captured = true;
        const roundIdx = Math.max(1, Number(this.round || matchRef.round || 1));
        for (const item of this._preEncoded) {
          if (samples.length >= maxSamplesPerEpisode) break;
          const pp = res?.perPlayer?.[item.playerId];
          if (!pp) continue;
          const pairId = ++pairSeq;
          const cleanTargets = extractTargets(pp, matchRef.gd, res.time);
          samples.push({
            obsBin: item.obsBin,
            targets: cleanTargets,
            meta: [0, roundIdx, item.isBoss ? 1 : 0, pairId],
          });

          // Counterfactual tactical perturbations paired on the EXACT same (stage, wave, seed, roster)
          const nPert = item.isBoss ? Math.min(1, perturbPerRound) : perturbPerRound;
          for (let pk = 0; pk < nPert; pk++) {
            if (samples.length >= maxSamplesPerEpisode) break;
            const kind = 1 + Math.floor(rng() * 5); // 1..5
            const pMut = perturbPlayerInput(item.ps.gd, item.ps, item.pIn, kind, rng);
            if (!pMut) continue;
            try {
              const pPlayers = (this._captureOpts.players || []).map((pl, idx) =>
                idx === item.j ? pMut : pl
              );
              const freshPool =
                item.isBoss && this._captureOpts.sharedBoss
                  ? new SharedBossPool(this._captureOpts.sharedBoss.maxHp)
                  : null;
              const pertOpts = {
                ...this._captureOpts,
                players: pPlayers,
                sharedBoss: freshPool,
                fieldId: `pert:${item.playerId}:${pairId}:${kind}`,
                quiet: true,
                logger: {},
                recordEvents: false,
              };
              const pertObsBin = encodeSurrogateBattle(matchRef, item.ps, pertOpts, pMut);
              const pertBattle = new Battle(pertOpts);
              pertBattle.dt = this.dt;
              const { result: pRes, crashed } = runHeadless(pertBattle, {
                players: pPlayers.map((p) => p.playerId),
              });
              if (crashed || pRes.synthetic || pRes.errors) {
                captureErrors += Math.max(1, Number(pRes.errors) || 0);
                continue;
              }
              const pPp = pRes?.perPlayer?.[item.playerId];
              if (pPp && !pRes?.synthetic) {
                samples.push({
                  obsBin: pertObsBin,
                  targets: extractTargets(pPp, matchRef.gd, pRes.time),
                  meta: [kind, roundIdx, item.isBoss ? 1 : 0, pairId],
                });
              }
            } catch {
              captureErrors++;
            }
          }
        }
      }
      return res;
    }
  }

  const seats = [];
  for (let i = 0; i < numSeats; i++) {
    seats.push({
      seat: i,
      playerId: `ai_${i}`,
      name: `SUR-${i + 1}`,
      isBot: true,
      connected: true,
      ...(loadoutCfg ? { loadout: loadoutCfg } : {}),
      ...(diyCfg ? { diy: diyCfg } : {}),
    });
  }

  let epSummary = null;
  matchRef = new Match({
    roomCode: 'SUR',
    mode: roomMode,
    difficulty: resolvedDiff,
    modeId: resolvedModeId,
    version: gameVersion,
    seats,
    seed,
    data,
    log: SILENT_LOG,
    scheduler: new VirtualScheduler(),
    BattleClass: SurrogateCaptureBattle,
    clientCombat: false,
    battleContent: 'full',
    botRehearsal: Math.max(0, Number(botRehearsal ?? 1)),
    botStrategy: 'legacy',
    botStrategySeats,
    send: () => true,
    broadcast: () => {},
    onEnd: (s) => {
      epSummary = s;
    },
  });

  applyBotPresets(matchRef, seats);
  matchRef.start();
  let guard = 0;
  while (!epSummary && guard++ < 800000 && matchRef.sched.runNext()) {
    // Advance full bot episode
  }

  const simErrors = matchRef.simErrors + captureErrors;
  const matchErrors = matchRef.errorCount;
  const victory = Boolean(epSummary?.victory);
  const roundsPassed = Number(epSummary?.roundsPassed || matchRef.round || 0);
  matchRef.dispose();
  matchRef = null;
  if (!epSummary) throw new Error('Surrogate episode ended without a match summary');

  const n = samples.length;
  const binPayload = n > 0 ? Buffer.concat(samples.map((s) => s.obsBin)) : null;
  const targetsFlat = [];
  const metaFlat = [];
  for (const s of samples) {
    for (const v of s.targets) targetsFlat.push(v);
    for (const v of s.meta) metaFlat.push(v);
  }

  return {
    _binPayload: binPayload,
    seed,
    victory,
    rounds_passed: roundsPassed,
    sim_errors: simErrors,
    match_errors: matchErrors,
    total_samples: n,
    bin_obs_bytes: n * SURROGATE_BIN_BYTES,
    targets: targetsFlat,
    meta: metaFlat,
  };
}
