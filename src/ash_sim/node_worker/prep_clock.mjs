// One simulated second costs no wall time. All controlled seats act in parallel.
import {
  REFRESH, UPGRADE, FREEZE, SELL_BENCH_BASE, DESTROY_EQUIP_BASE, USE_COMMAND,
  EQUIP_BASE, PLACE_BASE, RETREAT_BASE, READY, PICK_OPTION_BASE, EXTRA_SHOP_CHOICE,
  NUM_BENCH, NUM_TILES, clearPrepFeature,
} from './tactical_encoding.mjs';

import ms from '../../../../tools/stronghold-gym/action-ms.json' with { type: 'json' };

// Both masking and execution use the same calibrated integer durations.
for (const key of ['buy', 'refresh', 'level', 'freeze', 'sell', 'destroy', 'command',
                   'equip', 'field', 'move', 'bench', 'ready', 'offer']) {
  if (!Number.isSafeInteger(ms[key]) || ms[key] <= 0) throw Error('Invalid live action cost: ' + key);
}
export function actionMs(primary, options) {
  if (primary < REFRESH) return ms.buy;
  if (primary === REFRESH) return ms.refresh;
  if (primary === UPGRADE) return ms.level;
  if (primary === FREEZE) return ms.freeze;
  if (primary >= SELL_BENCH_BASE && primary < DESTROY_EQUIP_BASE) return ms.sell;
  if (primary < USE_COMMAND) return ms.destroy;
  if (primary === USE_COMMAND) return ms.command;
  if (primary >= EQUIP_BASE && primary < PLACE_BASE) return ms.equip;
  if (primary < PLACE_BASE + NUM_BENCH) return ms.field;
  if (primary < RETREAT_BASE) return ms.move;
  if (primary < READY) return ms.bench;
  if (primary === READY) return ms.ready;
  if (primary === PICK_OPTION_BASE + EXTRA_SHOP_CHOICE && !options.length) return ms.buy;
  return ms.offer;
}

export function newPrepClock(gd, round) {
  // Benchmark solo with the multiplayer Ultimate timer, including the hidden boss.
  const mode = gd.isSolo ? gd.config.modes.mode_multi_abyss : gd.mode;
  const total = Math.round(mode.rounds[round]?.prepTime * 1000);
  if (!Number.isSafeInteger(total) || total <= 0) {
    throw Error('Missing preparation time for ' + gd.modeId + ' round ' + round);
  }
  return { round, total, remaining: total, expired: false };
}

// Apply after the optional command encoder. The packed training frame ends
// with these three masks. Keep the factorized and flat action spaces in sync.
export function applyPrepClock(obs, clock) {
  const { primaryMask, placeTileMaskFlat, equipTargetMaskFlat, binBuf, meta } = obs;
  // Two reserved visible global columns, measured in hundreds of seconds.
  binBuf.writeFloatLE(clock.total / 100000, 62 * 4);
  binBuf.writeFloatLE(clock.remaining / 100000, 63 * 4);
  const width = equipTargetMaskFlat.length / (PLACE_BASE - EQUIP_BASE);
  const canFinish = primaryMask[READY];
  for (let p = 0; p < primaryMask.length; p++) {
    if (!primaryMask[p] || actionMs(p, meta.options) <= clock.remaining) continue;
    primaryMask[p] = 0;
    clearPrepFeature(binBuf, p);
    if (p >= EQUIP_BASE && p < PLACE_BASE) {
      const offset = (p - EQUIP_BASE) * width;
      equipTargetMaskFlat.fill(0, offset, offset + width);
    } else if (p >= PLACE_BASE && p < RETREAT_BASE) {
      const offset = (p - PLACE_BASE) * NUM_TILES;
      placeTileMaskFlat.fill(0, offset, offset + NUM_TILES);
    }
  }
  if (!primaryMask.some(Boolean)) return false;
  // When only cheaper actions fit, Ready lets the agent wait out the timer
  // without being forced to buy something or toggle the shop freeze.
  primaryMask[READY] = canFinish;
  const masks = [primaryMask, placeTileMaskFlat, equipTargetMaskFlat];
  let offset = binBuf.length - masks.reduce((n, mask) => n + mask.length, 0);
  for (const mask of masks) {
    binBuf.set(mask, offset);
    offset += mask.length;
  }
  return true;
}
