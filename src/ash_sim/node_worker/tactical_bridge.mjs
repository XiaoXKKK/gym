#!/usr/bin/env node
// ASH-RL v4 End-to-End Tactical Node.js IPC Bridge (Zero bot.js Crutch + Dyna SurrogateBattle).
//
// Features:
//   - 174-token full tactical observation (20,303 bytes zero-copy binary):
//       1 global + 36 battlefield tiles (4x9 with all V3_1 special tiles, 6 active devices,
//       blower vectors, ground/fly routes, Boss zones, live ally coverage) + 26 bonds +
//       5 shop + 23 units (range geometry + 4 item IDs) + 64 choices + 3 teammates + 16 waves.
//   - Factorized atomic 3-tuple actions (primary[128], arg_slot[36/18], arg_dir[4]):
//       place/move/swap unit @(row,col,dir), retreat board->bench, equip item->unit,
//       buy/sell/refresh/upgrade/freeze/command/pick_option/ready.
//   - ZERO auto_assist_on_ready crutch: `ready` calls pure `g.ready` without arrange()/equipItems().
//   - 80/20 Dyna SurrogateBattle: pauses before FieldRunner._runInstant() so Python GPU
//     fast_8m predicts normal rounds in <0.5 ms (0-tick settlement), while 20% normal rounds
//     and 100% Boss rounds run real Battle.js and emit audit samples for online fine-tuning.
//   - Atomic BC collector (`collect_tactical_bc_episode`) intercepting bot.js's real atomic
//     `g.move(row,col,dir)` and `g.equip(item,unit)` actions.

import { createHash } from 'node:crypto';
import readline from 'node:readline';
import { resolveReadyChoices } from './tactical_ready.mjs';
import { trackBossRounds, bossOutcome } from './boss_metrics.mjs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..', '..');
const SP_ROOT = path.join(REPO_ROOT, 'third_party', 'stronghold-protocol');
const modUrl = (rel) => pathToFileURL(path.join(SP_ROOT, rel)).href;
const SILENT_LOG = { info() {}, debug() {}, warn() {}, error() {} };

const { getData, getVersionData, setData } = await import(modUrl('server/data.js'));
const { rememberOfficialBounds } = await import(modUrl('shared/plugins/officialBounds.js'));
const { LOBBY_DEFAULT_VERSION, officialModeId, versionOfData } = await import(modUrl('shared/versions.js'));
const BOOT_VERSION = process.env.ASH_GAME_VERSION || LOBBY_DEFAULT_VERSION;
const bootData = getVersionData(BOOT_VERSION, { log: SILENT_LOG });
setData(bootData);
rememberOfficialBounds(bootData);

const {
  NUM_TILES, NUM_SHOP, NUM_BENCH, EXTRA_SHOP_CHOICE, BUY_BASE,
  REFRESH, UPGRADE, FREEZE, SELL_BENCH_BASE, SELL_BOARD_BASE,
  DESTROY_EQUIP_BASE, USE_COMMAND, EQUIP_BASE, PLACE_BASE, RETREAT_BASE,
  READY, PICK_OPTION_BASE, NUM_PRIMARY, DIRS, TACTICAL_BIN_BYTES,
  recordTacticalMove, makeRng, indexToRC, seatStateKey, shopSnapshotKey, encodeTacticalObservation,
  mapBotIntentToTacticalTuple, computeDangerHpPenalty, computeTerminalBossRewards, tacticalReturns,
} = await import('./tactical_encoding.mjs');
const { newPrepClock, actionMs, applyPrepClock } = await import('./prep_clock.mjs');

const { Match } = await import(modUrl('server/match/Match.js'));
const { VirtualScheduler } = await import(modUrl('server/match/scheduler.js'));
const { Battle } = await import(modUrl('server/sim/Battle.js'));
const { tileKey, parseKey, pieceDir } = await import(modUrl('server/match/board.js'));
const { botUseCommand } = await import(modUrl('server/match/bot.js'));
const { getBotStrategy } = await import(modUrl('server/match/botStrategies.js'));
const { defineBotStrategy } = await import(modUrl('server/match/botStrategyContract.js'));
const { PHASE } = await import(modUrl('shared/constants.js'));
const { normDir } = await import(modUrl('server/sim/dir.js'));
const { SURROGATE_BIN_BYTES, applyBotPresets, encodeSurrogateBattle, predictedLayerGains } = await import('./surrogate_bridge.mjs');

// Reserved exact-engine puzzles. Compare normalized seeds, including sandbox retries.
const BENCH_SEEDS = new Set([2100000101, 2100000102, 2100000103, 2100000104]);
function checkTrainingSeed(seed) {
  if (BENCH_SEEDS.has(seed >>> 0)) throw new Error('Reserved stronghold_bench seed');
}

const DIFF_MAP = {
  fast: 'FAST',
  standard: 'FUNNY',
  hazard: 'NORMAL',
  extreme: 'HARD',
  ultimate: 'ABYSS',
};
const VALID_BOT_STRATEGIES = new Set(['legacy', 'ioleta', 'adaptive', 'ioleta-adaptive']);
const MIXED_STRATEGIES = ['legacy', 'ioleta', 'adaptive', 'ioleta-adaptive'];
function resolveTeammateStrategySeats(modeCfg, seed, numSeats, controlledSet) {
  const raw = Array.isArray(modeCfg?.teammate_strategies) && modeCfg.teammate_strategies.length
    ? modeCfg.teammate_strategies.map(String)
    : ['mixed'];
  const out = {};
  for (let seat = 0; seat < numSeats; seat++) {
    if (controlledSet.has(seat)) continue;
    let choice = raw.length === 1 ? raw[0] : raw[(seat - 1) % raw.length];
    if (choice === 'mixed') {
      const idx = Math.abs((seed * 131 + seat * 17) | 0) % MIXED_STRATEGIES.length;
      choice = MIXED_STRATEGIES[idx];
    }
    out[String(seat)] = VALID_BOT_STRATEGIES.has(choice) ? choice : 'legacy';
  }
  return out;
}

// ---- Episode runtime state ----
let match = null;
let trackSettlement = false;
let lastSettlement = null;
let summary = null;
let idBuckets = null;

function configureTrainingWorker(m, enabled) {
  idBuckets = enabled ? new Map() : null;
  // FieldRunner drains events, then checks watchers before building a streaming snapshot.
  // Training consumes observations directly from Match. No seat receives streamed frames.
  if (enabled) m.watchersOf = () => [];
}
let currentModeCfg = {};
let controlledIds = ['p_0'];
let activePlayerId = 'p_0';
let lastRoundBySeat = new Map();
let prepRoundBySeat = new Map();
let lastLpBySeat = new Map();
let prepStepsBySeat = new Map();
const prepClocks = new Map();
let moveCountBySeat = new Map(); // pid -> Map(uid -> count this round)
let visitedTilesBySeat = new Map(); // pid -> Map(uid -> Set("r,c") left this round)
let selfRotatedBySeat = new Map(); // pid -> Set(uid) already placed/rotated in place
let lastBattleStatsBySeat = new Map(); // pid -> { killRatio, lpLoss, round }
let exactBattleStatsBySeat = new Map(); // pid -> { killRatio, lpLoss, round } from Match.settle()
let freezeBlockedShopBySeat = new Map();
let commandBlockedStateBySeat = new Map();
let bandMaskOverrideBySeat = new Map();
let lastObsMetaBySeat = new Map(); // pid -> { options, benchSlots, boardSlots, equipSlots }
let surrogateProb = 0.0;
let surrogateRng = makeRng(1);
let collectAudit = false;
let useRealUnite = false;
let waitFullMatch = false;
let surrogateBattles = 0;
let pendingSurrogate = []; // [{ battle, playerId, obsBin, round, isBoss }]
let pendingAudit = []; // [{ obsBin, targets, meta }]
let pausedStepCtx = null;

function resetSeatRoundTrackers(pid) {
  prepStepsBySeat.set(pid, 0);
  moveCountBySeat.set(pid, new Map());
  visitedTilesBySeat.set(pid, new Map());
  selfRotatedBySeat.set(pid, new Set());
}

function recordUnitMove(pid, uid, fromRC, toRC) {
  recordTacticalMove({ moveCountBySeat, selfRotatedBySeat, visitedTilesBySeat }, pid, uid, fromRC, toRC);
}

function recordBattleStatsFromResult(res, roundNum) {
  if (!res || res.synthetic || !res.perPlayer) return;
  for (const [pid, pp] of Object.entries(res.perPlayer)) {
    if (!pp) continue;
    const tot = Math.max(1, Number(pp.total || 0));
    const kil = Math.max(0, Number(pp.killed || 0));
    const killRatio = Math.min(1.0, kil / tot);
    const counted = (pp.leaked || []).filter((l) => l && l.counted !== false).length;
    lastBattleStatsBySeat.set(pid, { killRatio, lpLoss: counted, round: Number(roundNum || 1) });
  }
}

function trackRoundStats(m) {
  const origSettle = m.settle;
  if (typeof origSettle !== 'function') return;
  m.settle = function (plan, uniteResult) {
    const roundNum = Number(this.round || 1);
    const beforeLp = new Map();
    for (const ps of this.alivePlayers()) {
      beforeLp.set(ps.playerId, Math.max(0, Number(ps.lp || 0)));
    }
    const ret = origSettle.call(this, plan, uniteResult);
    for (const [pid, lpBefore] of beforeLp.entries()) {
      const ps = this.players.get(pid);
      const pp = this.lastResults?.get(pid);
      const tot = Math.max(1, Number(pp?.total || 0));
      const kil = Math.max(0, Number(pp?.killed || 0));
      const killRatio = Math.min(1.0, kil / tot);
      const lpAfter = Math.max(0, Number(ps?.lp || 0));
      const lpLoss = Math.max(0, lpBefore - lpAfter);
      exactBattleStatsBySeat.set(pid, { killRatio, lpLoss, round: roundNum });
    }
    return ret;
  };
}

function decisionKind(m, ps) {
  if (!m || !ps || summary || !ps.alive) return null;
  if (m.phase === PHASE.BAND_DRAFT && m.draftTurn() === ps.playerId) return 'band';
  if (m.phase === PHASE.SP_DRAFT && m.spTurn() === ps.playerId) return 'card';
  if (m.phase === PHASE.PREP && ps.alive && !ps.ready) return 'prep';
  return null;
}

function extractBattleTargets(pp, gd, durationSec) {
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

function createDynaBattleClass(tickCfg) {
  const normalFps = Math.max(10, Math.min(60, Number(tickCfg?.normal_fps ?? 30)));
  const bossFps = Math.max(10, Math.min(60, Number(tickCfg?.boss_fps ?? 30)));
  const enableJitter = Boolean(tickCfg?.enable_boss_frame_drop_jitter);
  const jitterMin = Math.max(5, Math.min(bossFps, Number(tickCfg?.jitter_min_fps ?? 15)));

  return class DynaBattle {
    constructor(opts = {}) {
      const kind = opts.kind || 'normal';
      const isBoss = kind === 'boss' || kind === 'hidden';
      const isPreview = Boolean(opts.quiet || String(opts.fieldId || '').startsWith('r'));
      const canUseSurrogate =
        kind === 'normal' &&
        !isPreview &&
        surrogateProb > 0.0 &&
        match &&
        Array.isArray(opts.players) &&
        opts.players.length === 1 &&
        surrogateRng() < surrogateProb;

      if (canUseSurrogate) {
        surrogateBattles++;
        this._isSurrogate = true;
        this._opts = opts;
        this.fieldId = opts.fieldId ?? null;
        this.kind = kind;
        this.rect = opts.rect ?? null;
        this.stageId = opts.stageId ?? null;
        this.round = Number(opts.round || match.round || 1);
        this.players = opts.players;
        this.finished = false;
        this.time = 0;
        this.tickCount = 0;
        this.errorCount = 0;
        this.errors = [];
        this._result = null;

        const pIn = opts.players[0];
        const ps = match.players.get(pIn.playerId);
        const obsBin = encodeSurrogateBattle(match, ps, opts, pIn);
        pendingSurrogate.push({
          battle: this,
          playerId: pIn.playerId,
          pIn,
          ps,
          opts,
          obsBin,
          round: this.round,
          isBoss: false,
        });
        return;
      }

      // Real Battle.js execution (20% normal audits + 100% Boss + 100% unite + 100% eval)
      this._isSurrogate = false;
      const real = new Battle({ ...opts, recordEvents: false });
      let effectiveFps = isBoss ? bossFps : normalFps;
      if (isBoss && enableJitter && real.rng) {
        const span = Math.max(1, bossFps - jitterMin + 1);
        effectiveFps = jitterMin + Math.floor(real.rng() * span);
      }
      real.dt = 1 / effectiveFps;
      this._real = real;
      this._auditPre = [];
      this._auditCaptured = false;
      if (collectAudit && !isPreview && (kind === 'normal' || isBoss) && match) {
        for (const pIn of opts.players || []) {
          const ps = match.players.get(pIn.playerId);
          if (!ps) continue;
          try {
            const obsBin = encodeSurrogateBattle(match, ps, opts, pIn);
            this._auditPre.push({
              playerId: pIn.playerId,
              obsBin,
              round: Number(opts.round || match.round || 1),
              isBoss: isBoss ? 1 : 0,
            });
          } catch {
            // Skip edge case
          }
        }
      }
    }

    get finished() {
      return this._isSurrogate ? this._surFinished : this._real.finished;
    }
    set finished(v) {
      if (this._isSurrogate) this._surFinished = Boolean(v);
      else if (this._real) this._real.finished = Boolean(v);
    }
    get time() {
      return this._isSurrogate ? this._surTime : this._real.time;
    }
    set time(v) {
      if (this._isSurrogate) this._surTime = v;
      else if (this._real) this._real.time = v;
    }
    get tickCount() {
      return this._isSurrogate ? this._surTicks : this._real.tickCount;
    }
    set tickCount(v) {
      if (this._isSurrogate) this._surTicks = v;
      else if (this._real) this._real.tickCount = v;
    }
    get errorCount() {
      return this._isSurrogate ? 0 : this._real.errorCount;
    }
    set errorCount(v) {
      if (!this._isSurrogate && this._real) this._real.errorCount = v;
    }
    get errors() {
      return this._isSurrogate ? this._surErrors : this._real.errors;
    }
    set errors(v) {
      if (this._isSurrogate) this._surErrors = v;
      else if (this._real) this._real.errors = v;
    }
    get fieldId() {
      return this._isSurrogate ? this._surFieldId : this._real.fieldId;
    }
    set fieldId(v) {
      if (this._isSurrogate) this._surFieldId = v;
      else if (this._real) this._real.fieldId = v;
    }
    get kind() {
      return this._isSurrogate ? this._surKind : this._real.kind;
    }
    set kind(v) {
      if (this._isSurrogate) this._surKind = v;
      else if (this._real) this._real.kind = v;
    }

    applySurrogatePrediction(pred) {
      const opts = this._opts;
      const pIn = opts.players[0];
      const pid = pIn.playerId;
      const gd = match?.gd;
      const cap = Number(gd?.lpCapPerRound || 30);
      const lpLoss = Math.max(0, Math.min(cap, Math.round(Number(pred.lp_loss || 0))));
      const spawns = Array.isArray(opts.spawns) ? opts.spawns : [];
      let total = 0;
      let sampleEnemyKey = null;
      for (const s of spawns) {
        if (!s || s.tag === 'part') continue;
        total += Math.max(1, Number(s.count || 1));
        if (!sampleEnemyKey && s.enemyKey) sampleEnemyKey = s.enemyKey;
      }
      total = Math.max(1, total);
      const leaked = [];
      const leakKey = useRealUnite && sampleEnemyKey ? sampleEnemyKey : '__surrogate_leak__';
      for (let i = 0; i < lpLoss; i++) {
        leaked.push({ enemyKey: leakKey, counted: true, lpr: 1 });
      }
      const perfect = lpLoss === 0;
      const killRatio = Math.max(0.0, Math.min(1.0, Number(pred.kill_ratio ?? (perfect ? 1.0 : 0.7))));
      const killed = Math.max(0, Math.min(total - lpLoss, Math.round(total * killRatio)));
      const resolved = Math.min(total, killed + lpLoss);
      const durationSec = Math.max(5.0, Math.min(120.0, Number(pred.duration_s || 30.0)));
      const coins = Math.max(0, Math.round(Number(pred.coins || 0)));

      const layerGains = predictedLayerGains(pIn, gd, Number(pred.layer_gain || 0));

      const unitsEnd = (pIn.units || []).map((u) => ({
        uid: u.uid,
        alive: true,
        hpPct: perfect ? 1.0 : 0.5,
        sp: 0,
      }));
      const perPlayer = {
        [pid]: {
          killed,
          total,
          resolved,
          leaked,
          perfect,
          layerGains,
          coins,
          damageDealt: killed * 25000,
          bossDamage: 0,
          healingDone: 0,
          deaths: 0,
          unitsEnd,
          unitStats: [],
        },
      };
      this._surTime = durationSec;
      this._result = {
        time: durationSec,
        reason: 'clear',
        perPlayer,
        killed,
        total,
        resolved,
        errors: 0,
        synthetic: false,
      };
      this._surFinished = true;
    }

    step() {
      if (this._isSurrogate) return;
      this._real.step();
    }
    forceEnd(reason) {
      if (this._isSurrogate) {
        if (!this._result) this.applySurrogatePrediction({ lp_loss: 0 });
        return;
      }
      this._real.forceEnd(reason);
    }
    result() {
      if (this._isSurrogate) {
        if (!this._result) this.applySurrogatePrediction({ lp_loss: 0 });
        recordBattleStatsFromResult(this._result, this.round || match?.round || 1);
        return this._result;
      }
      const res = this._real.result();
      recordBattleStatsFromResult(res, this._real.round || match?.round || 1);
      if (!this._auditCaptured && this._auditPre.length > 0 && match && !res?.synthetic) {
        this._auditCaptured = true;
        for (const item of this._auditPre) {
          const pp = res?.perPlayer?.[item.playerId];
          if (!pp) continue;
          pendingAudit.push({
            obsBin: item.obsBin,
            targets: extractBattleTargets(pp, match.gd, res.time),
            meta: [0, item.round, item.isBoss, 0],
          });
        }
      }
      return res;
    }
    snapshot() {
      if (this._isSurrogate) {
        return { fieldId: this._surFieldId, t: this._surTime || 0, units: [], dp: 0, killed: 0, total: 0, resolved: 0 };
      }
      return this._real.snapshot();
    }
    drainEvents() {
      return this._isSurrogate ? [] : this._real.drainEvents();
    }
    fieldMeta() {
      if (this._isSurrogate) {
        return { fieldId: this._surFieldId, kind: this._surKind, rect: this.rect, stageId: this.stageId, units: [] };
      }
      return this._real.fieldMeta();
    }
    on(ev, fn) {
      return this._isSurrogate ? null : this._real.on(ev, fn);
    }
    off(ev, fn) {
      if (!this._isSurrogate) this._real.off(ev, fn);
    }
  };
}

function advanceUntilDecision(maxVirtualSteps = 600000) {
  if (!match) return { kind: 'done', next: null };
  for (let i = 0; i < maxVirtualSteps; i++) {
    if (summary) return { kind: 'done', next: null };
    if (trackSettlement && match.phase === PHASE.SETTLE && lastSettlement?.round !== match.round) {
      lastSettlement = { round: match.round, unite: match.uniteResultView };
    }
    if (pendingSurrogate.length > 0) {
      return { kind: 'need_surrogate', next: null };
    }

    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      if (!ps || !ps.alive) continue;
      if (match.phase === PHASE.INFO_CHECK && !ps.infoReady) {
        if (match.bondChoice?.picked === null) {
          match.handle(pid, { t: 'g.bondGroup', idx: 0, setupRevision: match.setupRevision });
        }
        match.handle(pid, { t: 'g.infoReady', setupRevision: match.setupRevision });
      } else if (match.phase === PHASE.CUSTOM_CHECK && ps.diyBring == null) {
        if (typeof match._diyChoice === 'function') {
          match.handle(pid, { t: 'g.diyBring', slots: match._diyChoice(ps) });
        }
      }
    }

    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      const kind = decisionKind(match, ps);
      if (kind) {
        if (kind === 'prep' && (prepRoundBySeat.get(pid) ?? 0) !== match.round) {
          prepRoundBySeat.set(pid, match.round);
          resetSeatRoundTrackers(pid);
        }
        let obs;
        if (kind === 'prep') {
          if (prepClocks.get(pid)?.round !== match.round) {
            prepClocks.set(pid, newPrepClock(match.gd, match.round));
          }
          const clock = prepClocks.get(pid);
          if (clock.expired) continue;
          obs = buildTacticalObservation(pid, kind, match, clock);
          if (!applyPrepClock(obs, clock)) {
            // Wait for other seats. SP handles the deadline, including pending choices.
            clock.expired = true;
            clock.remaining = 0;
            if (!match.deadline) {
              match.setDeadline(clock.total / 1000, () => match.prepDeadline(), { silent: true });
            }
            continue;
          }
        }
        activePlayerId = pid;
        return { kind: 'decision', next: { playerId: pid, kind }, obs };
      }
    }

    if (controlledIds.every((pid) => !match.players.get(pid)?.alive)) {
      const anyAliveInMatch = [...match.players.values()].some((p) => p?.alive);
      const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
      if (waitFullMatch || !anyAliveInMatch || Number(match.round || 0) >= bossRound) {
        const flushLimit = waitFullMatch ? 400000 : 50000;
        let flushSteps = 0;
        while (!summary && flushSteps < flushLimit && match.sched.runNext()) {
          if (pendingSurrogate.length > 0) {
            return { kind: 'need_surrogate', next: null };
          }
          flushSteps += 1;
        }
      }
      return { kind: 'done', next: null };
    }

    if (!match.sched.runNext()) break;
  }
  return { kind: 'done', next: null };
}

function buildTacticalObservation(pid, kind, mObj = match, clock = null) {
  const obs = encodeTacticalObservation(pid, kind, mObj, {
    timedPrep: Boolean(clock),
    idBuckets, currentModeCfg, prepStepsBySeat, moveCountBySeat, visitedTilesBySeat,
    selfRotatedBySeat, freezeBlockedShopBySeat, commandBlockedStateBySeat, bandMaskOverrideBySeat,
  });
  lastObsMetaBySeat.set(pid, obs.meta);
  return obs;
}

function executeTacticalAction(pid, primary, argSlot, argDir) {
  const ps = match.players.get(pid);
  const kind = decisionKind(match, ps);
  if (!kind) return { ok: false, error: 'NO_DECISION' };
  const meta = lastObsMetaBySeat.get(pid);
  if (kind === 'prep') {
    prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
  }

  if (primary >= BUY_BASE && primary < REFRESH) {
    return match.handle(pid, { t: 'g.buy', slot: primary - BUY_BASE });
  }
  if (primary === REFRESH) {
    freezeBlockedShopBySeat.delete(pid);
    return match.handle(pid, { t: 'g.refresh' });
  }
  if (primary === UPGRADE) {
    return match.handle(pid, { t: 'g.levelUp' });
  }
  if (primary === FREEZE) {
    const res = match.handle(pid, { t: 'g.freeze' });
    freezeBlockedShopBySeat.set(pid, shopSnapshotKey(ps.privateView(), match.round));
    return res;
  }
  if (primary >= SELL_BENCH_BASE && primary < SELL_BOARD_BASE) {
    const piece = meta?.benchSlots?.[primary - SELL_BENCH_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BENCH' };
    return match.handle(pid, { t: 'g.sell', uid: piece.uid });
  }
  if (primary >= SELL_BOARD_BASE && primary < DESTROY_EQUIP_BASE) {
    const piece = meta?.boardSlots?.[primary - SELL_BOARD_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BOARD' };
    return match.handle(pid, { t: 'g.sell', uid: piece.uid });
  }
  if (primary >= DESTROY_EQUIP_BASE && primary < USE_COMMAND) {
    const piece = meta?.equipSlots?.[primary - DESTROY_EQUIP_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_EQUIP' };
    return match.handle(pid, { t: 'g.destroy', uid: piece.uid });
  }
  if (primary === USE_COMMAND) {
    try {
      const ok = Boolean(botUseCommand(match, ps, false) || botUseCommand(match, ps, true));
      if (!ok) {
        commandBlockedStateBySeat.set(pid, seatStateKey(ps, match.round));
        return { ok: false, error: 'COMMAND_NO_TARGET' };
      }
      return { ok: true };
    } catch {
      commandBlockedStateBySeat.set(pid, seatStateKey(ps, match.round));
      return { ok: false, error: 'COMMAND_FAILED' };
    }
  }
  if (primary >= EQUIP_BASE && primary < PLACE_BASE) {
    const item = meta?.equipSlots?.[primary - EQUIP_BASE];
    const target =
      argSlot < NUM_BENCH
        ? meta?.benchSlots?.[argSlot]
        : meta?.boardSlots?.[argSlot - NUM_BENCH];
    if (!item || !target) return { ok: false, error: 'BAD_EQUIP_PAIR' };
    return match.handle(pid, { t: 'g.equip', itemUid: item.uid, targetUid: target.uid });
  }
  if (primary >= PLACE_BASE && primary < RETREAT_BASE) {
    const u = primary - PLACE_BASE;
    const fromBoard = u >= NUM_BENCH;
    const piece = fromBoard ? meta?.boardSlots?.[u - NUM_BENCH] : meta?.benchSlots?.[u];
    if (!piece) return { ok: false, error: 'EMPTY_UNIT' };
    let srcRC = null;
    if (fromBoard) {
      for (const [k, v] of ps.board?.entries() || []) {
        if (v && v.uid === piece.uid) {
          srcRC = parseKey(k);
          break;
        }
      }
    }
    const [row, col] = indexToRC(Math.max(0, Math.min(NUM_TILES - 1, argSlot)));
    const dir = DIRS[Math.max(0, Math.min(3, argDir))] || 'RIGHT';
    if (srcRC && srcRC[0] === row && srcRC[1] === col && normDir(pieceDir(piece)) === dir) {
      recordUnitMove(pid, piece.uid, srcRC, [row, col]);
      return { ok: true, noop: true, wasted: true };
    }
    const res = match.handle(pid, { t: 'g.move', uid: piece.uid, to: { area: 'board', row, col }, dir });
    if (res?.ok !== false) {
      recordUnitMove(pid, piece.uid, srcRC, [row, col]);
    }
    return res;
  }
  if (primary >= RETREAT_BASE && primary < READY) {
    const piece = meta?.boardSlots?.[primary - RETREAT_BASE];
    const freeIdx = (ps.hand || []).findIndex((p) => !p);
    if (!piece || freeIdx < 0) return { ok: false, error: 'RETREAT_FAILED' };
    let srcRC = null;
    for (const [k, v] of ps.board?.entries() || []) {
      if (v && v.uid === piece.uid) {
        srcRC = parseKey(k);
        break;
      }
    }
    const res = match.handle(pid, { t: 'g.move', uid: piece.uid, to: { area: 'hand', idx: freeIdx } });
    if (res?.ok !== false) {
      recordUnitMove(pid, piece.uid, srcRC, null);
    }
    return res;
  }
  if (primary === READY) {
    // ZERO bot.js arrange() / equipItems() crutch! Only clear mandatory open popups & overflow stash.
    resolveReadyChoices(match, ps);
    if (ps.tempBlocksReady) {
      ps.resolveTemp();
    }
    if (ps.tempBlocksReady) {
      for (const p of ps.tempPieces()) {
        if (!p) continue;
        const slot = typeof ps.handSlot === 'function' ? ps.handSlot(p.kind) : -1;
        if (slot >= 0) {
          const area = ps.equipHand && p.kind === 'item' ? 'temp' : 'hand';
          match.handle(pid, { t: 'g.move', uid: p.uid, to: { area, idx: slot } });
        } else if (p.kind === 'chess') {
          match.handle(pid, { t: 'g.sell', uid: p.uid });
        } else {
          match.handle(pid, { t: 'g.destroy', uid: p.uid });
        }
      }
    }
    return match.handle(pid, { t: 'g.ready', ready: true });
  }
  if (primary >= PICK_OPTION_BASE && primary < NUM_PRIMARY) {
    if (kind === 'prep' && primary === PICK_OPTION_BASE + EXTRA_SHOP_CHOICE &&
        !meta.options.length && meta.primaryMask[primary]) {
      return match.handle(pid, { t: 'g.buy', slot: NUM_SHOP });
    }
    const opt = meta?.options?.[primary - PICK_OPTION_BASE];
    if (!opt?.intent) return { ok: false, error: 'NO_OPTION' };
    return match.handle(pid, opt.intent);
  }
  return { ok: false, error: 'UNKNOWN_PRIMARY' };
}

function flushPendingAudit() {
  if (pendingAudit.length === 0) return { auditBins: null, auditTargets: [], auditMeta: [] };
  const items = pendingAudit.splice(0);
  const auditBins = Buffer.concat(items.map((x) => x.obsBin));
  const auditTargets = [];
  const auditMeta = [];
  for (const x of items) {
    for (const v of x.targets) auditTargets.push(v);
    for (const v of x.meta) auditMeta.push(v);
  }
  return { auditBins, auditTargets, auditMeta, auditCount: items.length };
}

function buildNeedSurrogateResponse() {
  const bins = Buffer.concat(pendingSurrogate.map((p) => p.obsBin));
  return {
    _binPayload: bins,
    status: 'need_surrogate',
    count: pendingSurrogate.length,
    bin_obs_bytes: bins.length,
  };
}

function finalizeStepResponse(ctx, adv) {
  const { actingPid, actingSeat, execRes } = ctx;
  const next = adv.next;
  const nextPid = next?.playerId || actingPid;
  const ps = match.players.get(actingPid);
  const nowRound = Math.max(1, Number(match.round || 1));
  const nowLp = Math.max(0, Number(ps?.lp || 0));
  const prevRound = lastRoundBySeat.get(actingPid) ?? 1;
  const prevLp = lastLpBySeat.get(actingPid) ?? nowLp;
  const rc = currentModeCfg?.reward || {};
  const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
  const killRatioBonus = Number(rc.kill_ratio_bonus ?? 0.03);
  const dangerScale = Number(rc.low_hp_danger_scale ?? 1.0);

  const terminated = Boolean(summary) || next === null;
  let coopReward = 0.0;
  let compReward = 0.0;
  let infoBattleStat = null;
  if (nowRound > prevRound || terminated) {
    const eb = exactBattleStatsBySeat.get(actingPid);
    if (eb) {
      exactBattleStatsBySeat.delete(actingPid);
      infoBattleStat = eb;
    }
  }
  if (ps?.alive && nowRound > prevRound) {
    const baseClear = Number(rc.round_clear_bonus ?? 0.12);
    const useConvex = rc.round_clear_convex !== false;
    for (let r = prevRound + 1; r <= nowRound; r++) {
      const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
      coopReward += baseClear * w;
    }
    const bStat = lastBattleStatsBySeat.get(actingPid);
    if (bStat) {
      lastBattleStatsBySeat.delete(actingPid);
      coopReward += killRatioBonus * bStat.killRatio;
      if (!infoBattleStat) infoBattleStat = bStat;
    }
  }
  if (nowLp < prevLp) {
    coopReward -= computeDangerHpPenalty(prevLp, nowLp, dangerScale);
  }
  if (execRes?.wasted) coopReward -= 0.005;
  if (!execRes?.ok && !execRes?.noop) coopReward -= 0.01;

  let terminalByPid = null;
  if (terminated) {
    if (summary) {
      terminalByPid = computeTerminalBossRewards(summary, match, currentModeCfg);
      const mine = terminalByPid[actingPid];
      if (mine) {
        compReward += mine.competitiveBonus;
        coopReward += mine.terminalReward - mine.competitiveBonus;
      }
    } else if (!ps?.alive) {
      coopReward -= Number(rc.elimination_penalty ?? 0.0);
    }
  }

  lastRoundBySeat.set(actingPid, nowRound);
  lastLpBySeat.set(actingPid, nowLp);
  const obs = adv.obs ?? buildTacticalObservation(nextPid, terminated ? null : next?.kind || null);

  const pSummary = summary?.players?.find((p) => p.playerId === actingPid);
  const teamBossDmg = (summary?.players || []).reduce(
    (acc, p) => acc + Math.max(0, Number(p?.stats?.bossDamage || 0)),
    0
  );
  const bossMaxHp = Math.max(0, Number(match?.bossPool?.maxHp || 0));
  // SP victory only means the assault was won. The hidden pool can still have HP.
  const bossPoolProgress = bossMaxHp > 0
    ? Math.max(0, Math.min(1, 1 - match.bossPool.hp / bossMaxHp)) : 0.0;
  const myTerm = terminalByPid?.[actingPid] || null;
  const seatCoop = {};
  const seatComp = {};
  const seatShares = {};
  const seatMvp = {};
  const seatBands = {};
  for (const p of match.players.values()) seatBands[`seat_${p.seat}`] = String(p.bandId || '');
  if (terminalByPid) {
    for (const entry of Object.values(terminalByPid)) {
      const k = `seat_${entry.seat}`;
      seatCoop[k] = entry.terminalReward - entry.competitiveBonus;
      seatComp[k] = entry.competitiveBonus;
      seatShares[k] = entry.bossShare;
      seatMvp[k] = Boolean(entry.isMvp);
    }
  }

  const audit = flushPendingAudit();
  const payload = audit.auditBins ? Buffer.concat([obs.binBuf, audit.auditBins]) : obs.binBuf;
  return {
    _binPayload: payload,
    status: 'ok',
    acting_seat: actingSeat,
    active_seat: Number(match.players.get(nextPid)?.seat || 0),
    reward: coopReward + compReward,
    terminated,
    bin_obs_bytes: payload.length,
    obs_bytes: TACTICAL_BIN_BYTES,
    audit_count: audit.auditCount || 0,
    audit_targets: audit.auditTargets,
    audit_meta: audit.auditMeta,
    info: {
      exec_ok: Boolean(execRes?.ok),
      exec_error: execRes?.error ?? null,
      acting_seat: actingSeat,
      decision_kind: next?.kind ?? null,
      round: nowRound,
      prep_steps: ctx.prepSteps ?? 0,
      prep_action_s: (ctx.cost ?? 0) / 1000,
      prep_timed_out: ctx.clock?.expired ?? false,
      ...clockInfo(nextPid, next?.kind),
      coop_reward: coopReward,
      comp_reward: compReward,
      victory: summary ? Boolean(summary.victory) : null,
      has_full_summary: Boolean(summary),
      ...(summary ? bossOutcome(match, summary) : {}),
      ...(terminated ? {
        exact_engine: match.BattleClass === Battle,
        surrogate_battles: surrogateBattles,
        terminal_reason: summary?.reason ?? null,
        handler_errors: Number(match.dispatcher?.errors || 0) + match.sched.errors.length,
      } : {}),
      rounds_passed: summary ? Number(summary.roundsPassed || 0) : nowRound - 1,
      last_battle_kill_ratio: infoBattleStat ? infoBattleStat.killRatio : null,
      last_battle_lp_loss: infoBattleStat ? infoBattleStat.lpLoss : null,
      last_battle_round: infoBattleStat ? infoBattleStat.round : null,
      boss_damage: Number(pSummary?.stats?.bossDamage || 0),
      team_boss_damage: teamBossDmg,
      boss_pool_progress: bossPoolProgress,
      boss_damage_share: Number(myTerm?.bossShare || 0),
      is_boss_mvp: Boolean(myTerm?.isMvp),
      match_errors: match.errorCount,
      sim_errors: match.simErrors,
      band_id: String(ps?.bandId || ''),
      seat_bands: seatBands,
      ...(terminalByPid
        ? {
            seat_coop_terminal_rewards: seatCoop,
            seat_comp_terminal_rewards: seatComp,
            seat_boss_shares: seatShares,
            seat_is_mvp: seatMvp,
          }
        : {}),
    },
  };
}

function clockInfo(pid, kind) {
  const clock = kind === 'prep' ? prepClocks.get(pid) : null;
  return {
    prep_total_s: (clock?.total ?? 0) / 1000,
    prep_remaining_s: (clock?.remaining ?? 0) / 1000,
  };
}

function handleReset(msg) {
  prepClocks.clear();
  trackSettlement = false;
  lastSettlement = null;
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  lastRoundBySeat = new Map();
  prepRoundBySeat = new Map();
  lastLpBySeat = new Map();
  prepStepsBySeat = new Map();
  moveCountBySeat = new Map();
  visitedTilesBySeat = new Map();
  selfRotatedBySeat = new Map();
  lastBattleStatsBySeat = new Map();
  exactBattleStatsBySeat = new Map();
  freezeBlockedShopBySeat = new Map();
  commandBlockedStateBySeat = new Map();
  bandMaskOverrideBySeat = new Map();
  lastObsMetaBySeat = new Map();
  pendingSurrogate = [];
  pendingAudit = [];
  pausedStepCtx = null;

  currentModeCfg = msg.mode || {};
  const gameVersion = currentModeCfg.game_version || BOOT_VERSION;
  const fmt = String(currentModeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(currentModeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;

  const targetSurrogateProb = Math.max(0.0, Math.min(1.0, Number(msg.surrogate_prob ?? 0.0)));
  const targetCollectAudit = Boolean(msg.collect_audit);
  const targetBotRehearsal = Math.max(0, Number(msg.bot_rehearsal ?? 0));
  const requestedStartRound = Math.max(1, Math.min(14, Math.trunc(Number(msg.start_round ?? (msg.endgame_sandbox ? 11 : 1)))));
  surrogateProb = targetSurrogateProb;
  surrogateRng = makeRng(seed * 747796405 + 2891336453);
  collectAudit = targetCollectAudit;
  useRealUnite = Boolean(msg.use_real_unite);
  waitFullMatch = Boolean(msg.wait_full_match);

  const requestedSeats =
    Array.isArray(msg.controlled_seats) && msg.controlled_seats.length
      ? msg.controlled_seats.map(Number).filter((s) => s >= 0 && s < numSeats)
      : [0];
  const controlledSet = new Set(requestedSeats.length ? requestedSeats : [0]);

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  if (versionOfData(getData()) !== gameVersion) {
    setData(data);
    rememberOfficialBounds(data);
  }
  let resolvedModeId = currentModeCfg.mode_id || null;
  if (!resolvedModeId) {
    resolvedModeId =
      fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny
        ? 'mode_single_funny'
        : officialModeId(data.config, roomMode, difficulty);
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length ? msg.loadout : null;
  const diyCfg = msg.diy && typeof msg.diy === 'object' && Object.keys(msg.diy).length ? msg.diy : null;

  const spawnMatch = (epSeed, startAsAllBots) => {
    if (!msg.exact_engine) checkTrainingSeed(epSeed);
    if (match) {
      match.dispose();
      match = null;
    }
    summary = null;
    surrogateBattles = 0;
    pendingSurrogate = [];
    pendingAudit = [];
    const botStrategySeats = resolveTeammateStrategySeats(
      currentModeCfg,
      epSeed,
      numSeats,
      startAsAllBots ? new Set() : controlledSet
    );
    const seats = [];
    controlledIds = [];
    for (let i = 0; i < numSeats; i++) {
      const isControlled = controlledSet.has(i);
      const pid = isControlled ? `p_${i}` : `ai_${i}`;
      if (isControlled) controlledIds.push(pid);
      seats.push({
        seat: i,
        playerId: pid,
        name: isControlled ? `RL4-${i}` : `AI-${i + 1}`,
        isBot: startAsAllBots ? true : !isControlled,
        connected: true,
        ...(isControlled && loadoutCfg ? { loadout: loadoutCfg } : {}),
        ...(isControlled && diyCfg ? { diy: diyCfg } : {}),
      });
    }
    match = new Match({
      roomCode: 'RL4',
      mode: roomMode,
      difficulty: resolvedDiff,
      modeId: resolvedModeId,
      version: gameVersion,
      seats,
      seed: epSeed,
      data,
      log: SILENT_LOG,
      scheduler: new VirtualScheduler(),
      BattleClass: msg.exact_engine ? Battle : createDynaBattleClass(currentModeCfg.tick_rate),
      clientCombat: false,
      battleContent: 'full',
      botRehearsal: startAsAllBots ? 0 : targetBotRehearsal,
      botStrategy: 'legacy',
      botStrategySeats,
      send: () => true,
      broadcast: () => {},
      onEnd: (s) => {
        summary = s;
      },
    });
    trackBossRounds(match);
    trackRoundStats(match);
    configureTrainingWorker(match, msg.training_worker === true && !msg.exact_engine);
    applyBotPresets(match, seats);
    match.start();
  };

  let actualStartRound = 1;
  if (requestedStartRound > 1) {
    // v4.3 Endgame Sandbox: fast-forward R1..(start_round-1) with real Battle.js bot play,
    // then invoke official Match.acceptAiHandover() at untouched Round start_round PHASE.PREP.
    surrogateProb = 0.0;
    collectAudit = false;
    let handedOver = false;
    for (let attempt = 0; attempt < (msg.exact_engine ? 1 : 3); attempt++) {
      const attSeed = seed + attempt * 7919;
      spawnMatch(attSeed, true);
      let ffSteps = 0;
      while (
        !summary &&
        ffSteps < 400000 &&
        !(match.phase === PHASE.PREP && Number(match.round || 0) >= requestedStartRound)
      ) {
        if (!match.sched.runNext()) break;
        ffSteps += 1;
      }
      if (!summary && match.phase === PHASE.PREP && Number(match.round || 0) >= requestedStartRound) {
        const aliveControlled = controlledIds.filter((cid) => match.players.get(cid)?.alive);
        if (aliveControlled.length > 0) {
          for (const cid of aliveControlled) {
            const ps = match.players.get(cid);
            const result = match.acceptAiHandover(cid, `RL4-${ps.seat}`);
            if (!result.ok) throw new Error(`AI handover failed for ${cid}: ${result.error}`);
          }
          match.botRehearsal = targetBotRehearsal;
          actualStartRound = Number(match.round || requestedStartRound);
          handedOver = true;
          break;
        }
      }
    }
    surrogateProb = targetSurrogateProb;
    collectAudit = targetCollectAudit;
    lastBattleStatsBySeat = new Map();
    exactBattleStatsBySeat = new Map();
    pendingAudit = [];
    if (!handedOver) {
      spawnMatch(seed, false);
      actualStartRound = 1;
    }
  } else {
    spawnMatch(seed, false);
  }

  for (const cid of controlledIds) {
    const ps = match.players.get(cid);
    lastRoundBySeat.set(cid, Math.max(1, Number(match.round || 1)));
    lastLpBySeat.set(cid, Math.max(0, Number(ps?.lp || 0)));
    prepRoundBySeat.set(cid, actualStartRound > 1 ? Number(match.round || 1) : 0);
    resetSeatRoundTrackers(cid);
  }
  const adv = advanceUntilDecision();
  const pid = adv.next?.playerId || controlledIds[0];
  const obs = adv.obs ?? buildTacticalObservation(pid, adv.next?.kind || null);
  return {
    _binPayload: obs.binBuf,
    status: 'ok',
    active_seat: Number(match.players.get(pid)?.seat || 0),
    bin_obs_bytes: TACTICAL_BIN_BYTES,
    obs_bytes: TACTICAL_BIN_BYTES,
    audit_count: 0,
    audit_targets: [],
    audit_meta: [],
    info: {
      game_version: gameVersion,
      mode_id: resolvedModeId,
      seed: match.seed,
      stage_id: match.stageId,
      boss_id: match.bossId,
      start_round: actualStartRound,
      round: Number(match.round || 1),
      decision_kind: adv.next?.kind || null,
      ...clockInfo(pid, adv.next?.kind),
      teammate_visibility: String(currentModeCfg?.teammate_visibility || 'visible'),
    },
  };
}

function decisionState() {
  if (!match || match.BattleClass !== Battle) throw new Error('Exact engine required');
  const own = match.players.get(activePlayerId).privateView();
  trackSettlement = true;
  const players = match.order.map(ps => [ps.privateView(), ps.stats]);
  const rng = ['rngSetup', 'rngShop', 'rngWaves', 'rngDraft', 'rngBots', 'rngMeta'];
  const state = [
    match.seed, activePlayerId, controlledIds, match.publicView(), players, match.wave,
    match.pool.entries, match.itemPool.debt, rng.map(key => match[key].state()),
    match.sched._q.map(({ id, at, every, cancelled }) => [id, at, every, cancelled]),
    prepStepsBySeat, moveCountBySeat, visitedTilesBySeat, selfRotatedBySeat,
    freezeBlockedShopBySeat, commandBlockedStateBySeat, lastRoundBySeat, lastLpBySeat,
    lastBattleStatsBySeat, prepClocks, summary,
  ];
  const encoded = JSON.stringify(state, (_, value) =>
    value instanceof Map || value instanceof Set ? [...value] : value);
  return {
    digest: createHash('sha256').update(encoded).digest('hex'), own, settlement: lastSettlement,
    mode_id: match.gd.modeId,
    enemy_scales: Array.from({length: 15}, (_, n) => match.gd.enemyScale(n + 1)),
    stats: match.order.map(ps => ({ seat: ps.seat, lp: ps.lp, ...ps.stats })),
  };
}

function handleStep(msg) {
  if (!match) throw new Error('Match not initialized; call reset first.');
  const actingPid = activePlayerId;
  const psBefore = match.players.get(actingPid);
  const actingSeat = Number(psBefore?.seat ?? 0);
  const primNum = Number(msg.primary);
  const clock = decisionKind(match, psBefore) === 'prep' ? prepClocks.get(actingPid) : null;
  const duration = clock ? actionMs(primNum, lastObsMetaBySeat.get(actingPid).options) : 0;
  const wait = clock && primNum === READY && duration > clock.remaining;
  const cost = wait ? clock.remaining : duration;
  if (clock && (clock.expired || cost > clock.remaining)) {
    throw Error('Action exceeds remaining preparation time');
  }
  const execRes = wait ? { ok: true } : executeTacticalAction(
    actingPid,
    primNum,
    Number(msg.arg_slot ?? 0),
    Number(msg.arg_dir ?? 0)
  );
  if (clock) clock.remaining -= cost;
  const ctx = { actingPid, actingSeat, execRes, clock, cost,
    prepSteps: clock ? prepStepsBySeat.get(actingPid) : 0 };
  const adv = advanceUntilDecision();
  if (adv.kind === 'need_surrogate') {
    pausedStepCtx = ctx;
    return buildNeedSurrogateResponse();
  }
  return finalizeStepResponse(ctx, adv);
}

function handleSurrogateResults(msg) {
  const results = Array.isArray(msg.results) ? msg.results : [];
  const items = pendingSurrogate.splice(0);
  for (let i = 0; i < items.length; i++) {
    items[i].battle.applySurrogatePrediction(results[i] || { lp_loss: 0 });
  }
  const adv = advanceUntilDecision();
  if (adv.kind === 'need_surrogate') {
    return buildNeedSurrogateResponse();
  }
  const ctx = pausedStepCtx || { actingPid: activePlayerId, actingSeat: 0, execRes: { ok: true } };
  pausedStepCtx = null;
  return finalizeStepResponse(ctx, adv);
}

function handleCollectTacticalBcEpisode(msg) {
  checkTrainingSeed(msg.seed);
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  currentModeCfg = msg.mode || {};
  lastRoundBySeat = new Map();
  prepRoundBySeat = new Map();
  lastLpBySeat = new Map();
  prepStepsBySeat = new Map();
  moveCountBySeat = new Map();
  visitedTilesBySeat = new Map();
  selfRotatedBySeat = new Map();
  lastBattleStatsBySeat = new Map();
  exactBattleStatsBySeat = new Map();
  freezeBlockedShopBySeat = new Map();
  commandBlockedStateBySeat = new Map();
  bandMaskOverrideBySeat = new Map();
  lastObsMetaBySeat = new Map();
  pendingSurrogate = [];
  pendingAudit = [];
  surrogateProb = 0.0;
  collectAudit = false;
  waitFullMatch = false;

  const gameVersion = currentModeCfg.game_version || BOOT_VERSION;
  const fmt = String(currentModeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(currentModeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;
  const minRoundsKeep = Number(msg.min_rounds_keep ?? (isAlliance ? 11 : 8));
  const keepVictoryOnly = Boolean(msg.keep_victory_only);
  const gamma = Number(msg.gamma ?? 1.0);
  const botRehearsal = Math.max(0, Number(msg.bot_rehearsal ?? 2));

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  if (versionOfData(getData()) !== gameVersion) {
    setData(data);
    rememberOfficialBounds(data);
  }
  let resolvedModeId = currentModeCfg.mode_id || null;
  if (!resolvedModeId) {
    resolvedModeId =
      fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny
        ? 'mode_single_funny'
        : officialModeId(data.config, roomMode, difficulty);
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const seatStratNames = resolveTeammateStrategySeats(currentModeCfg, seed, numSeats, new Set());
  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length ? msg.loadout : null;
  const diyCfg = msg.diy && typeof msg.diy === 'object' && Object.keys(msg.diy).length ? msg.diy : null;

  const seats = [];
  const recordsByPid = new Map();
  const inRecordByPid = new Map();
  for (let i = 0; i < numSeats; i++) {
    const pid = `ai_${i}`;
    recordsByPid.set(pid, []);
    inRecordByPid.set(pid, false);
    seats.push({
      seat: i,
      playerId: pid,
      name: `BC4-${i + 1}`,
      isBot: true,
      connected: true,
      ...(loadoutCfg ? { loadout: loadoutCfg } : {}),
      ...(diyCfg ? { diy: diyCfg } : {}),
    });
  }

  const prepareTuple = (pid, kind, intent) => {
    if (!match || inRecordByPid.get(pid)) return null;
    inRecordByPid.set(pid, true);
    try {
      const obs = buildTacticalObservation(pid, kind, match);
      const meta = lastObsMetaBySeat.get(pid);
      const tuple = mapBotIntentToTacticalTuple(pid, kind, intent, meta);
      if (!tuple) return null;
      const psNow = match.players.get(pid);
      const bStat = lastBattleStatsBySeat.get(pid);
      let killRatio = 0.0;
      if (bStat) {
        lastBattleStatsBySeat.delete(pid);
        killRatio = bStat.killRatio;
      }
      return {
        obsBin: obs.binBuf,
        action: tuple,
        round: Math.max(1, Number(match.round || 1)),
        lp: Math.max(0, Number(psNow?.lp || 0)),
        killRatio,
      };
    } catch {
      return null;
    } finally {
      inRecordByPid.set(pid, false);
    }
  };

  const botStrategySeats = {};
  for (let s = 0; s < numSeats; s++) {
    const baseName = seatStratNames[String(s)] || 'legacy';
    const baseStrat = getBotStrategy(baseName);
    botStrategySeats[String(s)] = defineBotStrategy({
      id: `v4rec-${baseName}-${s}`,
      base: baseStrat,
      pickBand(m, ps) {
        const pid = ps.playerId;
        let obs = null;
        let meta = null;
        try {
          obs = buildTacticalObservation(pid, 'band', m);
          meta = lastObsMetaBySeat.get(pid);
        } catch {
          obs = null;
        }
        const chosenId = baseStrat.pickBand(m, ps);
        if (obs && meta && chosenId) {
          const tuple = mapBotIntentToTacticalTuple(pid, 'band', { t: 'g.band', bandId: chosenId }, meta);
          if (tuple) {
            recordsByPid.get(pid)?.push({
              obsBin: obs.binBuf,
              action: tuple,
              round: Math.max(1, Number(m.round || 1)),
            });
          }
        }
        return chosenId;
      },
      pickCard(m, ps, cards, available) {
        const pid = ps.playerId;
        let obs = null;
        let meta = null;
        try {
          obs = buildTacticalObservation(pid, 'card', m);
          meta = lastObsMetaBySeat.get(pid);
        } catch {
          obs = null;
        }
        const chosenIdx = baseStrat.pickCard(m, ps, cards, available);
        const cardIdx = cards?.[chosenIdx]?.idx ?? chosenIdx;
        if (obs && meta && cardIdx != null) {
          const tuple = mapBotIntentToTacticalTuple(pid, 'card', { t: 'g.choice', idx: cardIdx }, meta);
          if (tuple) {
            recordsByPid.get(pid)?.push({
              obsBin: obs.binBuf,
              action: tuple,
              round: Math.max(1, Number(m.round || 1)),
            });
          }
        }
        return chosenIdx;
      },
      *prepBegin(m, ps, opts) {
        prepRoundBySeat.set(ps.playerId, m.round);
        resetSeatRoundTrackers(ps.playerId);
        return yield* baseStrat.prepBegin(m, ps, opts);
      },
      *prepEnd(m, ps, job) {
        const res = yield* baseStrat.prepEnd(m, ps, job);
        if (ps.alive && ps.ready) {
          const wasReady = ps.ready;
          ps.ready = false;
          const rec = prepareTuple(ps.playerId, 'prep', { t: 'g.ready', ready: true });
          ps.ready = wasReady;
          if (rec) recordsByPid.get(ps.playerId)?.push(rec);
        }
        return res;
      },
    });
  }

  let epSummary = null;
  match = new Match({
    roomCode: 'BC4',
    mode: roomMode,
    difficulty: resolvedDiff,
    modeId: resolvedModeId,
    version: gameVersion,
    seats,
    seed,
    data,
    log: SILENT_LOG,
    scheduler: new VirtualScheduler(),
    BattleClass: createDynaBattleClass(currentModeCfg.tick_rate),
    clientCombat: false,
    battleContent: 'full',
    botRehearsal,
    botStrategy: 'legacy',
    botStrategySeats,
    send: () => true,
    broadcast: () => {},
    onEnd: (s) => {
      epSummary = s;
    },
  });

  applyBotPresets(match, seats);
  configureTrainingWorker(match, true);
  // Intercept every atomic PlayerState action called by bot.js (including ps.move & ps.equip!)
  for (const seatObj of seats) {
    const pid = seatObj.playerId;
    const ps = match.players.get(pid);
    if (!ps) continue;

    const origBuy = ps.buy.bind(ps);
    ps.buy = (slot) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.buy', slot: Number(slot) }) : null;
      const res = origBuy(slot);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origRefresh = ps.refresh.bind(ps);
    ps.refresh = (...args) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.refresh' }) : null;
      const res = origRefresh(...args);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origLevelUp = ps.levelUp.bind(ps);
    ps.levelUp = (...args) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.levelUp' }) : null;
      const res = origLevelUp(...args);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origFreeze = ps.freeze.bind(ps);
    ps.freeze = (...args) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.freeze' }) : null;
      const res = origFreeze(...args);
      if (rec) {
        recordsByPid.get(pid)?.push(rec);
        freezeBlockedShopBySeat.set(pid, shopSnapshotKey(ps.privateView(), match.round));
      }
      return res;
    };
    const origSell = ps.sell.bind(ps);
    ps.sell = (uid) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.sell', uid }) : null;
      const res = origSell(uid);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origDestroy = ps.destroy.bind(ps);
    ps.destroy = (uid) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.destroy', uid }) : null;
      const res = origDestroy(uid);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origPickReward = ps.pickReward.bind(ps);
    ps.pickReward = (idx) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.reward', idx }) : null;
      const res = origPickReward(idx);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origEquip = ps.equip.bind(ps);
    ps.equip = (itemUid, carrierUid) => {
      const rec =
        match.phase === PHASE.PREP
          ? prepareTuple(pid, 'prep', { t: 'g.equip', itemUid, targetUid: carrierUid })
          : null;
      const res = origEquip(itemUid, carrierUid);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origMove = ps.move.bind(ps);
    ps.move = (uid, to, dir) => {
      let rec = null;
      let srcRC = null;
      if (match.phase === PHASE.PREP && to && (to.area === 'board' || to.area === 'hand')) {
        for (const [k, v] of ps.board?.entries() || []) {
          if (v && v.uid === uid) {
            srcRC = parseKey(k);
            break;
          }
        }
        // Skip pure no-op moves onto the exact same tile and direction
        let isNoop = false;
        if (to.area === 'board') {
          const curPiece = ps.board?.get(tileKey(Number(to.row), Number(to.col)));
          if (curPiece && curPiece.uid === uid && normDir(pieceDir(curPiece)) === normDir(dir || 'RIGHT')) {
            isNoop = true;
          }
        }
        if (!isNoop) {
          rec = prepareTuple(pid, 'prep', { t: 'g.move', uid, to, dir });
        }
      }
      const res = origMove(uid, to, dir);
      if (match.phase === PHASE.PREP && to && (to.area === 'board' || to.area === 'hand')) {
        const toRC = to.area === 'board' ? [Number(to.row), Number(to.col)] : null;
        if (!srcRC || !toRC || srcRC[0] !== toRC[0] || srcRC[1] !== toRC[1] || rec) {
          recordUnitMove(pid, uid, srcRC, toRC);
        }
      }
      if (rec) {
        prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
        recordsByPid.get(pid)?.push(rec);
      }
      return res;
    };
  }

  // Also capture popup choices/offers dispatched via match.handle during prep
  const origHandle = match.handle.bind(match);
  match.handle = (pid, intent) => {
    let rec = null;
    if (
      match?.phase === PHASE.PREP &&
      intent &&
      (intent.t === 'g.choice' || intent.t === 'g.offer' || intent.t === 'g.commandChoice') &&
      recordsByPid.has(pid)
    ) {
      rec = prepareTuple(pid, 'prep', intent);
    }
    const res = origHandle(pid, intent);
    if (rec && res?.ok !== false) recordsByPid.get(pid)?.push(rec);
    return res;
  };

  match.start();
  let guard = 0;
  while (!epSummary && guard++ < 900000 && match.sched.runNext()) {
    // Advance full bot match
  }

  const victory = Boolean(epSummary?.victory);
  const matchRoundsPassed = Number(epSummary?.roundsPassed || match.round || 0);
  const bossRound = Math.max(1, Number(match.gd?.bossRound || 14));
  const terminalByPid = epSummary ? computeTerminalBossRewards(epSummary, match, currentModeCfg) : {};

  const keptBins = [];
  const keptActions = [];
  const keptRetCoop = [];
  const keptRetComp = [];
  let seatsKept = 0;
  let keptRoundsSum = 0;

  for (const [pid, recs] of recordsByPid.entries()) {
    if (!recs.length) continue;
    const term = terminalByPid[pid] || { seat: 0, terminalReward: 0, competitiveBonus: 0 };
    const seatRounds = victory ? matchRoundsPassed : recs[recs.length - 1].round;
    const passFilter = (keepVictoryOnly ? victory : true) && (victory || seatRounds >= minRoundsKeep);
    if (!passFilter) continue;

    const { gCoop, gComp } = tacticalReturns(recs, term, victory, matchRoundsPassed, bossRound, gamma, currentModeCfg);
    const n = recs.length;
    for (let t = 0; t < n; t++) {
      keptBins.push(recs[t].obsBin);
      keptActions.push(recs[t].action[0], recs[t].action[1], recs[t].action[2]);
      keptRetCoop.push(gCoop[t]);
      keptRetComp.push(gComp[t]);
    }
    seatsKept += 1;
    keptRoundsSum += seatRounds;
  }

  const totalSteps = keptBins.length;
  const binPayload = totalSteps > 0 ? Buffer.concat(keptBins) : null;
  const simErrors = Number(match.simErrors || 0);
  match.dispose();
  match = null;

  return {
    _binPayload: binPayload,
    seed,
    victory,
    rounds_passed: matchRoundsPassed,
    sim_errors: simErrors,
    total_steps: totalSteps,
    seats_kept: seatsKept,
    kept_rounds_sum: keptRoundsSum,
    bin_obs_bytes: totalSteps * TACTICAL_BIN_BYTES,
    actions: keptActions,
    ret_coop: keptRetCoop,
    ret_comp: keptRetComp,
  };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const req = JSON.parse(line);
    if (req.cmd === 'close') {
      if (match) match.dispose();
      process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
      process.exit(0);
    }
    const resp = req.cmd === 'decision_state' ? decisionState() :
      req.cmd === 'reset'
        ? handleReset(req)
        : req.cmd === 'surrogate_results'
          ? handleSurrogateResults(req)
          : req.cmd === 'collect_tactical_bc_episode'
            ? handleCollectTacticalBcEpisode(req)
            : handleStep(req);
    const binPayload = resp._binPayload || null;
    if ('_binPayload' in resp) delete resp._binPayload;
    if (binPayload) {
      const headerBuf = Buffer.from(`${JSON.stringify(resp)}\n`, 'utf8');
      process.stdout.write(Buffer.concat([headerBuf, binPayload]));
    } else {
      process.stdout.write(`${JSON.stringify(resp)}\n`);
    }
  } catch (err) {
    process.stdout.write(
      `${JSON.stringify({ error: String(err?.message || err), stack: String(err?.stack || '') })}\n`
    );
  }
});
