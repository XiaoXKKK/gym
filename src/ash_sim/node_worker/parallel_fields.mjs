import {runNormalField} from './normal_field_trace.mjs';
import {channel} from 'node:diagnostics_channel';
import {Worker, MessageChannel, receiveMessageOnPort} from 'node:worker_threads';
import {FieldRunner} from '../../../third_party/stronghold-protocol/server/match/fields.js';
import {Battle} from '../../../third_party/stronghold-protocol/server/sim/Battle.js';
const diagnostics = channel('ash_sim.parallel_fields');
const measured = channel('ash_sim.measured_field');

// In an all-Bot, normal, instant field, MatchCombat.onTick reads only counted leaks.
// It marks the public view dirty. FieldRunner drains display events with no viewers.
// Retain the ordered sequence of those reads, the finish tick and the full result.
function progressReplay(field, receipt) {
  const leaked = [];
  const perPlayer = {[field.players[0]]:{leaked}};
  let steps = 0, next = 0;
  return {
    kind:'normal', finished:false, time:0, _perPlayer:perPlayer, errors:receipt.errors,
    step() {
      steps++;
      if (next < receipt.changes.length && receipt.changes[next][0] === steps) {
        const [, length, killed, total, resolved] = receipt.changes[next++];
        while (leaked.length < length) leaked.push(receipt.leaked[leaked.length]);
        this.killed = killed;
        this.total = total;
        this.resolved = resolved;
      }
      this.finished = steps === receipt.steps;
      this.time = this.finished ? receipt.time : steps * receipt.dt;
    },
    drainEvents:() => [], result() { return this.finished ? receipt.result : null; },
  };
}

export function installParallelFields({threads = 2} = {}) {
  if (threads !== 2 && threads !== 4) throw new Error('Expected two or four field threads');
  const original = FieldRunner.prototype._runInstant;
  const previousSteps = new WeakMap();
  const lanes = [];
  function discard() {
    for (const {worker, port} of lanes) {
      worker.terminate();
      port.close();
    }
    lanes.length = 0;
  }
  function lane(index) {
    if (!lanes[index]) {
      const channel = new MessageChannel();
      const port = channel.port1;
      const signal = new Int32Array(new SharedArrayBuffer(4));
      const worker = new Worker(new URL('./normal_field_worker.mjs', import.meta.url), {
        workerData:{port:channel.port2, flag:signal.buffer, measure:measured.hasSubscribers},
        transferList:[channel.port2],
        // Forward only the rules loader. Never inherit unrelated hooks,
        // inspector flags or the parallel match runner in a field worker.
        execArgv:process.execArgv.filter(arg =>
          arg === '--import=' + new URL('./ai_runtime.mjs', import.meta.url).href ||
          arg === '--import=' + new URL('./solo_rules.mjs', import.meta.url).href),
      });
      worker.on('error', () => {}); // A missing receipt falls back to the local field.
      worker.unref();
      port.unref();
      lanes.push({worker, port, signal});
    }
    return lanes[index];
  }
  function submit(opts) {
    const groups = threads === 4 ? opts.map(o => [o]) : [opts];
    for (const [i, group] of groups.entries()) {
      const {port, signal} = lane(i);
      Atomics.store(signal, 0, 0);
      port.postMessage(group);
    }
  }
  function collect(count) {
    // Keep the timeout bounded across the entire batch. Collect in the order
    // of submission even when a later field finished first.
    const until = performance.now() + 30000;
    const results = [];
    const active = threads === 4 ? count : 1;
    for (let i = 0; i < active; ++i) {
      const {port, signal} = lanes[i];
      const remaining = Math.max(0, until - performance.now());
      if (Atomics.wait(signal, 0, 0, remaining) === 'timed-out') return null;
      const message = receiveMessageOnPort(port)?.message;
      if (!Array.isArray(message) || message.length !== (threads === 4 ? 1 : count)) return null;
      results.push(...message);
    }
    return results;
  }
  FieldRunner.prototype._runInstant = function () {
    const m = this.m;
    const includeLearner = process.env.ASH_V5_LEARNER_FIELDS === '1' && m._v5NoSocketConsumers;
    const dedicatedTeacher = m.roomCode === 'BC' && m._v5NoSocketConsumers;
    if ((!dedicatedTeacher && m.roomCode !== 'RL4') || !m.sched.instant || m.clientCombat || m.test || this.fields.length < 2 ||
        m.BattleClass !== Battle || m.practiceRound ||
        (!includeLearner && m.order.some(ps => !ps.isBot)) || m.spectators.size ||
        this.fields.some(f => f.kind !== 'normal' || f.battle.finished || f.battle.started ||
          f.battle.sharedBoss || m.watchersOf(f.fieldId).length))
      return original.call(this);
    const group = process.env.ASH_V5_FIELD_GROUP;
    const adaptive = threads === 2 && group === 'adaptive';
    const remoteCount = threads === 4 ? Math.min(3, this.fields.length - 1)
      : (group === 'balanced' || adaptive ? Math.floor(this.fields.length / 2) : 1);
    let remotes = this.fields.slice(-remoteCount);
    let locals = this.fields.slice(0, -remoteCount);
    const prior = adaptive ? previousSteps.get(m) : null;
    if (prior && this.fields.length === 4) {
      // Try the three 2+2 partitions using only the preceding round of this match.
      // Keep field zero local to break ties deterministically. Settlement order stays unchanged.
      const weights = this.fields.map(f => prior.get(f.players[0]));
      if (weights.every(Number.isFinite)) {
        let partner=1, best=Infinity;
        const total=weights.reduce((a,b)=>a+b,0);
        for (let i=1;i<4;i++) {
          const delta=Math.abs(2*(weights[0]+weights[i])-total);
          if (delta<best) {best=delta; partner=i;}
        }
        locals=[this.fields[0],this.fields[partner]];
        remotes=this.fields.filter((_,i)=>i!==0 && i!==partner);
      }
    }
    try { submit(remotes.map(f => {
      const {data, logger, ...opts} = f.battle.opts;
      return opts;
    })); }
    catch {
      discard();
      return original.call(this);
    }
    // Compute the remaining independent fields on their original Battle objects.
    // Use the same renderer drain cadence as the fixed-clock runner.
    const originalBattles = locals.map(f => f.battle);
    let captures;
    try {
      captures = originalBattles.map(runNormalField);
    } catch {
      // No Match callback has observed a tick yet. Restart from the original battle
      // options so the frozen runner handles the error and hard cap at the right tick.
      discard();
      locals.forEach((f, i) => { f.battle = m.newBattle(originalBattles[i].opts); });
      return original.call(this);
    }
    const receipts = collect(remotes.length);
    if (!receipts) discard();
    if (adaptive && receipts?.every(r => r && !r.error)) {
      previousSteps.set(m,new Map([
        ...locals.map((f,i)=>[f.players[0],captures[i].steps]),
        ...remotes.map((f,i)=>[f.players[0],receipts[i].steps]),
      ]));
    }
    for (let i = 0; i < locals.length; i++) {
      const f = locals[i];
      f.battle = progressReplay(f, captures[i]);
    }
    for (let i = 0; i < remotes.length; i++) {
      const receipt = receipts?.[i];
      if (receipt && !receipt.error) {
        if (receipt.metrics && measured.hasSubscribers)
          measured.publish({battle:remotes[i].battle, metrics:receipt.metrics});
        remotes[i].battle = progressReplay(remotes[i], receipt);
      }
    }
    if (diagnostics.hasSubscribers) diagnostics.publish({round:m.round, seed:m.seed,
      local:captures.map(r => ({steps:r.steps, errors:r.errors.length})),
      remotes:remotes.map((_, i) => {
        const r = receipts?.[i];
        return r && !r.error ? {steps:r.steps, errors:r.errors.length} : null;
      })});
    try { return original.call(this); }
    finally { locals.forEach((f, i) => { f.battle = originalBattles[i]; }); }
  };
}
