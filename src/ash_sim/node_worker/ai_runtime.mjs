// Opt-in preload. Only our isolated Gym process suppresses outgoing display
// traffic. A third-party Match script keeps its own scheduler, views and API.
import { realpathSync } from 'node:fs';
import { selectProtocol } from './select_protocol.mjs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isMainThread, threadId } from 'node:worker_threads';
import { installSteps } from './exact_steps.mjs';
import { identifyProtocol } from './protocol_pin.mjs';

const here = new URL('.', import.meta.url).href;
const shared = new URL('../../../../sp/', here);
const gym = process.env.ASH_AI_RUNTIME !== undefined;
const profile = gym ? process.env.ASH_AI_RUNTIME : 'steps';
const entry = new URL('./tactical_bridge.mjs', here);
if (gym && (!['reference', 'fast'].includes(profile) ||
    (isMainThread && pathToFileURL(process.argv[1]).href !== entry.href) ||
    process.env.ASH_GAME_VERSION !== 'act3autochess@V3_1_1' || process.env.ASH_MATCH_LIBRARY)) {
  throw Error('Expected the isolated exact Stronghold Gym worker');
}

const {root, pin} = gym ? selectProtocol(process.env.ASH_PROTOCOL_ROOT, process.env.ASH_EXPECTED_PIN)
  : standalone(process.env.SP_REPO || fileURLToPath(shared));

function standalone(directory) {
  const root = realpathSync(directory);
  return {root, pin: identifyProtocol(root)};
}

const report = { ...pin, profile, node: process.version, steps: [] };
if (profile !== 'reference') {
  installSteps('all', resolve(root, 'server/sim'), applied => {
    report.steps = applied.sort();
    if (!gym && process.env.ASH_LOG_RUNTIME === '1') {
      console.error(JSON.stringify({ ...report, threadId }));
    }
  }, pin.revision.slice(0, 8));
}
if (gym && isMainThread) {
  if (process.env.ASH_WORK_REPORT) {
    if (Number(process.env.ASH_EXACT_FIELD_THREADS) !== 0) {
      throw Error('Work counters require serial fields');
    }
    const { countWork } = await import('./work_counts.mjs');
    countWork(root, process.env.ASH_WORK_REPORT, profile === 'fast');
  }
  if (profile === 'fast') {
    const threads = Number(process.env.ASH_EXACT_FIELD_THREADS);
    if (![0, 2, 4].includes(threads)) throw Error('Invalid field worker count');
    await import(threads ? './parallel_exact.mjs' : './headless_exact.mjs');
    if (report.steps.length !== 4) throw Error('Incomplete simulator acceleration');
  }
  // The script's normal entry will reuse this module. Fail before the handshake
  // if its imports are incomplete or bound to the wrong protocol version.
  await import(entry.href);
  if (process.env.OPEN32_EVENTS) {
    if (!pin.revision.startsWith('f25db976')) throw Error('S01 requires the frozen referee');
    await import('../../../arena/observe.mjs');
    report.arena = 'S01';
  }
  process.stdout.write(JSON.stringify(report) + '\n');
}
