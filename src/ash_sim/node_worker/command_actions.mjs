// Optional, separately fingerprinted policy interface for the frozen v3.1.1 command macro.
// Load after setData so the Bot selector binds the correct rules.
import {commandIntent} from './command_intent.mjs';
import {encodeTacticalObservation as baseObservation, seatStateKey, USE_COMMAND} from './tactical_encoding.mjs';
export * from './tactical_encoding.mjs';
export {encodeCommandObservation as encodeTacticalObservation};

export function encodeCommandObservation(pid,kind,match,context) {
  const obs = baseObservation(pid,kind,match,context);
  if (kind !== 'prep' || obs.optionActions.length)
    return obs;
  const ps = match.players.get(pid);
  if (!ps.command || ps._gate() ||
      context.commandBlockedStateBySeat.get(pid) === seatStateKey(ps,match.round)) return obs;
  obs.commandIntent = commandIntent(match,ps);
  if (obs.commandIntent) {
    obs.primaryMask[USE_COMMAND]=1;
    const start=obs.binBuf.length-obs.primaryMask.length-obs.placeTileMaskFlat.length-obs.equipTargetMaskFlat.length;
    obs.binBuf[start+USE_COMMAND]=1;
    obs.binBuf.writeFloatLE(1,29*4);
  }
  return obs;
}
