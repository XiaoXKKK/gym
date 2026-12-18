import assert from 'node:assert/strict';
import test from 'node:test';
import { bossOutcome, trackBossRounds } from '../src/ash_sim/node_worker/boss_metrics.mjs';

function fixture() {
  const m = {
    gd: { bossRound: 14, hiddenRound: 15, combatTimeScale: 2 },
    bossId: 'a', hiddenBossId: 'h', calls: 0, _bossTick() { this.calls++; },
  };
  trackBossRounds(m);
  function tick(round, ticks, hp) {
    m.round = round;
    m.bossPool = { maxHp: 100, hp };
    m._bossTick({ ticks, time: ticks / 30 });
  }
  return { m, tick };
}

test('an assault win need not unlock the hidden core', () => {
  const { m, tick } = fixture();
  tick(14, 600, 0);
  const result = bossOutcome(m, { victory: true, hiddenReached: false, hiddenCleared: false });
  assert.equal(result.assault_kill_s, 10);
  assert.equal(result.hidden_reached, false);
  assert.equal(result.hidden_kill_s, null);
  assert.equal(result.boss_fights.hidden, undefined);
});

test('a hidden loss does not inherit the cleared assault pool', () => {
  const { m, tick } = fixture();
  tick(14, 480, 0);
  tick(15, 7210, 13);
  const result = bossOutcome(m, { victory: true, hiddenReached: true, hiddenCleared: false });
  assert.equal(result.assault_cleared, true);
  assert.equal(result.boss_fights.hidden.progress, 0.87);
  assert.equal(result.hidden_cleared, false);
  assert.equal(result.hidden_kill_s, null);
});

test('use the first depleted frame of each pool and preserve overtime kills', () => {
  const { m, tick } = fixture();
  tick(14, 360, 0);
  tick(15, 7200, 1);
  tick(15, 7260, 0);
  tick(15, 7261, 0);
  const result = bossOutcome(m, { victory: true, hiddenReached: true, hiddenCleared: true });
  assert.equal(m.calls, 4);
  assert.equal(result.assault_kill_s, 6);
  assert.equal(result.hidden_kill_s, 121);
  assert.equal(result.boss_fights.hidden.kill_frame, 7260);
  assert.deepEqual(bossOutcome(fixture().m, { victory: false }).boss_fights, {});
});
