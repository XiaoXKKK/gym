// The SP field runner calls _bossTick after all fields have stepped. Its
// master clock, unlike wall time, is common to solo and shared-pool fights.
const episodes = new WeakMap();

export function trackBossRounds(match) {
  const fights = {};
  episodes.set(match, fights);
  const tick = match._bossTick;
  match._bossTick = function (runner) {
    const hidden = this.round === this.gd.hiddenRound && this.round !== this.gd.bossRound;
    const pool = this.bossPool;
    const key = hidden ? 'hidden' : 'assault';
    const fight = fights[key] ??= {
      round: this.round, boss_id: hidden ? this.hiddenBossId : this.bossId,
      max_hp: pool.maxHp, tick_s: runner.time / runner.ticks, time_scale: this.gd.combatTimeScale,
      kill_frame: null, kill_s: null, progress: 0,
    };
    fight.progress = Math.max(0, Math.min(1, 1 - pool.hp / pool.maxHp));
    if (pool.hp <= 0 && fight.kill_frame === null) {
      fight.kill_frame = runner.ticks;
      fight.kill_s = runner.time / fight.time_scale;
    }
    return tick.call(this, runner);
  };
}

export function bossOutcome(match, summary) {
  const fights = episodes.get(match) ?? {};
  const assault = Boolean(summary.victory);
  const entered = Boolean(summary.hiddenReached);
  const cleared = Boolean(summary.hiddenCleared);
  for (const [fight, won] of [[fights.assault, assault], [fights.hidden, cleared]]) {
    if (fight && !won) {
      fight.kill_frame = null;
      fight.kill_s = null;
    }
  }
  return {
    stage_id: summary.stageId, assault_boss_id: summary.bossId, hidden_boss_id: summary.hiddenBossId,
    assault_cleared: assault, hidden_reached: entered, hidden_cleared: cleared,
    assault_kill_s: fights.assault?.kill_s ?? null, hidden_kill_s: fights.hidden?.kill_s ?? null,
    boss_fights: fights,
  };
}
