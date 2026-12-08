// How the app writes a sim's numbers, and what it says about them.

// A win %, to one decimal, but never rounded up to 100.0 or down to 0.0:
// a play that lost (or won) a rollout in a few thousand shows >99.9 (or
// <0.1), so only a play that never lost (or never won) shows 100.0 (0.0).
export function winText(win: number): string {
  if (win < 100 && win >= 99.95) return ">99.9";
  if (win > 0 && win < 0.05) return "<0.1";
  return win.toFixed(1);
}

// What "exact" on a play's numbers means.
export const exactTip =
  "This play empties the bag: it is scored by every endgame it can lead to, each searched and weighed by how likely the opponent is to hold that rack, so its numbers have no sampling error.";

// A chance in %, small ones to two places so they don't show as 0.0.
function pct(x: number): string {
  return x > 0 && x < 0.1 ? x.toFixed(2) : x.toFixed(1);
}

// What an exact play's endgames came to: why it can be exact and still
// short of 100%.
export function exactDetail(p: { exactEndgames: number; exactLost: number; exactTied: number; exactLostPct: number; exactTiedPct: number }): string {
  if (!p.exactEndgames) return exactTip;
  const n = p.exactEndgames.toLocaleString();
  const parts: string[] = [];
  if (p.exactLost > 0) parts.push(`loses ${p.exactLost.toLocaleString()} (${pct(p.exactLostPct)}% of the deals)`);
  if (p.exactTied > 0) parts.push(`ties ${p.exactTied.toLocaleString()} (${pct(p.exactTiedPct)}% of the deals)`);
  const outcome = parts.length ? `It ${parts.join(" and ")}, and wins the rest.` : "It wins every one.";
  return `This play empties the bag: all ${n} endgames it can lead to (the racks the opponent can hold) were searched, each weighed by how likely its deal is, so its numbers have no sampling error. ${outcome}`;
}

// How the engine ranks a sim's plays (Macondo's sortPlaysByWinRate).
export const rankingTip =
  "Plays are ranked by win %. Two plays that both win more than 99.5% of the time (or both less than 0.5%) are ranked by equity instead: the game is all but decided, and the margin is what's left to play for. A best-arm sim's pick comes first; it picks by win % plus a little of the spread.";

// The engine counts plays above this win % (or below 100 minus it) as
// tied on win %.
const decided = 99.5;

// A note for when the leading plays are tied on win % that way, or null.
export function rankNote(all: { win: number; iters: number; exact: boolean }[]): string | null {
  // Plays without a rollout yet have no win % to rank by.
  const plays = all.filter((p) => p.iters > 0 || p.exact);
  if (plays.length < 2) return null;
  const won = plays.filter((p) => p.win > decided).length;
  const lost = plays.filter((p) => p.win < 100 - decided).length;
  if (plays[0].win > decided && won >= 2)
    return `${won === plays.length ? "All these" : `The top ${won}`} plays win more than ${decided}% of the time, so they're ranked by equity.`;
  if (plays[0].win < 100 - decided && lost >= 2)
    return `${lost === plays.length ? "All these" : `The top ${lost}`} plays win less than ${100 - decided}% of the time, so they're ranked by equity.`;
  return null;
}
