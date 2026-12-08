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

// How the engine ranks a sim's plays (Macondo's sortPlaysByWinRate).
export const rankingTip =
  "Plays are ranked by win %. Two plays that both win more than 99.5% of the time (or both less than 0.5%) are ranked by equity instead: the game is all but decided, and the margin is what's left to play for. A best-arm sim's pick comes first; it picks by win % plus a little of the spread.";

// The engine counts plays above this win % (or below 100 minus it) as
// tied on win %.
const decided = 99.5;

// A note for when the leading plays are tied on win % that way, or null.
export function rankNote(plays: { win: number }[]): string | null {
  if (plays.length < 2) return null;
  const won = plays.filter((p) => p.win > decided).length;
  const lost = plays.filter((p) => p.win < 100 - decided).length;
  if (plays[0].win > decided && won >= 2)
    return `${won === plays.length ? "All these" : `The top ${won}`} plays win more than ${decided}% of the time, so they're ranked by equity.`;
  if (plays[0].win < 100 - decided && lost >= 2)
    return `${lost === plays.length ? "All these" : `The top ${lost}`} plays win less than ${100 - decided}% of the time, so they're ranked by equity.`;
  return null;
}
