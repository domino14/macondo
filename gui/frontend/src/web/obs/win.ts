// Who's favored, for the overlay's bar: the chances (win %) of the player on
// turn in the position searched, turned into the first player's.
import type { EndgameUpdate, PegUpdate, SimUpdate } from "../../../bindings/github.com/domino14/macondo/gui/models";
import { moveKey } from "./results";

/** The first player's chances (0 to 100) and the players' names. sure: the
 * game's outcome, solved or over, rather than an estimate. old: the engine
 * has failed since. */
export type Win = { names: string[]; first: number; sure: boolean; old: boolean };

/** Chances of the player on turn. */
export type Chances = { win: number; sure: boolean };

// The most a sim's win % may still be off by (its standard error, in
// points) to be shown, while it runs and once it ends: its first rollouts
// have it swinging, and one cut short may have no more.
const steady = { running: 2, ended: 5 };

// The win % after the best play, or after the move made once there is one
// (null if the sim doesn't have it, or not well enough yet).
export function simChances(u: SimUpdate, played: string | null): Chances | null {
  const plays = (u.plays ?? []).filter((p) => p.iters > 0 || p.exact);
  const p = played === null ? plays[0] : plays.find((p) => moveKey(p.move.move) === played);
  if (!p || !(p.exact || (p.iters > 1 && p.winSE <= (u.running ? steady.running : steady.ended)))) return null;
  return { win: p.win, sure: false };
}

// A pre-endgame's: the orders of the bag won, a draw half, of them all. For
// a play that empties the bag that is how often it wins against best play;
// one that leaves a tile in it may win more, the opponent being taken to
// know the tile. A sim can be far off here: it plays out greedily the
// endgames whose scores are far apart, where nobody blocks the trailing
// player's way back, and its replies aren't searched.
export function pegChances(u: PegUpdate, played: string | null): Chances | null {
  const plays = (u.plays ?? []).filter((p) => !p.cut && p.wins + p.draws + p.losses > 0);
  const p = played === null ? plays[0] : plays.find((p) => moveKey(p.move.move) === played);
  return p ? { win: (100 * p.points) / (p.wins + p.draws + p.losses), sure: false } : null;
}

export const outcome = (spread: number) => (spread > 0 ? 100 : spread < 0 ? 0 : 50);

// An endgame's: how the game ends with best play, once that's solved (or
// the search's time is up), from the move made where it was solved too.
export function endgameChances(u: EndgameUpdate, played: string | null): Chances | null {
  const { best } = u;
  if (!best || (u.running && !best.exact)) return null;
  const is = (l: typeof best) => !!l.steps?.[0] && moveKey(l.steps[0].move.move) === played;
  const line = played === null || is(best) ? best : (u.others ?? []).find(is);
  if (!line || (u.running && !line.exact)) return null;
  return { win: outcome(u.spread + line.spread), sure: line.exact };
}

/** Both players' chances as text, adding up to 100: an estimate is never
 * a certain 0% or 100%. */
export function winTexts({ first, sure }: Pick<Win, "first" | "sure">): [string, string] {
  const n = Math.round(first);
  if (!sure && n >= 100) return [">99%", "<1%"];
  if (!sure && n <= 0) return ["<1%", ">99%"];
  return [`${n}%`, `${100 - n}%`];
}
