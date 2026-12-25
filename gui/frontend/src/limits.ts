// A game's limits (GameView.limits, gui/owner.go): what its owner doesn't
// let the user do, for the app to offer only the rest. A game with none
// (an analysis game) has no limits.
import type { GameView } from "../bindings/github.com/domino14/macondo/gui/models";

// editLocked is why the game's owner refuses an edit of a kind (move,
// challenge, rule, rack, scores, note, line), or null if it doesn't.
export function editLocked(game: GameView, kind: string): string | null {
  return game.limits?.edits?.[kind] || null;
}

// searchAllowed is whether a search of a kind (moves, sim, infer, peg,
// endgame, explain, nets), or another look at the game (position: its
// CGP; record: its GCG; analysis: the game's analysis), is allowed at all.
export function searchAllowed(game: GameView, kind: string): boolean {
  return !game.limits || game.limits.searches.includes(kind);
}

// searchesAt is null if searches are allowed at the position after turn
// moves, else why not.
export function searchesAt(game: GameView, turn: number): string | null {
  const l = game.limits;
  if (!l || l.at == null || l.at === turn) return null;
  return l.why || "There are no searches of this position.";
}
