import type { GameView } from "../../bindings/github.com/domino14/macondo/gui/models";

// The scorecard's rounds: each player's turns side by side, a player's
// turns in a row (a play and its challenge bonus, say) sharing a cell,
// the first player's next turn starting a round. Each is the turns
// (indexes) of the first player's cell and of the second's; the turn on
// move, if the game isn't over, in its own.
export function roundsOf(game: GameView): [number[], number[]][] {
  const out: [number[], number[]][] = [];
  const put = (i: number, p: number) => {
    let r = out[out.length - 1];
    if (!r || (p === 0 && r[1].length > 0)) out.push((r = [[], []]));
    r[p === 0 ? 0 : 1].push(i);
  };
  game.turns.forEach((t, i) => put(i, t.player));
  const n = game.turns.length;
  const end = game.positions[n];
  if (end && (end.playing || end.waiting)) put(n, end.onTurn);
  return out;
}

// roundNumbers is each turn's round on the scorecard, from 1, by turn.
export function roundNumbers(game: GameView): number[] {
  const out: number[] = [];
  roundsOf(game).forEach(([a, b], k) => [...a, ...b].forEach((i) => (out[i] = k + 1)));
  return out;
}
