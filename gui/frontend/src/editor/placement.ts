// Placing a play on the board by typing, as on liwords: an arrow on a
// square, letters typed fill the empty squares from it (tiles on the board
// are skipped), the play's live score. Go checks the play when it is made.

import type { Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { blankAs, playedTile, rackTile, splitRack } from "../tiles";

export type Arrow = { row: number; col: number; down: boolean };
// A tile being placed: its letter as written (upper case), blank or not;
// and, dragged or clicked, the place on the rack it's from (rack.ts).
export type Placed = { row: number; col: number; letter: string; blank: boolean; place?: number };
type Cell = { letter: string; blank: boolean } | null;
export type Grid = Cell[][];

export function grid(tiles: Tile[], dim: number): Grid {
  const g: Grid = Array.from({ length: dim }, () => Array<Cell>(dim).fill(null));
  for (const t of tiles) g[t.row][t.col] = { letter: playedTile(t.letter).letter, blank: t.blank };
  return g;
}

const step = (down: boolean): [number, number] => (down ? [1, 0] : [0, 1]);
const inside = (g: Grid, r: number, c: number) => r >= 0 && c >= 0 && r < g.length && c < g.length;

// The first empty square from (r, c) on, in the arrow's direction; null
// past the edge.
export function nextEmpty(g: Grid, r: number, c: number, down: boolean): [number, number] | null {
  const [dr, dc] = step(down);
  while (inside(g, r, c) && g[r][c]) {
    r += dr;
    c += dc;
  }
  return inside(g, r, c) ? [r, c] : null;
}

// The arrow moved one square on, as liwords moves it: forward past the
// tiles on the board and those being placed, back past the board's tiles
// only (onto a placed tile, which Backspace takes off). It may end past
// the board's edge.
export function advance(g: Grid, arrow: Arrow, placed: Placed[], forward: boolean): Arrow {
  const [dr, dc] = step(arrow.down);
  const d = forward ? 1 : -1;
  const taken = (r: number, c: number) => g[r][c] !== null || (forward && placed.some((p) => p.row === r && p.col === c));
  let [r, c] = [arrow.row + d * dr, arrow.col + d * dc];
  while (inside(g, r, c) && taken(r, c)) {
    r += d * dr;
    c += d * dc;
  }
  return { ...arrow, row: r, col: c };
}

// Types a letter at the arrow: the placed tiles and the arrow after it, or
// null if the arrow is off the board.
export function place(g: Grid, arrow: Arrow, placed: Placed[], letter: string, blank: boolean): { arrow: Arrow; placed: Placed[] } | null {
  const sq = nextEmpty(g, arrow.row, arrow.col, arrow.down);
  if (!sq) return null;
  const [r, c] = sq;
  const now = [...placed.filter((p) => p.row !== r || p.col !== c), { row: r, col: c, letter: letter.toUpperCase(), blank }];
  return { arrow: advance(g, { ...arrow, row: r, col: c }, now, true), placed: now };
}

// Space: the arrow one square on, placing nothing; at the edge it stays.
export function space(g: Grid, arrow: Arrow, placed: Placed[]): Arrow {
  const next = advance(g, arrow, placed, true);
  return inside(g, next.row, next.col) ? next : arrow;
}

// Backspace: the arrow one square back, taking off a tile placed there;
// at the edge it stays, and takes off a tile placed under it.
export function backspace(g: Grid, arrow: Arrow, placed: Placed[]): { arrow: Arrow; placed: Placed[] } {
  let back = advance(g, arrow, placed, false);
  if (!inside(g, back.row, back.col)) back = arrow;
  return { arrow: back, placed: placed.filter((p) => p.row !== back.row || p.col !== back.col) };
}

// The play the placed tiles make, as Go takes it: its coordinates ("8D"
// across, "D8" down) and word ("." for a tile on the board, a blank in
// lower case, or after a "?" for a tile without case: ?5); and its words'
// squares, to score. null if the tiles aren't
// in one line with no gap, or touch nothing (off the center on the first
// play).
export type Play = { coords: string; word: string; down: boolean; main: [number, number][] };

export function play(g: Grid, placed: Placed[], arrowDown: boolean): Play | null {
  if (placed.length === 0) return null;
  const dim = g.length;
  const at = new Map(placed.map((p) => [p.row * dim + p.col, p]));
  const filled = (r: number, c: number) => inside(g, r, c) && (g[r][c] !== null || at.has(r * dim + c));
  const rows = new Set(placed.map((p) => p.row));
  const cols = new Set(placed.map((p) => p.col));
  let down: boolean;
  if (placed.length > 1) {
    if (rows.size === 1) down = false;
    else if (cols.size === 1) down = true;
    else return null;
  } else {
    // One tile: the arrow's way, unless the word is only the other way.
    const p = placed[0];
    const along = (d: boolean) => {
      const [dr, dc] = step(d);
      return filled(p.row - dr, p.col - dc) || filled(p.row + dr, p.col + dc);
    };
    down = along(arrowDown) || !along(!arrowDown) ? arrowDown : !arrowDown;
  }
  const [dr, dc] = step(down);
  // The run through the first tile, both ways.
  let [r, c] = [placed[0].row, placed[0].col];
  while (filled(r - dr, c - dc)) {
    r -= dr;
    c -= dc;
  }
  const main: [number, number][] = [];
  let word = "";
  for (let [rr, cc] = [r, c]; filled(rr, cc); rr += dr, cc += dc) {
    main.push([rr, cc]);
    const p = at.get(rr * dim + cc);
    word += p ? (p.blank ? blankAs(p.letter) : p.letter) : ".";
  }
  // Every placed tile in the run: no gap.
  if (placed.some((p) => !main.some(([mr, mc]) => mr === p.row && mc === p.col))) return null;
  if (main.length < 2) return null;
  const empty = g.every((row) => row.every((x) => x === null));
  const center = Math.floor(dim / 2);
  const touches = empty
    ? placed.some((p) => p.row === center && p.col === center)
    : word.includes(".") ||
      placed.some((p) =>
        [
          [1, 0],
          [-1, 0],
          [0, 1],
          [0, -1],
        ].some(([a, b]) => inside(g, p.row + a, p.col + b) && g[p.row + a][p.col + b] !== null),
      );
  if (!touches) return null;
  const colLetter = String.fromCharCode(65 + c);
  return { coords: down ? `${colLetter}${r + 1}` : `${r + 1}${colLetter}`, word, down, main };
}

const letterMult: Record<string, number> = { DLS: 2, TLS: 3, "4LS": 4 };
const wordMult: Record<string, number> = { DWS: 2, TWS: 3, "4WS": 4 };

// A bingo: the tiles it plays, and the points it adds.
export type Bingo = { tiles: number; bonus: number };

// The play's score: its word and the words it makes across it, a bonus
// square counted only under a tile placed now; the bingo's bonus more for
// a rack's worth of tiles (50 for seven; OMGNums' 40 for eight).
export function score(g: Grid, placed: Placed[], p: Play, bonuses: string[][], scores: Map<string, number>, bingo: Bingo = { tiles: 7, bonus: 50 }): number {
  const dim = g.length;
  const at = new Map(placed.map((t) => [t.row * dim + t.col, t]));
  const value = (r: number, c: number) => {
    const t = at.get(r * dim + c) ?? g[r][c];
    return t && !t.blank ? (scores.get(t.letter) ?? 0) : 0;
  };
  const wordScore = (squares: [number, number][]) => {
    let sum = 0;
    let mult = 1;
    for (const [r, c] of squares) {
      const fresh = at.has(r * dim + c);
      sum += value(r, c) * (fresh ? (letterMult[bonuses[r][c]] ?? 1) : 1);
      if (fresh) mult *= wordMult[bonuses[r][c]] ?? 1;
    }
    return sum * mult;
  };
  let total = wordScore(p.main);
  const [dr, dc] = step(!p.down);
  for (const t of placed) {
    let [r, c] = [t.row, t.col];
    while (inside(g, r - dr, c - dc) && g[r - dr][c - dc]) {
      r -= dr;
      c -= dc;
    }
    const cross: [number, number][] = [];
    for (; inside(g, r, c) && (g[r][c] || (r === t.row && c === t.col)); r += dr, c += dc) cross.push([r, c]);
    if (cross.length > 1) total += wordScore(cross);
  }
  return total + (placed.length === bingo.tiles ? bingo.bonus : 0);
}

// What's left of a rack after the placed tiles: a letter it doesn't hold
// comes from a blank, and OMGNums' ⊕ from its ±.
export function leave(rack: string, placed: Placed[]): string {
  const left = splitRack(rack.toUpperCase());
  for (const p of placed) {
    const i = left.indexOf(p.blank ? "?" : rackTile(p.letter));
    if (i >= 0) left.splice(i, 1);
  }
  return left.join("");
}
