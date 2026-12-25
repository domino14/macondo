// The rack's places, as on liwords: a tile placed on the board leaves its
// place empty, and the player shuffles or drags the rest into any order,
// past the empty places too. The order kept is the whole rack's, the tiles
// placed holding the empty places.
import { inOrder, rackTile, splitRack, without } from "../tiles";
import type { Placed } from "./placement";

// The tiles the record knows and those drawn at random, shown after them.
export type RackOrder = { known: string[]; drawn: string[] };
// An empty place, as a tile of the rack shown.
export const GAP = " ";

// A whole rack in its order, or as it's written with none.
export function wholeRack(rack: string, drawn: string, order: RackOrder | null): RackOrder {
  const known = splitRack(without(rack, drawn));
  const random = splitRack(drawn);
  return order ? { known: inOrder(known, order.known), drawn: inOrder(random, order.drawn) } : { known, drawn: random };
}

// The places the tiles used leave empty: each its own (place), if it says
// which and it's right, else the first of its letter; -1 for one the rack
// doesn't have (any letter can be placed from an unknown rack).
export function placesOf(tiles: string[], used: { letter: string; place?: number }[]): number[] {
  const taken = new Set<number>();
  const own = used.map((u) => {
    if (u.place === undefined || tiles[u.place] !== u.letter || taken.has(u.place)) return -1;
    taken.add(u.place);
    return u.place;
  });
  return used.map((u, k) => {
    if (own[k] >= 0) return own[k];
    const i = tiles.findIndex((t, j) => t === u.letter && !taken.has(j));
    if (i >= 0) taken.add(i);
    return i;
  });
}

// The rack tile a tile on the board was, and its place.
export const usedBy = (p: Placed) => ({ letter: p.blank ? "?" : rackTile(p.letter), place: p.place });

// tiles with the one at `from` put at `to`, those between moved along.
export function moved<T>(tiles: T[], from: number, to: number): T[] {
  const out = [...tiles];
  const [t] = out.splice(from, 1);
  out.splice(to, 0, t);
  return out;
}

// The empty place a tile put back at `to` uses up, among those from first
// to last: the nearest, so that the fewest tiles move.
export function nearestGap(gaps: number[], to: number, [first, last]: [number, number]): number {
  let best = -1;
  for (const g of gaps) if (g >= first && g <= last && (best < 0 || Math.abs(g - to) < Math.abs(best - to) || (Math.abs(g - to) === Math.abs(best - to) && g > best))) best = g;
  return best;
}
