// The order of the rack's tiles, which the player shuffles or drags them
// into. The rack is shown without the tiles placed on the board; its whole
// order is kept with them, so that a tile taken back goes where it was.
import { inOrder, knownFirst, splitRack, without } from "../tiles";

// The tiles the record knows and those drawn at random, shown after them.
export type RackOrder = { known: string[]; drawn: string[] };

// A whole rack in its order, or as it's written with none.
export function wholeRack(rack: string, drawn: string, order: RackOrder | null): RackOrder {
  const known = splitRack(without(rack, drawn));
  const random = splitRack(drawn);
  return order ? { known: inOrder(known, order.known), drawn: inOrder(random, order.drawn) } : { known, drawn: random };
}

// whole reordered so that, less the tiles placed, it shows as `shown`: the
// tiles not shown keep their places among the others.
function reorder(whole: string[], shown: string[]): string[] {
  const next = [...shown];
  const pool = [...shown];
  const out = whole.map((t) => {
    const i = pool.indexOf(t);
    if (i < 0) return t;
    pool.splice(i, 1);
    return next.shift()!;
  });
  if (inOrder([...shown], out).every((t, i) => t === shown[i])) return out;
  // A tile not shown would be taken for its double: it goes last.
  const left = [...whole];
  for (const t of shown) left.splice(left.indexOf(t), 1);
  return [...shown, ...left];
}

// The order of the whole rack that shows its tiles off the board as `shown`
// (as far as known tiles come before random ones).
export function orderShowing(rack: string, drawn: string, order: RackOrder | null, shown: string[]): RackOrder {
  const whole = wholeRack(rack, drawn, order);
  const split = knownFirst(shown.join(""), rack, drawn);
  const tiles = splitRack(split.rack);
  const k = tiles.length - split.faded;
  // Only tiles the rack has: any letter can be placed from an unknown one.
  const held = (ts: string[], of: string[]) => {
    const pool = [...of];
    return ts.filter((t) => {
      const i = pool.indexOf(t);
      if (i >= 0) pool.splice(i, 1);
      return i >= 0;
    });
  };
  return { known: reorder(whole.known, held(tiles.slice(0, k), whole.known)), drawn: reorder(whole.drawn, held(tiles.slice(k), whole.drawn)) };
}

// tiles with the one at `from` put at `to`, those between moved along.
export function moved<T>(tiles: T[], from: number, to: number): T[] {
  const out = [...tiles];
  const [t] = out.splice(from, 1);
  out.splice(to, 0, t);
  return out;
}
