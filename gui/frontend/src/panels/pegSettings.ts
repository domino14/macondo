import { PegSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { Position } from "../../bindings/github.com/domino14/macondo/gui/models";
import { splitRack, tileFace } from "../tiles";

// A pre-endgame's settings. The defaults: endgames 3 plies deep (played out
// greedily past them), no time limit, plays leaving at most one
// tile in the bag, one later turn of ours with tiles in the bag solved (our
// pass tried there too), the
// early cutoff (a play stopped once it can't be best; the others' results
// are the same), the spread tiebreak, iterative deepening (each endgame
// inside at the depth alone); every play (not only the user's), no
// tiles known on the opponent's rack, every order of the bag.
export const pegDefaults: PegSettings = new PegSettings({
  plies: 3,
  maxTime: 0,
  maxTilesLeft: 1,
  nested: 1,
  skipDeepPass: false,
  cutoff: true,
  skipLoss: false,
  noTiebreak: false,
  noID: false,
  endgameID: false,
  onlyPinned: false,
  oppRack: "",
  eventuality: "",
});

// withPegDefaults is saved settings with the defaults where they say
// nothing (or null).
export function withPegDefaults(s?: PegSettings | null): PegSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([, v]) => v !== null && v !== undefined));
  return new PegSettings({ ...pegDefaults, ...given });
}

// Why order (a bag's tiles in the order they are drawn) can't be an order
// of pos's bag; null if it can, or there's no order.
export function orderProblem(order: string, pos: Position | undefined): string | null {
  if (!order || !pos) return null;
  const tiles = splitRack(order);
  if (tiles.length !== pos.inBag) return `The bag holds ${pos.inBag} tile${pos.inBag === 1 ? "" : "s"} here: give them all, in the order they're drawn`;
  const left: Record<string, number> = { ...pos.unseen } as Record<string, number>;
  for (const t of tiles) {
    if (!left[t]) return `${tileFace(t)} isn't one of the tiles you can't see`;
    left[t]--;
  }
  return null;
}
