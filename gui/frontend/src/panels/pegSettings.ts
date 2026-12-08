import type { Position } from "../../bindings/github.com/domino14/macondo/gui/models";
import { splitRack, tileFace } from "../tiles";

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
