// Dragging tiles by hand, as on liwords: along the rack, whose other tiles
// make way; from the rack to the board; and, placed, from square to square
// or back to the rack. The boards (3D or drawn in the page) say which tile
// was pressed (press) and where the pointer is on them (Space); the
// pointer is followed here, over the whole window, and the boards draw the
// tile dragged from useDrag. Nothing moves in the game until it's dropped.
import { create } from "zustand";
import { GAP, moved, nearestGap } from "../editor/rack";

// Where a tile is dragged from: its place on the rack, or its square.
export type From = { rack: number } | { row: number; col: number };
// What it's over: the rack (slot, the place it would take, and pos, where
// it is along the rack, in tiles), a square it can go to, or neither.
export type Over = { on: "rack"; slot: number; pos: number } | { on: "square"; row: number; col: number } | null;
// What's dragged: the letter as on the rack ("?") or as placed.
export type Held = { from: From; letter: string; blank: boolean; score: number };
// range: the first and last places on the rack it can take.
export type Drag = Held & { range: [number, number]; x: number; y: number; over: Over };

export const useDrag = create<{ drag: Drag | null }>(() => ({ drag: null }));

type Point = { x: number; y: number };
// The rack on the page: its first place's middle, and the way to the next.
export type RackLine = { origin: Point; step: Point };
// The board on the page. rack: where a rack of count tiles lies.
export type Space = {
  square: (x: number, y: number) => { row: number; col: number } | null;
  rack: (count: number) => RackLine | null;
  // Keeps still what else would follow the pointer (the loose camera).
  hold?: (on: boolean) => void;
};

let space: Space | null = null;
export function setSpace(s: Space): () => void {
  space = s;
  return () => {
    if (space === s) space = null;
  };
}

// How far off the rack's line, in tiles, a tile is still on it.
const BAND = 1;
// How far a press moves before it's a drag, not a click.
const SLOP = 5;

let stop: (() => void) | null = null;
export const cancelDrag = () => stop?.();

// A tile pressed: it's dragged once the pointer moves. count: the rack's
// places while it's dragged; range: the first and last it can take; free:
// whether it can go to a square; drop: called where it's let go.
export function press(
  e: PointerEvent,
  held: Held,
  { count, range, free, drop }: { count: number; range: [number, number]; free: (row: number, col: number) => boolean; drop: (over: NonNullable<Over>) => void },
) {
  if (e.button !== 0 || !e.isPrimary) return;
  cancelDrag();
  const id = e.pointerId;
  const start = { x: e.clientX, y: e.clientY };
  const at = space;
  at?.hold?.(true);

  const over = (x: number, y: number): Over => {
    const sq = at?.square(x, y);
    if (sq) return free(sq.row, sq.col) ? { on: "square", ...sq } : null;
    const r = at?.rack(count);
    if (!r) return null;
    const len2 = r.step.x ** 2 + r.step.y ** 2;
    const [dx, dy] = [x - r.origin.x, y - r.origin.y];
    if (!len2 || Math.abs(dx * r.step.y - dy * r.step.x) / len2 > BAND) return null;
    const pos = (dx * r.step.x + dy * r.step.y) / len2;
    const within = (v: number, m: number) => Math.min(range[1] + m, Math.max(range[0] - m, v));
    return { on: "rack", slot: within(Math.round(pos), 0), pos: within(pos, 0.3) };
  };
  const move = (ev: PointerEvent) => {
    if (ev.pointerId !== id) return;
    const { clientX: x, clientY: y } = ev;
    if (!useDrag.getState().drag) {
      if (Math.hypot(x - start.x, y - start.y) < SLOP) return;
      document.documentElement.classList.add("dragging-tile");
    }
    useDrag.setState({ drag: { ...held, range, x, y, over: over(x, y) } });
  };
  const up = (ev: PointerEvent) => {
    if (ev.pointerId !== id) return;
    const drag = useDrag.getState().drag;
    stop?.();
    if (!drag) return;
    // The click a drag ends with isn't one on the board or the rack.
    const swallow = (c: MouseEvent) => c.stopPropagation();
    window.addEventListener("click", swallow, true);
    setTimeout(() => window.removeEventListener("click", swallow, true));
    const to = over(ev.clientX, ev.clientY);
    if (to) drop(to);
  };
  const cancel = (ev: PointerEvent) => ev.pointerId === id && stop?.();
  const blur = () => stop?.();
  // A finger drags the tile, not the page.
  const touch = (ev: TouchEvent) => ev.cancelable && ev.preventDefault();
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
  window.addEventListener("pointercancel", cancel);
  window.addEventListener("blur", blur);
  window.addEventListener("touchmove", touch, { passive: false });
  stop = () => {
    stop = null;
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    window.removeEventListener("pointercancel", cancel);
    window.removeEventListener("blur", blur);
    window.removeEventListener("touchmove", touch);
    document.documentElement.classList.remove("dragging-tile");
    at?.hold?.(false);
    if (useDrag.getState().drag) useDrag.setState({ drag: null });
  };
}

// Where the rack's tiles (GAP an empty place) go to make way for the one
// dragged: the new place of each.
export function makingWay(tiles: string[], drag: Drag): number[] {
  const places = tiles.map((_, i) => i);
  if (drag.over?.on !== "rack") return places;
  const { slot } = drag.over;
  const from = "rack" in drag.from ? drag.from.rack : nearestGap(places.filter((i) => tiles[i] === GAP), slot, drag.range);
  if (from < 0) return places;
  const order = moved(places, from, slot);
  return places.map((i) => order.indexOf(i));
}

// The rack as it's shown during a drag: each tile's place (at), which can
// be between two for the tile dragged along it (held). A tile dragged off
// the rack isn't there, its place left empty; one from the board, over the
// rack, is there too (i null).
export type RackTile = { letter: string; i: number | null; at: number; held: boolean };
export function rackDuring(tiles: string[], drag: Drag | null): RackTile[] {
  const to = drag ? makingWay(tiles, drag) : null;
  const all = tiles.map((letter, i): RackTile => ({ letter, i, at: to ? to[i] : i, held: false })).filter((t) => t.letter !== GAP);
  if (!drag) return all;
  const from = "rack" in drag.from ? drag.from.rack : null;
  const rest = all.filter((t) => t.i !== from);
  if (drag.over?.on !== "rack") return rest;
  return [...rest, { letter: from === null && drag.blank ? "?" : drag.letter, i: from, at: drag.over.pos, held: true }];
}

// Whether the tile dragged is the one placed on a square.
export const draggedFrom = (drag: Drag | null, row: number, col: number) => !!drag && "row" in drag.from && drag.from.row === row && drag.from.col === col;
