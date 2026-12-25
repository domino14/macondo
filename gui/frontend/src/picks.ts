// Picking several moves of a list, to pin them together: Ctrl-click (⌘ on
// a Mac) adds one to those picked, or takes it back off.
import { type MouseEvent, useMemo } from "react";
import type { GenMove } from "../bindings/github.com/domino14/macondo/gui/models";
import { isMac } from "./phone";
import { picksOf, useApp } from "./store";

export function usePicks(): GenMove[] {
  const selected = useApp((s) => s.selected);
  const pickedMoves = useApp((s) => s.pickedMoves);
  return useMemo(() => picksOf({ selected, pickedMoves }), [selected, pickedMoves]);
}

// adding: a click that adds to the moves picked. (Control-click is the
// right button on a Mac.)
export const adding = (e: MouseEvent) => (isMac ? e.metaKey : e.ctrlKey);

// clickMove is a click on a move of a list: it alone is picked, or, picked
// alone already, put back; or it's added to those picked. It says whether
// m is picked now.
export function clickMove(e: MouseEvent, m: GenMove): boolean {
  const { select, pickAlso } = useApp.getState();
  const now = picksOf(useApp.getState());
  if (adding(e)) pickAlso(m);
  else select(now.length === 1 && now[0].siu === m.siu ? null : m);
  return picksOf(useApp.getState()).some((x) => x.siu === m.siu);
}

// playMove is a double click on one: it's made, unless they were two
// clicks adding it and taking it off.
export function playMove(e: MouseEvent, m: GenMove) {
  if (!adding(e)) void useApp.getState().commitMove(m);
}
