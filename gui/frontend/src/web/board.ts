// The game open on the board survives a reload: its snapshot (every line,
// notes, racks) goes to IndexedDB a moment after each edit, and a page
// opened with no game of its own in the address reopens it, as the
// desktop app does. Failures are logged, never shown: the board works
// without it.

import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { useApp } from "../store";
import { board } from "./library";

// What a snapshot may weigh (characters): past this, the board keeps the
// last it could, not a game too big for the browser's quota.
const maxSize = 8 << 20;
const delay = 1000;

/** Reopens the kept game, if there is one and the board has none yet. */
export async function restoreBoard(): Promise<void> {
  try {
    const r = await board.get();
    if (r?.snapshot && !useApp.getState().game) await useApp.getState().restore(r.snapshot, r.turn);
  } catch (e) {
    console.warn("the kept game can't be read", e);
  }
}

/** Keeps the game open on the board from now on. */
export function keepBoard(): void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let kept = "";
  const save = async () => {
    clearTimeout(timer);
    timer = undefined;
    const { game, turn } = useApp.getState();
    if (!game) return;
    try {
      const snapshot = await GameService.Snapshot();
      if (!snapshot || snapshot.length > maxSize) {
        if (snapshot) console.warn("the game is too big to keep for a reload");
        return;
      }
      const key = turn + ":" + snapshot;
      if (key === kept) return;
      await board.put({ snapshot, turn, savedAt: Date.now() });
      kept = key;
    } catch (e) {
      console.warn("the game can't be kept for a reload", e);
    }
  };
  useApp.subscribe((s, prev) => {
    if (s.game === prev.game && s.turn === prev.turn) return;
    clearTimeout(timer);
    timer = setTimeout(save, delay);
  });
  // A page going away (or to the background on a phone) saves at once.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden" && timer) save();
  });
  window.addEventListener("pagehide", () => {
    if (timer) save();
  });
}
