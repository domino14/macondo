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

/** Asks before the page is left (closed, reloaded, sent elsewhere) with
 * changes to the game not saved as a GCG, as the desktop app asks before
 * it quits. The browser asks in its own words; the page can only say
 * whether to ask, at once, so it keeps the answer: unsaved as soon as the
 * game changes, then Go's (GameService.Unsaved) a moment later, and again
 * after a save (its notice). */
export function warnBeforeLeaving(): void {
  let unsaved = false;
  let asked = 0;
  const refresh = () => {
    const mine = ++asked;
    GameService.Unsaved()
      .then((u) => {
        if (mine === asked) unsaved = u;
      })
      .catch(() => {});
  };
  let timer: ReturnType<typeof setTimeout> | undefined;
  useApp.subscribe((s, prev) => {
    if (s.game === prev.game && s.notice === prev.notice) return;
    if (s.game !== prev.game && s.game) unsaved = true;
    if (!s.game) unsaved = false;
    clearTimeout(timer);
    timer = setTimeout(refresh, 300);
  });
  refresh();
  window.addEventListener("beforeunload", (e) => {
    if (!unsaved) return;
    e.preventDefault();
    // Older browsers ask only with a returnValue set.
    e.returnValue = "";
  });
}
