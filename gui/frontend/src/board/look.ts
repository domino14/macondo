// How the Flat board looks: Woogles' board (woogles.css, liwords' own
// styles), in the color mode and the board and tile styles the player chose
// on Woogles when the board is Woogles' analysis board (same site, so the
// same localStorage, which liwords keeps them in), else in Woogles' dark
// mode, as the app is.
import { useSyncExternalStore } from "react";

export type WooglesLook = {
  dark: boolean;
  // liwords' board and tile styles ("" for its default), and whether it
  // shows the bonus squares' labels (else only on hover).
  board: string;
  tile: string;
  labels: boolean;
};

const appLook: WooglesLook = { dark: true, board: "", tile: "", labels: true };

let followWoogles = false;
let current = appLook;
const listeners = new Set<() => void>();

function read(): WooglesLook {
  if (!followWoogles) return appLook;
  const get = (k: string) => {
    try {
      return localStorage.getItem(k) ?? "";
    } catch {
      return "";
    }
  };
  // liwords' keys and defaults (its ui-store.ts and board.tsx): light
  // unless darkMode is "true"; no board or tile style; no labels.
  const style = (s: string) => (s === "default" ? "" : s);
  return { dark: get("darkMode") === "true", board: style(get("userBoard")), tile: style(get("userTile")), labels: get("showBonusLabels") === "true" };
}

function update() {
  const next = read();
  if (next.dark === current.dark && next.board === current.board && next.tile === current.tile && next.labels === current.labels) return;
  current = next;
  for (const l of listeners) l();
}

/** The board follows Woogles' settings: the analysis board on Woogles. */
export function followWooglesLook() {
  followWoogles = true;
  update();
  // A change in another Woogles tab shows here at once.
  window.addEventListener("storage", update);
}

export function useWooglesLook(): WooglesLook {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}

/** The board root's classes, as liwords puts them on <html> and <body>. */
export function lookClasses(look: WooglesLook): string {
  return [
    "woogles-board",
    look.dark ? "mode--dark" : "mode--default",
    look.board && `board--${look.board}`,
    look.tile && `tile--${look.tile}`,
    look.labels && "show-bonus-labels",
  ]
    .filter(Boolean)
    .join(" ");
}
