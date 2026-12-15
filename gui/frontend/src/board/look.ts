// The app's color mode, and how the Flat board looks: Woogles' board
// (woogles.css, liwords' own styles). On Woogles' analysis board (same
// site, so the same localStorage, which liwords keeps them in) both follow
// the player's Woogles settings: its color mode, and its board and tile
// styles; elsewhere the app's color mode is the one chosen in the look's
// menu, and the Flat board is Woogles' default board in it.
import { useSyncExternalStore } from "react";
import { useColorScheme } from "@mantine/hooks";
import { useApp } from "../store";

export type Scheme = "dark" | "light";

export type WooglesLook = {
  dark: boolean;
  // liwords' board and tile styles ("" for its default), and whether it
  // shows the bonus squares' labels (else only on hover).
  board: string;
  tile: string;
  labels: boolean;
};

const appDark: WooglesLook = { dark: true, board: "", tile: "", labels: true };
const appLight: WooglesLook = { ...appDark, dark: false };

let followWoogles = false;
let current = appDark;
const listeners = new Set<() => void>();

function read(): WooglesLook {
  if (!followWoogles) return appDark;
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

/** Whether Woogles is in its dark mode, where the app follows it. */
export function wooglesDark(): boolean {
  return current.dark;
}

/** Whether the app follows Woogles' settings (it's Woogles' analysis board). */
export function followsWoogles(): boolean {
  return followWoogles;
}

function useWooglesLook(): WooglesLook {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}

/** The app's color mode: Woogles' on Woogles, else the one chosen. */
export function useScheme(): Scheme {
  const mode = useApp((s) => s.look.mode);
  const system = useColorScheme("dark", { getInitialValueInEffect: false });
  const woogles = useWooglesLook();
  if (followWoogles) return woogles.dark ? "dark" : "light";
  return mode === "system" ? system : mode;
}

/** How the Flat board looks: on Woogles, as Woogles' settings say; else
 * in the app's color mode, its labels as the look's menu says. */
export function useBoardLook(): WooglesLook {
  const woogles = useWooglesLook();
  const scheme = useScheme();
  const hideLabels = useApp((s) => s.look.hideLabels);
  if (followWoogles) return woogles;
  const look = scheme === "dark" ? appDark : appLight;
  return hideLabels ? { ...look, labels: false } : look;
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
