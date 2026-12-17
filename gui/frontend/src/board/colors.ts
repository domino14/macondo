import { useContext } from "react";
import { Light } from "./mono";

// The Lagoon board's colors, in the app's dark mode: squares by bonus,
// tiles, and highlights.
export const colors = {
  frame: "#1f4e4a",
  square: "#2f6e67",
  bonus: {
    TWS: "#c2453c",
    DWS: "#d98b86",
    TLS: "#2f6fb0",
    DLS: "#8fbbe0",
    "4WS": "#8b2d6b",
    "4LS": "#4a3d9c",
  } as Record<string, string>,
  // The bonus squares' labels, by bonus (else the first).
  bonusLabel: "#f5f2ea",
  bonusLabelOn: {} as Record<string, string>,
  tile: "#f2d9a6",
  // The last play's tiles: a darker shade of the tiles', as in Studio.
  tileLast: "#e8c46b",
  tileText: "#2b2118",
  blankText: "#b13a2e",
  preview: "#7c4dff",
  previewText: "#ffffff",
  // A blank being placed: a pale tile, its letter the play's color.
  previewBlankTile: "#d1c4e9",
  previewBlankText: "#4527a0",
  // A move that follows it (a reply in a sim's details), on top of it.
  reply: "#00897b",
  replyText: "#ffffff",
  replyBlankTile: "#b2dfdb",
  replyBlankText: "#00695c",
  arrow: "#ff9800",
  coords: "#a9c7c2",
  rack: "#7a4e2d",
  rackTray: "#4f311b",
  rackSlot: "#3f2614",
};

// In its light mode: a shallow lagoon, its pale squares framed by a
// deeper teal, the bonuses as bright; dark labels on the pale bonuses.
// The tiles and the rack as in the dark.
const lightColors: typeof colors = {
  ...colors,
  frame: "#5b9e95",
  square: "#c4e4de",
  bonus: {
    TWS: "#d04a40",
    DWS: "#f0aaa4",
    TLS: "#3576b8",
    DLS: "#a6cfee",
    "4WS": "#9b3a7a",
    "4LS": "#5a4cb0",
  },
  bonusLabelOn: { DWS: "#5a1f1a", DLS: "#173a5c" },
  coords: "#2f6e67",
};

// The colors in the app's color mode.
export function useColors(): typeof colors {
  return useContext(Light) ? lightColors : colors;
}

// Short labels for the bonus squares.
const wordLabels: Record<string, string> = {
  TWS: "3W",
  DWS: "2W",
  TLS: "3L",
  DLS: "2L",
  "4WS": "4W",
  "4LS": "4L",
};

// OMGNums' names for them: an equation's (3E, 2E) and a piece's (3P, 2P);
// set as a game loads.
let equations = false;
export function setEquationLabels(on: boolean) {
  equations = on;
}

// A bonus square's short label (3W; 3E in OMGNums), or undefined.
export function bonusLabel(b: string): string | undefined {
  const l = wordLabels[b];
  return l && equations ? l.replace("W", "E").replace("L", "P") : l;
}

// A bonus square's long label (3x word; 3x eqn, for equation, in
// OMGNums: a whole word doesn't fit the square).
export function bonusWords(b: string): string {
  const l = bonusLabel(b);
  if (!l) return "";
  const what = { W: "word", L: "letter", E: "eqn", P: "piece" }[l[1]] ?? "";
  return `${l[0]}x ${what}`;
}
