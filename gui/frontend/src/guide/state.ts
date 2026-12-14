import { create } from "zustand";
import { useApp } from "../store";

// The guide's state: where you are in it, where its panel is, and the
// example it opened (the chapters' steps ask for it: state.ts is apart
// from Guide.tsx so that chapters.ts can read it).

type GuideState = {
  open: boolean;
  // The chapter read (its index in chapters), or null for the list of
  // them; the step of it.
  chapter: number | null;
  step: number;
  // The panel at the left, over the scorecard (the board in view), or
  // over the board's right; folded to its title bar.
  dock: "left" | "right";
  folded: boolean;
  // The example the guide opened, while it's the game in the app, and
  // the position it opened at (its line and turn).
  opened: string | null;
  at: { line: number; turn: number } | null;
  // A step being set up or shown.
  busy: boolean;
};

export const useGuide = create<GuideState>(() => ({
  open: false,
  chapter: null,
  step: 0,
  dock: "left",
  folded: false,
  opened: null,
  at: null,
  busy: false,
}));

export function openGuide(chapter: number | null = null) {
  useGuide.setState({ open: true, folded: false, chapter, step: 0 });
}

// Another game loaded, or a new one started: the example isn't open any
// more.
useApp.subscribe((s, prev) => {
  if (s.busy !== prev.busy && s.busy && (s.busy === "Starting a game" || s.busy.startsWith("Loading "))) {
    const opened = useGuide.getState().opened;
    if (opened && s.busy !== `Loading example:${opened}`) useGuide.setState({ opened: null, at: null });
  }
});

// Opens an example in the app (the game shown is replaced), at its last
// position.
export async function openExample(name: string) {
  if (!(await useApp.getState().load(`example:${name}`))) return;
  const s = useApp.getState();
  if (!s.error && s.game) useGuide.setState({ opened: name, at: { line: s.game.line, turn: s.turn } });
}

export const exampleLabels: Record<string, string> = {
  "infer-safe": "a game in Collins, after frentz's SAFE (52 in the bag)",
  "sim-qu": "a Collins position with 9 in the bag, holding the Q",
  "sim-endgames": "an NWL23 position with 7 in the bag, holding CKLNNRS",
  "peg-temp": "Josh Sokol – Noah Walton, 4 in the bag (NWL20)",
  "peg-paha": "Matthew Tunnicliffe – Jim Brennan, 3 in the bag (CSW21)",
  "endgame-kawas": "Jim Brennan's endgame against Matthew Tunnicliffe (CSW21)",
  "analyze-frentz": "cesar – frentz, the whole game, in Collins",
};
