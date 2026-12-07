import { EndgameSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// An endgame search's settings. The defaults: up to 25 plies (it stops
// sooner once its answer is exact), no time limit, the best first move,
// its spread (not just a win), lines estimated past the depth, iterative
// deepening, the move made here in the game solved too. Its threads
// and table are the app's engine settings.
export const endgameDefaults: EndgameSettings = new EndgameSettings({
  plies: 25,
  maxTime: 0,
  top: 1,
  firstWin: false,
  estimate: true,
  noID: false,
  solvePlayed: true,
});

// withEndgameDefaults is saved settings with the defaults where they say
// nothing (or null).
export function withEndgameDefaults(s?: EndgameSettings | null): EndgameSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([, v]) => v !== null && v !== undefined));
  return new EndgameSettings({ ...endgameDefaults, ...given });
}
