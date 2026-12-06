import { EndgameSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// An endgame search's settings. The defaults: up to 25 plies (it stops
// sooner once its answer is exact), no time limit, every core, the best
// first move, its spread (not just a win), lines estimated past the depth,
// the app's table size (tableMB 0).
export const endgameDefaults: EndgameSettings = new EndgameSettings({
  plies: 25,
  maxTime: 0,
  threads: 0,
  top: 1,
  firstWin: false,
  estimate: true,
  tableMB: 0,
});

// withEndgameDefaults is saved settings with the defaults where they say
// nothing (or null).
export function withEndgameDefaults(s?: EndgameSettings | null): EndgameSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([, v]) => v !== null && v !== undefined));
  return new EndgameSettings({ ...endgameDefaults, ...given });
}
