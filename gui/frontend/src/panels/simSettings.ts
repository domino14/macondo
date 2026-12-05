import { SimSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// A sim's settings. The defaults: 5 plies, the best 100 plays (and the
// move played, simmed as much as the leader), stopping once the best play
// is told apart at 99% (best-arm identification), on every core, endgames
// searched where rollouts reach them from 6 or fewer in the bag; no read of
// the opponent. A best-arm sim's samples
// are always bag cycles.
export const simDefaults: SimSettings = new SimSettings({
  plies: 5,
  candidates: 100,
  stop: "99",
  cap: 0,
  bestCap: 10000,
  cycle: true,
  maxTime: 0,
  threads: 0,
  endgameLeaves: true,
  endgameLeavesBag: 6,
  infer: false,
  inferBudget: 0,
  inferTime: 0,
  carry: 0,
  matchPlayed: true,
  oppRack: "",
});

// withSimDefaults is saved settings with the defaults where they say
// nothing (or null); the opponent's known tiles none, bag cycles on.
export function withSimDefaults(s?: SimSettings | null): SimSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([, v]) => v !== null && v !== undefined));
  return new SimSettings({ ...simDefaults, ...given, oppRack: "", cycle: true });
}
