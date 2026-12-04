import { SimSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// A sim's settings, remembered on this computer. The defaults: 5 plies,
// the best 100 plays (and the move played), stopping once the best play is
// told apart at 99% (best-arm identification), on every core, endgames
// searched where rollouts reach them; no read of the opponent. A
// best-arm sim's samples are always bag cycles.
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
  infer: false,
  inferBudget: 0,
  inferTime: 0,
  carry: 0,
  oppRack: "",
});

const key = "macondo.sim.settings";

export function loadSimSettings(): SimSettings {
  try {
    // Tiles known on the opponent's rack are a position's, not kept.
    return new SimSettings({ ...simDefaults, ...JSON.parse(localStorage.getItem(key) ?? "{}"), oppRack: "", cycle: true });
  } catch {
    return simDefaults;
  }
}

export function saveSimSettings(s: SimSettings) {
  try {
    localStorage.setItem(key, JSON.stringify({ ...s, oppRack: "" }));
  } catch {
    // Not remembered; the sim still uses them.
  }
}
