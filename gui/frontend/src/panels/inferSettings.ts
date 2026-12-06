import { InferSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// A read's settings. The defaults: 1,000 mini-sims (the elite bot's read),
// no time limit, every core, the temperature by the tiles in the bag and
// the engine's cap, the engine's mini-sims (200 iterations of the ten best
// plays, 2 plies) and refinement rounds, no two-turn read.
export const inferDefaults: InferSettings = new InferSettings({
  budget: 1000,
  byTime: false,
  maxTime: 0,
  threads: 0,
  tau: 0,
  tauCap: null,
  iterations: 0,
  plays: 0,
  plies: 0,
  rounds: null,
  carry: 0,
  carryBag: 0,
});

// withInferDefaults is saved settings with the defaults where they say
// nothing.
export function withInferDefaults(s?: InferSettings | null): InferSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([k, v]) => v !== undefined && (v !== null || k === "tauCap" || k === "rounds")));
  return new InferSettings({ ...inferDefaults, ...given });
}
