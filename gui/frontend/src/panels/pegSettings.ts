import { PegSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// A pre-endgame's settings. The defaults: endgames 3 plies deep (played out
// greedily past them), no time limit, every core, plays leaving at most one
// tile in the bag, one later turn of ours with tiles in the bag solved, no
// cutoffs, the spread tiebreak; every play (not only the user's), no tiles
// known on the opponent's rack.
export const pegDefaults: PegSettings = new PegSettings({
  plies: 3,
  maxTime: 0,
  threads: 0,
  maxTilesLeft: 1,
  nested: 1,
  cutoff: false,
  skipLoss: false,
  noTiebreak: false,
  onlyPinned: false,
  oppRack: "",
});

// withPegDefaults is saved settings with the defaults where they say
// nothing (or null).
export function withPegDefaults(s?: PegSettings | null): PegSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([, v]) => v !== null && v !== undefined));
  return new PegSettings({ ...pegDefaults, ...given });
}
