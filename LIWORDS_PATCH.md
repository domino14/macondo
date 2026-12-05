# Patch branch: v0.13.5 + analysis proto fields (for liwords only)

This branch is Macondo **v0.13.5** with one change: the analysis proto
fields that the newer engine's analyzer fills (domino14/macondo#606), and
the regenerated `gen/api/proto/macondo/macondo.pb.go`. Nothing else
differs from the v0.13.5 tag.

It exists so that liwords, which can't move past v0.13.5 yet, can store
and show the new fields: liwords' Go code takes the `macondo` proto types
from this module, and its server drops fields its types don't know.

- `SimmedPlayInfo`: `endgame_rollouts` 13, `endgame_win_prob` 14,
  `rollout_ms` 15
- `PlyStats`: `rollouts` 5
- `TurnAnalysis`: `sim_rollouts` 28, `sim_ms` 29, `sim_threads` 30,
  `sim_endgame_plies` 31

liwords requires it by commit (`go get
github.com/domino14/macondo@<commit>`, a `v0.13.6-0.…` pseudo-version).
Don't release from this branch or merge it anywhere; once liwords can
take a current Macondo, this branch can go.
