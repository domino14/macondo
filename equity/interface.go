// Package equity reads the strategy data Macondo's Go code still uses
// itself: a lexicon's leave values (to value leaves in tests and tools)
// and the win-percentage table. The engine computes equity.
package equity

import "github.com/domino14/word-golib/tilemapping"

// Leaves values leaves.
type Leaves interface {
	LeaveValue(leave tilemapping.MachineWord) float64
}
