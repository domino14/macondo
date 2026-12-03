package equity

import (
	"github.com/domino14/word-golib/cache"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/config"
)

type BlankLeaves struct{}

func (b *BlankLeaves) LeaveValue(leave tilemapping.MachineWord) float64 {
	return float64(0.0)
}

// ExhaustiveLeaveCalculator values every leave from a lexicon's leave file.
type ExhaustiveLeaveCalculator struct {
	leaveValues Leaves
}

func NewExhaustiveLeaveCalculator(lexiconName string,
	cfg *config.Config, leaveFilename string) (
	*ExhaustiveLeaveCalculator, error) {

	calc := &ExhaustiveLeaveCalculator{}
	if leaveFilename == "" {
		leaveFilename = LeavesFilename
	}

	leaves, err := cache.Load(cfg.WGLConfig(), "leavefile:"+lexiconName+":"+leaveFilename, LeaveCacheLoadFunc)
	if err != nil {
		log.Err(err).Msg("loading-leaves")
	}

	var ok bool
	calc.leaveValues, ok = leaves.(*KLV)
	if !ok {
		log.Info().Msg("no leaves found, will use greedy strategy")
		calc.leaveValues = &BlankLeaves{}
	}

	return calc, nil
}

func (els ExhaustiveLeaveCalculator) LeaveValue(leave tilemapping.MachineWord) float64 {
	return els.leaveValues.LeaveValue(leave)
}

// KLV returns the underlying KLV, or nil if not available.
func (els *ExhaustiveLeaveCalculator) KLV() *KLV {
	if klv, ok := els.leaveValues.(*KLV); ok {
		return klv
	}
	return nil
}
