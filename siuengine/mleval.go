package siuengine

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// MLOutputs are the value net's outputs for a list of moves, in its order
// (the engine's `mleval`): BingoProb and OppScore are empty for a net
// without the opponent's heads.
type MLOutputs struct {
	// Value is P(win) - P(loss).
	Value []float32
	// Spread is the predicted change of the spread to the game's end,
	// tanh-scaled (see game.NormalizeSpreadForML); 0 for a net without it.
	Spread []float32
	// BingoProb is the chance the opponent bingos next turn, OppScore
	// their predicted score then.
	BingoProb []float32
	OppScore  []float32
}

// ParseMLEval reads the engine's `mleval` lines, n in the order asked:
// `mleval <move> value <hex> spread <hex> [oppbingoprob <hex>] [oppscore
// <hex>]`, each output's float bits.
func ParseMLEval(lines []string, n int) (*MLOutputs, error) {
	out := &MLOutputs{}
	heads := map[string]*[]float32{
		"value": &out.Value, "spread": &out.Spread,
		"oppbingoprob": &out.BingoProb, "oppscore": &out.OppScore,
	}
	got := 0
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 4 || f[0] != "mleval" {
			continue
		}
		for k := 2; k+1 < len(f); k += 2 {
			dst, ok := heads[f[k]]
			bits, err := strconv.ParseUint(f[k+1], 16, 32)
			if !ok || err != nil {
				return nil, fmt.Errorf("unreadable engine line %q", l)
			}
			*dst = append(*dst, math.Float32frombits(uint32(bits)))
		}
		got++
	}
	if got != n || len(out.Value) != n {
		return nil, fmt.Errorf("the engine evaluated %d moves of %d", got, n)
	}
	return out, nil
}
