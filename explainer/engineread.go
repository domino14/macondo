package explainer

import (
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/inference"
	"github.com/domino14/macondo/siuengine"
)

// EngineRead is what a sim's read of the opponent's rack concluded, as the
// explanation tells it: summary is the read's summary line's fields (the
// sim's `info infer leaves ...`), query asks the engine (its `result
// leaves` and `result leavetiles`, which last until its next search), and
// g is the position simmed. Nil, and no error, when the read concluded
// nothing.
func EngineRead(g *game.Game, summary map[string]string,
	query func(string) ([]string, error)) (*inference.Summary, error) {

	lines, err := query("result leaves top 1000000")
	if err != nil {
		return nil, err
	}
	tl, err := query("result leavetiles")
	if err != nil {
		return nil, err
	}
	pool := siuengine.UnseenPool(g)
	// The sim's read summary, then each tile's chance.
	head := []string{"info", "infer", "leaves", summary["leaves"]}
	for k, v := range summary {
		if k != "leaves" {
			head = append(head, k, v)
		}
	}
	alph := g.Alphabet()
	r := siuengine.ReadInfer(append([]string{strings.Join(head, " ")}, tl...), alph, pool)
	kept, _ := strconv.Atoi(summary["kept"])
	tau, _ := strconv.ParseFloat(summary["tau"], 64)
	var leaves []siuengine.InferLeave
	var racks []inference.WeightedLeave
	sumP2 := 0.0
	for _, l := range lines {
		il, ok := siuengine.ParseInferLeave(strings.Fields(l))
		if !ok || il.Dropped != "" {
			continue
		}
		leaves = append(leaves, il)
		sumP2 += il.Prob * il.Prob
		mls, err := tilemapping.ToMachineLetters(il.Leave, alph)
		if err != nil {
			return nil, err
		}
		racks = append(racks, inference.WeightedLeave{Leave: mls, Weight: il.Prob})
	}
	if len(leaves) == 0 || len(r.Tiles) == 0 {
		return nil, nil
	}
	out := &inference.Summary{
		NumRacks:   len(leaves),
		RackLength: kept,
		Complete:   true,
		Tau:        tau,
	}
	if sumP2 > 0 {
		out.ESS = 1 / sumP2
	}
	for i, il := range leaves {
		if i < 3 {
			out.TopWeightPct += 100 * il.Prob
		}
		if i < InferredRacksShown {
			out.Racks = append(out.Racks, inference.RackSummary{
				Leave: il.Leave, Weight: il.Weight, Pct: 100 * il.Prob, Measured: il.Source == "measured",
			})
		}
	}
	for _, t := range r.Tiles {
		if t.Unseen > 0 || t.FoundPct > 0 {
			out.Tiles = append(out.Tiles, t)
		}
	}
	sort.Slice(out.Tiles, func(i, j int) bool {
		return math.Abs(out.Tiles[i].HoldsPct-out.Tiles[i].ChanceHoldsPct) >
			math.Abs(out.Tiles[j].HoldsPct-out.Tiles[j].ChanceHoldsPct)
	})
	bag := make([]uint8, alph.NumLetters())
	for ml, n := range pool {
		if int(ml) < len(bag) {
			bag[ml] = uint8(n)
		}
	}
	out.Shape = inference.RackShapeOf(racks, kept, bag, g.Bag().LetterDistribution())
	return out, nil
}
