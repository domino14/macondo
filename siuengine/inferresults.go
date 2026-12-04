package siuengine

import (
	"fmt"
	"maps"
	"math"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/inference"
)

// The reader of the engine's inference (`go infer`, and the `result leave`,
// `result leaves` and `result leavetiles` queries after it), shared by the
// shell and the app.

// InferLeave is a leave of a read as the engine wrote it.
type InferLeave struct {
	Leave      string  `json:"leave"`
	Prob       float64 `json:"prob"`
	Weight     float64 `json:"weight"`
	Rank       int     `json:"rank"`
	Prior      float64 `json:"prior"`
	Likelihood float64 `json:"likelihood"`
	// Source is where its likelihood came from: measured, imputed, known,
	// valued (an exchange's, from leave values) or held (a read held over
	// from the opponent's play before).
	Source   string `json:"source"`
	Measured int    `json:"measured"`
	// Dropped, when it isn't in the read: ruled-out (measured, likelihood
	// 0), negligible (its weight too small) or impossible (they can't have
	// kept it).
	Dropped string `json:"dropped"`
}

// ParseInferLeave reads `info infer leave <tiles> ...`.
func ParseInferLeave(f []string) (InferLeave, bool) {
	if len(f) < 4 || f[0] != "info" || f[1] != "infer" || f[2] != "leave" {
		return InferLeave{}, false
	}
	l := InferLeave{Leave: f[3]}
	for i := 4; i+1 < len(f); i += 2 {
		v := f[i+1]
		x, _ := strconv.ParseFloat(v, 64)
		switch f[i] {
		case "prob":
			l.Prob = x
		case "weight":
			l.Weight = x
		case "rank":
			l.Rank = int(x)
		case "prior":
			l.Prior = x
		case "likelihood":
			l.Likelihood = x
		case "measured":
			l.Source = "measured"
			l.Measured = int(x)
		case "imputed", "known", "valued", "held":
			l.Source = f[i]
		case "excluded":
			if v != "unlisted" {
				l.Dropped = v
			}
		}
	}
	return l, true
}

// SourceLabel says where a leave's likelihood came from.
func (l InferLeave) SourceLabel() string {
	if l.Source == "measured" {
		return fmt.Sprintf("measured ×%d", l.Measured)
	}
	return l.Source
}

// InferLeaves are the leave lines among lines.
func InferLeaves(lines []string) []InferLeave {
	var out []InferLeave
	for _, l := range lines {
		if il, ok := ParseInferLeave(strings.Fields(l)); ok {
			out = append(out, il)
		}
	}
	return out
}

// InferRead is a read: its summary line's fields; a two-turn read's
// earlier summary and carry line; its likeliest leaves; each tile's chance;
// and, when it made none, why.
type InferRead struct {
	Summary map[string]string
	Earlier map[string]string
	Carry   map[string]string
	Top     []InferLeave
	Tiles   []inference.TileDeviation
	Skipped string
}

// ReadInfer reads a read's lines (`go infer`'s, then `result leavetiles`'):
// pool is what the opponent's leave was drawn from, the tiles the player on
// turn can't see (UnseenPool).
func ReadInfer(lines []string, alph *tilemapping.TileMapping, pool map[tilemapping.MachineLetter]int) *InferRead {
	r := &InferRead{Summary: map[string]string{}}
	expected := map[string]float64{}
	holds := map[string]float64{}
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case len(f) > 3 && f[1] == "infer" && f[2] == "leaves":
			for i := 2; i+1 < len(f); i += 2 {
				r.Summary[f[i]] = f[i+1]
			}
		case len(f) > 4 && f[1] == "infer" && f[2] == "read" && f[3] == "earlier":
			r.Earlier = map[string]string{}
			for i := 4; i+1 < len(f); i += 2 {
				r.Earlier[f[i]] = f[i+1]
			}
		case len(f) > 2 && f[1] == "infer-carry":
			r.Carry = map[string]string{}
			for i := 2; i+1 < len(f); i += 2 {
				r.Carry[f[i]] = f[i+1]
			}
		case len(f) > 3 && f[1] == "infer" && f[2] == "leave":
			if il, ok := ParseInferLeave(f); ok {
				r.Top = append(r.Top, il)
			}
		case len(f) > 3 && f[1] == "infer" && f[2] == "leavetile":
			p, _ := strconv.ParseFloat(fieldOf(f, "prob"), 64)
			e, _ := strconv.ParseFloat(fieldOf(f, "expected"), 64)
			holds[f[3]], expected[f[3]] = p, e
		case len(f) > 3 && f[1] == "infer" && f[2] == "skipped":
			r.Skipped = strings.Join(f[3:], " ")
		}
	}
	if len(r.Summary) == 0 && r.Carry["held"] == "1" {
		// No read of its own: the earlier read's, held over, its leaves
		// with the tiles known since (as many as they hold on average).
		maps.Copy(r.Summary, r.Earlier)
		mean := 0.0
		for _, e := range expected {
			mean += e
		}
		r.Summary["kept"] = strconv.Itoa(int(math.Round(mean)))
		r.Summary["leaves"] = r.Carry["leaves"]
	}
	kept, _ := strconv.Atoi(r.Summary["kept"])
	unseen := 0
	for _, n := range pool {
		unseen += n
	}
	if kept == 0 || unseen == 0 {
		return r
	}
	for i := range int(alph.NumLetters()) {
		ml := tilemapping.MachineLetter(i)
		t := ml.UserVisible(alph, false)
		n := pool[ml]
		random := float64(kept) * float64(n) / float64(unseen)
		r.Tiles = append(r.Tiles, inference.TileDeviation{
			Tile:           t,
			HoldsPct:       100 * holds[t],
			ChanceHoldsPct: 100 * inference.ChanceOfHolding(unseen, n, kept),
			FoundPct:       100 * expected[t] / float64(kept),
			ExpectedPct:    100 * float64(n) / float64(unseen),
			Unseen:         n,
			Tiles:          expected[t] - random,
		})
	}
	return r
}

// UnseenPool is the tiles the player on turn can't see, by tile: what the
// opponent's leave is drawn from.
func UnseenPool(g *game.Game) map[tilemapping.MachineLetter]int {
	pool := map[tilemapping.MachineLetter]int{}
	for _, ml := range g.Bag().Peek() {
		pool[ml]++
	}
	for _, ml := range g.RackFor(g.NextPlayer()).TilesOn() {
		pool[ml]++
	}
	return pool
}
