package siuengine

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
)

// PegExport is a pre-endgame's results in full, for a file: each play's
// result for every order of the bag and, for the plays asked for, how each
// order plays out, so that another search (or a person) can check them.
// Moves, racks and bags are written as SIU writes them, a bag in the order
// its tiles are drawn.
type PegExport struct {
	Format string `json:"format"`
	// Model is pessimistic or practical.
	Model string `json:"model"`
	// CGP is the position, Settings the engine's parameters (`go peg ...`).
	CGP      string `json:"cgp"`
	Settings string `json:"settings"`
	// Orderings are the orderings of the bag each play is valued over.
	Orderings int             `json:"orderings"`
	Plays     []PegExportPlay `json:"plays"`
}

// PegExportFormat names the export's layout.
const PegExportFormat = "macondo-peg/1"

// PegExportPlay is a play's result: its points (a win 1, a draw half) and
// the orderings won, drawn and lost, or that it was cut off.
type PegExportPlay struct {
	Move   string           `json:"move"`
	Points float64          `json:"points"`
	Win    float64          `json:"win"`
	Draw   float64          `json:"draw"`
	Loss   float64          `json:"loss"`
	Cut    bool             `json:"cut,omitempty"`
	Orders []PegExportOrder `json:"orders,omitempty"`
}

// PegExportOrder is a play's result for one order of the bag, which stands
// for Count orderings: the chances of a win, a draw and a loss (1 and 0s
// but for the practical model). Drawn is what the play draws, OppRack the
// opponent's rack, and How how it plays out, for the plays explained.
type PegExportOrder struct {
	Bag     string         `json:"bag"`
	Count   int            `json:"count"`
	Outcome string         `json:"outcome"`
	Win     float64        `json:"win"`
	Draw    float64        `json:"draw"`
	Loss    float64        `json:"loss"`
	How     *PegExportLine `json:"how,omitempty"`
}

// PegExportLine is how an order plays out: our rack before and after the
// play, the opponent's, and then, pessimistic, the opponent's deciding
// reply and our later turns; practical, every turn with tiles in the bag
// that the plays tied for best lead to.
type PegExportLine struct {
	Rack     string          `json:"rack"`
	OppRack  string          `json:"oppRack"`
	Drawn    string          `json:"drawn"`
	BagAfter string          `json:"bagAfter"`
	Tried    int             `json:"repliesTried,omitempty"`
	Reply    string          `json:"reply,omitempty"`
	Later    []PegNested     `json:"later,omitempty"`
	Turns    []PegExportTurn `json:"turns,omitempty"`
}

// PegExportTurn is a turn of the practical model (PegTurn). After is the
// play that led to it: the turn's place in the list and the choice's in
// that turn (null right after the play).
type PegExportTurn struct {
	Player  string            `json:"player"`
	After   *[2]int           `json:"after"`
	Rack    string            `json:"rack"`
	OppRack string            `json:"oppRack"`
	Bag     string            `json:"bag"`
	Unseen  string            `json:"unseen"`
	Points  float64           `json:"points"`
	Of      float64           `json:"of"`
	Tied    int               `json:"tied"`
	Choices []PegExportChoice `json:"choices"`
}

// PegExportChoice is one of a turn's plays tied for best, and our chances
// after it in this order of the bag.
type PegExportChoice struct {
	Move string  `json:"move"`
	Win  float64 `json:"win"`
	Draw float64 `json:"draw"`
	Loss float64 `json:"loss"`
}

// NewPegExport is the export of a `go peg` of position cgp with the
// parameters args (` model practical depth 3 ...`): plays its results, best
// first, and outcomes each play's orderings (not asked for a play cut off).
func NewPegExport(cgp, args string, plays []PegPlay, outcomes func(move string) ([]PegOutcome, error)) (*PegExport, error) {
	x := &PegExport{Format: PegExportFormat, Model: "pessimistic", CGP: cgp, Settings: "go peg" + args}
	if m := fieldOf(strings.Fields(args), "model"); m != "" {
		x.Model = m
	}
	for _, p := range plays {
		ep := PegExportPlay{Move: p.Move, Points: p.Points, Win: p.Wins, Draw: p.Draws, Loss: p.Losses, Cut: p.Cut}
		if !p.Cut && p.Orderings() > 0 {
			x.Orderings = max(x.Orderings, p.Orderings())
			orders, err := outcomes(p.Move)
			if err != nil {
				return nil, err
			}
			for _, o := range orders {
				ep.Orders = append(ep.Orders, PegExportOrder{Bag: o.Bag, Count: o.Count, Outcome: o.Outcome, Win: o.Win, Draw: o.Draw, Loss: o.Loss})
			}
		}
		x.Plays = append(x.Plays, ep)
	}
	return x, nil
}

// Explain fills in how each order of the plays in moves plays out. Each is
// solved as an eventuality, which what the engine keeps from the
// pre-endgame makes quick; the engine's last search is then one of those,
// not the pre-endgame.
func (x *PegExport) Explain(ctx context.Context, e *Engine, moves []string) error {
	if _, err := e.SetPosition(x.CGP); err != nil {
		return err
	}
	args := pegEventualityArgs(strings.TrimPrefix(x.Settings, "go peg"))
	for i := range x.Plays {
		p := &x.Plays[i]
		if !slices.Contains(moves, p.Move) {
			continue
		}
		for j := range p.Orders {
			o := &p.Orders[j]
			var lines []string
			err := e.Stream(ctx, fmt.Sprintf("go peg only %s eventuality %s%s", p.Move, o.Bag, args), "bestmove", func(l string) {
				if rest, ok := strings.CutPrefix(l, "info peg-eventuality step "); ok {
					lines = append(lines, rest)
				}
			})
			if err != nil {
				return err
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if ex := ParsePegExplanation(lines); ex != nil {
				o.How = exportExplanation(ex)
			}
		}
	}
	return nil
}

// WriteFile writes the export as JSON.
func (x *PegExport) WriteFile(path string) error {
	b, err := json.MarshalIndent(x, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

// pegEventualityArgs are the parameters of a `go peg` for one play and one
// ordering of it: its model, depth and passes, so that the engine finds
// what the search solved.
func pegEventualityArgs(args string) string {
	f := strings.Fields(args)
	out := " notiebreak"
	for i := 0; i < len(f); i++ {
		switch f[i] {
		case "model", "depth", "nested", "threads":
			if i+1 < len(f) {
				out += " " + f[i] + " " + f[i+1]
				i++
			}
		case "skipdeeppass", "endgameid":
			out += " " + f[i]
		}
	}
	return out
}

func exportExplanation(x *PegExplanation) *PegExportLine {
	h := &PegExportLine{
		Rack: x.Rack, OppRack: x.OppRack, Drawn: x.Drawn, BagAfter: x.BagAfter,
		Tried: x.Replies, Reply: x.Reply, Later: x.Nested,
	}
	for _, t := range x.Turns {
		et := PegExportTurn{
			Player: "opponent", Rack: t.Rack, OppRack: t.OppRack, Bag: t.Bag, Unseen: t.Unseen,
			Points: t.Points, Of: t.Total, Tied: t.Tied,
		}
		if t.Us {
			et.Player = "us"
		}
		if t.From != nil {
			et.After = &[2]int{t.From.Turn, t.From.Choice}
		}
		for _, c := range t.Choices {
			et.Choices = append(et.Choices, PegExportChoice{Move: c.Move, Win: c.Win, Draw: c.Draw, Loss: c.Loss})
		}
		h.Turns = append(h.Turns, et)
	}
	return h
}
