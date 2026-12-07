package siuengine

import (
	"strconv"
	"strings"
)

// PegExplanation is an eventuality's explanation, read from the `info
// peg-eventuality step` lines of `go peg only <m> eventuality <tiles>`
// (the lines whole, or without that prefix, as clients collect them).
// Moves are in SIU's notation, each written on the board it is made on;
// racks and bags as the engine writes them, "" for none; a bag lists its
// tiles in the order they are drawn.
type PegExplanation struct {
	// Our play and its result for the ordering; our rack, the opponent's
	// and the bag before it.
	Play, Outcome      string
	Rack, OppRack, Bag string
	// Our rack after the play and its draw, and the bag then.
	Drawn, BagAfter string
	// The opponent's replies tried until one decided the result (all of
	// them if none did; 0 if there was no reply to try), the deciding
	// reply ("" if none: the first that beats us, else the first that
	// ties), and the opponent's rack and the bag after it.
	Replies              int
	Reply                string
	OppRackThen, BagThen string
	// Our later turns with tiles still in the bag, within the nested depth
	// limit.
	Nested []PegNested
}

// PegNested is one of our later turns with tiles in the bag: the racks and
// the bag as they stand, the tiles we can't see, the play chosen across the
// orderings we can't tell apart and its verdict for the actual one, each
// ordering's result, and the opponent's deciding reply to the play ("" if
// none).
type PegNested struct {
	Depth                      int
	Rack, OppRack, Bag, Unseen string
	Best, Verdict              string
	Orderings                  []PegNestedOrdering
	Reply                      string
}

// PegNestedOrdering is a tile order a later turn can't tell apart from the
// actual one (Actual: it is), how many orderings it stands for, and the
// chosen play's result for it.
type PegNestedOrdering struct {
	Bag     string
	Count   int
	Outcome string
	Actual  bool
}

// ParsePegExplanation reads an eventuality's explanation; nil if lines
// have none.
func ParsePegExplanation(lines []string) *PegExplanation {
	var x *PegExplanation
	var n *PegNested
	clean := func(s string) string {
		if s == "-" {
			return ""
		}
		return s
	}
	for _, l := range lines {
		l = strings.TrimPrefix(l, "info peg-eventuality step ")
		f := strings.Fields(l)
		if len(f) < 2 {
			continue
		}
		if f[0] == "play" {
			x = &PegExplanation{
				Play: fieldOf(f, "move"), Outcome: fieldOf(f, "outcome"),
				Rack: clean(fieldOf(f, "rack")), OppRack: clean(fieldOf(f, "opprack")), Bag: clean(fieldOf(f, "bag")),
			}
			n = nil
			continue
		}
		if x == nil {
			continue
		}
		switch f[0] {
		case "drawn":
			x.Drawn, x.BagAfter = clean(fieldOf(f, "rack")), clean(fieldOf(f, "bag"))
		case "reply":
			x.Replies, _ = strconv.Atoi(fieldOf(f, "tried"))
			if mv := fieldOf(f, "move"); mv != "none" {
				x.Reply = mv
				x.OppRackThen, x.BagThen = clean(fieldOf(f, "opprack")), clean(fieldOf(f, "bag"))
			}
		case "nested":
			d, _ := strconv.Atoi(fieldOf(f, "depth"))
			switch {
			case fieldOf(f, "best") != "":
				x.Nested = append(x.Nested, PegNested{
					Depth: d, Rack: clean(fieldOf(f, "rack")), OppRack: clean(fieldOf(f, "opprack")),
					Bag: clean(fieldOf(f, "bag")), Unseen: clean(fieldOf(f, "unseen")),
					Best: fieldOf(f, "best"), Verdict: fieldOf(f, "verdict"),
				})
				n = &x.Nested[len(x.Nested)-1]
			case n != nil && fieldOf(f, "count") != "":
				c, _ := strconv.Atoi(fieldOf(f, "count"))
				n.Orderings = append(n.Orderings, PegNestedOrdering{
					Bag: clean(fieldOf(f, "bag")), Count: c, Outcome: fieldOf(f, "outcome"), Actual: fieldOf(f, "actual") == "1",
				})
			case n != nil && fieldOf(f, "reply") != "":
				n.Reply = fieldOf(f, "reply")
			}
		}
	}
	return x
}
