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
	// The practical model's, in place of a deciding reply and the turns
	// after it: our chances for the ordering, and the turns with tiles in
	// the bag that the plays tied for best lead to, in the order they come
	// (a turn after those that lead to it).
	Practical       bool
	Win, Draw, Loss float64
	Turns           []PegTurn
}

// PegTurn is a turn with tiles in the bag, in the practical model: whose it
// is, the racks and the bag as they stand, what the player on turn can't
// see, and their best plays over every ordering of it.
type PegTurn struct {
	// From is the choice that led here (From.Turn its turn), nil right after
	// the play explained.
	From               *PegTurnRef
	Us                 bool
	Rack, OppRack, Bag string
	Unseen             string
	// Their best plays' points out of Total, and how many tie for it; the
	// first of them are Choices.
	Points, Total float64
	Tied          int
	Choices       []PegChoice
}

// PegTurnRef names a choice: Turns[Turn].Choices[Choice].
type PegTurnRef struct{ Turn, Choice int }

// PegChoice is one of a turn's plays tied for best, and our chances after
// it for the ordering explained.
type PegChoice struct {
	Move            string
	Win, Draw, Loss float64
}

// PegNested is one of our later turns with tiles in the bag: the racks and
// the bag as they stand, the tiles we can't see, the play chosen across the
// orderings we can't tell apart and its verdict for the actual one, each
// ordering's result, and the opponent's deciding reply to the play ("" if
// none).
type PegNested struct {
	Depth     int                 `json:"depth"`
	Rack      string              `json:"rack"`
	OppRack   string              `json:"oppRack"`
	Bag       string              `json:"bag"`
	Unseen    string              `json:"unseen"`
	Best      string              `json:"best"`
	Verdict   string              `json:"verdict"`
	Orderings []PegNestedOrdering `json:"orderings"`
	Reply     string              `json:"reply,omitempty"`
}

// PegNestedOrdering is a tile order a later turn can't tell apart from the
// actual one (Actual: it is), how many orderings it stands for, and the
// chosen play's result for it.
type PegNestedOrdering struct {
	Bag     string `json:"bag"`
	Count   int    `json:"count"`
	Outcome string `json:"outcome"`
	Actual  bool   `json:"actual,omitempty"`
}

// ParsePegExplanation reads an eventuality's explanation; nil if lines
// have none.
func ParsePegExplanation(lines []string) *PegExplanation {
	var x *PegExplanation
	var n *PegNested
	// The practical model's choices by the engine's number, and the turns'
	// `from` before the choices are read.
	refs := map[int]PegTurnRef{}
	froms := map[int]int{}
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
			x.Practical = fieldOf(f, "model") == "practical"
			x.Win, x.Draw, x.Loss = pegChances(x.Outcome, f)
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
		case "turn":
			t := PegTurn{
				Us: fieldOf(f, "side") == "us", Rack: clean(fieldOf(f, "rack")), OppRack: clean(fieldOf(f, "opprack")),
				Bag: clean(fieldOf(f, "bag")), Unseen: clean(fieldOf(f, "unseen")),
			}
			t.Points, _ = strconv.ParseFloat(fieldOf(f, "points"), 64)
			t.Total, _ = strconv.ParseFloat(fieldOf(f, "of"), 64)
			t.Tied, _ = strconv.Atoi(fieldOf(f, "tied"))
			if c, err := strconv.Atoi(fieldOf(f, "from")); err == nil {
				froms[len(x.Turns)] = c
			}
			x.Turns = append(x.Turns, t)
		case "choice":
			id, err := strconv.Atoi(fieldOf(f, "id"))
			ti, err2 := strconv.Atoi(fieldOf(f, "turn"))
			if err != nil || err2 != nil || ti < 0 || ti >= len(x.Turns) {
				continue
			}
			c := PegChoice{Move: fieldOf(f, "move")}
			c.Win, c.Draw, c.Loss = pegChances("", f)
			t := &x.Turns[ti]
			refs[id] = PegTurnRef{Turn: ti, Choice: len(t.Choices)}
			t.Choices = append(t.Choices, c)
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
	for t, c := range froms {
		if r, ok := refs[c]; ok {
			x.Turns[t].From = &r
		}
	}
	return x
}
