package siuengine

import (
	"reflect"
	"testing"
)

func TestParsePegExplanation(t *testing.T) {
	// The manual's 13M P(AH) with G, R and L in the bag in that order, as
	// the engine explains it.
	lines := []string{
		"info peg status done depth 4 endgames 3150 time 8282 orderings 1",
		"info peg-eventuality step play move 13M.P(AH) outcome loss rack ?ANNOPY opprack AEEEINS bag GRL",
		"info peg-eventuality step drawn rack ?AGNNOY bag RL",
		"info peg-eventuality step reply move 10J.(Z)A(s) tried 9 opprack EEEINRS bag L",
		"info peg-eventuality step nested depth 1 rack ?AGNNOY opprack EEEINRS bag L unseen EEEILNRS best 1H.ANONYm verdict loss",
		"info peg-eventuality step nested depth 1 bag E count 3 outcome win",
		"info peg-eventuality step nested depth 1 bag L count 1 outcome loss actual 1",
		"info peg-eventuality step nested depth 1 reply 2A.ESNE",
		"bestmove 13M.P(AH)",
	}
	want := &PegExplanation{
		Play: "13M.P(AH)", Outcome: "loss", Rack: "?ANNOPY", OppRack: "AEEEINS", Bag: "GRL",
		Drawn: "?AGNNOY", BagAfter: "RL",
		Replies: 9, Reply: "10J.(Z)A(s)", OppRackThen: "EEEINRS", BagThen: "L",
		Nested: []PegNested{{
			Depth: 1, Rack: "?AGNNOY", OppRack: "EEEINRS", Bag: "L", Unseen: "EEEILNRS",
			Best: "1H.ANONYm", Verdict: "loss",
			Orderings: []PegNestedOrdering{
				{Bag: "E", Count: 3, Outcome: "win"},
				{Bag: "L", Count: 1, Outcome: "loss", Actual: true},
			},
			Reply: "2A.ESNE",
		}},
	}
	if got := ParsePegExplanation(lines); !reflect.DeepEqual(got, want) {
		t.Errorf("got %+v\nwant %+v", got, want)
	}

	// Without the prefix (as clients collect them); no reply decided it;
	// a bag emptied shows as "-".
	got := ParsePegExplanation([]string{
		"play move 6F.(A)X(E) outcome win rack AEFGSTX opprack EOORRST bag EI",
		"drawn rack AEEFGST bag I",
		"reply move none tried 31",
	})
	if got == nil || got.Reply != "" || got.Replies != 31 || got.BagAfter != "I" || got.Outcome != "win" {
		t.Errorf("got %+v", got)
	}
	if ParsePegExplanation([]string{"bestmove pass"}) != nil {
		t.Error("an explanation where there was none")
	}
}
