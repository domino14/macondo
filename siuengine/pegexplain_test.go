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
		Play: "13M.P(AH)", Outcome: "loss", Loss: 1, Rack: "?ANNOPY", OppRack: "AEEEINS", Bag: "GRL",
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

// The practical model's: the turns the tied plays lead to, each after the
// choice it follows.
func TestParsePegExplanationPractical(t *testing.T) {
	got := ParsePegExplanation([]string{
		"info peg-eventuality step play move 6N.E(T) outcome mixed rack EENNOST opprack ?AIORRT bag IUS model practical win 0.5 draw 0 loss 0.5",
		"info peg-eventuality step drawn rack EINNOST bag US",
		"info peg-eventuality step turn id 0 side opp rack ?AIORRT opprack EINNOST bag US unseen EINNOSSTU points 41.125 of 72 tied 2",
		"info peg-eventuality step turn id 1 from 1 side us rack EINNOST opprack ?AIORRU bag S unseen ?AIORRSU points 7 of 8 tied 1",
		"info peg-eventuality step choice id 0 turn 0 move 6G.RO(ID) win 0 draw 0 loss 1",
		"info peg-eventuality step choice id 1 turn 0 move F14.(B)O win 1 draw 0 loss 0",
		"info peg-eventuality step choice id 2 turn 1 move pass win 1 draw 0 loss 0",
	})
	want := &PegExplanation{
		Play: "6N.E(T)", Outcome: "mixed", Rack: "EENNOST", OppRack: "?AIORRT", Bag: "IUS",
		Drawn: "EINNOST", BagAfter: "US", Practical: true, Win: 0.5, Loss: 0.5,
		Turns: []PegTurn{
			{Rack: "?AIORRT", OppRack: "EINNOST", Bag: "US", Unseen: "EINNOSSTU", Points: 41.125, Total: 72, Tied: 2,
				Choices: []PegChoice{{Move: "6G.RO(ID)", Loss: 1}, {Move: "F14.(B)O", Win: 1}}},
			{From: &PegTurnRef{Turn: 0, Choice: 1}, Us: true, Rack: "EINNOST", OppRack: "?AIORRU", Bag: "S", Unseen: "?AIORRSU", Points: 7, Total: 8, Tied: 1,
				Choices: []PegChoice{{Move: "pass", Win: 1}}},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %+v, want %+v", got, want)
	}
}
