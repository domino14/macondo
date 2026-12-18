package gameanalysis

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/siuengine"
)

// The pre-endgame an annotated game's partial rack made (Woogles game
// 9h7tZKLjSZgniY6KEgUnoq, event 25): the engine refused it.
func partialRackFailure() *TurnFailure {
	return &TurnFailure{
		Turn:   25,
		Player: "Chris",
		Rack:   "CEIT",
		CGP:    "CRED2DAN4P1/2RETOOLED2GI1/DIKER1NEWEL1U2/3MAT3GIFT2/4NA4NO3/1Z2QI3HEX3/BO6FAN4/EL5JAM5/G6OH6/OW2BY1E7/1R2OUtSUNg4/LAVVY10/1PA12/1TE12/2STARERS6 CEIT/ 342/480 0 lex CSW24; lm 15C.STARERS 81;",
		Err:    fmt.Errorf("PEG solve failed: %w", &siuengine.RefusedError{Msg: "bad-go rack-not-full"}),
	}
}

// A partial rack is explained, with the turn as Woogles numbers it and
// what to change in the game.
func TestExplainPartialRack(t *testing.T) {
	is := is.New(t)
	is.Equal(partialRackFailure().Explain(),
		"Turn 26 (Chris): the game gives Chris the rack CEIT, 4 tiles, but with tiles left in the bag Chris had 7. "+
			"Edit the game to give Chris's whole rack on this turn, then request the analysis again.")
}

// Another failure says only that the turn could not be analyzed.
func TestExplainOtherFailure(t *testing.T) {
	is := is.New(t)
	f := &TurnFailure{Turn: 3, Player: "Stewart", Err: errors.New("siuengine: the engine exited")}
	is.Equal(f.Explain(), "Turn 4 (Stewart): the engine could not analyze this turn.")
	f.Player = ""
	is.Equal(f.Explain(), "Turn 4: the engine could not analyze this turn.")
}

// Reason is the explanation without the turn, which the app numbers as
// its scorecard does, by round (#746).
func TestReason(t *testing.T) {
	is := is.New(t)
	pf := partialRackFailure()
	is.Equal(pf.Explain(), "Turn 26 (Chris): "+pf.Reason())
	is.True(strings.HasPrefix(pf.Reason(), "the game gives Chris the rack CEIT"))
	f := &TurnFailure{Turn: 3, Err: errors.New("broke")}
	is.Equal(f.Reason(), "the engine could not analyze this turn.")
}

// The report explains the first few failed turns, counts the rest, and
// ends with the first's position and error.
func TestFailureReport(t *testing.T) {
	is := is.New(t)
	r := &GameAnalysisResult{}
	is.Equal(r.FailureReport(), "")

	pf := partialRackFailure()
	r.Failed = []*TurnFailure{pf}
	is.Equal(r.FailureReport(), pf.Explain()+"\n\nDetails: turn 26 ("+pf.CGP+
		"): PEG solve failed: siuengine: the engine refused: bad-go rack-not-full")

	other := func(turn int) *TurnFailure {
		return &TurnFailure{Turn: turn, Player: "Stewart", Err: errors.New("broke")}
	}
	r.Failed = append(r.Failed, other(26), other(28), other(30))
	rep := r.FailureReport()
	is.True(strings.HasPrefix(rep, pf.Explain()+"\nTurn 27 (Stewart): the engine could not analyze this turn.\n"+
		"Turn 29 (Stewart): the engine could not analyze this turn.\n1 more turn failed too.\n\nDetails: turn 26 ("))
	r.Failed = append(r.Failed, other(32))
	is.True(strings.Contains(r.FailureReport(), "\n2 more turns failed too.\n"))
	// Woogles keeps 1024 bytes: the explanation comes first.
	is.True(len(r.FailureReport()) < 1024)
}
