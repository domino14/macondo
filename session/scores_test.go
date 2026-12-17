package session

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// misscored is doug_v_emely with JAVELIN written down as 38, not 34, and
// the 4 points carried in doug's totals after it.
func misscored(t *testing.T) *Session {
	t.Helper()
	return writtenOver(t, 4)
}

// writtenOver is doug_v_emely with JAVELIN, worth 34, written down as
// over more, carried in doug's totals after it.
func writtenOver(t *testing.T, over int) *Session {
	t.Helper()
	b, err := os.ReadFile("../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	for _, l := range strings.Split(string(b), "\n") {
		f := strings.Fields(l)
		if strings.HasPrefix(l, ">doug:") && len(f) >= 2 {
			switch {
			case strings.Contains(l, "JAVE..N +34 66"):
				l = strings.Replace(l, "+34 66", "+"+strconv.Itoa(34+over)+" "+strconv.Itoa(66+over), 1)
			case len(lines) > 4:
				// doug's total, over more from there on.
				var n int
				if n, err = strconv.Atoi(f[len(f)-1]); err == nil {
					f[len(f)-1] = strconv.Itoa(n + over)
					l = strings.Join(f, " ")
				}
			}
		}
		lines = append(lines, l)
	}
	path := filepath.Join(t.TempDir(), "misscored.gcg")
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")), 0o600); err != nil {
		t.Fatal(err)
	}
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	return s
}

// A record that scores a play as it was written down: found, and fixed,
// the score written down kept in the play's note; the totals and final
// scores counted again.
func TestFixScores(t *testing.T) {
	is := is.New(t)
	s := misscored(t)
	is.Equal(s.History().FinalScores, []int32{455, 345}) // the record's, with the 4
	bad, err := s.Misscored()
	is.NoErr(err)
	is.Equal(bad, []Misscore{{Turn: 2, Recorded: 38, Worth: 34}})

	is.NoErr(s.FixScores())
	h := s.History()
	is.Equal(h.Events[2].Score, int32(34))
	is.Equal(h.Events[2].Cumulative, int32(66))
	was, ok := ScoredAs(h.Events[2].Note)
	is.True(ok)
	is.Equal(was, 38)
	is.Equal(h.Events[4].Cumulative, int32(148)) // DONATES
	is.Equal(h.FinalScores, []int32{451, 345})
	bad, err = s.Misscored()
	is.NoErr(err)
	is.Equal(len(bad), 0)

	// Written out and read again, the note says it still.
	gcg, err := gcgio.GameHistoryToGCG(h, false)
	is.NoErr(err)
	is.True(strings.Contains(gcg, "#note scored as 38"))
	back, err := gcgio.ParseGCGFromReader(config.DefaultConfig(), strings.NewReader(gcg))
	is.NoErr(err)
	was, ok = ScoredAs(back.Events[2].Note)
	is.True(ok)
	is.Equal(was, 38)
	is.Equal(back.Events[2].Score, int32(34))
}

// A play noted as written down wrong keeps its score; noted as its worth,
// it loses the note; other notes stay; only plays.
func TestSetScoredAs(t *testing.T) {
	is := is.New(t)
	s := load(t)
	before := s.History().FinalScores
	is.NoErr(s.SetScoredAs(0, 23))
	e := s.History().Events[0]
	is.Equal(e.Score, int32(32))
	is.Equal(e.Note, "scored as 23")
	is.Equal(s.History().FinalScores, before)
	is.Equal(len(s.Lines()), 1)

	s.lines.cur.history.Events[0].Note = "a fine opening\nscored as 23"
	is.NoErr(s.SetScoredAs(0, 25))
	is.Equal(s.History().Events[0].Note, "a fine opening\nscored as 25")
	is.Equal(NoteText(s.History().Events[0].Note), "a fine opening")
	is.NoErr(s.SetScoredAs(0, 32))
	is.Equal(s.History().Events[0].Note, "a fine opening")

	is.True(s.SetScoredAs(6, 10) != nil) // the phony taken off
	is.Equal(s.History().Events[6].Type, pb.GameEvent_PHONY_TILES_RETURNED)
}

// A note on a move, the lines sharing it too; a play's "scored as" line
// stays; players renamed.
func TestNotesAndPlayers(t *testing.T) {
	is := is.New(t)
	s := load(t)
	is.NoErr(s.SetScoredAs(0, 30))
	is.NoErr(s.SetNote(0, "  a fine\r\nopening "))
	is.Equal(s.History().Events[0].Note, "a fine\nopening\nscored as 30")
	is.NoErr(s.Pass(2, "")) // a variation sharing move 1
	is.Equal(s.Line().ID, 1)
	is.NoErr(s.SetNote(0, ""))
	is.Equal(s.History().Events[0].Note, "scored as 30")
	is.Equal(s.Lines()[0].History().Events[0].Note, "scored as 30")
	is.True(s.SetNote(0, "scored as 5") != nil)
	is.True(s.SetNote(99, "x") != nil)

	is.NoErr(s.SetPlayers([2]string{" Doug  Smith ", "Emely"}))
	p := s.Lines()[0].History().Players
	is.Equal(p[0].RealName, "Doug Smith")
	is.Equal(p[0].Nickname, "Doug_Smith")
	is.Equal(s.History().Players[1].Nickname, "Emely")
	is.True(s.SetPlayers([2]string{"a", "A"}) != nil)
	is.True(s.SetPlayers([2]string{"a", " "}) != nil)
}

// A play scored 10 over its worth, as a challenge's bonus is often written
// (Quackle's [+10]): found as one, and taken out of the play's score as a
// bonus after it, the totals as they were.
func TestChallengeBonuses(t *testing.T) {
	is := is.New(t)
	s := writtenOver(t, 10)
	written := clone(s.History())
	bad, err := s.Misscored()
	is.NoErr(err)
	is.Equal(len(bad), 1)
	turn := bad[0].Turn
	is.Equal(bad[0], Misscore{Turn: turn, Recorded: 44, Worth: 34, Bonus: 10})
	n := s.Turns()
	is.True(s.ChallengeBonuses([]int{turn + 1}) != nil) // not one
	is.Equal(s.Turns(), n)

	is.NoErr(s.ChallengeBonuses([]int{turn}))
	h := s.History()
	is.Equal(s.Turns(), n+1)
	is.Equal(h.Events[turn].Score, int32(34))
	is.Equal(h.Events[turn].Cumulative, int32(66))
	e := h.Events[turn+1]
	is.Equal(e.Type, pb.GameEvent_CHALLENGE_BONUS)
	is.Equal(e.PlayerIndex, h.Events[turn].PlayerIndex)
	is.Equal(e.Bonus, int32(10))
	is.Equal(e.Cumulative, int32(76))
	is.Equal(h.FinalScores, written.FinalScores)
	is.Equal(h.Events[len(h.Events)-1].Cumulative, written.Events[len(written.Events)-1].Cumulative)
	bad, err = s.Misscored()
	is.NoErr(err)
	is.Equal(len(bad), 0)
	// The guessed rule (double, for TWL) gives no bonus: it's one that does.
	is.True(s.RuleGuessed())
	is.True(h.ChallengeRule == pb.ChallengeRule_FIVE_POINT || h.ChallengeRule == pb.ChallengeRule_TEN_POINT)
	gcg, err := gcgio.GameHistoryToGCG(h, true)
	is.NoErr(err)
	is.True(strings.Contains(gcg, "(challenge) +10 76"))

	// A game's own rule that gives no bonus: none.
	written.ChallengeRule = pb.ChallengeRule_DOUBLE
	s, err = fromHistory(config.DefaultConfig(), written, true)
	is.NoErr(err)
	err = s.ChallengeBonuses([]int{turn})
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "double"))
	is.Equal(s.Turns(), n)
}

// Only 5 or 10 points over may be a challenge's bonus.
func TestNoChallengeBonus(t *testing.T) {
	is := is.New(t)
	s := misscored(t) // 4 over
	bad, err := s.Misscored()
	is.NoErr(err)
	is.Equal(len(bad), 1)
	is.Equal(bad[0].Bonus, 0)
	is.True(s.ChallengeBonuses([]int{bad[0].Turn}) != nil)
}

// A move's time left, as a clock gives it: in each line sharing the move.
func TestSetTimeLeft(t *testing.T) {
	is := is.New(t)
	s := load(t)
	is.NoErr(s.SetTimeLeft(0, 1_500_000))
	is.Equal(s.History().Events[0].MillisRemaining, int32(1_500_000))
	is.NoErr(s.Pass(2, "")) // a variation sharing move 1
	is.NoErr(s.SetTimeLeft(0, -61_000))
	is.Equal(s.History().Events[0].MillisRemaining, int32(-61_000))
	is.Equal(s.Lines()[0].History().Events[0].MillisRemaining, int32(-61_000))
	is.True(s.SetTimeLeft(99, 0) != nil)
}
