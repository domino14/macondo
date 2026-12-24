package session

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/matryer/is"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// doug_v_emely: doug opens DINNVWY 8D WINDY; at turn 5 emely plays the
// phony TIL.., taken off at turn 6; the record has every rack.
func load(t *testing.T) *Session {
	t.Helper()
	s, err := Load(config.DefaultConfig(), "../gcgio/testdata/doug_v_emely.gcg")
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	return s
}

func sorted(s string) string {
	r := []rune(s)
	slices.Sort(r)
	return string(r)
}

func TestLoad(t *testing.T) {
	is := is.New(t)
	s := load(t)
	is.True(s.Turns() > 20)
	r, err := s.Rack(0)
	is.NoErr(err)
	is.Equal(r, "DINNVWY")
	_, err = s.At(s.Turns() + 1)
	is.True(err != nil)
}

// A play at an earlier turn starts a variation, and the main line stays;
// of the mover's new rack, only the leave is known.
func TestPlayStartsVariation(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n := s.Turns()
	is.NoErr(s.Play(0, "", "8g", "WIND"))
	is.Equal(s.Turns(), 1)
	is.Equal(len(s.Lines()), 2)
	is.Equal(s.Line().ID, 1)
	is.Equal(len(s.Lines()[0].History().Events), n)
	e := s.History().Events[0]
	is.Equal(e.Type, pb.GameEvent_TILE_PLACEMENT_MOVE)
	is.Equal(e.Position, "8G")
	is.Equal(e.Score, int32(16)) // W4 I1 N1 D2, doubled on the star
	is.Equal(e.Rack, "DINNVWY")
	is.Equal(sorted(s.History().LastKnownRacks[0]), "NVY")
	is.Equal(s.History().LastKnownRacks[1], "")
	r, err := s.Rack(1)
	is.NoErr(err)
	is.Equal(r, "")
}

// Where the record has no rack, a play draws exactly its tiles from the
// unseen ones; a set rack is played from.
func TestUnknownAndSetRacks(t *testing.T) {
	is := is.New(t)
	s := load(t)
	// A variation from the first turn: the record has no racks after it.
	is.NoErr(s.Play(0, "", "8G", "WIND"))
	is.NoErr(s.Play(1, "", "7G", "ZA"))
	is.Equal(sorted(s.History().Events[1].Rack), "AZ")

	is.NoErr(s.SetRack(2, 0, "AEJNOSV"))
	r, err := s.Rack(2)
	is.NoErr(err)
	is.Equal(r, "AEJNOSV")
	is.NoErr(s.Play(2, "", "I4", "JAVE."))
	e := s.History().Events[2]
	is.Equal(e.Rack, "AEJNOSV")
	is.Equal(e.Score, int32(29)) // JAVEN 16 (E on a 2L), ZAE 13
	// Tiles that aren't unseen.
	is.True(s.Play(3, "", "F2", "ZZZ") != nil)
}

// A rack that holds the move played is set in place; one that doesn't
// cuts the line there, ending with it, and the other lines keep theirs.
func TestSetRackCuts(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n := s.Turns()
	is.NoErr(s.SetRack(1, 1, "ADEEGIL")) // the rack played from
	is.Equal(s.Turns(), n)

	is.NoErr(s.Play(0, "", "8G", "WIND")) // a variation
	is.NoErr(s.Switch(0))
	// Asked first, without setting it.
	cuts, err := s.RackCuts(2, 0, "BCFHKMP")
	is.NoErr(err)
	is.True(cuts)
	is.Equal(s.Turns(), n)
	cuts, err = s.RackCuts(1, 1, "ADEEGIL")
	is.NoErr(err)
	is.True(!cuts)
	_, err = s.RackCuts(1, 0, "ADEEGIL") // not the player on turn
	is.True(err != nil)
	is.NoErr(s.SetRack(2, 0, "BCFHKMP")) // doesn't hold JAVE..N
	is.Equal(s.Turns(), 2)
	h := s.History()
	is.Equal(h.PlayState, pb.PlayState_PLAYING)
	is.Equal(len(h.FinalScores), 0)
	is.Equal(h.LastKnownRacks[0], "BCFHKMP")
	is.Equal(sorted(h.LastKnownRacks[1]), "DEI") // GALE's leave
	r, err := s.Rack(2)
	is.NoErr(err)
	is.Equal(r, "BCFHKMP")
	is.Equal(len(s.Lines()), 2)
	is.Equal(len(s.Lines()[1].History().Events), 1)

	// Played from: the line goes on from the rack.
	is.NoErr(s.Exchange(2, "", "BCF"))
	is.Equal(s.Turns(), 3)
	is.Equal(s.History().Events[2].Rack, "BCFHKMP")
}

// A rack corrected after its move was made carries what the move now
// leaves to the player's later racks, where those hold what it left
// before: the next move's rack, and the rack known at the end.
func TestSetRackCarriesLeave(t *testing.T) {
	is := is.New(t)
	s := load(t)
	// A variation from the first turn: the record has no racks after it.
	is.NoErr(s.Play(0, "", "8G", "WIND"))
	is.NoErr(s.Play(1, "", "7G", "ZA"))
	is.NoErr(s.SetRack(2, 0, "AEJNOSV"))
	is.NoErr(s.Play(2, "", "I4", "JAVE.")) // leaves NOS
	is.NoErr(s.Pass(3, ""))
	is.Equal(sorted(s.History().LastKnownRacks[0]), "NOS")

	// The rack had an R, not the O: JAVE.N leaves NRS, at the end.
	is.NoErr(s.SetRack(2, 0, "AEJNRSV"))
	is.Equal(s.Turns(), 4)
	is.Equal(sorted(s.History().LastKnownRacks[0]), "NRS")

	// Through a later move: its rack, and what it leaves.
	is.NoErr(s.Exchange(4, "", "S")) // from NRS, the rack the record knows
	is.Equal(sorted(s.History().Events[4].Rack), "NRS")
	is.Equal(sorted(s.History().LastKnownRacks[0]), "NR")
	is.NoErr(s.SetRack(2, 0, "AEJLNSV")) // leaves LNS
	is.Equal(s.Turns(), 5)
	is.Equal(sorted(s.History().Events[4].Rack), "LNS")
	is.Equal(sorted(s.History().LastKnownRacks[0]), "LN")

	// A rack typed later that holds the new leave stays as typed.
	is.NoErr(s.Pass(5, ""))
	is.NoErr(s.SetRack(6, 0, "DELNOTU"))
	is.NoErr(s.SetRack(2, 0, "AEJLNSV")) // the same rack again
	is.Equal(s.History().LastKnownRacks[0], "DELNOTU")
	is.NoErr(s.SetRack(2, 0, "AEJNOSV")) // leaves NOS; DELNOTU holds it
	is.Equal(s.History().LastKnownRacks[0], "DELNOTU")
	is.Equal(sorted(s.History().Events[4].Rack), "NOS")
}

func TestExchangeAndPass(t *testing.T) {
	is := is.New(t)
	s := load(t)
	is.NoErr(s.Exchange(0, "", "VWY"))
	e := s.History().Events[0]
	is.Equal(e.Type, pb.GameEvent_EXCHANGE)
	is.Equal(e.Exchanged, "VWY")

	// A pass keeps a known rack known.
	is.NoErr(s.SetRack(1, 1, "ADEEGIL"))
	is.NoErr(s.Pass(1, ""))
	is.Equal(s.History().Events[1].Type, pb.GameEvent_PASS)
	is.Equal(s.History().LastKnownRacks[1], "ADEEGIL")

	// A pass by a player whose rack isn't recorded records what's known
	// of it: the exchange's leave.
	is.NoErr(s.Pass(2, ""))
	is.Equal(sorted(s.History().Events[2].Rack), "DINN")
	is.Equal(sorted(s.History().LastKnownRacks[0]), "DINN")

	// A rack known only in part can't exchange tiles it doesn't hold.
	is.True(s.Exchange(2, "ABC", "XYZ") != nil)
}

// The phony at turn 5 comes off when challenged at turn 6, as the record
// has it: the main line, no variation.
func TestChallenge(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n := s.Turns()
	is.Equal(s.History().Events[6].Type, pb.GameEvent_PHONY_TILES_RETURNED)
	is.NoErr(s.Challenge(6, nil, false))
	is.Equal(s.Turns(), n)
	is.Equal(len(s.Lines()), 1)
	is.True(s.Challenge(0, nil, false) != nil) // nothing played yet

	// WINDY is good: under DOUBLE, the challenger loses the turn.
	s = load(t)
	is.NoErr(s.Challenge(1, nil, false))
	is.Equal(s.Turns(), 2)
	is.Equal(len(s.Lines()), 2)
	is.Equal(s.History().Events[1].Type, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS)
	is.Equal(s.History().Events[1].PlayerIndex, uint32(1))
}

// A failed edit leaves the record as it was.
func TestFailedEditsChangeNothing(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n, before := s.Turns(), s.History()
	for _, err := range []error{
		s.Play(0, "", "Z99", "WINDY"),
		s.Play(0, "", "hello", "WINDY"),
		s.Play(0, "", "8D", "WINDYY"), // not on the rack
		s.Play(0, "", "1A", "WINDY"),  // misses the star
		s.Play(n, "", "8D", "WINDY"),  // the game is over
		s.SetRack(0, 0, "XXXXXXX"),    // doesn't hold WINDY, and there's one X
		s.SetRack(0, 1, "AEIOU"),      // not on turn then
		s.SetRack(n, 0, "ABCDEFGH"),   // too many
	} {
		is.True(err != nil)
	}
	is.Equal(s.Turns(), n)
	is.Equal(s.History(), before)
	is.True(strings.Contains(s.Play(0, "", "Z99", "WINDY").Error(), "isn't on the board"))
	is.True(strings.Contains(s.Play(0, "", "hello", "WINDY").Error(), "isn't a square"))
}

// A move can't be made from tiles the other player is known to hold
// (issue #747). One was: a play from an unknown rack drew exactly its
// tiles from the bag and both racks, and the record kept the other's known
// leave too, more A's than the game has. The game at its end then couldn't
// be made, so it couldn't be shown or saved.
func TestMoveLeavesTilesTheOtherHolds(t *testing.T) {
	is := is.New(t)
	s, err := New(config.DefaultConfig(), NewGame{Lexicon: "NWL23"})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(s.Play(0, "", "8D", "TWICE"))
	is.True(s.SetRack(1, 1, "WWAAAAA") != nil) // one W is left
	is.NoErr(s.SetRack(1, 1, "AAAABDE"))
	is.NoErr(s.Play(1, "", "H7", "BEAD"))
	// Player 2 holds AAAE: of the nine A's, one is on the board, three on
	// their rack, five unseen to Player 1.
	is.NoErr(s.Play(2, "", "7E", "AA"))
	is.NoErr(s.Pass(3, ""))
	is.NoErr(s.Play(4, "", "I9", "AA"))
	is.NoErr(s.Pass(5, ""))
	n, before := s.Turns(), s.History()
	is.Equal(before.LastKnownRacks[1], "AAAE")

	err = s.Play(6, "", "9D", "AA") // a tenth A
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "Player 2 is known to hold AAAE"))
	is.True(s.Exchange(6, "AAAAAAS", "AAAAAA") != nil) // a typed rack
	// A rack set where a move was made, at a turn the other's leave is
	// known: Player 2 holds AAAE then.
	err = s.SetRack(2, 0, "AAAAAAS")
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "known to hold AAAE"))
	is.Equal(s.Turns(), n)
	is.Equal(s.History(), before)
	_, err = s.At(n)
	is.NoErr(err)
	is.NoErr(s.SetRack(2, 0, "AAAAAST")) // five A's: all those unseen
}

// A new game has no turns and no racks; plays draw their tiles. Under
// VOID a phony isn't played.
func TestNew(t *testing.T) {
	is := is.New(t)
	s, err := New(config.DefaultConfig(), NewGame{Players: [2]string{"José Arcadio", "Úrsula"}, Lexicon: "nwl23"})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	h := s.History()
	is.Equal(s.Turns(), 0)
	is.Equal(h.Lexicon, "NWL23")
	is.Equal(h.Players[0].Nickname, "José_Arcadio")
	is.Equal(h.Players[0].RealName, "José Arcadio")
	r, err := s.Rack(0)
	is.NoErr(err)
	is.Equal(r, "")
	is.NoErr(s.Play(0, "", "8D", "WINDY"))
	is.Equal(s.History().Events[0].Score, int32(32))
	is.True(s.Play(1, "", "7C", "ZQXJ") != nil) // VOID: not a word

	_, err = New(config.DefaultConfig(), NewGame{Players: [2]string{"a b", "a  b"}})
	is.True(err != nil) // the same name
	_, err = New(config.DefaultConfig(), NewGame{Lexicon: "MYWORDS"})
	is.True(err != nil) // which tiles?
	_, err = New(config.DefaultConfig(), NewGame{Variant: "chess"})
	is.True(err != nil)

	s, err = New(config.DefaultConfig(), NewGame{Lexicon: "NWL23", Variant: "classic_super", ChallengeRule: pb.ChallengeRule_DOUBLE})
	is.NoErr(err)
	is.Equal(s.History().BoardLayout, "SuperCrosswordGame")
	g, err := s.At(0)
	is.NoErr(err)
	is.Equal(g.Board().Dim(), 21)
}

// Variations: a move made at an earlier turn is a line of its own; the
// move a line already has goes to that line; lines are switched, made
// the main line and deleted; a rack set where lines share a turn is set
// in each.
func TestVariations(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n := s.Turns()
	main := s.Line()

	is.NoErr(s.Play(2, "", "9G", "AS")) // doug, instead of JAVE..N
	v1 := s.Line()
	is.Equal(v1.ID, 1)
	is.Equal(s.Turns(), 3)
	b := s.Branches()
	is.Equal(len(b), 1)
	is.Equal(b[0].Turn, 2)
	is.Equal(b[0].Line, 0)
	is.Equal(b[0].Event.Position, "E3")

	// The main line's move at turn 2 goes back to the main line.
	is.NoErr(s.Play(2, "", "E3", "JAVE..N"))
	is.Equal(s.Line(), main)
	is.Equal(s.Turns(), n)
	is.Equal(len(s.Lines()), 2)
	b = s.Branches()
	is.Equal(len(b), 1)
	is.Equal(b[0].Turn, 2)
	is.Equal(b[0].Line, 1)

	// v1's move again goes to v1, and on from its end continues it.
	is.NoErr(s.Play(2, "", "9G", "AS"))
	is.Equal(s.Line(), v1)
	is.NoErr(s.Pass(3, ""))
	is.Equal(s.Turns(), 4)
	is.Equal(sorted(s.History().Events[3].Rack), "DEI") // what emely's last move left
	is.Equal(len(s.Lines()), 2)

	// A variation of the variation.
	is.NoErr(s.Exchange(3, "", "Q"))
	v2 := s.Line()
	is.Equal(v2.ID, 2)
	is.Equal(len(s.Branches()), 2) // the main line at 2, v1 at 3
	is.Equal(s.Parts(v2), 2)

	// A rack set at turn 1, which all three share, is set in each.
	is.NoErr(s.SetRack(1, 1, "AEEGILD"))
	for _, l := range s.Lines() {
		is.Equal(l.History().Events[1].Rack, "ADEEGIL")
	}

	is.NoErr(s.Switch(0))
	is.Equal(s.Line(), main)
	is.True(s.Switch(9) != nil)

	is.NoErr(s.Promote(2))
	is.Equal(s.Lines()[0], v2)
	is.Equal(v2.ID, 0)
	is.Equal(main.ID, 2)

	is.NoErr(s.Delete(2)) // the old main line, the current one
	is.Equal(len(s.Lines()), 2)
	is.Equal(s.Line(), v2)
	is.NoErr(s.Delete(0))
	is.Equal(s.Lines()[0], v1)
	is.Equal(v1.ID, 0)
	is.True(s.Delete(0) != nil) // the last line
}

// A position after WINDY at 8D and GALE at 7C, doug (on turn) with
// AEJNOSV, 32-16, one scoreless turn before it.
const windyCGP = "15/15/15/15/15/15/2GALE9/3WINDY7/15/15/15/15/15/15/15 AEJNOSV/ 32/16 1 lex NWL23;"

// A CGP loads as a game with no moves, at its position; moves made from it
// go on from there, and going back goes back to it.
func TestFromCGP(t *testing.T) {
	is := is.New(t)
	s, err := Load(config.DefaultConfig(), "cgp "+windyCGP)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(s.Turns(), 0)
	r, err := s.Rack(0)
	is.NoErr(err)
	is.Equal(r, "AEJNOSV")
	g, err := s.At(0)
	is.NoErr(err)
	is.Equal(g.Board().TilesPlayed(), 9)
	is.Equal(g.PointsFor(0), 32)

	is.NoErr(s.Play(0, "", "E3", "JAVE..N"))
	is.Equal(s.Turns(), 1)
	is.Equal(s.History().Events[0].Score, int32(34))
	is.Equal(s.History().Events[0].Cumulative, int32(66))
	g, err = s.At(1)
	is.NoErr(err)
	is.Equal(g.Board().TilesPlayed(), 14)
	g, err = s.At(0)
	is.NoErr(err)
	is.Equal(g.Board().TilesPlayed(), 9)

	// A variation from the position.
	is.NoErr(s.Play(0, "", "9G", "AS"))
	is.Equal(len(s.Lines()), 2)
	is.Equal(s.History().Events[0].Position, "9G")

	// A .cgp file.
	path := filepath.Join(t.TempDir(), "windy.cgp")
	is.NoErr(os.WriteFile(path, []byte(windyCGP+"\n"), 0o600))
	s, err = Load(config.DefaultConfig(), path)
	is.NoErr(err)
	is.Equal(s.Turns(), 0)

	_, err = Load(config.DefaultConfig(), "15/15 AB/ 0/0 0")
	is.True(err != nil) // a board of two rows isn't a CGP of one
}

// A challenge's words, each good or not; the words challenged decide it,
// and under the 5-point rule the bonus can be for each word challenged.
func TestChallengeWords(t *testing.T) {
	is := is.New(t)
	s := load(t)
	w, err := s.Words(5)
	is.NoErr(err)
	is.Equal(w, []ChallengedWord{{"DONATES", true}, {"JAVELINA", true}})
	w, err = s.Words(6) // the phony TIL..
	is.NoErr(err)
	is.True(slices.ContainsFunc(w, func(c ChallengedWord) bool { return !c.Valid }))
	_, err = s.Words(0)
	is.True(err != nil)

	is.NoErr(s.SetChallengeRule(pb.ChallengeRule_FIVE_POINT))
	is.NoErr(s.Challenge(5, []string{"donates", "javelina"}, true))
	e := s.History().Events[5]
	is.Equal(e.Type, pb.GameEvent_CHALLENGE_BONUS)
	is.Equal(e.Bonus, int32(10))
	is.Equal(e.PlayerIndex, uint32(0)) // doug's play
	main := s.Lines()[0]
	is.Equal(main.History().ChallengeRule, pb.ChallengeRule_FIVE_POINT) // the game's rule
	is.NoErr(s.Switch(main.ID))
	is.NoErr(s.Challenge(5, []string{"DONATES"}, true))
	is.Equal(s.History().Events[5].Bonus, int32(5))
	is.NoErr(s.Switch(main.ID))
	is.NoErr(s.Challenge(5, nil, false)) // per play
	is.Equal(s.History().Events[5].Bonus, int32(5))
	is.True(s.Challenge(5, []string{"QI"}, false) != nil)
}

// A record that doesn't say its challenge rule gets its lexicon's usual
// one; void doesn't take a game with a phony in it.
func TestChallengeRule(t *testing.T) {
	is := is.New(t)
	for _, c := range []struct {
		lexicon string
		rule    pb.ChallengeRule
		perWord bool
	}{
		{"CSW24", pb.ChallengeRule_FIVE_POINT, true},
		{"csw19", pb.ChallengeRule_FIVE_POINT, true},
		{"NWL23", pb.ChallengeRule_DOUBLE, false},
		{"TWL06", pb.ChallengeRule_DOUBLE, false},
		{"OMGNums", pb.ChallengeRule_DOUBLE, false},
		{"ECWL", pb.ChallengeRule_TEN_POINT, false},
		{"FRA24", pb.ChallengeRule_TEN_POINT, false},
	} {
		rule, perWord := LexiconRule(c.lexicon)
		is.Equal(rule, c.rule)
		is.Equal(perWord, c.perWord)
	}

	s := load(t) // NWL20
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_DOUBLE)
	is.True(s.SetChallengeRule(pb.ChallengeRule_VOID) != nil)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_DOUBLE)

	gcg := `#lexicon CSW21
#player1 doug doug
#player2 emely emely
>doug: DINNVWY 8D WINDY +32 32
>emely: ADEEGIL 7C GALE +16 16
`
	path := filepath.Join(t.TempDir(), "csw.gcg")
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
	s, err := Load(config.DefaultConfig(), path)
	is.NoErr(err)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_FIVE_POINT)
	is.NoErr(s.SetChallengeRule(pb.ChallengeRule_VOID)) // every play good

	s, err = Load(config.DefaultConfig(), "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex CSW21;")
	is.NoErr(err)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_FIVE_POINT)
}

// The rule can change only to one the challenges already ruled fit: a
// bonus of 5 (for the play or each word), 10, 0, or a lost turn. A record
// whose challenges its lexicon's rule doesn't fit gets one they do.
func TestChallengeRuleLocked(t *testing.T) {
	is := is.New(t)
	gcg := func(lexicon, bonus string) *Session {
		t.Helper()
		text := "#lexicon " + lexicon + `
#player1 doug doug
#player2 emely emely
>doug: DINNVWY 8D WINDY +32 32
>doug: DINNVWY (challenge) ` + bonus + `
>emely: ADEEGIL 7C GALE +16 16
`
		path := filepath.Join(t.TempDir(), "game.gcg")
		is.NoErr(os.WriteFile(path, []byte(text), 0o600))
		s, err := Load(config.DefaultConfig(), path)
		is.NoErr(err)
		return s
	}
	s := gcg("NWL20", "+5 37") // not double: 5 points
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_FIVE_POINT)
	err := s.SetChallengeRule(pb.ChallengeRule_DOUBLE)
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "move 2 gave a good play a 5-point bonus"))
	is.True(s.SetChallengeRule(pb.ChallengeRule_TEN_POINT) != nil)
	is.True(s.SetChallengeRule(pb.ChallengeRule_SINGLE) != nil)
	is.True(s.SetChallengeRule(pb.ChallengeRule_VOID) != nil)
	is.True(s.SetChallengeRule(pb.ChallengeRule_TRIPLE) != nil)
	is.NoErr(s.SetChallengeRule(pb.ChallengeRule_FIVE_POINT))

	s = gcg("CSW21", "+10 42") // 5 for each of two words, or 10
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_FIVE_POINT)
	is.NoErr(s.SetChallengeRule(pb.ChallengeRule_TEN_POINT))
	s = gcg("CSW21", "+0 32") // single
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_SINGLE)

	// A challenge ruled here, in a variation, locks it too.
	s = load(t)
	is.NoErr(s.RuleFits(pb.ChallengeRule_SINGLE)) // only a phony off so far
	is.NoErr(s.Challenge(1, nil, false))          // WINDY is good: emely loses her turn (double, the guess)
	is.NoErr(s.Switch(0))
	err = s.RuleFits(pb.ChallengeRule_FIVE_POINT)
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "move 2 cost a challenger of a good play their turn"))
	is.Equal(s.RuleFits(pb.ChallengeRule_DOUBLE), nil)
}

// A time penalty at the game's end counts in the final scores; set again,
// it replaces the player's; 0 takes it off; not before the game's end.
func TestTimePenalty(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n := s.Turns()
	is.Equal(s.History().FinalScores, []int32{451, 345})
	is.NoErr(s.SetTimePenalty(1, 10))
	is.NoErr(s.SetTimePenalty(0, 120))
	is.Equal(s.Turns(), n+2)
	is.Equal(s.TimePenalty(0), 120)
	is.Equal(s.TimePenalty(1), 10)
	e := s.History().Events[n+1]
	is.Equal(e.Type, pb.GameEvent_TIME_PENALTY)
	is.Equal(e.Cumulative, int32(331))
	is.Equal(s.History().FinalScores, []int32{331, 335})
	is.Equal(s.History().Winner, int32(1))
	is.Equal(len(s.Lines()), 1) // the record's own, no variation

	is.NoErr(s.SetTimePenalty(1, 20))
	is.Equal(s.TimePenalty(1), 20)
	is.Equal(s.Turns(), n+2)
	is.Equal(s.History().FinalScores, []int32{331, 325})
	is.Equal(s.History().Winner, int32(0))
	is.NoErr(s.SetTimePenalty(0, 0))
	is.NoErr(s.SetTimePenalty(1, 0))
	is.Equal(s.Turns(), n)
	is.Equal(s.History().FinalScores, []int32{451, 345})

	is.True(s.SetTimePenalty(1, -5) != nil)
	is.NoErr(s.Pass(2, "")) // a variation, not over
	is.True(s.SetTimePenalty(0, 10) != nil)
}

// A move from a known rack leaves its leave known, not the tiles drawn;
// a position's racks are the known tiles topped up at random, the same
// each time and for either player; a move later from a known leave that
// needs other tiles takes them from the unseen ones.
func TestKnownLeaveAndFill(t *testing.T) {
	is := is.New(t)
	s, err := New(config.DefaultConfig(), NewGame{Lexicon: "NWL23"})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(s.SetRack(0, 0, "AEINRST"))
	is.NoErr(s.Play(0, "", "8F", "RAT"))
	is.Equal(s.History().Events[0].Rack, "AEINRST")
	is.Equal(sorted(s.History().LastKnownRacks[0]), "EINS")
	is.Equal(s.History().LastKnownRacks[1], "")

	is.NoErr(s.Pass(1, ""))
	is.Equal(s.Known(1, 1), "")
	is.Equal(sorted(s.Known(2, 0)), "EINS")

	g, err := s.At(2)
	is.NoErr(err)
	rack := g.RackLettersFor(0)
	is.Equal(len(rack), 7)
	is.Equal(len(Drawn(rack, s.Known(2, 0), g.Alphabet())), 3)
	is.Equal(int(g.RackFor(1).NumTiles()), 7) // the opponent's, all drawn
	again, err := s.At(2)
	is.NoErr(err)
	is.Equal(again.RackLettersFor(0), rack)
	is.Equal(again.RackLettersFor(1), g.RackLettersFor(1))

	// The record knows EINS: an exchange of E, I and Z holds those and Z.
	is.NoErr(s.Exchange(2, "", "EIZ"))
	is.Equal(sorted(s.History().Events[2].Rack), "EINSZ")
	is.Equal(sorted(s.History().LastKnownRacks[0]), "NS")
}

// A Catalan game played on the tiles the app dealt (the record knows only
// the tiles played), to the bag's last tile: Player_1 is shown IOORTTV,
// Player_2 DFM, the bag empty.
const dealtGCG = `#character-encoding UTF-8
#lexicon DISC2
#game-type classic
#tile-distribution catalan
#player1 Player_1 Player 1
#player2 Player_2 Player 2
>Player_1: AEILNOR 8B ENLAIRO +66 66
>Player_2: CEIMNY B4 CENYI.M +37 37
>Player_1: AAII C1 IAIA +11 77
>Player_2: ADEINTZ H6 AD.NITZE +74 111
>Player_1: ?ADEPTT E4 DEsT.PAT +90 167
>Player_2: IJQUR 2B J.QUIR +42 153
>Player_1: ABCLORU 13G R.BOLCAU +80 247
>Player_2: ACEENSS 14D ENCASES +91 244
>Player_1: EENORRS A9 ENSORRE +77 324
>Player_2: ABNSU G1 BANUS +28 272
>Player_1: ?AEEGRS 1G .ARbEGES +92 416
>Player_2: EL·LMNU 6H .NUL·LEM +18 290
>Player_1: LX 10D L.X +32 448
>Player_2: ÇEPS N10 ESP.Ç +36 326
>Player_1: AEGIRSS O4 AGRISES +82 530
>Player_2: AAHLU 15K HALAU +56 382
`

// With the bag empty, a move from a rack the record doesn't know is made
// from the racks shown: the mover keeps what it doesn't play (known from
// then on), and the other holds the rest.
func TestBagEmptyHoldsShownRacks(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "dealt.gcg")
	is.NoErr(os.WriteFile(path, []byte(dealtGCG), 0o600))
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	g, err := s.At(16)
	is.NoErr(err)
	is.Equal(g.Bag().TilesRemaining(), 0)
	shown := [2]string{g.RackLettersFor(0), g.RackLettersFor(1)}
	is.Equal(len(shown[0]), 7)

	// VOR.TO plays five of Player_1's seven (the tiles it needs, shown on
	// either rack): two stay, the game goes on, and Player_2 holds the
	// three left.
	is.NoErr(s.Play(16, "", "L3", "VOR.TO"))
	held := s.History().Events[16].Rack
	is.Equal(len(held), 7)
	g, err = s.At(17)
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	is.Equal(sorted(s.Known(17, 0)), sorted(g.RackLettersFor(0)))
	is.Equal(len(g.RackLettersFor(0)), 2)
	is.Equal(sorted(held+g.RackLettersFor(1)), sorted(shown[0]+shown[1]))
}

// A game entered with Player_1's last rack unknown: J.T empties the bag,
// leaving Player_2 GLMOR and a tile drawn. The game deals Player_1 CEOOQST
// and Player_2 the N.
const dealtOtherTileGCG = `#character-encoding UTF-8
#description Created with Macondo
#id org.macondo 6b28f963aaf4ae1f48000002
#lexicon FRA24
#game-type classic
#tile-distribution french
#player1 Player_1 Player_1
#player2 Player_2 Player_2
>Player_1: AEFIIPR 8B PIFERAI +82 82
>Player_2: BLLNUXY 9H LYNX +34 34
>Player_1:  - +0 82
>Player_2: ABEEILU F5 EBE.LUAI +68 102
>Player_1: AGILSTU 5D GU.TALIS +86 168
>Player_2: BEEHIRT 11E H.BITER +48 150
>Player_1:  - +0 168
>Player_2: AEENTVV C7 V.VANTE +42 192
>Player_1:  - +0 168
>Player_2: AAEEPSU L10 EAU +19 211
>Player_1: ?CESSZ 14A CaSSEZ +86 254
>Player_2: AAEEMPS A10 ESPA.E +39 250
>Player_1: DL H4 D.L +6 260
>Player_2: AADEMNN 4J MAN +13 263
>Player_1: DI K7 DI. +13 273
>Player_2: ADENORU 8K .NDOU +21 284
>Player_1:  - +0 273
>Player_2: AEEIKMR 3I MARIEE +27 311
>Player_1: IU D8 .UI +13 286
>Player_2: ?EFJKOR 2J KiF +77 388
>Player_1: AENORST N7 R.NEOTAS +70 356
>Player_2: EHJLORU O11 HOUER +39 427
>Player_1: EW N1 EW. +24 380
>Player_2: GJLMORT 1M J.T +30 457
#rack2 GLMOR
`

// With the bag empty, a play that needs a tile dealt to the other player
// takes that one alone from them: for .CONE, Player_1 has Player_2's N and
// gives up a tile for it. They were also given Player_2's O, the play
// having used one of their two and a third being unseen; Player_2 is known
// to hold it, so the racks didn't fit and the play was refused.
func TestBagEmptyPlayKeepsOthersKnownTiles(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "dealt.gcg")
	is.NoErr(os.WriteFile(path, []byte(dealtOtherTileGCG), 0o600))
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	n := s.Turns()
	g, err := s.At(n)
	is.NoErr(err)
	is.Equal(g.Bag().TilesRemaining(), 0)
	is.Equal(g.RackLettersFor(0), "CEOOQST")
	is.Equal(g.RackLettersFor(1), "GLMNOR")

	is.NoErr(s.Play(n, "", "H11", ".CONE"))
	is.Equal(s.History().LastKnownRacks, []string{"OQS", "GLMOR"})
	g, err = s.At(n + 1)
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	is.Equal(g.RackLettersFor(0), "OQS")
	is.Equal(g.RackLettersFor(1), "GLMORT")
}

// A game entered with Logan's racks unknown: Sean_Roberson empties the
// bag with .UQ (the tile drawn unknown), and Logan plays IRE from the rack
// the game dealt at the empty bag, EEGIMNR. The record keeps the racks
// left: EGMN, and ADEST (the tile drawn after .UQ isn't known).
const dealtAtEmptyBagGCG = `#character-encoding UTF-8
#lexicon NWL23
#player1 Logan Logan
#player2 Sean_Roberson Sean Roberson
>Logan: AAAA -AAAA +0 0
>Sean_Roberson: EIOPUVV -OUVV +0 0
>Logan: GITW 8E TWIG +16 16
>Sean_Roberson: ?AEIOPV F5 AVO. +18 18
>Logan: BF G7 F.B +24 40
>Sean_Roberson: ?CDEEIP E3 CEP +22 40
>Logan: ORTU E8 .ROUT +10 50
>Sean_Roberson: ?DDEINV 4B DIV. +16 56
>Logan: GQR -QGR +0 50
>Sean_Roberson: ?ADENTX 3B AX +39 95
>Logan: APT A1 PAT +25 75
>Sean_Roberson: ?DEENOT F11 TOE +7 102
>Logan: ANY G3 ANY +15 90
>Sean_Roberson: ?DEEENS 14C NEEDlES +70 172
>Logan: JTU H1 JUT +32 122
>Sean_Roberson: DEGIIOU 15H DOGIE +35 207
>Logan: ELL B2 L..LE +20 142
>Sean_Roberson: FHIMOUY A6 YUM +29 236
>Logan: AKNR 14L RANK +18 160
>Sean_Roberson: ?AEFHIO O12 FA.E +45 281
>Logan: ILR H8 .IRL +9 169
>Sean_Roberson: ?BHIORS I1 OH +19 300
>Logan: Z 9G ..Z +24 193
>Sean_Roberson: ?BEIRSW 15A BREW +50 350
>Logan: AA 13L AA +11 204
>Sean_Roberson: ?CILORS 12J ROC +22 372
>Logan: N 6A ..N +6 210
>Sean_Roberson: ?IIILNS 1H ..IN +11 383
>Logan: O C13 O.. +6 216
>Sean_Roberson: ?HIIILS K1 .IHILISm +70 453
>Logan: O 6J O. +4 220
>Sean_Roberson: ADEQSTU 7K .UQ +22 475
>Logan: EEGIMNR 8M IRE +20 240
#rack1 EGMN
#rack2 ADEST
`

// With the bag empty, a rack set at the end gives the other player the
// rest of the unseen tiles: Sean_Roberson's ADEETS needs the E the game had
// dealt Logan, who then holds GMNS. It took the E twice: the racks didn't
// fit, both were left empty, and the game read Logan as having gone out
// with IRE.
func TestBagEmptyRackSetGivesOtherTheRest(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "dealt.gcg")
	is.NoErr(os.WriteFile(path, []byte(dealtAtEmptyBagGCG), 0o600))
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(s.Turns(), 33)
	is.NoErr(s.SetRack(33, 1, "ADEETS"))
	is.Equal(s.History().LastKnownRacks, []string{"GMNS", "ADEEST"})
	is.True(!s.Waiting(33))
	g, err := s.At(33)
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	is.Equal(g.Bag().TilesRemaining(), 0)
	is.Equal(g.RackLettersFor(0), "GMNS")
	is.Equal(g.RackLettersFor(1), "ADEEST")

	is.NoErr(s.Play(33, "", "O3", "SEDAT."))
	g, err = s.At(34)
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_PLAYING)
	is.Equal(g.RackLettersFor(0), "GMNS")
	is.Equal(g.RackLettersFor(1), "E")
}

// Racks at the end that don't fit the unseen tiles together are an error,
// not a game whose racks are both empty.
func TestEndRacksThatDontFit(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "dealt.gcg")
	bad := strings.Replace(dealtAtEmptyBagGCG, "#rack2 ADEST", "#rack2 ADEEST", 1)
	is.NoErr(os.WriteFile(path, []byte(bad), 0o600))
	_, err := Load(config.DefaultConfig(), path)
	if err != nil && strings.Contains(err.Error(), "lexicon") {
		t.Skipf("no lexicon data: %v", err)
	}
	is.True(err != nil)
}

// A game's challenge rule is its own: a new game's can't change; a guessed
// one (a record that doesn't say, a position) is set once.
func TestChallengeRuleGuessed(t *testing.T) {
	is := is.New(t)
	s, err := New(config.DefaultConfig(), NewGame{Lexicon: "NWL20", ChallengeRule: pb.ChallengeRule_DOUBLE})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.True(!s.RuleGuessed())
	is.True(s.SetChallengeRule(pb.ChallengeRule_SINGLE) != nil)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_DOUBLE)

	s = load(t) // a GCG: the rule's a guess
	is.True(s.RuleGuessed())
	is.True(s.SetChallengeRule(pb.ChallengeRule_VOID) != nil) // a phony in it: still a guess
	is.True(s.RuleGuessed())
	is.NoErr(s.SetChallengeRule(pb.ChallengeRule_SINGLE))
	is.True(!s.RuleGuessed())
	is.True(s.SetChallengeRule(pb.ChallengeRule_DOUBLE) != nil)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_SINGLE)

	s, err = Load(config.DefaultConfig(), "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex CSW21;")
	is.NoErr(err)
	is.True(s.RuleGuessed())
}

// goingOut is a CSW24 game whose record stops just after Matthew goes out
// with OPUS (C12), Akshay left with INR: no challenge of the play, no rack
// points. cut is it without OPUS, so the play can be made.
func goingOut(t *testing.T, cut bool) *Session {
	t.Helper()
	path := "testdata/going_out_no_end.gcg"
	if cut {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		text, _, ok := strings.Cut(string(b), ">Matthew_Tunnicliffe: OPSU C12 OPUS")
		if !ok {
			t.Fatal("no OPUS in the record")
		}
		path = filepath.Join(t.TempDir(), "cut.gcg")
		if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	return s
}

// A record that stops just after a player went out had the play stand:
// the game ends, the other player's tiles counted twice to them, as the
// GCG then writes it (and reads it back the same). The turn before the
// rack points waits for the final pass, where the play can be challenged.
func TestRecordEndsAfterGoingOut(t *testing.T) {
	is := is.New(t)
	s := goingOut(t, false)
	is.Equal(s.Turns(), 26)
	e := s.History().Events[25]
	is.Equal(e.Type, pb.GameEvent_END_RACK_PTS)
	is.Equal(e.PlayerIndex, uint32(0))
	is.Equal(e.Rack, "INR")
	is.Equal(e.EndRackPoints, int32(6))
	is.Equal(e.Cumulative, int32(388))
	is.Equal(s.History().FinalScores, []int32{388, 520})
	is.Equal(s.History().Winner, int32(1))
	is.True(s.Waiting(25))
	is.True(!s.Waiting(24))
	is.True(!s.Waiting(26))
	g, err := s.At(26)
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)

	// Challenged instead: OPUS is good, so 5 points, then the rack points,
	// in a variation.
	is.NoErr(s.Challenge(25, nil, false))
	is.Equal(len(s.Lines()), 2)
	evts := s.History().Events
	is.Equal(len(evts), 27)
	is.Equal(evts[25].Type, pb.GameEvent_CHALLENGE_BONUS)
	is.Equal(evts[26].Type, pb.GameEvent_END_RACK_PTS)
	is.Equal(evts[26].Cumulative, int32(393))
	is.True(!s.Waiting(26))
}

// A variation of a finished game has its own end: where a player goes out
// in it, it waits for the final pass, which adds the rack points. It kept
// the main line's final scores, and so read as over without them.
func TestVariationGoingOutWaitsForFinalPass(t *testing.T) {
	is := is.New(t)
	s := goingOut(t, false)
	main := s.History().FinalScores
	is.Equal(main, []int32{388, 520})
	// Akshay passes in place of WAKE., then Matthew goes out with OPUS.
	is.NoErr(s.Pass(23, "AEIKNRW"))
	is.Equal(len(s.Lines()), 2)
	is.Equal(len(s.History().FinalScores), 0)
	is.NoErr(s.Play(24, "OPSU", "C12", "OPUS"))
	is.Equal(s.Turns(), 25)
	is.True(s.Waiting(25))

	// One saved with the main line's final scores waits as well.
	s.History().FinalScores = []int32{388, 520}
	is.True(s.Waiting(25))

	is.NoErr(s.Pass(25, ""))
	evts := s.History().Events
	e := evts[len(evts)-1]
	is.Equal(e.Type, pb.GameEvent_END_RACK_PTS)
	is.Equal(e.PlayerIndex, uint32(0))
	is.Equal(e.Rack, "AEIKNRW")
	is.Equal(e.EndRackPoints, int32(28)) // 14 points, twice
	is.Equal(e.Cumulative, int32(382+28))
	is.Equal(s.History().FinalScores, []int32{410, 483})
	is.Equal(s.Lines()[0].History().FinalScores, main)
}

// Made move by move: after OPUS goes out, Akshay can challenge or let it
// stand (the final pass); the game ends either way, with the rack points.
// Saved before either, the record has the play stand.
func TestGoingOutWaitsForFinalPass(t *testing.T) {
	is := is.New(t)
	for _, final := range []string{"pass", "challenge"} {
		s := goingOut(t, true)
		is.Equal(s.Turns(), 24)
		is.NoErr(s.Play(24, "", "C12", "OPUS"))
		is.Equal(s.Turns(), 25)
		is.True(s.Waiting(25))
		g, err := s.At(25)
		is.NoErr(err)
		is.Equal(g.PlayerOnTurn(), 1)
		is.Equal(g.RackLettersFor(1), "INR")
		rec, err := s.Record()
		is.NoErr(err)
		is.Equal(len(rec.Events), 26)
		is.Equal(rec.Events[25].Type, pb.GameEvent_END_RACK_PTS)
		is.Equal(rec.FinalScores, []int32{388, 520})
		is.Equal(len(s.History().Events), 25) // the session's own is as it was

		total := int32(388)
		if final == "pass" {
			is.NoErr(s.Pass(25, ""))
			is.Equal(s.History().Events[25].Type, pb.GameEvent_PASS)
			is.Equal(s.History().Events[25].Rack, "INR")
		} else {
			is.NoErr(s.Challenge(25, nil, false))
			is.Equal(s.History().Events[25].Type, pb.GameEvent_CHALLENGE_BONUS)
			total += 5
		}
		evts := s.History().Events
		is.Equal(len(evts), 27)
		is.Equal(evts[26].Type, pb.GameEvent_END_RACK_PTS)
		is.Equal(evts[26].Rack, "INR")
		is.Equal(evts[26].EndRackPoints, int32(6))
		is.Equal(evts[26].Cumulative, total)
		is.Equal(s.History().FinalScores, []int32{total, 520})
		g, err = s.At(27)
		is.NoErr(err)
		is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
		is.True(s.Play(27, "", "A1", "AB") != nil) // over
	}
}

// A record whose challenge rule is the game's own (a Woogles game's) keeps
// it, void too: only a rule the record doesn't say is guessed.
func TestKnownRuleIsntGuessed(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	h, err := gamesource.History(cfg, "../gcgio/testdata/one_tile_each.gcg")
	is.NoErr(err)
	s, err := fromHistory(cfg, clone(h), true)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_VOID)
	is.True(!s.RuleGuessed())
	is.True(s.SetChallengeRule(pb.ChallengeRule_DOUBLE) != nil)

	s, err = fromHistory(cfg, clone(h), false) // a GCG: guessed
	is.NoErr(err)
	is.True(s.RuleGuessed())
	is.True(s.History().ChallengeRule != pb.ChallengeRule_VOID)
}

// useWoogles points Woogles' API at handler for a test.
func useWoogles(t *testing.T, handler http.HandlerFunc) {
	srv := httptest.NewServer(handler)
	was := gamesource.WooglesAPI()
	gamesource.SetWooglesAPI(srv.URL)
	t.Cleanup(func() {
		gamesource.SetWooglesAPI(was)
		srv.Close()
	})
}

// A GCG downloaded from Woogles keeps its game's #id but not its rule:
// the rule is Woogles', asked for; Woogles not answering, it's guessed.
func TestDownloadedWooglesRule(t *testing.T) {
	is := is.New(t)
	gcg := `#id io.woogles AbCdEfGh
#lexicon NWL23
#player1 doug doug
#player2 emely emely
>doug: DINNVWY 8D WINDY +32 32
>emely: ADEEGIL 7C GALE +16 16
`
	path := filepath.Join(t.TempDir(), "downloaded.gcg")
	is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))

	var asked []string
	useWoogles(t, func(w http.ResponseWriter, r *http.Request) {
		asked = append(asked, r.URL.Path)
		w.Write([]byte(`{"game_request":{"challenge_rule":"FIVE_POINT"}}`))
	})
	s, err := Load(config.DefaultConfig(), path)
	is.NoErr(err)
	is.Equal(asked, []string{"/game_service.GameMetadataService/GetMetadata"})
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_FIVE_POINT)
	is.True(!s.RuleGuessed())

	// Void, Woogles' rule left out: void, not guessed.
	useWoogles(t, func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"game_request":{}}`))
	})
	s, err = Load(config.DefaultConfig(), path)
	is.NoErr(err)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_VOID)
	is.True(!s.RuleGuessed())

	useWoogles(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "down", http.StatusServiceUnavailable)
	})
	s, err = Load(config.DefaultConfig(), path)
	is.NoErr(err)
	is.Equal(s.History().ChallengeRule, pb.ChallengeRule_DOUBLE) // NWL's usual
	is.True(s.RuleGuessed())
}

// A snapshot keeps every line, the current one, and the notes and racks.
func TestSnapshot(t *testing.T) {
	is := is.New(t)
	s := load(t)
	n := s.Turns()
	is.NoErr(s.Play(0, "", "8g", "WIND"))
	is.NoErr(s.SetNote(0, "a try"))
	b, err := s.Snapshot()
	is.NoErr(err)
	r, err := Restore(config.DefaultConfig(), b)
	is.NoErr(err)
	is.Equal(len(r.Lines()), 2)
	is.Equal(r.Line().ID, 1)
	is.Equal(r.Turns(), 1)
	is.Equal(len(r.Lines()[0].History().Events), n)
	is.True(proto.Equal(r.History(), s.History()))
	is.Equal(r.Rules().LetterDistribution().Name, s.Rules().LetterDistribution().Name)
	// The next variation doesn't take a taken ID.
	is.NoErr(r.Switch(0))
	is.NoErr(r.Play(0, "", "8h", "WINDY"))
	is.Equal(len(r.Lines()), 3)
	_, err = Restore(config.DefaultConfig(), []byte(`{"version":9}`))
	is.True(err != nil)
}

// A game ended by six scoreless turns is over at its end, replayed: its
// record ends with the players' end rack penalties.
func TestScorelessEnd(t *testing.T) {
	is := is.New(t)
	s := load(t)
	is.NoErr(s.cut(5, 1, "DEIILTZ"))
	for i := 0; i < 6; i++ {
		is.NoErr(s.Pass(s.Turns(), ""))
	}
	h := s.History()
	is.Equal(h.PlayState, pb.PlayState_GAME_OVER)
	is.Equal(h.Events[len(h.Events)-1].Type, pb.GameEvent_END_RACK_PENALTY)
	g, err := s.At(s.Turns())
	is.NoErr(err)
	is.Equal(g.Playing(), pb.PlayState_GAME_OVER)
}
