package game

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/testhelpers"
)

var DefaultConfig = config.DefaultConfig()

func TestNewGame(t *testing.T) {
	is := is.New(t)
	players := []*pb.PlayerInfo{
		{Nickname: "JD", RealName: "Jesse"},
		{Nickname: "cesar", RealName: "César"},
	}
	rules, err := NewBasicGameRules(
		DefaultConfig, "CSW19", board.CrosswordGameLayout, "english",
		CrossScoreOnly, "")
	is.NoErr(err)
	game, err := NewGame(rules, players)
	is.NoErr(err)
	game.StartGame()
	is.Equal(game.bag.TilesRemaining(), 86)
}

func TestBackup(t *testing.T) {
	is := is.New(t)
	players := []*pb.PlayerInfo{
		{Nickname: "JD", RealName: "Jesse"},
		{Nickname: "cesar", RealName: "César"},
	}
	rules, err := NewBasicGameRules(
		DefaultConfig, "CSW19", board.CrosswordGameLayout, "english",
		CrossScoreOnly, "")
	is.NoErr(err)
	game, _ := NewGame(rules, players)

	game.StartGame()
	// Some positive number.
	game.SetStateStackLength(5)
	game.SetBackupMode(SimulationMode)
	// Overwrite the player on turn to be JD:
	game.SetPlayerOnTurn(0)
	alph := game.Alphabet()
	fmt.Println("Here")
	game.SetRackFor(0, tilemapping.RackFromString("ACEOTV?", alph))

	m := move.NewScoringMoveSimple(20, "H7", "AVOCET", "?", alph)
	game.PlayMove(m, false, 0)

	is.Equal(game.stackPtr, 1)
	is.Equal(game.players[0].points, 20)
	is.Equal(game.players[1].points, 0)
	is.Equal(game.bag.TilesRemaining(), 80)

	game.UnplayLastMove()
	is.Equal(game.stackPtr, 0)
	is.Equal(game.players[0].points, 0)
	is.Equal(game.players[1].points, 0)
	is.Equal(game.bag.TilesRemaining(), 86)
	is.Equal(game.players[0].rackLetters(), "?ACEOTV")
}

func TestValidate(t *testing.T) {
	is := is.New(t)
	players := []*pb.PlayerInfo{
		{Nickname: "JD", RealName: "Jesse"},
		{Nickname: "cesar", RealName: "César"},
	}

	rules, err := NewBasicGameRules(
		DefaultConfig, "CSW19", board.CrosswordGameLayout, "english",
		CrossScoreOnly, "")
	is.NoErr(err)

	g, _ := NewGame(rules, players)
	alph := g.Alphabet()
	g.StartGame()
	g.SetPlayerOnTurn(0)
	g.SetRackFor(0, tilemapping.RackFromString("HIS", alph))
	g.SetChallengeRule(pb.ChallengeRule_DOUBLE)
	m := move.NewScoringMoveSimple(12, "H7", "HIS", "", alph)
	words, err := g.ValidateMove(m)
	is.NoErr(err)
	is.Equal(len(words), 1)
	g.PlayMove(m, true, 0)
	is.Equal(g.history.Events[len(g.history.Events)-1].WordsFormed,
		[]string{"HIS"})
	g.SetRackFor(1, tilemapping.RackFromString("OIK", alph))
	m = move.NewScoringMoveSimple(13, "G8", "OIK", "", alph)
	words, err = g.ValidateMove(m)
	is.NoErr(err)
	is.Equal(len(words), 3)
	g.PlayMove(m, true, 0)
	is.Equal(g.history.Events[len(g.history.Events)-1].WordsFormed,
		[]string{"OIK", "OI", "IS"})

	g.SetRackFor(0, tilemapping.RackFromString("ADITT", alph))
	m = move.NewScoringMoveSimple(22, "10E", "DI.TAT", "", alph)
	words, err = g.ValidateMove(m)
	is.NoErr(err)
	is.Equal(len(words), 2)
	g.PlayMove(m, true, 0)
	is.Equal(g.history.Events[len(g.history.Events)-1].WordsFormed,
		[]string{"DIKTAT", "HIST"})
}

func TestPlayToTurnWithPhony(t *testing.T) {
	is := is.New(t)

	rules, err := NewBasicGameRules(
		DefaultConfig, "CSW19", board.CrosswordGameLayout, "english",
		CrossScoreOnly, "")
	is.NoErr(err)
	jsonFile, err := os.Open("./testdata/history1.json")
	is.NoErr(err)
	defer jsonFile.Close()

	bytes, err := io.ReadAll(jsonFile)
	is.NoErr(err)
	gameHistory := &pb.GameHistory{}
	err = json.Unmarshal(bytes, gameHistory)
	is.NoErr(err)

	g, err := NewFromHistory(gameHistory, rules, len(gameHistory.Events))
	is.NoErr(err)

	is.Equal(g.RackFor(0).TilesOn().UserVisible(testhelpers.EnglishAlphabet()),
		"EEHKNOQ")
	is.Equal(g.RackFor(1).TilesOn().UserVisible(testhelpers.EnglishAlphabet()),
		"?DEMOOW")
	log.Debug().Interface("lex", g.lexicon.Name()).Interface("wf", g.lastWordsFormed).Msg("info")
	// Player 0 challenges opponent's phony
	valid, err := g.ChallengeEvent(0, 1000)
	is.NoErr(err)
	is.Equal(valid, false)

	// check that game rolled back successfully
	is.Equal(len(g.History().Events), 3)
	is.Equal(g.History().Events[2].Type, pb.GameEvent_PHONY_TILES_RETURNED)

	// The tiles in the phony "DORMINE" should be gone.
	// An already empty tile to the left of DORMINE*
	is.Equal(g.Board().GetLetter(6, 6).IsPlayedTile(), false)
	// The D in DORMINE:
	is.Equal(g.Board().GetLetter(6, 7).IsPlayedTile(), false)

	// p1 gets their phony tiles back
	is.Equal(g.RackFor(1).TilesOn().UserVisible(testhelpers.EnglishAlphabet()),
		"DEIMNOR")
	// p0 still has their rack
	is.Equal(g.RackFor(0).TilesOn().UserVisible(testhelpers.EnglishAlphabet()),
		"EEHKNOQ")
}

func TestToCGP(t *testing.T) {
	is := is.New(t)

	rules, err := NewBasicGameRules(
		DefaultConfig, "CSW19", board.CrosswordGameLayout, "english",
		CrossScoreOnly, "")
	is.NoErr(err)
	jsonFile, err := os.Open("./testdata/history1.json")
	is.NoErr(err)
	defer jsonFile.Close()

	bytes, err := io.ReadAll(jsonFile)
	is.NoErr(err)
	gameHistory := &pb.GameHistory{}
	err = json.Unmarshal(bytes, gameHistory)
	is.NoErr(err)

	g, err := NewFromHistory(gameHistory, rules, len(gameHistory.Events))
	is.NoErr(err)
	is.Equal(g.ToCGP(false), "15/15/15/15/15/15/7DORMINE1/5IBEX6/15/15/15/15/15/15/15 EEHKNOQ/?DEMOOW 26/75 0 lex CSW19;")
}

// The variant and the board go in the CGP when they aren't the classic
// game's: without them the bot Lambda read a WordSmog game's CGP as a
// classic game's.
func TestToCGPVariantAndBoard(t *testing.T) {
	is := is.New(t)
	for _, c := range []struct {
		lexicon, layout, dist string
		variant               Variant
		want                  string
	}{
		{"NWL23", board.CrosswordGameLayout, "english", VarClassic, "lex NWL23; ld english;"},
		{"NWL23", board.CrosswordGameLayout, "english", VarWordSmog, "lex NWL23; ld english; var wordsmog;"},
		{"CSW24", board.SuperCrosswordGameLayout, "english_super", VarClassicSuper, "lex CSW24; ld english_super; var classic_super; bdn SuperCrosswordGame;"},
	} {
		rules, err := NewBasicGameRules(DefaultConfig, c.lexicon, c.layout, c.dist, CrossScoreOnly, c.variant)
		is.NoErr(err)
		g, err := NewGame(rules, []*pb.PlayerInfo{{Nickname: "a"}, {Nickname: "b"}})
		is.NoErr(err)
		g.StartGame()
		_, opcodes, _ := strings.Cut(g.ToCGP(false), " lex ")
		is.Equal("lex "+opcodes, c.want)
	}
}

func TestToCGPWithOppRack(t *testing.T) {
	is := is.New(t)

	rules, err := NewBasicGameRules(
		DefaultConfig, "CSW19", board.CrosswordGameLayout, "english",
		CrossScoreOnly, "")
	is.NoErr(err)
	jsonFile, err := os.Open("../puzzles/testdata/phony_tiles_history.json")
	is.NoErr(err)
	defer jsonFile.Close()

	bytes, err := io.ReadAll(jsonFile)
	is.NoErr(err)
	gameHistory := &pb.GameHistory{}
	err = json.Unmarshal(bytes, gameHistory)
	is.NoErr(err)

	g, err := NewFromHistory(gameHistory, rules, 31)
	is.NoErr(err)
	is.Equal(g.ToCGP(true), "15/15/12L2/12O1V/12U1O/1L10I1T/KI2G1Q2B2ERE/E2FOGIE1R3AD/MUNI3WEANING1/B2A3E1PO2AH/1VINE2R2R3A/1I1C3S1OM3U/1THEN9L/1AAS10E/2J11R AEERSTT/DY 127/334 1 lex CSW19; ld english; lm phony.L8.Y(I)D 0;")
	// try a phony with a blank.
	jsonFile, err = os.Open("../gcgio/testdata/josh2.json")
	is.NoErr(err)
	defer jsonFile.Close()

	bytes, err = io.ReadAll(jsonFile)
	is.NoErr(err)
	gameHistory = &pb.GameHistory{}
	err = json.Unmarshal(bytes, gameHistory)
	is.NoErr(err)
	gameHistory.ChallengeRule = pb.ChallengeRule_DOUBLE
	g, err = NewFromHistory(gameHistory, rules, 23)
	is.NoErr(err)
	// opp has blank in rack
	is.Equal(g.ToCGP(true), "15/9J5/5F3UT4/1SQUARER1TAD3/5I3EMO3/5ZEK2EW3/6MITT1N3/7DOWLY3/5OX1POI4/3ALBUGoS5/3HAO1U7/2CIG2L7/2O2HALON5/1DIETARY7/EINA11 CENNRRT/?DEENOP 316/224 1 lex CSW19; lm phony.B2.DE(S)PONEd 0;")

}

// The bot's CGP says what the bot saw of the opponent's rack: a phony's
// tiles, less those played since, until an exchange hides them; and the
// opponent's last move (lm), an exchange by its count.
func TestToCGPForBotKnownTilesAndLastMove(t *testing.T) {
	is := is.New(t)
	rules, err := NewBasicGameRules(DefaultConfig, "NWL20", board.CrosswordGameLayout, "english", CrossScoreAndSet, "")
	is.NoErr(err)
	players := []*pb.PlayerInfo{{Nickname: "bot", RealName: "bot"}, {Nickname: "opp", RealName: "opp"}}
	g, err := NewGame(rules, players)
	is.NoErr(err)
	g.StartGame()
	g.SetPlayerOnTurn(0)
	g.SetChallengeRule(pb.ChallengeRule_DOUBLE)
	// A challenge takes the phony back.
	g.SetBackupMode(InteractiveGameplayMode)
	g.SetStateStackLength(1)
	alph := g.Alphabet()
	setRack := func(player int, rack string) {
		t.Helper()
		is.NoErr(g.SetRackFor(player, tilemapping.RackFromString(rack, alph)))
		// As a game's record would have them (a challenge restores them).
		g.history.LastKnownRacks[0] = g.RackLettersFor(0)
		g.history.LastKnownRacks[1] = g.RackLettersFor(1)
	}
	play := func(player int, rack, coords, word string) {
		t.Helper()
		setRack(player, rack)
		m, err := g.CreateAndScorePlacementMove(coords, word, rack, false)
		is.NoErr(err)
		is.NoErr(g.PlayMove(m, true, 0))
	}
	pass := func() {
		t.Helper()
		is.NoErr(g.PlayMove(move.NewPassMove(g.RackFor(g.PlayerOnTurn()).TilesOn(), alph), true, 0))
	}
	// The part of the CGP after the board: racks, scores, zeros, opcodes.
	tail := func() string {
		f := strings.SplitN(g.ToCGP(true), " ", 2)
		return f[1]
	}

	play(0, "AEINRST", "8D", "STAINER")
	// The opponent plays ZUIQ, a phony, through the I; the bot challenges it
	// off and knows they hold Q, U and Z.
	play(1, "DEQRSUZ", "G6", "ZU.Q")
	legal, err := g.ChallengeEvent(0, 0)
	is.NoErr(err)
	is.True(!legal)
	ours := g.RackFor(0).String()
	is.Equal(tail(), ours+"/QUZ 66/0 1 lex NWL20; ld english; lm phony.G6.ZU(I)Q 0;")

	// The bot passes; the opponent plays TUN with a T and the U: they still
	// hold the Q and the Z.
	pass()
	play(1, "DEQRTUZ", "H6", "TU.")
	ours = g.RackFor(0).String()
	is.Equal(tail(), ours+"/QZ 66/3 0 lex NWL20; ld english; lm H6.TU(N) 3;")

	// Another phony shows a Z and an E: they hold Q, E and Z (one Z, the
	// most either phony showed).
	pass()
	play(1, "DEEQRSZ", "9J", "ZE")
	legal, err = g.ChallengeEvent(0, 0)
	is.NoErr(err)
	is.True(!legal)
	ours = g.RackFor(0).String()
	is.Equal(tail(), ours+"/EQZ 66/3 2 lex NWL20; ld english; lm phony.9J.ZE 0;")

	// An exchange, whose tiles the bot doesn't see, forgets them.
	pass()
	setRack(1, "DEEQRSZ")
	ex, err := tilemapping.ToMachineLetters("EQZ", alph)
	is.NoErr(err)
	leave, err := tilemapping.ToMachineLetters("DERS", alph)
	is.NoErr(err)
	is.NoErr(g.PlayMove(move.NewExchangeMove(ex, leave, alph), true, 0))
	ours = g.RackFor(0).String()
	is.Equal(tail(), ours+"/ 66/3 4 lex NWL20; ld english; lm ex.3 0;")
}

// A play the bot challenged and lost, under the five-point rule: the bot is
// still on turn, and lm is the play with its own score, not the bonus.
func TestToCGPForBotAfterChallengeBonus(t *testing.T) {
	is := is.New(t)
	rules, err := NewBasicGameRules(DefaultConfig, "NWL20", board.CrosswordGameLayout, "english", CrossScoreAndSet, "")
	is.NoErr(err)
	players := []*pb.PlayerInfo{{Nickname: "opp", RealName: "opp"}, {Nickname: "bot", RealName: "bot"}}
	g, err := NewGame(rules, players)
	is.NoErr(err)
	g.StartGame()
	g.SetPlayerOnTurn(0)
	g.SetChallengeRule(pb.ChallengeRule_FIVE_POINT)
	g.SetBackupMode(InteractiveGameplayMode)
	g.SetStateStackLength(1)
	alph := g.Alphabet()
	is.NoErr(g.SetRackFor(0, tilemapping.RackFromString("AEINRST", alph)))
	g.history.LastKnownRacks[0] = g.RackLettersFor(0)
	g.history.LastKnownRacks[1] = g.RackLettersFor(1)
	m, err := g.CreateAndScorePlacementMove("8D", "STAINER", "AEINRST", false)
	is.NoErr(err)
	is.NoErr(g.PlayMove(m, true, 0))
	legal, err := g.ChallengeEvent(0, 0)
	is.NoErr(err)
	is.True(legal)
	is.Equal(g.PlayerOnTurn(), 1)
	is.Equal(g.history.Events[len(g.history.Events)-1].Type, pb.GameEvent_CHALLENGE_BONUS)
	f := strings.SplitN(g.ToCGP(true), " ", 2)
	is.Equal(f[1], g.RackFor(1).String()+"/ 0/71 0 lex NWL20; ld english; lm 8D.STAINER 66;")
}

// The earlier read's position: right after the opponent's play before
// their last, passing over their phonies taken back.
func TestEarlierReadCGP(t *testing.T) {
	is := is.New(t)
	rules, err := NewBasicGameRules(DefaultConfig, "NWL20", board.CrosswordGameLayout, "english", CrossScoreOnly, "")
	is.NoErr(err)
	bytes, err := os.ReadFile("../gcgio/testdata/doug_v_emely.json")
	is.NoErr(err)
	h := &pb.GameHistory{}
	is.NoErr(json.Unmarshal(bytes, h))
	// TIL.. came off the board on a challenge.
	h.ChallengeRule = pb.ChallengeRule_DOUBLE
	at := func(turn int) *Game {
		g, err := NewFromHistory(proto.Clone(h).(*pb.GameHistory), rules, turn)
		is.NoErr(err)
		return g
	}
	// Events: 0 WINDY, 1 GALE, 2 JAVELIN, 3 VOX, 4 DONATES, 5 TIL.. and
	// 6 its tiles returned, 7 EAU, 8 Z...
	cases := []struct{ turn, earlier int }{
		{2, -1}, // after GALE, emely's first play: none
		{4, 2},  // after VOX: GALE's
		{7, 4},  // after the phony: VOX's (the read is held over)
		{9, 4},  // after Z..: VOX's, past the phony
	}
	for _, c := range cases {
		got, err := at(c.turn).EarlierReadCGP()
		is.NoErr(err)
		if c.earlier < 0 {
			is.Equal(got, "")
			continue
		}
		is.Equal(got, at(c.earlier).ToCGP(true))
	}
	is.True(strings.Contains(must(at(9).EarlierReadCGP()), " lm F2.VOX 39;"))
}

func must(s string, err error) string {
	if err != nil {
		panic(err)
	}
	return s
}
