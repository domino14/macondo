//go:build !js

package main

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// botTestService is a game service and the computer's.
func botTestService(t *testing.T) (*GameService, *BotService) {
	t.Helper()
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	t.Cleanup(engine.close)
	s := &GameService{cfg: cfg, engine: engine}
	return s, newBotService(s)
}

// humanMove makes the best move by equity at the end of the game, for the
// computer's opponent: the moves the app's searches would give, which the
// game refuses them while it's on.
func humanMove(t *testing.T, s *GameService, turn int) (*GameView, error) {
	t.Helper()
	g, err := s.game.At(turn)
	if err != nil {
		return nil, err
	}
	ms, _, err := s.moves(g, 1, nil)
	if err != nil {
		return nil, err
	}
	switch m := ms[0]; m.Kind {
	case "play":
		return s.Play(turn, "", m.Coords, m.Word)
	case "exchange":
		return s.Exchange(turn, "", m.Exchanged)
	}
	return s.Pass(turn, "")
}

// A game against the computer plays to its end, the computer moving on its
// turns, and each rack holding until its player moves.
func TestBotPlaysAGame(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	v, err := b.Join(BotPlayer{Seat: 1, Seconds: 1})
	is.NoErr(err)
	is.True(b.State().Active)
	is.Equal(b.State().Seat, 1)
	is.Equal(v.Mode, "play")
	is.Equal(*v.Viewer, 0)
	is.Equal(len(v.Limits.Searches), 0)

	for i := 0; i < 80 && v.Positions[len(v.Positions)-1].Playing; i++ {
		turn := len(v.Turns)
		pos := v.Positions[turn]
		// The tiles drawn are the player's at once, not tentative (faded).
		is.Equal(pos.Drawn+pos.HeldDrawn, "")
		if pos.OnTurn == 1 {
			// While the computer thinks, the player's rack shows, not
			// the computer's.
			g, err := s.game.At(turn)
			is.NoErr(err)
			mine := g.RackLettersFor(0)
			is.Equal(pos.Rack, "")
			is.Equal(pos.Held, mine)
			// The player can't move for it.
			_, err = s.Pass(turn, "")
			is.Equal(err, errNotYourTurn)
			for _, tn := range v.Turns {
				if tn.Player == 1 && tn.Kind != "end" {
					is.Equal(tn.Rack, "")
				}
			}
			v, err = b.Move(turn)
			is.NoErr(err)
			is.True(len(v.Turns) > turn) // going out, the end's rack points too
			is.Equal(v.Turns[turn].Player, 1)
			if v.Positions[turn+1].Playing {
				// The rack the player saw is the one they now move from.
				is.Equal(v.Positions[turn+1].Rack, mine)
			}
			// The engine was given no more of the player's rack than the
			// computer knows: none of it.
			f := strings.Fields(g.ToCGP(true))
			is.True(strings.HasSuffix(f[1], "/"))
			continue
		}
		// No searches, of any position, while the game is on.
		_, err = s.Moves(turn, 1, true)
		is.Equal(err, errNoLooks)
		if pos.Waiting {
			v, err = s.Pass(turn, "")
		} else {
			v, err = humanMove(t, s, turn)
		}
		is.NoErr(err)
	}
	is.True(!v.Positions[len(v.Positions)-1].Playing)
	// Over, the game is an ordinary one again, with the computer's racks.
	is.True(!b.State().Active)
	is.Equal(v.Mode, "")
	is.True(v.Limits == nil)
	is.True(v.Turns[1].Rack != "")
	_, err = b.Move(len(v.Turns))
	is.Equal(err, errNotBotGame)
	_, err = s.Moves(len(v.Turns)-1, 1, true)
	is.NoErr(err)
}

// The computer challenges a phony played against it off the board.
func TestBotChallengesPhony(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "double"})
	is.NoErr(err)
	v, err := b.Join(BotPlayer{Seat: 1, Seconds: 1})
	is.NoErr(err)
	// The rack as it's dealt, played as it comes: a phony.
	word := strings.ReplaceAll(v.Positions[0].Rack, "?", "e")
	_, err = s.Play(0, "", "8H", word)
	is.NoErr(err)
	words, err := s.ChallengeWords(1)
	is.NoErr(err)
	is.True(!words[0].Valid)
	v, err = b.Move(1)
	is.NoErr(err)
	h := s.game.History()
	is.Equal(len(v.Turns), 2)
	is.Equal(h.Events[1].Type, pb.GameEvent_PHONY_TILES_RETURNED)
	// Then it plays.
	is.Equal(v.Positions[2].OnTurn, 1)
	v, err = b.Move(2)
	is.NoErr(err)
	is.Equal(len(v.Turns), 3)
	is.Equal(v.Turns[2].Player, 1)
}

// The tiles exchanged in a game against the computer aren't drawn back, and
// the record has both racks as the game dealt them, until the computer
// leaves it.
func TestBotExchange(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	is.NoErr(s.game.SetRack(0, 0, "AEJKQXZ"))
	_, err = b.Join(BotPlayer{Seat: 1, Level: levelHasty})
	is.NoErr(err)
	theirs := s.game.RecordedRack(0, 1)
	v, err := s.Exchange(0, "", "JKQXZ")
	is.NoErr(err)
	mine := s.game.RecordedRack(1, 0)
	is.Equal(len(mine), 7)
	is.True(!strings.ContainsAny(mine, "JKQXZ"))
	is.Equal(s.game.RecordedRack(1, 1), theirs)
	is.Equal(v.Positions[1].Held, mine)
	v, err = b.Move(1)
	is.NoErr(err)
	is.Equal(v.Positions[2].Rack, mine)
	is.Equal(len(s.game.RecordedRack(2, 1)), 7)
	// Joined again, as another player, the draws are still kept.
	_, err = b.Join(BotPlayer{Seat: 1, Level: levelHasty, Hints: true})
	is.NoErr(err)
	_, err = s.Exchange(2, "", mine[:5])
	is.NoErr(err)
	mine = s.game.RecordedRack(3, 0)
	is.Equal(len(mine), 7)
	_, err = b.Move(3)
	is.NoErr(err)
	b.Leave()
	_, err = s.Exchange(4, "", mine)
	is.NoErr(err)
	is.Equal(s.game.RecordedRack(5, 0), "")
}

// Stopped, the computer makes no move.
func TestBotStop(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	_, err = b.Join(BotPlayer{Seat: 1, Seconds: 30})
	is.NoErr(err)
	// A position past the opening, which the engine thinks about.
	_, err = humanMove(t, s, 0)
	is.NoErr(err)
	done := make(chan error, 1)
	go func() {
		_, err := b.Move(1)
		done <- err
	}()
	deadline := time.Now().Add(10 * time.Second)
	for !b.State().Thinking && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	is.True(b.State().Thinking)
	b.Stop()
	select {
	case err := <-done:
		is.Equal(err, errBotStopped)
	case <-time.After(30 * time.Second):
		t.Fatal("the computer didn't stop")
	}
	is.Equal(s.game.Turns(), 1)
}

// Another game opened while the computer thinks: its move isn't made in
// it, and it stops.
func TestBotReplacedWhileThinking(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	opts := NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"}
	_, err := s.New(opts)
	is.NoErr(err)
	_, err = b.Join(BotPlayer{Seat: 1, Seconds: 30})
	is.NoErr(err)
	_, err = humanMove(t, s, 0)
	is.NoErr(err)
	done := make(chan error, 1)
	go func() {
		_, err := b.Move(1)
		done <- err
	}()
	deadline := time.Now().Add(10 * time.Second)
	for !b.State().Thinking && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	_, err = s.New(opts)
	is.NoErr(err)
	select {
	case err := <-done:
		is.True(err != nil)
	case <-time.After(30 * time.Second):
		t.Fatal("the computer didn't stop")
	}
	is.True(!b.State().Active)
	is.Equal(s.game.Turns(), 0)
}

// A game Expect asked for is the computer's from its first view: going
// first, its rack never shows. CancelStart takes it back.
func TestBotExpect(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	opts := NewGameOptions{Players: []string{"Macondo", "Me"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"}

	is.NoErr(b.Expect(BotPlayer{Seat: 0, Seconds: 1}))
	b.CancelStart()
	v, err := s.New(opts)
	is.NoErr(err)
	is.True(!b.State().Active)
	is.True(v.Positions[0].Rack != "")

	is.NoErr(b.Expect(BotPlayer{Seat: 0, Seconds: 1}))
	v, err = s.New(opts)
	is.NoErr(err)
	is.True(b.State().Active)
	g, err := s.game.At(0)
	is.NoErr(err)
	is.Equal(v.Positions[0].Rack, "")
	is.Equal(v.Positions[0].Held, g.RackLettersFor(1)) // the player's
	unseen := 0
	for _, n := range v.Positions[0].Unseen {
		unseen += n
	}
	is.Equal(unseen, 93) // all but the player's seven
	v, err = b.Move(0)
	is.NoErr(err)
	is.Equal(v.Turns[0].Player, 0)
	is.Equal(v.Turns[0].Rack, "")
}

// The levels: those of common words only where the language has a list,
// and each plays a game through.
func TestBotLevels(t *testing.T) {
	is := is.New(t)
	d := DefaultSettings().Play
	is.Equal(d.Level, levelBest)
	is.Equal(d.Seconds, botDefaultSeconds)
	s, b := botTestService(t)
	has := func(levels []BotLevel, v string) bool {
		for _, l := range levels {
			if l.Value == v {
				return true
			}
		}
		return false
	}
	en := b.Levels("CSW24")
	is.True(has(en, levelBest))
	is.True(has(en, levelHasty))
	is.True(has(en, "LEVEL0_PROBABILISTIC"))
	is.True(has(en, "LEVEL0_COMMON_WORD_BOT"))
	fr := b.Levels("FRA24")
	is.True(has(fr, "LEVEL0_PROBABILISTIC"))
	is.True(!has(fr, "LEVEL0_COMMON_WORD_BOT"))
	is.True(b.Expect(BotPlayer{Seat: 0, Level: "NO_SUCH_BOT"}) != nil)

	for _, level := range []string{levelHasty, "LEVEL0_PROBABILISTIC", "LEVEL2_COMMON_WORD_BOT"} {
		t.Run(level, func(t *testing.T) {
			is := is.New(t)
			_, err := s.New(NewGameOptions{Players: []string{"Macondo", "Bot"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"})
			is.NoErr(err)
			v, err := b.Join(BotPlayer{Seat: 0, Level: level})
			is.NoErr(err)
			is.Equal(b.State().Level, level)
			// The computer plays its moves; the other side passes, so the
			// game ends after six scoreless turns or the computer going out.
			for i := 0; i < 400 && v.Positions[len(v.Positions)-1].Playing; i++ {
				turn := len(v.Turns)
				if v.Positions[turn].OnTurn == 0 {
					v, err = b.Move(turn)
				} else {
					v, err = s.Pass(turn, "")
				}
				is.NoErr(err)
			}
			is.True(!v.Positions[len(v.Positions)-1].Playing)
			scored := false
			for _, tn := range v.Turns {
				scored = scored || tn.Player == 0 && tn.Score > 0
			}
			is.True(scored) // (a first move may be an exchange)
		})
	}
}

// While the game is on, the computer's opponent can only make their moves,
// at its end, from the rack they were dealt; nor look at it but as they
// see it.
func TestBotGuardsEdits(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "double"})
	is.NoErr(err)
	v, err := b.Join(BotPlayer{Seat: 1, Level: levelHasty})
	is.NoErr(err)
	_, err = s.SetRack(0, 0, "EEEEEEE")
	is.Equal(err, errOwnRack)
	_, err = s.Pass(0, "EEEEEEE")
	is.Equal(err, errOwnRack)
	_, err = s.SetChallengeRule("void")
	is.Equal(err, errPlayOnly)
	_, err = s.SetViewer(1)
	is.True(err != nil)
	_, err = s.SetViewer(-1)
	is.True(err != nil)
	_, err = s.GCG()
	is.Equal(err, errNoLooks)
	_, err = s.CGP(0)
	is.Equal(err, errNoLooks)
	v, err = s.Pass(0, "")
	is.NoErr(err)
	v, err = s.SetNote(0, "my move") // notes are free
	is.NoErr(err)
	v, err = b.Move(1)
	is.NoErr(err)
	// No taking a move back.
	_, err = s.Exchange(0, "", "A")
	is.Equal(err, errPlayOnly)
	is.Equal(len(s.game.History().Events), 2)
	// Its own moves stand; the game goes on.
	v, err = s.Pass(2, "")
	is.NoErr(err)
	is.Equal(len(v.Turns), 3)
	// Not playing it, anything goes.
	b.Leave()
	is.True(!b.State().Active)
	v, err = s.SetViewer(-1)
	is.NoErr(err)
	is.Equal(v.Mode, "")
	is.True(v.Turns[1].Rack != "")
}

// With hints, the computer's opponent can generate moves and sim on their
// turn at the game's end, nowhere else; a move made after one is marked,
// and keeps its mark.
func TestBotHints(t *testing.T) {
	is := is.New(t)
	s, b := botTestService(t)
	_, err := s.New(NewGameOptions{Players: []string{"Me", "Macondo"}, Lexicon: "CSW24", Variant: "classic", Challenge: "void"})
	is.NoErr(err)
	v, err := b.Join(BotPlayer{Seat: 1, Level: levelHasty, Hints: true})
	is.NoErr(err)
	is.True(b.State().Hints)
	is.Equal(v.Limits.Searches, []string{"moves", "sim"})
	is.Equal(*v.Limits.At, 0)

	// A move without a hint isn't marked.
	v, err = humanMove(t, s, 0)
	is.NoErr(err)
	is.Equal(v.Turns[0].Note, "")
	is.Equal(*v.Limits.At, -1) // the computer's turn
	_, err = s.Moves(1, 5, true)
	is.Equal(err, errHintsHere)
	v, err = b.Move(1)
	is.NoErr(err)

	// The moves of their turn, then a move: marked.
	list, err := s.Moves(2, 5, true)
	is.NoErr(err)
	is.True(len(list.Moves) > 0)
	_, err = s.Moves(0, 5, true) // an earlier turn
	is.Equal(err, errHintsHere)
	_, err = s.Infer(2, InferSettings{})
	is.Equal(err, errNoLooks)
	m := list.Moves[0]
	switch m.Kind {
	case "play":
		v, err = s.Play(2, "", m.Coords, m.Word)
	case "exchange":
		v, err = s.Exchange(2, "", m.Exchanged)
	default:
		v, err = s.Pass(2, "")
	}
	is.NoErr(err)
	is.Equal(v.Turns[2].Note, hintMark)
	// Written over, the mark comes back.
	v, err = s.SetNote(2, "I needed that")
	is.NoErr(err)
	is.Equal(v.Turns[2].Note, "I needed that\n"+hintMark)
}
