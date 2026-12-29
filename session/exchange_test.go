package session

import (
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/matryer/is"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

func newExchangeGame(t *testing.T, rule pb.ChallengeRule) *Session {
	t.Helper()
	s, err := New(config.DefaultConfig(), NewGame{Lexicon: "NWL23", ChallengeRule: rule})
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	return s
}

// The tiles a player exchanges go back in the bag after they draw: neither
// player's rack holds one until its player draws again.
func TestExchangedTilesArentDrawnBack(t *testing.T) {
	is := is.New(t)
	for i := range 100 { // each game's draws are its own
		s := newExchangeGame(t, pb.ChallengeRule_VOID)
		exchanger := i % 2
		if exchanger == 1 {
			is.NoErr(s.Pass(0, ""))
		}
		turn := s.Turns()
		is.NoErr(s.SetRack(turn, exchanger, "AEJKQXZ"))
		is.NoErr(s.Exchange(turn, "", "JKQXZ"))
		// Still so after the other passes.
		for range 2 {
			g, err := s.At(s.Turns())
			is.NoErr(err)
			for p := range 2 {
				is.Equal(int(g.RackFor(p).NumTiles()), 7)
				is.True(!strings.ContainsAny(g.RackLettersFor(p), "JKQXZ"))
			}
			is.NoErr(s.Pass(s.Turns(), ""))
		}
	}
}

// A phony challenged off drew nothing: its player still can't hold the
// tiles exchanged before it.
func TestExchangeThenPhonyTakenBack(t *testing.T) {
	is := is.New(t)
	for range 100 {
		s := newExchangeGame(t, pb.ChallengeRule_DOUBLE)
		is.NoErr(s.SetRack(0, 0, "AEJKQXZ"))
		is.NoErr(s.Exchange(0, "", "JKQXZ"))
		is.NoErr(s.Play(1, "", "8F", "VVU"))
		is.NoErr(s.Challenge(2, []string{"VVU"}, false))
		g, err := s.At(s.Turns())
		is.NoErr(err)
		for p := range 2 {
			is.True(!strings.ContainsAny(g.RackLettersFor(p), "JKQXZ"))
		}
	}
}

func TestBackInBag(t *testing.T) {
	is := is.New(t)
	s := newExchangeGame(t, pb.ChallengeRule_DOUBLE)
	alph := s.Rules().LetterDistribution().TileMapping()
	exch := func(p uint32, rack, tiles string) *pb.GameEvent {
		return &pb.GameEvent{PlayerIndex: p, Type: pb.GameEvent_EXCHANGE, Rack: rack, Exchanged: tiles}
	}
	play := func(p uint32, rack, played string) *pb.GameEvent {
		return &pb.GameEvent{PlayerIndex: p, Type: pb.GameEvent_TILE_PLACEMENT_MOVE, Rack: rack, PlayedTiles: played}
	}
	ev := func(p uint32, typ pb.GameEvent_Type) *pb.GameEvent {
		return &pb.GameEvent{PlayerIndex: p, Type: typ}
	}
	taken, pass := pb.GameEvent_PHONY_TILES_RETURNED, pb.GameEvent_PASS
	for _, tc := range []struct {
		name     string
		evts     []*pb.GameEvent
		offBoard int
		known    [2]string
		want     [2]string
	}{
		{"none", []*pb.GameEvent{play(0, "", "CAT")}, 80, [2]string{}, [2]string{"", ""}},
		{"exchange", []*pb.GameEvent{exch(0, "", "QE?")}, 80, [2]string{}, [2]string{"QE?", "QE?"}},
		{"the other drew since", []*pb.GameEvent{exch(0, "", "Q"), play(1, "", "CAT")}, 80, [2]string{}, [2]string{"Q", ""}},
		{"both drew since", []*pb.GameEvent{exch(0, "", "Q"), play(1, "", "CAT"), play(0, "", "DOG")}, 80, [2]string{}, [2]string{"", ""}},
		{"a pass draws nothing", []*pb.GameEvent{exch(0, "", "Q"), ev(1, pass), ev(0, pass)}, 80, [2]string{}, [2]string{"Q", "Q"}},
		{"nor a phony taken back", []*pb.GameEvent{exch(0, "", "Q"), play(1, "", "CAT"), ev(1, taken)}, 80, [2]string{}, [2]string{"Q", "Q"}},
		{"nor a play with the bag empty", []*pb.GameEvent{exch(0, "", "Q"), play(1, "", "CAT"), play(0, "", "DOG")}, 11, [2]string{}, [2]string{"Q", ""}},
		{"both exchange a letter", []*pb.GameEvent{exch(0, "", "UU"), exch(1, "", "UU")}, 80, [2]string{}, [2]string{"UUUU", "UU"}},
		{"exchanged, drawn and exchanged again", []*pb.GameEvent{exch(0, "", "Q"), exch(1, "", "V"), ev(0, pass), exch(1, "", "Q")}, 80, [2]string{}, [2]string{"QV", "Q"}},
		{"the other played one drawn since", []*pb.GameEvent{exch(0, "", "QEE"), play(1, "", "CAT"), ev(0, pass), play(1, "", "TE.a")}, 80, [2]string{}, [2]string{"QE", ""}},
		{"but not one held before", []*pb.GameEvent{exch(0, "", "QEE"), play(1, "", "TE")}, 80, [2]string{}, [2]string{"QEE", ""}},
		{"nor one kept from before", []*pb.GameEvent{exch(0, "", "UUU"), play(1, "AEINRTU", "RETAIN")}, 80, [2]string{"", "U"}, [2]string{"UUU", ""}},
		{"nor kept, then played", []*pb.GameEvent{exch(0, "", "UUU"), play(1, "AEINRTU", "RETAIN"), ev(0, pass), play(1, "", "UT")}, 80, [2]string{}, [2]string{"UUU", ""}},
		{"one more than was kept is known", []*pb.GameEvent{exch(0, "", "UUU"), play(1, "AEINRTU", "RETAIN")}, 80, [2]string{"", "UU"}, [2]string{"UU", ""}},
		{"a number of tiles", []*pb.GameEvent{exch(0, "", "5")}, 80, [2]string{}, [2]string{"", ""}},
	} {
		drew := draws(tc.evts, tc.offBoard, alph, 7)
		for p := range 2 {
			want, err := tilemapping.ToRackLetters(tc.want[p], alph)
			is.NoErr(err)
			theirs, err := tilemapping.ToRackLetters(tc.known[1-p], alph)
			is.NoErr(err)
			if got := backInBag(tc.evts, drew, p, theirs, alph); !maps.Equal(got, tallyOf(want)) {
				t.Errorf("%s: player %d: got %v, want %v", tc.name, p, got, tallyOf(want))
			}
		}
	}
}

// The exchanged tiles are never drawn: with too few others, it fails.
func TestDrawFrom(t *testing.T) {
	is := is.New(t)
	type mls = []tilemapping.MachineLetter
	back := tally{1: 1, 2: 1, 3: 1, 4: 1, 5: 1}
	drawn, left, ok := drawFrom(mls{1, 10, 2, 11, 1, 3, 12, 4, 13, 5, 14, 15}, 5, back)
	is.True(ok)
	is.Equal(drawn, mls{1, 10, 11, 12, 13}) // one of the two 1s wasn't exchanged
	is.Equal(left, mls{2, 1, 3, 4, 5, 14, 15})
	_, _, ok = drawFrom(mls{1, 10, 2}, 2, back)
	is.True(!ok)
	drawn, left, ok = drawFrom(mls{1, 10}, 2, nil)
	is.True(ok)
	is.Equal(drawn, mls{1, 10})
	is.Equal(len(left), 0)
}

// No exchange with fewer than 7 tiles in the bag: one made is refused, and
// a record with one of more tiles than the bag holds is an error to open.
func TestExchangeNeedsTheBag(t *testing.T) {
	is := is.New(t)
	open := func(gcg string) (*Session, error) {
		path := filepath.Join(t.TempDir(), "late.gcg")
		is.NoErr(os.WriteFile(path, []byte(gcg), 0o600))
		return Load(config.DefaultConfig(), path)
	}
	s, err := open(dealtGCG)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	g, err := s.At(15)
	is.NoErr(err)
	is.Equal(g.Bag().TilesRemaining(), 1)
	err = s.Exchange(15, "AAHLU", "AAHLU")
	is.True(err != nil && strings.Contains(err.Error(), "fewer than 7 tiles"))
	is.Equal(len(s.Lines()), 1)

	// Nor where only the tiles exchanged are known: the rest of the rack
	// isn't in the bag.
	for _, tiles := range []string{"A", "AA"} {
		err := s.Exchange(15, "", tiles)
		is.True(err != nil && strings.Contains(err.Error(), "fewer than 7 tiles"))
	}

	lines := strings.Split(dealtGCG, "\n")
	for _, exch := range []string{"AAHLU -AAHLU", "AAHLU -5", "AAHLU -AA", "AA -AA", "AA -2"} {
		_, err := open(strings.Join(lines[:len(lines)-2], "\n") + "\n>Player_2: " + exch + " +0 326\n")
		is.True(err != nil && strings.Contains(err.Error(), "more tiles than the bag holds (1)"))
	}
}

// A rack that would leave too few tiles for the player who exchanged isn't
// set, and the game stays as it was.
func TestRackLeavesTooFewAfterExchange(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "late.gcg")
	is.NoErr(os.WriteFile(path, []byte(dealtGCG), 0o600))
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	g, err := s.At(14)
	is.NoErr(err)
	p := g.PlayerOnTurn()
	alph := g.Alphabet()
	exchanged := g.RackFor(p).TilesOn()
	is.NoErr(s.Exchange(14, g.RackLettersFor(p), g.RackLettersFor(p)))
	is.NoErr(s.Play(15, "AAHLU", "15K", "HALAU"))

	// 17 are unseen: the 7 exchanged and 10 others. The other player can't
	// hold 7 of the others, leaving 3 for the player who exchanged.
	g, err = s.At(16)
	is.NoErr(err)
	unseen := append(g.Bag().Peek(), g.RackFor(0).TilesOn()...)
	unseen = append(unseen, g.RackFor(1).TilesOn()...)
	is.Equal(len(unseen), 17)
	others, err := tilemapping.Leave(unseen, exchanged, false)
	is.NoErr(err)
	before := clone(s.History())
	err = s.SetRack(16, 1-p, tilemapping.MachineWord(others[:7]).UserVisible(alph))
	is.True(err != nil && strings.Contains(err.Error(), "without those exchanged"))
	is.True(proto.Equal(s.History(), before))
	bad := tilemapping.MachineWord(others[:7]).UserVisible(alph)
	restore := func() *Session {
		saved, err := s.Snapshot()
		is.NoErr(err)
		r, err := Restore(config.DefaultConfig(), saved)
		is.NoErr(err)
		is.Equal(len(r.Lines()), len(s.Lines()))
		is.NoErr(r.replays(r.History()))
		is.Equal(commonMoves(r.History().Events, s.History().Events), s.Turns())
		return r
	}
	// A game an earlier version saved with such a rack opens as it was.
	is.True(proto.Equal(restore().History(), before)) // one that fits is as it was
	s.lines.cur.history.LastKnownRacks[1-p] = bad
	is.Equal(restore().RecordedRack(16, 1-p), bad)
	s.lines.cur.history = clone(before)

	// Set before the end, it can't be set even by cutting the line there,
	// and the app isn't told that it would cut.
	is.NoErr(s.Pass(16, ""))
	is.NoErr(s.Pass(17, ""))
	passed := clone(s.History())
	for _, set := range []func() error{
		func() error { cuts, err := s.RackCuts(17, 1-p, bad); is.True(!cuts); return err },
		func() error { return s.SetRack(17, 1-p, bad) },
	} {
		err := set()
		is.True(err != nil && strings.Contains(err.Error(), "without those exchanged"))
		is.True(proto.Equal(s.History(), passed))
	}
	s.lines.cur.history.Events[17].Rack = bad
	s.lines.cur.history.LastKnownRacks[1-p] = bad
	is.Equal(restore().History().Events[17].Rack, bad)
	// So does an imported record, and it's shown at each turn.
	imported, err := FromHistory(config.DefaultConfig(), clone(s.History()))
	is.NoErr(err)
	is.True(proto.Equal(imported.History(), s.History()))
	for turn := range imported.Turns() + 1 {
		g, err := imported.At(turn)
		is.NoErr(err)
		is.Equal(int(g.RackFor(0).NumTiles()+g.RackFor(1).NumTiles()), 14)
	}
	s.lines.cur.history = before
	// They can hold the exchanged ones, having drawn since.
	is.NoErr(s.SetRack(16, 1-p, tilemapping.MachineWord(exchanged).UserVisible(alph)))
	_, err = s.At(16)
	is.NoErr(err)
}

// Late in a game, with few more tiles in the bag than an exchange takes,
// the player's new tiles all come from those that weren't theirs.
func TestLateExchange(t *testing.T) {
	is := is.New(t)
	path := filepath.Join(t.TempDir(), "dealt.gcg")
	is.NoErr(os.WriteFile(path, []byte(dealtGCG), 0o600))
	s, err := Load(config.DefaultConfig(), path)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	turn, bag := -1, 0
	for i := range s.Turns() {
		g, err := s.At(i)
		is.NoErr(err)
		if n := g.Bag().TilesRemaining(); n >= 7 {
			turn, bag = i, n
		}
	}
	is.True(turn >= 0)
	t.Logf("turn %d, %d in the bag", turn, bag)
	g, err := s.At(turn)
	is.NoErr(err)
	p := g.PlayerOnTurn()
	rack := g.RackFor(p).TilesOn()
	others := append(g.Bag().Peek(), g.RackFor(1-p).TilesOn()...)
	is.NoErr(s.Exchange(turn, g.RackLettersFor(p), tilemapping.MachineWord(rack).UserVisible(g.Alphabet())))
	g, err = s.At(turn + 1)
	is.NoErr(err)
	is.Equal(g.Bag().TilesRemaining(), bag)
	both := append(g.RackFor(0).TilesOn(), g.RackFor(1).TilesOn()...)
	is.Equal(len(both), 14)
	_, err = tilemapping.Leave(others, both, false)
	is.NoErr(err) // both racks, together, from the tiles not exchanged
}

// A game being played keeps the racks the game draws: each move leaves both
// whole in the record, the other player's as it was, and an exchange's new
// tiles are none of those exchanged.
func TestKeepDraws(t *testing.T) {
	is := is.New(t)
	for range 100 {
		s := newExchangeGame(t, pb.ChallengeRule_DOUBLE)
		is.NoErr(s.SetRack(0, 0, "AEJKQXZ"))
		is.NoErr(s.SetRack(0, 1, "EFGNUVV"))
		s.KeepDraws(true)
		racks := func() [2]string {
			g, err := s.At(s.Turns())
			is.NoErr(err)
			r := [2]string{s.RecordedRack(s.Turns(), 0), s.RecordedRack(s.Turns(), 1)}
			for p := range r {
				is.Equal(sorted(g.RackLettersFor(p)), sorted(r[p])) // nothing filled in
				is.Equal(int(g.RackFor(p).NumTiles()), 7)
			}
			return r
		}
		is.NoErr(s.Exchange(0, "", "JKQXZ"))
		one := racks()
		is.True(!strings.ContainsAny(one[0], "JKQXZ"))
		is.Equal(sorted(one[1]), "EFGNUVV")

		// A phony taken back: both hold what they held.
		is.NoErr(s.Play(1, "", "8F", "VVU"))
		two := racks()
		is.Equal(two[0], one[0])
		is.NoErr(s.Challenge(2, []string{"VVU"}, false))
		three := racks()
		is.Equal(three[0], one[0])
		is.Equal(sorted(three[1]), "EFGNUVV")

		is.NoErr(s.Pass(3, ""))
		is.Equal(racks(), three)
		is.NoErr(s.Exchange(4, "", "VVU"))
		four := racks()
		is.Equal(four[0], one[0])

		// No longer kept: only what's left is known.
		s.KeepDraws(false)
		is.NoErr(s.Exchange(5, "", four[0]))
		is.Equal(s.RecordedRack(6, 0), "")
		is.Equal(s.RecordedRack(6, 1), four[1])
	}
}
