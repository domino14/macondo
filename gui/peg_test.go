package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"
	"go.yaml.in/yaml/v3"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// A pre-endgame with one tile in the bag: updates as it goes, then each
// play's results, its orderings and how it does by the tile it draws; the
// user's plays always solved; an eventuality explained.
func TestPeg(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan PegUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onPeg: func(u PegUpdate) { updates <- u }}
	_, err := s.Load("15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ 356/378 0 lex NWL20;")
	is.NoErr(err)
	_, err = s.Peg(0, pegWith(func(st *PegSettings) { st.OnlyPinned = true }), nil)
	is.True(err != nil) // no plays of the user's

	_, err = s.Peg(0, pegWith(func(st *PegSettings) { st.Plies, st.Threads, st.OnlyPinned = 2, 4, true }), []string{"13L.ONYX", "13J.EXONS"})
	is.NoErr(err)
	_, err = s.Moves(0, 10, false)
	is.True(err != nil) // the engine is solving
	var last PegUpdate
	prelim := false
	for last = range updates {
		if !last.Running {
			break
		}
		if last.Prelim && !last.Same {
			// Depth 1's plays, while depth 2 is solved.
			prelim = true
			is.Equal(len(last.Plays), 2)
			is.Equal(last.Depth, 1)
		}
	}
	is.True(prelim)
	is.True(!last.Prelim)
	is.Equal(last.Error, "")
	is.Equal(last.Status, "done")
	is.Equal(last.InBag, 1)
	is.Equal(last.Orderings, 8)
	is.Equal(len(last.Plays), 2)
	best := last.Plays[0]
	is.Equal(best.Move.Siu, "13L.ONYX")
	is.Equal(best.Move.Move, "13L ONYX")
	is.True(best.Pinned)
	is.Equal(best.Points, 7.5)
	is.Equal(best.Wins+best.Draws+best.Losses, 8.0)
	n := 0
	for _, o := range best.Outcomes {
		is.Equal(len(o.Ours), 1) // ONYX places one tile: it draws the bag's
		is.Equal(o.Then, "")
		n += o.Count
	}
	is.Equal(n, 8)
	is.True(len(best.Tiles) > 0)
	for _, tl := range best.Tiles {
		if tl.Tile == "Y" {
			is.Equal(tl.Draws, 1.0)
		}
	}

	// The draw that doesn't win: explained.
	var y string
	for _, o := range best.Outcomes {
		if o.Result != "win" {
			y = o.Draw
		}
	}
	is.Equal(y, "Y")
	x, err := s.PegEventuality("13L.ONYX", y)
	is.NoErr(err)
	is.Equal(x.Play.Move.Siu, "13L.ONYX")
	is.Equal(x.Result, "draw")
	is.Equal(x.Rack, "ENOSTXY")
	is.True(strings.Contains(x.Drawn, "Y"))
	// ONYX empties the bag: no reply to find, but the endgame that
	// follows, the opponent's move first; a draw ends level.
	is.True(x.Reply == nil)
	is.Equal(x.BagAfter, "")
	is.True(x.Endgame != nil)
	is.True(len(x.Endgame.Steps) > 0)
	is.Equal(x.Endgame.Steps[0].Player, 1)
	is.Equal(x.EndgameFirst, 1)
	is.Equal(x.EndSpread, 0)
	// The final score, the line played out: level.
	is.Equal(len(x.Final), 2)
	is.Equal(x.Final[0]-x.Final[1], x.EndSpread)
	is.True(x.Final[0] > 0)
	t.Logf("ONYX drawing the Y: %s; the endgame: %s ... ends %+d", x.Result, x.Endgame.Steps[0].Move.Move, x.EndSpread)
	_, err = s.PegEventuality("13L.ONYX", "YY")
	is.True(err != nil) // not an ordering of one tile

	// Every play, at depth 1, with one of the user's that leaves too many
	// tiles in the bag: there all the same.
	_, err = s.Peg(0, pegWith(func(st *PegSettings) { st.Plies, st.Threads, st.MaxTilesLeft = 1, 4, 0 }), []string{"13J.EXONS"})
	is.NoErr(err)
	for last = range updates {
		if !last.Running {
			break
		}
	}
	is.Equal(last.Error, "")
	is.True(len(last.Plays) > 10)
	pinned := 0
	for _, p := range last.Plays {
		if p.Pinned {
			pinned++
			is.Equal(p.Move.Siu, "13J.EXONS")
		}
	}
	is.Equal(pinned, 1)
}

// A play's orderings that differ only in the order it draws its tiles are
// one ([AB]C and [BA]C): they all go to its rack.
func TestPegOutcomes(t *testing.T) {
	is := is.New(t)
	ps := &pegSearch{}
	ps.addPlay(strings.Fields("info peg move 8D.QI points 2 win 2 draw 0 loss 1"))
	ps.plays[0].Move = GenMove{Kind: "play", Word: "QI", Siu: "8D.QI"}
	for _, l := range []string{
		"info outcome move 8D.QI bag ABC outcome win count 1",
		"info outcome move 8D.QI bag BAC outcome win count 1",
		"info outcome move 8D.QI bag ACB outcome loss count 1",
	} {
		ps.addOutcome(strings.Fields(l))
	}
	ps.finish()
	p := ps.plays[0]
	is.Equal(len(p.Outcomes), 2)
	is.Equal(p.Outcomes[0], PegOutcome{Ours: "AB", Then: "C", Result: "win", Win: 1, Count: 2, Draw: "ABC"})
	is.Equal(p.Outcomes[1], PegOutcome{Ours: "AC", Then: "B", Result: "loss", Loss: 1, Count: 1, Draw: "ACB"})
	is.Equal(p.Tiles, []PegTile{{Tile: "A", Wins: 2, Losses: 1}, {Tile: "B", Wins: 2}, {Tile: "C", Losses: 1}})
}

// A play that leaves a tile in the bag: its orderings say what it draws
// and what's left, and an eventuality finds the opponent's reply that
// decides it.
func TestPegReply(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan PegUpdate, 1000)
	s := &GameService{cfg: cfg, engine: engine, onPeg: func(u PegUpdate) { updates <- u }}
	_, err := s.Load("1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;")
	if err != nil {
		t.Skipf("no CSW19 data: %v", err)
	}
	_, err = s.Peg(0, pegWith(func(st *PegSettings) { st.Plies, st.Threads, st.OnlyPinned = 1, 2, true }), []string{"6F.(A)X(E)"})
	is.NoErr(err)
	var last PegUpdate
	for last = range updates {
		if !last.Running {
			break
		}
	}
	is.Equal(last.Error, "")
	is.Equal(last.InBag, 2)
	is.Equal(len(last.Plays), 1)
	p := last.Plays[0]
	ie := false
	for _, o := range p.Outcomes {
		is.Equal(len(o.Ours), 1) // (A)X(E) places the X: it draws one
		is.Equal(len(o.Then), 1)
		if o.Ours == "I" && o.Then == "E" {
			ie = true
			is.Equal(o.Result, "loss")
			is.Equal(o.Count, 2) // one of two unseen E's
		}
	}
	is.True(ie)
	x, err := s.PegEventuality("6F.(A)X(E)", "IE")
	is.NoErr(err)
	is.Equal(x.Result, "loss")
	is.Equal(x.Drawn, "AEFGIST")
	is.Equal(x.BagAfter, "E")
	is.True(x.Reply != nil)
	is.Equal(x.Reply.Player, 1)
	is.Equal(x.Reply.Move.Move, "L2 TOREROS")
	is.Equal(x.Tried, 1)
	// TOREROS draws the E, emptying the bag: the endgame that follows, our
	// move first, ends in the loss, and its final score.
	is.True(x.Endgame != nil)
	is.Equal(x.EndgameFirst, 0)
	is.Equal(x.Endgame.Steps[0].Player, 0)
	is.True(x.EndSpread < 0)
	is.Equal(len(x.Final), 2)
	is.Equal(x.Final[0]-x.Final[1], x.EndSpread)
	t.Logf("(A)X(E) drawing the I, TOREROS the E: the endgame %s ... final %d-%d", x.Endgame.Steps[0].Move.Move, x.Final[0], x.Final[1])
}

// An order of the bag explained for the one play pinned, with no
// pre-endgame solved first: what the explanation after a solve says.
func TestPegExplainOne(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine, onPeg: func(PegUpdate) {}}
	_, err := s.Load("1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;")
	if err != nil {
		t.Skipf("no CSW19 data: %v", err)
	}
	st := pegWith(func(st *PegSettings) { st.Plies, st.Threads, st.OnlyPinned, st.Eventuality = 1, 2, true, "ie" })
	x, err := s.PegExplainOne(0, st, []string{"6F.(A)X(E)"})
	is.NoErr(err)
	is.Equal(x.Draw, "IE")
	is.Equal(x.Play.Move.Siu, "6F.(A)X(E)")
	is.Equal(x.Result, "loss")
	is.Equal(x.Drawn, "AEFGIST")
	is.True(x.Reply != nil)
	is.Equal(x.Reply.Move.Move, "L2 TOREROS")
	is.Equal(x.Tried, 1)
	is.True(x.Endgame != nil)

	// One play, and only it.
	_, err = s.PegExplainOne(0, pegWith(func(st *PegSettings) { st.Plies, st.Eventuality = 1, "IE" }), []string{"6F.(A)X(E)"})
	is.True(err != nil)
	_, err = s.PegExplainOne(0, st, nil)
	is.True(err != nil)
	_, err = s.PegExplainOne(0, pegWith(func(st *PegSettings) { st.Plies, st.OnlyPinned, st.Eventuality = 1, true, "IEE" }), []string{"6F.(A)X(E)"})
	is.True(err != nil)
}

// An order whose line has a later turn of ours (the manual's P(AH), the bag
// GRL): our play draws the G, the reply that beats us the R, and our best
// play then, ANONYm, the L. The explanation goes on to the endgame after
// it, and the final score, its progress told as it goes.
func TestPegExplainLater(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	var progress []PegOrderProgress
	s := &GameService{cfg: cfg, engine: engine, onPeg: func(PegUpdate) {}, onPegOrder: func(p PegOrderProgress) { progress = append(progress, p) }}
	_, err := s.Load("BEDEL10/R1R9U2/O1IT1Q5OM2/W1BIDI4YUM2/N2XI5AT3/E3G4T1R3/S1VOILE2OKA3/T3T1DISPACED1/9AWE1O1/9Z1s1FA/14R/13GO/13AH/3JUVIE4UTA/INRO3FLENCHES ?ANNOPY/AEGILNS 344/368 0 lex CSW21;")
	if err != nil {
		t.Skipf("no CSW21 data: %v", err)
	}
	st := pegWith(func(st *PegSettings) { st.Plies, st.OnlyPinned, st.Eventuality = 4, true, "GRL" })
	x, err := s.PegExplainOne(0, st, []string{"13M.P(AH)"})
	is.NoErr(err)
	is.Equal(x.Result, "loss")
	is.Equal(x.Drawn, "?AGNNOY")
	is.True(x.Reply != nil)
	is.Equal(x.Reply.Move.Move, "10J (Z)A(s)")
	is.Equal(x.BagThen, "L")
	is.Equal(len(x.Later), 1)
	l := x.Later[0]
	is.Equal(l.Best.Move.Move, "1H ANONYm")
	is.Equal(l.Verdict, "loss")
	is.True(l.Reply == nil) // ANONYm draws the L: the bag is empty
	// The endgame after it, Jim to move, and the final score: a loss.
	is.True(x.Endgame != nil)
	is.Equal(x.EndgameFirst, 1)
	is.Equal(x.Endgame.Steps[0].Player, 1)
	is.True(x.EndSpread < 0)
	is.Equal(len(x.Final), 2)
	is.Equal(x.Final[0]-x.Final[1], x.EndSpread)
	t.Logf("P(AH) with GRL: ANONYm, then the endgame %s ... final %d-%d", x.Endgame.Steps[0].Move.Move, x.Final[0], x.Final[1])
	// Each report is of this order; the endgame's start is told whatever
	// came before it, and once begun it's the endgame to the end.
	is.True(len(progress) > 0)
	for i, p := range progress {
		is.Equal(p.Draw, "GRL")
		is.Equal(p.Plies, 4)
		is.True(i == 0 || !progress[i-1].Endgame || p.Endgame)
	}
	is.True(progress[len(progress)-1].Endgame)
}

// The practical way: an order that hangs on which of the opponent's three
// equally good plays is made, each of them shown on its board, and the
// endgame after one.
func TestPegPractical(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	cfg := config.DefaultConfig()
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine, onPeg: func(PegUpdate) {}}
	_, err := s.Load("1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;")
	if err != nil {
		t.Skipf("no CSW19 data: %v", err)
	}
	st := pegWith(func(st *PegSettings) {
		st.Model, st.Plies, st.Threads, st.OnlyPinned, st.SkipDeepPass, st.Eventuality = "practical", 1, 2, true, true, "OS"
	})
	x, err := s.PegExplainOne(0, st, []string{"14C.S(I)"})
	is.NoErr(err)
	is.True(x.Practical)
	is.Equal(x.Result, "mixed")
	is.Equal(x.Win, 0.3333)
	is.Equal(x.Drawn, "AEFGOTX")
	is.True(x.Reply == nil)
	is.Equal(len(x.Turns), 1)
	turn := x.Turns[0]
	is.Equal(turn.Player, 1)
	is.Equal(turn.Rack, "EEIORRT")
	is.Equal(turn.Tied, 3)
	is.Equal(turn.Points, 1.0)
	is.Equal(turn.Total, 8.0)
	is.Equal(len(turn.Choices), 3)
	is.Equal(turn.Choices[0].Step.Move.Move, "15A TRO(K)E")
	is.Equal(turn.Choices[2].Step.Move.Move, "7L O(NO)")
	for i, c := range turn.Choices {
		is.True(c.Ends)
		end, err := s.PegEndgame(0, i)
		is.NoErr(err)
		is.Equal(len(end.Final), 2)
		is.Equal(end.Final[0] > end.Final[1], c.Win == 1) // the endgame is the one it solved
	}
	_, err = s.PegEndgame(1, 0)
	is.True(err != nil)

	// Solved whole, and exported: every order, and how each plays out.
	st.Eventuality = ""
	_, err = s.Peg(0, st, []string{"14C.S(I)"})
	is.NoErr(err)
	<-s.peg.done
	u := s.PegState()
	is.Equal(u.Model, "practical")
	is.Equal(u.Plays[0].Points, 21.333)
	path := filepath.Join(t.TempDir(), "peg.json")
	is.NoErr(s.exportPeg(s.peg, "14C.S(I)", path))
	b, err := os.ReadFile(path)
	is.NoErr(err)
	var out siuengine.PegExport
	is.NoErr(json.Unmarshal(b, &out))
	is.Equal(out.Model, "practical")
	is.Equal(out.Orderings, 72)
	points := 0.0
	for _, o := range out.Plays[0].Orders {
		points += float64(o.Count) * (o.Win + o.Draw/2)
		is.True(o.How != nil)
		is.Equal(o.How.Turns[0].Player, "opponent")
	}
	is.True(points > 21.33 && points < 21.34)
	g, _, err := s.at(lookPosition, 0)
	is.NoErr(err)
	_, args, err := pegLine(g, st)
	is.NoErr(err)
	is.True(strings.Contains(args, " model practical") && !strings.Contains(args, " nested"))
	_, _, err = pegLine(g, PegSettings{Model: "hopeful", Plies: 1})
	is.True(err != nil)
}

// While a search runs, each depth's plays (`info pegplay`) are shown once
// the depth's line ends them, marked preliminary; at the end, the result.
func TestPegPrelim(t *testing.T) {
	is := is.New(t)
	ps := &pegSearch{u: PegUpdate{Running: true}}
	_, ok := ps.read("info pegplay depth 1 move 8D.QI points 2 win 2 draw 0 loss 1")
	is.True(!ok) // not shown until the depth's line
	ps.read("info pegplay depth 1 move 8D.ZA cut 1")
	is.Equal(len(ps.update().Plays), 0)
	u, ok := ps.read("info peg depth 1 endgames 10 time 5 best 8D.QI points 2")
	is.True(ok)
	is.True(u.Prelim)
	is.Equal(len(u.Plays), 2)
	is.Equal(u.Plays[0].Move.Siu, "8D.QI")
	is.Equal(u.Plays[0].Points, 2.0)
	is.True(u.Plays[1].Cut)
	// A progress report leaves them out: they're those sent.
	u, ok = ps.read("info progress time 1000 nodes 5 nps 5 endgames 12")
	is.True(ok)
	is.True(u.Same)
	is.True(u.Prelim)
	is.Equal(len(u.Plays), 0)
	is.Equal(u.Endgames, 12)
	is.Equal(u.Total, 0) // not shared out yet
	// How far through its depth: the jobs done of all, and what they are.
	u, _ = ps.read("info progress time 2000 nodes 9 nps 4 endgames 20 searching 2 stage solve done 3 total 8 unit orderings depth 1 points 2 best 8D.QI")
	is.Equal([]any{u.Searching, u.Stage, u.Done, u.Total, u.Unit}, []any{2, "solve", 3, 8, "orderings"})
	// The next depth's plays replace them once its line comes.
	ps.read("info pegplay depth 2 move 8D.QI points 3 win 3 draw 0 loss 0")
	u, _ = ps.read("info peg depth 2 endgames 20 time 9 best 8D.QI points 3")
	is.True(!u.Same)
	is.Equal(len(u.Plays), 1)
	is.Equal(u.Plays[0].Points, 3.0)
	// Done: the final plays, not preliminary.
	ps.read("info peg move 8D.QI points 3 win 3 draw 0 loss 0")
	ps.u.Running = false
	u = ps.update()
	is.True(!u.Prelim)
	is.Equal(len(u.Plays), 1)
}

// The early cutoff is on by default, and saved as early-cutoff.
func TestPegCutoffDefault(t *testing.T) {
	is := is.New(t)
	is.True(DefaultSettings().Peg.Cutoff)
	st := *DefaultSettings().Peg
	is.NoErr(yaml.Unmarshal([]byte("plies: 3\nearly-cutoff: false\n"), &st))
	is.True(!st.Cutoff)
	b, err := yaml.Marshal(*DefaultSettings().Peg)
	is.NoErr(err)
	is.True(strings.Contains(string(b), "early-cutoff: true"))
}

// The user's plays in a pre-endgame: the move played there, unless left
// out, and the pinned ones.
func TestYourPegPlaysSkipPlayed(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	g, sess, err := s.at(lookPosition, 0)
	is.NoErr(err)
	plays, err := yourPegPlays(g, sess, 0, nil, false)
	is.NoErr(err)
	is.Equal(len(plays), 1) // the move played
	plays, err = yourPegPlays(g, sess, 0, nil, true)
	is.NoErr(err)
	is.Equal(len(plays), 0)
}

// The pre-endgame's and the endgame's go lines ask for iterative deepening
// (id) unless it is off, and the pre-endgame's for its endgames'
// (endgameid) only when on.
func TestNoIDArgs(t *testing.T) {
	is := is.New(t)
	s := &GameService{cfg: config.DefaultConfig()}
	if _, err := s.Load("../gcgio/testdata/doug_v_emely.gcg"); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	g, _, err := s.at(lookPosition, 0)
	is.NoErr(err)
	// The engine deepens nothing unless asked: the app asks for the
	// pre-endgame's and the endgame's deepening unless NoID, and the
	// endgames inside a pre-endgame only with EndgameID.
	has := func(args, w string) bool { return strings.Contains(args+" ", " "+w+" ") }
	_, args, err := pegLine(g, *DefaultSettings().Peg)
	is.NoErr(err)
	is.True(has(args, "id"))
	is.True(!has(args, "endgameid"))
	_, args, err = pegLine(g, pegWith(func(st *PegSettings) { st.NoID, st.EndgameID = true, true }))
	is.NoErr(err)
	is.True(!has(args, "id"))
	is.True(has(args, "endgameid"))

	args, err = endgameArgs(*DefaultSettings().Endgame)
	is.NoErr(err)
	is.True(has(args, "id"))
	args, err = endgameArgs(egWith(func(st *EndgameSettings) { st.NoID = true }))
	is.NoErr(err)
	is.True(!has(args, "id"))
}
