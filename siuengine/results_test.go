package siuengine

import (
	"reflect"
	"testing"
)

func TestParseSimPlay(t *testing.T) {
	// A play whose rollouts reached searched endgames: the endgame counts,
	// the rollout time, the rollouts at each ply and those that reached it
	// along an endgame search's line.
	p, ok := ParseSimPlay("info sim move 15H.VER(G)E score 30 leave EIT wp 26.3 wpse 1.1 eq 8.6 eqse 0.4 iters 1090 endgames 1012 endgamewp 25.9 rollouttime 812.5 ply1score 38.2 ply1sd 21 ply1bingo 3.5 ply1iters 1090 ply2score 12 ply2sd 9.5 ply2bingo 0 ply2iters 1080 ply2searched 1002")
	if !ok {
		t.Fatal("not read")
	}
	want := SimPlay{
		Move: "15H.VER(G)E", WinPct: 26.3, WinPctSE: 1.1, Equity: 8.6, EquitySE: 0.4, Iters: 1090,
		EndgameRollouts: 1012, EndgameWinPct: 25.9, RolloutMs: 812.5,
		Plies: []SimPly{{Score: 38.2, Stdev: 21, BingoPct: 3.5, Iters: 1090}, {Score: 12, Stdev: 9.5, BingoPct: 0, Iters: 1080, Searched: 1002}},
	}
	if !reflect.DeepEqual(p, want) {
		t.Errorf("got %+v, want %+v", p, want)
	}
	// Without them (an engine before them, or no endgames searched).
	p, _ = ParseSimPlay("info sim move 8D.RETAINS score 76 leave - wp 61.2 wpse 0.9 eq 74.1 eqse 1.1 iters 400 pruned 1 ply1score 30 ply1sd 10 ply1bingo 12")
	if p.EndgameRollouts != 0 || p.RolloutMs != 0 || !p.Pruned || p.Exact || len(p.Plies) != 1 || p.Plies[0].Iters != 0 {
		t.Errorf("got %+v", p)
	}
	// A play scored by every endgame it can lead to.
	p, _ = ParseSimPlay("info sim move 1H.(T)INGLERS score 80 leave - wp 32.4 wpse 0 eq 67.0 eqse 0 iters 10018 endgames 10018 endgamewp 32.4 exact 1 exactendgames 988 exactlost 640 exacttied 3 exactlostpct 67.1 exacttiedpct 0.4 ply1score 26.3")
	if !p.Exact || p.WinPct != 32.4 || p.Iters != 10018 || len(p.Plies) != 1 || p.ExactEndgames != 988 || p.ExactLost != 640 || p.ExactTied != 3 || p.ExactLostPct != 67.1 || p.ExactTiedPct != 0.4 {
		t.Errorf("got %+v", p)
	}
}

func TestFinalSimStatus(t *testing.T) {
	lines := []string{
		"info sim status stop iters 10",
		"info sim move 8D.RETAINS score 76 leave - wp 61.2 wpse 0.9 eq 74.1 eqse 1.1 iters 400",
		"info sim status threshold iters 5120 rollouts 10944 time 8851 threads 16 nodes 812000 rolloutms 6200",
		"info sim move 8D.RETAINS score 76 leave - wp 61.4 wpse 0.4 eq 74.3 eqse 0.5 iters 3300",
		"bestmove 8D.RETAINS",
	}
	st, ok := FinalSimStatus(lines)
	want := SimStatus{Reason: "threshold", Iters: 5120, Rollouts: 10944, TimeMs: 8851, Threads: 16, Nodes: 812000, RolloutMs: 6200}
	if !ok || st != want {
		t.Errorf("got %+v %v, want %+v", st, ok, want)
	}
	if _, ok := FinalSimStatus(lines[1:2]); ok {
		t.Error("read a status from no status line")
	}
}

// A pre-endgame's status: how it ended, the depth it finished, and its
// model (pessimistic unless the line says).
func TestFinalPegStatus(t *testing.T) {
	lines := []string{
		"info peg depth 1 endgames 120 time 40 best 8D.RETAINS points 6",
		"info peg move 8D.RETAINS points 6 win 6 draw 0 loss 2",
		"info peg status movetime depth 1 endgames 512 time 2001 orderings 8",
		"bestmove 8D.RETAINS",
	}
	st, ok := FinalPegStatus(lines)
	want := PegStatus{Status: "movetime", Depth: 1, Endgames: 512, TimeMs: 2001, Orderings: 8, Model: "pessimistic"}
	if !ok || st != want {
		t.Errorf("got %+v %v, want %+v", st, ok, want)
	}
	st, ok = FinalPegStatus([]string{"info peg status done depth 3 endgames 9 time 5 orderings 2 model practical"})
	if !ok || st.Model != "practical" || st.Depth != 3 || st.Status != "done" {
		t.Errorf("got %+v %v", st, ok)
	}
	if _, ok := FinalPegStatus(lines[:2]); ok {
		t.Error("read a status from no status line")
	}
}

// The practical model's results: fractions of orderings, and the chances of
// one that hangs on a tie.
func TestPegPractical(t *testing.T) {
	plays := PegPlays([]string{"info peg move 14C.S(I) points 21.333 win 21 draw 0.667 loss 50.333"})
	if want := []PegPlay{{Move: "14C.S(I)", Points: 21.333, Wins: 21, Draws: 0.667, Losses: 50.333}}; !reflect.DeepEqual(plays, want) {
		t.Errorf("got %+v, want %+v", plays, want)
	}
	if n := plays[0].Orderings(); n != 72 {
		t.Errorf("%d orderings, want 72", n)
	}
	got := PegOutcomes([]string{
		"info outcome move 14C.S(I) bag OT outcome mixed count 2 win 0.6667 draw 0.3333 loss 0",
		"info outcome move 14C.S(I) bag EE outcome win count 2",
	})
	want := []PegOutcome{{Bag: "OT", Outcome: "mixed", Count: 2, Win: 0.6667, Draw: 0.3333}, {Bag: "EE", Outcome: "win", Count: 2, Win: 1}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %+v, want %+v", got, want)
	}
}

// A running pre-endgame's preliminary results: the last depth finished
// (its pegplay lines, ended by its depth line), not a depth still going.
func TestPegPrelim(t *testing.T) {
	lines := []string{
		"info progress time 1000 nodes 5 nps 5 endgames 3",
		"info pegplay depth 1 move 10I.X(I) points 30 win 30 draw 0 loss 6",
		"info pegplay depth 1 move 9B.FA points 28.5 win 28 draw 1 loss 7",
		"info peg depth 1 endgames 72 time 900 best 10I.X(I) points 30",
		"info pegplay depth 2 move 10I.X(I) points 29 win 29 draw 0 loss 7",
		"info pegplay depth 2 move 9B.FA cut 1",
		"info peg depth 2 endgames 144 time 1800 best 10I.X(I) points 29",
		// Depth 3 under way: not finished, not shown.
		"info pegplay depth 3 move 10I.X(I) points 27 win 27 draw 0 loss 9",
	}
	d, plays := PegPrelim(lines)
	if d != 2 {
		t.Fatalf("depth %d, want 2", d)
	}
	want := []PegPlay{{Move: "10I.X(I)", Points: 29, Wins: 29, Losses: 7}, {Move: "9B.FA", Cut: true}}
	if !reflect.DeepEqual(plays, want) {
		t.Errorf("got %+v, want %+v", plays, want)
	}
	if d, plays := PegPrelim(lines[:3]); d != 0 || plays != nil {
		t.Errorf("before a depth ends: depth %d, plays %v", d, plays)
	}
}

func TestWordMaps(t *testing.T) {
	// The last line about each lexicon's word map is kept; other lines
	// aren't.
	e := &Engine{}
	for _, l := range []string{
		"info string wordmap NWL23 not made: it needs more than the 628 MB of free memory it may use; played on the word graph",
		"info string wordmap CSW24 made from the word graph, 170 MB, in 1500 ms",
		"info string wordmap NWL23 made from the word graph, 122 MB, in 1147 ms",
		"info string provenance engine=MacondoZig/v1.0.4 lexicon=NWL23",
		"info string wordmap",
	} {
		e.noteWordMap(l)
	}
	want := map[string]string{
		"NWL23": "made from the word graph, 122 MB, in 1147 ms",
		"CSW24": "made from the word graph, 170 MB, in 1500 ms",
	}
	if got := e.WordMaps(); !reflect.DeepEqual(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}
