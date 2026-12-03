package main

import (
	"bufio"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/siuengine"
)

// testEngine is an engine session for the feature vectors: the engine at
// MACONDO_ZIG_ENGINE, else zigcore's build; the test skips without one.
func testEngine(t *testing.T) *siuengine.Engine {
	t.Helper()
	path := os.Getenv("MACONDO_ZIG_ENGINE")
	if path == "" {
		path, _ = filepath.Abs(filepath.Join("..", "..", "zigcore", "zig-out", "bin", "macondo-zig"))
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no engine (%s): build zigcore or set MACONDO_ZIG_ENGINE", path)
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigZigEngine, path)
	e, err := startFeatureEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { e.Close() })
	return e
}

// assemble replays a logged game's rows and returns every training vector
// it emits, by turn (feature vectors from the engine, or from Macondo's
// game.BuildMLVector when e is nil), and whether the replay was transposed.
func assemble(t *testing.T, rows []string, e *siuengine.Engine) (map[int]outputVector, bool) {
	t.Helper()
	hdr := "playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore\n"
	var turns []Turn
	sc := NewTurnScanner(strings.NewReader(hdr + strings.Join(rows, "\n") + "\n"))
	for sc.Scan() {
		turns = append(turns, sc.Turn())
	}
	ga := NewGameAssembler(NPlies)
	ga.engine = e
	vecs := map[int]outputVector{}
	for _, tn := range turns {
		for _, v := range ga.FeedTurn(tn) {
			vecs[v.turn] = v
		}
	}
	// An unfinished game never releases: flush it as a game end does and
	// take its pending vectors.
	if gw := ga.games[turns[0].GameID]; gw != nil {
		ga.flushRemainder(gw)
		for _, v := range gw.pending {
			vecs[v.turn] = v
		}
	}
	return vecs, shouldTranspose(turns[0].GameID)
}

// The engine's feature vectors (mlvec, on the position before each move)
// are the ones Macondo's game.BuildMLVector builds after it, for every
// position of the logged games, transposed or not.
func TestEngineVectorsMatchGo(t *testing.T) {
	e := testEngine(t)
	exchange := []string{"p1,exchgame,1,AAEIOUV,(exch AAEIOU),0,0,6,V,-20.000,86,0", "p2,exchgame,2,DEHLORW, 8D WORLD,26,26,5,EH,30.000,81,0"}
	transposed := map[bool]int{}
	for name, rows := range map[string][]string{
		"sample game":  sampleGameTurns,
		"endgame game": endgameGameTurns,
		"exchange":     exchange,
	} {
		// The game again under other IDs: the producer transposes half of
		// all games, by ID.
		for _, suffix := range []string{"", "x", "y"} {
			renamed := make([]string, len(rows))
			for i, r := range rows {
				f := strings.SplitN(r, ",", 3)
				renamed[i] = f[0] + "," + f[1] + suffix + "," + f[2]
			}
			want, tr := assemble(t, renamed, nil)
			got, _ := assemble(t, renamed, e)
			transposed[tr] += len(want)
			if len(got) != len(want) || len(want) == 0 {
				t.Fatalf("%s%s: %d engine vectors, %d Go", name, suffix, len(got), len(want))
			}
			for turn, w := range want {
				g, ok := got[turn]
				if !ok {
					t.Fatalf("%s%s turn %d: no engine vector", name, suffix, turn)
				}
				for j := range *w.features {
					if (*g.features)[j] != (*w.features)[j] {
						t.Fatalf("%s%s turn %d (transposed %v): %s engine %v, Go %v",
							name, suffix, turn, tr, featureName(j), (*g.features)[j], (*w.features)[j])
					}
				}
			}
		}
	}
	if transposed[true] == 0 || transposed[false] == 0 {
		t.Fatalf("positions transposed or not: %v; both are needed", transposed)
	}
	t.Logf("positions compared, by transposed: %v", transposed)
}

// TestEngineVectorsMatchGoOnLog is TestEngineVectorsMatchGo on the first
// MACONDO_MLPRODUCER_GAMES (default 200) games of the autoplay turn log
// MACONDO_MLPRODUCER_LOG (skipped without one), from a run on one thread
// without pairs, so that each game's rows come together under its own ID.
func TestEngineVectorsMatchGoOnLog(t *testing.T) {
	path := os.Getenv("MACONDO_MLPRODUCER_LOG")
	if path == "" {
		t.Skip("no turn log; set MACONDO_MLPRODUCER_LOG")
	}
	games := 200
	if n, err := strconv.Atoi(os.Getenv("MACONDO_MLPRODUCER_GAMES")); err == nil && n > 0 {
		games = n
	}
	e := testEngine(t)
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	byGame := map[string][]string{}
	var order []string
	for sc.Scan() {
		row := sc.Text()
		if strings.HasPrefix(row, "playerID") {
			continue
		}
		f := strings.SplitN(row, ",", 3)
		if len(f) < 3 {
			continue
		}
		// One game at a time (a one-thread run without pairs).
		id := f[1]
		if _, ok := byGame[id]; !ok {
			if len(order) == games {
				break
			}
			order = append(order, id)
		}
		byGame[id] = append(byGame[id], f[0]+","+id+","+f[2])
	}
	compared := map[bool]int{}
	for _, id := range order {
		rows := byGame[id]
		want, tr := assemble(t, rows, nil)
		got, _ := assemble(t, rows, e)
		if len(got) != len(want) {
			t.Fatalf("game %s: %d engine vectors, %d Go", id, len(got), len(want))
		}
		for turn, w := range want {
			g := got[turn]
			for j := range *w.features {
				if (*g.features)[j] != (*w.features)[j] {
					t.Fatalf("game %s turn %d (transposed %v): %s engine %v, Go %v",
						id, turn, tr, featureName(j), (*g.features)[j], (*w.features)[j])
				}
			}
		}
		compared[tr] += len(want)
	}
	t.Logf("%d games, positions compared by transposed: %v", len(order), compared)
}
