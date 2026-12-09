package volunteer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/lexicon"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/worker"
)

// enginePath is the Zig engine to test: MACONDO_ZIG_ENGINE, or the one
// zigcore/ builds; it skips without one.
func enginePath(t *testing.T) string {
	t.Helper()
	p := os.Getenv("MACONDO_ZIG_ENGINE")
	if p == "" {
		p, _ = filepath.Abs("../zigcore/zig-out/bin/macondo-zig")
	}
	if _, err := os.Stat(p); err != nil {
		t.Skip("no Zig engine built (zig build in zigcore/, or MACONDO_ZIG_ENGINE)")
	}
	return p
}

// A game's first four turns, as Woogles serves a game's GCG.
const fourTurns = `#lexicon NWL20
#player1 doug doug
#player2 emely emely
>doug: DINNVWY 8D WINDY +32 32
>emely: ADEEGIL 7C GALE +16 16
>doug: AEJNOSV E3 JAVE..N +34 66
>emely: DEILOVX F2 VOX +39 55
`

// queue is a fake Woogles analysis queue with one job (the game gcg), and
// what was asked of it.
type queue struct {
	mu        sync.Mutex
	gcg       string
	claimed   bool
	submitted map[string]any
	failed    string
	calls     []string
}

func (q *queue) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	q.mu.Lock()
	defer q.mu.Unlock()
	body, _ := io.ReadAll(r.Body)
	name := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
	q.calls = append(q.calls, name)
	switch name {
	case "ClaimJob":
		if q.claimed {
			fmt.Fprint(w, `{"no_jobs": true}`)
			return
		}
		q.claimed = true
		fmt.Fprint(w, `{"job_id": "job1", "game_id": "game1", "config": {"sim_plays_early_mid": 3, "sim_plies_early_mid": 1, "sim_stop_early_mid": 90}}`)
	case "GetGCG":
		json.NewEncoder(w).Encode(map[string]string{"gcg": q.gcg})
	case "SubmitResult":
		json.Unmarshal(body, &q.submitted)
		fmt.Fprint(w, `{"accepted": true}`)
	case "FailJob":
		var f struct{ ErrorMessage string }
		json.Unmarshal(body, &f)
		q.failed = f.ErrorMessage
		fmt.Fprint(w, `{}`)
	case "Heartbeat":
		fmt.Fprint(w, `{}`)
	default:
		http.NotFound(w, r)
	}
}

func setup(t *testing.T, gcg string) (*Volunteer, *queue) {
	t.Helper()
	path := enginePath(t)
	cfg := config.DefaultConfig()
	q := &queue{gcg: gcg}
	srv := httptest.NewServer(q)
	t.Cleanup(srv.Close)
	e, err := siuengine.Start(path, siuengine.Options{DataPath: cfg.GetString(config.ConfigDataPath), Threads: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { e.Close() })
	return &Volunteer{
		Config:  cfg,
		Client:  worker.NewWooglesClient(srv.URL, "key", cfg, "v0.15.0"),
		Version: "v0.15.0",
		Threads: 1,
		Engine:  func() (*siuengine.Engine, error) { return e, nil },
	}, q
}

// A game is claimed, analyzed turn by turn as the events say, and its
// analysis sent; asked to stop after it, the volunteer claims no more.
func TestRun(t *testing.T) {
	is := is.New(t)
	v, q := setup(t, fourTurns)
	var mu sync.Mutex
	var seen []string
	note := func(s string) {
		mu.Lock()
		seen = append(seen, s)
		mu.Unlock()
	}
	lines, searches := 0, 0
	stop := false
	v.Events = Events{
		Claimed: func(job *worker.Job) { note("claimed " + job.GameID) },
		Game:    func(job *worker.Job, h *pb.GameHistory) { note(fmt.Sprintf("game %s %d", h.Lexicon, len(h.Events))) },
		Watch: gameanalysis.Watch{
			Turn:     func(done, total, turn int) { note(fmt.Sprintf("turn %d %d/%d", turn, done, total)) },
			Search:   func(cgp, line string) { searches++ },
			Line:     func(string) { lines++ },
			Analyzed: func(a *gameanalysis.TurnAnalysis) { note(fmt.Sprintf("analyzed %d", a.TurnNumber)) },
		},
		Done: func(job *worker.Job, o Outcome, err error) {
			note(fmt.Sprintf("done %s %v", o, err))
			stop = true
		},
	}
	v.Run(context.Background(), func() bool { return stop })
	is.Equal(seen, []string{
		"claimed game1", "game NWL20 4",
		"turn 0 0/4", "analyzed 1", "turn 1 1/4", "analyzed 2",
		"turn 2 2/4", "analyzed 3", "turn 3 3/4", "analyzed 4",
		"done submitted <nil>",
	})
	is.True(searches >= 4)
	is.True(lines > searches)
	is.Equal(q.calls, []string{"ClaimJob", "GetGCG", "SubmitResult"})
	is.Equal(q.submitted["jobId"], "job1")
	turns := q.submitted["result"].(map[string]any)["turns"].([]any)
	is.Equal(len(turns), 4)
}

// A corrupt record is reported, not analyzed.
func TestCorruptGameIsReported(t *testing.T) {
	is := is.New(t)
	v, q := setup(t, fourTurns+"#rack1 AACDMOSUU\n")
	o, err := v.Job(context.Background(), &worker.Job{JobID: "job1", GameID: "game1"})
	is.Equal(o, Reported)
	is.True(err != nil)
	is.True(strings.Contains(q.failed, "AACDMOSUU"))
}

// A record that doesn't parse is reported too, with the parser's error,
// rather than handed back to time out on every volunteer.
func TestUnreadableGameIsReported(t *testing.T) {
	is := is.New(t)
	v, q := setup(t, fourTurns+">emely:  () -0 55\n")
	o, err := v.Job(context.Background(), &worker.Job{JobID: "job1", GameID: "game1"})
	is.Equal(o, Reported)
	is.True(errors.Is(err, worker.ErrUnreadableGCG))
	is.True(strings.Contains(q.failed, "failed to parse GCG"))
	is.True(strings.Contains(q.failed, ">emely:  () -0 55"))
}

// With no game waiting the volunteer says so and waits; stopped, it ends
// at once.
func TestIdle(t *testing.T) {
	is := is.New(t)
	v, q := setup(t, fourTurns)
	q.claimed = true
	ctx, cancel := context.WithCancel(context.Background())
	var next time.Time
	v.Events.Idle = func(err error, n time.Time) {
		is.NoErr(err)
		next = n
		cancel()
	}
	start := time.Now()
	v.Run(ctx, func() bool { return false })
	is.True(time.Since(start) < 5*time.Second)
	is.True(next.Sub(start) >= PollInterval-time.Second)
}

// The speed test reports a rate.
func TestSpeedTest(t *testing.T) {
	is := is.New(t)
	v, _ := setup(t, fourTurns)
	e, _ := v.Engine()
	nps, err := SpeedTest(context.Background(), e, v.Config.WGLConfig(), 1)
	is.NoErr(err)
	is.True(nps > 1000)
}

// On a new computer, with no lexica on disk, the speed test downloads the
// lexicon and leaves it sims with before asking the engine, which never
// downloads (#638).
func TestSpeedTestDownloadsItsLexicon(t *testing.T) {
	is := is.New(t)
	path := enginePath(t)
	cfg := config.DefaultConfig()
	real := filepath.Join(cfg.GetString(config.ConfigDataPath), "lexica", "gaddag")
	var mu sync.Mutex
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := filepath.Base(r.URL.Path)
		b, err := os.ReadFile(filepath.Join(real, name))
		if err != nil {
			http.NotFound(w, r)
			return
		}
		sum := sha256.Sum256(b)
		w.Header().Set("x-amz-meta-sha256", hex.EncodeToString(sum[:]))
		w.Header().Set("Content-Type", "application/octet-stream")
		if r.Method == http.MethodGet {
			mu.Lock()
			fetched = append(fetched, name)
			mu.Unlock()
			w.Write(b)
		}
	}))
	t.Cleanup(srv.Close)
	t.Setenv(lexicon.LexiconFileURLEnv, srv.URL+"/")

	// A data directory with everything but the lexica.
	data := t.TempDir()
	for _, d := range []string{"letterdistributions", "strategy"} {
		src, err := filepath.Abs(filepath.Join(cfg.GetString(config.ConfigDataPath), d))
		is.NoErr(err)
		is.NoErr(os.Symlink(src, filepath.Join(data, d)))
	}
	cfg.Set(config.ConfigDataPath, data)

	e, err := siuengine.Start(path, siuengine.Options{DataPath: data, Threads: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { e.Close() })
	nps, err := SpeedTest(context.Background(), e, cfg.WGLConfig(), 1)
	is.NoErr(err)
	is.True(nps > 1000)
	mu.Lock()
	defer mu.Unlock()
	is.Equal(fetched, []string{"NWL23.kwg", "NWL23.klv2"})
}
