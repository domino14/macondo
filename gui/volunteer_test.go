package main

import (
	"fmt"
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
)

// A game's first four turns, as Woogles serves a game's GCG.
const fourTurns = `#lexicon NWL20
#player1 doug doug
#player2 emely emely
>doug: DINNVWY 8D WINDY +32 32
>emely: ADEEGIL 7C GALE +16 16
>doug: AEJNOSV E3 JAVE..N +34 66
>emely: DEILOVX F2 VOX +39 55
`

// fakeQueue is Woogles' analysis queue with jobs games waiting, each the
// four turns above, and the jobs submitted.
type fakeQueue struct {
	mu        sync.Mutex
	jobs      int
	claimed   int
	submitted []string
}

func (q *fakeQueue) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	q.mu.Lock()
	defer q.mu.Unlock()
	switch r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:] {
	case "ClaimJob":
		if q.claimed == q.jobs {
			fmt.Fprint(w, `{"no_jobs": true}`)
			return
		}
		q.claimed++
		fmt.Fprintf(w, `{"job_id": "job%d", "game_id": "game%d", "config": {"sim_plays_early_mid": 3, "sim_plies_early_mid": 1, "sim_stop_early_mid": 90}}`, q.claimed, q.claimed)
	case "GetGCG":
		fmt.Fprintf(w, `{"gcg": %q}`, fourTurns)
	case "SubmitResult":
		q.submitted = append(q.submitted, r.URL.Path)
		fmt.Fprint(w, `{"accepted": true}`)
	default:
		fmt.Fprint(w, `{}`)
	}
}

func (q *fakeQueue) add(n int) {
	q.mu.Lock()
	q.jobs += n
	q.mu.Unlock()
}

// Volunteering: a game claimed, shown and analyzed turn by turn, sent, and
// noted in the history; the app's searches refused meanwhile; stopped at
// once when waiting, after the game under way when asked, or at once
// handing it back.
func TestVolunteer(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	q := &fakeQueue{jobs: 1}
	srv := httptest.NewServer(q)
	defer srv.Close()
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigWooglesURL, srv.URL)
	cfg.Set(config.ConfigWooglesApiKey, "")
	engine := &Engine{cfg: cfg}
	defer engine.close()
	updates := make(chan VolunteerUpdate, 10000)
	s := &GameService{cfg: cfg, engine: engine, settingsPath: filepath.Join(t.TempDir(), "gui.yaml"),
		onVolunteer: func(u VolunteerUpdate) { updates <- u }}
	// until reads updates until one says so.
	until := func(what string, f func(VolunteerUpdate) bool) VolunteerUpdate {
		t.Helper()
		timeout := time.After(2 * time.Minute)
		for {
			select {
			case u := <-updates:
				if f(u) {
					return u
				}
			case <-timeout:
				t.Fatalf("no update: %s", what)
			}
		}
	}

	_, err := s.StartVolunteer(1)
	is.True(err != nil) // no key
	cfg.Set(config.ConfigWooglesApiKey, "key")
	_, err = s.StartVolunteer(1)
	is.True(err != nil) // no speed test
	s.speed = &SpeedResult{NPS: 1, Threads: 1, Recommended: 2}
	_, err = s.StartVolunteer(1)
	is.True(err != nil) // too slow
	// A passing test, so a slow test runner can volunteer.
	fast := &SpeedResult{NPS: 1e6, Threads: 1, Recommended: 2, Fast: true}
	s.speed = fast
	u0, err := s.StartVolunteer(1)
	is.NoErr(err)
	is.True(u0.Running)
	_, err = s.StartVolunteer(1)
	is.True(err != nil) // already
	var u VolunteerUpdate

	// The game, shown when fetched; its turns as they're analyzed, with
	// the sims' plays.
	u = until("the game", func(u VolunteerUpdate) bool { return u.Job != nil && u.Job.Game != nil })
	is.Equal(u.Job.GameID, "game1")
	is.Equal(u.Job.URL, srv.URL+"/game/game1?analysis=computer")
	is.Equal(len(u.Job.Game.Turns), 4)
	is.Equal(u.Job.Game.Players, []string{"doug", "emely"})
	_, err = s.SpeedTest(1)
	is.Equal(err, errVolunteering)
	st := s.VolunteerState()
	is.True(st.Job != nil && st.Job.Game != nil)
	sawPlays := false
	u = until("the game's end", func(u VolunteerUpdate) bool {
		if u.Job != nil {
			is.True(u.Job.Game == nil) // sent once
			for _, p := range u.Job.Progress.Plays {
				sawPlays = true
				is.True(p.Move.Move != "")
				is.True(p.Iters > 0)
			}
		}
		return u.Last != ""
	})
	is.True(sawPlays)
	is.Equal(u.Last, "submitted")
	is.Equal(u.Analyzed, 1)
	// Waiting for the next game (maybe said in the same update).
	waiting := func(u VolunteerUpdate) bool { return u.State == "waiting" && u.NextAsk > 0 }
	if !waiting(u) {
		u = until("waiting", waiting)
	}
	is.True(u.Job == nil)

	// Stopped while waiting: at once.
	s.StopVolunteer(false)
	u = until("stopped", func(u VolunteerUpdate) bool { return !u.Running })
	is.Equal(u.State, "stopped")
	r, err := s.SpeedTest(1)
	is.NoErr(err)
	is.True(r.NPS > 0)
	is.Equal(r.Threads, 1)
	is.Equal(s.VolunteerSetup().Speed, r)
	s.speed = fast // whatever this computer's speed

	h, err := s.VolunteerHistory(1, 10)
	is.NoErr(err)
	is.Equal(h.Total, 1)
	is.Equal(h.Analyzed, 1)
	e := h.Entries[0]
	is.Equal(e.GameID, "game1")
	is.Equal(e.Outcome, "submitted")
	is.Equal(e.Turns, 4)
	is.Equal(e.Lexicon, "NWL20")
	is.Equal(e.Players, []string{"doug", "emely"})
	is.Equal(e.URL, srv.URL+"/game/game1?analysis=computer")
	is.True(e.Ms > 0)
	is.Equal(h.Ms, e.Ms)

	// Asked to stop during a game: it is finished and sent first.
	q.add(1)
	_, err = s.StartVolunteer(1)
	is.NoErr(err)
	until("a turn", func(u VolunteerUpdate) bool { return u.Job != nil && u.Job.Progress.Turn >= 0 })
	s.StopVolunteer(false)
	u = until("stopping", func(u VolunteerUpdate) bool { return u.Stopping })
	is.True(u0.Running)
	u = until("stopped", func(u VolunteerUpdate) bool { return !u.Running })
	is.Equal(u.Last, "submitted")

	// Stopped at once during a game: handed back, not noted.
	q.add(1)
	_, err = s.StartVolunteer(1)
	is.NoErr(err)
	until("a turn", func(u VolunteerUpdate) bool { return u.Job != nil && u.Job.Progress.Turn >= 0 })
	s.StopVolunteer(true)
	u = until("stopped", func(u VolunteerUpdate) bool { return !u.Running })
	is.Equal(u.Last, "handed back")
	is.Equal(len(q.submitted), 2)

	h, err = s.VolunteerHistory(1, 1)
	is.NoErr(err)
	is.Equal(h.Total, 2)
	is.Equal(h.Analyzed, 2)
	is.Equal(h.Pages, 2)
	is.Equal(h.Entries[0].GameID, "game2") // the latest first
	h, err = s.VolunteerHistory(2, 1)
	is.NoErr(err)
	is.Equal(h.Entries[0].GameID, "game1")
	h, err = s.VolunteerHistory(9, 1)
	is.NoErr(err)
	is.Equal(h.Page, 2)
}

// The Woogles API key is kept in config.yaml.
func TestSetWooglesKey(t *testing.T) {
	is := is.New(t)
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	cfg := config.DefaultConfig()
	is.NoErr(cfg.Load())
	s := &GameService{cfg: cfg}
	is.True(!s.VolunteerSetup().HasKey)
	is.Equal(s.VolunteerSetup().KeyURL, "https://woogles.io/settings/api")
	is.NoErr(s.SetWooglesKey(" abc "))
	b, err := os.ReadFile(filepath.Join(dir, "macondo", "config.yaml"))
	is.NoErr(err)
	is.True(strings.Contains(string(b), "woogles-api-key: abc"))
	is.True(s.VolunteerSetup().HasKey)
}
