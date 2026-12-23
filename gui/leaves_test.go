package main

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/lexicon"
)

// A game in a lexicon whose word graph is on disk but whose leave values
// aren't: they're fetched as it loads. Where that fails, the game loads,
// Leaves says they're missing, and FetchLeaves gets them later, which the
// engine running then values plays with.
func TestGameLeavesFetched(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	src := config.DefaultConfig()
	from := filepath.Join(src.GetString(config.ConfigDataPath), "lexica", "gaddag")
	leaves, err := os.ReadFile(filepath.Join(from, "CSW24.klv2"))
	if err != nil {
		t.Skip("no CSW24 leave values on disk")
	}
	graph, err := os.ReadFile(filepath.Join(from, "CSW24.kwg"))
	if err != nil {
		t.Skip("no CSW24 word graph on disk")
	}
	data := filepath.Join(t.TempDir(), "data")
	gaddag := filepath.Join(data, "lexica", "gaddag")
	is.NoErr(os.MkdirAll(gaddag, 0o755))
	is.NoErr(exec.Command("cp", "-r", "../data/letterdistributions", data).Run())
	is.NoErr(os.WriteFile(filepath.Join(gaddag, "CSW24.kwg"), graph, 0o644))

	var up atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !up.Load() {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		body := graph
		switch filepath.Base(r.URL.Path) {
		case "CSW24.klv2":
			body = leaves
		case "CSW24.kwg":
		default:
			w.WriteHeader(http.StatusNotFound)
			return
		}
		h := sha256.Sum256(body)
		w.Header().Set("Content-Type", "binary/octet-stream")
		w.Header().Set("x-amz-meta-sha256", hex.EncodeToString(h[:]))
		w.Write(body)
	}))
	defer srv.Close()
	t.Setenv(lexicon.LexiconFileURLEnv, srv.URL+"/")

	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDataPath, data)
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}
	const cgp = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AAAEIMS/ 0/0 0 lex CSW24;"

	// Whether any play is worth more than its score: only a leave adds to
	// an opening play (its vowels beside premium squares take from it).
	valued := func() bool {
		list, err := s.Moves(0, 15, true)
		is.NoErr(err)
		is.True(len(list.Moves) > 0)
		for _, m := range list.Moves {
			if m.Equity > float64(m.Score) {
				return true
			}
		}
		return false
	}

	_, err = s.Load(cgp)
	is.NoErr(err)
	l, err := s.Leaves()
	is.NoErr(err)
	is.Equal(l, LeavesInfo{Lexicon: "CSW24", Variant: "classic", Own: "CSW24", Missing: "CSW24"})
	is.True(!valued())
	_, err = s.FetchLeaves()
	is.True(err != nil)

	up.Store(true)
	l, err = s.FetchLeaves()
	is.NoErr(err)
	is.Equal(l.Using, "CSW24")
	is.Equal(l.Missing, "")
	is.True(valued())

	// And as a game loads or starts, with no button.
	for _, load := range []func() error{
		func() error { _, err := s.Load(cgp); return err },
		func() error {
			_, err := s.New(NewGameOptions{Players: []string{"a", "b"}, Lexicon: "CSW24", Challenge: "5pt"})
			return err
		},
	} {
		is.NoErr(os.Remove(filepath.Join(gaddag, "CSW24.klv2")))
		is.NoErr(load())
		l, err = s.Leaves()
		is.NoErr(err)
		is.Equal(l.Using, "CSW24")
	}
}
