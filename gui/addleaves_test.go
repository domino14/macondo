package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/lexicon"
)

// Leave values added to a lexicon Woogles doesn't publish are its own
// until they're removed, when those it had before are back; broken files
// and other tiles' are refused, and the published ones don't replace them.
func TestAddLeaves(t *testing.T) {
	is := is.New(t)
	from := filepath.Join(config.DefaultConfig().GetString(config.ConfigDataPath), "lexica", "gaddag")
	leaves, err := os.ReadFile(filepath.Join(from, "NWL23.klv2"))
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	// The site publishes leave values of the lexicon's name.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("x-amz-meta-sha256", strings.Repeat("0", 64))
		w.Write([]byte("published"))
	}))
	defer srv.Close()
	t.Setenv(lexicon.LexiconFileURLEnv, srv.URL)
	data := t.TempDir()
	gaddag := filepath.Join(data, "lexica", "gaddag")
	is.NoErr(os.MkdirAll(gaddag, 0o755))
	is.NoErr(exec.Command("cp", "-r", "../data/letterdistributions", data).Run())
	is.NoErr(os.WriteFile(filepath.Join(gaddag, "WOW24.kwg"), []byte("graph"), 0o644))
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDataPath, data)
	s := &GameService{cfg: cfg, engine: &Engine{cfg: cfg}}
	info := func() LexiconInfo {
		for _, l := range s.LexiconList() {
			if l.Name == "WOW24" {
				return l
			}
		}
		t.Fatal("WOW24 isn't listed")
		return LexiconInfo{}
	}
	own := filepath.Join(gaddag, "WOW24.klv2")
	files := t.TempDir()
	file := func(name string, b []byte) string {
		p := filepath.Join(files, name)
		is.NoErr(os.WriteFile(p, b, 0o644))
		return p
	}
	good := file("mine.klv2", leaves)

	// Refused, with nothing changed.
	loop := []byte(strings.Clone(string(leaves)))
	copy(loop[4:], []byte{1, 0, 0x40, 0}) // the root's arc: to node 1
	copy(loop[8:], []byte{1, 0, 0x40, 0}) // which goes to itself
	for name, b := range map[string][]byte{
		"empty.klv2": {}, "short.klv2": leaves[:len(leaves)-4], "long.klv2": append(append([]byte{}, leaves...), 0, 0, 0, 0),
		"text.klv2": []byte("AEINRS,30.5\n"), "loop.klv2": loop,
	} {
		err := s.AddLeaves("WOW24", file(name, b), "")
		is.True(err != nil)
		is.True(strings.Contains(err.Error(), "isn't a complete .klv2"))
	}
	is.True(s.AddLeaves("WOW24", filepath.Join(files, "none.klv2"), "") != nil)
	is.True(s.AddLeaves("NWL23", good, "") != nil) // published
	is.True(s.AddLeaves("OTHER", good, "") != nil) // not here
	is.True(s.AddLeaves("../WOW24", good, "") != nil)
	for tiles, f := range map[string]string{"french": "FRA24.klv2", "21x21": "super-NWL23.klv2"} {
		if _, err := os.Stat(filepath.Join(from, f)); err == nil {
			err := s.AddLeaves("WOW24", filepath.Join(from, f), "english")
			is.True(err != nil)
			is.True(strings.Contains(err.Error(), tiles))
		}
	}
	is.NoErr(s.SetLexiconTiles("WOW24", "english"))
	if fr := filepath.Join(from, "FRA24.klv2"); s.AddLeaves("WOW24", fr, "") == nil {
		t.Error("French leaves were taken for a lexicon said to play with English tiles")
	}
	is.NoErr(s.engine.hold(errAnalyzing))
	is.Equal(s.AddLeaves("WOW24", good, ""), errAnalyzing)
	s.engine.release()
	_, err = os.Stat(own)
	is.True(os.IsNotExist(err))
	is.True(s.RemoveLeaves("WOW24") != nil) // none added

	// Added over a file copied in by hand.
	is.NoErr(os.WriteFile(own, []byte("by hand"), 0o644))
	is.NoErr(s.AddLeaves("WOW24", good, ""))
	is.NoErr(s.AddLeaves("WOW24", file("again.klv2", leaves), "")) // replaced
	is.Equal(info().Leaves, "WOW24")
	is.Equal(info().AddedLeaves, "again.klv2")
	is.NoErr(lexicon.EnsureLexiconFile("WOW24", ".klv2", cfg.WGLConfig()))
	b, err := os.ReadFile(own)
	is.NoErr(err)
	is.Equal(len(b), len(leaves)) // not the site's

	is.NoErr(s.RemoveLeaves("WOW24"))
	is.Equal(info().AddedLeaves, "")
	b, err = os.ReadFile(own)
	is.NoErr(err)
	is.Equal(string(b), "by hand")
	left, err := filepath.Glob(filepath.Join(gaddag, "*"))
	is.NoErr(err)
	is.Equal(len(left), 3) // the graph, its tiles, the leaves
}

// The engine plays with leave values added while it runs, and without them
// once they're removed.
func TestAddLeavesEngine(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	from := filepath.Join(config.DefaultConfig().GetString(config.ConfigDataPath), "lexica", "gaddag")
	data := t.TempDir()
	gaddag := filepath.Join(data, "lexica", "gaddag")
	is.NoErr(os.MkdirAll(gaddag, 0o755))
	is.NoErr(exec.Command("cp", "-r", "../data/letterdistributions", "../data/strategy", data).Run())
	for to, f := range map[string]string{"MINE.kwg": "NWL23.kwg", "MINE.klv2": "NWL23.klv2"} {
		b, err := os.ReadFile(filepath.Join(from, f))
		if err != nil {
			t.Skipf("no lexicon data: %v", err)
		}
		is.NoErr(os.WriteFile(filepath.Join(gaddag, to), b, 0o644))
	}
	is.NoErr(os.WriteFile(filepath.Join(gaddag, "MINE"+lexicon.UserMarkerSuffix), []byte(`{"distribution":"english"}`), 0o644))
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDataPath, data)
	s := &GameService{cfg: cfg, engine: &Engine{cfg: cfg}}
	defer s.engine.close()
	_, err := s.New(NewGameOptions{Players: []string{"a", "b"}, Lexicon: "MINE", Challenge: "double"})
	is.NoErr(err)
	_, err = s.SetRack(0, 0, "AEIQSV?")
	is.NoErr(err)
	best := func() float64 {
		l, err := s.Moves(0, 1, false)
		is.NoErr(err)
		is.Equal(len(l.Moves), 1)
		return l.Moves[0].Equity
	}
	before := best()
	other := filepath.Join(from, "ECWL.klv2")
	if _, err := os.Stat(other); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(s.AddLeaves("MINE", other, ""))
	added := best()
	t.Logf("the best play's equity: %v, then %v", before, added)
	is.True(added != before)
	is.NoErr(s.RemoveLeaves("MINE"))
	is.Equal(best(), before)
}
