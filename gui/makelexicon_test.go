package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/lexicon"
)

// A lexicon made from a word list: the engine writes its word graph, the
// app a note of what it was made from; the list shows it as made here;
// the download code leaves it be; a game in it loads. A published name, a
// bad one and a missing list are refused.
func TestMakeLexicon(t *testing.T) {
	if os.Getenv("MACONDO_ZIG_ENGINE") == "" {
		t.Skip("set MACONDO_ZIG_ENGINE to the engine to run this")
	}
	is := is.New(t)
	dir := t.TempDir()
	// A data folder of its own, with the letter distributions.
	data := filepath.Join(dir, "data")
	is.NoErr(os.MkdirAll(filepath.Join(data, "lexica", "gaddag"), 0o755))
	is.NoErr(exec.Command("cp", "-r", "../data/letterdistributions", data).Run())
	list := filepath.Join(dir, "my words.txt")
	is.NoErr(os.WriteFile(list, []byte("AA a rough lava\nzax#\nCARE\nCARES\nCO-OP\naah\nQI\n"), 0o644))
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDataPath, data)
	engine := &Engine{cfg: cfg}
	defer engine.close()
	s := &GameService{cfg: cfg, engine: engine}

	made, err := s.MakeLexicon(" mine ", list)
	is.NoErr(err)
	is.Equal(made.Name, "MINE")
	is.Equal(made.Words, 6)
	is.Equal(made.Lines, 7)
	is.Equal(made.Skipped, 1)
	is.Equal(made.Examples, []string{"line 5 unknown_letter: CO-OP"})
	gaddag := filepath.Join(data, "lexica", "gaddag")
	_, err = os.Stat(filepath.Join(gaddag, "MINE.kwg"))
	is.NoErr(err)
	is.True(lexicon.UserMade(gaddag, "MINE"))

	var mine *LexiconInfo
	for _, l := range s.LexiconList() {
		if l.Name == "MINE" {
			mine = &l
		}
	}
	is.True(mine != nil)
	is.True(mine.OnDisk)
	is.Equal(mine.Made.From, "my words.txt")
	is.Equal(mine.Made.Words, 6)
	is.Equal(mine.Made.Distribution, "english")
	// Made here, it's never checked against the published files.
	is.NoErr(lexicon.EnsureLexiconFile("MINE", ".kwg", cfg.WGLConfig()))

	// A game in it.
	gcg := filepath.Join(dir, "g.gcg")
	is.NoErr(os.WriteFile(gcg, []byte("#lexicon MINE\n#player1 a A\n#player2 b B\n>a: AACERSZ 8H CARES +16 16\n>b: AAHIQXZ I7 Q.I +12 12\n"), 0o644))
	_, err = s.Load(gcg)
	is.NoErr(err)

	_, err = s.MakeLexicon("CSW24", list)
	is.True(strings.Contains(err.Error(), "Woogles publishes CSW24"))
	_, err = s.MakeLexicon("my lexicon", list)
	is.True(strings.Contains(err.Error(), "letters, digits"))
	_, err = s.MakeLexicon("OTHER", filepath.Join(dir, "nope.txt"))
	is.True(strings.Contains(err.Error(), "there's no file"))
	is.True(!lexicon.UserMade(gaddag, "OTHER"))
}
