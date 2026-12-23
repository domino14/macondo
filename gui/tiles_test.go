package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/lexicon"
)

// A lexicon whose name doesn't tell its tiles, copied in: the user says
// them for a new game or the default, and they're remembered. One made
// here has them in its note.
func TestLexiconTiles(t *testing.T) {
	is := is.New(t)
	kwg, err := os.ReadFile(filepath.Join(config.DefaultConfig().GetString(config.ConfigDataPath), "lexica", "gaddag", "NWL23.kwg"))
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	data := t.TempDir()
	gaddag := filepath.Join(data, "lexica", "gaddag")
	is.NoErr(os.MkdirAll(gaddag, 0o755))
	is.NoErr(exec.Command("cp", "-r", "../data/letterdistributions", data).Run())
	// Notes keep them from being looked for on woogles.io; WOW24's says
	// nothing of its tiles.
	for name, note := range map[string]string{"WOW24": `{}`, "MINE": `{"distribution":"english"}`, "NWL23": `{}`} {
		is.NoErr(os.WriteFile(filepath.Join(gaddag, name+".kwg"), kwg, 0o644))
		is.NoErr(os.WriteFile(filepath.Join(gaddag, name+lexicon.UserMarkerSuffix), []byte(note), 0o644))
	}
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDataPath, data)
	s := &GameService{cfg: cfg, engine: &Engine{cfg: cfg}}
	info := func(name string) LexiconInfo {
		for _, l := range s.LexiconList() {
			if l.Name == name {
				return l
			}
		}
		t.Fatalf("%s isn't listed", name)
		return LexiconInfo{}
	}
	is.True(info("WOW24").AskTiles)
	is.Equal(info("WOW24").Tiles, "")
	is.True(!info("MINE").AskTiles)
	is.Equal(info("MINE").Tiles, "english")
	is.True(!info("NWL23").AskTiles)

	sets := s.TileSets()
	is.True(len(sets) > 1)
	is.Equal(sets[0], "catalan")
	for _, n := range sets {
		is.True(n != "omgnums" && n != "english_super")
	}

	opts := NewGameOptions{Players: []string{"a", "b"}, Lexicon: "WOW24", Challenge: "double"}
	_, err = s.New(opts)
	is.True(err != nil) // nothing tells its tiles
	is.True(s.SetDefaultLexicon("WOW24") != nil)
	opts.Tiles = "klingon"
	_, err = s.New(opts)
	is.True(err != nil)
	is.Equal(info("WOW24").Tiles, "") // not kept

	opts.Tiles = "spanish"
	_, err = s.New(opts)
	is.NoErr(err)
	is.Equal(s.game.Rules().LetterDistributionName(), "spanish")
	is.Equal(info("WOW24").Tiles, "spanish")

	is.NoErr(s.SetLexiconTiles("WOW24", "english")) // changed
	opts.Tiles = ""
	_, err = s.New(opts)
	is.NoErr(err)
	is.Equal(s.game.Rules().LetterDistributionName(), "english")
	opts.Variant = "classic_super"
	_, err = s.New(opts)
	is.NoErr(err)
	is.Equal(s.game.Rules().LetterDistributionName(), "english_super")

	// Its tiles are the default's (kept in config.yaml, but for a test's
	// config, which has no folder).
	if err := s.SetDefaultLexicon("WOW24"); err != nil {
		is.Equal(err.Error(), "no config folder")
	}
	is.Equal(cfg.GetString(config.ConfigDefaultLetterDistribution), "english")
	opts.Lexicon, opts.Variant = "MINE", ""
	_, err = s.New(opts)
	is.NoErr(err)
	is.Equal(s.game.Rules().LetterDistributionName(), "english")
}
