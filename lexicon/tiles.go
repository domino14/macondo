package lexicon

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	wglconfig "github.com/domino14/word-golib/config"
	"github.com/domino14/word-golib/tilemapping"
)

// TilesSuffix names the file beside a lexicon's word graph that says which
// tiles it plays with (<name>.tiles: a letter distribution's name), for a
// lexicon whose name doesn't tell: the user said (SetTiles).
const TilesSuffix = ".tiles"

// ErrTilesUnknown is a lexicon whose tiles nothing tells.
var ErrTilesUnknown = errors.New("Macondo can't tell which tiles the lexicon plays with")

func besideGraph(cfg *wglconfig.Config, name, suffix string) string {
	return filepath.Join(cfg.DataPath, "lexica", "gaddag", cfg.KWGPathPrefix, name+suffix)
}

// AskTiles is whether only the user can say which tiles a lexicon plays
// with: its name isn't like a known one's, and it wasn't made here from a
// word list, whose note says (UserMarkerSuffix).
func AskTiles(cfg *wglconfig.Config, name string) bool {
	if _, err := tilemapping.ProbableLetterDistributionName(name); err == nil {
		return false
	}
	return madeWith(cfg, name) == ""
}

// Tiles is the letter distribution a lexicon plays with: what it was made
// with, what its name tells, or what the user said; ErrTilesUnknown if
// none does.
func Tiles(cfg *wglconfig.Config, name string) (string, error) {
	if d := madeWith(cfg, name); d != "" {
		return d, nil
	}
	if d, err := tilemapping.ProbableLetterDistributionName(name); err == nil {
		return d, nil
	}
	if b, err := os.ReadFile(besideGraph(cfg, name, TilesSuffix)); err == nil {
		if d := strings.TrimSpace(string(b)); knownTiles(cfg, d) {
			return d, nil
		}
	}
	return "", ErrTilesUnknown
}

// SetTiles keeps what the user said a lexicon plays with, for Tiles.
func SetTiles(cfg *wglconfig.Config, name, dist string) error {
	if !knownTiles(cfg, dist) {
		return fmt.Errorf("there are no %q tiles", dist)
	}
	return os.WriteFile(besideGraph(cfg, name, TilesSuffix), []byte(dist+"\n"), 0o644)
}

// madeWith is the distribution in the note of a lexicon made here, "" if
// it wasn't.
func madeWith(cfg *wglconfig.Config, name string) string {
	b, err := os.ReadFile(besideGraph(cfg, name, UserMarkerSuffix))
	if err != nil {
		return ""
	}
	var m struct {
		Distribution string `json:"distribution"`
	}
	if json.Unmarshal(b, &m) != nil {
		return ""
	}
	return m.Distribution
}

func knownTiles(cfg *wglconfig.Config, dist string) bool {
	if dist == "" || strings.ContainsAny(dist, `/\.`) {
		return false
	}
	fi, err := os.Stat(filepath.Join(cfg.DataPath, "letterdistributions", dist))
	return err == nil && !fi.IsDir()
}
