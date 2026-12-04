package gamesource

import (
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

func TestWooglesID(t *testing.T) {
	is := is.New(t)
	for url, want := range map[string]string{
		"https://woogles.io/game/gxqK7xHQTC":            "gxqK7xHQTC",
		"https://woogles.io/game/gxqK7xHQTC/":           "gxqK7xHQTC",
		"https://www.woogles.io/game/gxqK7xHQTC?turn=3": "gxqK7xHQTC",
		"https://woogles.io/game/gxqK7xHQTC#comments":   "gxqK7xHQTC",
		"https://example.com/game/gxqK7xHQTC":           "",
		"woog:gxqK7xHQTC":                               "",
	} {
		is.Equal(WooglesID(url), want)
	}
}

// A GCG file becomes a game at its start, with its whole record.
func TestFileToGame(t *testing.T) {
	is := is.New(t)
	cfg := config.DefaultConfig()
	h, err := History(cfg, "../gcgio/testdata/vs_frentz.gcg")
	is.NoErr(err)
	is.True(h.Lexicon != "")
	is.True(len(h.Events) > 20)
	g, err := Game(cfg, h)
	if err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.Equal(g.Turn(), 0)
	is.Equal(g.Board().TilesPlayed(), 0)
	_, err = History(cfg, "no/such/file.gcg")
	is.True(err != nil)
}

// A refused request says why, in the site's words when it gives them.
func TestFailure(t *testing.T) {
	is := is.New(t)
	is.Equal(failure([]byte(`{"code":"invalid_argument","message":"please wait until the game is over to download GCG"}`)),
		"please wait until the game is over to download GCG")
	is.Equal(failure([]byte("game not found\n")), "game not found")
	is.Equal(failure([]byte("<html><body>Bad Request</body></html>")), "")
	is.Equal(failure(nil), "")
}
