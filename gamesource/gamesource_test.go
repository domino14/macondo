package gamesource

import (
	"os"
	"path/filepath"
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
		// Annotated games, and links without the scheme.
		"https://woogles.io/anno/Mg9vSnGMGruBgKpY":     "Mg9vSnGMGruBgKpY",
		"https://woogles.io/anno/Mg9vSnGMGruBgKpY?t=3": "Mg9vSnGMGruBgKpY",
		"woogles.io/anno/Mg9vSnGMGruBgKpY/":            "Mg9vSnGMGruBgKpY",
		"www.woogles.io/game/gxqK7xHQTC":               "gxqK7xHQTC",
		" https://woogles.io/game/gxqK7xHQTC ":         "gxqK7xHQTC",
		"https://woogles.io/anno/":                     "",
		"https://woogles.io/annotate/x":                "",
		"https://woogles.io/game/a/b":                  "",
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

// An annotated game's page: its dictionary, and the players' names.
func TestParseCrossTablesPage(t *testing.T) {
	is := is.New(t)
	page := `<div class='infoblock'>
					<div style='float: right; padding-right: 5px;'>
				<a href="annoedit.php?u=32680">Edit Info</a> |
			</div>
				<!-- <div style='float: right; padding-right: 10px;'>Go to a <a href='annotated.php?random'>random tournament game</a></div> -->
			Alec Sjoholm <a href='anno.php?p=20978' class='showallanno'>(games)</a> vs. Cesar Del Solar <a href='anno.php?p=13509' class='showallanno'>(games)</a>							 | <a href='tourney.php?t=10791'>30th National Championship</a> (07/20/19) | Round 25
			<p>Dictionary: <b>NWL18</b></p>		</div>`
	info := ParseCrossTablesPage(page)
	is.Equal(info.Lexicon, "NWL18")
	is.Equal(info.Players, [2]string{"Alec Sjoholm", "Cesar Del Solar"})

	// No "Dictionary:" line: the one the page's form has selected.
	form := `<select name="dictionary" id="dictionary">
		<option value="">choose a dictionary</option>
		<option value="NWL23"
		       >NWL23</option>
		<option value="TWL06"
		    SELECTED       >TWL06</option>
	</select>`
	is.Equal(ParseCrossTablesPage(form).Lexicon, "TWL06")
	is.Equal(ParseCrossTablesPage("<html>an old game</html>").Lexicon, "")
}

func TestCrossTablesID(t *testing.T) {
	is := is.New(t)
	is.Equal(CrossTablesID("https://www.cross-tables.com/annotated.php?u=32680#0#"), "32680")
	is.Equal(CrossTablesID("http://cross-tables.com/annotated.php?u=5"), "5")
	is.Equal(CrossTablesID("cross-tables.com/annotated.php?x=1&u=77"), "77")
	is.Equal(CrossTablesID("https://www.cross-tables.com/results.php?p=1"), "")
	is.Equal(CrossTablesID("xt:32680"), "")
}

// A game's name in the analysis store.
func TestName(t *testing.T) {
	is := is.New(t)
	is.Equal(Name("woog:abc"), "woog:abc")
	is.Equal(Name("https://woogles.io/game/abc?turn=3"), "woog:abc")
	is.Equal(Name("xt:123"), "xt:123")
	is.Equal(Name("https://www.cross-tables.com/annotated.php?u=123#0"), "xt:123")
	is.Equal(Name("https://example.com/g.gcg"), "https://example.com/g.gcg")
	is.Equal(Name("/tmp/a.GCG"), "/tmp/a.GCG")
	wd, _ := os.Getwd()
	is.Equal(Name("a.gcg"), filepath.Join(wd, "a.gcg"))
	is.Equal(Name("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 A/B 0/0 0"), "")
	is.Equal(Name("pos.cgp"), "")
	is.Equal(Name(""), "")
}
