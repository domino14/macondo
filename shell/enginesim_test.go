package shell

import (
	"strings"
	"testing"

	"github.com/matryer/is"
)

// A sim of every play, of a rack with two blanks: more than fit on a line
// of 64 KB, which the engine once refused as line-too-long. What follows
// that many plays isn't kept.
func TestSimEveryPlay(t *testing.T) {
	if testing.Short() {
		t.Skip("runs a simulation")
	}
	is := is.New(t)
	sc := engineShell(t)
	is.NoErr(sc.loadCGP("7V7/7O7/6JAX6/7E7/7D7/2GALE1E7/3WINDY7/4N10/1DONATES7/15/15/15/15/15/15 ??AEINR/ 148/55 0 lex CSW24;"))
	is.NoErr(sc.genMoves(100_000))
	n := len(sc.curPlayList)
	is.True(n > 10_000)
	is.NoErr(sc.runEngineSimWait(CmdOptions{"plies": {"2"}, "maxtime": {"1"}}, ""))
	plays, _ := sc.simReport()
	is.Equal(len(plays), n)

	_, err := sc.simStats.CalculatePlayStatsData(sc.describe(plays[0].m))
	is.True(err != nil)
	is.True(strings.Contains(err.Error(), "sim fewer"))
}
