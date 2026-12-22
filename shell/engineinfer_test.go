package shell

import (
	"strings"
	"testing"

	"github.com/matryer/is"
)

// The shell's `infer` in the engine: the read, its details, a leave looked
// up and the ranking, read by siuengine's reader.
func TestEngineInfer(t *testing.T) {
	is := is.New(t)
	sc := engineShell(t)
	if _, err := sc.load(&shellcmd{args: []string{"../gcgio/testdata/doug_v_emely.gcg"}}); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	// After emely's 7C GALE: she kept 3 tiles.
	is.NoErr(sc.setToTurn(2))
	r, err := sc.inferSync(&shellcmd{cmd: "infer", options: CmdOptions{"budget": {"200"}, "threads": {"2"}}})
	is.NoErr(err)
	is.True(strings.HasPrefix(r.message, "Read of "))
	is.True(strings.Contains(r.message, " leaves of 3 tiles"))
	is.Equal(len(sc.eread.Top), inferShown)
	top := sc.eread.Top[0]
	is.Equal(top.Rank, 1)
	is.True(top.Prob > 0)

	details := sc.inferSummary(true)
	is.True(strings.Contains(details, "Top inferred leaves:"))
	is.True(strings.Contains(details, top.Leave))
	// Each tile unseen has a row: the Q (one unseen) among them.
	is.True(strings.Contains(details, "\nQ    "))

	out, err := sc.inferLeaves([]string{strings.ToLower(top.Leave), "QQQ"})
	is.NoErr(err)
	is.True(strings.Contains(out, "Leave "+top.Leave+" ["+strings.ToUpper(top.SourceLabel())+"]: posterior"))
	is.True(strings.Contains(out, "(rank 1)"))
	is.True(strings.Contains(out, "Leave QQQ is impossible"))

	out, err = sc.inferRanks("measured", 5)
	is.NoErr(err)
	is.True(strings.Contains(out, "top 5 measured leaves"))
	is.Equal(strings.Count(out, "measured ×"), 5)
}

// The explainer's view of a sim's read: the tiles and racks of the read
// the sim made first.
func TestSimReadSummary(t *testing.T) {
	if testing.Short() {
		t.Skip("runs a simulation")
	}
	is := is.New(t)
	sc := engineShell(t)
	if _, err := sc.load(&shellcmd{args: []string{"../gcgio/testdata/doug_v_emely.gcg"}}); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	is.NoErr(sc.setToTurn(2))
	is.NoErr(sc.genMoves(5))
	// One thread and a fixed seed, so that the read is the same every run:
	// with the shell's random seed on every thread, a read of 200 now and
	// then gave the A less than its chance.
	is.NoErr(sc.runEngineSimWait(CmdOptions{"plies": {"2"}, "stop": {"99"}, "stopcap": {"50"}, "threads": {"1"}, "useinferences": {"weightedrandomracks"}}, " inferbudget 200 seed 1"))
	s, err := sc.simReadSummary()
	is.NoErr(err)
	is.True(s != nil)
	is.Equal(s.RackLength, 3)
	is.True(len(s.Racks) > 0 && s.Racks[0].Pct > 0)
	// Each tile's chance, from the sim's read: the A, kept, held more than
	// by chance.
	is.True(len(s.Tiles) > 0)
	for _, tile := range s.Tiles {
		if tile.Tile == "A" {
			t.Logf("A: holds %.2f%%, by chance %.2f%%", tile.HoldsPct, tile.ChanceHoldsPct)
			is.True(tile.HoldsPct > tile.ChanceHoldsPct)
		}
	}
}
