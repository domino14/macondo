package shell

import (
	"strings"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
)

// The shell's variations (session.Lines beside its game): a move committed
// at an earlier turn is a variation and the main line stays; the move a
// line already has goes to that line; var switches, promotes and deletes.
func TestVariations(t *testing.T) {
	is := is.New(t)
	sc := &ShellController{config: config.DefaultConfig(), options: NewShellOptions()}
	if _, err := sc.load(&shellcmd{args: []string{"../gcgio/testdata/doug_v_emely.gcg"}}); err != nil {
		t.Skipf("no lexicon data: %v", err)
	}
	n := len(sc.game.History().Events)
	r, err := sc.variationList()
	is.NoErr(err)
	is.Equal(r.message, "No variations exist yet.")

	// doug plays 9G AS at turn 2, instead of E3 JAVE..N.
	is.NoErr(sc.setToTurn(2))
	is.NoErr(sc.commitPlay([]string{"9G", "AS"}, nil))
	is.Equal(sc.lines.Current().ID, 1)
	is.Equal(sc.curTurnNum, 3)
	is.Equal(len(sc.game.History().Events), 3)
	is.True(sc.lines.Current().History() == sc.game.History())
	is.Equal(len(sc.lines.Find(0).History().Events), n)
	r, err = sc.variationList()
	is.NoErr(err)
	is.Equal(r.message, "  main: 28 turns\n* 1: at turn 2, 9G AS (3 turns)\n")

	// The main line's move at turn 2 goes back to the main line, with its
	// moves after it.
	is.NoErr(sc.setToTurn(2))
	is.NoErr(sc.commitPlay([]string{"E3", "JAVE..N"}, nil))
	is.Equal(sc.lines.Current().ID, 0)
	is.Equal(sc.curTurnNum, 3)
	is.Equal(len(sc.game.History().Events), n)
	is.True(sc.lines.Current().History() == sc.game.History())
	is.Equal(len(sc.lines.All()), 2)

	// var 1: after the variation's own move.
	_, err = sc.variationSwitch(1)
	is.NoErr(err)
	is.Equal(sc.curTurnNum, 3)
	is.Equal(sc.game.History().Events[2].Position, "9G")
	// A move at its end continues it.
	is.NoErr(sc.commitPlay([]string{"pass"}, nil))
	is.Equal(len(sc.lines.Current().History().Events), 4)
	is.Equal(len(sc.lines.All()), 2)

	r, err = sc.variationInfo()
	is.NoErr(err)
	is.Equal(r.message, "Currently on variation 1, turn 4")
	_, err = sc.variationDelete("1")
	is.True(err != nil) // the current line
	_, err = sc.variationPromote("1")
	is.NoErr(err)
	is.Equal(sc.lines.Current().ID, 0)
	is.True(strings.Contains(sc.lines.Find(1).History().Events[2].Position, "E3"))
	_, err = sc.variationSwitch(1)
	is.NoErr(err)
	_, err = sc.variationDelete("0")
	is.True(err != nil) // the main line
	_, err = sc.variationSwitch(0)
	is.NoErr(err)
	_, err = sc.variationDelete("1")
	is.NoErr(err)
	is.Equal(len(sc.lines.All()), 1)
	_, err = sc.variationSwitch(5)
	is.True(err != nil)
}
