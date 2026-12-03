package crosscheck

import (
	"strings"
	"testing"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

// TestBotCGPKnownTiles hands the Zig engine the CGP the bot server sends
// after an opponent's phony and a real play that used some of its tiles:
// the engine reads the play from lm and the tiles still known from the
// opponent field, and its read keeps them in every leave.
func TestBotCGPKnownTiles(t *testing.T) {
	e := startEngine(t)
	cfg := config.DefaultConfig()
	dataPath := cfg.GetString(config.ConfigDataPath)
	if dataPath == "" {
		t.Skip("no data path; set MACONDO_DATA_PATH")
	}
	if err := e.Send("setoption name DataPath value " + dataPath); err != nil {
		t.Fatal(err)
	}
	rules, err := game.NewBasicGameRules(cfg, "NWL20", board.CrosswordGameLayout, "english", game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		t.Fatal(err)
	}
	g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "bot", RealName: "bot"}, {Nickname: "opp", RealName: "opp"}})
	if err != nil {
		t.Fatal(err)
	}
	g.StartGame()
	g.SetPlayerOnTurn(0)
	g.SetChallengeRule(pb.ChallengeRule_DOUBLE)
	g.SetBackupMode(game.InteractiveGameplayMode)
	g.SetStateStackLength(1)
	alph := g.Alphabet()
	play := func(player int, rack, coords, word string) {
		t.Helper()
		if err := g.SetRackFor(player, tilemapping.RackFromString(rack, alph)); err != nil {
			t.Fatal(err)
		}
		g.History().LastKnownRacks[0] = g.RackLettersFor(0)
		g.History().LastKnownRacks[1] = g.RackLettersFor(1)
		m, err := g.CreateAndScorePlacementMove(coords, word, rack, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := g.PlayMove(m, true, 0); err != nil {
			t.Fatal(err)
		}
	}
	play(0, "AEINRST", "8D", "STAINER")
	// The phony ZUIQ shows Q, U and Z; TUN then plays the U.
	play(1, "DEQRSUZ", "G6", "ZU.Q")
	if legal, err := g.ChallengeEvent(0, 0); err != nil || legal {
		t.Fatalf("challenge: legal %v, %v", legal, err)
	}
	if err := g.PlayMove(move.NewPassMove(g.RackFor(0).TilesOn(), alph), true, 0); err != nil {
		t.Fatal(err)
	}
	play(1, "DEQRTUZ", "H6", "TU.")

	cgpStr := g.ToCGP(true)
	if !strings.Contains(cgpStr, "/QZ ") || !strings.Contains(cgpStr, "lm H6.TU(N) 3;") {
		t.Fatalf("bot CGP %q", cgpStr)
	}
	if err := e.Send("position cgp " + cgpStr); err != nil {
		t.Fatal(err)
	}
	lines, err := e.Command("go infer budget 30 top 1000", "bestmove")
	if err != nil {
		t.Fatalf("%s: %v", cgpStr, err)
	}
	var summary string
	leaves := 0
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case strings.HasPrefix(l, "info infer summary "):
			summary = l
		case len(f) > 3 && f[1] == "infer" && f[2] == "leave":
			// Five tiles kept, the Q and the Z among them.
			if len([]rune(f[3])) != 5 || !strings.Contains(f[3], "Q") || !strings.Contains(f[3], "Z") {
				t.Fatalf("%s: leave %s", cgpStr, f[3])
			}
			leaves++
		}
	}
	if !strings.Contains(summary, " kept 5 ") || !strings.Contains(summary+" ", " known 2 ") || leaves == 0 {
		t.Fatalf("%s: %q", cgpStr, lines)
	}
	t.Logf("%s: %d leaves, all with Q and Z (%s)", cgpStr, leaves, summary)
}
