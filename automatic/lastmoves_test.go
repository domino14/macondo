package automatic

import (
	"testing"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// The moves the runner tells the bots are the game's, each its own: a
// move generator hands back the same move object turn after turn, so
// keeping its pointer left every earlier move of a bot showing its latest,
// and the value net's count of the opponent's turns since their last bingo
// (game.MLTurnsSinceLastOppBingo) was wrong on half the turns.
func TestRunnerLastMovesAreTheGames(t *testing.T) {
	runner := NewGameRunner(nil, DefaultConfig)
	if err := runner.Init([]AutomaticRunnerPlayer{{BotCode: pb.BotRequest_HASTY_BOT}, {BotCode: pb.BotRequest_HASTY_BOT}}); err != nil {
		t.Fatal(err)
	}
	turns, bingos := 0, 0
	for gi := range 10 {
		runner.StartGameWithSeed(gi, [32]byte{byte(gi), 7})
		for runner.game.Playing() == pb.PlayState_PLAYING {
			p := runner.game.PlayerOnTurn()
			told := game.MLTurnsSinceLastOppBingo(runner.aiplayers[p].(*bot.BotTurnPlayer).LastMoves())
			want, known := runner.game.MLTurnsSinceOppBingo()
			if !known {
				t.Fatalf("game %d turn %d: the count isn't known from a whole game's record", gi, runner.game.Turn())
			}
			if told != want {
				t.Fatalf("game %d turn %d: the bot is told the opponent's last bingo was %d turns ago, the game's record says %d",
					gi, runner.game.Turn(), told, want)
			}
			if err := runner.PlayBestTurn(p, true); err != nil {
				t.Fatal(err)
			}
			turns++
			if h := runner.game.History().Events; h[len(h)-1].IsBingo {
				bingos++
			}
		}
	}
	if bingos == 0 {
		t.Fatalf("no bingo in %d turns: nothing tested", turns)
	}
}
