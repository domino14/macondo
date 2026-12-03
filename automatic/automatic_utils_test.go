package automatic

import (
	"context"
	"encoding/csv"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"
	"github.com/rs/zerolog"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/testhelpers"
)

var DefaultConfig = config.DefaultConfig()

func TestCompVsCompStatic(t *testing.T) {
	logchan := make(chan string)
	runner := NewGameRunner(logchan, engineConfig(t))
	defer runner.Close()
	rows := 0
	done := make(chan struct{})
	go func() {
		for range logchan {
			rows++
		}
		close(done)
	}()
	err := runner.CompVsCompStatic(false)
	close(logchan)
	<-done
	if err != nil {
		t.Fatal(err)
	}
	t.Log(runner.game.Board().ToDisplayText(testhelpers.EnglishAlphabet()))
	if rows < 6 || rows > runner.game.Turn() {
		t.Errorf("%d turns, %d log rows", runner.game.Turn(), rows)
	}
}

func TestPlayerNames(t *testing.T) {
	is := is.New(t)
	is.Equal(playerNames([]AutomaticRunnerPlayer{
		{BotCode: macondo.BotRequest_HASTY_BOT},
		{BotCode: macondo.BotRequest_HASTY_BOT},
	}), []string{"HastyBot", "HastyBot1"})
	is.Equal(playerNames([]AutomaticRunnerPlayer{
		{BotCode: macondo.BotRequest_HASTY_BOT},
		{BotCode: macondo.BotRequest_HASTY_BOT},
		{BotCode: macondo.BotRequest_HASTY_BOT},
	}), []string{"HastyBot", "HastyBot1", "HastyBot2"})
	is.Equal(playerNames([]AutomaticRunnerPlayer{
		{BotCode: macondo.BotRequest_HASTY_BOT},
		{BotCode: macondo.BotRequest_NO_LEAVE_BOT},
		{BotCode: macondo.BotRequest_HASTY_BOT},
	}), []string{"HastyBot", "NoLeaveBot", "HastyBot1"})
	is.Equal(playerNames([]AutomaticRunnerPlayer{
		{BotCode: macondo.BotRequest_NO_LEAVE_BOT},
		{BotCode: macondo.BotRequest_HASTY_BOT},
		{BotCode: macondo.BotRequest_HASTY_BOT},
	}), []string{"NoLeaveBot", "HastyBot", "HastyBot1"})
	is.Equal(playerNames([]AutomaticRunnerPlayer{
		{BotCode: macondo.BotRequest_LEVEL1_COMMON_WORD_BOT},
		{BotCode: macondo.BotRequest_LEVEL3_COMMON_WORD_BOT},
	}), []string{"Level1CommonWordBot", "Level3CommonWordBot"})
}

func TestCompVCompSeries(t *testing.T) {
	is := is.New(t)
	zerolog.SetGlobalLevel(zerolog.InfoLevel)
	nGames := 400
	nThreads := 4
	cfg := engineConfig(t)
	out := filepath.Join(t.TempDir(), "testcompvcomp.txt")
	err := StartCompVCompStaticGames(
		context.Background(), cfg, nGames, true, nThreads,
		out, "NWL20", "English",
		[]AutomaticRunnerPlayer{
			{BotCode: macondo.BotRequest_HASTY_BOT},
			{BotCode: macondo.BotRequest_NO_LEAVE_BOT},
		}, &DeterministicConfig{MasterSeed: 1})

	is.NoErr(err)

	// Ensure every logged game is not corrupt
	fin, err := os.Open(filepath.Join(filepath.Dir(out), "games-testcompvcomp.txt"))
	is.NoErr(err)
	cr := csv.NewReader(fin)
	gameIDs := []string{}
	for {
		record, err := cr.Read()
		if err == io.EOF {
			break
		}
		is.NoErr(err)
		if record[0] == "gameID" {
			continue
		}
		gameIDs = append(gameIDs, record[0])
	}
	is.Equal(len(gameIDs), nGames)

	for _, gid := range gameIDs {
		f := new(strings.Builder)
		err := ExportGCG(cfg, out, "english", "NWL20", board.CrosswordGameLayout,
			gid, 1, f)
		is.NoErr(err)
	}

	// HastyBot wins about 64% of its games against NoLeaveBot: more than
	// 55% (220) of these seeded ones.
	result, err := AnalyzeLogFileData(filepath.Join(filepath.Dir(out), "games-testcompvcomp.txt"))
	is.NoErr(err)
	is.True(result.P1Wins > 220)
}
