package automatic

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/matryer/is"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

func TestParseAutoplayConfigSources(t *testing.T) {
	is := is.New(t)
	// The JSON itself.
	cfg, err := ParseAutoplayConfig(` {"numGames": 5, "player1": {"botCode": "SIMMING_BOT"}}`, nil)
	is.NoErr(err)
	is.Equal(cfg.NumGames, int32(5))
	is.Equal(cfg.Player1.BotCode, pb.BotRequest_SIMMING_BOT)
	// Players left out are there, as HastyBot.
	is.Equal(cfg.Player2.BotCode, pb.BotRequest_HASTY_BOT)

	// A file.
	path := filepath.Join(t.TempDir(), "run.json")
	is.NoErr(os.WriteFile(path, []byte(`{"lexicon": "CSW24", "gamePairs": true}`), 0o644))
	cfg, err = ParseAutoplayConfig(path, nil)
	is.NoErr(err)
	is.Equal(cfg.Lexicon, "CSW24")
	is.True(cfg.GamePairs)

	// Nothing: the defaults.
	cfg, err = ParseAutoplayConfig("", nil)
	is.NoErr(err)
	is.Equal(cfg.NumGames, int32(0))
	is.True(cfg.Player1 != nil)

	_, err = ParseAutoplayConfig(filepath.Join(t.TempDir(), "missing.json"), nil)
	is.True(err != nil)
	_, err = ParseAutoplayConfig(`{"numGames": 5,}`, nil)
	is.True(err != nil)
}

func TestParseAutoplayConfigSets(t *testing.T) {
	is := is.New(t)
	cfg, err := ParseAutoplayConfig(`{"numGames": 5, "player1": {"botCode": "SIMMING_BOT", "minSimPlies": 3}}`, []string{
		"numGames=5000",
		"experimentId=20261201",            // a string written bare, digits and all
		"player1.botCode=HASTY_BOT",        // a bot code written bare
		"player2.bot_code=SIMMING_BOT",     // snake_case, and a player not in the JSON
		"player2.inferenceTau=0.008",       // a number
		"gamePairs=true",                   // a bool
		`description="quoted, as in JSON"`, // a quoted string
		"seed=12345678901234567890",        // a uint64 past float precision
		`player2.externalEngineArgs=["--player", "Speedy Player"]`,
	})
	is.NoErr(err)
	is.Equal(cfg.NumGames, int32(5000))
	is.Equal(cfg.ExperimentId, "20261201")
	is.Equal(cfg.Player1.BotCode, pb.BotRequest_HASTY_BOT)
	is.Equal(cfg.Player1.MinSimPlies, int32(3)) // the rest of the JSON stays
	is.Equal(cfg.Player2.BotCode, pb.BotRequest_SIMMING_BOT)
	is.Equal(cfg.Player2.InferenceTau, 0.008)
	is.True(cfg.GamePairs)
	is.Equal(cfg.Description, "quoted, as in JSON")
	is.Equal(cfg.Seed, uint64(12345678901234567890))
	is.Equal(cfg.Player2.ExternalEngineArgs, []string{"--player", "Speedy Player"})

	// The last of two sets of one key wins.
	cfg, err = ParseAutoplayConfig("", []string{"threads=4", "threads=8"})
	is.NoErr(err)
	is.Equal(cfg.Threads, int32(8))
}

func TestParseAutoplayConfigErrors(t *testing.T) {
	is := is.New(t)
	for _, c := range []struct {
		json string
		sets []string
		want string
	}{
		{`{}`, []string{"numGame=5"}, "unknown key numGame"},
		{`{}`, []string{"player1.nope=5"}, "unknown key player1.nope"},
		{`{}`, []string{"numGames.x=5"}, "numGames is not an object"},
		{`{}`, []string{"numGames"}, "want <path>=<value>"},
		{`{}`, []string{"numGames=many"}, "-set"},
		{`{}`, []string{"player1.botCode=NOT_A_BOT"}, "-set"},
		{`{"player1": {"botCode": "NOT_A_BOT"}}`, nil, "parsing autoplay config"},
		{`{"player2": {"botCode": 999}}`, nil, "player2: unknown botCode 999"},
		// Seed files gave way to the master seed.
		{`{"seedFile": "seeds.txt", "deterministic": true}`, nil, "parsing autoplay config"},
	} {
		_, err := ParseAutoplayConfig(c.json, c.sets)
		is.True(err != nil)
		is.True(strings.Contains(err.Error(), c.want)) // the error names the problem
	}
}
