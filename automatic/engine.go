package automatic

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/siuengine"
)

// ZigEnginePath is the Zig engine's binary: the zig-engine setting, or
// macondo-zig beside the running program. Empty when there is none, or
// when the engine setting is "go".
func ZigEnginePath(cfg *config.Config) string {
	if cfg.GetString(config.ConfigEngine) == "go" {
		return ""
	}
	if p := cfg.GetString(config.ConfigZigEngine); p != "" {
		return p
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	p := filepath.Join(filepath.Dir(exe), "macondo-zig")
	if _, err := os.Stat(p); err != nil {
		return ""
	}
	return p
}

// engineBotSpec is the engine's `autoplayer` spec for a bot it plays in
// its own autoplay (`gen` and its options), or false: HastyBot and the
// filtering bots, with nothing else set but thread counts.
func engineBotSpec(p AutomaticRunnerPlayer, lexicon string) (string, bool) {
	rest := p
	rest.BotCode = 0
	rest.SimThreads, rest.EndgameThreads, rest.PreendgameThreads = 0, 0, 0
	if !reflect.DeepEqual(rest, AutomaticRunnerPlayer{}) {
		return "", false
	}
	if p.BotCode == pb.BotRequest_HASTY_BOT {
		return "gen", true
	}
	opts, ok, err := bot.EngineFilterOptions(p.BotCode, lexicon)
	if err != nil || !ok {
		return "", false
	}
	return "gen " + opts, true
}

// engineAutoplay says whether the engine plays this run itself, and the
// players' specs: both bots must be ones it plays, with no openings
// sampled and no list of seeds (it deals from a master seed).
func engineAutoplay(players []AutomaticRunnerPlayer, lexicon string, detConfig *DeterministicConfig, opening OpeningConfig) ([2]string, bool) {
	var specs [2]string
	if opening.Enabled() || (detConfig != nil && len(detConfig.Seeds) > 0) {
		return specs, false
	}
	for i, p := range players {
		s, ok := engineBotSpec(p, lexicon)
		if !ok {
			return specs, false
		}
		specs[i] = s
	}
	return specs, true
}

// startEngineAutoplay plays the run in the Zig engine at enginePath
// (`autoplay ... log`) and writes the engine's rows to the same logs as
// StartCompVCompStaticGames: the per-turn log and games-<log>.
func startEngineAutoplay(ctx context.Context, cfg *config.Config, enginePath string,
	numGames int, block bool, threads int, outputFilename, lexicon, letterDistribution string,
	players []AutomaticRunnerPlayer, specs [2]string, detConfig *DeterministicConfig) error {

	gamePairs := detConfig != nil && detConfig.GamePairs
	var master uint64
	if detConfig != nil {
		master = detConfig.MasterSeed
	}
	if master == 0 {
		var err error
		if master, err = RandomMasterSeed(); err != nil {
			return err
		}
		log.Info().Uint64("seed", master).Msg("engine autoplay deals from a master seed; pass it back with -seed to replay this run")
	}
	if IsPlaying.Value() > 0 {
		return errors.New("games are already being played, please wait till complete")
	}
	eng, err := siuengine.Start(enginePath, siuengine.Options{
		DataPath:      cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       threads,
	})
	if err != nil {
		return fmt.Errorf("starting the engine: %w", err)
	}
	pnames := playerNames(players)
	setup := []string{fmt.Sprintf("position cgp %s / 0/0 0 lex %s; ld %s;",
		strings.TrimSuffix(strings.Repeat("15/", 15), "/"), lexicon, strings.ToLower(letterDistribution))}
	for i := range specs {
		setup = append(setup, fmt.Sprintf("autoplayer %d %s %s", i+1, pnames[i], specs[i]))
	}
	for _, line := range setup {
		if _, err := eng.Command(line); err != nil {
			eng.Close()
			return fmt.Errorf("engine autoplay: %s: %w", line, err)
		}
	}

	logfile, err := os.Create(outputFilename)
	if err != nil {
		eng.Close()
		return err
	}
	gamelogfile, err := os.Create(filepath.Join(filepath.Dir(outputFilename), "games-"+filepath.Base(outputFilename)))
	if err != nil {
		logfile.Close()
		eng.Close()
		return err
	}
	turns := bufio.NewWriter(logfile)
	games := bufio.NewWriter(gamelogfile)
	turns.WriteString("playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore\n")
	gheader := fmt.Sprintf("gameID,%s_score,%s_score,%s_bingos,%s_bingos,%s_turns,%s_turns,first",
		pnames[0], pnames[1], pnames[0], pnames[1], pnames[0], pnames[1])
	if gamePairs {
		gheader += ",pair,divergent"
	}
	games.WriteString(gheader + "\n")

	total := numGames
	cmd := fmt.Sprintf("autoplay games %d seed %d log threads %d", total, master, threads)
	if gamePairs {
		// numGames counts pairs, as in StartCompVCompStaticGames.
		cmd = fmt.Sprintf("autoplay games %d seed %d log threads %d pairs", 2*total, master, threads)
		log.Info().Msgf("Starting %v game pairs (%v games), %v threads, in the engine", total, 2*total, threads)
	} else {
		log.Info().Msgf("Starting %v games, %v threads, in the engine", total, threads)
	}
	CVCCounter.Set(0)
	IsPlaying.Add(1)
	run := func() error {
		defer IsPlaying.Add(-1)
		defer eng.Close()
		defer logfile.Close()
		defer gamelogfile.Close()
		err := eng.Stream(ctx, cmd, "autoplayok", func(l string) {
			if row, ok := strings.CutPrefix(l, "logturn "); ok {
				turns.WriteString(row + "\n")
			} else if row, ok := strings.CutPrefix(l, "loggame "); ok {
				games.WriteString(row + "\n")
				CVCCounter.Add(1)
			}
		})
		if ferr := errors.Join(turns.Flush(), games.Flush()); err == nil {
			err = ferr
		}
		log.Info().Int64("games", CVCCounter.Value()).Msg("engine autoplay finished")
		return err
	}
	if block {
		return run()
	}
	go func() {
		if err := run(); err != nil {
			log.Err(err).Msg("engine autoplay")
		}
	}()
	return nil
}
