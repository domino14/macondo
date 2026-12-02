package automatic

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"

	"github.com/rs/zerolog/log"

	"github.com/samber/lo"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/rangefinder"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/triton"
	"github.com/domino14/word-golib/tilemapping"
)

// engineBotSpec is the engine's `autoplayer` spec for a bot it plays in
// its own autoplay, or false: HastyBot and the filtering bots (`gen` and
// its options), and the searching bots (`auto`: the elite bot's turn, each
// game's searches on one thread) with no options but their sim's depth,
// candidates and budgets, sim endgame leaves, and the inference budget;
// any of them with quick endgames. Thread counts don't matter: the engine
// plays a game on one thread. Nor do time caps: the engine's searches are
// bounded by their budgets, so that a seeded game always replays.
func engineBotSpec(p AutomaticRunnerPlayer, lexicon string) (string, bool) {
	if p.EngineSpec != "" {
		return p.EngineSpec, true
	}
	rest := p
	rest.BotCode = 0
	rest.QuickEndgamePlies, rest.QuickEndgameMargin = 0, 0
	rest.LeaveFile, rest.PEGFile = "", ""
	// An oracle is a searching bot's (its sim's); others ignore it.
	rest.OracleInference = false
	searching := isEngineSearcher(p.BotCode)
	if searching {
		rest.MinSimPlies, rest.FixedSimPlies, rest.SimPlays = 0, 0, 0
		rest.SimStopCap, rest.SimPlayCap = 0, 0
		rest.NoSimEndgameLeaves = false
		// Bounded by leaves, a read doesn't look at the clock.
		rest.InferenceBudget = 0
		rest.InferenceTau, rest.InferenceTauCap, rest.InferenceSimIters = 0, 0, 0
	}
	if !reflect.DeepEqual(rest, AutomaticRunnerPlayer{}) {
		return "", false
	}
	switch {
	case searching:
		return engineSearchSpec(p) + engineValuesSpec(p) + engineQuickSpec(p), true
	case p.BotCode == pb.BotRequest_HASTY_BOT:
		return "gen" + engineValuesSpec(p) + engineQuickSpec(p), true
	case p.BotCode == pb.BotRequest_RANDOM_BOT_WITH_TEMPERATURE:
		// A softmax at temperature 1 over the best 50 while more than 60
		// tiles are in the bag (BotTurnPlayer.BestPlay); seeded in the
		// engine, where Macondo's draws can't be replayed.
		return "gen random 1 60" + engineValuesSpec(p) + engineQuickSpec(p), true
	case p.BotCode == pb.BotRequest_NO_LEAVE_BOT:
		// Score and the opening and endgame adjustments alone: no leave
		// file or pre-endgame table changes it.
		return "gen noleave" + engineQuickSpec(p), true
	}
	opts, ok, err := bot.EngineBotOptions(p.BotCode, lexicon)
	if err != nil || !ok {
		return "", false
	}
	return "gen " + opts + engineValuesSpec(p) + engineQuickSpec(p), true
}

// engineMLSpec is the ML bot's (FAST_ML_BOT's) `autoplayer` spec: `ml`
// with its net, the lexicon's variant of the player's model (or the
// configured one): on Triton (triton-use-triton) one the server has, else
// a file, made available here first, since the engine never downloads
// one. MACONDO_ML_TOPN and MACONDO_ML_DECIDED_THRESHOLD become its
// `candidates` and `decided`. Not ok when the player has settings the
// engine's ML bot doesn't take.
func engineMLSpec(cfg *config.Config, p AutomaticRunnerPlayer, lexicon, letterDist string) (string, bool, error) {
	if p.BotCode != pb.BotRequest_FAST_ML_BOT {
		return "", false, nil
	}
	rest := p
	rest.BotCode, rest.TritonModel = 0, ""
	rest.QuickEndgamePlies, rest.QuickEndgameMargin = 0, 0
	rest.LeaveFile, rest.PEGFile = "", ""
	if !reflect.DeepEqual(rest, AutomaticRunnerPlayer{}) {
		return "", false, nil
	}
	ld, err := tilemapping.GetDistribution(cfg.WGLConfig(), letterDist)
	if err != nil {
		return "", false, err
	}
	base := p.TritonModel
	if base == "" {
		base = cfg.GetString(config.ConfigTritonModelName)
	}
	server := ""
	if cfg.GetBool(config.ConfigTritonUseTriton) {
		server = triton.HTTPBase(cfg.GetString(config.ConfigTritonHTTPURL))
	}
	name, err := game.ResolveMLModelOn(cfg, base, lexicon, ld, server)
	if err != nil {
		return "", false, err
	}
	if server == "" {
		if err := game.EnsureMLModel(cfg, name, lexicon); err != nil {
			return "", false, fmt.Errorf("model %s: %w", name, err)
		}
	}
	spec := "ml model " + name
	if v := os.Getenv("MACONDO_ML_TOPN"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 {
			spec += fmt.Sprintf(" candidates %d", n)
		}
	}
	if v := os.Getenv("MACONDO_ML_DECIDED_THRESHOLD"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 && f <= 1 {
			spec += " decided " + strconv.FormatFloat(f, 'g', -1, 64)
		}
	}
	return spec + engineValuesSpec(p) + engineQuickSpec(p), true, nil
}

// engineSpecFor is a player's `autoplayer` spec, the ML bot's included
// (engineMLSpec), or not ok if the engine doesn't play it.
func engineSpecFor(cfg *config.Config, p AutomaticRunnerPlayer, lexicon, letterDist string) (string, bool, error) {
	if p.BotCode == pb.BotRequest_FAST_ML_BOT && p.EngineSpec == "" {
		return engineMLSpec(cfg, p, lexicon, letterDist)
	}
	s, ok := engineBotSpec(p, lexicon)
	return s, ok, nil
}

// engineMLOptions are the engine's settings for running a value net: on
// Triton (triton-use-triton), its HTTP address, compression and the
// models' version (empty: the server's latest), else ONNX Runtime's
// library and threads and the models' version.
func engineMLOptions(cfg *config.Config) [][2]string {
	if cfg.GetBool(config.ConfigTritonUseTriton) {
		compression := cfg.GetString(config.ConfigTritonGRPCCompression)
		if compression != "gzip" {
			compression = "none"
		}
		return [][2]string{
			{"TritonUrl", triton.HTTPBase(cfg.GetString(config.ConfigTritonHTTPURL))},
			{"TritonCompression", compression},
			{"ModelVersion", cfg.GetString(config.ConfigTritonModelVersion)},
		}
	}
	var o [][2]string
	if lib := cfg.GetString(config.ConfigOnnxRuntimeLib); lib != "" {
		o = append(o, [2]string{"OnnxRuntimeLib", lib})
	}
	if n := cfg.GetInt(config.ConfigOnnxThreads); n > 0 {
		o = append(o, [2]string{"OnnxThreads", strconv.Itoa(n)})
	}
	return append(o, [2]string{"ModelVersion", game.MLModelVersion(cfg)})
}

// engineValuesSpec is a bot's own leave file and pre-endgame table as
// `autoplayer` options, with a leading space.
func engineValuesSpec(p AutomaticRunnerPlayer) string {
	s := ""
	if p.LeaveFile != "" {
		s += " leavefile " + p.LeaveFile
	}
	if p.PEGFile != "" {
		s += " pegfile " + p.PEGFile
	}
	return s
}

// engineQuickSpec is a bot's quick endgames as `autoplayer` options, with a
// leading space; none for a bot that solves its endgames, which Macondo's
// bots don't search quickly either.
func engineQuickSpec(p AutomaticRunnerPlayer) string {
	if p.QuickEndgamePlies <= 0 || bot.HasEndgame(p.BotCode) {
		return ""
	}
	s := fmt.Sprintf(" quick %d", p.QuickEndgamePlies)
	if p.QuickEndgameMargin > 0 {
		s += fmt.Sprintf(" quickmargin %d", p.QuickEndgameMargin)
	}
	return s
}

// isEngineSearcher: the bots the engine's `autoplayer ... auto` plays, the
// elite bot with its searches.
func isEngineSearcher(bc pb.BotRequest_BotCode) bool {
	return bot.HasSimming(bc) || bot.HasEndgame(bc) || bot.HasPreendgame(bc)
}

// A searching bot's sim caps when its settings name none: rollouts per play,
// and the leading play's rollouts after which the sim settles for it.
const (
	botSimCap     = 1000
	botSimBestCap = 10000
)

// engineSearchSpec is a searching bot's `autoplayer` spec: which of the
// sim, endgame and pre-endgame searches it has, and the elite bot's
// settings (ai/bot/elite.go) as the player overrides them.
func engineSearchSpec(p AutomaticRunnerPlayer) string {
	bc := p.BotCode
	on := func(b bool) int {
		if b {
			return 1
		}
		return 0
	}
	parts := []string{"auto",
		fmt.Sprintf("sim %d endgame %d peg %d", on(bot.HasSimming(bc)), on(bot.HasEndgame(bc)), on(bot.HasPreendgame(bc)))}
	if p.FixedSimPlies > 0 {
		parts = append(parts, fmt.Sprintf("depth %d", p.FixedSimPlies))
	}
	if p.MinSimPlies > 0 {
		parts = append(parts, fmt.Sprintf("minplies %d", p.MinSimPlies))
	}
	if p.SimPlays > 0 {
		parts = append(parts, fmt.Sprintf("candidates %d", p.SimPlays))
	}
	if bot.HasSimming(bc) {
		// The sim's caps, named rather than left to the engine's defaults:
		// the bot's budget per play (1000) and the leading play's rollouts
		// after which it settles (10000; negative none, the engine's 0).
		simCap, bestCap := p.SimStopCap, p.SimPlayCap
		if simCap <= 0 {
			simCap = botSimCap
		}
		switch {
		case bestCap == 0:
			bestCap = botSimBestCap
		case bestCap < 0:
			bestCap = 0
		}
		parts = append(parts, fmt.Sprintf("cap %d bestcap %d", simCap, bestCap))
	}
	if p.NoSimEndgameLeaves {
		parts = append(parts, "leaves 0")
	}
	if p.OracleInference && bot.HasSimming(bc) {
		parts = append(parts, "oracle")
	}
	if bot.HasInfer(bc) {
		// What a pair's reads are bounded by in Macondo's autoplay when no
		// budget is given (rangefinder.DefaultPairedInferenceBudget).
		budget := p.InferenceBudget
		if budget <= 0 {
			budget = rangefinder.DefaultPairedInferenceBudget
		}
		parts = append(parts, fmt.Sprintf("inferbudget %d", budget))
		// The read's temperature pinned, its cap (0 the default 0.1,
		// negative none: the engine's 0), a mini-sim's iterations.
		if p.InferenceTau > 0 {
			parts = append(parts, "infertau "+strconv.FormatFloat(p.InferenceTau, 'g', -1, 64))
		}
		switch {
		case p.InferenceTauCap > 0:
			parts = append(parts, "infertaucap "+strconv.FormatFloat(p.InferenceTauCap, 'g', -1, 64))
		case p.InferenceTauCap < 0:
			parts = append(parts, "infertaucap 0")
		}
		if p.InferenceSimIters > 0 {
			parts = append(parts, fmt.Sprintf("inferiterations %d", p.InferenceSimIters))
		}
	}
	return strings.Join(parts, " ")
}

// engineAutoplay says whether the engine plays this run itself, and the
// players' specs: both bots must be ones it plays.
func engineAutoplay(cfg *config.Config, players []AutomaticRunnerPlayer, lexicon, letterDist string) ([2]string, bool, error) {
	var specs [2]string
	for i, p := range players {
		s, ok, err := engineSpecFor(cfg, p, lexicon, letterDist)
		if err != nil || !ok {
			return specs, false, err
		}
		specs[i] = s
	}
	return specs, true, nil
}

// startEngineAutoplay plays the run in the Zig engine at enginePath
// (`autoplay ... log`) and writes the engine's rows to the same logs as
// StartCompVCompStaticGames: the per-turn log and games-<log>.
func startEngineAutoplay(ctx context.Context, cfg *config.Config, enginePath string,
	numGames int, block bool, threads int, outputFilename, lexicon, letterDistribution string,
	players []AutomaticRunnerPlayer, specs [2]string, detConfig *DeterministicConfig, opening OpeningConfig,
	gameHashMB int) error {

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
		log.Info().Uint64("seed", master).Msg("engine autoplay deals from a master seed; pass it back with -set seed=<seed> to replay this run")
	}
	if IsPlaying.Value() > 0 {
		return errors.New("games are already being played, please wait till complete")
	}
	eng, err := siuengine.Start(enginePath, siuengine.Options{
		DataPath:      cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       threads,
		Other:         engineMLOptions(cfg),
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
	theader := "playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore"
	if lo.SomeBy(players, func(p AutomaticRunnerPlayer) bool { return bot.HasInfer(p.BotCode) }) {
		theader += InferenceLogColumns
	}
	if opening.Enabled() {
		theader += ",openingplies"
	}
	turns.WriteString(theader + "\n")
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
	if gameHashMB > 0 {
		cmd += fmt.Sprintf(" gamehash %d", gameHashMB)
	}
	if opening.Enabled() {
		cmd += fmt.Sprintf(" openings %s %s %d %s", engineFloat(opening.Mean), engineFloat(opening.Temperature),
			max(opening.TopN, 0), engineFloat(opening.UniformProb))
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

// engineFloat is x as the engine reads it back exactly.
func engineFloat(x float64) string {
	return strconv.FormatFloat(x, 'g', -1, 64)
}

// The least endgame table the engine makes, in MB (2^24 entries).
const minEngineTableMB = 256

// checkEngineTables refuses a run whose searching bots' endgame tables, one
// for each game at once of perGameMB (minEngineTableMB when 0), would take
// more than endgame-hash. A run of static bots makes none.
func checkEngineTables(cfg *config.Config, players []AutomaticRunnerPlayer, threads, perGameMB int) error {
	searching := false
	for _, p := range players {
		searching = searching || isEngineSearcher(p.BotCode)
	}
	if !searching {
		return nil
	}
	perGameMB = max(perGameMB, minEngineTableMB)
	budget, _ := cfg.EndgameHashMB()
	if threads*perGameMB <= budget {
		return nil
	}
	return fmt.Errorf("%d games at once, each with a %d MB endgame table, need %d MB, more than endgame-hash (%d MB): "+
		"play fewer at once (-set threads=%d) or raise endgame-hash (`set endgame-hash` in the shell, or MACONDO_ENDGAME_HASH)",
		threads, perGameMB, threads*perGameMB, budget, max(1, budget/perGameMB))
}
