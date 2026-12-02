package shell

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"html/template"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/endgame/negamax"
	"github.com/domino14/macondo/equity"
	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/montecarlo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/movegen"
	"github.com/domino14/macondo/preendgame"
	"github.com/domino14/macondo/rangefinder"
	"github.com/domino14/macondo/triton"
	wmppkg "github.com/domino14/macondo/wmp"
)

// defaultEndgamePlies is the default depth for `endgame`. This is a single
// deliberate solve where the point is a proven answer, so it does not follow
// the pre-endgame default down.
const defaultEndgamePlies = 4

// defaultPEGEndgamePlies is the default depth of each endgame solved inside
// `peg`. Lower than defaultEndgamePlies: the pre-endgame runs one endgame per
// candidate play per tile draw and only needs to know who wins, and the endgame
// solver now plays the game out greedily past its ply limit instead of
// reporting the spread as it stands, so shallow searches are much closer to
// correct than the depth suggests.
const defaultPEGEndgamePlies = 3

//go:embed render_template.html
var renderTemplateHTML string

// RenderTemplateData holds all data passed to the 3D render template
type RenderTemplateData struct {
	FEN            string
	Rack           string
	RemainingTiles template.JS // JSON of remaining tiles
	TileColor      string
	BoardColor     string
	Player0Name    string
	Player1Name    string
	Player0Score   int
	Player1Score   int
	Heatmap        template.JS // JSON of heatmap data
	HeatmapActive  bool        // Whether heatmap mode is active
	HeatmapPlay    string      // The play being analyzed for heatmap
	HeatmapPly     int         // The ply index for heatmap
	PlayerOnTurn   int         // 0 or 1 - which player is on turn
	LastPlay       string      // Last play summary
	AlphabetScores template.JS // JSON map of letter → score for the current alphabet
	BoardLayout    template.JS // JSON array of strings, one per row, using bonus square symbols
	BoardDimension int         // Board size (15 for standard, 21 for super)
}

type Response struct {
	message string
}

type CmdOptions map[string][]string

func (c CmdOptions) String(key string) string {
	v := c[key]
	if len(v) > 0 {
		return v[0]
	}
	return ""
}

func (c CmdOptions) Int(key string) (int, error) {
	v := c[key]
	if len(v) == 0 {
		return 0, errors.New(key + " not found in options")
	}
	return strconv.Atoi(v[0])
}
func (c CmdOptions) Float(key string) (float64, error) {
	v := c[key]
	if len(v) == 0 {
		return 0, errors.New(key + " not found in options")
	}
	return strconv.ParseFloat(v[0], 64)
}

func (c CmdOptions) IntDefault(key string, defaultI int) (int, error) {
	v := c[key]
	if len(v) == 0 {
		return defaultI, nil
	}
	return strconv.Atoi(v[0])
}

func (c CmdOptions) Bool(key string) bool {
	v := c[key]
	if len(v) == 0 {
		return false
	}
	return strings.ToLower(v[0]) == "true"
}

func (c CmdOptions) BoolDefault(key string, def bool) (bool, error) {
	v := c[key]
	if len(v) == 0 {
		return def, nil
	}
	s := strings.ToLower(v[0])
	if s == "true" {
		return true, nil
	} else if s == "false" {
		return false, nil
	}
	return def, fmt.Errorf("invalid bool value %q for -%s (use true or false)", v[0], key)
}

func (c CmdOptions) StringArray(key string) []string {
	return c[key]
}

func msg(message string) *Response {
	return &Response{message: message}
}

func (sc *ShellController) set(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return msg(sc.ToDisplayTextWithConfig()), nil
	}
	opt := cmd.args[0]
	if len(cmd.args) == 1 {
		ok, val := sc.options.Show(opt)
		if !ok {
			// Try showing config option
			ok, val = sc.ShowConfig(opt)
		}
		return msg(val), nil
	}
	values := cmd.args[1:]
	ret, err := sc.Set(opt, values)
	if err != nil {
		return nil, err
	}
	return msg("set " + opt + " to " + ret), nil
}

func (sc *ShellController) setConfig(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil || len(cmd.args) < 2 {
		return nil, errors.New("usage: setconfig <key> <value>")
	}

	key := cmd.args[0]
	value := cmd.args[1]

	// Set the configuration value
	sc.config.Set(key, value)

	// Save the configuration to file
	err := sc.config.Write()
	if err != nil {
		return nil, fmt.Errorf("failed to save config: %w", err)
	}

	return msg(fmt.Sprintf("set config %s to %s and saved to file", key, value)), nil
}

func (sc *ShellController) gid(cmd *shellcmd) (*Response, error) {
	if sc.game == nil {
		return nil, errors.New("no currently loaded game")
	}
	gid := sc.game.History().Uid
	if gid != "" {
		idauth := sc.game.History().IdAuth
		fullID := strings.TrimSpace(idauth + " " + gid)
		return msg(fullID), nil
	}
	return nil, errors.New("no ID set for this game")
}

func (sc *ShellController) newGame(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	players := []*pb.PlayerInfo{
		{Nickname: "arcadio", RealName: "José Arcadio Buendía"},
		{Nickname: "úrsula", RealName: "Úrsula Iguarán Buendía"},
	}
	if frand.Intn(2) == 1 {
		players[0], players[1] = players[1], players[0]
	}

	opts := sc.options.GameOptions
	leavesFile := ""
	if opts.BoardLayoutName == board.SuperCrosswordGameLayout {
		leavesFile = "super-leaves.klv2"
	}

	conf := &bot.BotConfig{Config: *sc.config, LeavesFile: leavesFile}

	g, err := bot.NewBotTurnPlayer(conf, &opts, players, pb.BotRequest_HASTY_BOT)
	if err != nil {
		return nil, err
	}
	sc.game = g
	err = sc.initGameDataStructures()
	if err != nil {
		return nil, err
	}
	sc.curTurnNum = 0
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) solving() bool {
	return (sc.endgameSolver != nil && sc.endgameSolver.IsSolving()) ||
		(sc.preendgameSolver != nil && sc.preendgameSolver.IsSolving()) ||
		(sc.simmer != nil && sc.simmer.IsSimming()) ||
		sc.simRunning() ||
		(sc.rangefinder != nil && sc.rangefinder.IsBusy()) ||
		sc.botBusy
}

func (sc *ShellController) load(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return nil, errors.New("need arguments for load")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}

	if cmd.args[0] == "cgp" {
		if len(cmd.args) < 2 {
			return nil, errors.New("need to provide a cgp string")
		}
		cgpStr := strings.Join(cmd.args[1:], " ")
		err := sc.loadCGP(cgpStr)
		if err != nil {
			return nil, err
		}
		sc.gameSource = "" // CGP positions have no persistent identifier

	} else {
		err := sc.loadGCG(cmd.args)
		if err != nil {
			return nil, err
		}
	}
	sc.curTurnNum = 0
	// Initialize a fresh variation tree for the newly loaded game
	sc.initializeVariationTree()
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) unload(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	sc.game = nil
	sc.gameSource = ""
	return msg("No active game."), nil
}

func (sc *ShellController) show(cmd *shellcmd) (*Response, error) {
	output := sc.game.ToDisplayText()

	// Add variation info
	if sc.currentVariation != nil {
		varLabel := "main line"
		if sc.currentVariation.variationID != 0 {
			varLabel = fmt.Sprintf("Variation %d", sc.currentVariation.variationID)
		}
		output += fmt.Sprintf("\n[%s, turn %d]", varLabel, sc.curTurnNum)
	}

	return msg(output), nil
}

// list shows the whole move list, or with a number its first that many.
func (sc *ShellController) list(cmd *shellcmd) (*Response, error) {
	limit := 0
	if len(cmd.args) > 0 {
		var err error
		limit, err = strconv.Atoi(cmd.args[0])
		if err != nil || limit <= 0 {
			return nil, fmt.Errorf("list takes a number of plays to show, not %q", cmd.args[0])
		}
	}
	if len(sc.curPlayList) == 0 {
		return msg("The move list is empty; `gen` makes one."), nil
	}
	return msg(sc.displayMoveList(limit)), nil
}

func (sc *ShellController) next(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	err := sc.setToTurn(sc.curTurnNum + 1)
	if err != nil {
		return nil, err
	}
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) last(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	err := sc.setToTurn(len(sc.game.History().Events))
	if err != nil {
		return nil, err
	}
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) prev(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	err := sc.setToTurn(sc.curTurnNum - 1)
	if err != nil {
		return nil, err
	}
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) name(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) < 3 {
		return nil, errors.New("need 3 arguments for name")
	}
	if sc.game == nil {
		return nil, errors.New("no game is loaded")
	}
	p, err := strconv.Atoi(cmd.args[0])
	if err != nil {
		return nil, err
	}
	p -= 1
	if p < 0 || p >= len(sc.game.History().Players) {
		return nil, errors.New("player index not in range")
	}
	err = sc.game.RenamePlayer(p, &pb.PlayerInfo{
		Nickname: cmd.args[1],
		RealName: strings.Join(cmd.args[2:], " "),
	})
	if err != nil {
		return nil, err
	}

	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) note(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) < 1 {
		return nil, errors.New("need at least one argument for note")
	}
	if sc.game == nil {
		return nil, errors.New("no game is loaded")
	}
	if sc.game.Turn() == 0 {
		return nil, errors.New("there must be at least one turn that has been played")
	}
	note := strings.Join(cmd.args, " ")
	err := sc.game.AddNote(note)
	if err != nil {
		return nil, err
	}
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) turn(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return nil, errors.New("need argument for turn")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}
	t, err := strconv.Atoi(cmd.args[0])
	if err != nil {
		return nil, err
	}
	err = sc.setToTurn(t)
	if err != nil {
		return nil, err
	}
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) rack(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return nil, errors.New("need argument for rack")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}
	rack := cmd.args[0]
	err := sc.addRack(strings.ToUpper(rack))
	if err != nil {
		return nil, err
	}
	return msg(sc.game.ToDisplayText()), nil
}

func (sc *ShellController) gameState(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	if sc.game == nil {
		return nil, errors.New("no game is loaded")
	}
	inbag := sc.game.Bag().TilesRemaining()
	onopprack := sc.game.RackFor(sc.game.NextPlayer()).NumTiles()
	rack := sc.game.RackFor(sc.game.PlayerOnTurn()).TilesOn().UserVisible(sc.game.Alphabet())
	spread := sc.game.CurrentSpread()

	var spreadFriendly string
	if spread == 0 {
		spreadFriendly = "The game is tied."
	} else if spread > 0 {
		spreadFriendly = fmt.Sprintf("We are ahead by %d points.", spread)
	} else {
		spreadFriendly = fmt.Sprintf("We are behind by %d points.", -spread)
	}
	var bagStats string

	vowels := 0
	consonants := 0
	blanks := 0
	powerTiles := ""

	if inbag > 0 {
		bagTiles := sc.game.Bag().Peek()
		oppTiles := sc.game.RackFor(sc.game.NextPlayer()).TilesOn()
		ld := sc.game.Bag().LetterDistribution()

		combined := append(bagTiles, oppTiles...)
		for i := range combined {
			tile := combined[i]
			if tile.IsVowel(ld) {
				vowels++
			} else if tile == 0 {
				blanks++
			} else {
				consonants++
			}
			if ld.Score(tile) > 5 || tile == 0 || tile.UserVisible(ld.TileMapping(), false) == "S" {
				powerTiles += fmt.Sprintf("%s ", tile.UserVisible(ld.TileMapping(), false))
			}
		}

		bagStats = fmt.Sprintf(" In the bag: %d vowels, %d consonants, %d blanks.", vowels, consonants, blanks)
		if powerTiles != "" {
			bagStats += fmt.Sprintf(" Unseen power tiles: %s", powerTiles)
		}
	}

	return msg(fmt.Sprintf("Our rack is %s and there are %d tiles unseen to us (so %d in our opponent's rack, and %d in the bag). %s%s",
		rack, inbag+int(onopprack), onopprack,
		inbag, spreadFriendly, bagStats)), nil

}

// defaultGenPlays is how many plays `gen` makes when it is not told, and so
// how many a sim after a bare `gen` compares.
const defaultGenPlays = 100

func (sc *ShellController) generate(cmd *shellcmd) (*Response, error) {
	var numPlays int
	var err error

	if sc.game == nil {
		return nil, errors.New("please load or create a game first")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}

	// A bare `gen` makes enough plays for a sim and shows the top of the
	// list; a `gen` told how many shows what it was asked for.
	preview := 0
	if cmd.args == nil {
		numPlays = defaultGenPlays
		preview = moveListPreview
	} else {
		numPlays, err = strconv.Atoi(cmd.args[0])
		if err != nil {
			return nil, err
		}
	}
	if err := sc.genMoves(numPlays); err != nil {
		return nil, err
	}
	return msg(sc.displayMoveList(preview)), nil
}

func (sc *ShellController) autoplay(cmd *shellcmd) (*Response, error) {
	return nil, sc.handleAutoplay(cmd.args, cmd.options)
}

func (sc *ShellController) sim(cmd *shellcmd) (*Response, error) {
	return sc.handleSim(cmd.args, cmd.options)
}

func (sc *ShellController) add(cmd *shellcmd) (*Response, error) {
	return nil, sc.addPlay(cmd.args)
}

func (sc *ShellController) commit(cmd *shellcmd) (*Response, error) {
	return nil, sc.commitPlay(cmd.args, cmd.options)
}

func (sc *ShellController) variation(cmd *shellcmd) (*Response, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first")
	}

	if len(cmd.args) == 0 {
		// Default to "var list"
		return sc.variationList()
	}

	subcommand := cmd.args[0]
	switch subcommand {
	case "list", "ls":
		return sc.variationList()
	case "info":
		return sc.variationInfo()
	case "delete", "del", "rm":
		if len(cmd.args) < 2 {
			return nil, errors.New("var delete requires a variation ID")
		}
		return sc.variationDelete(cmd.args[1])
	case "promote":
		if len(cmd.args) < 2 {
			return nil, errors.New("var promote requires a variation ID")
		}
		return sc.variationPromote(cmd.args[1])
	case "main":
		return sc.variationSwitch(0)
	default:
		// Try to parse as variation ID
		varID, err := strconv.Atoi(subcommand)
		if err != nil {
			return nil, fmt.Errorf("unknown variation subcommand or invalid ID: %s", subcommand)
		}
		return sc.variationSwitch(varID)
	}
}

func (sc *ShellController) eliteplay(cmd *shellcmd) (*Response, error) {
	return nil, sc.commitAIMove()
}

func (sc *ShellController) hastyplay(cmd *shellcmd) (*Response, error) {
	return nil, sc.commitHastyMove()
}

func (sc *ShellController) selftest(cmd *shellcmd) (*Response, error) {
	_, err := sc.newGame(cmd)
	if err != nil {
		return nil, err
	}
	for sc.IsPlaying() {
		m, err := sc.engineAuto(eliteBotShellTimeout)
		if err != nil {
			return nil, err
		}
		if err := sc.commitMove(m); err != nil {
			return nil, err
		}
	}
	return nil, nil
}

func (sc *ShellController) challenge(cmd *shellcmd) (*Response, error) {
	if sc.solving() {
		return nil, errMacondoSolving
	}
	fields := cmd.args

	if len(fields) > 0 {
		addlBonus, err := strconv.Atoi(fields[0])
		if err != nil {
			return nil, err
		}
		// Set it to single to have a base bonus of 0, and add passed-in bonus.
		sc.game.SetChallengeRule(pb.ChallengeRule_SINGLE)
		_, err = sc.game.ChallengeEvent(addlBonus, 0)
		if err != nil {
			return nil, err
		}
		sc.game.SetChallengeRule(pb.ChallengeRule_DOUBLE)
	} else {
		// Do double-challenge.
		_, err := sc.game.ChallengeEvent(0, 0)
		if err != nil {
			return nil, err
		}
	}
	sc.curTurnNum = sc.game.Turn()
	return msg(sc.game.ToDisplayText()), nil
}

// endgameParams holds parsed parameters for endgame solving
type endgameParams struct {
	plies      int
	maxtime    float64 // seconds; 0 is no limit
	maxthreads int
	enableFW   bool // first-win optimization
}

// The quick endgame (`endgame -quick`) is the search the bots use for
// endgames they do not solve (bot.QuickEndgameSearch).
const (
	quickEndgamePlies   = 2
	quickEndgameMaxTime = 0.25 // seconds, when -maxtime is not given
)

// endgameMaxTime reads -maxtime, in seconds; fractions are allowed.
func endgameMaxTime(cmd *shellcmd, def float64) (float64, error) {
	if len(cmd.options["maxtime"]) == 0 {
		return def, nil
	}
	t, err := cmd.options.Float("maxtime")
	if err != nil {
		return 0, err
	}
	if t < 0 {
		return 0, errors.New("maxtime cannot be negative")
	}
	return t, nil
}

// endgameQuick runs the bots' quick endgame search on the position and
// reports what it found.
func (sc *ShellController) endgameQuick(cmd *shellcmd) (*Response, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}
	plies, err := cmd.options.IntDefault("plies", quickEndgamePlies)
	if err != nil {
		return nil, err
	}
	maxtime, err := endgameMaxTime(cmd, quickEndgameMaxTime)
	if err != nil {
		return nil, err
	}
	if maxtime == 0 {
		maxtime = quickEndgameMaxTime
	}
	sc.showMessage(fmt.Sprintf("quick endgame: plies %v, maxtime %v", plies, maxtime))
	start := time.Now()
	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(maxtime*float64(time.Second)))
	defer cancel()
	val, seq, err := bot.QuickEndgameSearch(ctx, sc.game.Game, plies)
	elapsed := time.Since(start)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return nil, fmt.Errorf("the quick endgame did not finish in %v seconds; "+
				"a bot would play its static move here", maxtime)
		}
		return nil, err
	}
	if len(seq) == 0 {
		return nil, errors.New("the quick endgame found no move")
	}
	var result strings.Builder
	fmt.Fprintf(&result, "Quick endgame, as the bots play it: %d plies, then greedy play "+
		"to the end; it looks only for the result. (%.1f ms)\n",
		plies, float64(elapsed.Microseconds())/1000)
	final := int(val) + sc.game.CurrentSpread()
	switch {
	case final > 0:
		result.WriteString("It sees a win.\n")
	case final < 0:
		result.WriteString("It sees no win.\n")
	default:
		result.WriteString("It sees a tie.\n")
	}
	fmt.Fprintf(&result, "Best move: %s\n", seq[0].ShortDescription())
	result.WriteString("Sequence it found (moves past the search depth are greedy):\n")
	for i, m := range seq {
		fmt.Fprintf(&result, "%d) %s (%d)\n", i+1, m.ShortDescription(), m.Score())
	}
	return msg(result.String()), nil
}

// endgamePrepare parses options and initializes the endgame solver.
// Returns the params needed for running.
func (sc *ShellController) endgamePrepare(cmd *shellcmd) (*endgameParams, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}

	var err error
	params := &endgameParams{
		maxthreads: runtime.NumCPU(),
	}

	if params.plies, err = cmd.options.IntDefault("plies", defaultEndgamePlies); err != nil {
		return nil, err
	}
	if params.maxtime, err = endgameMaxTime(cmd, 0); err != nil {
		return nil, err
	}
	if params.maxthreads, err = cmd.options.IntDefault("threads", params.maxthreads); err != nil {
		return nil, err
	}
	multipleVars, err := cmd.options.IntDefault("multiple-vars", 1)
	if err != nil {
		return nil, err
	}
	parallelAlgo := cmd.options.String("parallel-algo")
	if parallelAlgo == "" {
		parallelAlgo = negamax.ParallelAlgoAuto
	}
	disableID := cmd.options.Bool("disable-id")
	disableTT := cmd.options.Bool("disable-tt")
	params.enableFW = cmd.options.Bool("first-win-optim")
	preventSR := cmd.options.Bool("prevent-slowroll")
	disableNegascout := cmd.options.Bool("disable-negascout")
	nullWindow := cmd.options.Bool("null-window")
	useHeuristics, err := cmd.options.BoolDefault("heuristics", true)
	if err != nil {
		return nil, err
	}
	// clear out the last value of this endgame node; gc should delete the tree.
	sc.endgameSolver = new(negamax.Solver)

	if cmd.options.Bool("log") {
		sc.endgameLogFile, err = os.Create(EndgameLog)
		if err != nil {
			return nil, err
		}
		sc.endgameSolver.SetLogStream(sc.endgameLogFile)
		sc.showMessage("endgame will log to " + EndgameLog)
	}

	sc.showMessage(fmt.Sprintf(
		"plies %v, maxtime %v, threads %v",
		params.plies, params.maxtime, params.maxthreads))

	sc.game.SetBackupMode(game.SimulationMode)

	sc.endgameCtx, sc.endgameCancel = context.WithCancel(context.Background())
	if params.maxtime > 0 {
		sc.endgameCtx, sc.endgameCancel = context.WithTimeout(sc.endgameCtx, time.Duration(params.maxtime*float64(time.Second)))
	}

	gd, err := kwg.GetKWG(sc.game.Config().WGLConfig(), sc.game.LexiconName(), kwg.WithDistribution(sc.game.Rules().LetterDistributionName()))
	if err != nil {
		return nil, err
	}

	mg := movegen.NewGordonGenerator(gd, sc.game.Board(), sc.game.Bag().LetterDistribution())

	err = sc.endgameSolver.Init(mg, sc.game.Game)
	if err != nil {
		return nil, err
	}

	sc.endgameSolver.SetIterativeDeepening(!disableID)
	sc.endgameSolver.SetTranspositionTableOptim(!disableTT)
	sc.endgameSolver.SetThreads(params.maxthreads)
	if err = sc.endgameSolver.SetParallelAlgorithm(parallelAlgo); err != nil {
		return nil, err
	}
	sc.endgameSolver.SetFirstWinOptim(params.enableFW)
	sc.endgameSolver.SetNullWindowOptim(nullWindow)
	sc.endgameSolver.SetSolveMultipleVariations(multipleVars)
	sc.endgameSolver.SetPreventSlowroll(preventSR)
	sc.endgameSolver.SetNegascoutOptim(!disableNegascout)
	sc.endgameSolver.SetUseHeuristics(useHeuristics)

	alsoSolveVarStr := cmd.options.String("also-solve-var")
	if alsoSolveVarStr != "" {
		m, err := sc.game.ParseMove(sc.game.PlayerOnTurn(), sc.options.lowercaseMoves,
			strings.Fields(alsoSolveVarStr), false)
		if err != nil {
			return nil, err
		}
		sc.endgameSolver.SetAlsoSolveMove(m)
	}

	return params, nil
}

// endgameRunSync runs the endgame solver synchronously and returns the result.
func (sc *ShellController) endgameRunSync(params *endgameParams) (string, error) {
	defer func() {
		sc.game.SetBackupMode(game.InteractiveGameplayMode)
		sc.game.SetStateStackLength(1)
	}()

	val, seq, err := sc.endgameSolver.Solve(sc.endgameCtx, params.plies)
	if err != nil {
		return "", err
	}
	if len(seq) == 0 {
		// A short -maxtime can run out before the first iteration is done
		// (setting up the table alone takes part of a second).
		return "", errors.New("the endgame search stopped before it found any move; " +
			"give it more time")
	}

	var result strings.Builder
	if !params.enableFW {
		result.WriteString(fmt.Sprintf("Best sequence has a spread difference (value) of %+d\n", val))
	} else {
		if val+int16(sc.game.CurrentSpread()) > 0 {
			result.WriteString("Win found!\n")
		} else {
			result.WriteString("Win was not found.\n")
		}
		result.WriteString(fmt.Sprintf("Spread diff: %+d. Note: this sequence may not be correct. Turn off first-win-optim to search more accurately.\n", val))
	}
	result.WriteString(fmt.Sprintf("Final spread after seq: %+d\n", val+int16(sc.game.CurrentSpread())))
	result.WriteString(sc.endgameSequenceString(seq, sc.endgameSolver.NumSearchedMoves()))

	variations := sc.endgameSolver.Variations()
	if len(variations) > 1 {
		result.WriteString("Other variations:\n")
		for i := range variations[1:] {
			result.WriteString(fmt.Sprintf("%d) %s\n", i+2, variations[i+1].NLBString()))
		}
	}

	return result.String(), nil
}

// endgameSync runs endgame synchronously and returns the result.
// This is the preferred method for scripts.
func (sc *ShellController) endgameSync(cmd *shellcmd) (*Response, error) {
	if cmd.options.Bool("quick") {
		return sc.endgameQuick(cmd)
	}
	params, err := sc.endgamePrepare(cmd)
	if err != nil {
		return nil, err
	}

	sc.showMessage(sc.game.ToDisplayText())

	result, err := sc.endgameRunSync(params)
	if err != nil {
		return nil, err
	}

	return msg(result), nil
}

// endgame runs endgame asynchronously (for interactive shell use).
func (sc *ShellController) endgame(cmd *shellcmd) (*Response, error) {
	// Handle subcommands first
	if len(cmd.args) > 0 && cmd.args[0] == "stop" {
		if sc.endgameSolver != nil && sc.endgameSolver.IsSolving() {
			sc.endgameCancel()
		} else {
			return nil, errors.New("no endgame to cancel")
		}
		return msg(""), nil
	}

	if len(cmd.args) > 0 && cmd.args[0] == "metrics" {
		if sc.endgameSolver == nil {
			return nil, errors.New("no endgame has been run yet")
		}
		return msg(sc.endgameSolver.GetMetrics()), nil
	}

	if len(cmd.args) > 0 && cmd.args[0] == "output" {
		if sc.endgameSolver == nil {
			return nil, errors.New("no endgame has been run yet")
		}
		return msg(sc.endgameSolver.ShortDetails()), nil
	}

	if cmd.options.Bool("quick") {
		return sc.endgameQuick(cmd)
	}

	params, err := sc.endgamePrepare(cmd)
	if err != nil {
		return nil, err
	}

	sc.showMessage(sc.game.ToDisplayText())

	go func() {
		result, err := sc.endgameRunSync(params)
		if err != nil {
			sc.showError(err)
			return
		}
		sc.showMessage(result)
	}()

	return msg(""), nil
}

// pegParams holds parsed parameters for pre-endgame solving
type pegParams struct {
	maxsolutions int
	explainMode  bool
}

// pegPrepare parses options and initializes the pre-endgame solver.
func (sc *ShellController) pegPrepare(cmd *shellcmd) (*pegParams, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}

	var maxtime int
	var maxthreads = 0
	var err error
	endgamePlies := 4

	params := &pegParams{
		maxsolutions: 30,
	}

	knownOppRack := cmd.options.String("opprack")

	if endgamePlies, err = cmd.options.IntDefault("endgameplies", defaultPEGEndgamePlies); err != nil {
		return nil, err
	}
	if maxtime, err = cmd.options.IntDefault("maxtime", 0); err != nil {
		return nil, err
	}
	if maxthreads, err = cmd.options.IntDefault("threads", 0); err != nil {
		return nil, err
	}
	if params.maxsolutions, err = cmd.options.IntDefault("maxsolutions", params.maxsolutions); err != nil {
		return nil, err
	}
	maxTilesLeft, err := cmd.options.IntDefault("max-tiles-left", 1)
	if err != nil {
		return nil, err
	}
	skipLoss := cmd.options.Bool("skip-loss")
	earlyCutoff := cmd.options.Bool("early-cutoff")
	skipTiebreaker := cmd.options.Bool("skip-tiebreaker")
	disableIterativeDeepening := cmd.options.Bool("disable-id")
	idExplicitlySet := len(cmd.options["disable-id"]) > 0
	nestedDepthLimit, err := cmd.options.IntDefault("max-nested-depth", 1)
	if err != nil {
		return nil, err
	}
	skipDeepPass, err := cmd.options.BoolDefault("skip-deep-pass", false)
	if err != nil {
		return nil, err
	}
	movesToSolveStrs := cmd.options.StringArray("only-solve")

	movesToSolve := []*move.Move{}

	for _, ms := range movesToSolveStrs {
		m, err := sc.game.ParseMove(
			sc.game.PlayerOnTurn(),
			sc.options.lowercaseMoves,
			strings.Fields(ms),
			false)
		if err != nil {
			return nil, err
		}
		movesToSolve = append(movesToSolve, m)
	}

	idNote := ""
	if len(movesToSolve) > 0 && !idExplicitlySet {
		disableIterativeDeepening = true
		idNote = " (auto-disabled: -only-solve set)"
	}
	idStr := "on"
	if disableIterativeDeepening {
		idStr = "off"
	}
	sc.showMessage(fmt.Sprintf(
		"endgameplies %v, maxtime %v, threads %v, iterative-deepening %v%v, nested-depth-limit %v",
		endgamePlies, maxtime, maxthreads, idStr, idNote, nestedDepthLimit))

	gd, err := kwg.GetKWG(sc.game.Config().WGLConfig(), sc.game.LexiconName(), kwg.WithDistribution(sc.game.Rules().LetterDistributionName()))
	if err != nil {
		return nil, err
	}

	sc.preendgameSolver = new(preendgame.Solver)
	sc.preendgameSolver.Init(sc.game.Game, gd)

	if maxthreads != 0 {
		sc.preendgameSolver.SetThreads(maxthreads)
	}

	if cmd.options.Bool("log") {
		sc.pegLogFile, err = os.Create(PEGLog)
		if err != nil {
			return nil, err
		}
		sc.preendgameSolver.SetLogStream(sc.pegLogFile)
		sc.showMessage("peg will log to " + PEGLog)
	}

	if knownOppRack != "" {
		knownOppRack = strings.ToUpper(knownOppRack)
		r, err := tilemapping.ToMachineLetters(knownOppRack, sc.game.Alphabet())
		if err != nil {
			return nil, err
		}
		sc.preendgameSolver.SetKnownOppRack(r)
	}
	sc.preendgameSolver.SetEndgamePlies(endgamePlies)
	sc.preendgameSolver.SetEarlyCutoffOptim(earlyCutoff)
	sc.preendgameSolver.SetMaxTilesLeft(maxTilesLeft)
	sc.preendgameSolver.SetSkipTiebreaker(skipTiebreaker)
	sc.preendgameSolver.SetSkipLossOptim(skipLoss)
	sc.preendgameSolver.SetIterativeDeepening(!disableIterativeDeepening)
	sc.preendgameSolver.SetNestedDepthLimit(nestedDepthLimit)
	sc.preendgameSolver.SetSkipDeepPass(skipDeepPass)
	sc.preendgameSolver.SetSolveOnly(movesToSolve)

	avoidPruneStrs := cmd.options.StringArray("avoid-prune")
	avoidPruneMoves := []*move.Move{}
	for _, ms := range avoidPruneStrs {
		m, err := sc.game.ParseMove(
			sc.game.PlayerOnTurn(),
			sc.options.lowercaseMoves,
			strings.Fields(ms),
			false)
		if err != nil {
			return nil, err
		}
		avoidPruneMoves = append(avoidPruneMoves, m)
	}
	sc.preendgameSolver.SetAvoidPrune(avoidPruneMoves)

	if eventuality := strings.ToUpper(cmd.options.String("eventuality")); eventuality != "" {
		mls, err := tilemapping.ToMachineLetters(eventuality, sc.game.Alphabet())
		if err != nil {
			return nil, fmt.Errorf("eventuality: %w", err)
		}
		if nib := sc.game.Bag().TilesRemaining(); len(mls) != nib {
			return nil, fmt.Errorf("eventuality %q has %d tile(s) but the bag has %d — they must match exactly",
				eventuality, len(mls), nib)
		}
		tracePath := cmd.options.String("trace-file")
		if tracePath == "" {
			tracePath = "peg-trace.txt"
		}
		sc.pegTraceFile, err = os.Create(tracePath)
		if err != nil {
			return nil, err
		}
		sc.preendgameSolver.SetTraceTargetBagTail(mls)
		sc.preendgameSolver.SetTraceOnce(true)
		sc.preendgameSolver.SetTraceWriter(sc.pegTraceFile)
		sc.preendgameSolver.SetExplainMode(true)
		// Auto-force single-threaded, no iterative deepening, no tiebreaker
		// unless the user has explicitly overridden those flags.
		if maxthreads == 0 {
			sc.preendgameSolver.SetThreads(1)
		}
		if !idExplicitlySet {
			sc.preendgameSolver.SetIterativeDeepening(false)
		}
		if len(cmd.options["skip-tiebreaker"]) == 0 {
			sc.preendgameSolver.SetSkipTiebreaker(true)
		}
		params.explainMode = true
		sc.showMessage(fmt.Sprintf("eventuality mode: explaining perm %s → %s", eventuality, tracePath))
	}

	sc.pegCtx, sc.pegCancel = context.WithCancel(context.Background())
	if maxtime > 0 {
		sc.pegCtx, sc.pegCancel = context.WithTimeout(sc.pegCtx, time.Duration(maxtime)*time.Second)
	}

	return params, nil
}

// pegRunSync runs the pre-endgame solver synchronously and returns the result.
func (sc *ShellController) pegRunSync(params *pegParams) (string, error) {
	moves, err := sc.preendgameSolver.Solve(sc.pegCtx)
	if err != nil {
		return "", err
	}

	maxsolutions := params.maxsolutions
	if len(moves) < maxsolutions {
		maxsolutions = len(moves)
	}

	if sc.pegLogFile != nil {
		err := sc.pegLogFile.Close()
		if err != nil {
			log.Err(err).Msg("closing-log-file")
		}
	}

	var prefix string
	if sc.pegTraceFile != nil {
		if err := sc.pegTraceFile.Close(); err != nil {
			log.Err(err).Msg("closing-trace-file")
		}
		sc.pegTraceFile = nil
		prefix = sc.preendgameSolver.FormatExplanation()
	}

	return prefix + "Winner: " + moves[0].Play.ShortDescription() + "\n" + sc.preendgameSolver.SolutionStats(maxsolutions), nil
}

// preendgameSync runs pre-endgame synchronously and returns the result.
// This is the preferred method for scripts.
func (sc *ShellController) preendgameSync(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) > 0 {
		return nil, fmt.Errorf("unknown peg subcommand %q (try `help peg`)", cmd.args[0])
	}

	params, err := sc.pegPrepare(cmd)
	if err != nil {
		return nil, err
	}

	sc.showMessage(sc.game.ToDisplayText())

	result, err := sc.pegRunSync(params)
	if err != nil {
		return nil, err
	}

	return msg(result), nil
}

// preendgame runs pre-endgame asynchronously (for interactive shell use).
func (sc *ShellController) preendgame(cmd *shellcmd) (*Response, error) {
	// Handle subcommands first
	if len(cmd.args) > 0 && cmd.args[0] == "stop" {
		if sc.preendgameSolver != nil && sc.preendgameSolver.IsSolving() {
			sc.pegCancel()
		} else {
			return nil, errors.New("no pre-endgame to cancel")
		}
		return msg(""), nil
	}

	if len(cmd.args) > 0 && cmd.args[0] == "output" {
		if sc.preendgameSolver == nil {
			return nil, errors.New("no pre-endgame has been run yet")
		}
		return msg(sc.preendgameSolver.ShortDetails()), nil
	}

	if len(cmd.args) > 0 {
		return nil, fmt.Errorf("unknown peg subcommand %q (try `help peg`)", cmd.args[0])
	}

	params, err := sc.pegPrepare(cmd)
	if err != nil {
		return nil, err
	}

	sc.showMessage(sc.game.ToDisplayText())

	go func() {
		result, err := sc.pegRunSync(params)
		if err != nil {
			sc.showError(err)
			return
		}
		sc.showMessage(result)
	}()

	return msg(""), nil
}

// inferParams holds parsed parameters for inference
type inferParams struct {
	timesec int
	ctx     context.Context
}

// inferPrepare parses options and prepares the rangefinder for inference.
func (sc *ShellController) inferPrepare(cmd *shellcmd) (*inferParams, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}

	var err error
	var threads, timesec, simIters, maxLeaves, budget int
	tau := 0.0
	rounds := rangefinder.DefaultMaxRefineRounds

	for opt := range cmd.options {
		switch opt {
		case "threads":
			threads, err = cmd.options.Int(opt)
			if err != nil {
				return nil, err
			}

		case "time":
			timesec, err = cmd.options.Int(opt)
			if err != nil {
				return nil, err
			}

		case "tau":
			tau, err = cmd.options.Float(opt)
			if err != nil {
				return nil, err
			}

		case "inferenceiters":
			simIters, err = cmd.options.Int(opt)
			if err != nil {
				return nil, err
			}

		case "budget":
			budget, err = cmd.options.Int(opt)
			if err != nil {
				return nil, err
			}
		case "maxleaves":
			maxLeaves, err = cmd.options.Int(opt)
			if err != nil {
				return nil, err
			}

		case "rounds":
			rounds, err = cmd.options.Int(opt)
			if err != nil {
				return nil, err
			}

		default:
			return nil, errors.New("option " + opt + " not recognized")
		}
	}

	if threads != 0 {
		sc.rangefinder.SetThreads(threads)
	}
	// Always set tau so a previous call's value doesn't persist.
	// 0 means "use default" (SoftmaxTemperature) inside Tau().
	sc.rangefinder.SetTau(tau)
	if simIters > 0 {
		sc.rangefinder.SetSimIters(simIters)
	}
	// A leaf budget replaces the clock, the same way it does in a game-pair
	// autoplay run, so a position from one of those can be reproduced here.
	// Always set it, so a previous call's value does not persist.
	sc.rangefinder.SetBudget(budget)
	// Always set maxLeaves so a previous call's value doesn't persist.
	// 0 means "use default" inside Infer (DefaultMaxEnumeratedLeaves).
	sc.rangefinder.SetMaxEnumeratedLeaves(maxLeaves)
	// Always set rounds so a previous call's value doesn't persist. 0 turns
	// the refine loop off, leaving single-stage inference.
	sc.rangefinder.SetMaxRounds(rounds)
	if budget > 0 && timesec == 0 {
		// Bounded by leaves measured, so the deadline only needs to be generous
		// enough not to be what stops it.
		timesec = 3600
	}
	if timesec == 0 {
		timesec = 60
	}

	err = sc.rangefinder.PrepareFinder(sc.game.RackFor(sc.game.PlayerOnTurn()).TilesOn())
	if err != nil {
		return nil, err
	}

	ctx, _ := context.WithTimeout(
		context.Background(), time.Duration(timesec*int(time.Second)))

	return &inferParams{
		timesec: timesec,
		ctx:     ctx,
	}, nil
}

// inferRunSync runs inference synchronously and returns the result.
func (sc *ShellController) inferRunSync(params *inferParams) (string, error) {
	err := sc.rangefinder.Infer(params.ctx)
	if err != nil {
		return "", err
	}
	return sc.rangefinder.AnalyzeInferences(false), nil
}

// inferSync runs inference synchronously and returns the result.
// This is the preferred method for scripts.
func (sc *ShellController) inferSync(cmd *shellcmd) (*Response, error) {
	if resp, handled, err := sc.inferVerb(cmd); handled {
		return resp, err
	}

	params, err := sc.inferPrepare(cmd)
	if err != nil {
		return nil, err
	}

	sc.showMessage("Rangefinding started. Please wait until it is done.")

	result, err := sc.inferRunSync(params)
	if err != nil {
		return nil, err
	}

	return msg(result), nil
}

// inferVerb reads back the inference that has already run -- its details, its
// ranked racks, one named leave -- rather than starting a new one. handled is
// false only when there is no subcommand, meaning the arguments describe a
// fresh inference. Both the interactive and the scripted path go through here,
// so a script can ask for ranks instead of silently re-running the read with
// default settings.
func (sc *ShellController) inferVerb(cmd *shellcmd) (*Response, bool, error) {
	if len(cmd.args) == 0 {
		return nil, false, nil
	}
	switch cmd.args[0] {
	case "log":
		f, err := os.Create(InferLog)
		if err != nil {
			return nil, true, err
		}
		sc.rangefinderFile = f
		sc.rangefinder.SetLogStream(f)
		sc.showMessage("inference engine will log to " + InferLog)
		return nil, true, nil

	case "details":
		return msg(sc.rangefinder.AnalyzeInferences(true)), true, nil

	case "output":
		return msg(sc.rangefinder.AnalyzeInferences(false)), true, nil

	case "ranks":
		// infer ranks [n] [measured|imputed], in either order.
		filter, n := "", 0
		for _, a := range cmd.args[1:] {
			switch a {
			case "measured", "imputed", "all":
				filter = a
			default:
				parsed, err := strconv.Atoi(a)
				if err != nil || parsed <= 0 {
					return nil, true, errors.New("usage: infer ranks [n] [measured|imputed], e.g. `infer ranks 50 imputed`")
				}
				n = parsed
			}
		}
		out, err := sc.rangefinder.RankedRacks(filter, n)
		if err != nil {
			return nil, true, err
		}
		return msg(out), true, nil

	case "leave":
		if len(cmd.args) < 2 {
			return nil, true, errors.New("usage: infer leave <LEAVE> [<LEAVE> ...], e.g. `infer leave ITZ`")
		}
		var sb strings.Builder
		for _, leaveStr := range cmd.args[1:] {
			analysis, err := sc.rangefinder.AnalyzeLeave(leaveStr)
			if err != nil {
				return nil, true, err
			}
			sb.WriteString(analysis)
		}
		return msg(sb.String()), true, nil

	default:
		return nil, true, errors.New("don't recognize " + cmd.args[0])
	}
}

// infer runs inference asynchronously (for interactive shell use).
func (sc *ShellController) infer(cmd *shellcmd) (*Response, error) {
	if resp, handled, err := sc.inferVerb(cmd); handled {
		return resp, err
	}

	params, err := sc.inferPrepare(cmd)
	if err != nil {
		return nil, err
	}

	sc.showMessage("Rangefinding started. Please wait until it is done.")
	sc.showMessage("Note that the default infer timeout has been increased to 60 seconds for more accuracy. See `help infer` for more information.")

	go func() {
		result, err := sc.inferRunSync(params)
		if err != nil {
			sc.showError(err)
			return
		}
		sc.showMessage(result)
		log.Debug().Msg("inference thread exiting...")
	}()

	return nil, nil
}

func (sc *ShellController) help(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return usage("standard")
	} else {
		helptopic := cmd.args[0]
		return usageTopic(helptopic)
	}
}

func (sc *ShellController) alias(cmd *shellcmd) (*Response, error) {
	// No arguments - list all aliases
	if cmd.args == nil || len(cmd.args) == 0 {
		if len(sc.aliases) == 0 {
			return msg("No aliases defined"), nil
		}

		// Sort by alias name for consistent output
		names := make([]string, 0, len(sc.aliases))
		for name := range sc.aliases {
			names = append(names, name)
		}
		sort.Strings(names)

		var result strings.Builder
		result.WriteString("Defined aliases:\n")
		for _, name := range names {
			result.WriteString(fmt.Sprintf("  %s = %s\n", name, sc.aliases[name]))
		}
		return msg(result.String()), nil
	}

	subcommand := cmd.args[0]

	switch subcommand {
	case "set":
		// alias set <name> <command>
		if len(cmd.args) < 3 {
			return nil, errors.New("usage: alias set <name> <command>")
		}
		name := cmd.args[1]

		// Reconstruct the full command from args and options
		commandParts := cmd.args[2:]
		for opt, values := range cmd.options {
			for _, val := range values {
				commandParts = append(commandParts, "-"+opt, val)
			}
		}
		command := strings.Join(commandParts, " ")

		sc.aliases[name] = command

		// Save to config
		sc.config.Set(config.ConfigAliases, sc.aliases)
		err := sc.config.Write()
		if err != nil {
			return nil, fmt.Errorf("failed to save alias: %w", err)
		}

		return msg(fmt.Sprintf("Alias '%s' set to: %s", name, command)), nil

	case "delete", "remove", "rm":
		// alias delete <name>
		if len(cmd.args) < 2 {
			return nil, errors.New("usage: alias delete <name>")
		}
		name := cmd.args[1]

		if _, exists := sc.aliases[name]; !exists {
			return nil, fmt.Errorf("alias '%s' not found", name)
		}

		delete(sc.aliases, name)

		// Save to config
		sc.config.Set(config.ConfigAliases, sc.aliases)
		err := sc.config.Write()
		if err != nil {
			return nil, fmt.Errorf("failed to save config: %w", err)
		}

		return msg(fmt.Sprintf("Alias '%s' deleted", name)), nil

	case "show":
		// alias show <name>
		if len(cmd.args) < 2 {
			return nil, errors.New("usage: alias show <name>")
		}
		name := cmd.args[1]

		if command, exists := sc.aliases[name]; exists {
			return msg(fmt.Sprintf("%s = %s", name, command)), nil
		}
		return nil, fmt.Errorf("alias '%s' not found", name)

	case "list":
		// Same as calling with no arguments
		return sc.alias(&shellcmd{cmd: "alias", args: nil, options: nil})

	default:
		return nil, fmt.Errorf("unknown subcommand '%s'. Valid: set, delete, show, list", subcommand)
	}
}

func (sc *ShellController) setMode(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return msg("Current mode: " + modeToStr(sc.curMode)), nil
	}
	mode := cmd.args[0]
	m, err := modeFromStr(mode)
	if err != nil {
		return nil, err
	}
	sc.curMode = m
	return msg("Setting current mode to " + mode), nil
}

func (sc *ShellController) export(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return nil, errors.New("please provide a filename to save to")
	}
	filename := cmd.args[0]
	contents, err := gcgio.GameHistoryToGCG(sc.game.History(), true)
	if err != nil {
		return nil, err
	}
	f, err := os.Create(filename)
	if err != nil {
		return nil, err
	}
	log.Debug().Interface("game-history", sc.game.History()).Msg("converted game history to gcg")
	f.WriteString(contents)
	f.Close()
	return msg("gcg written to " + filename), nil
}

func (sc *ShellController) render3D(cmd *shellcmd) (*Response, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first with the `load` command")
	}

	// Get color options
	tileColor := cmd.options.String("tile-color")
	if tileColor == "" {
		tileColor = "orange"
	}
	boardColor := cmd.options.String("board-color")
	if boardColor == "" {
		boardColor = "jade"
	}

	// Get heatmap option
	heatmapPlay := cmd.options.String("heatmap")
	heatmapPly := 0
	if plyStr := cmd.options.String("ply"); plyStr != "" {
		var err error
		heatmapPly, err = strconv.Atoi(plyStr)
		if err != nil {
			return nil, fmt.Errorf("invalid ply value: %w", err)
		}
	}

	var heatmapData [][]float64
	var heatmapMove *move.Move
	if heatmapPlay != "" {
		if sc.simStats == nil {
			return nil, errors.New("no simulation stats available - run sim with -collect-heatmap true first")
		}

		// Parse and validate the move
		var err error
		heatmapMove, err = sc.game.ParseMove(
			sc.game.PlayerOnTurn(), sc.options.lowercaseMoves, strings.Fields(heatmapPlay), false)
		if err != nil {
			return nil, fmt.Errorf("invalid heatmap move: %w", err)
		}

		heatmap, err := sc.simStats.CalculateHeatmap(heatmapPlay, heatmapPly)
		if err != nil {
			return nil, fmt.Errorf("failed to calculate heatmap: %w", err)
		}
		// Extract fractionOfMax values as 2D array
		heatmapData = make([][]float64, len(heatmap.Squares()))
		for i, row := range heatmap.Squares() {
			heatmapData[i] = make([]float64, len(row))
			for j, heat := range row {
				heatmapData[i][j] = heat.FractionOfMax()
			}
		}
	}

	// Get FEN from the board
	board := sc.game.Board()
	alph := sc.game.Alphabet()

	// If rendering a heatmap, temporarily place the move on a copy of the board
	var fen string
	if heatmapMove != nil {
		// Create a copy of the board
		tempBoard := board.Copy()
		tempBoard.PlaceMoveTiles(heatmapMove)
		fen = tempBoard.ToFEN(alph)
	} else {
		fen = board.ToFEN(alph)
	}

	// Get rack if available
	rack := ""
	if sc.game.RackFor(sc.game.PlayerOnTurn()) != nil {
		currentRack := sc.game.RackFor(sc.game.PlayerOnTurn())

		// If we're rendering a heatmap with a move, remove the played tiles from the rack
		if heatmapMove != nil && (heatmapMove.Action() == move.MoveTypePlay || heatmapMove.Action() == move.MoveTypeExchange) {
			// Make a copy of the rack and remove the tiles
			rackCopy := currentRack.Copy()
			for _, t := range heatmapMove.Tiles() {
				if t != 0 {
					rackCopy.Take(t.IntrinsicTileIdx())
				}
			}
			rack = rackCopy.String()
		} else {
			rack = currentRack.String()
		}
	}

	// Get player names and scores
	history := sc.game.History()
	var player0Name, player1Name string
	if history != nil && len(history.Players) >= 2 {
		player0Name = history.Players[0].Nickname
		player1Name = history.Players[1].Nickname
	}
	if player0Name == "" {
		player0Name = "Player 1"
	}
	if player1Name == "" {
		player1Name = "Player 2"
	}
	player0Score := sc.game.PointsFor(0)
	player1Score := sc.game.PointsFor(1)

	// Get last play summary - use same logic as ToDisplayText (game/display.go:109-111)
	lastPlay := ""
	if history != nil && sc.curTurnNum-1 >= 0 && len(history.Events) > sc.curTurnNum-1 {
		evt := history.Events[sc.curTurnNum-1]
		who := history.Players[evt.PlayerIndex].Nickname

		// Match the summary logic from game/turn.go:247
		switch evt.Type {
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			lastPlay = fmt.Sprintf("%s played %s %s for %d pts from a rack of %s",
				who, evt.Position, evt.PlayedTiles, evt.Score, evt.Rack)
		case pb.GameEvent_PASS:
			lastPlay = fmt.Sprintf("%s passed, holding a rack of %s",
				who, evt.Rack)
		case pb.GameEvent_EXCHANGE:
			lastPlay = fmt.Sprintf("%s exchanged %s from a rack of %s",
				who, evt.Exchanged, evt.Rack)
		case pb.GameEvent_CHALLENGE:
			lastPlay = fmt.Sprintf("%s challenged, holding a rack of %s",
				who, evt.Rack)
		case pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
			lastPlay = fmt.Sprintf("%s challenged unsuccessfully, holding a rack of %s",
				who, evt.Rack)
		}
	}

	// Get unseen tiles (bag + opponent's rack)
	bag := sc.game.Bag()
	remainingTiles := make(map[string]int)

	// Add tiles from bag
	for _, tile := range bag.Tiles() {
		letter := tile.UserVisible(alph, false)
		remainingTiles[letter]++
	}

	// Add opponent's rack tiles
	playerOnTurn := sc.game.PlayerOnTurn()
	opponentIdx := (playerOnTurn + 1) % 2
	opponentRack := sc.game.RackFor(opponentIdx)
	if opponentRack != nil {
		for _, tile := range opponentRack.TilesOn() {
			letter := tile.UserVisible(alph, false)
			remainingTiles[letter]++
		}
	}

	// Convert remaining tiles to JSON
	remainingTilesJSON, err := json.Marshal(remainingTiles)
	if err != nil {
		remainingTilesJSON = []byte("{}")
	}

	// Convert heatmap to JSON
	heatmapJSON := "null"
	if heatmapData != nil {
		heatmapBytes, err := json.Marshal(heatmapData)
		if err != nil {
			heatmapJSON = "null"
		} else {
			heatmapJSON = string(heatmapBytes)
		}
	}

	// Generate alphabet scores map
	dist := sc.game.Bag().LetterDistribution()
	alphabetScores := make(map[string]int)

	// Iterate through all letters in the alphabet
	for i := tilemapping.MachineLetter(0); i < tilemapping.MachineLetter(alph.NumLetters()); i++ {
		letter := i.UserVisible(alph, false)
		score := dist.Score(i)
		// Strip brackets from digraphs (e.g., "[CH]" -> "CH") for JavaScript lookup
		cleanLetter := strings.ReplaceAll(strings.ReplaceAll(letter, "[", ""), "]", "")
		alphabetScores[cleanLetter] = int(score)
	}

	// Add blank tile explicitly
	alphabetScores["?"] = 0

	// Convert alphabet scores to JSON
	alphabetScoresJSON, err := json.Marshal(alphabetScores)
	if err != nil {
		alphabetScoresJSON = []byte("{}")
	}

	// Build board layout from the actual game board bonuses
	dim := board.Dim()
	layoutRows := make([]string, dim)
	for row := 0; row < dim; row++ {
		rowBytes := make([]byte, dim)
		for col := 0; col < dim; col++ {
			rowBytes[col] = byte(board.GetBonus(row, col))
		}
		layoutRows[row] = string(rowBytes)
	}
	boardLayoutJSON, err := json.Marshal(layoutRows)
	if err != nil {
		boardLayoutJSON = []byte("[]")
	}

	// Prepare template data
	data := RenderTemplateData{
		FEN:            fen,
		Rack:           rack,
		RemainingTiles: template.JS(remainingTilesJSON),
		TileColor:      tileColor,
		BoardColor:     boardColor,
		Player0Name:    player0Name,
		Player1Name:    player1Name,
		Player0Score:   player0Score,
		Player1Score:   player1Score,
		Heatmap:        template.JS(heatmapJSON),
		HeatmapActive:  heatmapData != nil,
		HeatmapPlay:    heatmapPlay,
		HeatmapPly:     heatmapPly,
		PlayerOnTurn:   sc.game.PlayerOnTurn(),
		LastPlay:       lastPlay,
		AlphabetScores: template.JS(alphabetScoresJSON),
		BoardLayout:    template.JS(boardLayoutJSON),
		BoardDimension: dim,
	}

	// Parse and execute template
	tmpl, err := template.New("render").Parse(renderTemplateHTML)
	if err != nil {
		return nil, fmt.Errorf("failed to parse template: %w", err)
	}

	var htmlBuffer bytes.Buffer
	err = tmpl.Execute(&htmlBuffer, data)
	if err != nil {
		return nil, fmt.Errorf("failed to execute template: %w", err)
	}

	// Write to temporary file
	timestamp := time.Now().Format("20060102-150405")
	tmpFile := filepath.Join(os.TempDir(), fmt.Sprintf("macondo-render-%s.html", timestamp))
	err = os.WriteFile(tmpFile, htmlBuffer.Bytes(), 0644)
	if err != nil {
		return nil, fmt.Errorf("failed to write render file: %w", err)
	}

	// Open in browser
	var browserCmd *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		browserCmd = exec.Command("open", tmpFile)
	case "linux":
		// Try common browsers instead of xdg-open to avoid opening with wrong app
		browsers := []string{"google-chrome", "chromium", "chromium-browser", "firefox"}
		var browserFound bool
		for _, browser := range browsers {
			if _, err := exec.LookPath(browser); err == nil {
				browserCmd = exec.Command(browser, tmpFile)
				browserFound = true
				break
			}
		}
		if !browserFound {
			return msg(fmt.Sprintf("3D board saved to %s\nNo browser found. Please open manually.", tmpFile)), nil
		}
	case "windows":
		browserCmd = exec.Command("cmd", "/c", "start", tmpFile)
	default:
		return msg(fmt.Sprintf("3D board saved to %s\nPlease open manually in your browser", tmpFile)), nil
	}

	err = browserCmd.Start()
	if err != nil {
		return msg(fmt.Sprintf("3D board saved to %s\nFailed to open automatically: %v", tmpFile, err)), nil
	}

	return msg(fmt.Sprintf("3D board rendered and opened in browser: %s", tmpFile)), nil
}

func (sc *ShellController) autoAnalyze(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return nil, errors.New("please provide a filename to analyze")
	}
	filename := cmd.args[0]
	options := cmd.options
	if options.String("export") != "" {
		// Sanitize the gameID to make it filesystem-safe
		// Replace characters that are problematic in filenames
		safeGameID := strings.ReplaceAll(options.String("export"), ":", "-")
		safeGameID = strings.ReplaceAll(safeGameID, "/", "_")
		safeGameID = strings.ReplaceAll(safeGameID, "+", "-")

		half, err := options.Int("half")
		if err != nil {
			return nil, err
		}
		if half == 0 {
			half = 1
		}
		if half > 1 {
			// The halves of a pair share an ID, so they would share a filename too.
			safeGameID = fmt.Sprintf("%s-half%d", safeGameID, half)
		}

		f, err := os.Create(safeGameID + ".gcg")
		if err != nil {
			return nil, err
		}
		ld := options.String("letterdist")
		lex := options.String("lex")
		if ld == "" {
			ld = sc.config.GetString(config.ConfigDefaultLetterDistribution)
		}
		if lex == "" {
			lex = sc.config.GetString(config.ConfigDefaultLexicon)
		}

		err = automatic.ExportGCG(
			sc.config, filename, ld, lex,
			options.String("boardlayout"), options.String("export"), half, f)
		if err != nil {
			ferr := os.Remove(safeGameID + ".gcg")
			if ferr != nil {
				log.Err(ferr).Msg("removing gcg output file")
			}
			return nil, err
		}
		err = f.Close()
		if err != nil {
			return nil, err
		}
		return msg("exported to " + safeGameID + ".gcg"), nil
	}
	if options.Bool("inference") {
		q, err := automatic.AnalyzeInferenceQuality(filename)
		if err != nil {
			return nil, err
		}
		return msg(automatic.FormatInferenceQuality(q)), nil
	}
	if options.Bool("divergence") {
		turnlog := options.String("turnlog")
		if turnlog == "" {
			turnlog = automatic.TurnLogFor(filename)
			if turnlog == "" {
				return nil, errors.New(
					"could not guess the per-turn log from this filename; pass -turnlog")
			}
		}
		limit, err := options.IntDefault("limit", 10)
		if err != nil {
			return nil, err
		}
		report, err := automatic.AnalyzeDivergence(filename, turnlog, limit)
		if err != nil {
			return nil, err
		}
		return msg(automatic.FormatDivergence(report)), nil
	}
	analysis, err := automatic.AnalyzeLogFile(filename)
	if err != nil {
		return nil, err
	}
	return msg(analysis), nil
}

func (sc *ShellController) leave(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) != 1 {
		return nil, errors.New("please provide a leave")
	}
	if sc.exhaustiveLeaveCalculator == nil {
		err := sc.setExhaustiveLeaveCalculator()
		if err != nil {
			return nil, err
		}
	}
	ldName := sc.config.GetString(config.ConfigDefaultLetterDistribution)
	dist, err := tilemapping.GetDistribution(sc.config.WGLConfig(), ldName)
	if err != nil {
		return nil, err
	}
	leave, err := tilemapping.ToMachineWord(cmd.args[0], dist.TileMapping())
	if err != nil {
		return nil, err
	}
	res := sc.exhaustiveLeaveCalculator.LeaveValue(leave)
	return msg(strconv.FormatFloat(res, 'f', 3, 64)), nil
}

func (sc *ShellController) cgp(cmd *shellcmd) (*Response, error) {
	cgpstr := sc.game.ToCGP(false)
	return msg(cgpstr), nil
}

func (sc *ShellController) check(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) == 0 {
		return nil, errors.New("please provide a word or space-separated list of words to check")
	}
	dist, err := tilemapping.GetDistribution(sc.config.WGLConfig(),
		sc.config.GetString(config.ConfigDefaultLetterDistribution))
	if err != nil {
		return nil, err
	}
	k, err := kwg.GetKWG(sc.config.WGLConfig(),
		sc.config.GetString(config.ConfigDefaultLexicon), kwg.WithDistribution(sc.config.GetString(config.ConfigDefaultLetterDistribution)))
	if err != nil {
		return nil, err
	}
	lex := kwg.Lexicon{KWG: *k}

	playValid := true
	wordsFriendly := []string{}

	for _, w := range cmd.args {
		wordFriendly := strings.Trim(strings.ToUpper(w), ",")
		wordsFriendly = append(wordsFriendly, wordFriendly)

		word, err := tilemapping.ToMachineWord(wordFriendly, dist.TileMapping())
		if err != nil {
			return nil, err
		}
		valid := lex.HasWord(word)
		if !valid {
			playValid = false
		}
	}
	validStr := "VALID"
	if !playValid {
		validStr = "INVALID"
	}

	return msg(fmt.Sprintf("The play (%v) is %v in %v", strings.Join(wordsFriendly, ","), validStr, sc.config.GetString(config.ConfigDefaultLexicon))), nil

}

func (sc *ShellController) winpct(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) != 2 {
		return nil, errors.New("please provide a spread and tiles remaining to check win percentage")
	}

	spread, err := strconv.Atoi(cmd.args[0])
	if err != nil {
		return nil, fmt.Errorf("invalid spread: %v", err)
	}
	tilesRemaining, err := strconv.Atoi(cmd.args[1])
	if err != nil {
		return nil, fmt.Errorf("invalid tiles remaining: %v", err)
	}
	if tilesRemaining < 0 || tilesRemaining > 93 {
		return nil, fmt.Errorf("tiles remaining must be between 0 and 93, got %d", tilesRemaining)
	}

	if spread > equity.MaxRepresentedWinSpread {
		spread = equity.MaxRepresentedWinSpread
	} else if spread < -equity.MaxRepresentedWinSpread {
		spread = -equity.MaxRepresentedWinSpread
	}
	wpct := sc.winpcts[int(equity.MaxRepresentedWinSpread-spread)][tilesRemaining]

	return msg(fmt.Sprintf("Win percentage: %.2f%%", wpct*100)), nil

}

func (sc *ShellController) mleval(cmd *shellcmd) (*Response, error) {
	playerid := sc.game.PlayerOnTurn()

	if sc.exhaustiveLeaveCalculator == nil {
		err := sc.setExhaustiveLeaveCalculator()
		if err != nil {
			return nil, err
		}
	}
	// If no arguments are provided, evaluate all move

	if len(cmd.args) == 0 {
		// evaluate all moves
		evals, err := sc.game.MLEvaluateMoves(sc.curPlayList, sc.exhaustiveLeaveCalculator, nil)
		if err != nil {
			return nil, err
		}

		type moveEval struct {
			move *move.Move
			eval float32
			idx  int
		}

		pairs := make([]moveEval, len(sc.curPlayList))
		for i, m := range sc.curPlayList {
			pairs[i] = moveEval{move: m, eval: evals.Value[i], idx: i}
		}
		sort.SliceStable(pairs, func(i, j int) bool {
			return pairs[i].eval > pairs[j].eval
		})
		for i, p := range pairs {
			sc.showMessage(fmt.Sprintf("%d) %s: %s (was #%d)",
				i+1, p.move.ShortDescription(), sc.mlevalDescription(p.move, evals, p.idx), p.idx+1))
		}

		return msg("MLEval for all moves completed."), nil
	} else {
		m, err := sc.game.ParseMove(playerid, sc.options.lowercaseMoves, cmd.args, false)
		if err != nil {
			return nil, err
		}
		eval, err := sc.game.MLEvaluateMove(m, sc.exhaustiveLeaveCalculator, nil)
		if err != nil {
			return nil, err
		}
		return msg(fmt.Sprintf("MLEval for %s: %s",
			m.ShortDescription(), sc.mlevalDescription(m, eval, 0))), nil
	}
}

// mlevalDescription formats the net's outputs for candidate i: the value
// (P(win) - P(loss)), as a win percentage counting draws as half; when the
// model exports them, the mover's expected final spread (spread now, plus
// the play's score, plus the predicted change to the end), the chance the
// opponent bingos next turn and the opponent's predicted next score.
func (sc *ShellController) mlevalDescription(m *move.Move, out *triton.ModelOutputs, i int) string {
	v := out.Value[i]
	desc := fmt.Sprintf("value %+.4f, win %.1f%%", v, 50*(1+v))
	if i < len(out.Spread) {
		x := math.Max(-0.999999, math.Min(0.999999, float64(out.Spread[i])))
		final := float64(sc.game.SpreadFor(sc.game.PlayerOnTurn())) + float64(m.Score()) +
			float64(game.MLSpreadScale)*math.Atanh(x)
		desc += fmt.Sprintf(", final spread %+.1f", final)
	}
	if i < len(out.BingoProb) {
		desc += fmt.Sprintf(", opp bingo %.0f%%", 100*out.BingoProb[i])
	}
	if i < len(out.OppScore) {
		desc += fmt.Sprintf(", opp next score %.1f", out.OppScore[i])
	}
	return desc
}

// defaultExplainInferSeconds is how long `explain -infer` spends reading the
// opponent's rack. Long enough to be worth having, short enough that it isn't
// the reason the command feels slow - the two simulations after it cost more.
const defaultExplainInferSeconds = 20

func (sc *ShellController) explain(cmd *shellcmd) (*Response, error) {
	// Reading back the last prompt has to work even once the position has
	// moved on - that's the whole point of it - so it comes before every
	// other check.
	if cmd.options.Bool("show-previous-prompt") {
		if sc.aiexplainer == nil || sc.aiexplainer.LastExchange() == nil {
			return nil, errors.New("no explanation has been generated yet in this session")
		}
		return msg("\n" + sc.aiexplainer.LastExchange().String()), nil
	}

	// explain with genai
	if sc.game == nil {
		return nil, errors.New("please load or create a game first")
	}

	// Check if we're in endgame (too few tiles)
	unseenTiles := sc.game.Bag().TilesRemaining() + int(sc.game.RackFor(sc.game.NextPlayer()).NumTiles())
	if unseenTiles <= 8 {
		return nil, errors.New("GenAI explainability is currently only available for 2 or more tiles in the bag")
	}

	// Initialize explainer if needed
	if sc.aiexplainer == nil {
		sc.aiexplainer = explainer.NewService(sc.config)
	}

	// First generate moves if we haven't already
	if len(sc.curPlayList) == 0 {
		// Generate 40 moves like the Lua script does
		if _, err := sc.genMovesAndDescription(40); err != nil {
			return nil, err
		}
	}

	// Parse optional sim parameters

	simOptions := cmd.options

	// Set default simulation parameters matching the Lua script
	if _, exists := simOptions["plies"]; !exists {
		simOptions["plies"] = []string{"5"}
	}
	if _, exists := simOptions["stop"]; !exists {
		simOptions["stop"] = []string{"99"}
	}
	simOptions["collect-heatmap"] = []string{"true"}

	// Work out what to contrast the best play with before simming, so the
	// simulation can be told to evaluate it however low it would otherwise
	// rank.
	compare, err := sc.comparisonPlay(simOptions.String("vs"))
	if err != nil {
		return nil, err
	}
	if compare != nil && compare.FromHistory {
		sc.showMessage(fmt.Sprintf("Comparing against the play you made: %s (use -vs off to skip)",
			strings.TrimSpace(sc.game.Board().MoveDescriptionWithPlaythrough(compare.Move))))
	}

	params, err := sc.explainSimParams(simOptions, compare)
	if err != nil {
		return nil, err
	}

	// Take the read before simming: the simulation has to know about it
	// before it starts drawing racks for the opponent.
	var inferInput *explainer.InferenceInput
	if cmd.options.Bool("infer") || cmd.options.String("infer-time") != "" {
		summary, err := sc.inferForExplain(cmd.options)
		switch {
		case err != nil:
			// There may be nothing to read - an opening position has no last
			// play - and that is a perfectly ordinary thing to ask about.
			// Explain it without the read rather than refusing to explain it.
			log.Err(err).Msg("inference failed; explaining without a read")
			sc.showMessage("Could not read the opponent's rack (" + err.Error() +
				"); explaining without one.")
		case summary == nil:
			sc.showMessage("The inference concluded nothing about the opponent's rack; " +
				"explaining without a read.")
		default:
			inferInput = &explainer.InferenceInput{Summary: summary}
			params.inferMode = montecarlo.InferenceWeightedRandomRacks
			// A complete posterior covers every feasible leave, so the simmer
			// can sample it directly instead of mixing in random draws.
			if inf := sc.rangefinder.Inferences(); inf != nil && inf.Complete {
				params.inferMode = montecarlo.InferenceCompletePosterior
			}
		}
	}

	// Run the simulation
	sc.showMessage("Running simulation for AI explanation... (sim options " + fmt.Sprint(simOptions) + ")")
	if err := sc.runSimulationForExplain(params); err != nil {
		return nil, fmt.Errorf("failed to run simulation: %w", err)
	}

	// Wait for simulation to complete
	for sc.simmer.IsSimming() {
		time.Sleep(100 * time.Millisecond)
	}

	// The read is only reportable next to a run without it: "what it
	// concluded" is half the story and "what it changed" is the half worth
	// telling.
	if inferInput != nil {
		sc.showMessage("Re-running the simulation without the read, to see what it changed...")
		baseline, err := sc.runBaselineSim(params)
		if err != nil {
			log.Err(err).Msg("baseline sim failed; explaining without the read")
			sc.showMessage("Could not run the comparison simulation; explaining without the read.")
			inferInput = nil
		} else {
			inferInput.Baseline = baseline
		}
	}

	// Deliberately no TrimBottom here: it slices off the lowest-ranked plays
	// without regard for unignorable ones, which would throw away the play we
	// are being asked to compare against. The explainer caps how many
	// candidates it shows anyway.

	// The explainer builds its own view of the position from the game and the
	// simulation - it doesn't want pre-rendered tables.
	ctx := context.Background()
	result, err := sc.aiexplainer.Explain(ctx, &explainer.ExplainInput{
		Game:      sc.game,
		Simmer:    sc.simmer,
		SimStats:  sc.simStats,
		Compare:   compare,
		Inference: inferInput,
		Model:     cmd.options.String("model"),
	})
	if err != nil {
		return nil, fmt.Errorf("failed to generate explanation: %w", err)
	}

	// Which model answered, and what it cost. Both matter now that the model
	// can change between one explanation and the next, and the token counts are
	// the only way to tell a cheap explanation from an expensive one.
	if result.Model != "" {
		sc.showMessage(fmt.Sprintf("Answered by %s (%s)", result.Model, result.Provider))
	}
	if result.InputTokens > 0 {
		sc.showMessage(fmt.Sprintf("Input tokens: %d", result.InputTokens))
		sc.showMessage(fmt.Sprintf("Output tokens: %d", result.OutputTokens))
	}

	out := ""
	if cmd.options.Bool("show-prompt") {
		out += "\n" + result.Prompt.Notes("") + result.Prompt.String() + "\n"
	}
	return msg(out + "\n**Explanation**:\n\n" + result.Explanation), nil
}

// comparisonPlay works out which play the explanation should be contrasted
// with. By default that is the move the player actually made, when the game
// history has one for this turn; `-vs <play>` names a different one, and
// `-vs off` asks for no comparison at all.
func (sc *ShellController) comparisonPlay(vs string) (*explainer.ComparisonRequest, error) {
	switch strings.ToLower(strings.TrimSpace(vs)) {
	case "off", "none", "no":
		return nil, nil
	case "":
		m := sc.playedThisTurn()
		if m == nil {
			return nil, nil
		}
		return &explainer.ComparisonRequest{Move: m, FromHistory: true}, nil
	}
	m, err := sc.game.ParseMove(sc.game.PlayerOnTurn(), sc.options.lowercaseMoves,
		strings.Fields(explainer.DottedPlay(vs)), false)
	if err != nil {
		return nil, fmt.Errorf("could not read the play to compare against (%s): %w", vs, err)
	}
	return &explainer.ComparisonRequest{Move: m}, nil
}

// playedThisTurn is the move the player on turn actually made from this
// position, according to the game history. It is nil when we have caught up
// with the end of the history, when the next event isn't a play, or when the
// play was challenged off - a phony that came back off the board is not
// something the simulation can evaluate.
func (sc *ShellController) playedThisTurn() *move.Move {
	if sc.game == nil {
		return nil
	}
	history := sc.game.History()
	if history == nil || sc.curTurnNum < 0 || sc.curTurnNum >= len(history.Events) {
		return nil
	}
	evt := history.Events[sc.curTurnNum]
	if int(evt.PlayerIndex) != sc.game.PlayerOnTurn() {
		return nil
	}
	switch evt.Type {
	case pb.GameEvent_TILE_PLACEMENT_MOVE, pb.GameEvent_EXCHANGE, pb.GameEvent_PASS:
	default:
		return nil
	}
	if sc.curTurnNum+1 < len(history.Events) &&
		history.Events[sc.curTurnNum+1].Type == pb.GameEvent_PHONY_TILES_RETURNED {
		return nil
	}
	m, err := game.MoveFromEvent(evt, sc.game.Alphabet(), sc.game.Board())
	if err != nil {
		log.Debug().Err(err).Msg("could not read the played move out of the game history")
		return nil
	}
	return m
}

// explainSimPlayCap stops explain's sim once the leading play has this many
// rollouts, as the analyzer does: past that point the plays still in
// contention are too close for more rollouts to matter.
const explainSimPlayCap = 10000

// explainSimParams reads the sim options `explain` accepts. Both the main run
// and the no-inference baseline are configured from one of these, so the only
// thing that differs between them is the read.
func (sc *ShellController) explainSimParams(options CmdOptions,
	compare *explainer.ComparisonRequest) (simParams, error) {

	var plies, threads int
	var err error
	if plies, err = options.IntDefault("plies", 5); err != nil {
		return simParams{}, err
	}
	if threads, err = options.IntDefault("threads", 0); err != nil {
		return simParams{}, err
	}

	stoppingCondition := montecarlo.StopNone
	if stopVal, err := options.IntDefault("stop", 99); err == nil {
		switch stopVal {
		case 90:
			stoppingCondition = montecarlo.Stop90
		case 95:
			stoppingCondition = montecarlo.Stop95
		case 98:
			stoppingCondition = montecarlo.Stop98
		case 99:
			stoppingCondition = montecarlo.Stop99
		case 999:
			stoppingCondition = montecarlo.Stop999
		}
	}

	// Handle known opponent rack if specified
	var kr []tilemapping.MachineLetter
	if knownOppRack := options.String("opprack"); knownOppRack != "" {
		knownOppRack = strings.ToUpper(knownOppRack)
		kr, err = tilemapping.ToMachineLetters(knownOppRack, sc.game.Alphabet())
		if err != nil {
			return simParams{}, err
		}
	}

	// The play we're comparing against has to be simmed however low it ranks,
	// and AvoidPruningMoves adds it to the sim when move generation didn't
	// produce it at all.
	params := simParams{
		threads:           threads,
		plies:             plies,
		stoppingCondition: stoppingCondition,
		knownOppRack:      kr,
		// The same rule `sim` and the analyzer use. The play being compared
		// is protected from pruning, so it ends with as many rollouts as the
		// most-sampled play.
		stopRule: defaultSimStopRule,
		bagCycle: true,
		playCap:  explainSimPlayCap,
	}
	if compare != nil && compare.Move != nil {
		params.avoidTrimMoves = []*move.Move{compare.Move}
	}
	return params, nil
}

// runSimulationForExplain runs the simulation the explanation is built on. It
// collects a heat map, which is where the follow-up tables and the lane
// breakdown come from.
func (sc *ShellController) runSimulationForExplain(params simParams) error {
	if sc.simmer == nil {
		return errors.New("simmer not initialized")
	}
	if sc.simmer.IsSimming() {
		// Stop any existing simulation
		sc.simCancel()
		for sc.simmer.IsSimming() {
			time.Sleep(10 * time.Millisecond)
		}
	}

	if err := sc.setSimmerParams(sc.simmer, params); err != nil {
		return err
	}
	if err := sc.simmer.SetCollectHeatmap(true); err != nil {
		return err
	}
	return sc.simmer.Simulate(context.Background())
}

// runBaselineSim sims the same plays with the read switched off, so the
// explanation can say what the read changed rather than only what it
// concluded.
//
// It runs on a simmer of its own. Re-running sc.simmer would take the heat map
// with it - SetCollectHeatmap opens a new temp file each time, orphaning the
// log the follow-up tables are built from - and the baseline has no use for
// one anyway. All it has to do is rank the plays.
func (sc *ShellController) runBaselineSim(params simParams) ([]montecarlo.CandidateStats, error) {
	calc, err := equity.NewCombinedStaticCalculator(
		sc.game.LexiconName(), sc.config, "", equity.PEGAdjustmentFilename)
	if err != nil {
		return nil, err
	}
	baseline := &montecarlo.Simmer{}
	baseline.Init(sc.game.Game, []equity.EquityCalculator{calc}, calc, sc.config)
	baseline.TryLoadWMP(sc.config.WGLConfig(), sc.game.LexiconName())

	params.inferMode = montecarlo.InferenceOff
	if err := sc.setSimmerParams(baseline, params); err != nil {
		return nil, err
	}
	if err := baseline.Simulate(context.Background()); err != nil {
		return nil, err
	}
	return baseline.CandidateStats(), nil
}

// inferForExplain takes a read on the opponent's rack. It returns nil, with no
// error, when the inference concluded nothing usable - a position where the
// last play was uninformative is a normal thing to explain, just without a
// read.
func (sc *ShellController) inferForExplain(options CmdOptions) (*rangefinder.InferenceSummary, error) {
	if sc.rangefinder == nil {
		return nil, errors.New("rangefinder not initialized")
	}
	timesec, err := options.IntDefault("infer-time", defaultExplainInferSeconds)
	if err != nil {
		return nil, err
	}
	if timesec <= 0 {
		return nil, errors.New("-infer-time must be a positive number of seconds")
	}

	// Go through the same preparation `infer` does, so the two agree about
	// every default except the time limit.
	params, err := sc.inferPrepare(&shellcmd{
		options: CmdOptions{"time": []string{strconv.Itoa(timesec)}},
	})
	if err != nil {
		return nil, err
	}
	sc.showMessage(fmt.Sprintf("Inferring the opponent's rack from their last play (%ds)...", timesec))
	if _, err := sc.inferRunSync(params); err != nil {
		return nil, err
	}
	return sc.rangefinder.InferenceSummary(explainer.InferredRacksShown), nil
}

// speedtest runs a brief simulation to measure computer performance
func (sc *ShellController) speedtest(cmd *shellcmd) (*Response, error) {
	// Save current game state
	savedGame := sc.game
	savedOptions := sc.options
	defer func() {
		// Restore game state
		sc.game = savedGame
		sc.options = savedOptions
	}()

	// Create a new options object for the test
	sc.options = NewShellOptions()

	// Load test CGP with lexicon NWL23
	cgpStr := "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ABEOQRU/BEEFGIR 0/0 0 lex NWL23; ld english;"
	err := sc.loadCGP(cgpStr)
	if err != nil {
		return nil, fmt.Errorf("failed to load test position: %w", err)
	}

	// Generate moves (top 40 for testing)
	if err := sc.genMoves(40); err != nil {
		return nil, err
	}

	if len(sc.curPlayList) == 0 {
		return nil, errors.New("no moves generated for test position")
	}

	// Set up simmer with 5 plies and autostop at 99%
	params := simParams{
		threads:           runtime.NumCPU(),
		plies:             5,
		stoppingCondition: montecarlo.Stop99,
	}

	err = sc.setSimmerParams(sc.simmer, params)
	if err != nil {
		return nil, fmt.Errorf("failed to prepare simulation: %w", err)
	}

	// Record start time and node count
	startTime := time.Now()
	startNodes := sc.simmer.NodeCount()

	// Create a context with 10-second timeout
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// Run simulation
	err = sc.simmer.Simulate(ctx)
	if err != nil && err != context.DeadlineExceeded && err != context.Canceled {
		return nil, fmt.Errorf("simulation failed: %w", err)
	}

	// Calculate elapsed time and nodes processed
	elapsed := time.Since(startTime)
	endNodes := sc.simmer.NodeCount()
	nodesProcessed := endNodes - startNodes

	// Calculate nodes per second
	nps := float64(nodesProcessed) / elapsed.Seconds()

	// Clean up
	sc.simmer.Reset()

	// Report results
	if nps < 7500 {
		return msg(fmt.Sprintf("Your computer achieved %.0f nodes/sec. This is below the recommended 7500 nps.\n"+
			"Your computer may be too slow for volunteering, or you may want to close other applications.", nps)), nil
	}

	return msg(fmt.Sprintf("Your computer achieved %.0f nodes/sec. You're good to volunteer!", nps)), nil
}

// parseSimOptions parses command-line style options into CmdOptions
func parseSimOptions(fields []string) CmdOptions {
	fmt.Println("PARSESIMOPTIONS", fields)
	options := make(CmdOptions)
	lastWasOption := false
	lastOption := ""

	for _, field := range fields {
		// Only treat as option if it starts with '-' and is not a negative number and is not a single dash
		if strings.HasPrefix(field, "-") && len(field) > 1 && (field[1] < '0' || field[1] > '9') {
			// option
			lastWasOption = true
			lastOption = field[1:]
			continue
		}
		if lastWasOption {
			lastWasOption = false
			options[lastOption] = append(options[lastOption], field)
		}
	}

	return options
}

func (sc *ShellController) buildWMP(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil {
		return nil, errors.New("usage: build-wmp <lexicon>")
	}
	lexicon := cmd.args[0]

	_, err := wmppkg.EnsureWMP(sc.config.WGLConfig(), lexicon)
	if err != nil {
		return nil, err
	}
	return msg(fmt.Sprintf("WMP for %s built successfully.", lexicon)), nil
}
