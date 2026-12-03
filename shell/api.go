package shell

import (
	"bytes"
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
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/turnplayer"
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

// checkConfigKey refuses a key setconfig doesn't set (it would be written
// to the config file and never read).
func checkConfigKey(key string) error {
	switch {
	case key == config.ConfigTtableMemFraction:
		return errors.New("ttable-mem-fraction is now endgame-hash: `set endgame-hash 25%`, or a size in MB")
	case !slices.Contains(config.Keys, key):
		return fmt.Errorf("%q is not a config key; the keys are: %s", key, strings.Join(config.Keys, ", "))
	}
	return nil
}

func (sc *ShellController) setConfig(cmd *shellcmd) (*Response, error) {
	if cmd.args == nil || len(cmd.args) < 2 {
		return nil, errors.New("usage: setconfig <key> <value>")
	}

	key := cmd.args[0]
	value := cmd.args[1]
	if err := checkConfigKey(key); err != nil {
		return nil, err
	}

	// Set the configuration value
	sc.config.Persist(key, value)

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
	g, err := turnplayer.NewBaseTurnPlayer(sc.config, &opts, players)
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
	return sc.simRunning() ||
		sc.inferRunning() ||
		sc.searchRunning() ||
		sc.botBusy ||
		sc.volunteerBusy.Load()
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
		sc.config.Persist(config.ConfigAliases, sc.aliases)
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
		sc.config.Persist(config.ConfigAliases, sc.aliases)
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
			return nil, errors.New("no simulation stats available - run a sim first")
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

		// The first seating of a pair unless -half says which.
		half, err := options.IntDefault("half", 1)
		if err != nil || half < 1 || half > 2 {
			return nil, errors.New("-half takes 1 or 2")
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
	// The engine's leave values: those of the default lexicon, on an empty
	// board of the default layout.
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	cgp, err := emptyBoardCGP(sc.config.GetString(config.ConfigDefaultLexicon),
		sc.config.GetString(config.ConfigDefaultLetterDistribution),
		sc.config.GetString(config.ConfigDefaultBoardLayout))
	if err != nil {
		return nil, err
	}
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, sc.engineFailed(err)
	}
	v, err := sc.engineLeaveValue(cmd.args[0])
	if err != nil {
		return nil, err
	}
	return msg(strconv.FormatFloat(v, 'f', 3, 64)), nil
}

// engineLeaveValue is the value of the leave `tiles` by the leave values of
// the engine's position.
func (sc *ShellController) engineLeaveValue(tiles string) (float64, error) {
	e, err := sc.engine()
	if err != nil {
		return 0, err
	}
	lines, err := e.Command("leave " + tiles)
	if err != nil {
		return 0, sc.engineFailed(err)
	}
	for _, l := range lines {
		if v, ok := strings.CutPrefix(l, "leave "); ok {
			return strconv.ParseFloat(v, 64)
		}
	}
	return 0, errors.New("the engine gave no leave value")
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
	// The engine's win table.
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	lines, err := e.Command(fmt.Sprintf("winpct %d %d", spread, tilesRemaining))
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	for _, l := range lines {
		if v, ok := strings.CutPrefix(l, "winpct "); ok {
			wpct, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return nil, err
			}
			return msg(fmt.Sprintf("Win percentage: %.2f%%", wpct*100)), nil
		}
	}
	return nil, errors.New("the engine gave no win percentage")
}

func (sc *ShellController) mleval(cmd *shellcmd) (*Response, error) {
	oppBingo, known := sc.game.MLTurnsSinceOppBingo()
	if _, given := cmd.options["oppbingo"]; given {
		n, err := cmd.options.Int("oppbingo")
		if err != nil || n < 0 {
			return nil, errors.New("-oppbingo takes the opponent's turns since their last bingo (0 or more)")
		}
		oppBingo = n
	} else if !known {
		sc.showMessage(fmt.Sprintf("The game's record doesn't go back to the opponent's last bingo: "+
			"the net is told it was %d turns ago. Give -oppbingo <turns> to say when it was.", oppBingo))
	}
	if len(cmd.args) > 0 {
		m, err := sc.game.ParseMove(sc.game.PlayerOnTurn(), sc.options.lowercaseMoves, cmd.args, false)
		if err != nil {
			return nil, err
		}
		evals, err := sc.engineMLEval([]*move.Move{m}, oppBingo)
		if err != nil {
			return nil, err
		}
		return msg(fmt.Sprintf("MLEval for %s: %s",
			m.ShortDescription(), sc.mlevalDescription(m, evals, 0))), nil
	}
	// Every move of the list, best value first.
	if len(sc.curPlayList) == 0 {
		return nil, errors.New("no moves to evaluate: generate them first (gen), or give a move")
	}
	evals, err := sc.engineMLEval(sc.curPlayList, oppBingo)
	if err != nil {
		return nil, err
	}
	order := make([]int, len(sc.curPlayList))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		return evals.Value[order[a]] > evals.Value[order[b]]
	})
	for rank, i := range order {
		m := sc.curPlayList[i]
		sc.showMessage(fmt.Sprintf("%d) %s: %s (was #%d)",
			rank+1, m.ShortDescription(), sc.mlevalDescription(m, evals, i), i+1))
	}
	return msg("MLEval for all moves completed."), nil
}

// mlOutputs are the value net's outputs for a list of moves, in its
// order.
type mlOutputs struct {
	Value     []float32 // win prediction value
	Spread    []float32 // predicted spread change, tanh-scaled (see game.NormalizeSpreadForML)
	BingoProb []float32 // P(opponent bingos on the next turn)
	OppScore  []float32 // opponent's predicted next-turn score, points
}

// engineMLEval is the value net's answers for moves in the position, from
// the engine, as one batch: the configured net (triton-model-name) for the
// game's lexicon, on Triton or ONNX Runtime as configured, told the
// opponent's last move (the position's) and their turns since their last
// bingo.
func (sc *ShellController) engineMLEval(moves []*move.Move, oppBingo int) (*mlOutputs, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	model, err := game.EngineMLModel(sc.config, sc.config.GetString(config.ConfigTritonModelName),
		sc.game.LexiconName(), sc.game.Rules().LetterDistribution())
	if err != nil {
		return nil, err
	}
	// The settings each time: the configuration may have changed.
	for _, o := range append(game.EngineMLOptions(sc.config), [2]string{"Model", model}) {
		if _, err := e.Command("setoption name " + o[0] + " value " + o[1]); err != nil {
			return nil, sc.engineFailed(err)
		}
	}
	if _, err := e.SetPosition(sc.positionCGP()); err != nil {
		return nil, sc.engineFailed(err)
	}
	line := fmt.Sprintf("mleval oppbingo %d", oppBingo)
	for _, m := range moves {
		line += " " + sc.siuMove(m)
	}
	lines, err := e.Command(line)
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	return parseMLEval(lines, len(moves))
}

// parseMLEval reads the engine's `mleval` lines, n in the order asked:
// `mleval <move> value <hex> spread <hex> [oppbingoprob <hex>] [oppscore
// <hex>]`, each output's float bits.
func parseMLEval(lines []string, n int) (*mlOutputs, error) {
	out := &mlOutputs{}
	heads := map[string]*[]float32{
		"value": &out.Value, "spread": &out.Spread,
		"oppbingoprob": &out.BingoProb, "oppscore": &out.OppScore,
	}
	got := 0
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 4 || f[0] != "mleval" {
			continue
		}
		for k := 2; k+1 < len(f); k += 2 {
			dst, ok := heads[f[k]]
			bits, err := strconv.ParseUint(f[k+1], 16, 32)
			if !ok || err != nil {
				return nil, fmt.Errorf("unreadable engine line %q", l)
			}
			*dst = append(*dst, math.Float32frombits(uint32(bits)))
		}
		got++
	}
	if got != n || len(out.Value) != n {
		return nil, fmt.Errorf("the engine evaluated %d moves of %d", got, n)
	}
	return out, nil
}

// mlevalDescription formats the net's outputs for candidate i: the value
// (P(win) - P(loss)), as a win percentage counting draws as half; when the
// model exports them, the mover's expected final spread (spread now, plus
// the play's score, plus the predicted change to the end), the chance the
// opponent bingos next turn and the opponent's predicted next score.
func (sc *ShellController) mlevalDescription(m *move.Move, out *mlOutputs, i int) string {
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

	// A 5-ply sim for 5 seconds on every core.
	if err := sc.runEngineSimWait(CmdOptions{"plies": {"5"}, "maxtime": {"5"}}, ""); err != nil {
		return nil, fmt.Errorf("simulation failed: %w", err)
	}
	sc.esim.mu.Lock()
	nodes, ms := sc.esim.nodes, sc.esim.ms
	sc.esim.mu.Unlock()
	if ms <= 0 {
		return nil, errors.New("the sim ended before its first progress report")
	}
	nps := float64(nodes) * 1000 / float64(ms)

	// Report results
	if nps < 75000 {
		return msg(fmt.Sprintf("Your computer achieved %.0f nodes/sec. This is below the recommended 75000 nps.\n"+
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
