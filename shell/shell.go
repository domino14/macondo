package shell

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/chzyer/readline"
	wglconfig "github.com/domino14/word-golib/config"
	"github.com/domino14/word-golib/tilemapping"
	"github.com/kballard/go-shellquote"
	"github.com/rs/zerolog/log"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/alphadawg"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/simstats"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/turnplayer"
)

const (
	SimLog     = "./macondo-simlog"
	InferLog   = "./macondo-inferlog"
	PEGLog     = "./macondo-peglog"
	EndgameLog = "./macondo-endgamelog"
)

const eliteBotShellTimeout = time.Duration(1) * time.Minute

var (
	errNoData         = errors.New("no data in this line")
	errMacondoSolving = errors.New("macondo is busy working on a solution to a position")
	errNoGame         = errors.New("please load a game first with the `load` command")
)

// needGame is errNoGame when no game is loaded, for the commands that read
// or change one.
func (sc *ShellController) needGame() error {
	if sc.game == nil {
		return errNoGame
	}
	return nil
}

var backtickRegex = regexp.MustCompile("`([^`]*)`")

// Options to configure the interactve shell
type ShellOptions struct {
	turnplayer.GameOptions
	lowercaseMoves bool
}

func NewShellOptions() *ShellOptions {
	return &ShellOptions{
		GameOptions: turnplayer.GameOptions{
			Lexicon:       nil,
			ChallengeRule: pb.ChallengeRule_DOUBLE,
		},
		lowercaseMoves: false,
	}
}

func (opts *ShellOptions) Show(key string) (bool, string) {
	switch key {
	case "lexicon":
		return true, opts.Lexicon.ToDisplayString()
	case "lower":
		return true, fmt.Sprintf("%v", opts.lowercaseMoves)
	case "challenge":
		rule := turnplayer.ShowChallengeRule(opts.ChallengeRule)
		return true, fmt.Sprintf("%v", rule)
	case "board":
		return true, opts.BoardLayoutName
	case "variant":
		return true, string(opts.Variant)
	default:
		return false, "No such option: " + key
	}
}

// ShowConfig shows a config value from the shell controller
func (sc *ShellController) ShowConfig(key string) (bool, string) {
	switch key {
	case "endgame-hash":
		mb, note := sc.config.EndgameHashMB()
		how := "set"
		switch {
		case note != "":
			how = note
		case sc.config.GetInt(config.ConfigEndgameHash) > 0:
		case sc.config.InConfig(config.ConfigTtableMemFraction):
			how = "from ttable-mem-fraction"
		default:
			how = "a quarter of memory"
		}
		return true, fmt.Sprintf("%d MB (%s)", mb, how)
	default:
		return false, "No such config option: " + key
	}
}

func (opts *ShellOptions) ToDisplayText() string {
	keys := []string{"lexicon", "challenge", "lower", "board", "variant"}
	out := strings.Builder{}
	out.WriteString("Settings:\n")
	for _, key := range keys {
		_, val := opts.Show(key)
		out.WriteString("  " + key + ": ")
		out.WriteString(val + "\n")
	}
	return out.String()
}

// ToDisplayTextWithConfig includes both options and config settings
func (sc *ShellController) ToDisplayTextWithConfig() string {
	out := strings.Builder{}
	out.WriteString(sc.options.ToDisplayText())

	// Add config settings
	configKeys := []string{"endgame-hash"}
	for _, key := range configKeys {
		_, val := sc.ShowConfig(key)
		out.WriteString("  " + key + ": ")
		out.WriteString(val + "\n")
	}
	return out.String()
}

type ShellController struct {
	l        *readline.Instance
	config   *config.Config
	execPath string

	options *ShellOptions
	aliases map[string]string

	game *turnplayer.BaseTurnPlayer

	// eng is the engine session the searches run in (engine.go).
	eng *siuengine.Engine
	// tableMB is the size the engine's endgame table is set to.
	tableMB int
	// esim is the engine's last sim for the shell (enginesim.go), and
	// simLogNext has the next one write its rollout log.
	esim       *engineSim
	simLogNext bool
	// simExtra is added to the next sim's go line (explain's read time).
	simExtra string
	// eread is the engine's last read for the shell (engineinfer.go), and
	// inferLogNext has the next one written to InferLog.
	eread        *inferRead
	inferLogNext bool
	// esearch is the engine's last endgame or pre-endgame for the shell
	// (engineendgame.go).
	esearch *engineSearch

	gameRunnerCtx     context.Context
	gameRunnerCancel  context.CancelFunc
	gameRunnerRunning bool
	gameRunnerTicker  *time.Ticker

	curTurnNum int
	curMode    Mode

	curPlayList []*move.Move
	// botBusy: the engine is playing aiplay's turn.
	botBusy bool

	simStats *simstats.SimStats

	// lines are the game's lines, the main line and the variations; the
	// current line's record is the game's history (see initLines).
	lines *session.Lines

	macondoVersion string
	aiexplainer    *explainer.Service

	// Volunteer mode state
	// The volunteer loop's state, read and written from its goroutine and
	// the shell's.
	volunteerMode atomic.Bool
	volunteerStop atomic.Bool // stop after the current job
	volunteerBusy atomic.Bool // a job being analyzed (the engine busy)
	// volunteerThreads is `volunteer -threads`: the analysis's threads
	// (0: the engine's, all cores).
	volunteerThreads int
	volunteerCtx     context.Context
	volunteerCancel  context.CancelFunc

	// Local analysis persistence
	gameSource    string                      // source identifier for the currently loaded game
	analysisStore *gameanalysis.AnalysisStore // lazily opened SQLite store

	// Puzzle set opened by the `puzzle` command
	puzzleSet  []*pgRecord
	puzzleFile string
	puzzleIdx  int

	// Where `puzzle keep` files the puzzles worth keeping, and which ones are
	// already there. Keyed by pgKeepKey.
	puzzleKeepFile string
	puzzleKept     map[string]bool
}

type Mode int

const (
	StandardMode Mode = iota
	InvalidMode
)

// getAnalysisStore returns the lazily-opened local analysis store.
// Returns an error if the store cannot be opened.
func (sc *ShellController) getAnalysisStore() (*gameanalysis.AnalysisStore, error) {
	if sc.analysisStore != nil {
		return sc.analysisStore, nil
	}
	dataPath := sc.config.GetString(config.ConfigDataPath)
	store, err := gameanalysis.OpenStore(dataPath)
	if err != nil {
		return nil, fmt.Errorf("open analysis store: %w", err)
	}
	sc.analysisStore = store
	return store, nil
}

func filterInput(r rune) (rune, bool) {
	switch r {
	// block CtrlZ feature
	case readline.CharCtrlZ:
		return r, false
	}
	return r, true
}

// writeln writes msg and its newline in one write. Readline's Stdout
// redraws its prompt after every write while it waits for input, wiping
// the row the cursor is on first: a newline written on its own would wipe
// the message's last row, prompt and all.
func writeln(msg string, w io.Writer) {
	io.WriteString(w, msg+"\n")
}

func formatMessage(msg string) string {
	formattedMsg := backtickRegex.ReplaceAllStringFunc(msg, func(match string) string {
		content := match[1 : len(match)-1] // Remove the backticks
		return underlineText(content)
	})
	return formattedMsg
}

func (sc *ShellController) showMessage(msg string) {
	formattedMsg := formatMessage(msg)
	writeln(formattedMsg, os.Stdout)
}

func underlineText(text string) string {
	return "\x1b[4m" + text + "\x1b[0m"
}

func (sc *ShellController) showError(err error) {
	repr := "Error: " + err.Error()
	if !board.ColorSupport {
		sc.showMessage(repr)
		return
	}
	sc.showMessage(fmt.Sprintf("\033[1;31m%s\033[0m", repr))
}

func NewShellController(cfg *config.Config, execPath, gitVersion string) *ShellController {
	opts := NewShellOptions()
	opts.SetDefaults(cfg)
	gamesource.UserAgent = "Macondo / " + gitVersion

	// Load aliases from config
	aliases := make(map[string]string)
	if aliasesFromConfig := cfg.GetStringMapString(config.ConfigAliases); aliasesFromConfig != nil {
		aliases = aliasesFromConfig
	}

	// Create a partial ShellController so we can create the autocompleter
	sc := &ShellController{
		config:         cfg,
		execPath:       execPath,
		options:        opts,
		aliases:        aliases,
		macondoVersion: gitVersion,
	}

	// Create the autocompleter with reference to the controller
	completer := NewShellCompleter(sc)

	// Now create the readline instance with autocomplete enabled
	prompt := "macondo>"
	if os.Getenv("NO_COLOR") == "" {
		prompt = fmt.Sprintf("\033[31m%s\033[0m", prompt)
	}
	l, err := readline.NewEx(&readline.Config{
		Prompt:          prompt + " ",
		HistoryFile:     "/tmp/readline.tmp",
		EOFPrompt:       "exit",
		InterruptPrompt: "^C",

		HistorySearchFold:   true,
		FuncFilterInputRune: filterInput,
		AutoComplete:        completer,
	})

	if err != nil {
		panic(err)
	}

	// Set the readline instance on the controller
	sc.l = l

	return sc
}

func (sc *ShellController) Cleanup() {
	sc.closeEngine()
}

// fetchLeaves downloads a leave-values file unless it is already on disk.
// Nothing here is required: an older lexicon may have no leaves published at
// all, and only a handful have a SuperCrosswordGame set, so a file that isn't
// there is reported as the ordinary fact it is rather than as an error.
func fetchLeaves(cfg *wglconfig.Config, name, description string) {
	err := dataloaders.EnsureKLV(name, cfg)
	switch {
	case err == nil:
	case errors.Is(err, dataloaders.ErrNotPublished):
		log.Info().Str("leaves", name+dataloaders.LeavesExtension).
			Msgf("no %s are published; skipping", description)
	default:
		log.Info().Err(err).Str("leaves", name+dataloaders.LeavesExtension).
			Msgf("could not fetch %s", description)
	}
}

func (sc *ShellController) Set(key string, args []string) (string, error) {
	var err error
	var ret string
	switch key {
	case "lexicon":
		if sc.IsPlaying() {
			msg := "Cannot change the lexicon while a game is active (try `unload` to quit game)"
			err = errors.New(msg)
		} else {
			err = sc.options.SetLexicon(args, sc.config.WGLConfig())
			if err == nil {
				// Overwrite the config options since other parts of the code
				// use these to determine the lexicon
				sc.config.Persist(config.ConfigDefaultLexicon, sc.options.Lexicon.Name)
				sc.config.Persist(config.ConfigDefaultLetterDistribution, sc.options.Lexicon.Distribution)
				err = sc.config.Write()
				if err != nil {
					log.Err(err).Msg("error-writing-config")
				}
				// Fetch this lexicon's leave values if they aren't on disk,
				// both the normal and the SuperCrosswordGame set. Like the WMP
				// build below, this is worth waiting for during an interactive
				// lexicon switch: without its own leaves a lexicon falls back
				// to a relative's, and without any it plays greedily.
				lexName := sc.options.Lexicon.Name
				fetchLeaves(sc.config.WGLConfig(), lexName,
					"leave values for "+lexName)
				fetchLeaves(sc.config.WGLConfig(), "super-"+lexName,
					"SuperCrosswordGame leave values for "+lexName)
			}
			_, ret = sc.options.Show("lexicon")
		}
	case "board":
		if sc.IsPlaying() {
			msg := "Cannot change the board layout while a game is active (try `unload` to quit game)"
			err = errors.New(msg)
		} else {
			err = sc.options.SetBoardLayoutName(args[0])
			if err == nil {
				sc.config.Persist(config.ConfigDefaultBoardLayout, sc.options.BoardLayoutName)
				err = sc.config.Write()
				if err != nil {
					log.Err(err).Msg("error-writing-config")
				}
			}
			_, ret = sc.options.Show("board")
		}
	case "variant":
		if sc.IsPlaying() {
			msg := "Cannot change the variant while a game is active (try `unload` to quit game)"
			err = errors.New(msg)
		} else {
			err = sc.options.SetVariant(args[0])
			if err == nil && game.IsWordSmog(sc.options.Variant) {
				// WordSmog plays out of an alpha dawg; fetch it now rather
				// than at game creation time, since this is the interactive
				// moment where waiting for a download is acceptable.
				err = alphadawg.EnsureKAD(sc.options.Lexicon.Name, sc.config.WGLConfig())
			}
			_, ret = sc.options.Show("variant")
		}
	case "challenge":
		err = sc.options.SetChallenge(args[0])
		_, ret = sc.options.Show("challenge")
		// Allow the challenge rule to be changed in the middle of a game.
		if err != nil && sc.game != nil {
			sc.game.SetChallengeRule(sc.options.ChallengeRule)
		}
	case "lower":
		val, err := strconv.ParseBool(args[0])
		if err == nil {
			sc.options.lowercaseMoves = val
			ret = strconv.FormatBool(val)
		} else {
			err = errors.New("Valid options: 'true', 'false'")
		}
	case "endgame-hash":
		ret, err = sc.setEndgameHash(args[0])
	case "ttable-mem-fraction":
		err = errors.New("ttable-mem-fraction is now endgame-hash, a size in MB or a share of memory: `set endgame-hash 25%`")
	default:
		err = errors.New("No such option: " + key)
	}
	if err == nil {
		return ret, nil
	} else {
		return "", err
	}
}

func (sc *ShellController) initGameDataStructures() error {
	// The engine values moves with the lexicon's leaves, and never
	// downloads them: fetch them now if they're missing. A lexicon may
	// have none published, so that's not an error.
	leavefile := ""
	if sc.game.Board().Dim() == 21 {
		leavefile = "super-leaves.klv2"
	}
	if err := dataloaders.EnsureLeaves(sc.config.WGLConfig(), leavefile, sc.game.LexiconName()); err != nil {
		log.Info().Err(err).Str("lexicon", sc.game.LexiconName()).Msg("no leave values for this lexicon")
	}
	// A new game: the play list and the last searches' results go.
	sc.curPlayList = nil
	sc.simStats = nil
	sc.esim = nil
	sc.eread = nil
	sc.esearch = nil
	sc.initLines()
	return nil
}

// initLines starts the game's lines with one, the main line: the game's
// record. The current line's record is the game's history itself, so
// whatever changes the game's record (a move, a challenge, a rack)
// changes the current line; commitMove keeps a move made at an earlier
// turn as a variation, and switching lines makes a game of the line's
// record (useLine).
func (sc *ShellController) initLines() {
	sc.lines = nil
	if sc.game != nil && sc.game.History() != nil {
		sc.lines = session.NewLines(sc.game.History())
	}
}

func lineName(id int) string {
	if id == 0 {
		return "main line"
	}
	return fmt.Sprintf("variation %d", id)
}

// eventString is a record's move as the shell writes moves.
func eventString(e *pb.GameEvent) string {
	switch e.Type {
	case pb.GameEvent_TILE_PLACEMENT_MOVE:
		return e.Position + " " + e.PlayedTiles
	case pb.GameEvent_EXCHANGE:
		return "exch " + e.Exchanged
	case pb.GameEvent_PASS:
		return "pass"
	case pb.GameEvent_PHONY_TILES_RETURNED:
		return "phony taken off"
	case pb.GameEvent_CHALLENGE_BONUS:
		return "challenge bonus"
	case pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
		return "challenge lost"
	default:
		return strings.ToLower(e.Type.String())
	}
}

// variationList lists the game's lines: the main line, then each
// variation with the turn where it parts from the main line, its move
// there, and its length. The current line is starred.
func (sc *ShellController) variationList() (*Response, error) {
	if sc.lines == nil || len(sc.lines.All()) == 1 {
		return msg("No variations exist yet."), nil
	}
	var out strings.Builder
	for _, l := range sc.lines.All() {
		mark := "  "
		if l == sc.lines.Current() {
			mark = "* "
		}
		evts := l.History().Events
		n := len(evts)
		if l.ID == 0 {
			fmt.Fprintf(&out, "%smain: %d turn%s\n", mark, n, pluralize(n))
			continue
		}
		p := sc.lines.Parts(l)
		from := "(ends at the main line's turn)"
		if p < n {
			from = eventString(evts[p])
		}
		fmt.Fprintf(&out, "%s%d: at turn %d, %s (%d turn%s)\n", mark, l.ID, p, from, n, pluralize(n))
	}
	return msg(out.String()), nil
}

// variationInfo shows the current line and turn.
func (sc *ShellController) variationInfo() (*Response, error) {
	if sc.lines == nil {
		return nil, errors.New("please load a game first")
	}
	return msg(fmt.Sprintf("Currently on %s, turn %d", lineName(sc.lines.Current().ID), sc.curTurnNum)), nil
}

// variationSwitch switches to another line, after its first move of its
// own (where it parts from the line it's switched from); 'p' goes back to
// before it, 'n' through the rest.
func (sc *ShellController) variationSwitch(varID int) (*Response, error) {
	if sc.lines == nil {
		return nil, errors.New("please load a game first")
	}
	from := sc.lines.Current()
	to := sc.lines.Find(varID)
	if to == nil {
		return nil, fmt.Errorf("%s not found", lineName(varID))
	}
	turn := min(sc.curTurnNum, len(to.History().Events))
	if to != from {
		turn = session.Common(from, to)
		if turn < len(to.History().Events) {
			turn++
		}
	}
	if err := sc.lines.Switch(varID); err != nil {
		return nil, err
	}
	if err := sc.useLine(turn); err != nil {
		return nil, err
	}
	sc.showMessage(fmt.Sprintf("[Switched to %s, turn %d]", lineName(varID), turn))
	return msg(sc.game.ToDisplayText()), nil
}

// useLine makes the shell's game the current line's, at a turn.
func (sc *ShellController) useLine(turn int) error {
	g, err := game.NewFromHistory(sc.lines.Current().History(), sc.game.Rules(), turn)
	if err != nil {
		return err
	}
	bot := &turnplayer.BaseTurnPlayer{Game: g}
	bot.SetBackupMode(game.InteractiveGameplayMode)
	sc.game = bot
	sc.curTurnNum = turn
	// The last searches' results are of another position.
	sc.curPlayList = nil
	sc.simStats = nil
	sc.esim = nil
	sc.eread = nil
	sc.esearch = nil
	return nil
}

// variationDelete deletes a variation (not the main line, nor the current
// line).
func (sc *ShellController) variationDelete(varIDStr string) (*Response, error) {
	varID, err := strconv.Atoi(varIDStr)
	if err != nil {
		return nil, fmt.Errorf("invalid variation ID: %s", varIDStr)
	}
	if sc.lines == nil {
		return nil, errors.New("please load a game first")
	}
	if varID == 0 {
		return nil, errors.New("cannot delete the main line (promote a variation first)")
	}
	if sc.lines.Current().ID == varID {
		return nil, errors.New("cannot delete the current variation - switch to a different variation first")
	}
	if err := sc.lines.Delete(varID); err != nil {
		return nil, err
	}
	return msg(fmt.Sprintf("Variation %d deleted", varID)), nil
}

// variationPromote makes a variation the main line; the main line takes
// its number.
func (sc *ShellController) variationPromote(varIDStr string) (*Response, error) {
	varID, err := strconv.Atoi(varIDStr)
	if err != nil {
		return nil, fmt.Errorf("invalid variation ID: %s", varIDStr)
	}
	if varID == 0 {
		return nil, errors.New("variation is already the main line")
	}
	if sc.lines == nil {
		return nil, errors.New("please load a game first")
	}
	if err := sc.lines.Promote(varID); err != nil {
		return nil, err
	}
	return msg(fmt.Sprintf("Variation %d promoted to main line; the old main line is variation %d", varID, varID)), nil
}

func pluralize(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func (sc *ShellController) IsPlaying() bool {
	return sc.game != nil && sc.game.IsPlaying()
}

func (sc *ShellController) loadGCG(args []string) error {
	var err error
	var history *pb.GameHistory
	// A Woogles game's or annotated game's link, or an annotated
	// cross-tables game's, loads as its ID does.
	link := args[0]
	if link == "web" && len(args) > 1 {
		link = args[1]
	}
	if id := gamesource.WooglesID(link); id != "" {
		args = []string{"woogles", id}
	} else if id := gamesource.CrossTablesID(link); id != "" {
		args = []string{"xt", id}
	}
	// Try to parse filepath as a network path.
	if args[0] == "xt" {
		if len(args) < 2 {
			return errors.New("need to provide a cross-tables game id")
		}
		history, err = gamesource.CrossTables(sc.config, args[1])
		if err != nil {
			return err
		}
		sc.gameSource = "xt:" + args[1]
	} else if args[0] == "woogles" {
		if len(args) < 2 {
			return errors.New("need to provide a woogles game id")
		}
		history, err = gamesource.Woogles(sc.config, args[1])
		if err != nil {
			return err
		}
		sc.gameSource = "woog:" + args[1]
	} else if args[0] == "web" {
		if len(args) < 2 {
			return errors.New("need to provide a web URL")
		}
		history, err = gamesource.Web(sc.config, args[1])
		if err != nil {
			return err
		}
		sc.gameSource = args[1]
	} else {
		history, err = gcgio.ParseGCG(sc.config, gamesource.ExpandHome(args[0]))
		if err != nil {
			return err
		}
		sc.gameSource = args[0]
	}
	log.Debug().Msgf("Loaded game repr; players: %v", history.Players)
	lexicon := history.Lexicon
	if lexicon == "" {
		lexicon = sc.config.GetString(config.ConfigDefaultLexicon)
		log.Info().Msgf("gcg file had no lexicon, so using default lexicon %v",
			lexicon)
	}
	if err := turnplayer.EnsureKWG(lexicon, sc.config.WGLConfig()); err != nil {
		return fmt.Errorf("could not ensure lexicon %s: %w", lexicon, err)
	}
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(sc.config, lexicon, boardLayout, ldName, variant)
	if err != nil {
		return err
	}
	g, err := game.NewFromHistory(history, rules, 0)
	if err != nil {
		return err
	}
	sc.game = &turnplayer.BaseTurnPlayer{Game: g}
	sc.game.SetBackupMode(game.InteractiveGameplayMode)

	// Set challenge rule to double by default. This can be overridden.
	sc.game.SetChallengeRule(pb.ChallengeRule_DOUBLE)

	return sc.initGameDataStructures()
}

// lexiconFromCGP extracts the lexicon name from the ops field of a CGP string
// (the semicolon-separated key-value pairs after the 4th space-delimited
// field). Returns "" if no "lex" op is present.
func lexiconFromCGP(cgpstr string) string {
	fields := strings.SplitN(cgpstr, " ", 5)
	if len(fields) < 5 {
		return ""
	}
	for _, op := range strings.Split(fields[4], ";") {
		op = strings.TrimSpace(op)
		parts := strings.SplitN(op, " ", 2)
		if len(parts) == 2 && parts[0] == "lex" {
			return strings.TrimSpace(parts[1])
		}
	}
	return ""
}

func (sc *ShellController) loadCGP(cgpstr string) error {
	// Ensure the KWG is present before ParseCGP tries to load it.
	// If the CGP has no "lex" op, ParseCGP defaults to NWL23; fall back
	// to the configured default lexicon so the same download behaviour
	// applies there too.
	lex := lexiconFromCGP(cgpstr)
	if lex == "" {
		lex = sc.config.GetString(config.ConfigDefaultLexicon)
	}
	if err := turnplayer.EnsureKWG(lex, sc.config.WGLConfig()); err != nil {
		return fmt.Errorf("could not ensure lexicon %s: %w", lex, err)
	}
	g, err := cgp.ParseCGP(sc.config, cgpstr)
	if err != nil {
		return err
	}
	lexicon := g.History().Lexicon
	if lexicon == "" {
		lexicon = sc.config.GetString(config.ConfigDefaultLexicon)
		log.Info().Msgf("cgp file had no lexicon, so using default lexicon %v",
			lexicon)
	}

	sc.game = &turnplayer.BaseTurnPlayer{Game: g.Game}
	sc.game.SetBackupMode(game.InteractiveGameplayMode)

	// Set challenge rule to double by default. This can be overridden.
	// XXX: can read from cgp file.
	sc.game.SetChallengeRule(pb.ChallengeRule_DOUBLE)

	sc.game.RecalculateBoard()
	return sc.initGameDataStructures()
}

func (sc *ShellController) setToTurn(turnnum int) error {

	if sc.game == nil {
		return errors.New("please load a game first with the `load` command")
	}
	err := sc.game.PlayToTurn(turnnum)
	if err != nil {
		return err
	}
	log.Debug().Msgf("Set to turn %v", turnnum)
	sc.curPlayList = nil
	sc.curTurnNum = sc.game.Turn()
	if sc.curTurnNum != turnnum {
		return errors.New("unexpected turn number")
	}

	return nil
}

func moveTableHeader() string {
	return "     Move                Leave  Score Equity"
}

func MoveTableRow(idx int, m *move.Move, alph *tilemapping.TileMapping, bd *board.GameBoard) string {
	return fmt.Sprintf("%3d: %-20s%-7s%5d %6.2f", idx+1,
		bd.MoveDescriptionWithPlaythrough(m), m.Leave().UserVisible(alph), m.Score(), m.Equity())
}

// endgameSequenceString renders the endgame's best sequence. numSearched is how
// many of the leading moves the search actually solved; anything past that came
// from the greedy playout and is marked as an estimate.
func (sc *ShellController) endgameSequenceString(moves []*move.Move, numSearched int) string {
	var sb strings.Builder
	bd := sc.game.Board().Copy()
	sb.WriteString("Best move: ")
	sb.WriteString(bd.MoveDescriptionWithPlaythrough(moves[0]) + "\n")
	sb.WriteString("Best sequence:\n")
	for idx, m := range moves {
		marker := ""
		if idx >= numSearched {
			marker = estimatedMoveMarker
		}
		fmt.Fprintf(&sb, "%d) %s%v (%d)\n", idx+1, marker, bd.MoveDescriptionWithPlaythrough(m), m.Score())
		bd.PlaceMoveTiles(m)
	}
	if numSearched < len(moves) {
		fmt.Fprintf(&sb, "(%s = estimated by greedy playout past the search depth)\n",
			estimatedMoveMarker)
	}
	return sb.String()
}

func (sc *ShellController) genMovesAndDescription(numPlays int) (string, error) {
	if err := sc.genMoves(numPlays); err != nil {
		return "", err
	}
	return sc.displayMoveList(0), nil
}

// moveListPreview is how many plays the shell shows of a list it was not
// asked to show in full; `list` shows the rest.
const moveListPreview = 20

// displayMoveList is the first limit plays of the list (all of them when
// limit is 0 or less), then any plays in also that fall outside them, and a
// line saying how many were left out and how to see them.
func (sc *ShellController) displayMoveList(limit int, also ...*move.Move) string {
	n := len(sc.curPlayList)
	if limit <= 0 || limit > n {
		limit = n
	}
	var s strings.Builder
	s.WriteString(moveTableHeader() + "\n")
	shown := 0
	for i, p := range sc.curPlayList {
		if i >= limit && !slices.Contains(also, p) {
			continue
		}
		s.WriteString(MoveTableRow(i, p, sc.game.Alphabet(), sc.game.Board()) + "\n")
		shown++
	}
	if shown < n {
		fmt.Fprintf(&s, "(+%d more: `list` shows all %d, `list 50` the first 50)\n", n-shown, n)
	}
	return s.String()
}

// genMoves makes the play list the engine's best numPlays by static
// equity.
func (sc *ShellController) genMoves(numPlays int) error {
	moves, err := sc.engineGen(numPlays)
	if err != nil {
		return err
	}
	sc.curPlayList = moves
	return nil
}

func modeFromStr(mode string) (Mode, error) {
	mode = strings.TrimSpace(mode)
	switch mode {
	case "standard":
		return StandardMode, nil
	}
	return InvalidMode, errors.New("mode " + mode + " is not a valid choice")
}

func modeToStr(mode Mode) string {
	switch mode {
	case StandardMode:
		return "standard"
	default:
		return "invalid"
	}
}

func (sc *ShellController) addRack(rack string) error {
	// Set current player on turn's rack.
	if sc.game == nil {
		return errors.New("please start a game first")
	}
	return sc.game.SetCurrentRack(rack)
}

func (sc *ShellController) addMoveToList(playerid int, m *move.Move) error {
	if err := sc.assignEquity(m); err != nil {
		return err
	}
	sc.curPlayList = append(sc.curPlayList, m)
	sort.Slice(sc.curPlayList, func(i, j int) bool {
		return sc.curPlayList[j].Equity() < sc.curPlayList[i].Equity()
	})
	// The added play is shown wherever it landed in the list.
	sc.showMessage(sc.displayMoveList(moveListPreview, m))
	return nil
}

func (sc *ShellController) getMoveFromList(playerid int, play string) (*move.Move, error) {
	// Add play that was generated.
	playID, err := strconv.Atoi(play[1:])
	if err != nil {
		return nil, err
	}

	idx := playID - 1 // since playID starts from 1
	if idx < 0 || idx > len(sc.curPlayList)-1 {
		return nil, errors.New("play outside range")
	}
	return sc.curPlayList[idx], nil
}

// commitMove plays a move at the current turn. Made at an earlier turn
// of the line, it starts a variation and the line keeps its moves; the
// move a line already has there goes to that line instead.
func (sc *ShellController) commitMove(m *move.Move) error {
	turn := sc.curTurnNum
	var whole *pb.GameHistory
	if sc.lines != nil && turn < len(sc.game.History().Events) {
		// PlayMove cuts the record there.
		whole = proto.Clone(sc.game.History()).(*pb.GameHistory)
	}
	if err := sc.game.PlayMove(m, true, 0); err != nil {
		return err
	}
	log.Debug().Msgf("Added turn at turn num %v", turn)
	sc.curTurnNum = sc.game.Turn()
	sc.curPlayList = nil
	if sc.lines != nil {
		if whole != nil {
			sc.lines.Restore(whole)
		}
		before := len(sc.lines.All())
		l := sc.lines.Keep(turn, sc.game.History())
		switch {
		case l.History() != sc.game.History():
			// A line that has the move: its game, with its moves after.
			if err := sc.useLine(sc.curTurnNum); err != nil {
				return err
			}
			sc.showMessage(fmt.Sprintf("[The %s has this move: switched to it]", lineName(l.ID)))
		case len(sc.lines.All()) > before:
			sc.showMessage(fmt.Sprintf("[Variation %d created from turn %d] (type 'var' to display variations)",
				l.ID, turn))
		}
	}
	sc.showMessage(sc.game.ToDisplayText())
	return nil
}

func (sc *ShellController) parseAddMove(playerid int, fields []string) (*move.Move, error) {
	// Check that the user hasn't confused "add" and
	// "commit" to play a move from the list.
	if len(fields) == 1 &&
		strings.HasPrefix(fields[0], "#") {
		errmsg := "cannot use this option with the `add` command, " +
			"you may have wanted to use the `commit` command instead"
		return nil, errors.New(errmsg)
	}
	return sc.game.ParseMove(playerid, sc.options.lowercaseMoves, fields, false)
}

func (sc *ShellController) parseCommitMove(playerid int, fields []string) (*move.Move, error) {
	if len(fields) == 1 && strings.HasPrefix(fields[0], "#") {
		return sc.getMoveFromList(playerid, fields[0])
	}
	// Other than the `commit #id` command, `commit` and
	// `add` take the same arguments
	return sc.parseAddMove(playerid, fields)
}

func (sc *ShellController) commitPlay(fields []string, opts CmdOptions) error {
	if sc.solving() {
		return errMacondoSolving
	}
	playerid := sc.game.PlayerOnTurn()
	m, err := sc.parseCommitMove(playerid, fields)
	if err != nil {
		return err
	}
	if tileorder := opts.String("tileorder"); tileorder != "" {
		if err := sc.applyTileOrder(tileorder, playerid); err != nil {
			return fmt.Errorf("-tileorder: %w", err)
		}
		defer sc.game.Bag().SetFixedOrder(false)
	}
	return sc.commitMove(m)
}

// applyTileOrder sets up the bag so that tiles are drawn in the specified order
// (left-to-right = first drawn). The opponent's rack is auto-set from the unseen
// pool minus the tileorder. Bag fixed-order mode is enabled; caller must
// SetFixedOrder(false) when done.
func (sc *ShellController) applyTileOrder(tileorder string, playerid int) error {
	alph := sc.game.Alphabet()
	mls, err := tilemapping.ToMachineLetters(tileorder, alph)
	if err != nil {
		return fmt.Errorf("invalid tile string %q: %w", tileorder, err)
	}

	// Build unseen pool = current bag + opp's rack.
	opp := 1 - playerid
	pool := make([]tilemapping.MachineLetter, 0, 20)
	pool = append(pool, sc.game.Bag().Peek()...)
	pool = append(pool, sc.game.RackFor(opp).TilesOn()...)

	// Validate length: bag must hold exactly len(mls) after opp gets a full rack.
	expectedBagSize := len(pool) - min(game.RackTileLimit, len(pool))
	if len(mls) != expectedBagSize {
		return fmt.Errorf("length %d doesn't match expected bag size %d (unseen pool is %d tiles, opp needs %d)",
			len(mls), expectedBagSize, len(pool), len(pool)-expectedBagSize)
	}

	// Validate multiset: all tileorder tiles must exist in the pool.
	poolTally := make([]int, tilemapping.MaxAlphabetSize)
	for _, t := range pool {
		poolTally[t]++
	}
	for _, t := range mls {
		poolTally[t]--
		if poolTally[t] < 0 {
			return fmt.Errorf("tile %q not available in unseen pool",
				tilemapping.MachineLetter(t).UserVisible(alph, false))
		}
	}

	// Rearrange: throw opp rack into bag, place tileorder at front (in bag-array
	// order = reverse of draw order), then draw opp's rack from the remainder.
	// SetFixedOrder must be true before SetRandomRack so that the draw pulls from
	// the end of the bag without shuffling (otherwise it could steal tileorder tiles).
	sc.game.ThrowRacksInFor(opp)
	slices.Reverse(mls)
	moveTilesToBeginning(mls, sc.game.Bag())
	sc.game.Bag().SetFixedOrder(true)
	if _, err := sc.game.SetRandomRack(opp, nil); err != nil {
		return err
	}
	return nil
}

func (sc *ShellController) addPlay(fields []string) error {
	if sc.solving() {
		return errMacondoSolving
	}
	playerid := sc.game.PlayerOnTurn()
	m, err := sc.parseAddMove(playerid, fields)
	if err != nil {
		return err
	}
	return sc.addMoveToList(playerid, m)
}

func (sc *ShellController) commitHastyMove() error {
	if !sc.IsPlaying() {
		return errors.New("game is over")
	}
	if sc.solving() {
		return errMacondoSolving
	}
	if err := sc.genMoves(1); err != nil {
		return err
	}
	if len(sc.curPlayList) == 0 {
		return errors.New("the engine found no move")
	}
	m := sc.curPlayList[0]
	return sc.commitMove(m)
}

func (sc *ShellController) commitAIMove() error {
	if !sc.IsPlaying() {
		return errors.New("game is over")
	}
	if sc.solving() {
		return errMacondoSolving
	}

	if _, err := sc.engine(); err != nil {
		return err
	}
	sc.botBusy = true
	go func() {
		defer func() {
			sc.botBusy = false
		}()
		log.Info().Msgf("Please wait, thinking for up to %v...", eliteBotShellTimeout)
		m, err := sc.engineAuto(eliteBotShellTimeout)
		if err != nil {
			sc.showError(err)
			return
		}
		if err := sc.commitMove(m); err != nil {
			sc.showError(err)
		}
	}()
	return nil
}

func (sc *ShellController) handleAutoplay(args []string, options CmdOptions) error {
	// Handle stop subcommand
	if len(args) == 1 && args[0] == "stop" {
		if !sc.gameRunnerRunning {
			return errors.New("automatic game runner is not running")
		}
		sc.gameRunnerCancel()
		sc.gameRunnerRunning = false
		return nil
	}

	if len(args) > 1 {
		return errors.New("usage: autoplay [<settings.json> | '<json>'] [-set <path>=<value> ...]  or  autoplay stop")
	}

	if sc.gameRunnerRunning {
		return errors.New("please stop automatic game runner before running another one")
	}
	if sc.solving() {
		return errMacondoSolving
	}

	source := ""
	if len(args) == 1 {
		source = args[0]
	}
	expCfg, err := automatic.ParseAutoplayConfig(source, options["set"])
	if err != nil {
		return err
	}

	sc.gameRunnerCtx, sc.gameRunnerCancel = context.WithCancel(context.Background())
	experimentID, err := automatic.StartAutoplayFromConfig(sc.gameRunnerCtx, sc.config, expCfg)
	if err != nil {
		return err
	}

	outputDir := expCfg.OutputDir
	if outputDir == "" {
		outputDir = "."
	}
	sc.showMessage(fmt.Sprintf("Experiment %q started. Output: %s/%s.txt", experimentID, outputDir, experimentID))
	sc.gameRunnerRunning = !expCfg.Block
	return nil
}

// CommandLine is the shell command that command-line arguments make, each
// argument quoted as needed, so one holding spaces or quotes (JSON
// settings, a -set value) reads back as it was given.
func CommandLine(args []string) string {
	return strings.TrimSpace(shellquote.Join(args...))
}

type shellcmd struct {
	cmd     string
	args    []string
	options CmdOptions
}

func extractFields(line string) (*shellcmd, error) {
	fields, err := shellquote.Split(line)
	if err != nil {
		return nil, err
	}

	if len(fields) == 0 {
		return nil, errNoData
	}
	cmd := fields[0]
	var args []string
	options := CmdOptions{}
	// handle options

	// A declared boolean flag does not take a value unless one is written out,
	// so `analyze-batch -continue /path/to/games` reads the path as an
	// argument rather than swallowing it as the flag's value.
	spec := commandSpecs[cmd]
	takesFollowingValue := func(name, next string) bool {
		if spec == nil {
			return true
		}
		opt := spec.lookupOption(name)
		if opt == nil || opt.Type != OptBool {
			return true
		}
		next = strings.ToLower(next)
		return next == "true" || next == "false"
	}

	lastWasOption := false
	lastOption := ""
	for idx := 1; idx < len(fields); idx++ {

		// Only treat as option if it starts with '-' and is not a negative number and is not a single dash
		if strings.HasPrefix(fields[idx], "-") && len(fields[idx]) > 1 && (fields[idx][1] < '0' || fields[idx][1] > '9') {
			// If we had a previous option waiting for a value, treat it as a boolean flag
			if lastWasOption {
				options[lastOption] = append(options[lastOption], "true")
			}
			// option
			lastWasOption = true
			lastOption = fields[idx][1:]
			continue
		}
		if lastWasOption {
			lastWasOption = false
			if takesFollowingValue(lastOption, fields[idx]) {
				options[lastOption] = append(options[lastOption], fields[idx])
			} else {
				options[lastOption] = append(options[lastOption], "true")
				args = append(args, fields[idx])
			}
		} else {
			args = append(args, fields[idx])
		}
	}
	// Handle boolean flags (flags without values at the end)
	if lastWasOption {
		options[lastOption] = append(options[lastOption], "true")
	}
	log.Debug().Msgf("cmd: %v, args: %v, options: %v", args, options, cmd)

	return &shellcmd{
		cmd:     cmd,
		args:    args,
		options: options,
	}, nil
}

const maxAliasDepth = 10 // Prevent infinite recursion in alias chaining

// expandAliases recursively expands aliases in the command line.
// It handles chaining (aliases that call other aliases) and prevents infinite loops.
func (sc *ShellController) expandAliases(line string) (string, error) {
	return sc.expandAliasesHelper(line, make(map[string]bool), 0)
}

func (sc *ShellController) expandAliasesHelper(line string, seen map[string]bool, depth int) (string, error) {
	if depth > maxAliasDepth {
		return "", fmt.Errorf("alias chain too deep (possible circular reference)")
	}

	// Parse the command to get the first word
	cmd, err := extractFields(line)
	if err != nil {
		return line, nil // If we can't parse, just return original
	}

	// Check if this command is an alias
	aliasValue, isAlias := sc.aliases[cmd.cmd]
	if !isAlias {
		return line, nil // Not an alias, return as-is
	}

	// Check for circular reference
	if seen[cmd.cmd] {
		return "", fmt.Errorf("circular alias reference detected: %s", cmd.cmd)
	}

	// Mark this alias as seen
	seen[cmd.cmd] = true

	// Build the expanded command
	// Start with the alias value
	expandedParts := []string{aliasValue}

	// Add any additional arguments from the original command
	if len(cmd.args) > 0 {
		expandedParts = append(expandedParts, cmd.args...)
	}

	// Add options
	for opt, values := range cmd.options {
		for _, val := range values {
			expandedParts = append(expandedParts, "-"+opt, val)
		}
	}

	// Join into a single command line
	expanded := strings.Join(expandedParts, " ")

	// Recursively expand in case the alias value contains another alias
	return sc.expandAliasesHelper(expanded, seen, depth+1)
}

func (sc *ShellController) standardModeSwitch(line string, sig chan os.Signal) (*Response, error) {
	// Expand any aliases first
	expandedLine, err := sc.expandAliases(line)
	if err != nil {
		return nil, err
	}

	cmd, err := extractFields(expandedLine)
	if err != nil {
		return nil, err
	}
	if err := validateSpecOptions(cmd); err != nil {
		return nil, err
	}
	switch cmd.cmd {
	case "exit":
		sig <- syscall.SIGINT
		return nil, nil
	case "help":
		return sc.help(cmd)
	case "alias":
		return sc.alias(cmd)
	case "new":
		return sc.newGame(cmd)
	case "load":
		return sc.load(cmd)
	case "unload":
		return sc.unload(cmd)
	case "last":
		return sc.last(cmd)
	case "n":
		return sc.next(cmd)
	case "p":
		return sc.prev(cmd)
	case "s":
		return sc.show(cmd)
	case "name":
		return sc.name(cmd)
	case "note":
		return sc.note(cmd)
	case "turn":
		return sc.turn(cmd)
	case "rack":
		return sc.rack(cmd)
	case "set":
		return sc.set(cmd)
	case "setconfig":
		return sc.setConfig(cmd)
	case "gen":
		return sc.generate(cmd)
	case "autoplay":
		return sc.autoplay(cmd)
	case "puzzlegen":
		return sc.puzzlegen(cmd)
	case "puzzle":
		return sc.puzzle(cmd)
	case "sim":
		return sc.sim(cmd)
	case "infer":
		return sc.infer(cmd)
	case "add":
		return sc.add(cmd)
	case "challenge":
		return sc.challenge(cmd)
	case "commit":
		return sc.commit(cmd)
	case "aiplay":
		return sc.eliteplay(cmd)
	case "hastyplay":
		return sc.hastyplay(cmd)
	case "selftest":
		return sc.selftest(cmd)
	case "list":
		return sc.list(cmd)
	case "var", "variation", "variations":
		return sc.variation(cmd)
	case "endgame":
		return sc.endgame(cmd)
	case "peg":
		return sc.preendgame(cmd)
	case "mode":
		return sc.setMode(cmd)
	case "export":
		return sc.export(cmd)
	case "render":
		return sc.render3D(cmd)
	case "analyze":
		return sc.analyze(cmd)
	case "analyze-turn":
		return sc.analyzeTurn(cmd)
	case "analyze-batch":
		return sc.analyzeBatch(cmd)
	case "analyze-browse":
		return sc.analyzeBrowse(cmd)
	case "analyze-view":
		return sc.analyzeView(cmd)
	case "autoanalyze":
		return sc.autoAnalyze(cmd)
	case "volunteer":
		return sc.volunteer(cmd)
	case "speedtest":
		return sc.speedtest(cmd)
	case "script":
		return sc.script(cmd)
	case "gid":
		return sc.gid(cmd)
	case "leave":
		return sc.leave(cmd)
	case "cgp":
		return sc.cgp(cmd)
	case "check":
		return sc.check(cmd)
	case "update":
		return sc.update(cmd)
	case "gamestate":
		return sc.gameState(cmd)
	case "mleval":
		return sc.mleval(cmd)
	case "winpct":
		return sc.winpct(cmd)
	case "explain":
		return sc.explain(cmd)
	default:
		msg := fmt.Sprintf("command %v not found", strconv.Quote(cmd.cmd))
		log.Info().Msg(msg)
		return nil, errors.New(msg)
	}
}

func (sc *ShellController) Loop(sig chan os.Signal) {

	defer sc.l.Close()

	for {
		if sc.game != nil && sc.game.History() != nil {
			log.Debug().Msgf("loop-lastknownracks %v", sc.game.History().LastKnownRacks)
		}
		line, err := sc.l.Readline()
		if err == readline.ErrInterrupt {
			if len(line) == 0 {
				sig <- syscall.SIGINT
				break
			} else {
				continue
			}
		} else if err == io.EOF {
			sig <- syscall.SIGINT
			break
		}
		line = strings.TrimSpace(line)

		if sc.curMode == StandardMode {
			resp, err := sc.standardModeSwitch(line, sig)
			if err != nil {
				sc.showError(err)
			} else if resp != nil {
				sc.showMessage(resp.message)
			}
		}

	}
	log.Debug().Msgf("Exiting readline loop...")
}

// Execute runs one command line (the shell's command-line mode) and returns
// its error, after showing it, so the caller can exit non-zero.
func (sc *ShellController) Execute(sig chan os.Signal, line string) error {
	defer sc.l.Close()
	if sc.curMode == StandardMode {
		resp, err := sc.standardModeSwitch(line, sig)
		if err != nil {
			sc.showError(err)
			return err
		} else if resp != nil {
			sc.showMessage(resp.message)
		}
	}
	return nil
}

// estimatedMoveMarker prefixes the moves of an endgame's line that came
// from a greedy playout rather than from the search.
const estimatedMoveMarker = "~"

// moveTilesToBeginning moves the tiles of order to the beginning of the
// bag, order[0] first.
func moveTilesToBeginning(order []tilemapping.MachineLetter, bag *tilemapping.Bag) {
	bagContents := bag.Tiles()
	lastPlacedIdx := 0
	for oidx := lastPlacedIdx; oidx < len(order); oidx++ {
		// The tile at order[oidx] goes to spot oidx.
		for idx := lastPlacedIdx; idx < len(bagContents); idx++ {
			if bagContents[idx] == order[oidx] {
				bag.SwapTile(idx, lastPlacedIdx)
				lastPlacedIdx++
				break
			}
		}
	}
}
