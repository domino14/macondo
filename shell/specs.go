package shell

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/domino14/macondo/config"
)

// OptType is the value shape of an Option.
type OptType int

const (
	OptString OptType = iota
	OptInt
	OptFloat
	OptBool
	OptStringArray
)

// Option declares one flag accepted by a command.
type Option struct {
	Name       string
	Type       OptType
	Default    any
	Help       string
	Values     []string
	ValuesFunc func(sc *ShellController) []string
	// Deprecated, if non-empty, marks this option as removed. validateSpecOptions
	// returns an error containing this string as the suggested replacement.
	Deprecated string
	// Engine is the parameter of the engine's `go` line the option
	// becomes (engineArgs), followed by its value; empty for an option of
	// the shell's own.
	Engine string
	// EngineValue, if set, writes a value as the engine takes it: "" leaves
	// the parameter out, engineFlag writes it alone.
	EngineValue func(sc *ShellController, v string) (string, error)
}

// engineFlag is what an EngineValue returns for a parameter written alone.
const engineFlag = "\x00flag"

// engineArgs is the part of the engine's `go` line that options give: each
// option with an Engine parameter, in the spec's order, with its value (an
// option given several times, each time). The engine checks the values.
func engineArgs(sc *ShellController, spec *CommandSpec, options CmdOptions) (string, error) {
	var b strings.Builder
	for i := range spec.Options {
		o := &spec.Options[i]
		vals, ok := options[o.Name]
		if !ok || o.Engine == "" {
			continue
		}
		for _, v := range vals {
			if o.EngineValue != nil {
				var err error
				if v, err = o.EngineValue(sc, v); err != nil {
					return "", fmt.Errorf("-%s: %w", o.Name, err)
				}
			}
			switch v {
			case "":
			case engineFlag:
				b.WriteString(" " + o.Engine)
			default:
				b.WriteString(" " + o.Engine + " " + v)
			}
		}
	}
	return b.String(), nil
}

// pegModels are the pre-endgame's models (`peg -model`).
var pegModels = []string{"pessimistic", "practical"}

func enginePegModel(_ *ShellController, v string) (string, error) {
	v = strings.ToLower(v)
	if !slices.Contains(pegModels, v) {
		return "", fmt.Errorf("%q is not a model: %s", v, strings.Join(pegModels, " or "))
	}
	return v, nil
}

// The usual value conversions.

// engineBool01 writes true and false as 1 and 0.
func engineBool01(_ *ShellController, v string) (string, error) {
	if strings.EqualFold(v, "true") {
		return "1", nil
	}
	return "0", nil
}

// engineBoolFlag writes the parameter alone when true, nothing when false.
func engineBoolFlag(_ *ShellController, v string) (string, error) {
	if strings.EqualFold(v, "true") {
		return engineFlag, nil
	}
	return "", nil
}

// engineSecondsToMs writes seconds as milliseconds (0: no limit).
func engineSecondsToMs(_ *ShellController, v string) (string, error) {
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || f < 0 {
		return "", fmt.Errorf("bad time %q", v)
	}
	if f == 0 {
		return "", nil
	}
	return strconv.FormatInt(int64(f*1000), 10), nil
}

// engineStop writes a stopping condition as SIU's stopcondition: 999 is
// 99.9.
func engineStop(_ *ShellController, v string) (string, error) {
	if v == "999" {
		return "99.9", nil
	}
	return v, nil
}

// engineMove writes a move typed in the shell's notation in SIU's.
func engineMove(sc *ShellController, v string) (string, error) {
	m, err := sc.game.ParseMove(sc.game.PlayerOnTurn(), sc.options.lowercaseMoves, strings.Fields(v), false)
	if err != nil {
		return "", err
	}
	return sc.siuMove(m), nil
}

// CommandSpec declares the shape of one shell command. Registering a spec
// opts the command into option-name validation, type checking, and
// autocomplete driven by the same declaration.
type CommandSpec struct {
	Name     string
	Options  []Option
	Verbs    []string
	ArgsFunc func(sc *ShellController) []string
}

var commandSpecs = map[string]*CommandSpec{}

func registerSpec(s *CommandSpec) {
	if _, exists := commandSpecs[s.Name]; exists {
		panic("duplicate command spec: " + s.Name)
	}
	commandSpecs[s.Name] = s
}

func (s *CommandSpec) lookupOption(name string) *Option {
	for i := range s.Options {
		if s.Options[i].Name == name {
			return &s.Options[i]
		}
	}
	return nil
}

// validateSpecOptions rejects unknown options and malformed values against
// the registered CommandSpec. Commands without a spec are not validated —
// migration is opt-in.
func validateSpecOptions(cmd *shellcmd) error {
	spec, ok := commandSpecs[cmd.cmd]
	if !ok {
		return nil
	}
	for key, vals := range cmd.options {
		opt := spec.lookupOption(key)
		if opt == nil {
			return fmt.Errorf("unknown option -%s for command '%s'", key, cmd.cmd)
		}
		if opt.Deprecated != "" {
			return fmt.Errorf("-%s has been removed; use %s instead", key, opt.Deprecated)
		}
		if err := validateOptValues(opt, vals); err != nil {
			return err
		}
	}
	return nil
}

// specOptionsFor returns a flat slice of "-name" strings for use in
// autocomplete option-name completion. Legacy commandMetadata still holds
// commands that haven't been migrated.
// specOptionsFor returns tab-completion candidates for a command's options.
// Deprecated options are excluded.
func specOptionsFor(spec *CommandSpec) []string {
	out := make([]string, 0, len(spec.Options))
	for _, o := range spec.Options {
		if o.Deprecated == "" {
			out = append(out, "-"+o.Name)
		}
	}
	return out
}

// ---- Command specs ----
// All specs registered here; one per command. Order is alphabetical.

func init() {
	registerSpec(&CommandSpec{
		Name:  "peg",
		Verbs: []string{"stop", "output", "export"},
		Options: []Option{
			{Name: "model", Type: OptString, Default: "pessimistic", Values: pegModels, Engine: "model", EngineValue: enginePegModel,
				Help: "how the turns after a play are played: pessimistic (the opponent knows the bag and replies as badly for us as they can) or practical (both sides solve the pre-endgame from what they can see)"},
			{Name: "endgameplies", Type: OptInt, Default: 3, Engine: "depth",
				Help: "how many plies to search in each endgame"},
			{Name: "maxtime", Type: OptInt, Default: 0, Engine: "movetime", EngineValue: engineSecondsToMs,
				Help: "max solve time in seconds; 0 = unlimited"},
			{Name: "threads", Type: OptInt, Default: 0, Engine: "threads",
				Help: "thread count; default all cores"},
			{Name: "maxsolutions", Type: OptInt, Default: 30,
				Help: "max number of plays to show"},
			{Name: "max-tiles-left", Type: OptInt, Default: 1, Engine: "maxtilesleft",
				Help: "only analyze plays that leave at most N tiles in the bag (-1 = all)"},
			{Name: "max-nested-depth", Type: OptInt, Default: 1, Engine: "nested",
				Help: "cap on nested sub-PEG depth (-1 = unlimited)"},
			{Name: "opprack", Type: OptString,
				Help: "known partial opponent rack"},
			{Name: "only-solve", Type: OptStringArray, Engine: "only", EngineValue: engineMove,
				Help: "only solve these specific plays (repeatable)"},
			{Name: "also", Type: OptStringArray, Engine: "also", EngineValue: engineMove,
				Help: "also solve this play, whatever it leaves in the bag, never cut off, and show it (repeatable)"},
			{Name: "skip-loss", Type: OptBool, Values: boolValues, Engine: "skiploss", EngineValue: engineBoolFlag,
				Help: "skip each play as soon as a losing outcome is found"},
			{Name: "skip-deep-pass", Type: OptBool, Values: boolValues, Engine: "skipdeeppass", EngineValue: engineBoolFlag,
				Help: "at our later turns with tiles in the bag, pass only right after the opponent's pass (faster; can miss a winning pass)"},
			{Name: "early-cutoff", Type: OptBool, Values: boolValues, Engine: "cutoff", EngineValue: engineBoolFlag,
				Help: "prune plays known to be worse than the best found (default true)"},
			{Name: "skip-tiebreaker", Type: OptBool, Values: boolValues, Engine: "notiebreak", EngineValue: engineBoolFlag,
				Help: "skip spread-based tiebreaker among equal-win plays"},
			{Name: "disable-id", Type: OptBool, Values: boolValues,
				Help: "disable iterative deepening (the shell asks the engine for it otherwise, but not with -only-solve or -eventuality; -disable-id false asks for it with -only-solve)"},
			{Name: "endgame-id", Type: OptBool, Values: boolValues, Engine: "endgameid", EngineValue: engineBoolFlag,
				Help: "deepen each endgame inside a ply at a time, rather than searching it at -endgameplies alone (same results)"},
			{Name: "eventuality", Type: OptString, Engine: "eventuality", EngineValue: func(_ *ShellController, v string) (string, error) { return strings.ToUpper(v), nil },
				Help: "draw-order tile sequence (e.g. \"GRL\") to explain for the play named with -only-solve; see `help peg`"},
			{Name: "trace-file", Type: OptString,
				Help: "file the -eventuality explanation is written to (default: peg-trace.txt)"},
		},
	})

	registerSpec(&CommandSpec{
		Name:  "endgame",
		Verbs: []string{"stop", "output"},
		Options: []Option{
			{Name: "plies", Type: OptInt, Default: 4, Engine: "depth",
				Help: "plies to search"},
			{Name: "maxtime", Type: OptFloat, Default: 0.0, Engine: "movetime", EngineValue: engineSecondsToMs,
				Help: "max solve time in seconds; 0 = unlimited"},
			{Name: "threads", Type: OptInt, Default: 0, Engine: "threads",
				Help: "thread count; default all cores"},
			{Name: "multiple-vars", Type: OptInt, Default: 1, Engine: "top",
				Help: "the best n moves, each from a search of its own"},
			{Name: "parallel-algo", Type: OptString, Values: []string{"auto", "pvsplit", "abdada"}, Engine: "abdada", EngineValue: func(_ *ShellController, v string) (string, error) {
				switch v {
				case "", "auto", "pvsplit":
					return "", nil
				case "abdada":
					return engineFlag, nil
				}
				return "", fmt.Errorf("unknown algorithm %q: auto, pvsplit or abdada", v)
			}, Help: "how threads share the search: pvsplit (auto, the default) or abdada"},
			{Name: "disable-id", Type: OptBool, Values: boolValues,
				Help: "no iterative deepening (the shell asks the engine for it otherwise)"},
			{Name: "first-win-optim", Type: OptBool, Values: boolValues, Engine: "firstwin", EngineValue: engineBoolFlag,
				Help: "look only for a win, not the best spread"},
			{Name: "heuristics", Type: OptBool, Default: true, Values: boolValues, Engine: "noheur", EngineValue: func(_ *ShellController, v string) (string, error) {
				if strings.EqualFold(v, "false") {
					return engineFlag, nil
				}
				return "", nil
			}, Help: "estimate past the search's depth with a greedy playout (default true)"},
			{Name: "also", Type: OptStringArray, Engine: "also", EngineValue: engineMove,
				Help: "also value this move, from a search of it alone (repeatable)"},
			{Name: "quick", Type: OptBool, Values: boolValues,
				Help: "the bots' quick endgame: 2 plies, no iterative deepening, a win sought"},
		},
	})

	registerSpec(&CommandSpec{
		Name:  "sim",
		Verbs: []string{"stop", "show", "details", "winner", "output", "log", "trim", "heatmap", "playstats", "tilestats"},
		Options: []Option{
			{Name: "plies", Type: OptInt, Engine: "depth",
				Help: "plies each rollout plays after the candidate (default 2)"},
			{Name: "threads", Type: OptInt, Engine: "threads",
				Help: "threads (default all cores)"},
			{Name: "stop", Type: OptInt, Values: stopValues, Engine: "stopcondition", EngineValue: engineStop,
				Help: "stop once the best play is told apart at this confidence: 90, 95, 98, 99 or 999 (99.9%); without it the sim runs until `sim stop`"},
			{Name: "opprack", Type: OptString,
				Help: "tiles known to be on the opponent's rack"},
			{Name: "useinferences", Type: OptString, Values: []string{"weightedrandomracks"},
				Engine: "useinference", EngineValue: func(*ShellController, string) (string, error) { return engineFlag, nil },
				Help: "read the opponent's leave from their last play first, and deal their racks from the read"},
			{Name: "endgame-leaves", Type: OptBool, Values: boolValues, Engine: "leaves", EngineValue: engineBool01,
				Help: "search the endgames rollouts reach, with -endgame-leaves-bag tiles or fewer in the bag (default true)"},
			{Name: "endgame-leaves-bag", Type: OptInt, Engine: "leafbag",
				Help: "search the endgames rollouts reach, on any ply, from positions with at most this many tiles in the bag (default 7)"},
			{Name: "endgame-leaves-plies", Type: OptInt, Engine: "leafplies",
				Help: "how deep those endgame searches go (default 2); 0 plays the endgames out greedily, with no search"},
			{Name: "stoprule", Type: OptString, Values: []string{"bai"},
				Help: "with -stop, how the sim stops: bai, best-arm identification (the only rule)"},
			{Name: "maxtime", Type: OptFloat, Engine: "movetime", EngineValue: engineSecondsToMs,
				Help: "stop the sim after this many seconds (0, the default, is no limit)"},
			{Name: "stopcap", Type: OptInt, Engine: "cap",
				Help: "with -stop, the most rollouts to make, as an average per play (default 1500)"},
			{Name: "playcap", Type: OptInt, Engine: "bestcap",
				Help: "with -stop, stop once the leading play has this many rollouts (default 0, no such stop)"},
			{Name: "bagcycle", Type: OptBool, Values: boolValues, Engine: "cycle", EngineValue: engineBool01,
				Help: "with -stop, deal the opponent every unseen tile in turn within a sample (default true)"},
			{Name: "also", Type: OptStringArray, Engine: "also", EngineValue: engineMove,
				Help: "also sim this play, never pruned, and show it whatever its rank (repeatable)"},
			{Name: "carry", Type: OptFloat, Engine: "carry",
				Help: "a two-turn read: weigh the read by the read of the opponent's play before, its likelihood to this power (1: at its word; default 0, none); after their pass or withdrawn phony, that read held over"},
			{Name: "carrybag", Type: OptInt, Engine: "carrybag",
				Help: "with -carry, only with at least this many tiles in the bag (default 0)"},
		},
	})

	registerSpec(&CommandSpec{
		Name:  "infer",
		Verbs: []string{"log", "details", "output", "leave", "ranks"},
		Options: []Option{
			{Name: "threads", Type: OptInt, Engine: "threads",
				Help: "threads (default all cores)"},
			{Name: "time", Type: OptInt, Engine: "movetime", EngineValue: engineSecondsToMs,
				Help: "stop the read after this many seconds, with what it measured"},
			{Name: "tau", Type: OptFloat, Engine: "tau",
				Help: "pin the softmax temperature (default: by the tiles in the bag)"},
			{Name: "inferenceiters", Type: OptInt, Engine: "iterations",
				Help: "iterations of each mini-sim (default 200)"},
			{Name: "budget", Type: OptInt, Engine: "budget",
				Help: "mini-sims to run (default 1000, as the elite bot's read)"},
			{Name: "rounds", Type: OptInt, Engine: "rounds",
				Help: "refinement rounds drawn from the posterior (default 6)"},
			{Name: "carry", Type: OptFloat, Engine: "carry",
				Help: "a two-turn read: weigh the read by the read of the opponent's play before, its likelihood to this power (1: at its word; default 0, none); after their pass or withdrawn phony, that read held over"},
			{Name: "carrybag", Type: OptInt, Engine: "carrybag",
				Help: "with -carry, only with at least this many tiles in the bag (default 0)"},
		},
	})

	registerSpec(&CommandSpec{
		Name: "render",
		Options: []Option{
			{Name: "tile-color", Type: OptString,
				Values: []string{"orange", "yellow", "pink", "red", "blue", "black", "white"}},
			{Name: "board-color", Type: OptString,
				Values: []string{"jade", "teal", "blue", "purple", "green", "darkgreen", "brown"}},
			{Name: "heatmap", Type: OptString},
			{Name: "ply", Type: OptString},
		},
	})

	registerSpec(&CommandSpec{
		Name: "commit",
		Options: []Option{
			{Name: "tileorder", Type: OptString},
		},
	})

	registerSpec(&CommandSpec{
		Name: "analyze",
		Options: []Option{
			{Name: "json", Type: OptString},
			{Name: "force", Type: OptBool, Values: boolValues},
			{Name: "player", Type: OptString},
		},
	})

	registerSpec(&CommandSpec{
		Name: "analyze-batch",
		Options: []Option{
			{Name: "continue", Type: OptBool, Values: boolValues},
			{Name: "summary-only", Type: OptBool, Values: boolValues},
			{Name: "batch", Type: OptString},
			{Name: "force", Type: OptBool, Values: boolValues},
			{Name: "json", Type: OptString},
			{Name: "player", Type: OptString},
		},
	})

	registerSpec(&CommandSpec{
		Name: "analyze-view",
		Options: []Option{
			{Name: "batch", Type: OptString},
		},
	})

	registerSpec(&CommandSpec{
		Name: "analyze-browse",
		Options: []Option{
			{Name: "delete", Type: OptString},
			{Name: "yes", Type: OptBool, Values: boolValues},
			{Name: "batch", Type: OptString},
			{Name: "limit", Type: OptInt},
		},
	})

	// autoanalyze: export a game to GCG, or analyze a log file.
	// Note: commandMetadata previously listed -count and -single-turn-only
	// which were never read by the handler. Correct options are below.
	registerSpec(&CommandSpec{
		Name: "autoanalyze",
		Options: []Option{
			{Name: "export", Type: OptString},
			{Name: "half", Type: OptInt,
				Help: "for -gamepairs runs: which seating of the pair to export, 1 or 2 (default 1)"},
			{Name: "letterdist", Type: OptString},
			{Name: "lex", Type: OptString},
			{Name: "boardlayout", Type: OptString},
			{Name: "divergence", Type: OptBool, Values: boolValues,
				Help: "for -gamepairs runs: show where each pair's two halves chose differently"},
			{Name: "turnlog", Type: OptString,
				Help: "per-turn log to read plays from (default: the file next to the game log)"},
			{Name: "limit", Type: OptInt, Help: "how many divergent pairs to describe (default 10)"},
			{Name: "inference", Type: OptBool, Values: boolValues,
				Help: "grade a per-turn log's inferences against the racks the opponent really held"},
		},
	})

	registerSpec(&CommandSpec{
		Name: "autoplay",
		Options: []Option{
			{Name: "set", Type: OptString,
				Help: "override one key of the JSON settings: -set <path>=<value>, e.g. -set player1.botCode=HASTY_BOT; may be given more than once"},
		},
		Verbs: []string{"stop"},
	})

	registerSpec(&CommandSpec{
		Name:  "puzzlegen",
		Verbs: []string{"woogles", "gcg", "xt", "selfplay"},
		Options: []Option{
			{Name: "filter", Type: OptString, Help: `predicate over tags/stats, e.g. "tag=BINGO and words_formed>=3"`},
			{Name: "equity-margin", Type: OptFloat, Default: 10.0, Help: "equity margin for EQUITY/POINTS detection"},
			{Name: "score-margin", Type: OptFloat, Default: 10.0, Help: "score margin for POINTS detection"},
			{Name: "eqloss-limit", Type: OptInt, Default: 1000, Help: "max cumulative equity loss per game before skipping (unlimited for common-word selfplay bots)"},
			{Name: "lexicon", Type: OptString, Help: "override lexicon (default: from game, or config default for selfplay)"},
			{Name: "numgames", Type: OptInt, Default: 1, Help: "selfplay only: number of games to play"},
			{Name: "bot", Type: OptString, Values: botCodes, Help: "selfplay only: bot code for both players (default HASTY_BOT)"},
			{Name: "seed", Type: OptString, Help: "selfplay only: seed the bag so a run is reproducible"},
			{Name: "show", Type: OptString, Values: pgShowSections, Help: "sections to print: line,board,cgp,answer,stats,all (default line)"},
			{Name: "out", Type: OptString, Help: "append each matched puzzle to this file as JSON Lines"},
			{Name: "gcgdir", Type: OptString, Help: "write each matched puzzle's game to this directory as a .gcg"},
			{Name: "max", Type: OptInt, Help: "stop once this many puzzles have matched (0 = no limit)"},
		},
	})

	registerSpec(&CommandSpec{
		Name:  "puzzle",
		Verbs: []string{"open", "next", "prev", "goto", "keep", "unkeep", "kept", "answer", "info", "list"},
	})

	// speedtest: a fixed sim, no options.
	registerSpec(&CommandSpec{Name: "speedtest"})

	// explain accepts sim-style options (plies/stop passed through to simmer).
	registerSpec(&CommandSpec{
		Name: "explain",
		Options: []Option{
			{Name: "plies", Type: OptInt},
			{Name: "stop", Type: OptInt, Values: stopValues},
			{Name: "threads", Type: OptInt},
			{Name: "opprack", Type: OptString},
			{Name: "vs", Type: OptString,
				Help: `play to explain the best one against, or "off"; defaults to the play you made this turn`},
			{Name: "model", Type: OptString,
				Help: "model to use for this explanation only, leaving the config alone"},
			{Name: "show-prompt", Type: OptBool,
				Help: "also print the full prompt that was sent to the model"},
			{Name: "show-previous-prompt", Type: OptBool,
				Help: "print the last prompt and response instead of explaining anything"},
			{Name: "prompt-out", Type: OptString,
				Help: "write the prompt to this JSON file instead of asking a model, with the tools' answers filled in"},
			{Name: "infer", Type: OptBool, Values: boolValues,
				Help: "read the opponent's rack from their last play, and sim with and without it"},
			{Name: "infer-time", Type: OptInt,
				Help: "seconds to spend inferring (default 20); implies -infer"},
		},
	})

	// gen has no options (the -equity metadata entry was dead code).
	registerSpec(&CommandSpec{Name: "gen"})

	// args-only / verb-only commands
	registerSpec(&CommandSpec{
		Name: "set",
		ArgsFunc: func(_ *ShellController) []string {
			return []string{"lexicon", "challenge", "board", "variant", "lower",
				"endgame-hash"}
		},
	})
	registerSpec(&CommandSpec{
		Name: "setconfig",
		ArgsFunc: func(_ *ShellController) []string {
			return config.Keys
		},
	})
	registerSpec(&CommandSpec{
		Name: "alias",
		ArgsFunc: func(_ *ShellController) []string {
			return []string{"set", "delete", "show", "list", "remove", "rm"}
		},
	})
	registerSpec(&CommandSpec{
		Name: "mode",
		ArgsFunc: func(_ *ShellController) []string {
			return []string{"standard"}
		},
	})
	varIDsFunc := func(sc *ShellController) []string {
		if sc.lines == nil || len(sc.lines.All()) <= 1 {
			return nil
		}
		var ids []string
		for _, l := range sc.lines.All() {
			if l.ID == 0 {
				ids = append(ids, "main")
			} else {
				ids = append(ids, strconv.Itoa(l.ID))
			}
		}
		return ids
	}
	// One command under three names.
	for _, name := range []string{"var", "variation", "variations"} {
		registerSpec(&CommandSpec{
			Name:     name,
			Verbs:    []string{"list", "main", "info", "delete", "promote"},
			ArgsFunc: varIDsFunc,
		})
	}

	registerSpec(&CommandSpec{
		Name: "analyze-turn",
		Options: []Option{
			{Name: "turn", Type: OptInt,
				Help: "the turn to analyze, as `turn` numbers them (default the current one)"},
		},
	})
	registerSpec(&CommandSpec{
		Name:  "volunteer",
		Verbs: []string{"stop"},
		Options: []Option{
			{Name: "threads", Type: OptInt,
				Help: "threads each analysis searches on (default all cores)"},
		},
	})

	registerSpec(&CommandSpec{
		Name: "mleval",
		Options: []Option{
			{Name: "oppbingo", Type: OptInt,
				Help: "the opponent's turns since their last bingo, when the game's record doesn't show it"},
		},
	})

	// Leaf commands — no options, no special args. Registered for
	// commandNames coverage and future validation completeness.
	for _, name := range []string{
		"exit", "help", "new", "load", "unload", "last", "n", "p", "s",
		"name", "note", "turn", "rack", "add", "challenge", "aiplay",
		"hastyplay", "selftest", "list", "export", "script",
		"gid", "leave", "cgp", "check",
		"update", "gamestate", "winpct",
	} {
		registerSpec(&CommandSpec{Name: name})
	}
}

func validateOptValues(opt *Option, vals []string) error {
	if len(vals) == 0 {
		return nil
	}
	switch opt.Type {
	case OptStringArray, OptString:
		return nil
	case OptInt:
		if len(vals) > 1 {
			return fmt.Errorf("option -%s: expected single value, got %d", opt.Name, len(vals))
		}
		if _, err := strconv.Atoi(vals[0]); err != nil {
			return fmt.Errorf("option -%s: invalid int %q", opt.Name, vals[0])
		}
	case OptFloat:
		if len(vals) > 1 {
			return fmt.Errorf("option -%s: expected single value, got %d", opt.Name, len(vals))
		}
		if _, err := strconv.ParseFloat(vals[0], 64); err != nil {
			return fmt.Errorf("option -%s: invalid float %q", opt.Name, vals[0])
		}
	case OptBool:
		if len(vals) > 1 {
			return fmt.Errorf("option -%s: expected single value, got %d", opt.Name, len(vals))
		}
		s := strings.ToLower(vals[0])
		if s != "true" && s != "false" {
			return fmt.Errorf("option -%s: invalid bool %q (use true or false)", opt.Name, vals[0])
		}
	}
	return nil
}
