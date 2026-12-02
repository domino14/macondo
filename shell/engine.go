package shell

import (
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// The shell's searches run in the engine (macondo-zig): one session for
// the life of the shell, started the first time a command searches. Go
// keeps the game record, refereeing and display.

// errNoEngine is every searching command's error when there is no engine.
var errNoEngine = errors.New("no engine: macondo-zig was not found beside the shell " +
	"(`setconfig zig-engine <path>` names it)")

// engineQuickLimit bounds a search that answers at once (a move list): it
// only catches an engine that hangs.
const engineQuickLimit = 30 * time.Second

// engine is the shell's engine session, started if it isn't running.
func (sc *ShellController) engine() (*siuengine.Engine, error) {
	if sc.eng != nil {
		return sc.eng, nil
	}
	path := automatic.ZigEnginePath(sc.config)
	if path == "" {
		return nil, errNoEngine
	}
	e, err := siuengine.Start(path, siuengine.Options{
		DataPath:      sc.config.GetString(config.ConfigDataPath),
		KWGPathPrefix: sc.config.GetString(config.ConfigKWGPathPrefix),
		Threads:       runtime.NumCPU(),
		Other: [][2]string{
			// The opponent holds a full rack, its tiles unknown: the bag is
			// what's left, as in the game.
			{"FullRacks", "true"},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("starting the engine (%s): %w", path, err)
	}
	log.Debug().Str("engine", e.Name).Int("pid", e.Pid()).Msg("engine-started")
	sc.eng = e
	return e, nil
}

// engineFailed ends a session that failed other than by refusing a
// command (the next search starts another), and returns err.
func (sc *ShellController) engineFailed(err error) error {
	var refused *siuengine.RefusedError
	if err != nil && !errors.As(err, &refused) && sc.eng != nil {
		sc.eng.Close()
		sc.eng = nil
	}
	return err
}

// closeEngine ends the session, if there is one, a sim under way stopped
// first (quietly).
func (sc *ShellController) closeEngine() {
	if sc.simRunning() {
		sc.esim.cancel()
		select {
		case <-sc.esim.done:
		case <-time.After(5 * time.Second):
		}
	}
	if sc.eng != nil {
		sc.eng.Close()
		sc.eng = nil
	}
}

// positionCGP is the position as the engine is given it: what the player
// on turn knows (the opponent's rack only as far as a phony of theirs
// showed it), and the move that led to it.
func (sc *ShellController) positionCGP() string {
	return sc.game.ToCGP(true)
}

// engineGen is the engine's move list for the position: the best n by
// static equity (all of them for n 0), then any of `also` (moves in SIU's
// notation) not among them, each with its equity.
func (sc *ShellController) engineGen(n int, also ...string) ([]*move.Move, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	args := "gen top " + strconv.Itoa(max(n, 0))
	if n <= 0 {
		args = "gen top 100000"
	}
	if len(also) > 0 {
		args += " also " + strings.Join(also, " ")
	}
	_, lines, err := e.Search(sc.positionCGP(), args, engineQuickLimit)
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	var moves []*move.Move
	for _, l := range lines {
		// info gen move <m> score <n> eq <x> leave <tiles>
		f := strings.Fields(l)
		if len(f) < 8 || f[0] != "info" || f[1] != "gen" || f[2] != "move" || f[6] != "eq" {
			continue
		}
		m, err := sc.moveFromEngine(f[3])
		if err != nil {
			return nil, err
		}
		eq, err := strconv.ParseFloat(f[7], 64)
		if err != nil {
			return nil, fmt.Errorf("the engine's equity %q: %w", f[7], err)
		}
		m.SetEquity(eq)
		moves = append(moves, m)
	}
	return moves, nil
}

// moveFromEngine reads a move the engine wrote as a move of the player on
// turn.
func (sc *ShellController) moveFromEngine(text string) (*move.Move, error) {
	return siuengine.MoveFromSIU(sc.game.Game, text)
}

// siuMove writes a move in SIU's notation, for the engine.
func (sc *ShellController) siuMove(m *move.Move) string {
	return siuengine.MoveToSIU(m, sc.game.Alphabet())
}

// assignEquity sets m's equity to the engine's static equity of it in the
// position.
func (sc *ShellController) assignEquity(m *move.Move) error {
	moves, err := sc.engineGen(1, sc.siuMove(m))
	if err != nil {
		return err
	}
	for _, c := range moves {
		if c.Equals(m, false, true) {
			m.SetEquity(c.Equity())
			return nil
		}
	}
	return fmt.Errorf("the engine didn't value %s", m.ShortDescription())
}

// engineAutoDetails is engineAuto, with what the engine said about its
// choice (its search's mode, and the final result lines).
func (sc *ShellController) engineAutoDetails(limit time.Duration) (*move.Move, string, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, "", err
	}
	best, lines, err := e.Search(sc.positionCGP(), fmt.Sprintf("auto movetime %d", limit.Milliseconds()), limit)
	if err != nil {
		return nil, "", sc.engineFailed(err)
	}
	m, err := sc.moveFromEngine(best)
	if err != nil {
		return nil, "", err
	}
	var details []string
	for _, l := range lines {
		if strings.HasPrefix(l, "info time ") || strings.HasPrefix(l, "info string provenance") ||
			strings.HasPrefix(l, "info string wordmap") || l == "readyok" {
			continue
		}
		details = append(details, l)
	}
	return m, strings.Join(details, "\n"), nil
}

// engineAuto is the elite bot's move in the position (`go auto`: the
// endgame, the pre-endgame, or a read and a sim, as the tiles left say),
// within limit.
func (sc *ShellController) engineAuto(limit time.Duration) (*move.Move, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	best, _, err := e.Search(sc.positionCGP(), fmt.Sprintf("auto movetime %d", limit.Milliseconds()), limit)
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	return sc.moveFromEngine(best)
}

// engineMoveLister is puzzles.MoveLister on the engine: every move of the
// player on turn in g by static equity, made valued too.
func (sc *ShellController) engineMoveLister(g *game.Game, made *move.Move) ([]*move.Move, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	cgp, err := siuengine.SetRackField(g.ToCGP(false), "")
	if err != nil {
		return nil, err
	}
	madeText := siuengine.MoveToSIU(made, g.Alphabet())
	_, lines, err := e.Search(cgp, "gen top 100000 also "+madeText, engineQuickLimit)
	var refused *siuengine.RefusedError
	if errors.As(err, &refused) && strings.HasPrefix(refused.Msg, "bad-move") {
		// A phony, which the engine can't place: valued at its score.
		made.SetEquity(float64(made.Score()))
		_, lines, err = e.Search(cgp, "gen top 100000", engineQuickLimit)
	}
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	var moves []*move.Move
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 8 || f[0] != "info" || f[1] != "gen" || f[2] != "move" || f[6] != "eq" {
			continue
		}
		m, err := siuengine.MoveFromSIU(g, f[3])
		if err != nil {
			return nil, err
		}
		eq, err := strconv.ParseFloat(f[7], 64)
		if err != nil {
			return nil, err
		}
		m.SetEquity(eq)
		if m.Equals(made, false, true) {
			made.SetEquity(eq)
		}
		moves = append(moves, m)
	}
	return moves, nil
}

// emptyBoardCGP is an empty board of layout, with lexicon and letter
// distribution ld (the position a command that needs only the data, such
// as `leave`, is asked on).
func emptyBoardCGP(lexicon, ld, layout string) (string, error) {
	dim := 15
	switch layout {
	case "", board.CrosswordGameLayout:
	case board.SuperCrosswordGameLayout:
		dim = 21
	default:
		return "", fmt.Errorf("unknown board layout %q", layout)
	}
	rows := make([]string, dim)
	for i := range rows {
		rows[i] = strconv.Itoa(dim)
	}
	cgp := fmt.Sprintf("%s / 0/0 0 lex %s;", strings.Join(rows, "/"), lexicon)
	if ld != "" {
		cgp += " ld " + ld + ";"
	}
	if layout != "" && layout != board.CrosswordGameLayout {
		cgp += " bdn " + layout + ";"
	}
	return cgp, nil
}
