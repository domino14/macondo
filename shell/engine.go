package shell

import (
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/pbnjay/memory"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/installer"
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
	path := sc.config.ZigEnginePath()
	if path == "" {
		if installer.IsRelease(sc.macondoVersion) {
			// An update by an older release's updater, which copied only
			// the shell.
			return nil, fmt.Errorf("no engine: this release needs macondo-zig beside the shell. "+
				"Download the zip for your system from https://github.com/%s/releases/tag/%s, "+
				"unpack it and run `macondo install --replace` from that folder", installer.Repo, sc.macondoVersion)
		}
		return nil, errNoEngine
	}
	hashMB, note := sc.config.EndgameHashMB()
	if note != "" {
		sc.showMessage(note)
	}
	log.Info().Str("path", path).Msg("Starting macondo-zig engine")
	e, err := siuengine.Start(path, siuengine.Options{
		DataPath:      sc.config.GetString(config.ConfigDataPath),
		KWGPathPrefix: sc.config.GetString(config.ConfigKWGPathPrefix),
		Threads:       runtime.NumCPU(),
		HashMB:        hashMB,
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
	sc.tableMB = hashMB
	return e, nil
}

// useTable sizes the engine's endgame table for the search about to run:
// endgame-hash for an endgame or a pre-endgame; for a sim's endgame
// leaves, which keep the table from one to the next, a size by the
// machine's memory (config.SimTableMB, from 64 MB to 1 GB, as the app's
// sims take) and never more than endgame-hash. A new size is a new table.
func (sc *ShellController) useTable(e *siuengine.Engine, sim bool) error {
	mb, _ := sc.config.EndgameHashMB()
	if sim {
		mb = min(mb, config.SimTableMB())
	}
	if mb == sc.tableMB {
		return nil
	}
	if _, err := e.Command(fmt.Sprintf("setoption name EndgameHash value %d", mb)); err != nil {
		return sc.engineFailed(err)
	}
	sc.tableMB = mb
	return nil
}

// setEndgameHash is `set endgame-hash <size>`: a size in MB, or a share of
// memory (`25%`), stored as MB rounded down to a power of two; the engine's
// table takes it at once.
func (sc *ShellController) setEndgameHash(arg string) (string, error) {
	mb, err := parseEndgameHash(arg, int(memory.TotalMemory()>>20))
	if err != nil {
		return "", err
	}
	if sc.simRunning() || sc.solving() || sc.inferRunning() {
		return "", errors.New("a search is running; stop it first")
	}
	sc.config.Persist(config.ConfigEndgameHash, mb)
	if err := sc.config.Write(); err != nil {
		log.Err(err).Msg("error-writing-config")
	}
	eff, note := sc.config.EndgameHashMB()
	if sc.eng != nil {
		if _, err := sc.eng.Command(fmt.Sprintf("setoption name EndgameHash value %d", eff)); err != nil {
			return "", sc.engineFailed(err)
		}
		sc.tableMB = eff
	}
	if note != "" {
		return note, nil
	}
	return fmt.Sprintf("%d MB", eff), nil
}

// parseEndgameHash reads a table size: MB (`512`, `512MB`), or a share of
// totalMB (`25%`), rounded down to a power of two.
func parseEndgameHash(arg string, totalMB int) (int, error) {
	bad := fmt.Errorf("endgame-hash takes a size in MB (512) or a share of memory (25%%), not %q", arg)
	s := strings.TrimSpace(arg)
	var mb int
	if pct, ok := strings.CutSuffix(s, "%"); ok {
		f, err := strconv.ParseFloat(pct, 64)
		if err != nil || !(f > 0 && f <= 100) || totalMB <= 0 {
			return 0, bad
		}
		mb = int(f / 100 * float64(totalMB))
	} else {
		s = strings.TrimSuffix(strings.TrimSuffix(s, "MB"), "mb")
		n, err := strconv.Atoi(s)
		if err != nil || n < 1 {
			return 0, bad
		}
		mb = n
	}
	return min(config.FloorPowerOfTwo(mb), 65536), nil
}

// restartEngine ends the session and starts another (an analysis's turn
// tried once more after a failure).
func (sc *ShellController) restartEngine() (*siuengine.Engine, error) {
	sc.closeEngine()
	return sc.engine()
}

// warnFailedTurns says which turns an analysis could not analyze, each
// with its position, to reproduce it.
func (sc *ShellController) warnFailedTurns(result *gameanalysis.GameAnalysisResult) {
	for _, f := range result.Failed {
		sc.showMessage(fmt.Sprintf("Warning: turn %d was not analyzed: %v", f.Turn+1, f))
	}
}

// engineFailed ends a session that failed other than by refusing a
// command (the next search starts another), and returns err.
func (sc *ShellController) engineFailed(err error) error {
	if errors.Is(err, siuengine.ErrBusy) {
		// A search is running in the background: the session is fine.
		return errMacondoSolving
	}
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

// withEarlier adds to a position, when options ask for a two-turn read
// (-carry), the position of the opponent's play before their last
// (`earlier`), if there was one.
func (sc *ShellController) withEarlier(cgp string, options CmdOptions) (string, error) {
	if _, ok := options["carry"]; !ok {
		return cgp, nil
	}
	earlier, err := sc.game.EarlierReadCGP()
	if err != nil || earlier == "" {
		return cgp, err
	}
	return cgp + " earlier " + earlier, nil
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
	return siuengine.MoveToSIU(m, sc.game.Board(), sc.game.Alphabet())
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
		if strings.HasPrefix(l, "info progress ") || strings.HasPrefix(l, "info string provenance") ||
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

// engineMoveLister is puzzles.MoveLister on the shell's engine
// (siuengine's ListMoves).
func (sc *ShellController) engineMoveLister(g *game.Game, made *move.Move) ([]*move.Move, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	moves, err := e.ListMoves(g, made)
	if err != nil {
		return nil, sc.engineFailed(err)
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
