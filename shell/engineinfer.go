package shell

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/inference"
	"github.com/domino14/macondo/siuengine"
)

// The shell's `infer`: the engine reads what the opponent kept from their
// last play (`go infer`), and the shell shows the read: a summary, the
// likeliest leaves, each tile's chance; `ranks` and `leave` look leaves up
// in the engine's read afterwards (`result leaves`, `result leave`).

// inferDefaultBudget is the read's mini-sims when neither -budget nor
// -time is given: the elite bot's.
const inferDefaultBudget = 1000

// inferShown is how many leaves the read's table shows.
const inferShown = 15

// inferLeave is a leave of the read as the engine wrote it.
type inferLeave = siuengine.InferLeave

// inferRead is the shell's last read.
type inferRead struct {
	mu      sync.Mutex
	running bool
	done    chan struct{}
	err     error
	*siuengine.InferRead
	lines []string
}

// inferRunning is whether the engine is reading for the shell.
func (sc *ShellController) inferRunning() bool {
	if sc.eread == nil {
		return false
	}
	sc.eread.mu.Lock()
	defer sc.eread.mu.Unlock()
	return sc.eread.running
}

// infer is `infer`: a verb, or a read started in the background.
func (sc *ShellController) infer(cmd *shellcmd) (*Response, error) {
	if resp, handled, err := sc.inferVerb(cmd); handled {
		return resp, err
	}
	r, err := sc.startEngineInfer(cmd.options)
	if err != nil {
		return nil, err
	}
	sc.showMessage("Rangefinding started. Please wait until it is done.")
	go func() {
		<-r.done
		if r.err != nil {
			sc.showError(r.err)
			return
		}
		sc.showMessage(sc.inferSummary(false))
	}()
	return nil, nil
}

// inferSync is `infer` for scripts: the read, waited for, and its summary.
func (sc *ShellController) inferSync(cmd *shellcmd) (*Response, error) {
	if resp, handled, err := sc.inferVerb(cmd); handled {
		return resp, err
	}
	r, err := sc.startEngineInfer(cmd.options)
	if err != nil {
		return nil, err
	}
	<-r.done
	if r.err != nil {
		return nil, r.err
	}
	return msg(sc.inferSummary(false)), nil
}

// startEngineInfer starts the engine's read of the last play.
func (sc *ShellController) startEngineInfer(options CmdOptions) (*inferRead, error) {
	if sc.game == nil {
		return nil, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, errMacondoSolving
	}
	args, err := engineArgs(sc, commandSpecs["infer"], options)
	if err != nil {
		return nil, err
	}
	_, budget := options["budget"]
	_, timed := options["time"]
	// Without either, the elite bot's budget; with a time alone, the
	// engine reads as many mini-sims as fit in it.
	if !budget && !timed {
		args += fmt.Sprintf(" budget %d", inferDefaultBudget)
	}
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	r := &inferRead{running: true, done: make(chan struct{})}
	sc.eread = r
	cgp, err := sc.withEarlier(sc.positionCGP(), options)
	if err != nil {
		return nil, err
	}
	pool := sc.unseenPool()
	logNext := sc.inferLogNext
	sc.inferLogNext = false
	go func() {
		defer close(r.done)
		// Seeded afresh, as a sim is: the engine's default seed would give
		// every read of a position the same draws.
		_, lines, err := e.Search(cgp, fmt.Sprintf("infer seed %d top %d%s", frand.Uint64n(1<<62), inferShown, args), 24*time.Hour)
		if err == nil {
			var tl []string
			tl, err = e.Command("result leavetiles")
			lines = append(lines, tl...)
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		r.running = false
		if err != nil {
			r.err = sc.engineFailed(err)
			return
		}
		r.lines = lines
		r.parse(sc, pool)
		if logNext {
			if err := os.WriteFile(InferLog, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
				r.err = err
			}
		}
	}()
	return r, nil
}

// unseenPool is the tiles the player on turn can't see, by tile: what the
// opponent's leave is drawn from.
func (sc *ShellController) unseenPool() map[tilemapping.MachineLetter]int {
	return siuengine.UnseenPool(sc.game.Game)
}

// parseInferLeave reads `info infer leave <tiles> ...`.
func parseInferLeave(f []string) (inferLeave, bool) { return siuengine.ParseInferLeave(f) }

// parse reads the read's lines: the summary, the leaves, each tile.
func (r *inferRead) parse(sc *ShellController, pool map[tilemapping.MachineLetter]int) {
	r.InferRead = siuengine.ReadInfer(r.lines, sc.game.Alphabet(), pool)
}

// inferSummary is the read: what it was, then (detailed) its likeliest
// leaves and each tile's chance, else how the tiles moved.
func (sc *ShellController) inferSummary(detailed bool) string {
	r := sc.eread
	if r == nil {
		return "No inference. Run `infer` first."
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.running {
		return "The read is still running."
	}
	if r.err != nil {
		return "The read failed: " + r.err.Error()
	}
	s := r.Summary
	if len(s) == 0 {
		for _, l := range r.lines {
			if msg, ok := strings.CutPrefix(l, "info infer skipped "); ok {
				return "No inference: " + msg
			}
		}
		return "No inference details. Could not draw an inference from the last play."
	}
	var ss strings.Builder
	how := "sampled from the prior, the rest imputed"
	if s["enumerated"] == "1" {
		how = "every leave measured"
	}
	tau, _ := strconv.ParseFloat(s["tau"], 64)
	fmt.Fprintf(&ss, "Read of %s leaves of %s tiles (%s): %s measured by %s mini-sims, tau %.3f",
		s["leaves"], s["kept"], how, s["measured"], s["sims"], tau)
	if b, ok := s["bits"]; ok {
		if x, err := strconv.ParseFloat(b, 64); err == nil {
			fmt.Fprintf(&ss, ", %.2f bits", x)
		}
	}
	if k := s["known"]; k != "" && k != "0" {
		fmt.Fprintf(&ss, "; %s tiles known", k)
	}
	if c := r.Carry; c != nil {
		if c["held"] == "1" {
			fmt.Fprintf(&ss, "\nThey passed or a phony came off since their play before: that play's read, held over (power %s).", c["power"])
		} else if e := r.Earlier; e != nil {
			fmt.Fprintf(&ss, "\nCarried from the read of their play before (power %s): %s leaves of %s tiles", c["power"], e["leaves"], e["kept"])
			if x, err := strconv.ParseFloat(e["bits"], 64); err == nil {
				fmt.Fprintf(&ss, ", %.2f bits", x)
			}
			ss.WriteString(".")
		}
	}
	ss.WriteString("\n\n")
	if !detailed {
		ss.WriteString(inference.MovementGraph(r.Tiles))
		return ss.String()
	}
	ss.WriteString("Top inferred leaves:\n")
	fmt.Fprintf(&ss, "  %-6s%-12s%-12s%-14s\n", "Rank", "Leave", "Prob %", "Source")
	for _, l := range r.Top {
		fmt.Fprintf(&ss, "  %-6d%-12s%-12.2f%-14s\n", l.Rank, l.Leave, 100*l.Prob, l.SourceLabel())
	}
	ss.WriteString("  (`infer ranks [n] [measured|imputed]` to browse, `infer leave <tiles>` for one)\n\n")
	ss.WriteString("Holds: the chance they are holding at least one, against By chance for a\n" +
		"random rack. Tile share: this tile's share of the tiles they kept on average;\n" +
		"Pool share: its share of the unseen tiles.\n\n")
	fmt.Fprintf(&ss, "%-5s%-11s%-12s%-13s%-12s%-10s\n", "Tile", "Holds %", "By chance", "Tile share", "Pool share", "# unseen")
	for _, t := range r.Tiles {
		if t.Unseen == 0 {
			continue
		}
		fmt.Fprintf(&ss, "%-5s%-11.2f%-12.2f%-13.3f%-12.3f%d\n", t.Tile, t.HoldsPct, t.ChanceHoldsPct, t.FoundPct, t.ExpectedPct, t.Unseen)
	}
	return ss.String()
}

// inferVerb reads back the read already made, rather than starting a new
// one. handled is false only when there is no subcommand.
func (sc *ShellController) inferVerb(cmd *shellcmd) (*Response, bool, error) {
	if len(cmd.args) == 0 {
		return nil, false, nil
	}
	switch cmd.args[0] {
	case "log":
		sc.inferLogNext = true
		sc.showMessage("the next read will write its lines to " + InferLog)
		return nil, true, nil
	case "details":
		return msg(sc.inferSummary(true)), true, nil
	case "output":
		return msg(sc.inferSummary(false)), true, nil
	case "ranks":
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
		out, err := sc.inferRanks(filter, n)
		return msg(out), true, err
	case "leave":
		if len(cmd.args) < 2 {
			return nil, true, errors.New("usage: infer leave <LEAVE> [<LEAVE> ...], e.g. `infer leave ITZ`")
		}
		out, err := sc.inferLeaves(cmd.args[1:])
		return msg(out), true, err
	default:
		return nil, true, errors.New("don't recognize " + cmd.args[0])
	}
}

// inferQuery runs `result <args>` on the last read.
func (sc *ShellController) inferQuery(args string) ([]string, error) {
	if sc.eread == nil {
		return nil, errors.New("no inference available; run `infer` first")
	}
	if sc.inferRunning() {
		return nil, errors.New("the read is still running")
	}
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	lines, err := e.Command("result " + args)
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	return lines, nil
}

// inferRanks is the read's ranking, the measured or imputed leaves only
// with filter, n of them (15 by default); ranks are in the whole read.
func (sc *ShellController) inferRanks(filter string, n int) (string, error) {
	if n <= 0 {
		n = inferShown
	}
	top := n
	if filter == "measured" || filter == "imputed" {
		// Filtered here: the whole read.
		top = math.MaxInt32
	}
	lines, err := sc.inferQuery(fmt.Sprintf("leaves top %d", top))
	if err != nil {
		return "", err
	}
	var ss strings.Builder
	label := "leaves"
	if filter == "measured" || filter == "imputed" {
		label = filter + " leaves"
	}
	fmt.Fprintf(&ss, "Posterior ranking — top %d %s:\n", n, label)
	fmt.Fprintf(&ss, "  %-6s%-12s%-12s%-14s\n", "Rank", "Leave", "Prob %", "Source")
	shown, cum := 0, 0.0
	for _, l := range lines {
		il, ok := parseInferLeave(strings.Fields(l))
		if !ok {
			continue
		}
		if (filter == "measured" && il.Source != "measured") || (filter == "imputed" && il.Source != "imputed") {
			continue
		}
		fmt.Fprintf(&ss, "  %-6d%-12s%-12.2f%-14s\n", il.Rank, il.Leave, 100*il.Prob, il.SourceLabel())
		cum += il.Prob
		shown++
		if shown >= n {
			break
		}
	}
	if shown == 0 {
		ss.WriteString("  (none)\n")
		return ss.String(), nil
	}
	fmt.Fprintf(&ss, "  these %d hold %.1f%% of the posterior\n", shown, 100*cum)
	return ss.String(), nil
}

// inferLeaves is the read's view of each leave.
func (sc *ShellController) inferLeaves(leaves []string) (string, error) {
	upper := make([]string, len(leaves))
	for i, l := range leaves {
		// A kept blank is ?; lowercase is the regular tile.
		upper[i] = strings.ToUpper(l)
	}
	lines, err := sc.inferQuery("leave " + strings.Join(upper, " "))
	if err != nil {
		return "", err
	}
	var ss strings.Builder
	for _, l := range lines {
		il, ok := parseInferLeave(strings.Fields(l))
		if !ok {
			continue
		}
		switch il.Dropped {
		case "impossible":
			fmt.Fprintf(&ss, "Leave %s is impossible: the wrong length, without the tiles known, or tiles not unseen.\n", il.Leave)
		case "ruled-out":
			fmt.Fprintf(&ss, "Leave %s: measured %d time(s) with likelihood 0 — the play made is never chosen with this leave, so the read ruled it out.\n", il.Leave, il.Measured)
		case "negligible":
			fmt.Fprintf(&ss, "Leave %s is not in the read: its weight is below the negligible-mass cutoff (prior %.6g%%).\n", il.Leave, 100*il.Prior)
		default:
			fmt.Fprintf(&ss, "Leave %s [%s]: posterior %.6g%% (rank %d), prior %.6g%%", il.Leave, strings.ToUpper(il.SourceLabel()), 100*il.Prob, il.Rank, 100*il.Prior)
			if il.Prior > 0 {
				fmt.Fprintf(&ss, ", lift %.4gx", il.Prob/il.Prior)
			}
			fmt.Fprintf(&ss, ", likelihood %.6g\n", il.Likelihood)
		}
	}
	return ss.String(), nil
}
