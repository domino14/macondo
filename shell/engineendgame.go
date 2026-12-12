package shell

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// The shell's `endgame` and `peg`: searches the engine runs in the
// background (`go endgame`, `go peg`), shown as the shell showed Go's.

// engineSearch is an endgame or pre-endgame search running for the shell.
type engineSearch struct {
	mu      sync.Mutex
	kind    string // "endgame" or "peg"
	running bool
	done    chan struct{}
	cancel  context.CancelFunc
	err     error
	lines   []string
	best    string
	// The position and the parameters after `go peg`, and the plays'
	// orderings once an export has read them (the engine's last search is
	// then another).
	cgp, args string
	outcomes  map[string][]siuengine.PegOutcome
}

// searchRunning is whether an endgame or pre-endgame search is running.
func (sc *ShellController) searchRunning() bool {
	if sc.esearch == nil {
		return false
	}
	sc.esearch.mu.Lock()
	defer sc.esearch.mu.Unlock()
	return sc.esearch.running
}

// startSearch runs `go <args>` on the position in the background; done is
// closed once it has answered.
func (sc *ShellController) startSearch(kind, cgp, args string) (*engineSearch, error) {
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	if err := sc.useTable(e, false); err != nil {
		return nil, err
	}
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, sc.engineFailed(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	s := &engineSearch{kind: kind, running: true, done: make(chan struct{}), cancel: cancel, cgp: cgp, args: strings.TrimPrefix(args, kind)}
	sc.esearch = s
	go func() {
		defer close(s.done)
		err := e.Stream(ctx, "go "+args, "bestmove", func(l string) {
			s.mu.Lock()
			s.lines = append(s.lines, l)
			if b, ok := strings.CutPrefix(l, "bestmove "); ok {
				s.best = b
			}
			s.mu.Unlock()
		})
		s.mu.Lock()
		s.running = false
		s.err = sc.engineFailed(err)
		s.mu.Unlock()
	}()
	return s, nil
}

// stopSearch is `endgame stop` and `peg stop`.
func (sc *ShellController) stopSearch(kind string) error {
	if !sc.searchRunning() || sc.esearch.kind != kind {
		return fmt.Errorf("no %s to cancel", kind)
	}
	sc.esearch.cancel()
	return nil
}

// lineMoves are the moves of a line as Go moves, each read on the game as
// it stands when it is made.
func (sc *ShellController) lineMoves(line []string) ([]*move.Move, error) {
	return siuengine.ReplayLine(sc.game.Game, line)
}

// endgame runs the endgame in the background (for interactive use).
func (sc *ShellController) endgame(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) > 0 {
		switch cmd.args[0] {
		case "stop":
			return msg(""), sc.stopSearch("endgame")
		case "output":
			out, err := sc.endgameOutput(true)
			return msg(out), err
		}
		return nil, fmt.Errorf("unknown endgame subcommand %q (try `help endgame`)", cmd.args[0])
	}
	s, quick, err := sc.startEndgame(cmd)
	if err != nil {
		return nil, err
	}
	go func() {
		<-s.done
		out, err := sc.endgameResult(s, quick)
		if err != nil {
			sc.showError(err)
			return
		}
		sc.showMessage(out)
	}()
	return msg(""), nil
}

// endgameSync is `endgame` for scripts.
func (sc *ShellController) endgameSync(cmd *shellcmd) (*Response, error) {
	s, quick, err := sc.startEndgame(cmd)
	if err != nil {
		return nil, err
	}
	<-s.done
	out, err := sc.endgameResult(s, quick)
	if err != nil {
		return nil, err
	}
	return msg(out), nil
}

// endgameQuickPlies is the bots' quick endgame's depth.
const endgameQuickPlies = 2

func (sc *ShellController) startEndgame(cmd *shellcmd) (*engineSearch, bool, error) {
	if sc.game == nil {
		return nil, false, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, false, errMacondoSolving
	}
	args, err := engineArgs(sc, commandSpecs["endgame"], cmd.options)
	if err != nil {
		return nil, false, err
	}
	quick := cmd.options.Bool("quick")
	if quick {
		if _, ok := cmd.options["plies"]; !ok {
			args += fmt.Sprintf(" depth %d", endgameQuickPlies)
		}
		args += " firstwin"
		sc.showMessage("quick endgame, as the bots play it")
	} else {
		if _, ok := cmd.options["plies"]; !ok {
			args += fmt.Sprintf(" depth %d", defaultEndgamePlies)
		}
		// The engine doesn't deepen unless asked.
		if !cmd.options.Bool("disable-id") {
			args += " id"
		}
	}
	sc.showMessage(sc.game.ToDisplayText())
	// The opponent's rack: what's unseen (the bag is empty).
	s, err := sc.startSearch("endgame", sc.game.ToCGP(false), "endgame"+args)
	return s, quick, err
}

// endgameResult says what the endgame found.
func (sc *ShellController) endgameResult(s *engineSearch, quick bool) (string, error) {
	if s.err != nil {
		return "", s.err
	}
	return sc.endgameOutput(false, quick)
}

// endgameOutput is the last endgame's result: short (its line), or in
// full.
func (sc *ShellController) endgameOutput(short bool, quick ...bool) (string, error) {
	s := sc.esearch
	if s == nil || s.kind != "endgame" {
		return "", errors.New("no endgame has been run yet")
	}
	s.mu.Lock()
	lines := slices.Clone(s.lines)
	s.mu.Unlock()
	best, ranked := siuengine.EndgameResult(lines)
	if best == nil {
		return "", errors.New("the endgame search stopped before it found any move; give it more time")
	}
	moves, err := sc.lineMoves(best.Line)
	if err != nil {
		return "", err
	}
	if short {
		return sc.nlbString(moves), nil
	}
	final := best.Spread + sc.game.CurrentSpread()
	var b strings.Builder
	if len(quick) > 0 && quick[0] {
		fmt.Fprintf(&b, "Quick endgame, as the bots play it: %d plies, then greedy play to the end; it looks only for the result.\n", best.Depth)
		switch {
		case final > 0:
			b.WriteString("It sees a win.\n")
		case final < 0:
			b.WriteString("It sees no win.\n")
		default:
			b.WriteString("It sees a tie.\n")
		}
	} else {
		how := "estimated at the search's depth"
		if best.Exact {
			how = "exact"
		}
		fmt.Fprintf(&b, "Best sequence has a spread difference (value) of %+d (%s)\n", best.Spread, how)
		fmt.Fprintf(&b, "Final spread after seq: %+d\n", final)
	}
	b.WriteString(sc.endgameSequenceString(moves, best.Searched))
	if len(ranked) > 1 {
		b.WriteString("Other variations:\n")
		for i, r := range ranked[1:] {
			rm, err := sc.lineMoves(r.Line)
			if err != nil {
				return "", err
			}
			fmt.Fprintf(&b, "%d) %+d: %s\n", i+2, r.Spread, sc.nlbString(rm))
		}
	}
	return b.String(), nil
}

// nlbString writes a line of moves on one line, each with its score.
func (sc *ShellController) nlbString(moves []*move.Move) string {
	bd := sc.game.Board().Copy()
	parts := make([]string, len(moves))
	for i, m := range moves {
		parts[i] = fmt.Sprintf("%s (%d)", strings.TrimSpace(bd.MoveDescriptionWithPlaythrough(m)), m.Score())
		bd.PlaceMoveTiles(m)
	}
	return strings.Join(parts, " ")
}

// pegMaxShown is how many plays a pre-endgame's result shows by default.
const pegMaxShown = 30

// preendgame runs the pre-endgame in the background (for interactive use).
func (sc *ShellController) preendgame(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) > 0 {
		switch cmd.args[0] {
		case "stop":
			return msg(""), sc.stopSearch("peg")
		case "output":
			// Still solving: the results after the last depth finished.
			if s := sc.esearch; s != nil && s.kind == "peg" && sc.searchRunning() {
				return msg(sc.pegPrelim(s)), nil
			}
			out, err := sc.pegOutput(1, true)
			return msg(out), err
		case "export":
			return sc.pegExport(cmd)
		}
		return nil, fmt.Errorf("unknown peg subcommand %q (try `help peg`)", cmd.args[0])
	}
	s, shown, err := sc.startPeg(cmd)
	if err != nil {
		return nil, err
	}
	go func() {
		<-s.done
		out, err := sc.pegResult(s, shown, cmd)
		if err != nil {
			sc.showError(err)
			return
		}
		sc.showMessage(out)
	}()
	return msg(""), nil
}

// preendgameSync is `peg` for scripts.
func (sc *ShellController) preendgameSync(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) > 0 {
		if cmd.args[0] == "export" {
			return sc.pegExport(cmd)
		}
		return nil, fmt.Errorf("unknown peg subcommand %q (try `help peg`)", cmd.args[0])
	}
	s, shown, err := sc.startPeg(cmd)
	if err != nil {
		return nil, err
	}
	<-s.done
	out, err := sc.pegResult(s, shown, cmd)
	if err != nil {
		return nil, err
	}
	return msg(out), nil
}

func (sc *ShellController) startPeg(cmd *shellcmd) (*engineSearch, int, error) {
	if sc.game == nil {
		return nil, 0, errors.New("please load a game first with the `load` command")
	}
	if sc.solving() {
		return nil, 0, errMacondoSolving
	}
	args, err := engineArgs(sc, commandSpecs["peg"], cmd.options)
	if err != nil {
		return nil, 0, err
	}
	if _, ok := cmd.options["endgameplies"]; !ok {
		args += fmt.Sprintf(" depth %d", defaultPEGEndgamePlies)
	}
	// The early cutoff unless turned off, as the app has it: it never
	// changes the best play, and makes most solves several times faster.
	if _, ok := cmd.options["early-cutoff"]; !ok {
		args += " cutoff"
	}
	// Iterative deepening unless turned off (the engine doesn't deepen
	// unless asked), but not for one order of the bag, which has no plays
	// for a shallower depth to rank, nor for plays named with -only-solve
	// unless -disable-id says otherwise (as Macondo's Go shell had it):
	// every depth solves them again, and the shallow ones can cost more
	// than the last (13M P(AH) of the manual: 17 million endgames at 1
	// ply alone). The endgames inside deepen only with -endgame-id.
	if pegDeepens(cmd.options) {
		args += " id"
	}
	shown, err := cmd.options.IntDefault("maxsolutions", pegMaxShown)
	if err != nil {
		return nil, 0, err
	}
	if ev := strings.ToUpper(cmd.options.String("eventuality")); ev != "" {
		// The bag holds what is unseen but a full rack, the opponent's rack
		// dealt or not (a CGP needn't give it).
		unseen := sc.game.Bag().TilesRemaining() + len([]rune(sc.game.RackLettersFor(sc.game.NextPlayer())))
		if nib := max(unseen-game.RackTileLimit, 0); len([]rune(ev)) != nib {
			return nil, 0, fmt.Errorf("eventuality %q has %d tile(s) but the bag has %d — they must match exactly",
				ev, len([]rune(ev)), nib)
		}
		if len(cmd.options["only-solve"]) != 1 {
			return nil, 0, errors.New("-eventuality explains one play: name it with -only-solve")
		}
	}
	cgp, err := sc.positionCGPWith(cmd.options.String("opprack"))
	if err != nil {
		return nil, 0, err
	}
	sc.showMessage(sc.game.ToDisplayText())
	s, err := sc.startSearch("peg", cgp, "peg"+args)
	return s, shown, err
}

// pegExport is `peg export <file>`: the last pre-endgame's results in full,
// as JSON (siuengine.PegExport), with how each order of the bag plays out
// for the plays named with -only-solve (the winner if none are).
func (sc *ShellController) pegExport(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) != 2 {
		return nil, errors.New("peg export <file> [-only-solve <play>]...")
	}
	s := sc.esearch
	if s == nil || s.kind != "peg" {
		return nil, errors.New("no pre-endgame has been run yet")
	}
	if sc.searchRunning() {
		return nil, errMacondoSolving
	}
	s.mu.Lock()
	plays := siuengine.PegPlays(s.lines)
	s.mu.Unlock()
	if len(plays) == 0 {
		return nil, errors.New("the pre-endgame found no play")
	}
	var explain []string
	for _, v := range cmd.options.StringArray("only-solve") {
		m, err := engineMove(sc, v)
		if err != nil {
			return nil, err
		}
		explain = append(explain, m)
	}
	if len(explain) == 0 {
		explain = []string{plays[0].Move}
	}
	for _, m := range explain {
		i := slices.IndexFunc(plays, func(p siuengine.PegPlay) bool { return p.Move == m })
		if i < 0 {
			return nil, fmt.Errorf("%s isn't one of the plays solved", m)
		}
		if plays[i].Cut {
			return nil, fmt.Errorf("%s was cut off: solve it whole, with -also or -early-cutoff false", m)
		}
	}
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	outcomes := map[string][]siuengine.PegOutcome{}
	x, err := siuengine.NewPegExport(s.cgp, s.args, plays, func(m string) ([]siuengine.PegOutcome, error) {
		if s.outcomes != nil {
			return s.outcomes[m], nil
		}
		lines, err := e.Command("result outcomes " + m)
		outcomes[m] = siuengine.PegOutcomes(lines)
		return outcomes[m], err
	})
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	if s.outcomes == nil {
		s.outcomes = outcomes
	}
	if err := x.Explain(context.Background(), e, explain); err != nil {
		return nil, sc.engineFailed(err)
	}
	if err := x.WriteFile(cmd.args[1]); err != nil {
		return nil, err
	}
	return msg(fmt.Sprintf("Wrote %d plays' results to %s, with how each order of the bag plays out for %s.", len(x.Plays), cmd.args[1], strings.Join(explain, ", "))), nil
}

// pegDeepens says whether a peg command's solve deepens (the engine's
// `id`): unless -disable-id turns it off, but not with -eventuality, nor
// with -only-solve unless -disable-id false asks for it.
func pegDeepens(options CmdOptions) bool {
	if options.String("eventuality") != "" {
		return false
	}
	if _, set := options["disable-id"]; set {
		return !options.Bool("disable-id")
	}
	return len(options.StringArray("only-solve")) == 0
}

// pegPlay is a pre-endgame play's result, with its move.
type pegPlay struct {
	siuengine.PegPlay
	m *move.Move
}

// pegPlays reads the last pre-endgame's result lines, best first.
func (sc *ShellController) pegPlays() ([]pegPlay, error) {
	s := sc.esearch
	if s == nil || s.kind != "peg" {
		return nil, errors.New("no pre-endgame has been run yet")
	}
	s.mu.Lock()
	lines := slices.Clone(s.lines)
	s.mu.Unlock()
	var plays []pegPlay
	for _, p := range siuengine.PegPlays(lines) {
		m, err := sc.moveFromEngine(p.Move)
		if err != nil {
			return nil, err
		}
		plays = append(plays, pegPlay{PegPlay: p, m: m})
	}
	return plays, nil
}

// pegProgress is how far through its depth a running pre-endgame is, from
// the engine's last progress report: "Solving depth 4: 80 of 358 orderings
// done (22%), 271272 endgames so far." ("" before the engine says). The
// orderings (or plays, or replies) aren't equal shares of the work: some
// take far longer than others.
func pegProgress(lines []string) string {
	for i := len(lines) - 1; i >= 0; i-- {
		f := strings.Fields(lines[i])
		if len(f) < 2 || f[0] != "info" || f[1] != "progress" {
			continue
		}
		get := func(k string) string {
			for j := 2; j+1 < len(f); j++ {
				if f[j] == k {
					return f[j+1]
				}
			}
			return ""
		}
		total, _ := strconv.Atoi(get("total"))
		if total <= 0 {
			return ""
		}
		done, _ := strconv.Atoi(get("done"))
		stage := ""
		if get("stage") == "tiebreak" {
			stage = ", the tiebreak"
		}
		return fmt.Sprintf("Solving depth %s%s: %d of %d %s done (%d%%), %s endgames so far.",
			get("searching"), stage, done, total, get("unit"), 100*done/total, get("endgames"))
	}
	return ""
}

// pegPrelim is a running pre-endgame's results after its last finished
// depth: each play's wins out of its orderings then, or that it was cut
// off; the endgames go deeper before it ends, and the results can change.
func (sc *ShellController) pegPrelim(s *engineSearch) string {
	s.mu.Lock()
	lines := slices.Clone(s.lines)
	s.mu.Unlock()
	depth, plays := siuengine.PegPrelim(lines)
	at := ""
	if p := pegProgress(lines); p != "" {
		at = p + "\n"
	}
	if depth == 0 {
		return at + "Still solving: no depth finished yet. `peg output` again in a while."
	}
	var b strings.Builder
	b.WriteString(at)
	fmt.Fprintf(&b, "Still solving. After depth %d (preliminary: deeper endgames can change them):\n", depth)
	fmt.Fprintf(&b, "%-20s%-8s%-8s%-2s\n", "Play", "Wins", "%Win", "")
	for i, p := range plays {
		if i >= pegMaxShown {
			fmt.Fprintf(&b, "(+%d more)\n", len(plays)-i)
			break
		}
		name := p.Move
		if m, err := sc.moveFromEngine(p.Move); err == nil {
			name = sc.describe(m)
		}
		if p.Cut {
			fmt.Fprintf(&b, "%-20s%-8s%-8s%-2s\n", name, "---", "---", "❌")
			continue
		}
		fmt.Fprintf(&b, "%-20s%-8.1f%-8.2f\n", name, p.Points, 100*p.Points/float64(max(p.Orderings(), 1)))
	}
	return b.String()
}

// pegResult says what the pre-endgame found: the winner, then each play's
// results, the eventuality's explanation first if one was asked for.
func (sc *ShellController) pegResult(s *engineSearch, shown int, cmd *shellcmd) (string, error) {
	if s.err != nil {
		return "", s.err
	}
	var prefix strings.Builder
	if ev := cmd.options.String("eventuality"); ev != "" {
		s.mu.Lock()
		var expl []string
		for _, l := range s.lines {
			if rest, ok := strings.CutPrefix(l, "info peg-eventuality step "); ok {
				expl = append(expl, rest)
			}
		}
		s.mu.Unlock()
		path := cmd.options.String("trace-file")
		if path == "" {
			path = "peg-trace.txt"
		}
		box := "The engine gave no explanation.\n"
		if x := siuengine.ParsePegExplanation(expl); x != nil {
			box = pegVerdictBox(sc.game.Game, ev, x)
		}
		// The file has the box and the engine's own lines.
		if err := os.WriteFile(path, []byte(box+"\n"+strings.Join(expl, "\n")+"\n"), 0o644); err != nil {
			return "", err
		}
		prefix.WriteString(box)
		fmt.Fprintf(&prefix, "(written to %s)\n\n", path)
	}
	out, err := sc.pegOutput(shown, false)
	if err != nil {
		return "", err
	}
	return prefix.String() + out, nil
}

// pegOutput is the pre-endgame's table, the best n plays (and those given
// with -also); short: the best play's line alone.
func (sc *ShellController) pegOutput(n int, short bool) (string, error) {
	plays, err := sc.pegPlays()
	if err != nil {
		return "", err
	}
	if len(plays) == 0 {
		return "", errors.New("the pre-endgame found no play")
	}
	if short {
		p := plays[0]
		out, err := sc.pegOutcomes(&p)
		if err != nil {
			return "", err
		}
		total := p.Orderings()
		return fmt.Sprintf("%-20s%-8.2f%%%-32s", sc.describe(p.m), 100*p.Points/float64(max(total, 1)), out), nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Winner: %s\n", plays[0].m.ShortDescription())
	fmt.Fprintf(&b, "%-20s%-8s%-8s%-9s%-32s%-2s\n", "Play", "Wins", "%Win", "Spread", "Outcomes", "")
	for i := range plays {
		p := &plays[i]
		if i >= n {
			break
		}
		total := p.Orderings()
		pts, wp, spd, mark := "---", "---", "", ""
		out := ""
		if p.Cut {
			mark = "❌"
		} else {
			pts = fmt.Sprintf("%.1f", p.Points)
			wp = fmt.Sprintf("%.2f", 100*p.Points/float64(max(total, 1)))
			if p.HasSpread {
				spd = fmt.Sprintf("%.2f", float64(p.Spread)/float64(max(total, 1)))
			}
			if out, err = sc.pegOutcomes(p); err != nil {
				return "", err
			}
		}
		fmt.Fprintf(&b, "%-20s%-8s%-8s%-9s%-32s%-2s\n", sc.describe(p.m), pts, wp, spd, out, mark)
	}
	b.WriteString("❌ marks plays cut off early\n")
	b.WriteString("[] brackets indicate order does not matter\n")
	return b.String(), nil
}

// pegOutcomes is a play's orderings as Macondo shows them: the tiles in
// the order they are drawn, those our play draws in brackets (in one
// order) when it draws more than one, grouped by result.
func (sc *ShellController) pegOutcomes(p *pegPlay) (string, error) {
	outcomes := sc.esearch.outcomes[p.Move]
	if sc.esearch.outcomes == nil {
		e, err := sc.engine()
		if err != nil {
			return "", err
		}
		lines, err := e.Command("result outcomes " + p.Move)
		if err != nil {
			return "", sc.engineFailed(err)
		}
		outcomes = siuengine.PegOutcomes(lines)
	}
	return groupOutcomes(outcomes, sc.game.Alphabet(), p.m.TilesPlayed())
}

// groupOutcomes writes a play's orderings (drawing tp tiles) by result:
// the tiles in the order they are drawn, those the play draws in brackets
// (in one order) when it draws more than one. An ordering that the players'
// choices among tied plays decide has our win percentage after it.
func groupOutcomes(outcomes []siuengine.PegOutcome, alph *tilemapping.TileMapping, tp int) (string, error) {
	var wins, draws, mixed, losses []string
	for _, o := range outcomes {
		mls, err := tilemapping.ToMachineLetters(o.Bag, alph)
		if err != nil {
			return "", err
		}
		s := ""
		if tp > 1 {
			drawn := mls[:min(tp, len(mls))]
			if !slices.IsSorted(drawn) {
				// Shown once, in letter order.
				continue
			}
			s = "[" + tilemapping.MachineWord(drawn).UserVisible(alph) + "]" + tilemapping.MachineWord(mls[len(drawn):]).UserVisible(alph)
		} else {
			s = tilemapping.MachineWord(mls).UserVisible(alph)
		}
		switch o.Outcome {
		case "win":
			wins = append(wins, s)
		case "draw":
			draws = append(draws, s)
		case "mixed":
			mixed = append(mixed, fmt.Sprintf("%s(%.0f%%)", s, 100*(o.Win+o.Draw/2)))
		default:
			losses = append(losses, s)
		}
	}
	slices.Sort(wins)
	slices.Sort(draws)
	slices.Sort(mixed)
	slices.Sort(losses)
	var out []string
	if len(wins) > 0 {
		out = append(out, "👍: "+strings.Join(wins, " "))
	}
	if len(draws) > 0 {
		out = append(out, "🤝: "+strings.Join(draws, " "))
	}
	if len(mixed) > 0 {
		out = append(out, "🎲: "+strings.Join(mixed, " "))
	}
	if len(losses) > 0 {
		out = append(out, "👎: "+strings.Join(losses, " "))
	}
	return strings.Join(out, " "), nil
}
