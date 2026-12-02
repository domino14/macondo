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
	if _, err := e.SetPosition(cgp); err != nil {
		return nil, sc.engineFailed(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	s := &engineSearch{kind: kind, running: true, done: make(chan struct{}), cancel: cancel}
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

// endgameLine is an `info endgame` line read.
type endgameLine struct {
	rank   int
	depth  int
	move   string
	spread int
	exact  bool
	moves  []string // the line
	search int      // how many of them the search looked at
}

func parseEndgameLine(l string) (endgameLine, bool) {
	f := strings.Fields(l)
	if len(f) < 3 || f[0] != "info" || f[1] != "endgame" {
		return endgameLine{}, false
	}
	var el endgameLine
	for i := 2; i < len(f); i++ {
		switch f[i] {
		case "rank":
			el.rank, _ = strconv.Atoi(f[i+1])
		case "depth":
			el.depth, _ = strconv.Atoi(f[i+1])
		case "move":
			el.move = f[i+1]
		case "spread":
			el.spread, _ = strconv.Atoi(f[i+1])
		case "exact":
			el.exact = f[i+1] == "1"
		case "line":
			el.search = -1
			for _, m := range f[i+1:] {
				if m == "|" {
					el.search = len(el.moves)
					continue
				}
				el.moves = append(el.moves, m)
			}
			if el.search < 0 {
				el.search = len(el.moves)
			}
			return el, el.move != ""
		}
	}
	return el, el.move != ""
}

// lineMoves are the moves of a line as Go moves, each read on the game as
// it stands when it is made (a copy).
func (sc *ShellController) lineMoves(line []string) ([]*move.Move, error) {
	g := sc.game.Game.Copy()
	var out []*move.Move
	for _, text := range line {
		m, err := siuengine.MoveFromSIU(g, text)
		if err != nil {
			return out, err
		}
		out = append(out, m)
		if err := g.PlayMove(m, false, 0); err != nil {
			return out, err
		}
	}
	return out, nil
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
		args += " noid firstwin"
		sc.showMessage("quick endgame, as the bots play it")
	} else if _, ok := cmd.options["plies"]; !ok {
		args += fmt.Sprintf(" depth %d", defaultEndgamePlies)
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
	var best *endgameLine
	var ranked []endgameLine
	for _, l := range lines {
		el, ok := parseEndgameLine(l)
		if !ok {
			continue
		}
		if el.rank > 0 {
			ranked = append(ranked, el)
			continue
		}
		e := el
		best = &e
	}
	if len(ranked) > 0 {
		best = &ranked[0]
	}
	if best == nil {
		return "", errors.New("the endgame search stopped before it found any move; give it more time")
	}
	moves, err := sc.lineMoves(best.moves)
	if err != nil {
		return "", err
	}
	if short {
		return sc.nlbString(moves), nil
	}
	final := best.spread + sc.game.CurrentSpread()
	var b strings.Builder
	if len(quick) > 0 && quick[0] {
		fmt.Fprintf(&b, "Quick endgame, as the bots play it: %d plies, then greedy play to the end; it looks only for the result.\n", best.depth)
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
		if best.exact {
			how = "exact"
		}
		fmt.Fprintf(&b, "Best sequence has a spread difference (value) of %+d (%s)\n", best.spread, how)
		fmt.Fprintf(&b, "Final spread after seq: %+d\n", final)
	}
	b.WriteString(sc.endgameSequenceString(moves, best.search))
	if len(ranked) > 1 {
		b.WriteString("Other variations:\n")
		for i, r := range ranked[1:] {
			rm, err := sc.lineMoves(r.moves)
			if err != nil {
				return "", err
			}
			fmt.Fprintf(&b, "%d) %+d: %s\n", i+2, r.spread, sc.nlbString(rm))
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
			out, err := sc.pegOutput(1, true)
			return msg(out), err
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
	shown, err := cmd.options.IntDefault("maxsolutions", pegMaxShown)
	if err != nil {
		return nil, 0, err
	}
	if ev := strings.ToUpper(cmd.options.String("eventuality")); ev != "" {
		if nib := sc.game.Bag().TilesRemaining(); len([]rune(ev)) != nib {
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

// pegPlay is a pre-endgame play's result.
type pegPlay struct {
	text                   string
	m                      *move.Move
	points                 float64
	wins, draws, losses    int
	spread                 int
	hasSpread, cut         bool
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
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 5 || f[0] != "info" || f[1] != "peg" || f[2] != "move" {
			continue
		}
		p := pegPlay{text: f[3]}
		for i := 4; i+1 < len(f); i += 2 {
			v := f[i+1]
			switch f[i] {
			case "points":
				p.points, _ = strconv.ParseFloat(v, 64)
			case "win":
				p.wins, _ = strconv.Atoi(v)
			case "draw":
				p.draws, _ = strconv.Atoi(v)
			case "loss":
				p.losses, _ = strconv.Atoi(v)
			case "spread":
				p.spread, _ = strconv.Atoi(v)
				p.hasSpread = true
			case "cut":
				p.cut = v == "1"
			}
		}
		m, err := sc.moveFromEngine(p.text)
		if err != nil {
			return nil, err
		}
		p.m = m
		plays = append(plays, p)
	}
	return plays, nil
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
			if strings.HasPrefix(l, "info peg eventuality ") {
				expl = append(expl, strings.TrimPrefix(l, "info peg eventuality "))
			}
		}
		s.mu.Unlock()
		path := cmd.options.String("trace-file")
		if path == "" {
			path = "peg-trace.txt"
		}
		if err := os.WriteFile(path, []byte(strings.Join(expl, "\n")+"\n"), 0o644); err != nil {
			return "", err
		}
		fmt.Fprintf(&prefix, "Eventuality %s (written to %s):\n", strings.ToUpper(ev), path)
		for _, l := range expl {
			prefix.WriteString("  " + l + "\n")
		}
		prefix.WriteString("\n")
	}
	out, err := sc.pegOutput(shown, false)
	if err != nil {
		return "", err
	}
	return prefix.String() + out, nil
}

// pegOutput is the pre-endgame's table, the best n plays (and those given
// with -avoid-prune); short: the best play's line alone.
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
		total := p.wins + p.draws + p.losses
		return fmt.Sprintf("%-20s%-8.2f%%%-32s", sc.describe(p.m), 100*p.points/float64(max(total, 1)), out), nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Winner: %s\n", plays[0].m.ShortDescription())
	fmt.Fprintf(&b, "%-20s%-8s%-8s%-9s%-32s%-2s\n", "Play", "Wins", "%Win", "Spread", "Outcomes", "")
	for i := range plays {
		p := &plays[i]
		if i >= n {
			break
		}
		total := p.wins + p.draws + p.losses
		pts, wp, spd, mark := "---", "---", "", ""
		out := ""
		if p.cut {
			mark = "❌"
		} else {
			pts = fmt.Sprintf("%.1f", p.points)
			wp = fmt.Sprintf("%.2f", 100*p.points/float64(max(total, 1)))
			if p.hasSpread {
				spd = fmt.Sprintf("%.2f", float64(p.spread)/float64(max(total, 1)))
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
	e, err := sc.engine()
	if err != nil {
		return "", err
	}
	lines, err := e.Command("result outcomes " + p.text)
	if err != nil {
		return "", sc.engineFailed(err)
	}
	alph := sc.game.Alphabet()
	tp := p.m.TilesPlayed()
	var wins, draws, losses []string
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 7 || f[1] != "outcome" {
			continue
		}
		mls, err := tilemapping.ToMachineLetters(field(f, "bag"), alph)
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
		switch {
		case slices.Contains(f, "win"):
			wins = append(wins, s)
		case slices.Contains(f, "draw"):
			draws = append(draws, s)
		default:
			losses = append(losses, s)
		}
	}
	slices.Sort(wins)
	slices.Sort(draws)
	slices.Sort(losses)
	var out []string
	if len(wins) > 0 {
		out = append(out, "👍: "+strings.Join(wins, " "))
	}
	if len(draws) > 0 {
		out = append(out, "🤝: "+strings.Join(draws, " "))
	}
	if len(losses) > 0 {
		out = append(out, "👎: "+strings.Join(losses, " "))
	}
	return strings.Join(out, " "), nil
}
