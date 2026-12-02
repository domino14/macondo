package shell

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/aybabtme/uniplot/histogram"
	"github.com/domino14/word-golib/tilemapping"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/montecarlo/stats"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// The shell's `sim`: the engine sims the play list in the background
// (`go sim ... only <plays>`), and the shell keeps its latest report of
// every play for `sim show`, `details`, `output` and `winner`. After the
// sim, `heatmap`, `playstats` and `tilestats` read the engine's results.

// z99 is the 99% confidence interval's half-width in standard errors.
const z99 = 2.576

// simDefaultStopCap is the shell's rollout budget per play for a sim with
// a stopping condition (the engine's own is unlimited).
const simDefaultStopCap = 1500

// simPlay is a play as the engine last reported it.
type simPlay struct {
	text               string // the engine's notation
	m                  *move.Move
	wp, wpse, eq, eqse float64 // win % and equity, and their standard errors
	iters              int
	plies              []simPly
}

// simPly is what the rollouts made at a ply after the play.
type simPly struct {
	score, sd, bingo float64
}

// engineSim is a sim the engine runs for the shell.
type engineSim struct {
	mu      sync.Mutex
	plays   []*simPlay // the last report, best first
	batch   []*simPlay // the report being read
	status  string     // why it stopped, once it has
	bai     bool
	plies   int
	running bool
	err     error
	done    chan struct{}
	cancel  context.CancelFunc
	moves   map[string]*move.Move
	// The read the sim made first, if asked to: its summary line's
	// fields, or why there was nothing to read.
	readSummary map[string]string
	readSkipped string
	// The last progress report's time and moves made (nodes).
	ms, nodes int
}

// simRunning is whether the engine is simming for the shell.
func (sc *ShellController) simRunning() bool {
	if sc.esim == nil {
		return false
	}
	sc.esim.mu.Lock()
	defer sc.esim.mu.Unlock()
	return sc.esim.running
}

// handleSim is `sim`: a verb, or a sim of the play list started in the
// background.
func (sc *ShellController) handleSim(args []string, options CmdOptions) (*Response, error) {
	if len(args) > 0 {
		return sc.simControlArguments(args)
	}
	if err := sc.startEngineSim(options); err != nil {
		return nil, err
	}
	sc.showMessage("Simulation started. `sim show` and `sim details` show how it stands, `sim stop` stops it.")
	return nil, nil
}

// simSync is `sim` for scripts: the sim, waited for, and its result.
func (sc *ShellController) simSync(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) > 0 {
		return sc.simControlArguments(cmd.args)
	}
	if err := sc.startEngineSim(cmd.options); err != nil {
		return nil, err
	}
	<-sc.esim.done
	if sc.esim.err != nil {
		return nil, sc.esim.err
	}
	return msg("Sim winner: " + sc.simWinner() + "\n" + sc.simEquityStats()), nil
}

// startEngineSim starts the engine's sim of the play list.
func (sc *ShellController) startEngineSim(options CmdOptions) error {
	if sc.game == nil {
		return errors.New("please load or create a game first")
	}
	if len(sc.curPlayList) == 0 {
		return errors.New("please generate some plays first")
	}
	if sc.simRunning() {
		return errors.New("simming already, please do a `sim stop` first")
	}
	if sc.solving() {
		return errMacondoSolving
	}
	cgp, err := sc.positionCGPWith(options.String("opprack"))
	if err != nil {
		return err
	}
	args, err := engineArgs(sc, commandSpecs["sim"], options)
	if err != nil {
		return err
	}
	plies := 2
	if v, ok := options["plies"]; ok {
		plies, _ = strconv.Atoi(v[0])
	}
	_, bai := options["stop"]
	if bai {
		// The shell's budget and rules, where not given.
		if _, ok := options["stopcap"]; !ok {
			args += fmt.Sprintf(" cap %d", simDefaultStopCap)
		}
		if _, ok := options["playcap"]; !ok {
			args += " bestcap 0"
		}
		if _, ok := options["bagcycle"]; !ok {
			args += " cycle 1"
		}
	}
	if sc.simLogNext {
		args += " log " + SimLog
		sc.simLogNext = false
		sc.showMessage("sim will log to " + SimLog)
	}
	s := &engineSim{bai: bai, plies: plies, running: true, done: make(chan struct{}), moves: map[string]*move.Move{}}
	only := make([]string, len(sc.curPlayList))
	for i, m := range sc.curPlayList {
		only[i] = sc.siuMove(m)
	}
	line := fmt.Sprintf("go sim seed %d top %d%s%s only %s", frand.Uint64n(1<<62), len(only), args, sc.simExtra, strings.Join(only, " "))
	e, err := sc.engine()
	if err != nil {
		return err
	}
	if _, err := e.SetPosition(cgp); err != nil {
		return sc.engineFailed(err)
	}
	sc.showMessage(sc.simDescription(len(only), plies, options))
	ctx, cancel := context.WithCancel(context.Background())
	s.cancel = cancel
	sc.esim = s
	sc.simStats = stats.NewEngineSimStats(&engineResults{sc: sc}, sc.game)
	go func() {
		defer close(s.done)
		err := e.Stream(ctx, line, "bestmove", func(l string) { s.read(sc, l) })
		s.mu.Lock()
		s.running = false
		s.flush()
		s.err = err
		s.mu.Unlock()
		if err != nil {
			sc.showError(sc.engineFailed(err))
			return
		}
		if ctx.Err() == nil {
			sc.showMessage(sc.simEquityStats())
		}
	}()
	return nil
}

// read takes one of the engine's lines.
func (s *engineSim) read(sc *ShellController, l string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f := strings.Fields(l)
	switch {
	case len(f) >= 2 && f[0] == "info" && f[1] == "time":
		// A progress report starts: the one before is whole.
		s.flush()
		s.ms, _ = strconv.Atoi(field(f, "time"))
		s.nodes, _ = strconv.Atoi(field(f, "nodes"))
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "status":
		s.flush()
		s.status = f[3]
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "move":
		if p := s.parse(sc, f); p != nil {
			s.batch = append(s.batch, p)
		}
	case len(f) >= 1 && f[0] == "bestmove":
		s.flush()
	case len(f) > 3 && f[0] == "info" && f[1] == "infer" && f[2] == "summary":
		s.readSummary = map[string]string{}
		for i := 3; i+1 < len(f); i += 2 {
			s.readSummary[f[i]] = f[i+1]
		}
	case len(f) > 3 && f[0] == "info" && f[1] == "infer" && f[2] == "skipped":
		s.readSkipped = strings.Join(f[3:], " ")
	}
}

// flush makes the report read so far the last.
func (s *engineSim) flush() {
	if len(s.batch) > 0 {
		s.plays = s.batch
		s.batch = nil
	}
}

// parse reads `info sim move <m> score <n> leave <l> wp <x> wpse <x> eq <x>
// eqse <x> iters <n> [ply<k>score <x> ply<k>sd <x> ply<k>bingo <x> ...]`.
func (s *engineSim) parse(sc *ShellController, f []string) *simPlay {
	p := &simPlay{text: f[3]}
	m, ok := s.moves[p.text]
	if !ok {
		var err error
		if m, err = sc.moveFromEngine(p.text); err != nil {
			return nil
		}
		s.moves[p.text] = m
	}
	p.m = m
	for i := 4; i+1 < len(f); i += 2 {
		key, v := f[i], f[i+1]
		x, _ := strconv.ParseFloat(v, 64)
		switch key {
		case "wp":
			p.wp = x
		case "wpse":
			p.wpse = x
		case "eq":
			p.eq = x
		case "eqse":
			p.eqse = x
		case "iters":
			p.iters = int(x)
		default:
			var k int
			var what string
			if n, _ := fmt.Sscanf(key, "ply%d%s", &k, &what); n == 2 && k >= 1 {
				for len(p.plies) < k {
					p.plies = append(p.plies, simPly{})
				}
				switch what {
				case "score":
					p.plies[k-1].score = x
				case "sd":
					p.plies[k-1].sd = x
				case "bingo":
					p.plies[k-1].bingo = x
				}
			}
		}
	}
	return p
}

// report is the sim's last report of its plays, best first.
func (sc *ShellController) simReport() ([]*simPlay, *engineSim) {
	s := sc.esim
	if s == nil {
		return nil, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.plays, s
}

// simIterations is the sim's rollouts per play: on average for a best-arm
// sim, whose plays get different numbers.
func simIterations(plays []*simPlay, bai bool) int {
	if len(plays) == 0 {
		return 0
	}
	if !bai {
		return plays[0].iters
	}
	total := 0
	for _, p := range plays {
		total += p.iters
	}
	return total / len(plays)
}

// describe is a play as the shell shows it.
func (sc *ShellController) describe(m *move.Move) string {
	return sc.game.Board().MoveDescriptionWithPlaythrough(m)
}

// simEquityStats is `sim show`: each play's win % and equity.
func (sc *ShellController) simEquityStats() string {
	plays, s := sc.simReport()
	if len(plays) == 0 {
		return "No simmed plays."
	}
	var ss strings.Builder
	fmt.Fprintf(&ss, "%-20s%-14s%-9s%-16s%-16s%-8s\n", "Play", "Leave", "Score", "Win%", "Equity", "Iters")
	for _, p := range plays {
		fmt.Fprintf(&ss, "%-20s%-14s%-9d%-16s%-16s%-8d\n", sc.describe(p.m), p.m.LeaveString(), p.m.Score(),
			fmt.Sprintf("%.2f±%.2f", p.wp, z99*p.wpse), fmt.Sprintf("%.2f±%.2f", p.eq, z99*p.eqse), p.iters)
	}
	if s.bai {
		fmt.Fprintf(&ss, "Iterations: %d per play on average (intervals are 99%% confidence)\n", simIterations(plays, true))
	} else {
		fmt.Fprintf(&ss, "Iterations: %d (intervals are 99%% confidence)\n", simIterations(plays, false))
	}
	return ss.String()
}

// simScoreDetails is `sim details`: by ply, what the rollouts scored.
func (sc *ShellController) simScoreDetails() string {
	plays, s := sc.simReport()
	if len(plays) == 0 {
		return "No simmed plays."
	}
	var ss strings.Builder
	for ply := 0; ply < s.plies; ply++ {
		who := "You"
		if ply%2 == 0 {
			who = "Opponent"
		}
		fmt.Fprintf(&ss, "**Ply %d (%s)**\n%-20s%-14s%8s%8s%8s%8s%8s\n%s\n",
			ply+1, who, "Play", "Leave", "Win%", "Mean", "Stdev", "Bingo %", "Iters", strings.Repeat("-", 75))
		for _, p := range plays {
			var pl simPly
			if ply < len(p.plies) {
				pl = p.plies[ply]
			}
			fmt.Fprintf(&ss, "%-20s%-14s%8.2f%8.3f%8.3f%8.3f%8d\n", sc.describe(p.m), p.m.LeaveString(),
				p.wp, pl.score, pl.sd, pl.bingo, p.iters)
		}
		ss.WriteString("\n")
	}
	fmt.Fprintf(&ss, "Iterations: %d\n", simIterations(plays, s.bai))
	return ss.String()
}

// simShortDetails is `sim output [n]`: the best n plays on a line.
func (sc *ShellController) simShortDetails(n int) string {
	plays, s := sc.simReport()
	var ss strings.Builder
	for i, p := range plays {
		if i >= n {
			break
		}
		fmt.Fprintf(&ss, "%d) %s (%.1f%%)  ", i+1, sc.describe(p.m), p.wp)
	}
	iters := 0
	if s != nil {
		iters = simIterations(plays, s.bai)
	}
	fmt.Fprintf(&ss, "; iters = %d", iters)
	return ss.String()
}

// simWinner is the play the sim ranks first.
func (sc *ShellController) simWinner() string {
	plays, _ := sc.simReport()
	if len(plays) == 0 {
		return "No simmed plays."
	}
	return plays[0].m.ShortDescription()
}

// simDescription says what a sim about to start will do: how much it
// sims and, above all, when it stops.
func (sc *ShellController) simDescription(plays, plies int, options CmdOptions) string {
	var b strings.Builder
	threads := options.String("threads")
	if threads == "" {
		threads = "all"
	}
	fmt.Fprintf(&b, "Simming %d plays, %d plies, %s threads.\n", plays, plies, threads)
	timeLimit := ""
	if t, err := options.Float("maxtime"); err == nil && t > 0 {
		timeLimit = fmt.Sprintf(", or after %v", time.Duration(t*float64(time.Second)))
	}
	stop := options.String("stop")
	if stop == "" {
		fmt.Fprintf(&b, "No stopping condition: it runs until `sim stop`%s.", timeLimit)
		return b.String()
	}
	if stop == "999" {
		stop = "99.9"
	}
	budget, _ := options.IntDefault("stopcap", simDefaultStopCap)
	fmt.Fprintf(&b, "Stops when the best play is told apart at %s%% confidence,\n", stop)
	fmt.Fprintf(&b, "  or after %s rollouts (%s per play on average)", commas(budget*plays), commas(budget))
	if pc, _ := options.IntDefault("playcap", 0); pc > 0 {
		fmt.Fprintf(&b, ",\n  or when the leading play has %s rollouts", commas(pc))
	}
	b.WriteString(timeLimit + ".\n")
	cycle, _ := options.BoolDefault("bagcycle", true)
	switch {
	case !cycle:
		b.WriteString("Bag cycling: off.")
	case options.String("opprack") != "":
		b.WriteString("Bag cycling: off (the opponent's rack is known).")
	case options.String("useinferences") != "":
		b.WriteString("Bag cycling: off (the opponent's rack is inferred).")
	default:
		b.WriteString("Bag cycling: on.")
	}
	return b.String()
}

// commas writes n with thousands separators.
func commas(n int) string {
	s := strconv.Itoa(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func (sc *ShellController) simControlArguments(args []string) (*Response, error) {
	resp := &Response{}
	switch args[0] {
	case "log":
		if sc.simRunning() {
			return nil, errors.New("please stop sim before making any log changes")
		}
		sc.simLogNext = true
		sc.showMessage("the next sim will log to " + SimLog)
	case "stop":
		if !sc.simRunning() {
			return nil, errors.New("no running sim to stop")
		}
		sc.esim.cancel()
		<-sc.esim.done
		resp.message = sc.simEquityStats()
	case "details":
		resp.message = sc.simScoreDetails()
	case "show":
		resp.message = sc.simEquityStats()
	case "winner":
		resp.message = sc.simWinner()
	case "trim":
		if len(args) != 2 {
			return nil, errors.New("trim needs an argument")
		}
		n, err := strconv.Atoi(args[1])
		if err != nil {
			return nil, err
		}
		if err := sc.simTrim(n); err != nil {
			return nil, err
		}
		resp.message = sc.displayMoveList(0)
	case "heatmap":
		if len(args) < 2 {
			return nil, errors.New("heatmap needs the play in quotes. See `help sim`")
		}
		if err := sc.simIdle(); err != nil {
			return nil, err
		}
		play := args[1]
		ply := 0
		if len(args) == 3 {
			var err error
			if ply, err = strconv.Atoi(args[2]); err != nil {
				return nil, err
			}
		}
		heatmap, err := sc.simStats.CalculateHeatmap(play, ply)
		if err != nil {
			return nil, err
		}
		// Display with the tiles of our move.
		if err := sc.placeMove(sc.game, play); err != nil {
			return nil, err
		}
		heatmap.Display()
		sc.unplaceMove(sc.game)
	case "playstats":
		if len(args) < 2 {
			return nil, errors.New("playstats needs the play in quotes. See `help sim`")
		}
		if err := sc.simIdle(); err != nil {
			return nil, err
		}
		st, err := sc.simStats.CalculatePlayStats(args[1])
		if err != nil {
			return nil, err
		}
		resp.message = st
		if len(args) == 3 && args[2] == "histogram" {
			oppHist, ourHist := sc.simStats.LastHistogram()
			fmt.Println("Opponent score histogram")
			fmt.Println("Points")
			if err := histogram.Fprint(os.Stdout, oppHist, histogram.Linear(40)); err != nil {
				return nil, err
			}
			fmt.Println("\n\nOur score histogram")
			fmt.Println("Points")
			if err := histogram.Fprint(os.Stdout, ourHist, histogram.Linear(40)); err != nil {
				return nil, err
			}
		}
	case "tilestats":
		if err := sc.simIdle(); err != nil {
			return nil, err
		}
		st, err := sc.simStats.CalculateTileStats()
		if err != nil {
			return nil, err
		}
		resp.message = st
	case "output":
		n := 5
		if len(args) > 1 {
			var err error
			if n, err = strconv.Atoi(args[1]); err != nil {
				return nil, err
			}
		}
		resp.message = sc.simShortDetails(n)
	default:
		return nil, fmt.Errorf("do not understand sim argument %v", args[0])
	}
	return resp, nil
}

// simIdle checks there is a finished sim to read results from.
func (sc *ShellController) simIdle() error {
	if sc.esim == nil {
		return errors.New("no sim to read; run `sim` first")
	}
	if sc.simRunning() {
		return errors.New("the sim is still running; `sim stop` first")
	}
	return nil
}

// simTrim drops the n plays the last sim ranked lowest from the play
// list, for the next sim.
func (sc *ShellController) simTrim(n int) error {
	plays, _ := sc.simReport()
	if len(plays) == 0 {
		return errors.New("no sim to trim from")
	}
	if n <= 0 || n >= len(plays) {
		return fmt.Errorf("can trim 1 to %d plays", len(plays)-1)
	}
	drop := map[*move.Move]bool{}
	for _, p := range plays[len(plays)-n:] {
		for _, m := range sc.curPlayList {
			if m.Equals(p.m, false, true) {
				drop[m] = true
			}
		}
	}
	kept := sc.curPlayList[:0]
	for _, m := range sc.curPlayList {
		if !drop[m] {
			kept = append(kept, m)
		}
	}
	sc.curPlayList = kept
	return nil
}

// positionCGPWith is positionCGP with the opponent known to hold opp's
// tiles (when given).
func (sc *ShellController) positionCGPWith(opp string) (string, error) {
	cgp := sc.positionCGP()
	if opp == "" {
		return cgp, nil
	}
	opp = strings.ToUpper(opp)
	if _, err := tilemapping.ToMachineLetters(opp, sc.game.Alphabet()); err != nil {
		return "", fmt.Errorf("opponent's rack %q: %w", opp, err)
	}
	f := strings.SplitN(cgp, " ", 3)
	if len(f) < 3 {
		return "", errors.New("bad position")
	}
	ours, _, _ := strings.Cut(f[1], "/")
	return f[0] + " " + ours + "/" + opp + " " + f[2], nil
}

// engineResults reads the last sim's results from the engine.
type engineResults struct{ sc *ShellController }

// query runs `result <args>` and returns its lines.
func (r *engineResults) query(args string) ([]string, error) {
	e, err := r.sc.engine()
	if err != nil {
		return nil, err
	}
	lines, err := e.Command("result " + args)
	var refused *siuengine.RefusedError
	if errors.As(err, &refused) && strings.HasPrefix(refused.Msg, "bad-move ") {
		return nil, errors.New("that play wasn't among the plays simmed")
	}
	if err != nil {
		return nil, r.sc.engineFailed(err)
	}
	return lines, nil
}

// siuPlay writes a play typed as the shell writes it (`8D QAT`, `(Pass)`,
// `(exch ABC)`) in SIU's notation.
func (r *engineResults) siuPlay(play string) (string, error) {
	norm := stats.Normalize(play)
	if norm == "pass" {
		return "pass", nil
	}
	if ex, ok := strings.CutPrefix(norm, "exchange "); ok {
		return "ex." + ex, nil
	}
	return engineMove(r.sc, norm)
}

// field is the value after key in fields, or "".
func field(fields []string, key string) string {
	for i := 0; i+1 < len(fields); i++ {
		if fields[i] == key {
			return fields[i+1]
		}
	}
	return ""
}

// line is the first of lines starting with prefix, split.
func lineWith(lines []string, prefix string) []string {
	for _, l := range lines {
		if strings.HasPrefix(l, prefix) {
			return strings.Fields(l)
		}
	}
	return nil
}

func (r *engineResults) Heatmap(play string, ply int) ([]int, error) {
	p, err := r.siuPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("heatmap %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	f := lineWith(lines, "info heatmap ")
	for i, t := range f {
		if t == "counts" {
			out := make([]int, 0, len(f)-i-1)
			for _, c := range f[i+1:] {
				n, err := strconv.Atoi(c)
				if err != nil {
					return nil, err
				}
				out = append(out, n)
			}
			return out, nil
		}
	}
	return nil, errors.New("the engine gave no heat map")
}

func (r *engineResults) Followups(play string, ply int) ([]stats.Followup, error) {
	p, err := r.siuPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("followups %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	var out []stats.Followup
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 2 || f[1] != "followup" {
			continue
		}
		count, _ := strconv.Atoi(field(f, "count"))
		score, _ := strconv.Atoi(field(f, "score"))
		out = append(out, stats.Followup{
			Play:  goDescription(field(f, "reply")),
			Count: count,
			Score: score,
			Bingo: field(f, "bingo") == "1",
		})
	}
	return out, nil
}

func (r *engineResults) Scores(play string, ply int) (map[int]int, error) {
	p, err := r.siuPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("scores %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	out := map[int]int{}
	f := lineWith(lines, "info scores ")
	for i, t := range f {
		if t != "counts" {
			continue
		}
		for _, sc := range f[i+1:] {
			a, b, ok := strings.Cut(sc, ":")
			if !ok {
				continue
			}
			score, err1 := strconv.Atoi(a)
			n, err2 := strconv.Atoi(b)
			if err1 != nil || err2 != nil {
				return nil, fmt.Errorf("bad score count %q", sc)
			}
			out[score] = n
		}
	}
	return out, nil
}

func (r *engineResults) Tiles() (map[tilemapping.MachineLetter]int, map[tilemapping.MachineLetter]int, int, error) {
	lines, err := r.query("tiles")
	if err != nil {
		return nil, nil, 0, err
	}
	present := map[tilemapping.MachineLetter]int{}
	count := map[tilemapping.MachineLetter]int{}
	racks := 0
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case len(f) >= 7 && f[1] == "tile":
			mls, err := tilemapping.ToMachineLetters(f[2], r.sc.game.Alphabet())
			if err != nil || len(mls) != 1 {
				continue
			}
			present[mls[0]], _ = strconv.Atoi(field(f, "present"))
			count[mls[0]], _ = strconv.Atoi(field(f, "count"))
		case len(f) >= 4 && f[1] == "tiles":
			racks, _ = strconv.Atoi(field(f, "racks"))
		}
	}
	return present, count, racks, nil
}

func (r *engineResults) Leave(play string) (string, error) {
	p, err := r.siuPlay(play)
	if err != nil {
		return "", err
	}
	m, err := siuengine.MoveFromSIU(r.sc.game.Game, p)
	if err != nil {
		return "", err
	}
	return m.LeaveString(), nil
}

// goDescription writes a move the engine wrote (`8D.Q(A)T`, `ex.ABC`,
// `pass`) as the shell describes moves (MoveDescriptionWithPlaythrough).
func goDescription(siu string) string {
	switch {
	case siu == "pass":
		return "(Pass)"
	case strings.HasPrefix(siu, "ex."):
		return "(exch " + strings.TrimPrefix(siu, "ex.") + ")"
	}
	coords, word, ok := strings.Cut(siu, ".")
	if !ok {
		return siu
	}
	return fmt.Sprintf("%3v %s", coords, word)
}
