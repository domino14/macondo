package shell

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/inference"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/simstats"
)

// explain's sims and read run in the engine. The explainer reads the sim
// through explainer.SimResult (engineSimResult) and the engine's results
// through simstats.EngineResults.

// engineSimResult is the shell's last engine sim as the explainer reads
// it.
type engineSimResult struct{ sc *ShellController }

func (r engineSimResult) CandidateStats() []simstats.CandidateStats {
	plays, _ := r.sc.simReport()
	out := make([]simstats.CandidateStats, 0, len(plays))
	for _, p := range plays {
		m := p.m
		usesBlank := false
		for _, t := range m.Tiles() {
			if t.IsBlanked() {
				usesBlank = true
				break
			}
		}
		cs := simstats.CandidateStats{
			Move:        m,
			Play:        strings.TrimSpace(r.sc.describe(m)),
			Leave:       m.LeaveString(),
			Score:       m.Score(),
			TilesPlayed: m.TilesPlayed(),
			IsBingo:     m.BingoPlayed(),
			UsesBlank:   usesBlank,
			WinPct:      p.wp,
			WinPctCI:    z99 * p.wpse,
			Equity:      p.eq,
			EquityCI:    z99 * p.eqse,
			Rollouts:    p.iters,
		}
		for ply, pl := range p.plies {
			cs.Plies = append(cs.Plies, simstats.CandidatePlyStats{
				Ply: ply + 1, Ours: ply%2 == 1, MeanScore: pl.score, Stdev: pl.sd,
				BingoPct: pl.bingo, Iterations: p.iters,
			})
		}
		out = append(out, cs)
	}
	return out
}

// Iterations is the rollouts of the play the sim ranks first: a best-arm
// sim gives its plays different numbers, the leaders the most.
func (r engineSimResult) Iterations() int {
	plays, _ := r.sc.simReport()
	if len(plays) == 0 {
		return 0
	}
	return plays[0].iters
}

func (r *engineResults) BingoPct(play string, ply int) (float64, error) {
	p, err := r.siuPlay(play)
	if err != nil {
		return 0, err
	}
	m, err := r.sc.moveFromEngine(p)
	if err != nil {
		return 0, err
	}
	plays, _ := r.sc.simReport()
	for _, sp := range plays {
		if sp.m.Equals(m, false, true) {
			if ply < len(sp.plies) {
				return sp.plies[ply].bingo, nil
			}
			return 0, nil
		}
	}
	return 0, errors.New("that play wasn't among the plays simmed")
}

func (r *engineResults) Lanes(play string, ply int) (*simstats.EngineLanes, error) {
	p, err := r.siuPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("lanes %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	el := &simstats.EngineLanes{}
	dim := r.sc.game.Board().Dim()
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case len(f) > 8 && f[1] == "lane":
			lane := field(f, "lane")
			e := simstats.EngineLane{}
			if n, err := strconv.Atoi(lane); err == nil {
				e.Index = n - 1
			} else if len(lane) == 1 && lane[0] >= 'A' && int(lane[0]-'A') < dim {
				e.Vertical, e.Index = true, int(lane[0]-'A')
			} else {
				continue
			}
			e.Count, _ = strconv.Atoi(field(f, "count"))
			e.MeanScore, _ = strconv.ParseFloat(field(f, "meanscore"), 64)
			e.MaxScore, _ = strconv.Atoi(field(f, "maxscore"))
			e.Bingos, _ = strconv.Atoi(field(f, "bingos"))
			e.Best = goDescription(field(f, "best"))
			el.Lanes = append(el.Lanes, e)
		case len(f) > 8 && f[1] == "lanes":
			el.Total, _ = strconv.Atoi(field(f, "total"))
			el.Placements, _ = strconv.Atoi(field(f, "placements"))
			el.SingleTile, _ = strconv.Atoi(field(f, "single"))
			el.Scoreless, _ = strconv.Atoi(field(f, "scoreless"))
		}
	}
	return el, nil
}

// explain asks a model to explain the best play: the engine sims the plays
// (with a read of the opponent's rack first, with -infer), and the
// explainer builds its facts from the sim.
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
	if sc.game == nil {
		return nil, errors.New("please load or create a game first")
	}
	unseenTiles := sc.game.Bag().TilesRemaining() + int(sc.game.RackFor(sc.game.NextPlayer()).NumTiles())
	if unseenTiles <= 8 {
		return nil, errors.New("GenAI explainability is currently only available for 2 or more tiles in the bag")
	}
	if sc.aiexplainer == nil {
		sc.aiexplainer = explainer.NewService(sc.config)
	}
	if len(sc.curPlayList) == 0 {
		if _, err := sc.genMovesAndDescription(40); err != nil {
			return nil, err
		}
	}

	// The sim's options: 5 plies and a 99% stop unless given.
	simOptions := CmdOptions{"plies": {"5"}, "stop": {"99"}}
	for _, k := range []string{"plies", "stop", "threads", "opprack"} {
		if v, ok := cmd.options[k]; ok {
			simOptions[k] = v
		}
	}
	// From 7 or fewer in the bag the rollouts search the endgames they
	// reach, as the analyzer's do.
	simOptions["endgame-leaves-bag"] = []string{"7"}
	// The play compared against, kept (` also <m>`).
	keep := ""
	compare, err := sc.comparisonPlay(cmd.options.String("vs"))
	if err != nil {
		return nil, err
	}
	if compare != nil && compare.Move != nil {
		if compare.FromHistory {
			sc.showMessage(fmt.Sprintf("Comparing against the play you made: %s (use -vs off to skip)",
				strings.TrimSpace(sc.describe(compare.Move))))
		}
		// Simmed whatever it ranks, and topped up to the leader's rollouts
		// when the sim stops (kept with -avoid-prune).
		if !slices.ContainsFunc(sc.curPlayList, func(m2 *move.Move) bool { return m2.Equals(compare.Move, false, true) }) {
			if err := sc.assignEquity(compare.Move); err != nil {
				return nil, err
			}
			sc.curPlayList = append(sc.curPlayList, compare.Move)
		}
		keep = " also " + sc.siuMove(compare.Move)
	}

	inferring := cmd.options.Bool("infer") || cmd.options.String("infer-time") != ""
	var inferInput *explainer.InferenceInput
	if inferring {
		// The same plays without the read first: the engine keeps only its
		// last sim's results, and the explanation is of the sim with it.
		sc.showMessage("Simulating without a read of the opponent's rack, to see what the read changes...")
		if err := sc.runEngineSimWait(simOptions, keep); err != nil {
			return nil, fmt.Errorf("failed to run simulation: %w", err)
		}
		baseline := engineSimResult{sc}.CandidateStats()
		secs, err := cmd.options.IntDefault("infer-time", defaultExplainInferSeconds)
		if err != nil {
			return nil, err
		}
		if secs <= 0 {
			return nil, errors.New("-infer-time must be a positive number of seconds")
		}
		withRead := CmdOptions{}
		for k, v := range simOptions {
			withRead[k] = v
		}
		withRead["useinferences"] = []string{"weightedrandomracks"}
		sc.showMessage(fmt.Sprintf("Reading the opponent's rack from their last play (up to %ds), then simulating...", secs))
		// The read runs for its time (-infer-time, 20 s by default).
		if err := sc.runEngineSimWait(withRead, keep+fmt.Sprintf(" infertime %d", secs*1000)); err != nil {
			return nil, fmt.Errorf("failed to run simulation: %w", err)
		}
		summary, err := sc.simReadSummary()
		switch {
		case err != nil:
			// There may be nothing to read - an opening position has no last
			// play - and that is a perfectly ordinary thing to ask about.
			log.Err(err).Msg("no read; explaining without one")
			sc.showMessage("Could not read the opponent's rack (" + err.Error() + "); explaining without one.")
		case summary == nil:
			sc.showMessage("The read concluded nothing about the opponent's rack; explaining without one.")
		default:
			inferInput = &explainer.InferenceInput{Summary: summary, Baseline: baseline}
		}
	} else {
		sc.showMessage("Running simulation for AI explanation...")
		if err := sc.runEngineSimWait(simOptions, keep); err != nil {
			return nil, fmt.Errorf("failed to run simulation: %w", err)
		}
	}

	result, err := sc.aiexplainer.Explain(context.Background(), &explainer.ExplainInput{
		Game:      sc.game,
		Simmer:    engineSimResult{sc},
		SimStats:  sc.simStats,
		Compare:   compare,
		Inference: inferInput,
		Model:     cmd.options.String("model"),
		// The sim left the engine on this position, in its lexicon.
		LeaveValue: sc.engineLeaveValue,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to generate explanation: %w", err)
	}
	// Which model answered, and what it cost.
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

// runEngineSimWait sims the play list in the engine and waits for it;
// extra is added to the go line.
func (sc *ShellController) runEngineSimWait(options CmdOptions, extra string) error {
	sc.simExtra = extra
	defer func() { sc.simExtra = "" }()
	if err := sc.startEngineSim(options); err != nil {
		return err
	}
	<-sc.esim.done
	return sc.esim.err
}

// simReadSummary is what the last sim's read concluded, for the
// explainer, or an error saying why there was none.
func (sc *ShellController) simReadSummary() (*inference.Summary, error) {
	s := sc.esim
	if s == nil {
		return nil, errors.New("no sim")
	}
	s.mu.Lock()
	skipped, summary := s.readSkipped, s.readSummary
	s.mu.Unlock()
	if skipped != "" {
		return nil, errors.New(skipped)
	}
	if summary == nil {
		return nil, errors.New("the sim made no read")
	}
	e, err := sc.engine()
	if err != nil {
		return nil, err
	}
	lines, err := e.Command("result leaves top 1000000")
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	tl, err := e.Command("result leavetiles")
	if err != nil {
		return nil, sc.engineFailed(err)
	}
	pool := sc.unseenPool()
	r := &inferRead{summary: summary, lines: tl}
	r.parse(sc, pool)
	kept, _ := strconv.Atoi(summary["kept"])
	tau, _ := strconv.ParseFloat(summary["tau"], 64)
	alph := sc.game.Alphabet()
	var leaves []inferLeave
	var racks []inference.WeightedLeave
	sumP2 := 0.0
	for _, l := range lines {
		il, ok := parseInferLeave(strings.Fields(l))
		if !ok || il.dropped != "" {
			continue
		}
		leaves = append(leaves, il)
		sumP2 += il.prob * il.prob
		mls, err := tilemapping.ToMachineLetters(il.leave, alph)
		if err != nil {
			return nil, err
		}
		racks = append(racks, inference.WeightedLeave{Leave: mls, Weight: il.prob})
	}
	if len(leaves) == 0 || len(r.tiles) == 0 {
		return nil, nil
	}
	out := &inference.Summary{
		NumRacks:   len(leaves),
		RackLength: kept,
		Complete:   true,
		Tau:        tau,
	}
	if sumP2 > 0 {
		out.ESS = 1 / sumP2
	}
	for i, il := range leaves {
		if i < 3 {
			out.TopWeightPct += 100 * il.prob
		}
		if i < explainer.InferredRacksShown {
			out.Racks = append(out.Racks, inference.RackSummary{
				Leave: il.leave, Weight: il.weight, Pct: 100 * il.prob, Measured: il.source == "measured",
			})
		}
	}
	for _, t := range r.tiles {
		if t.Unseen > 0 || t.FoundPct > 0 {
			out.Tiles = append(out.Tiles, t)
		}
	}
	sort.Slice(out.Tiles, func(i, j int) bool {
		return math.Abs(out.Tiles[i].HoldsPct-out.Tiles[i].ChanceHoldsPct) >
			math.Abs(out.Tiles[j].HoldsPct-out.Tiles[j].ChanceHoldsPct)
	})
	bag := make([]uint8, alph.NumLetters())
	for ml, n := range pool {
		if int(ml) < len(bag) {
			bag[ml] = uint8(n)
		}
	}
	out.Shape = inference.RackShapeOf(racks, kept, bag, sc.game.Bag().LetterDistribution())
	return out, nil
}
