package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/wailsapp/wails/v3/pkg/application"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/simstats"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/turnplayer"
)

// An explanation: a language model explains, from a finished sim, why its
// best play is best (and how it beats the move the record makes there).
// The sim shown is explained if it is of the position and finished; else
// the app sims first, by the sim settings (twice when it reads the
// opponent's rack: without the read, then with it, so the explanation can
// say what the read changed). The app is told how it stands by an
// "explain" event, once a second while the model writes.

func init() {
	application.RegisterEvent[ExplainUpdate]("explain")
}

// ExplainSettings are who explains: a provider (its name, as the config's
// genai-provider; "" is that setting) and its model ("" the provider's
// default, a cheap one); and what the best play is compared with (Vs, not
// kept): "" the move the record makes there, explainVsRunnerUp the sim's second best, explainVsNone nothing, else a
// play in the engine's notation, simmed with the others. A play compared
// with that is the sim's best is contrasted with the runner-up instead.
// The providers' API keys are kept in Macondo's config.yaml.
type ExplainSettings struct {
	Provider string `yaml:"provider,omitempty" json:"provider"`
	Model    string `yaml:"model,omitempty" json:"model"`
	Vs       string `yaml:"-" json:"vs"`
}

// What an explanation's best play may be compared with, besides the move
// made and a play (ExplainSettings.Vs).
const (
	explainVsRunnerUp = "runner-up"
	explainVsNone     = "none"
)

// explainVsPlay: vs names a play.
func explainVsPlay(vs string) bool {
	return vs != "" && vs != explainVsRunnerUp && vs != explainVsNone
}

// ExplainUpdate is how an explanation stands: of which position, its
// stage (sim-baseline: simming without the read; sim; asking: the model
// writing; done, stopped or error), who answers, the time asking, and once
// done the explanation (markdown), what it was about, its tokens and what
// it cost (in US dollars, when the model's price is known), and the prompt
// sent.
type ExplainUpdate struct {
	ID       int    `json:"id"`
	Line     int    `json:"line"`
	Turn     int    `json:"turn"`
	Running  bool   `json:"running"`
	Stage    string `json:"stage"`
	Error    string `json:"error"`
	Provider string `json:"provider"`
	Model    string `json:"model"`
	Ms       int    `json:"ms"`
	// Reused: the sim shown was explained, not one of its own.
	Reused   bool   `json:"reused"`
	Text     string `json:"text"`
	Best     string `json:"best"`
	Compared string `json:"compared"`
	// PlayedBest is that the move made here is the sim's best: the
	// explanation then contrasts it with the runner-up, which Compared
	// names (as it does a play asked about that is the best).
	PlayedBest bool `json:"playedBest"`
	// Read: the sim read the opponent's rack; Baseline: and was compared
	// with a sim without the read.
	Read            bool    `json:"read"`
	Baseline        bool    `json:"baseline"`
	InputTokens     int     `json:"inputTokens"`
	OutputTokens    int     `json:"outputTokens"`
	TokensEstimated bool    `json:"tokensEstimated"`
	Cost            float64 `json:"cost"`
	CostKnown       bool    `json:"costKnown"`
	CostNote        string  `json:"costNote"`
	Prompt          string  `json:"prompt"`
}

// explanation is the explanation under way, or the last one.
type explanation struct {
	mu     sync.Mutex
	u      ExplainUpdate
	cancel context.CancelFunc
	done   chan struct{}
}

func (ex *explanation) update() ExplainUpdate {
	ex.mu.Lock()
	defer ex.mu.Unlock()
	return ex.u
}

// ExplainProvider is a provider as the app offers it: its models and
// prices, whether the config has its key, and whether it is the config's
// genai-provider.
type ExplainProvider struct {
	explainer.Provider
	HasKey     bool `json:"hasKey"`
	Configured bool `json:"configured"`
}

// ExplainProviders are the providers an explanation can come from.
func (s *GameService) ExplainProviders() []ExplainProvider {
	configured := s.cfg.GetString(config.ConfigGenaiProvider)
	out := make([]ExplainProvider, 0, len(explainer.Providers))
	for _, p := range explainer.Providers {
		out = append(out, ExplainProvider{
			Provider:   p,
			HasKey:     p.Local || s.cfg.GetString(p.KeyConfig) != "",
			Configured: p.Name == configured,
		})
	}
	return out
}

// OpenRouterModels are the models OpenRouter serves that can explain (they
// call the explainer's tools), with their prices.
func (s *GameService) OpenRouterModels() ([]explainer.Model, error) {
	return explainer.OpenRouterModels(context.Background())
}

// SetExplainKey keeps a provider's API key in Macondo's config.yaml ("" to
// forget it).
func (s *GameService) SetExplainKey(provider, key string) error {
	p := explainer.ProviderNamed(provider)
	if p == nil {
		return fmt.Errorf("no provider %q", provider)
	}
	s.cfg.Persist(p.KeyConfig, strings.TrimSpace(key))
	return s.cfg.Write()
}

// explainMinUnseen: an explanation needs two tiles or more in the bag (a
// sim's rollouts with fewer are endgames the explainer doesn't describe).
const explainMinUnseen = 9

// Explain explains the position after turns of the line shown, which must
// know the rack on turn; an explanation under way stops first. sim are the
// sim settings, for a sim of its own, and extra the user's plays to sim
// besides the best (as Sim's).
func (s *GameService) Explain(turns int, st ExplainSettings, sim SimSettings, extra []SimExtra) (*ExplainUpdate, error) {
	g, sess, err := s.at(turns)
	if err != nil {
		return nil, err
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, errors.New("the game is over here")
	}
	if g.Bag().TilesRemaining()+int(g.RackFor(g.NextPlayer()).NumTiles()) < explainMinUnseen {
		return nil, errors.New("explanations need two tiles or more in the bag")
	}
	provider := st.Provider
	if provider == "" {
		provider = s.cfg.GetString(config.ConfigGenaiProvider)
	}
	p := explainer.ProviderNamed(provider)
	if p == nil {
		return nil, fmt.Errorf("no provider %q", provider)
	}
	if !p.Local && s.cfg.GetString(p.KeyConfig) == "" && os.Getenv("MACONDO_NO_LLM") != "1" {
		return nil, fmt.Errorf("there's no %s API key: add one in the explanation's settings", p.Label)
	}
	model := st.Model
	if model == "" {
		model = p.Default
	}
	s.StopExplain()
	line := sess.Line().ID
	reuse := s.finishedSim(line, turns)
	// A play to compare with is simmed with the others: a finished sim
	// without it is simmed again.
	if explainVsPlay(st.Vs) {
		if reuse != nil && !reuse.simmed(st.Vs) {
			reuse = nil
		}
		if !slices.ContainsFunc(extra, func(x SimExtra) bool { return x.Siu == st.Vs }) {
			extra = append(slices.Clone(extra), SimExtra{Siu: st.Vs, Match: true})
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	ex := &explanation{cancel: cancel, done: make(chan struct{})}
	s.mu.Lock()
	s.explainID++
	ex.u = ExplainUpdate{ID: s.explainID, Line: line, Turn: turns, Running: true, Stage: "sim",
		Provider: p.Name, Model: model, Reused: reuse != nil}
	if reuse != nil {
		ex.u.Stage = "asking"
	}
	s.explain = ex
	s.mu.Unlock()
	made := playedMove(sess.History().Events, g, turns)
	go func() {
		defer close(ex.done)
		defer cancel()
		res, err := s.explainRun(ctx, ex, turns, reuse, made, st, p.Name, model, sim, extra)
		ex.mu.Lock()
		ex.u.Running = false
		switch {
		case ctx.Err() != nil:
			ex.u.Stage = "stopped"
		case err != nil:
			ex.u.Stage, ex.u.Error = "error", err.Error()
		default:
			ex.u.Stage = "done"
			ex.u.Text = res.Explanation
			ex.u.Model = res.Model
			ex.u.InputTokens, ex.u.OutputTokens = res.InputTokens, res.OutputTokens
			ex.u.TokensEstimated = res.TokensEstimated
			ex.u.Cost, ex.u.CostKnown = res.CostUSD, res.CostKnown
			if res.CostKnown {
				ex.u.CostNote = costNote(p, res)
			}
			ex.u.Prompt = res.Prompt.Notes("") + res.Prompt.String()
		}
		u := ex.u
		ex.mu.Unlock()
		s.emitExplain(u)
	}()
	u := ex.update()
	return &u, nil
}

// costNote says how an explanation's cost was reckoned.
func costNote(p *explainer.Provider, res *explainer.ExplainResult) string {
	if p.Local {
		return "run on this computer"
	}
	note := "at " + p.Label + "'s list prices"
	if p.Name == "deepseek" {
		if explainer.DeepSeekOffPeak(time.Now()) {
			note = "at DeepSeek's off-peak list prices (half its peak ones)"
		} else {
			note = "at DeepSeek's peak list prices (off-peak is half)"
		}
		note += "; less if it had seen the prompt recently"
	}
	if res.TokensEstimated {
		note += "; at least, since the provider didn't report its tokens: they are reckoned from the prompt's and the explanation's lengths"
	}
	return note
}

// explainRun sims (unless reuse, a finished sim of the position, is
// explained) and has the model explain the sim.
func (s *GameService) explainRun(ctx context.Context, ex *explanation, turns int, reuse *sim,
	made *move.Move, st ExplainSettings, provider, model string, simSt SimSettings, extra []SimExtra) (*explainer.ExplainResult, error) {

	sm := reuse
	var baseline []simstats.CandidateStats
	if sm == nil {
		simSt = explainSim(simSt)
		if simSt.Infer {
			// The plays without the read first: the engine keeps only its
			// last sim's results, and the explanation is of the sim with it.
			ex.mu.Lock()
			ex.u.Stage = "sim-baseline"
			ex.mu.Unlock()
			s.emitExplain(ex.update())
			off := simSt
			off.Infer = false
			b, err := s.explainSimRun(ctx, turns, off, extra)
			if err != nil {
				return nil, err
			}
			if baseline, err = candidates(b); err != nil {
				return nil, err
			}
		}
		ex.mu.Lock()
		ex.u.Stage = "sim"
		ex.mu.Unlock()
		s.emitExplain(ex.update())
		var err error
		if sm, err = s.explainSimRun(ctx, turns, simSt, extra); err != nil {
			return nil, err
		}
	}
	ss, cur, err := s.simResults()
	if err != nil {
		return nil, err
	}
	if cur != sm {
		return nil, errors.New("another sim replaced the one to explain")
	}
	cands, err := candidates(sm)
	if err != nil {
		return nil, err
	}
	if len(cands) == 0 {
		return nil, errors.New("the sim has no plays")
	}
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	in := &explainer.ExplainInput{
		Game:     &turnplayer.BaseTurnPlayer{Game: sm.g.Copy()},
		Simmer:   simCandidates{c: cands, bestArm: sm.update().BAI},
		SimStats: ss,
		Provider: provider,
		Model:    model,
		LeaveValue: func(leave string) (float64, error) {
			lines, err := e.Command("leave " + leave)
			if err != nil {
				return 0, err
			}
			for _, l := range lines {
				if v, ok := strings.CutPrefix(l, "leave "); ok {
					return strconv.ParseFloat(v, 64)
				}
			}
			return 0, errors.New("the engine gave no leave value")
		},
	}
	sm.mu.Lock()
	readLines, read := sm.readLines, sm.u.Read != nil
	sm.mu.Unlock()
	// The play compared with: the one asked for, else the one made there.
	compared := ""
	vs, fromHistory := made, true
	switch {
	case st.Vs == explainVsNone:
		vs = nil
	case st.Vs == explainVsRunnerUp:
		// The best, which the explainer contrasts with the runner-up.
		vs, fromHistory = cands[0].Move, false
	case st.Vs != "":
		if vs, err = siuengine.MoveFromSIU(sm.g, st.Vs); err != nil {
			return nil, fmt.Errorf("%s: %w", st.Vs, err)
		}
		fromHistory = false
	}
	if vs != nil {
		siu := siuengine.MoveToSIU(vs, sm.g.Board(), sm.g.Alphabet())
		for _, c := range cands {
			if siuengine.MoveToSIU(c.Move, sm.g.Board(), sm.g.Alphabet()) == siu {
				in.Compare = &explainer.ComparisonRequest{Move: c.Move, FromHistory: fromHistory}
				compared = c.Play
			}
		}
		if compared == "" && explainVsPlay(st.Vs) {
			return nil, errors.New("the sim didn't sim the play to compare with")
		}
	}
	if read {
		summary := siuengine.ReadInfer(readLines, sm.g.Alphabet(), nil).Summary
		inf, err := explainer.EngineRead(sm.g, summary, e.Command)
		if err != nil {
			return nil, err
		}
		if inf != nil {
			in.Inference = &explainer.InferenceInput{Summary: inf, Baseline: baseline}
		}
	}
	// The play compared with is the best: the explainer contrasts it with
	// the runner-up (explainer.Analyzer's buildComparison).
	wasBest := compared != "" && compared == cands[0].Play
	if wasBest {
		compared = ""
		if len(cands) > 1 {
			compared = cands[1].Play
		}
	}
	ex.mu.Lock()
	ex.u.Stage = "asking"
	ex.u.Best, ex.u.Compared, ex.u.PlayedBest = cands[0].Play, compared, wasBest && fromHistory
	ex.u.Read, ex.u.Baseline = in.Inference != nil, in.Inference != nil && len(baseline) > 0
	ex.mu.Unlock()
	s.emitExplain(ex.update())

	// The time asking, once a second.
	start := time.Now()
	asked := make(chan struct{})
	defer close(asked)
	go func() {
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-asked:
				return
			case <-tick.C:
				ex.mu.Lock()
				ex.u.Ms = int(time.Since(start).Milliseconds())
				u := ex.u
				ex.mu.Unlock()
				s.emitExplain(u)
			}
		}
	}()
	s.mu.Lock()
	if s.explainer == nil {
		s.explainer = explainer.NewService(s.cfg)
	}
	svc := s.explainer
	s.mu.Unlock()
	res, err := svc.Explain(ctx, in)
	ex.mu.Lock()
	ex.u.Ms = int(time.Since(start).Milliseconds())
	ex.mu.Unlock()
	return res, err
}

// explainSim are the sim settings for an explanation's own sim: one that
// stops (at 99% unless the settings say, and once the leader has 10,000
// rollouts), deals the opponent's racks from a read of its own if any,
// and sims the move the record makes as much as the leader.
func explainSim(st SimSettings) SimSettings {
	if st.Stop == "" {
		st.Stop = "99"
	}
	if st.BestCap == 0 {
		st.BestCap = 10000
	}
	st.LastRead = false
	st.MatchPlayed = true
	st.Cycle = true
	return st
}

// explainSimRun sims for an explanation and waits for the sim to finish.
func (s *GameService) explainSimRun(ctx context.Context, turns int, st SimSettings, extra []SimExtra) (*sim, error) {
	if _, err := s.Sim(turns, st, extra); err != nil {
		return nil, err
	}
	s.mu.Lock()
	sm := s.sim
	s.mu.Unlock()
	select {
	case <-sm.done:
	case <-ctx.Done():
		s.StopSim()
		return nil, ctx.Err()
	}
	// Stopped, the sim is explained as it stands; another search started
	// in the meantime ends it.
	s.mu.Lock()
	replaced := s.sim != sm
	s.mu.Unlock()
	if replaced {
		return nil, errors.New("another sim replaced the one to explain")
	}
	sm.mu.Lock()
	failed := sm.u.Error
	sm.mu.Unlock()
	if failed != "" {
		return nil, errors.New("the sim failed: " + failed)
	}
	return sm, nil
}

// finishedSim is the sim shown if it is of the position after turns of
// the line, over (finished or stopped), and its results still the
// engine's; else nil.
// simmed: the sim has the play siu among its plays.
func (sm *sim) simmed(siu string) bool {
	sm.mu.Lock()
	defer sm.mu.Unlock()
	return slices.ContainsFunc(sm.u.Plays, func(p SimPlay) bool { return p.Move.Siu == siu })
}

func (s *GameService) finishedSim(line, turns int) *sim {
	s.mu.Lock()
	sm, uses := s.sim, s.engineUses
	s.mu.Unlock()
	if sm == nil || sm.uses != uses {
		return nil
	}
	sm.mu.Lock()
	defer sm.mu.Unlock()
	u := sm.u
	if u.Running || u.Error != "" || u.Line != line || u.Turn != turns || len(u.Plays) == 0 {
		return nil
	}
	return sm
}

// simCandidates is a sim's plays as the explainer reads them, and whether
// it was a best-arm sim (it had a stopping confidence).
type simCandidates struct {
	c       []simstats.CandidateStats
	bestArm bool
}

func (c simCandidates) CandidateStats() []simstats.CandidateStats { return c.c }

// BestArm is whether the sim stopped by best-arm identification.
func (c simCandidates) BestArm() bool { return c.bestArm }

// Iterations are the rollouts of the play the sim ranks first.
func (c simCandidates) Iterations() int {
	if len(c.c) == 0 {
		return 0
	}
	return c.c[0].Rollouts
}

// z99 turns a standard error into a 99% interval's half-width.
const z99 = 2.576

// candidates are a finished sim's plays, best first, as the explainer
// reads them.
func candidates(sm *sim) ([]simstats.CandidateStats, error) {
	u := sm.update()
	out := make([]simstats.CandidateStats, 0, len(u.Plays))
	for _, p := range u.Plays {
		m, err := siuengine.MoveFromSIU(sm.g, p.Move.Siu)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", p.Move.Siu, err)
		}
		usesBlank := false
		for _, t := range m.Tiles() {
			usesBlank = usesBlank || t.IsBlanked()
		}
		cs := simstats.CandidateStats{
			Move:        m,
			Play:        describe(m, sm.g.Board()),
			Leave:       m.LeaveString(),
			Score:       m.Score(),
			TilesPlayed: m.TilesPlayed(),
			IsBingo:     m.BingoPlayed(),
			UsesBlank:   usesBlank,
			WinPct:      p.Win,
			WinPctCI:    z99 * p.WinSE,
			Equity:      p.Equity,
			EquityCI:    z99 * p.EquitySE,
			Rollouts:    p.Iters,
			// The rollouts scored by searching their endgames.
			EndgameRollouts: p.Endgames,
			EndgameWinPct:   p.EndgameWin,
		}
		for ply, pl := range p.Plies {
			// The rollouts that reached the ply, where the engine says.
			n := pl.Iters
			if n == 0 {
				n = p.Iters
			}
			cs.Plies = append(cs.Plies, simstats.CandidatePlyStats{
				Ply: ply + 1, Ours: ply%2 == 1, MeanScore: pl.Score, Stdev: pl.Stdev,
				BingoPct: pl.Bingo, Iterations: n, Searched: pl.Searched,
			})
		}
		out = append(out, cs)
	}
	return out, nil
}

// playedMove is the move the record makes after turns, by the player on
// turn, nil if it makes none there (or one that doesn't read).
func playedMove(evts []*pb.GameEvent, g *game.Game, turns int) *move.Move {
	if turns >= len(evts) || int(evts[turns].PlayerIndex) != g.PlayerOnTurn() {
		return nil
	}
	switch evts[turns].Type {
	case pb.GameEvent_TILE_PLACEMENT_MOVE, pb.GameEvent_EXCHANGE, pb.GameEvent_PASS:
		if m, err := game.MoveFromEvent(evts[turns], g.Alphabet(), g.Board()); err == nil {
			return m
		}
	}
	return nil
}

// StopExplain stops the explanation under way, if any (and its sim), and
// waits for it to end.
func (s *GameService) StopExplain() {
	s.mu.Lock()
	ex := s.explain
	s.mu.Unlock()
	if ex == nil {
		return
	}
	ex.cancel()
	<-ex.done
}

// ExplainState is the last explanation's state, nil if there was none.
func (s *GameService) ExplainState() *ExplainUpdate {
	s.mu.Lock()
	ex := s.explain
	s.mu.Unlock()
	if ex == nil {
		return nil
	}
	u := ex.update()
	return &u
}

func (s *GameService) emitExplain(u ExplainUpdate) {
	if s.onExplain != nil {
		s.onExplain(u)
		return
	}
	if app := application.Get(); app != nil {
		app.Event.Emit("explain", u)
	}
}
