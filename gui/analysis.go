package main

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
)

// A game's analysis: every move of the line shown graded against the best
// the engine finds (a sim, a pre-endgame or an endgame, by the bag), as the
// shell's `analyze` does, followed live as it goes and then reported: each
// player's mistakes, a win % across the game, each turn's best plays. The
// engine is the analysis's meanwhile. An analysis of a game loaded from a
// source, unedited, is kept in the analysis store (analysis.db in the data
// folder, the shell's), under the name the shell gives the game, and shown
// again when the game is loaded.

// AnalysisSettings are how a game is analyzed (Analyze game, and a
// batch's games; volunteering goes by Woogles' settings): whose moves (""
// both, "0" the first player's, "1" the second's; a batch names its
// player), on how many threads (0: every core; from the app's engine
// settings, settings.go), and the searches' settings.
type AnalysisSettings struct {
	Player  string `yaml:"player" json:"player"`
	Threads int    `yaml:"-" json:"-"`
	// EndgameLeavesBag is how full the bag may be for the sims' rollouts
	// to search the endgames they reach (0: none).
	EndgameLeavesBag int `yaml:"endgame-leaves-bag" json:"endgameLeavesBag"`
	// The sims: with more than seven tiles in the bag (EarlyMid), and
	// down to the pre-endgame (Late): how many plays, how many plies, and
	// when they stop (the confidence that the best is best: 90, 95, 98,
	// 99, or 999 for 99.9).
	SimPlaysEarlyMid int `yaml:"sim-plays" json:"simPlaysEarlyMid"`
	SimPliesEarlyMid int `yaml:"sim-plies" json:"simPliesEarlyMid"`
	SimStopEarlyMid  int `yaml:"sim-stop" json:"simStopEarlyMid"`
	SimPlaysLate     int `yaml:"late-sim-plays" json:"simPlaysLate"`
	SimPliesLate     int `yaml:"late-sim-plies" json:"simPliesLate"`
	SimStopLate      int `yaml:"late-sim-stop" json:"simStopLate"`
	// The pre-endgame: with up to PegMaxBag tiles in the bag (1 to 3), how
	// the opponent plays (PegSettings.Model), each endgame's plies, and the
	// most a turn takes, in seconds. Deepened, a turn stopped answers with
	// the last depth it finished; plays that can't be the best are cut off.
	PegMaxBag  int     `yaml:"peg-max-bag" json:"pegMaxBag"`
	PegModel   string  `yaml:"peg-model" json:"pegModel"`
	PegPlies   int     `yaml:"peg-plies" json:"pegPlies"`
	PegMaxTime float64 `yaml:"peg-max-time" json:"pegMaxTime"`
	// The endgame: its plies, and the most a turn takes, in seconds;
	// deepened as the pre-endgame is.
	EndgamePlies   int     `yaml:"endgame-plies" json:"endgamePlies"`
	EndgameMaxTime float64 `yaml:"endgame-max-time" json:"endgameMaxTime"`
	// Read has each sim read the opponent's leave from their last play
	// first, with ReadBudget mini-sims, and deal their racks from the read
	// (off by default).
	Read       bool `yaml:"read" json:"read"`
	ReadBudget int  `yaml:"read-budget" json:"readBudget"`
}

// analysisConfig is the analyzer's configuration for a game analyzed with
// st, whoever's moves.
func (s *GameService) analysisConfig(st AnalysisSettings) (*gameanalysis.AnalysisConfig, error) {
	ac := gameanalysis.DefaultAnalysisConfig()
	stops := []int{90, 95, 98, 99, 999}
	for _, sim := range []struct {
		name               string
		plays, plies, stop int
	}{{"the sims'", st.SimPlaysEarlyMid, st.SimPliesEarlyMid, st.SimStopEarlyMid},
		{"the late sims'", st.SimPlaysLate, st.SimPliesLate, st.SimStopLate}} {
		if sim.plays < 1 || sim.plays > 1000 {
			return nil, fmt.Errorf("%s plays: 1 to 1000, not %d", sim.name, sim.plays)
		}
		if sim.plies < 1 || sim.plies > 25 {
			return nil, fmt.Errorf("%s plies: 1 to 25, not %d", sim.name, sim.plies)
		}
		if !slices.Contains(stops, sim.stop) {
			return nil, fmt.Errorf("%s stop: 90, 95, 98, 99 or 999, not %d", sim.name, sim.stop)
		}
	}
	ac.SimPlaysEarlyMid, ac.SimPliesEarlyMid, ac.SimStopEarlyMid = st.SimPlaysEarlyMid, st.SimPliesEarlyMid, st.SimStopEarlyMid
	ac.SimPlaysEarlyPreEndgame, ac.SimPliesEarlyPreEndgame, ac.SimStopEarlyPreEndgame = st.SimPlaysLate, st.SimPliesLate, st.SimStopLate
	if st.PegMaxBag < 1 || st.PegMaxBag > gameanalysis.AnalyzerPEGMaxBag {
		return nil, fmt.Errorf("the pre-endgame: with 1 to %d tiles in the bag, not %d", gameanalysis.AnalyzerPEGMaxBag, st.PegMaxBag)
	}
	switch st.PegModel {
	case "", pegPessimistic, pegPractical:
	default:
		return nil, fmt.Errorf("no such way to play the pre-endgame: %q", st.PegModel)
	}
	for _, d := range []struct {
		name  string
		plies int
		secs  float64
	}{{"the pre-endgame's endgames", st.PegPlies, st.PegMaxTime}, {"the endgame", st.EndgamePlies, st.EndgameMaxTime}} {
		if d.plies < 1 || d.plies > 25 {
			return nil, fmt.Errorf("%s: 1 to 25 plies, not %d", d.name, d.plies)
		}
		if d.secs <= 0 {
			return nil, fmt.Errorf("%s: a time per turn above 0", d.name)
		}
	}
	ac.PEGMaxBag, ac.PEGModel, ac.PEGPlies = st.PegMaxBag, st.PegModel, st.PegPlies
	ac.PEGTime = time.Duration(st.PegMaxTime * float64(time.Second))
	ac.EndgamePlies = st.EndgamePlies
	ac.EndgameTime = time.Duration(st.EndgameMaxTime * float64(time.Second))
	ac.Threads = max(own(st.Threads, s.engineSettings().Threads), 0)
	ac.SimLeafBag = analyzerLeafBag(st.EndgameLeavesBag)
	if st.Read {
		if st.ReadBudget < 1 {
			return nil, fmt.Errorf("a read needs at least one mini-sim, not %d", st.ReadBudget)
		}
		ac.ReadBudget = st.ReadBudget
	}
	ac.SkipPartialRacks = true
	if s.tuneAnalysis != nil {
		s.tuneAnalysis(ac)
	}
	return ac, nil
}

// AnalysisUpdate is how a game's analysis stands: of which line, running
// or not (stopped by the user, or ended by an error), since when, how far
// it has got, and once done its report. Saved is the name it is kept under
// in the analysis store ("" if it isn't: a game with no source, edited,
// or a variation), SaveError why it couldn't be.
type AnalysisUpdate struct {
	ID        int              `json:"id"`
	Line      int              `json:"line"`
	Running   bool             `json:"running"`
	Stopped   bool             `json:"stopped"`
	Error     string           `json:"error"`
	Started   int64            `json:"started"`
	Ms        int64            `json:"ms"`
	Progress  AnalysisProgress `json:"progress"`
	Report    *GameReport      `json:"report"`
	Saved     string           `json:"saved"`
	SaveError string           `json:"saveError"`
}

// FailedTurn is a turn the analysis failed on: the turn (an index of the
// game's turns), the player on turn there as the record names them, and
// why (TurnFailure.Reason). The app numbers it as its scorecard does.
type FailedTurn struct {
	Turn   int    `json:"turn"`
	Player string `json:"player"`
	Why    string `json:"why"`
}

// GameReport is a game's analysis: each player's summary, each turn
// analyzed, the turns it failed on, and when and by which Macondo it was
// made. Woogles says it is Woogles' analysis of the game, made by the
// volunteer By ("" if Woogles doesn't say).
type GameReport struct {
	Players  []PlayerReport `json:"players"`
	Turns    []TurnReport   `json:"turns"`
	Failed   []FailedTurn   `json:"failed"`
	Analyzer string         `json:"analyzer"`
	When     int64          `json:"when"`
	Woogles  bool           `json:"woogles"`
	By       string         `json:"by"`
	// ReadBudget is the mini-sims each sim read the opponent's leave with
	// (0: no reads, their racks at random).
	ReadBudget int `json:"readBudget"`
}

// PlayerReport is a player's game: their turns analyzed, the best moves
// among them, their mistakes by size and the mistake index they make (0.2
// a small one, 0.5 a medium, 1 a large), the rating it suggests, the
// average win % a move cost, and the bingos they had and missed.
type PlayerReport struct {
	Name            string  `json:"name"`
	Turns           int     `json:"turns"`
	Optimal         int     `json:"optimal"`
	Small           int     `json:"small"`
	Medium          int     `json:"medium"`
	Large           int     `json:"large"`
	MistakeIndex    float64 `json:"mistakeIndex"`
	Rating          float64 `json:"rating"`
	AvgWinLoss      float64 `json:"avgWinLoss"`
	AvailableBingos int     `json:"availableBingos"`
	MissedBingos    int     `json:"missedBingos"`
}

// TurnReport is a turn analyzed: the turn (an event index), the player
// (0 or 1) and their name and rack, the phase and the tiles in the bag;
// the move made and the best (with their tiles, to show on the board);
// what the move cost and the mistake's size; what else is to say of it;
// the player's chances (win %, from their side) after the move made and
// after the best (-1 if not known); the best plays the search compared
// (a sim's or a pre-endgame's), or the endgame's line.
type TurnReport struct {
	Turn            int     `json:"turn"`
	Player          int     `json:"player"`
	Name            string  `json:"name"`
	Rack            string  `json:"rack"`
	Phase           string  `json:"phase"`
	Bag             int     `json:"bag"`
	Played          GenMove `json:"played"`
	Best            GenMove `json:"best"`
	Optimal         bool    `json:"optimal"`
	WinLoss         float64 `json:"winLoss"`
	SpreadLoss      int     `json:"spreadLoss"`
	Mistake         string  `json:"mistake"`
	Phony           bool    `json:"phony"`
	PhonyChallenged bool    `json:"phonyChallenged"`
	MissedChallenge bool    `json:"missedChallenge"`
	MissedBingo     bool    `json:"missedBingo"`
	BlownEndgame    bool    `json:"blownEndgame"`
	KnownOppRack    string  `json:"knownOppRack"`
	// A sim's read, in an analysis that reads: Read if their racks were
	// dealt from it, its leaves and bits; NoRead why there was none.
	Read       bool         `json:"read"`
	ReadLeaves int          `json:"readLeaves"`
	ReadBits   float64      `json:"readBits"`
	NoRead     string       `json:"noRead"`
	Win        float64      `json:"win"`
	BestWin    float64      `json:"bestWin"`
	Plays      []ReportPlay `json:"plays"`
	// Line: an endgame's best line, as the endgame panel shows one (its
	// spread what it makes for the player on turn, from here to the end).
	Line *EndgameLine `json:"line"`
	// Peg: how a pre-endgame's search went (nil for other turns, and for
	// one analyzed before analyses kept it).
	Peg *ReportPeg `json:"peg"`
}

// ReportPeg is how a pre-endgame's search went: the depth of its endgames
// it finished, of Plies asked for; Status done, or movetime if its time ran
// out first (then Depth is the last depth it finished); the endgames it
// solved, its time (ms), the orderings of the bag each play is valued
// over, and its model (pessimistic or practical).
type ReportPeg struct {
	Depth     int    `json:"depth"`
	Plies     int    `json:"plies"`
	Status    string `json:"status"`
	Endgames  int64  `json:"endgames"`
	Ms        int64  `json:"ms"`
	Orderings int    `json:"orderings"`
	Model     string `json:"model"`
}

// ReportPlay is a play the turn's search compared: its win % (± its
// standard error, for a sim), a sim's equity and rollouts, a pre-endgame's
// average spread, and whether it's the move made, or was ignored (not
// told apart from the rest).
type ReportPlay struct {
	Move   GenMove `json:"move"`
	Win    float64 `json:"win"`
	WinSE  float64 `json:"winSE"`
	Equity float64 `json:"equity"`
	Iters  int     `json:"iters"`
	// Spread is a pre-endgame play's average final spread, if HasSpread:
	// worked out only for plays tied for first that empty the bag.
	Spread    float64 `json:"spread"`
	HasSpread bool    `json:"hasSpread"`
	Played    bool    `json:"played"`
	Ignored   bool    `json:"ignored"`
	// Plies: a sim's play, what its rollouts scored at each ply after it,
	// the opponent's reply first, and how often with a bingo.
	Plies []SimPly `json:"plies"`
	// As a sim's SimPlay: the rollouts whose bag emptied and whose
	// endgame was solved, and their win %; the time the rollouts took
	// (ms, over threads); and Exact, a play that empties the bag scored
	// by solving every endgame it can lead to, with how many, how many
	// lost and tied, and the chance (%) the deal leads to a loss or a tie.
	Endgames      int     `json:"endgames"`
	EndgameWin    float64 `json:"endgameWin"`
	RolloutMs     float64 `json:"rolloutMs"`
	Exact         bool    `json:"exact"`
	ExactEndgames int     `json:"exactEndgames"`
	ExactLost     int     `json:"exactLost"`
	ExactTied     int     `json:"exactTied"`
	ExactLostPct  float64 `json:"exactLostPct"`
	ExactTiedPct  float64 `json:"exactTiedPct"`
	// A pre-endgame's play: the orderings of the bag it won, drew and lost
	// (sums of chances, with the practical model), each ordering's result
	// as the pre-endgame panel shows them, and how it does by each tile it
	// draws.
	Wins     float64      `json:"wins"`
	Draws    float64      `json:"draws"`
	Losses   float64      `json:"losses"`
	Outcomes []PegOutcome `json:"outcomes"`
	Tiles    []PegTile    `json:"tiles"`
}

// gameAnalysis is the game's analysis under way, or the last.
type gameAnalysis struct {
	mu     sync.Mutex
	u      AnalysisUpdate
	w      *watcher
	cancel context.CancelFunc
	done   chan struct{}
	dirty  bool
}

// AnalyzeGame analyzes the line shown of the game: its searches stop
// first, and the app's wait until it's done.
func (s *GameService) AnalyzeGame(st AnalysisSettings) (*AnalysisUpdate, error) {
	s.mu.Lock()
	sess, source, loaded, o := s.game, s.source, s.loaded, s.owner
	s.mu.Unlock()
	if sess == nil {
		return nil, errors.New("no game loaded")
	}
	if err := mayLook(o, sess, gameLook{kind: lookAnalysis, turns: -1}, nil); err != nil {
		return nil, err
	}
	h := proto.Clone(sess.History()).(*pb.GameHistory)
	if len(h.Events) == 0 {
		return nil, errors.New("the game has no moves to analyze")
	}
	if err := gameanalysis.ValidateHistory(h, sess.Rules().LetterDistribution().TileMapping()); err != nil {
		return nil, fmt.Errorf("the game's record is corrupt: %w", err)
	}
	ac, err := s.analysisConfig(st)
	if err != nil {
		return nil, err
	}
	switch st.Player {
	case "":
	case "0", "1":
		ac.OnlyPlayer = int(st.Player[0] - '0')
	default:
		return nil, fmt.Errorf("no player %q to analyze", st.Player)
	}
	// The watcher's own copy of the game: the one shown may be edited
	// meanwhile.
	shown, err := session.FromHistory(s.cfg, proto.Clone(h).(*pb.GameHistory))
	if err != nil {
		return nil, err
	}
	line := sess.Line().ID
	name := ""
	if line == 0 && loaded != "" && eventsKey(h) == loaded {
		name = gamesource.Name(source)
	}

	s.stopSearches()
	s.StopAnalysis()
	if err := s.engine.hold(errAnalyzing); err != nil {
		return nil, err
	}
	s.usedEngine()
	ctx, cancel := context.WithCancel(context.Background())
	ga := &gameAnalysis{cancel: cancel, done: make(chan struct{}), w: newWatcher(shown), dirty: true}
	s.mu.Lock()
	s.analysisID++
	ga.u = AnalysisUpdate{ID: s.analysisID, Line: line, Running: true, Started: time.Now().UnixMilli()}
	s.analysis = ga
	s.mu.Unlock()

	a := gameanalysis.New(s.cfg, ac, GitVersion)
	a.SetRestart(s.engine.restart)
	a.SetWatch(gameanalysis.Watch{
		Turn: func(done, total, turn int) {
			ga.mu.Lock()
			ga.w.turn(done, total, turn)
			ga.dirty = true
			ga.mu.Unlock()
		},
		Search: func(_, line string) {
			ga.mu.Lock()
			ga.w.search(line)
			ga.dirty = true
			ga.mu.Unlock()
		},
		Line: func(l string) {
			// A sim's report goes out once it's whole.
			ga.mu.Lock()
			var u AnalysisUpdate
			ok := ga.w.read(l)
			if ok {
				ga.dirty = true
				u, ok = ga.news()
			}
			ga.mu.Unlock()
			if ok {
				s.emitAnalysis(u)
			}
		},
		Analyzed: func(t *gameanalysis.TurnAnalysis) {
			ga.mu.Lock()
			ga.w.analyzed(t)
			ga.dirty = true
			ga.mu.Unlock()
		},
	})
	// The updates go out at most every 300 ms, the sim's report once it
	// has stopped coming in.
	go func() {
		tick := time.NewTicker(300 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-ga.done:
				return
			case <-tick.C:
				ga.mu.Lock()
				if ga.w.stale() && ga.w.flush() {
					ga.dirty = true
				}
				u, ok := ga.news()
				ga.mu.Unlock()
				if ok {
					s.emitAnalysis(u)
				}
			}
		}
	}()
	go func() {
		eng, err := s.engine.getHeld()
		var result *gameanalysis.GameAnalysisResult
		if err == nil {
			a.SetEngine(eng)
			result, err = a.AnalyzeGame(ctx, h)
		}
		s.engine.release()
		ga.mu.Lock()
		ga.u.Running = false
		ga.u.Ms = time.Now().UnixMilli() - ga.u.Started
		ga.w.flush()
		switch {
		case ctx.Err() != nil:
			ga.u.Stopped = true
		case err != nil:
			ga.u.Error = err.Error()
		default:
			p := result.ToProto()
			ga.u.Report = report(p, shown, result.Failed, time.Now())
			if name != "" {
				if err := s.saveAnalysis(name, h, p); err != nil {
					ga.u.SaveError = err.Error()
				} else {
					ga.u.Saved = name
				}
			}
		}
		u := ga.update()
		ga.mu.Unlock()
		close(ga.done)
		s.emitAnalysis(u)
	}()
	ga.mu.Lock()
	u := ga.update()
	ga.mu.Unlock()
	return &u, nil
}

// StopAnalysis stops the game's analysis running, if any, and waits for
// it to end.
func (s *GameService) StopAnalysis() {
	s.mu.Lock()
	ga := s.analysis
	s.mu.Unlock()
	if ga == nil {
		return
	}
	ga.cancel()
	<-ga.done
}

// AnalysisState is the game's last analysis, nil if there was none.
func (s *GameService) AnalysisState() *AnalysisUpdate {
	s.mu.Lock()
	ga := s.analysis
	s.mu.Unlock()
	if ga == nil {
		return nil
	}
	ga.mu.Lock()
	defer ga.mu.Unlock()
	u := ga.update()
	return &u
}

// SavedAnalysis is the analysis kept in the store of the game loaded, nil
// if there's none (or the game was edited since it was loaded, or a
// variation is shown). A Woogles game with none in the store has the one
// Woogles keeps, if it has one (wooglesAnalysis).
func (s *GameService) SavedAnalysis() (*AnalysisUpdate, error) {
	s.mu.Lock()
	sess, source, loaded := s.game, s.source, s.loaded
	s.mu.Unlock()
	if sess == nil || sess.Line().ID != 0 || loaded == "" || eventsKey(sess.History()) != loaded {
		return nil, nil
	}
	name := gamesource.Name(source)
	if name == "" {
		return nil, nil
	}
	store, err := s.analysisStore()
	if err != nil {
		return nil, err
	}
	defer store.Close()
	sa, err := store.Get(name)
	if errors.Is(err, sql.ErrNoRows) {
		return s.wooglesAnalysis(name, sess), nil
	}
	if err != nil {
		return nil, err
	}
	p := &pb.GameAnalysisResult{}
	if err := gameanalysis.ReadJSON.Unmarshal(sa.ResultJSON, p); err != nil {
		return nil, fmt.Errorf("the saved analysis of %s: %w", name, err)
	}
	shown, err := session.FromHistory(s.cfg, proto.Clone(sess.History()).(*pb.GameHistory))
	if err != nil {
		return nil, err
	}
	return &AnalysisUpdate{Report: report(p, shown, nil, sa.UpdatedAt), Saved: name}, nil
}

// wooglesAnalysis is Woogles' analysis of the Woogles game named name
// (woog:<id>), loaded as sess, as a report: nil if it isn't a Woogles
// game, or Woogles has none, as most games have none, or can't be asked.
// It isn't kept in the store: the Library has the analyses made here.
func (s *GameService) wooglesAnalysis(name string, sess *session.Session) (u *AnalysisUpdate) {
	id, ok := strings.CutPrefix(name, "woog:")
	if !ok || id == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	a, err := gamesource.FetchWooglesAnalysis(ctx, id)
	if err != nil {
		log.Info().Err(err).Str("game", id).Msg("no woogles analysis")
		return nil
	}
	if a == nil {
		return nil
	}
	shown, err := session.FromHistory(s.cfg, proto.Clone(sess.History()).(*pb.GameHistory))
	if err != nil {
		return nil
	}
	// Made from another record of the game than the one loaded, it might
	// not fit it: no report then, rather than a broken one.
	defer func() {
		if r := recover(); r != nil {
			log.Warn().Interface("panic", r).Str("game", id).Msg("woogles analysis doesn't fit the game")
			u = nil
		}
	}()
	r := report(a.Result, shown, nil, a.When)
	if a.When.IsZero() {
		r.When = 0
	}
	r.Woogles, r.By = true, a.By
	return &AnalysisUpdate{Report: r}
}

// analysisStore opens the analysis store: analysis.db in the data folder
// (storeDir, in tests).
func (s *GameService) analysisStore() (*gameanalysis.AnalysisStore, error) {
	dir := s.storeDir
	if dir == "" {
		dir = s.cfg.GetString(config.ConfigDataPath)
	}
	return gameanalysis.OpenStore(dir)
}

// saveAnalysis keeps a game's analysis in the store under name, as the
// shell's `analyze` does.
func (s *GameService) saveAnalysis(name string, h *pb.GameHistory, p *pb.GameAnalysisResult) error {
	b, err := protojson.Marshal(p)
	if err != nil {
		return err
	}
	store, err := s.analysisStore()
	if err != nil {
		return err
	}
	defer store.Close()
	players := fmt.Sprintf("%s vs %s", h.Players[0].Nickname, h.Players[1].Nickname)
	if err := store.Save(name, "", players, h.Lexicon, int(p.AnalysisVersion), p.AnalyzerVersion, b); err != nil {
		return err
	}
	return store.KeepGame(name, h)
}

// eventsKey names a record's moves: the same for the same moves.
func eventsKey(h *pb.GameHistory) string {
	sum := sha256.New()
	opts := proto.MarshalOptions{Deterministic: true}
	for _, e := range h.Events {
		b, _ := opts.Marshal(e)
		fmt.Fprintf(sum, "%d:", len(b))
		sum.Write(b)
	}
	return fmt.Sprintf("%x", sum.Sum(nil))
}

func (s *GameService) emitAnalysis(u AnalysisUpdate) {
	if s.onAnalysis != nil {
		s.onAnalysis(u)
		return
	}
	hostEmit("analysis", u)
}

// news is the update to send, if there is news; ga.mu is held.
func (ga *gameAnalysis) news() (AnalysisUpdate, bool) {
	if !ga.dirty {
		return AnalysisUpdate{}, false
	}
	ga.dirty = false
	return ga.update(), true
}

// update is a copy of how the analysis stands; ga.mu is held.
func (ga *gameAnalysis) update() AnalysisUpdate {
	u := ga.u
	u.Progress = ga.w.progress()
	return u
}

// report is an analysis's report, its moves read on the game analyzed and
// its missed bingos counted as they are now.
func report(p *pb.GameAnalysisResult, sess *session.Session, failed []*gameanalysis.TurnFailure, when time.Time) *GameReport {
	gameanalysis.SettleBingos(p)
	r := &GameReport{Analyzer: p.AnalyzerVersion, When: when.UnixMilli(), ReadBudget: int(p.ReadBudget)}
	for _, ps := range p.PlayerSummaries {
		r.Players = append(r.Players, PlayerReport{
			Name:            ps.PlayerName,
			Turns:           int(ps.TurnsPlayed),
			Optimal:         int(ps.OptimalMoves),
			Small:           int(ps.SmallMistakes),
			Medium:          int(ps.MediumMistakes),
			Large:           int(ps.LargeMistakes),
			MistakeIndex:    ps.MistakeIndex,
			Rating:          ps.EstimatedElo,
			AvgWinLoss:      ps.AvgWinProbLoss * 100,
			AvailableBingos: int(ps.AvailableBingos),
			MissedBingos:    int(ps.MissedBingos),
		})
	}
	for _, t := range p.Turns {
		r.Turns = append(r.Turns, turnReport(t, sess))
	}
	for _, f := range failed {
		r.Failed = append(r.Failed, FailedTurn{Turn: f.Turn, Player: f.Player, Why: f.Reason()})
	}
	return r
}

var phaseNames = map[pb.GamePhase]string{
	pb.GamePhase_PHASE_EARLY_MID:        "sim",
	pb.GamePhase_PHASE_EARLY_PREENDGAME: "early pre-endgame",
	pb.GamePhase_PHASE_PREENDGAME:       "pre-endgame",
	pb.GamePhase_PHASE_ENDGAME:          "endgame",
}

var mistakeNames = map[pb.MistakeSize]string{
	pb.MistakeSize_SMALL:  "Small",
	pb.MistakeSize_MEDIUM: "Medium",
	pb.MistakeSize_LARGE:  "Large",
}

// turnReport is a turn's report; its moves are read on the game at the
// turn, where they can be.
func turnReport(t *pb.TurnAnalysis, sess *session.Session) TurnReport {
	tr := TurnReport{
		Turn:            int(t.TurnNumber) - 1,
		Player:          int(t.PlayerIndex),
		Name:            t.PlayerName,
		Rack:            t.Rack,
		Phase:           phaseNames[t.Phase],
		Bag:             int(t.TilesInBag),
		Optimal:         t.WasOptimal,
		WinLoss:         t.WinProbLoss * 100,
		SpreadLoss:      int(t.SpreadLoss),
		Mistake:         mistakeNames[t.MistakeSize],
		Phony:           t.IsPhony,
		PhonyChallenged: t.PhonyChallenged,
		MissedChallenge: t.MissedChallenge,
		MissedBingo:     t.MissedBingo,
		BlownEndgame:    t.BlownEndgame,
		KnownOppRack:    t.KnownOppRack,
		Read:            t.SimRead,
		ReadLeaves:      int(t.ReadLeaves),
		ReadBits:        t.ReadBits,
		Win:             -1,
		BestWin:         -1,
	}
	if t.ReadSkipped != "" {
		tr.NoRead = noRead(t.ReadSkipped)
	}
	var g *game.Game
	if sess != nil {
		g, _ = sess.At(tr.Turn)
	}
	read := func(desc string, score int32) GenMove {
		if g != nil {
			if m := moveOf(g, desc); m != nil {
				return genMove(m, g.Board(), g.Rules().LetterDistribution())
			}
		}
		return GenMove{Move: desc, Score: int(score)}
	}
	tr.Played = read(t.PlayedMove, t.PlayedScore)
	tr.Best = read(t.OptimalMove, t.OptimalScore)
	for i, sp := range t.TopSimPlays {
		plies := make([]SimPly, len(sp.PlyStats))
		for j, ps := range sp.PlyStats {
			plies[j] = SimPly{Score: ps.ScoreMean, Stdev: ps.ScoreStdev, Bingo: ps.BingoPct * 100, Iters: int(ps.Rollouts)}
		}
		tr.Plays = append(tr.Plays, ReportPlay{Move: read(sp.MoveDescription, sp.Score), Win: sp.WinProb * 100, WinSE: sp.WinProbStderr * 100,
			Equity: sp.Equity, Iters: int(sp.Iterations), Played: sp.IsPlayedMove, Ignored: sp.IsIgnored, Plies: plies,
			Endgames: int(sp.EndgameRollouts), EndgameWin: sp.EndgameWinProb * 100, RolloutMs: sp.RolloutMs,
			Exact: sp.Exact, ExactEndgames: int(sp.ExactEndgames), ExactLost: int(sp.ExactLost), ExactTied: int(sp.ExactTied),
			ExactLostPct: sp.ExactLossProb * 100, ExactTiedPct: sp.ExactTieProb * 100})
		if i == 0 {
			tr.BestWin = sp.WinProb * 100
		}
		if sp.IsPlayedMove {
			tr.Win = sp.WinProb * 100
		}
	}
	for i, pp := range t.TopPegPlays {
		tr.Plays = append(tr.Plays, reportPegPlay(pp, read(pp.MoveDescription, pp.Score), g))
		if i == 0 {
			tr.BestWin = pp.WinProb * 100
		}
		if pp.IsPlayedMove {
			tr.Win = pp.WinProb * 100
		}
	}
	if t.PegStatus != "" {
		tr.Peg = &ReportPeg{Depth: int(t.PegDepth), Plies: int(t.PegPlies), Status: t.PegStatus, Endgames: t.PegEndgames,
			Ms: t.PegMs, Orderings: int(t.PegOrderings), Model: t.PegModel}
	}
	if pv := t.PrincipalVariation; pv != nil {
		tr.Line = reportLine(g, pv)
		// An endgame's chances are its outcome: the spread now and what
		// the rest of the game adds to it, with the best and the move made.
		if g != nil {
			now := g.PointsFor(tr.Player) - g.PointsFor(1-tr.Player)
			tr.BestWin = outcome(now + int(pv.FinalSpread))
			tr.Win = outcome(now + int(pv.FinalSpread) - tr.SpreadLoss)
		}
	}
	if tr.Optimal && tr.Win < 0 {
		tr.Win = tr.BestWin
	}
	return tr
}

// reportPegPlay is a pre-endgame's play, its move m read on g, the game
// at the turn (nil if there is none): its orderings' results as the
// pre-endgame panel shows them. An analysis saved before analyses kept
// a play's record and an outcome's chances has the record added up from
// its outcomes, and a sure outcome's chances from its result.
func reportPegPlay(pp *pb.PEGPlayInfo, m GenMove, g *game.Game) ReportPlay {
	rp := ReportPlay{Move: m, Win: pp.WinProb * 100, Spread: pp.AvgSpread, HasSpread: pp.HasSpread, Played: pp.IsPlayedMove, Ignored: pp.IsIgnored,
		Wins: pp.Wins, Draws: pp.Draws, Losses: pp.Losses}
	var wins, draws, losses float64
	for _, o := range pp.Outcomes {
		r := siuengine.PegOutcome{Bag: o.Tiles, Count: int(o.Count), Win: o.Win, Draw: o.Draw, Loss: o.Loss}
		switch o.Outcome {
		case pb.PEGOutcomeType_PEG_OUTCOME_WIN:
			r.Outcome, r.Win, r.Draw, r.Loss = "win", 1, 0, 0
		case pb.PEGOutcomeType_PEG_OUTCOME_DRAW:
			r.Outcome, r.Win, r.Draw, r.Loss = "draw", 0, 1, 0
		case pb.PEGOutcomeType_PEG_OUTCOME_LOSS:
			r.Outcome, r.Win, r.Draw, r.Loss = "loss", 0, 0, 1
		default:
			r.Outcome = "mixed"
		}
		wins += r.Win * float64(r.Count)
		draws += r.Draw * float64(r.Count)
		losses += r.Loss * float64(r.Count)
		rp.Outcomes = addPegOutcome(rp.Outcomes, pegOutcome(m, o.Tiles, r, g))
	}
	if rp.Wins+rp.Draws+rp.Losses == 0 {
		rp.Wins, rp.Draws, rp.Losses = wins, draws, losses
	}
	rp.Tiles = pegTiles(rp.Outcomes)
	return rp
}

// reportLine is an endgame analysis's line as the endgame panel shows
// one: each move read on the board as it stands then, played out on a
// copy of g, the game at the turn (the bag empty, so both racks are
// known). Past a move that can't be read there (no game, or one it
// doesn't fit), the moves are as the analysis wrote them, with no tiles
// to show.
func reportLine(g *game.Game, pv *pb.EndgameVariation) *EndgameLine {
	l := &EndgameLine{Spread: int(pv.FinalSpread)}
	var c *game.Game
	if g != nil {
		c = g.Copy()
	}
	for i, m := range pv.Moves {
		step := EndgameStep{Move: GenMove{Move: m.MoveDescription, Score: int(m.Score)}, Player: i % 2, Searched: !m.IsEstimated}
		if c != nil {
			if mv := moveOf(c, m.MoveDescription); mv != nil {
				step.Move = genMove(mv, c.Board(), c.Rules().LetterDistribution())
				if err := c.PlayMove(mv, false, 0); err != nil {
					c = nil
				}
			} else {
				c = nil
			}
		}
		l.Steps = append(l.Steps, step)
	}
	return l
}

// outcome is a final spread's win %: 100 a win, 50 a tie, 0 a loss.
func outcome(spread int) float64 {
	switch {
	case spread > 0:
		return 100
	case spread == 0:
		return 50
	}
	return 0
}

// moveOf is a move as the analysis writes it ("8D WINDY", "E3 JAVE..N",
// "(exch ABC)", "(Pass)"), of the player on turn in g; nil if it isn't
// one of theirs.
func moveOf(g *game.Game, desc string) *move.Move {
	desc = strings.TrimSpace(desc)
	var kind, coords, word, tiles string
	switch {
	case desc == "(Pass)":
		kind = "pass"
	case strings.HasPrefix(desc, "(exch ") && strings.HasSuffix(desc, ")"):
		kind, tiles = "exchange", strings.TrimSuffix(strings.TrimPrefix(desc, "(exch "), ")")
	default:
		f := strings.Fields(desc)
		if len(f) != 2 {
			return nil
		}
		kind, coords, word = "play", f[0], f[1]
		var ok bool
		if word, ok = dotPlaythrough(word, g.Alphabet()); !ok {
			return nil
		}
	}
	mv, err := makeMove(g, kind, coords, word, tiles)
	if err != nil {
		log.Debug().Err(err).Str("move", desc).Msg("can't read the analysis's move")
		return nil
	}
	return mv
}

// dotPlaythrough writes a play's word as a move is made from: the letters
// in parentheses, those on the board it plays through, as a dot each.
// (CAR)AT is ...AT. Analyses write their moves with the letters; older
// ones wrote the dots, which come back as they are.
func dotPlaythrough(word string, alph *tilemapping.TileMapping) (string, bool) {
	var b strings.Builder
	for {
		open := strings.IndexByte(word, '(')
		if open < 0 {
			b.WriteString(word)
			break
		}
		closing := strings.IndexByte(word[open:], ')')
		if closing < 0 {
			return "", false
		}
		mls, err := tilemapping.ToMachineLetters(word[open+1:open+closing], alph)
		if err != nil {
			return "", false
		}
		b.WriteString(word[:open])
		b.WriteString(strings.Repeat(".", len(mls)))
		word = word[open+closing+1:]
	}
	return b.String(), true
}
