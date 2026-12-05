package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rs/zerolog/log"
	"github.com/wailsapp/wails/v3/pkg/application"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/volunteer"
	"github.com/domino14/macondo/worker"
)

// Volunteering: the app analyzes Woogles' games (the volunteer package),
// showing each game on the board as its analysis reaches each turn, with
// the turn's sim beside it. The engine is the analysis's meanwhile, and
// the app is told how it stands by "volunteer" events. Each game analyzed
// is noted in the volunteer's history, a file beside the settings.

func init() {
	application.RegisterEvent[VolunteerUpdate]("volunteer")
}

// VolunteerSettings are how the app volunteers: on how many threads (0:
// every core).
type VolunteerSettings struct {
	Threads int `yaml:"threads" json:"threads"`
}

// VolunteerSetup is what the volunteer page needs to know: whether a
// Woogles API key is set and where to get one, the cores, the speed test's
// last result and the speed recommended, and whether Woogles takes this
// build's analyses (it wants a release's version).
type VolunteerSetup struct {
	HasKey      bool         `json:"hasKey"`
	KeyURL      string       `json:"keyURL"`
	Cores       int          `json:"cores"`
	Recommended int          `json:"recommended"`
	Speed       *SpeedResult `json:"speed"`
	Version     string       `json:"version"`
	Released    bool         `json:"released"`
}

// SpeedResult is a speed test's: moves a second on the threads it ran on,
// and whether that is as fast as volunteering wants.
type SpeedResult struct {
	NPS         float64 `json:"nps"`
	Threads     int     `json:"threads"`
	Recommended int     `json:"recommended"`
	Fast        bool    `json:"fast"`
}

// VolunteerUpdate is how volunteering stands: whether it's on, and
// stopping after the game under way; waiting for a game (and when it asks
// again), with the error the last ask met; the games analyzed since it
// started; and the game under way.
type VolunteerUpdate struct {
	Running  bool   `json:"running"`
	Stopping bool   `json:"stopping"`
	State    string `json:"state"` // starting, waiting, fetching, analyzing, stopped
	Error    string `json:"error"`
	NextAsk  int64  `json:"nextAsk"` // Unix ms
	Started  int64  `json:"started"` // Unix ms
	Analyzed int    `json:"analyzed"`
	// Last is what came of the last game: submitted, reported or handed
	// back, with its error.
	Last      string        `json:"last"`
	LastError string        `json:"lastError"`
	Job       *VolunteerJob `json:"job"`
}

// VolunteerJob is the game being analyzed: its Woogles ID and the page of
// its analysis there, when it was claimed, the game itself (sent once,
// when fetched; VolunteerState always has it), the turn under way (an
// event index; -1 before the first), the turns analyzed so far of the
// turns to analyze, the search under way (sim, peg or endgame) and when it
// started, a sim's leading plays, and the turns analyzed.
type VolunteerJob struct {
	GameID      string          `json:"gameID"`
	URL         string          `json:"url"`
	Claimed     int64           `json:"claimed"`
	Game        *GameView       `json:"game"`
	Turn        int             `json:"turn"`
	Done        int             `json:"done"`
	Total       int             `json:"total"`
	Search      string          `json:"search"`
	SearchStart int64           `json:"searchStart"`
	Plays       []VolunteerPlay `json:"plays"`
	Turns       []AnalyzedTurn  `json:"turns"`
}

// VolunteerPlay is a play of the sim under way: as the sim last reported
// it, and whether it is the move made there.
type VolunteerPlay struct {
	Move   GenMove `json:"move"`
	Win    float64 `json:"win"`
	Equity float64 `json:"equity"`
	Iters  int     `json:"iters"`
	Played bool    `json:"played"`
}

// AnalyzedTurn is a turn's analysis: the turn (an event index), who
// played, the best play found, what the move made cost (in win % or, in
// an endgame or between plays as likely to win, points), and how big a
// mistake that is (Small, Medium or Large; "" for none).
type AnalyzedTurn struct {
	Turn       int     `json:"turn"`
	Player     string  `json:"player"`
	Best       string  `json:"best"`
	WinLoss    float64 `json:"winLoss"`
	SpreadLoss int     `json:"spreadLoss"`
	Mistake    string  `json:"mistake"`
	Optimal    bool    `json:"optimal"`
	Phase      string  `json:"phase"`
}

// maxVolunteerPlays: the sim's plays sent, best first.
const maxVolunteerPlays = 12

// volunteering is the volunteering under way, or the last.
type volunteering struct {
	mu     sync.Mutex
	u      VolunteerUpdate
	cancel context.CancelFunc
	done   chan struct{}
	stop   atomic.Bool
	// The game under way: its session, the turn's position and the move
	// made there (in the engine's notation), the plays the sim has named,
	// the sim's report being read, and whether the update has news to send
	// (gameNew: the game itself).
	sess     *session.Session
	g        *game.Game
	played   string
	moves    map[string]GenMove
	batch    []VolunteerPlay
	lastLine time.Time
	dirty    bool
	gameNew  bool
}

// VolunteerSetup is what the volunteer page shows before volunteering.
func (s *GameService) VolunteerSetup() VolunteerSetup {
	s.mu.Lock()
	speed := s.speed
	s.mu.Unlock()
	return VolunteerSetup{
		HasKey:      s.cfg.GetString(config.ConfigWooglesApiKey) != "",
		KeyURL:      strings.TrimSuffix(s.cfg.GetString(config.ConfigWooglesURL), "/") + "/settings/api",
		Cores:       runtime.NumCPU(),
		Recommended: volunteer.RecommendedNPS,
		Speed:       speed,
		Version:     GitVersion,
		Released:    GitVersion != "dev" && GitVersion != "",
	}
}

// SetWooglesKey keeps the volunteer's Woogles API key in config.yaml, as
// `setconfig woogles-api-key` does.
func (s *GameService) SetWooglesKey(key string) error {
	s.cfg.Persist(config.ConfigWooglesApiKey, strings.TrimSpace(key))
	return s.cfg.Write()
}

// SpeedTest sims for five seconds on threads (0: every core) to see how
// fast the computer is; any search running stops first.
func (s *GameService) SpeedTest(threads int) (*SpeedResult, error) {
	if threads <= 0 {
		threads = runtime.NumCPU()
	}
	s.stopSearches()
	s.usedEngine()
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	nps, err := volunteer.SpeedTest(context.Background(), e, threads)
	if err != nil {
		return nil, err
	}
	r := &SpeedResult{NPS: nps, Threads: threads, Recommended: volunteer.RecommendedNPS, Fast: nps >= volunteer.RecommendedNPS}
	s.mu.Lock()
	s.speed = r
	s.mu.Unlock()
	return r, nil
}

// stopSearches stops the app's searches running, if any.
func (s *GameService) stopSearches() {
	s.StopSim()
	s.StopEndgame()
	s.StopInfer()
	s.StopPeg()
	s.StopExplain()
}

// StartVolunteer starts analyzing Woogles' games on threads (0: every
// core): the app's searches stop, and wait until volunteering does.
func (s *GameService) StartVolunteer(threads int) (*VolunteerUpdate, error) {
	key := s.cfg.GetString(config.ConfigWooglesApiKey)
	if key == "" {
		return nil, errors.New("set your Woogles API key first")
	}
	if u := s.VolunteerState(); u != nil && u.Running {
		return nil, errors.New("volunteering already")
	}
	s.stopSearches()
	if err := s.engine.hold(); err != nil {
		return nil, err
	}
	s.usedEngine()
	ctx, cancel := context.WithCancel(context.Background())
	vg := &volunteering{cancel: cancel, done: make(chan struct{}), dirty: true}
	vg.u = VolunteerUpdate{Running: true, State: "starting", Started: time.Now().UnixMilli()}
	s.mu.Lock()
	s.volunteer = vg
	s.mu.Unlock()
	base := strings.TrimSuffix(s.cfg.GetString(config.ConfigWooglesURL), "/")
	v := &volunteer.Volunteer{
		Config:  s.cfg,
		Client:  worker.NewWooglesClient(base, key, s.cfg, GitVersion),
		Version: GitVersion,
		Threads: threads,
		Engine:  s.engine.getHeld,
		Restart: s.engine.restart,
		Events:  s.volunteerEvents(vg, base),
	}
	// The updates go out at most every 300 ms, the sim's report once it
	// has stopped coming in.
	go func() {
		tick := time.NewTicker(300 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-vg.done:
				return
			case <-tick.C:
				vg.mu.Lock()
				if len(vg.batch) > 0 && time.Since(vg.lastLine) > 150*time.Millisecond {
					vg.flush()
				}
				u, ok := vg.news()
				vg.mu.Unlock()
				if ok {
					s.emitVolunteer(u)
				}
			}
		}
	}()
	go func() {
		v.Run(ctx, vg.stop.Load)
		s.engine.release()
		vg.mu.Lock()
		vg.u.Running, vg.u.Stopping, vg.u.State, vg.u.Job = false, false, "stopped", nil
		u := vg.update(false)
		vg.mu.Unlock()
		close(vg.done)
		s.emitVolunteer(u)
	}()
	vg.mu.Lock()
	u := vg.update(false)
	vg.mu.Unlock()
	return &u, nil
}

// volunteerEvents follow the volunteering into vg's update.
func (s *GameService) volunteerEvents(vg *volunteering, base string) volunteer.Events {
	lock := func(f func()) {
		vg.mu.Lock()
		f()
		vg.dirty = true
		vg.mu.Unlock()
	}
	return volunteer.Events{
		Idle: func(err error, next time.Time) {
			lock(func() {
				vg.u.State, vg.u.NextAsk, vg.u.Error = "waiting", next.UnixMilli(), ""
				if err != nil {
					vg.u.Error = err.Error()
				}
			})
		},
		Claimed: func(job *worker.Job) {
			lock(func() {
				vg.u.State, vg.u.Error = "fetching", ""
				vg.u.Job = &VolunteerJob{GameID: job.GameID, URL: analysisURL(base, job.GameID), Claimed: time.Now().UnixMilli(), Turn: -1}
				vg.sess, vg.g, vg.played, vg.moves, vg.batch = nil, nil, "", nil, nil
			})
		},
		Game: func(job *worker.Job, h *pb.GameHistory) {
			// The game as the app shows any, from its own copy of the
			// record.
			sess, err := session.FromHistory(s.cfg, proto.Clone(h).(*pb.GameHistory))
			var view *GameView
			if err == nil {
				view, err = viewOf(sess, "woog:"+job.GameID)
			}
			if err != nil {
				log.Warn().Err(err).Str("game-id", job.GameID).Msg("can't show the game being analyzed")
			}
			lock(func() {
				vg.u.State = "analyzing"
				vg.sess = sess
				if vg.u.Job != nil && view != nil {
					vg.u.Job.Game = view
					vg.gameNew = true
				}
			})
		},
		Watch: gameanalysis.Watch{
			Turn: func(done, total, turn int) {
				lock(func() { vg.turn(done, total, turn) })
			},
			Search: func(_, line string) {
				lock(func() {
					if j := vg.u.Job; j != nil {
						j.Search, j.SearchStart, j.Plays = "", time.Now().UnixMilli(), nil
						if f := strings.Fields(line); len(f) > 1 {
							j.Search = f[1]
						}
					}
					vg.batch = nil
				})
			},
			Line: func(l string) {
				// A sim's report goes out once it's whole.
				vg.mu.Lock()
				var u VolunteerUpdate
				ok := vg.read(l)
				if ok {
					u, ok = vg.news()
				}
				vg.mu.Unlock()
				if ok {
					s.emitVolunteer(u)
				}
			},
			Analyzed: func(t *gameanalysis.TurnAnalysis) {
				lock(func() { vg.analyzed(t) })
			},
		},
		Done: func(job *worker.Job, o volunteer.Outcome, err error) {
			var claimed int64
			var turns int
			var players []string
			lexicon := ""
			lock(func() {
				if j := vg.u.Job; j != nil {
					claimed = j.Claimed
					turns = j.Total
					if j.Game != nil {
						players, lexicon = j.Game.Players, j.Game.Lexicon
					}
				}
				vg.u.Job = nil
				vg.u.State = "waiting"
				vg.u.Last, vg.u.LastError = o.String(), ""
				if err != nil {
					vg.u.LastError = err.Error()
				}
				if o == volunteer.Submitted {
					vg.u.Analyzed++
				}
			})
			if o == volunteer.HandedBack {
				return
			}
			e := HistoryEntry{GameID: job.GameID, Claimed: claimed, Ms: time.Now().UnixMilli() - claimed, Turns: turns, Lexicon: lexicon, Players: players, Outcome: o.String()}
			if err != nil {
				e.Error = err.Error()
			}
			if herr := s.noteVolunteered(e); herr != nil {
				log.Warn().Err(herr).Msg("can't note the game in the volunteer's history")
			}
		},
	}
}

// turn: the analysis reaches a turn; vg.mu is held.
func (vg *volunteering) turn(done, total, turn int) {
	j := vg.u.Job
	if j == nil {
		return
	}
	j.Turn, j.Done, j.Total, j.Search, j.Plays = turn, done, total, "", nil
	vg.g, vg.played, vg.moves, vg.batch = nil, "", map[string]GenMove{}, nil
	if vg.sess == nil {
		return
	}
	g, err := vg.sess.At(turn)
	if err != nil {
		return
	}
	vg.g = g
	if m := playedMove(vg.sess.History().Events, g, turn); m != nil {
		vg.played = siuengine.MoveToSIU(m, g.Board(), g.Alphabet())
	}
}

// read takes one of the engine's lines, and says whether it ended a
// sim's report; vg.mu is held.
func (vg *volunteering) read(l string) bool {
	vg.lastLine = time.Now()
	f := strings.Fields(l)
	switch {
	case len(f) >= 2 && f[0] == "info" && f[1] == "progress",
		len(f) >= 3 && f[0] == "info" && f[1] == "sim" && f[2] == "status",
		len(f) >= 1 && f[0] == "bestmove":
		// A report starts or the search ends: the report read is whole.
		return vg.flush()
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "move":
		p, ok := siuengine.ParseSimPlay(l)
		if !ok || vg.g == nil {
			return false
		}
		gm, ok := vg.moves[p.Move]
		if !ok {
			m, err := siuengine.MoveFromSIU(vg.g, p.Move)
			if err != nil {
				return false
			}
			gm = genMove(m, vg.g.Board(), vg.g.Rules().LetterDistribution())
			vg.moves[p.Move] = gm
		}
		vg.batch = append(vg.batch, VolunteerPlay{Move: gm, Win: p.WinPct, Equity: p.Equity, Iters: p.Iters, Played: p.Move == vg.played})
	}
	return false
}

// flush makes the sim's report read so far the one shown: its best plays,
// and the move made if it isn't among them. It says whether there was a
// report; vg.mu is held.
func (vg *volunteering) flush() bool {
	if len(vg.batch) == 0 || vg.u.Job == nil {
		return false
	}
	plays := vg.batch
	vg.batch = nil
	if len(plays) > maxVolunteerPlays {
		top := slices.Clone(plays[:maxVolunteerPlays])
		if i := slices.IndexFunc(plays, func(p VolunteerPlay) bool { return p.Played }); i >= maxVolunteerPlays {
			top = append(top, plays[i])
		}
		plays = top
	}
	vg.u.Job.Plays = plays
	vg.dirty = true
	return true
}

// analyzed: a turn's analysis is done; vg.mu is held.
func (vg *volunteering) analyzed(t *gameanalysis.TurnAnalysis) {
	j := vg.u.Job
	if j == nil {
		return
	}
	at := AnalyzedTurn{
		Turn:       t.TurnNumber - 1,
		Player:     t.PlayerName,
		WinLoss:    t.WinProbLoss * 100,
		SpreadLoss: int(t.SpreadLoss),
		Mistake:    t.MistakeCategory,
		Optimal:    t.WasOptimal,
		Phase:      phaseName(t.Phase),
	}
	if t.OptimalMove != nil {
		at.Best = t.OptimalMove.ShortDescription()
		if vg.sess != nil {
			if g, err := vg.sess.At(at.Turn); err == nil {
				at.Best = describe(t.OptimalMove, g.Board())
			}
		}
	}
	j.Turns = append(j.Turns, at)
}

func phaseName(p gameanalysis.GamePhase) string {
	switch p {
	case gameanalysis.PhaseEndgame:
		return "endgame"
	case gameanalysis.PhasePreEndgame:
		return "pre-endgame"
	case gameanalysis.PhaseEarlyPreEndgame:
		return "early pre-endgame"
	default:
		return "sim"
	}
}

// news is the update to send, if there is news; vg.mu is held.
func (vg *volunteering) news() (VolunteerUpdate, bool) {
	if !vg.dirty {
		return VolunteerUpdate{}, false
	}
	vg.dirty = false
	u := vg.update(vg.gameNew)
	vg.gameNew = false
	return u, true
}

// update is a copy of how volunteering stands, the game itself with it if
// withGame; vg.mu is held.
func (vg *volunteering) update(withGame bool) VolunteerUpdate {
	u := vg.u
	if j := vg.u.Job; j != nil {
		c := *j
		c.Plays = slices.Clone(j.Plays)
		c.Turns = slices.Clone(j.Turns)
		if !withGame {
			c.Game = nil
		}
		u.Job = &c
	}
	return u
}

// StopVolunteer stops volunteering: at once (now, or when no game is under
// way), the game under way handed back to Woogles for another volunteer;
// else once the game under way is analyzed and sent.
func (s *GameService) StopVolunteer(now bool) {
	s.mu.Lock()
	vg := s.volunteer
	s.mu.Unlock()
	if vg == nil {
		return
	}
	vg.mu.Lock()
	busy := vg.u.Job != nil
	if !now && busy {
		vg.stop.Store(true)
		vg.u.Stopping = true
		u := vg.update(false)
		vg.mu.Unlock()
		s.emitVolunteer(u)
		return
	}
	vg.mu.Unlock()
	vg.stop.Store(true)
	vg.cancel()
	<-vg.done
}

// KeepVolunteering takes back a stop asked for after the game under way.
func (s *GameService) KeepVolunteering() {
	s.mu.Lock()
	vg := s.volunteer
	s.mu.Unlock()
	if vg == nil {
		return
	}
	vg.mu.Lock()
	if vg.u.Running {
		vg.stop.Store(false)
		vg.u.Stopping = false
		vg.dirty = true
	}
	vg.mu.Unlock()
}

// VolunteerState is how volunteering stands, the game under way with it;
// nil if the app hasn't volunteered.
func (s *GameService) VolunteerState() *VolunteerUpdate {
	s.mu.Lock()
	vg := s.volunteer
	s.mu.Unlock()
	if vg == nil {
		return nil
	}
	vg.mu.Lock()
	defer vg.mu.Unlock()
	u := vg.update(true)
	return &u
}

func (s *GameService) emitVolunteer(u VolunteerUpdate) {
	if s.onVolunteer != nil {
		s.onVolunteer(u)
		return
	}
	if app := application.Get(); app != nil {
		app.Event.Emit("volunteer", u)
	}
}

// analysisURL is the page of a game's analysis on Woogles.
func analysisURL(base, gameID string) string {
	return fmt.Sprintf("%s/game/%s?analysis=computer", base, gameID)
}

// The volunteer's history: a line of JSON for each game analyzed, in the
// order they were.

// HistoryFileName is the volunteer's history's file name, beside the
// settings.
const HistoryFileName = "volunteer-history.jsonl"

// HistoryEntry is a game analyzed: its Woogles ID, when it was claimed
// (Unix ms) and the time its analysis took, its turns analyzed, lexicon
// and players, and what came of it: submitted, or reported to Woogles as
// a game that can't be analyzed (with why). URL is the page of its
// analysis on Woogles (not kept).
type HistoryEntry struct {
	GameID  string   `json:"gameID"`
	Claimed int64    `json:"claimed"`
	Ms      int64    `json:"ms"`
	Turns   int      `json:"turns"`
	Lexicon string   `json:"lexicon"`
	Players []string `json:"players"`
	Outcome string   `json:"outcome"`
	Error   string   `json:"error,omitempty"`
	URL     string   `json:"url,omitempty"`
}

// HistoryPage is a page of the volunteer's history, the latest first, and
// the whole history's totals: the games, those analyzed and sent, and the
// time spent on them.
type HistoryPage struct {
	Entries  []HistoryEntry `json:"entries"`
	Page     int            `json:"page"`
	Pages    int            `json:"pages"`
	Total    int            `json:"total"`
	Analyzed int            `json:"analyzed"`
	Ms       int64          `json:"ms"`
}

func (s *GameService) historyPath() string {
	if s.settingsPath == "" {
		return ""
	}
	return filepath.Join(filepath.Dir(s.settingsPath), HistoryFileName)
}

// noteVolunteered adds a game to the volunteer's history.
func (s *GameService) noteVolunteered(e HistoryEntry) error {
	p := s.historyPath()
	if p == "" {
		return errors.New("no config folder to keep the history in")
	}
	b, err := json.Marshal(e)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return err
	}
	s.historyMu.Lock()
	defer s.historyMu.Unlock()
	f, err := os.OpenFile(p, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// VolunteerHistory is a page (from 1) of the volunteer's history, size
// games to a page, the latest first.
func (s *GameService) VolunteerHistory(page, size int) (*HistoryPage, error) {
	if size <= 0 {
		size = 10
	}
	out := &HistoryPage{Entries: []HistoryEntry{}}
	p := s.historyPath()
	if p == "" {
		return out, nil
	}
	s.historyMu.Lock()
	f, err := os.Open(p)
	if errors.Is(err, os.ErrNotExist) {
		s.historyMu.Unlock()
		return out, nil
	}
	if err != nil {
		s.historyMu.Unlock()
		return nil, err
	}
	var all []HistoryEntry
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var e HistoryEntry
		if json.Unmarshal(sc.Bytes(), &e) == nil && e.GameID != "" {
			all = append(all, e)
		}
	}
	f.Close()
	s.historyMu.Unlock()
	if err := sc.Err(); err != nil {
		return nil, err
	}
	base := strings.TrimSuffix(s.cfg.GetString(config.ConfigWooglesURL), "/")
	for _, e := range all {
		if e.Outcome == volunteer.Submitted.String() {
			out.Analyzed++
		}
		out.Ms += e.Ms
	}
	out.Total = len(all)
	out.Pages = max(1, (len(all)+size-1)/size)
	out.Page = min(max(page, 1), out.Pages)
	slices.Reverse(all)
	for _, e := range all[min((out.Page-1)*size, len(all)):min(out.Page*size, len(all))] {
		if e.Outcome == volunteer.Submitted.String() {
			e.URL = analysisURL(base, e.GameID)
		}
		out.Entries = append(out.Entries, e)
	}
	return out, nil
}
