package main

import (
	"slices"
	"strings"
	"time"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
)

// A game's analysis as it goes (a volunteer's, or the game loaded): the
// turn under way, its search and the sim's leading plays as they come in,
// and the turns analyzed, followed from the analyzer's Watch.

// AnalysisProgress is how a game's analysis stands: the turn under way (an
// event index; -1 before the first), the turns analyzed of the turns to
// analyze, the search under way (sim, peg or endgame) and when it started
// (Unix ms), a sim's leading plays, and the turns analyzed.
type AnalysisProgress struct {
	Turn        int            `json:"turn"`
	Done        int            `json:"done"`
	Total       int            `json:"total"`
	Search      string         `json:"search"`
	SearchStart int64          `json:"searchStart"`
	Plays       []LivePlay     `json:"plays"`
	Turns       []AnalyzedTurn `json:"turns"`
}

// LivePlay is a play of the sim under way: as the sim last reported it,
// and whether it is the move made there.
type LivePlay struct {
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

// maxLivePlays: the sim's plays sent, best first.
const maxLivePlays = 12

// watcher follows a game's analysis; its owner's lock is held around
// every call.
type watcher struct {
	p AnalysisProgress
	// sess is the game analyzed (nil if it couldn't be made, and nothing
	// is shown of the turns); g the turn's position, played the move made
	// there (in the engine's notation), moves the plays the sim has named,
	// batch the sim's report being read and lastLine when its last line
	// came.
	sess     *session.Session
	g        *game.Game
	played   string
	moves    map[string]GenMove
	batch    []LivePlay
	lastLine time.Time
}

func newWatcher(sess *session.Session) *watcher {
	return &watcher{sess: sess, p: AnalysisProgress{Turn: -1}}
}

// turn: the analysis reaches a turn.
func (w *watcher) turn(done, total, turn int) {
	w.p.Turn, w.p.Done, w.p.Total, w.p.Search, w.p.Plays = turn, done, total, "", nil
	w.g, w.played, w.moves, w.batch = nil, "", map[string]GenMove{}, nil
	if w.sess == nil {
		return
	}
	g, err := w.sess.At(turn)
	if err != nil {
		return
	}
	w.g = g
	if m := playedMove(w.sess.History().Events, g, turn); m != nil {
		w.played = siuengine.MoveToSIU(m, g.Board(), g.Alphabet())
	}
}

// search: a search of the turn starts, with its go line.
func (w *watcher) search(line string) {
	w.p.Search, w.p.SearchStart, w.p.Plays = "", time.Now().UnixMilli(), nil
	if f := strings.Fields(line); len(f) > 1 {
		w.p.Search = f[1]
	}
	w.batch = nil
}

// read takes one of the engine's lines, and says whether it ended a sim's
// report.
func (w *watcher) read(l string) bool {
	w.lastLine = time.Now()
	f := strings.Fields(l)
	switch {
	case len(f) >= 2 && f[0] == "info" && f[1] == "progress",
		len(f) >= 3 && f[0] == "info" && f[1] == "sim" && f[2] == "status",
		len(f) >= 1 && f[0] == "bestmove":
		// A report starts or the search ends: the report read is whole.
		return w.flush()
	case len(f) >= 4 && f[0] == "info" && f[1] == "sim" && f[2] == "move":
		p, ok := siuengine.ParseSimPlay(l)
		if !ok || w.g == nil {
			return false
		}
		gm, ok := w.moves[p.Move]
		if !ok {
			m, err := siuengine.MoveFromSIU(w.g, p.Move)
			if err != nil {
				return false
			}
			gm = genMove(m, w.g.Board(), w.g.Rules().LetterDistribution())
			w.moves[p.Move] = gm
		}
		w.batch = append(w.batch, LivePlay{Move: gm, Win: p.WinPct, Equity: p.Equity, Iters: p.Iters, Played: p.Move == w.played})
	}
	return false
}

// stale says whether a sim's report has stopped coming in, unflushed.
func (w *watcher) stale() bool {
	return len(w.batch) > 0 && time.Since(w.lastLine) > 150*time.Millisecond
}

// flush makes the sim's report read so far the one shown: its best plays,
// and the move made if it isn't among them. It says whether there was a
// report.
func (w *watcher) flush() bool {
	if len(w.batch) == 0 {
		return false
	}
	plays := w.batch
	w.batch = nil
	if len(plays) > maxLivePlays {
		top := slices.Clone(plays[:maxLivePlays])
		if i := slices.IndexFunc(plays, func(p LivePlay) bool { return p.Played }); i >= maxLivePlays {
			top = append(top, plays[i])
		}
		plays = top
	}
	w.p.Plays = plays
	return true
}

// analyzed: a turn's analysis is done.
func (w *watcher) analyzed(t *gameanalysis.TurnAnalysis) {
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
		if w.sess != nil {
			if g, err := w.sess.At(at.Turn); err == nil {
				at.Best = describe(t.OptimalMove, g.Board())
			}
		}
	}
	w.p.Turns = append(w.p.Turns, at)
}

// progress is a copy of how the analysis stands.
func (w *watcher) progress() AnalysisProgress {
	p := w.p
	p.Plays = slices.Clone(w.p.Plays)
	p.Turns = slices.Clone(w.p.Turns)
	return p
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
