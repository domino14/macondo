package bot

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rs/zerolog/log"
	"lukechampine.com/frand"

	aibot "github.com/domino14/macondo/ai/bot"
	mcfg "github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// staticEngineLimit bounds a static move's search: it takes milliseconds,
// so this only catches an engine that hangs. (WordSmog with blanks on the
// rack is the slow case: seconds, for two of them on half a CPU.)
const staticEngineLimit = 10 * time.Second

// An engine that hangs is given up on after 15s: requests wait behind it,
// and a shutdown gives the bot 25s to drain (cmd/bot). staticSyncTimeout is
// how long it has to take a position (a lexicon's files are read then, the
// first time), and staticStopGrace how long a move may run past
// staticEngineLimit before it is stopped, and then how long the engine has
// to answer the stop.
const (
	staticSyncTimeout = 15 * time.Second
	staticStopGrace   = 2500 * time.Millisecond
)

// staticEngine is the Zig engine session the bot server's static bots
// (HastyBot and the filtering levels) play through, kept open across
// requests. Static moves need only the word graphs (.kwg, and .kad for
// WordSmog) and leaves: the engine runs with no word maps and no rack
// tables, so it starts at once and stays small.
type staticEngine struct {
	mu   sync.Mutex
	path string
	cfg  *mcfg.Config
	eng  *siuengine.Engine
}

// newStaticEngine is the bot server's engine, or nil when there is none
// (config.ZigEnginePath): the bot server then answers with an error.
func newStaticEngine(cfg *mcfg.Config) *staticEngine {
	path := cfg.ZigEnginePath()
	if path == "" {
		return nil
	}
	return &staticEngine{path: path, cfg: cfg}
}

// engineGoArgs are the engine's `go` arguments for a static bot, or false
// for a bot the engine doesn't play this way.
func engineGoArgs(botType pb.BotRequest_BotCode, lexicon string) (string, bool) {
	if botType == pb.BotRequest_HASTY_BOT {
		return "gen", true
	}
	opts, ok, err := aibot.EngineBotOptions(botType, lexicon)
	if err != nil || !ok {
		return "", false
	}
	// A roll per request, as Macondo's filter rolls.
	return fmt.Sprintf("gen %s seed %d", opts, frand.Uint64n(1<<62)), true
}

// start starts the engine if it isn't running.
func (s *staticEngine) start() error {
	if s.eng != nil {
		return nil
	}
	e, err := siuengine.Start(s.path, siuengine.Options{
		DataPath:      s.cfg.GetString(mcfg.ConfigDataPath),
		KWGPathPrefix: s.cfg.GetString(mcfg.ConfigKWGPathPrefix),
		Threads:       1,
		Other: [][2]string{
			{"WordMaps", "false"},
			{"RackTables", "false"},
			// The opponent's rack is full, its tiles unknown: the bag is
			// what's left, as in the game the request comes from.
			{"FullRacks", "true"},
		},
	})
	if err != nil {
		return err
	}
	e.SyncTimeout = staticSyncTimeout
	e.StopGrace = staticStopGrace
	log.Info().Str("engine", e.Name).Int("pid", e.Pid()).Msg("bot-engine-started")
	s.eng = e
	return nil
}

// drop ends an engine that failed: killed, as it may not be reading its
// input. The next request starts another.
func (s *staticEngine) drop() {
	s.eng.Kill()
	s.eng = nil
}

// move is the bot's move in g's position from the engine, or false for a
// bot the engine doesn't play. An engine that fails is dropped (the next
// request, or the caller's second try, starts another).
func (s *staticEngine) move(g *game.Game, botType pb.BotRequest_BotCode) (*move.Move, bool, error) {
	args, ok := engineGoArgs(botType, g.LexiconName())
	if !ok {
		return nil, false, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.start(); err != nil {
		return nil, true, err
	}
	best, _, err := s.eng.Search(g.ToCGP(true), args, staticEngineLimit)
	if err != nil {
		if _, refused := err.(*siuengine.RefusedError); !refused {
			s.drop()
		}
		return nil, true, err
	}
	m, err := siuengine.MoveFromSIU(g, best)
	return m, true, err
}

// evaluate values the move of event evtIdx of g's history against the best
// by static equity, in the position it was played in (g is set to it). A
// phony, which the engine can't place, is valued 0.
func (s *staticEngine) evaluate(g *game.Game, evtIdx int) (*pb.SingleEvaluation, error) {
	played := g.History().Events[evtIdx]
	g.PlayToTurn(evtIdx)
	pm, err := game.MoveFromEvent(played, g.Alphabet(), g.Board())
	if err != nil {
		return nil, err
	}
	notation := siuengine.MoveToSIU(pm, g.Board(), g.Alphabet())
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.start(); err != nil {
		return nil, err
	}
	cgp := g.ToCGP(false)
	_, lines, err := s.eng.Search(cgp, "gen top 2 also "+notation, staticEngineLimit)
	var refused *siuengine.RefusedError
	if errors.As(err, &refused) && strings.HasPrefix(refused.Msg, "bad-move") {
		// A phony: the best moves alone.
		_, lines, err = s.eng.Search(cgp, "gen top 2", staticEngineLimit)
	}
	if err != nil {
		if !errors.As(err, &refused) {
			s.drop()
		}
		return nil, err
	}
	type ranked struct {
		m  *move.Move
		eq float64
	}
	var moves []ranked
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 8 || f[0] != "info" || f[1] != "gen" || f[2] != "move" || f[6] != "eq" {
			continue
		}
		m, err := siuengine.MoveFromSIU(g, f[3])
		if err != nil {
			return nil, err
		}
		eq, err := strconv.ParseFloat(f[7], 64)
		if err != nil {
			return nil, err
		}
		moves = append(moves, ranked{m, eq})
	}
	if len(moves) == 0 {
		return nil, errors.New("the engine listed no moves")
	}
	// The best two, then the move played if it isn't one of them.
	top := moves[0]
	ev := &pb.SingleEvaluation{
		TopIsBingo: top.m.Action() == move.MoveTypePlay && top.m.TilesPlayed() == g.Board().BingoTiles(),
	}
	if top.m.Action() == move.MoveTypePlay {
		if words, err := g.Board().FormedWords(top.m); err == nil && len(words) > 0 {
			ev.TopMoveWord = words[0].UserVisible(g.Alphabet())
		}
	}
	ev.PossibleStarPlay = len(moves) > 1 && moves[1].eq < top.eq-StarPlayThreshold
	found := float64(0)
	playedBingo := false
	for i, r := range moves {
		e := g.EventFromMove(r.m)
		if e.Type == played.Type && e.Position == played.Position && e.PlayedTiles == played.PlayedTiles &&
			e.Exchanged == played.Exchanged {
			found = r.eq
			playedBingo = r.m.Action() == move.MoveTypePlay && r.m.TilesPlayed() == g.Board().BingoTiles()
			ev.MissedStarPlay = i > 0 && ev.PossibleStarPlay
			break
		}
	}
	ev.EquityLoss = found - top.eq
	ev.MissedBingo = ev.TopIsBingo && !playedBingo
	return ev, nil
}
