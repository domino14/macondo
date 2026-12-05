// Package automatic contains all the logic for the actual gameplay
// of Crossword Game, which, as we said before, features all sorts of
// things like wingos and blonks.
package automatic

import (
	"context"
	"errors"
	"fmt"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/ai/externalengine"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/siuengine"
)

// player plays one side of a game the runner referees: the engine
// (enginePlayer) or a custom bot (externalengine).
type player interface {
	BestPlay(context.Context) (*move.Move, error)
	GetBotType() pb.BotRequest_BotCode
}

// GameRunner referees games between two bots, one turn at a time: puzzle
// generation's self-play, and a custom bot against a bot the engine plays.
// Runs between the engine's bots alone the engine plays whole (autoplay).
type GameRunner struct {
	game     *game.Game
	alphabet *tilemapping.TileMapping

	lexicon            string
	letterDistribution string
	config             *config.Config
	logchan            chan string
	gamechan           chan string
	aiplayers          [2]player
	// engine plays every bot but a custom one (enginePlayer); nil if all
	// are custom.
	engine *siuengine.Engine
	// seed is the game's, which seeds an engine bot's turns.
	seed [32]byte
	// played is the game's moves so far, each its own copy: the ML bot's
	// count of the opponent's turns since their last bingo reads them.
	played []*move.Move
	order  [2]int
	// threads is the number of concurrent games in the parent autoplay run.
	threads int

	// gamePairs makes each seeded game draw tiles from a fixed bag order, so
	// that the same seed played twice with the seats swapped deals both bots
	// the same tiles. See game/pairedbag.go.
	gamePairs bool
	// movesPlayed records the game in progress move by move so that the two
	// games of a pair can be compared. Only filled in while pairing.
	movesPlayed []*move.Move
	recordMoves bool
}

// OpeningConfig makes each game's first K plies sampled instead of played by
// the bots, K ~ round(Exp(Mean)) per game, in the engine's autoplay. A sampled ply is a softmax over
// static equity (Temperature in points) across the TopN best plays, or with
// probability UniformProb a uniform draw over every legal play and exchange.
// Both seats get it, whatever their bot type. The per-turn log carries K on
// every row of the game (the `openingplies` column), so a training consumer
// can take the position after the last sampled ply as its first eligible one
// and know that no sampled move sits in the future of any label.
//
// This is the label-clean version of temperature self-play: the randomness
// creates unusual states, but the play that decides their labels is the
// bots' own.
type OpeningConfig struct {
	Mean        float64
	Temperature float64
	TopN        int
	UniformProb float64
}

// Enabled reports whether any opening plies are ever sampled.
func (o OpeningConfig) Enabled() bool { return o.Mean > 0 }

// NewGameRunner makes a runner for games in the config's default lexicon;
// Init (or CompVsCompStaticBots) sets its players.
func NewGameRunner(logchan chan string, cfg *config.Config) *GameRunner {
	return &GameRunner{
		logchan:            logchan,
		config:             cfg,
		lexicon:            cfg.GetString(config.ConfigDefaultLexicon),
		letterDistribution: cfg.GetString(config.ConfigDefaultLetterDistribution),
	}
}

type AutomaticRunnerPlayer struct {
	LeaveFile     string
	PEGFile       string
	BotCode       pb.BotRequest_BotCode
	MinSimPlies   int
	FixedSimPlies int
	SimPlays      int
	SimStopCap    int
	SimPlayCap    int
	TritonModel   string
	// InferenceTau pins the softmax temperature for P(play | leave). Leave it
	// zero for the engine default (SoftmaxTemperature); a value here applies to
	// the whole game.
	InferenceTau      float64
	InferenceSimIters int
	// InferenceBudget is a read's mini-sims; 0 is the engine's default.
	InferenceBudget int
	InferenceTauCap float64
	// QuickEndgamePlies > 0: close endgames (|spread| <= QuickEndgameMargin,
	// 0 = always) are played with a quick N-ply search. See
	// AutoplayPlayerConfig.
	QuickEndgamePlies  int
	QuickEndgameMargin int
	// NoSimEndgameLeaves: the sims play endgames out statically.
	NoSimEndgameLeaves bool
	// SimLeafBag > 0: the sims search the endgames their rollouts reach
	// from this many tiles in the bag or fewer (0: the engine's 2).
	SimLeafBag int
	OracleInference    bool
	ExternalEngine     *externalengine.Config // nil unless BotCode == CUSTOM_BOT
	// EngineSpec is the player as the Zig engine's autoplayer takes it, the
	// other fields unread.
	EngineSpec string
}

// errNotOnEngine: a player with settings the engine's bots don't take.
func errNotOnEngine(idx int) error {
	return fmt.Errorf("player%d: the engine has no bot with these settings", idx+1)
}

// Init sets the runner's players: the engine plays every one but a custom
// bot, started once for the runner.
func (r *GameRunner) Init(players []AutomaticRunnerPlayer) error {
	rules, err := game.NewBasicGameRules(r.config, r.lexicon, board.CrosswordGameLayout, r.letterDistribution, game.VarClassic)
	if err != nil {
		return err
	}
	pnames := playerNames(players)
	playerInfos := []*pb.PlayerInfo{
		{Nickname: "p1", RealName: pnames[0]},
		{Nickname: "p2", RealName: pnames[1]},
	}
	r.game, err = game.NewGame(rules, playerInfos)
	if err != nil {
		return err
	}
	r.alphabet = r.game.Alphabet()

	for idx := range players {
		if players[idx].BotCode == pb.BotRequest_CUSTOM_BOT {
			if players[idx].ExternalEngine == nil {
				return fmt.Errorf("player %d: CUSTOM_BOT requires ExternalEngine config", idx)
			}
			ep, err := externalengine.NewFromGame(r.game, *players[idx].ExternalEngine)
			if err != nil {
				return err
			}
			r.aiplayers[idx] = ep
			continue
		}
		spec, ok, err := engineSpecFor(r.config, players[idx], r.lexicon, r.letterDistribution)
		if err != nil {
			return err
		}
		if !ok {
			return errNotOnEngine(idx)
		}
		ep, err := r.newEnginePlayer(idx, pnames[idx], spec, players[idx].BotCode)
		if err != nil {
			return err
		}
		r.aiplayers[idx] = ep
	}
	r.order = [2]int{0, 1}
	return nil
}

// PlayOnEngine is a no-op: the engine plays every bot but a custom one.
//
// Deprecated: kept for callers written when Macondo played some bots in Go.
func (r *GameRunner) PlayOnEngine() {}

func (r *GameRunner) StartGame(gidx int) {
	r.StartGameWithSeed(gidx, [32]byte{})
}

// newEnginePlayer readies the runner's engine (started once) to play
// player idx's turns as autoplayer idx+1.
func (r *GameRunner) newEnginePlayer(idx int, name, spec string, code pb.BotRequest_BotCode) (*enginePlayer, error) {
	if r.engine == nil {
		path := r.config.ZigEnginePath()
		if path == "" {
			return nil, errors.New("no engine (macondo-zig) to play the bots")
		}
		eng, err := siuengine.Start(path, siuengine.Options{
			DataPath:      r.config.GetString(config.ConfigDataPath),
			KWGPathPrefix: r.config.GetString(config.ConfigKWGPathPrefix),
			Threads:       1,
			Other:         game.EngineMLOptions(r.config),
		})
		if err != nil {
			return nil, fmt.Errorf("starting the engine: %w", err)
		}
		r.engine = eng
	}
	if _, err := r.engine.Command(fmt.Sprintf("autoplayer %d %s %s", idx+1, name, spec)); err != nil {
		return nil, fmt.Errorf("engine player %d: %w", idx+1, err)
	}
	return &enginePlayer{runner: r, slot: idx + 1, code: code}, nil
}

// Close stops the engine the runner started, if any.
func (r *GameRunner) Close() {
	if r.engine != nil {
		r.engine.Close()
		r.engine = nil
	}
}

func (r *GameRunner) StartGameWithSeed(gidx int, seed [32]byte) {
	// r.order must be {0, 1} if gidx is even, and {1, 0} if odd
	flip := false
	if gidx%2 == 1 {
		if r.order[0] == 0 {
			flip = true
		}
	} else {
		if r.order[1] == 0 {
			flip = true
		}
	}

	if flip {
		r.game.FlipPlayers()
		r.aiplayers[0], r.aiplayers[1] = r.aiplayers[1], r.aiplayers[0]
		r.order[0], r.order[1] = r.order[1], r.order[0]
	}
	r.seed = seed
	var zeroSeed [32]byte
	// Paired draws are only worth anything on top of a seed: the bag order and
	// the exchange re-inserts both come out of the seeded RNG.
	r.game.SetPairedBagMode(r.gamePairs && seed != zeroSeed)
	if seed != zeroSeed {
		r.game.SeedBag(seed)
	}
	r.game.StartGame()
	if seed != zeroSeed {
		r.game.SetUidFromSeed(seed)
	}
	r.played = nil
}

func (r *GameRunner) Game() *game.Game {
	return r.game
}

// BotTypeFor returns the bot code for the given game-level player index.
// Accounts for player flips done by StartGameWithSeed.
func (r *GameRunner) BotTypeFor(playerIdx int) pb.BotRequest_BotCode {
	return r.aiplayers[playerIdx].GetBotType()
}

// PlayBestTurn has the player on turn choose its move and plays it. The
// move always goes into the game's record, whatever addToHistory says: the
// engine reads the last move from it, and a custom bot the whole game.
func (r *GameRunner) PlayBestTurn(playerIdx int, addToHistory bool) error {
	// A custom bot manages its own time; the engine's bots are bounded by
	// their budgets.
	bestPlay, err := r.aiplayers[playerIdx].BestPlay(context.Background())
	if err != nil {
		return fmt.Errorf("player %d: %w", playerIdx, err)
	}
	log.Debug().Int("playerIdx", playerIdx).
		Str("bestPlay", bestPlay.ShortDescription()).Msg("play-best-turn")

	// A copy: a move generator may hand back the same object next turn.
	recorded := &move.Move{}
	recorded.CopyFrom(bestPlay)
	if r.recordMoves {
		r.movesPlayed = append(r.movesPlayed, recorded)
	}

	// save rackLetters for logging.
	rackLetters := r.game.RackLettersFor(playerIdx)
	tilesRemaining := r.game.Bag().TilesRemaining()
	nickOnTurn := r.game.NickOnTurn()
	err = r.game.PlayMove(bestPlay, true, 0)
	if err != nil {
		return err
	}
	r.played = append(r.played, recorded)

	if r.logchan != nil {
		r.logchan <- fmt.Sprintf("%v,%v,%v,%v,%v,%v,%v,%v,%v,%.3f,%v,%v\n",
			nickOnTurn,
			r.game.Uid(),
			r.game.Turn(),
			rackLetters,
			bestPlay.ShortDescription(),
			bestPlay.Score(),
			r.game.PointsFor(playerIdx),
			bestPlay.TilesPlayed(),
			bestPlay.Leave().UserVisible(r.alphabet),
			bestPlay.Equity(),
			tilesRemaining,
			r.game.PointsFor((playerIdx+1)%2))
	}
	return nil
}

// InferenceLogColumns are the per-turn log columns describing one inference.
// The engine's autoplay writes them on every row of a run that has an
// inferring bot, empty on the rows of a bot that does not infer.
const InferenceLogColumns = ",inferCount,trueLeave,truePost,truePrior,liftBits,trueRank,inferLeaves,trueMeasured"
