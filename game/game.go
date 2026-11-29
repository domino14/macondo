// Package game encapsulates the main mechanics for a Crossword Game. It
// interacts heavily with the protobuf data structures.
package game

import (
	"encoding/base64"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/rs/zerolog/log"
	"github.com/samber/lo"
	"lukechampine.com/frand"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/cross_set"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/tinymove"
	"github.com/domino14/macondo/triton"
)

const (
	//IdentificationAuthority is the authority that gives out game IDs
	IdentificationAuthority = "org.macondo"

	MacondoCreation = "Created with Macondo"

	RackTileLimit = 7

	DefaultMaxScorelessTurns  = 6
	CurrentGameHistoryVersion = 2
)

// Game is the actual internal game structure that controls the entire
// business logic of the game; drawing, making moves, etc. The two
// structures above are basically data entities.
// Note: a Game doesn't care how it is played. It is just rules for gameplay.
// AI players, human players, etc will play a game outside of the scope of
// this module.
type Game struct {
	config      *config.Config
	crossSetGen cross_set.Generator
	lexicon     lexicon.Lexicon
	alph        *tilemapping.TileMapping
	// board and bag will contain the latest (current) versions of these.
	board              *board.GameBoard
	letterDistribution *tilemapping.LetterDistribution
	bag                *tilemapping.Bag
	customRNG          *frand.RNG // for deterministic bag draws
	seed               [32]byte   // the seed behind customRNG, if there is one
	// pairedBag draws tiles from both ends of a fixed-order bag so that the
	// same seed produces the same game twice. See pairedbag.go.
	pairedBag bool
	// startingPlayerIdx is the seat that moved first, which is the seat that
	// owns the back of the bag in paired-bag mode.
	startingPlayerIdx int

	playing pb.PlayState

	scorelessTurns int
	// lastScorelessTurns - scorelessTurns the turn before this one.
	// we keep track of this as we need it for "undoing" a Zobrist hash.
	lastScorelessTurns int
	maxScorelessTurns  int
	onturn             int
	turnnum            int
	players            playerStates
	// history has a history of all the moves in this game. Note that
	// history only gets written to when someone plays a move that is NOT
	// backed up.
	history *pb.GameHistory
	// lastWordsFormed also does not need to be backed up, it only gets written
	// to when the history is written to. See comment above.
	lastWordsFormed []tilemapping.MachineWord
	backupMode      BackupMode

	stateStack []*stateBackup
	stackPtr   int
	// smallMoveHook, when set, sees each small move before it is played.
	smallMoveHook func(m *tinymove.SmallMove)
	// incrementalUndo: see SetIncrementalUndo.
	incrementalUndo bool
	// rules contains the original game rules passed in to create this game.
	rules         *GameRules
	exchangeLimit int
	// sturnsBackup - a variable used to hold value of scorelessTurns prior to
	// putting game in endgame mode.
	sturnsBackup int
	stripBackup  [board.MaxBoardDim]tilemapping.MachineLetter

	tritonClient *triton.TritonClient
	// Feature buffers reused by MLEvaluateMoves from one request to the next
	// (about 3.9 MB for 50 candidates). Copy() does not carry them over, so
	// every copy of a game, e.g. one per sim thread, grows its own.
	mlPlanesBuf, mlScalarsBuf []float32
	// The uint8 counterparts, for models that take the board as uint8.
	mlBoardBytesBuf []byte
	mlBytes         *mlByteBoard
	mlLayoutCache   *MLLayout // see mlLayout
}

func (g *Game) Config() *config.Config {
	return g.config
}

func (g *Game) Lexicon() lexicon.Lexicon {
	return g.lexicon
}

func (g *Game) LexiconName() string {
	return g.lexicon.Name()
}

func (g *Game) LastWordsFormed() []tilemapping.MachineWord {
	return g.lastWordsFormed
}

func (g *Game) Rules() *GameRules {
	return g.rules
}

func (g *Game) SetRules(r *GameRules) {
	g.rules = r
	g.lexicon = r.lexicon
}

func (g *Game) LastEvent() *pb.GameEvent {
	last := len(g.history.Events) - 1
	if last < 0 {
		return nil
	}
	return g.history.Events[last]
}

func (g *Game) addEventToHistory(evt *pb.GameEvent) {
	log.Debug().Msgf("Adding event to history: %v", evt)

	if g.turnnum < len(g.history.Events) {
		log.Debug().Interface("evt", evt).Msg("adding-overwriting-history")
		// log.Debug().Interface("history", g.history.Events).Int("turnnum", g.turnnum).
		// 	Int("len", len(g.history.Events)).Msg("hist")
		g.history.Events = g.history.Events[:g.turnnum]
	}
	g.history.Events = append(g.history.Events, evt)

}

// CalculateCoordsFromStringPosition turns a "position" on the board such as
// H7 and turns it into a numeric row, col, and direction.
func CalculateCoordsFromStringPosition(evt *pb.GameEvent) {
	// Note that this evt.Position has nothing to do with the type Position
	// we are defining in this package.
	row, col, vertical := move.FromBoardGameCoords(evt.Position, false)
	if vertical {
		evt.Direction = pb.GameEvent_VERTICAL
	} else {
		evt.Direction = pb.GameEvent_HORIZONTAL
	}
	evt.Row = int32(row)
	evt.Column = int32(col)
}

func newHistory(players playerStates) *pb.GameHistory {
	his := &pb.GameHistory{}

	playerInfo := make([]*pb.PlayerInfo, len(players))

	for i := 0; i < len(players); i++ {
		playerInfo[i] = &pb.PlayerInfo{Nickname: players[i].Nickname,
			RealName: players[i].RealName, UserId: players[i].UserId}
	}
	his.Players = playerInfo
	his.IdAuth = IdentificationAuthority
	his.Uid = newRequestId().String()
	his.Description = MacondoCreation
	his.Events = []*pb.GameEvent{}
	his.LastKnownRacks = []string{"", ""}
	his.Version = CurrentGameHistoryVersion
	return his
}

// NewGame is how one instantiates a brand new game.
// playerinfo must be in the order of who goes first.
// It is the caller's responsibility to alternate firsts.
func NewGame(rules *GameRules, playerinfo []*pb.PlayerInfo) (*Game, error) {
	game := &Game{}
	game.letterDistribution = rules.LetterDistribution()
	game.alph = game.letterDistribution.TileMapping()
	game.backupMode = NoBackup
	game.board = rules.Board().Copy()
	game.crossSetGen = rules.CrossSetGen()
	game.lexicon = rules.Lexicon()
	game.config = rules.Config()
	game.exchangeLimit = rules.exchangeLimit
	game.rules = rules
	game.maxScorelessTurns = DefaultMaxScorelessTurns
	game.bag = game.letterDistribution.MakeBag()
	game.players = make([]*playerState, len(playerinfo))
	ids := map[string]bool{}
	for idx, p := range playerinfo {
		game.players[idx] = newPlayerState(p.Nickname, p.UserId, p.RealName)
		ids[p.Nickname] = true
	}
	if len(ids) < len(playerinfo) {
		return nil, errors.New("all player nicknames must be unique")
	}
	log.Debug().Int("exch-limit", rules.exchangeLimit).Msg("setting-exchange-limit")

	if game.config.GetBool(config.ConfigTritonUseTriton) {
		tritonURL := game.config.GetString(config.ConfigTritonURL)
		modelVersion := game.config.GetString(config.ConfigTritonModelVersion)
		// The model for this game's lexicon. A lexicon without one (another
		// alphabet) is not an error until the net is asked for.
		modelName, err := game.MLModelName()
		if err != nil {
			log.Debug().Err(err).Msg("no ml model for this game")
			return game, nil
		}
		if err := triton.SetCompression(game.config.GetString(config.ConfigTritonGRPCCompression)); err != nil {
			return nil, err
		}
		game.tritonClient, err = triton.NewTritonClient(tritonURL, modelName, modelVersion)
		if err != nil {
			return nil, fmt.Errorf("failed to create triton client: %w", err)
		}
		// Request the spread head too when the served model has one; the
		// ML bot ranks decided games on it. Not fatal: the value-only
		// default still plays.
		if err := game.tritonClient.DetectOutputs(); err != nil {
			log.Warn().Err(err).Str("model", modelName).Msg("could not read the model's outputs; requesting value only")
		} else {
			log.Info().Str("model", modelName).Strs("outputs", game.tritonClient.Outputs()).Msg("triton outputs requested")
		}
	}

	return game, nil
}

// NewFromHistory instantiates a Game from a history, and sets the current
// turn to the passed in turnnum. It assumes the rules contains the current
// lexicon in history, if any!
// Note: NewFromHistory does not currently parse any CGP included in the
// starting_cgp. We should fix this.
func NewFromHistory(history *pb.GameHistory, rules *GameRules, turnnum int) (*Game, error) {
	game, err := NewGame(rules, history.Players)
	if err != nil {
		return nil, err
	}
	game.history = history
	if history.Uid == "" {
		history.Uid = newRequestId().String()
		history.IdAuth = IdentificationAuthority
	}
	if history.Description == "" {
		history.Description = MacondoCreation
	}
	if history.LastKnownRacks == nil {
		history.LastKnownRacks = []string{"", ""}
	}

	// Initialize the bag and player rack structures to avoid panics.
	game.bag = game.letterDistribution.MakeBag()
	for i := 0; i < game.NumPlayers(); i++ {
		game.players[i].rack = tilemapping.NewRack(game.alph)
	}
	// Then play to the passed-in turn.
	err = game.PlayToTurn(turnnum)
	if err != nil {
		return nil, err
	}
	return game, nil
}

func NewFromSnapshot(rules *GameRules, players []*pb.PlayerInfo, lastKnownRacks []string,
	scores []int, boardRows [][]tilemapping.MachineLetter) (*Game, error) {

	// This NewGame function copies the board from rules as well.
	game, err := NewGame(rules, players)
	if err != nil {
		return nil, err
	}

	game.history = newHistory(game.players)

	game.bag = game.letterDistribution.MakeBag()
	for i := 0; i < game.NumPlayers(); i++ {
		game.players[i].rack = tilemapping.NewRack(game.alph)
	}

	playedLetters := []tilemapping.MachineLetter{}
	for i, row := range boardRows {
		game.board.SetRowMLs(i, row)
		playedLetters = append(playedLetters, game.board.SetRowMLs(i, row)...)
	}

	err = game.bag.RemoveTiles(playedLetters)
	if err != nil {
		return nil, err
	}
	game.history.LastKnownRacks = lastKnownRacks
	// Set racks and tiles
	racks := []*tilemapping.Rack{
		tilemapping.RackFromString(game.history.LastKnownRacks[0], game.Alphabet()),
		tilemapping.RackFromString(game.history.LastKnownRacks[1], game.Alphabet()),
	}
	game.history.Lexicon = game.Lexicon().Name()
	game.history.Variant = string(game.rules.Variant())
	game.history.LetterDistribution = game.rules.LetterDistributionName()
	game.history.BoardLayout = game.rules.BoardName()

	// set racks for both players; this removes the relevant letters from the bag.
	err = game.SetRacksForBoth(racks)
	if err != nil {
		return nil, err
	}

	// set scores
	for i, s := range scores {
		game.players[i].resetScore()
		game.players[i].points = s
	}
	// onturn is 0 by default, which is always correct in this function, as
	// the player to go next is listed first in the players/racks/scores.
	game.playing = pb.PlayState_PLAYING
	game.history.PlayState = game.playing

	if game.bag.TilesRemaining() == 0 && (game.RackFor(0).NumTiles() == 0 || game.RackFor(1).NumTiles() == 0) {
		game.playing = pb.PlayState_GAME_OVER
		game.history.PlayState = game.playing
		log.Info().Msg("this game is already over")
	}

	return game, nil
}

func (g *Game) FlipPlayers() {
	g.players[0], g.players[1] = g.players[1], g.players[0]
}

func (g *Game) RenamePlayer(idx int, playerinfo *pb.PlayerInfo) error {
	for i := range g.players {
		if i == idx {
			continue
		}
		if g.players[i].PlayerInfo.Nickname == playerinfo.Nickname {
			return errors.New("another player already has that nickname")
		}
	}
	g.players[idx].PlayerInfo.Nickname = playerinfo.Nickname
	g.players[idx].PlayerInfo.RealName = playerinfo.RealName
	g.players[idx].PlayerInfo.UserId = playerinfo.UserId

	g.history.Players[idx].Nickname = playerinfo.Nickname
	g.history.Players[idx].RealName = playerinfo.RealName
	g.history.Players[idx].UserId = playerinfo.UserId
	return nil
}

// StartGame starts a game anew, dealing out tiles to both players.
func (g *Game) StartGame() {
	g.Board().Clear()
	if g.customRNG != nil {
		// When using a custom RNG, create bag without initial shuffle
		// to avoid using the unseeded global RNG
		g.bag = tilemapping.NewBag(g.letterDistribution, g.alph)
		g.bag.SetRNG(g.customRNG)
		g.bag.Shuffle()
	} else {
		// Normal path: MakeBag creates and shuffles with global RNG
		g.bag = g.letterDistribution.MakeBag()
	}
	// StartGame always hands the first turn to seat 0, so that is the seat that
	// draws from the back of the bag for the rest of a paired game.
	g.startingPlayerIdx = 0
	if g.pairedBag {
		g.bag.SetFixedOrder(true)
	}
	g.history = newHistory(g.players)
	// Deal out tiles
	for i := 0; i < g.NumPlayers(); i++ {

		err := g.drawFor(i, 7, g.players[i].placeholderRack)
		if err != nil {
			panic(err)
		}
		g.players[i].rack = tilemapping.NewRack(g.alph)
		g.players[i].setRackTiles(g.players[i].placeholderRack[:7], g.alph)
		g.players[i].resetScore()
	}
	g.history.LastKnownRacks = []string{
		g.RackLettersFor(0), g.RackLettersFor(1),
	}
	g.history.Lexicon = g.Lexicon().Name()
	g.history.Variant = string(g.rules.Variant())
	g.history.LetterDistribution = g.rules.LetterDistributionName()
	g.history.BoardLayout = g.rules.BoardName()
	g.playing = pb.PlayState_PLAYING
	g.history.PlayState = g.playing
	g.turnnum = 0
	g.scorelessTurns = 0
	g.lastScorelessTurns = 0
	g.onturn = 0
	g.lastWordsFormed = nil
}

// SeedBag sets up a seeded RNG for deterministic tile draws.
// This should be called before StartGame() to ensure the bag is seeded when created.
func (g *Game) SeedBag(seed [32]byte) {
	// Create a seeded RNG and store it
	g.customRNG = frand.NewCustom(seed[:], 0, 0)
	g.seed = seed
	if g.bag != nil {
		// StartGame builds a fresh bag and hands it this RNG, which covers the
		// usual case. A game rebuilt from history never starts, though -- the
		// inference engine makes one of those every turn -- so wire up whatever
		// bag is already here, or its draws would quietly stay on the global
		// source and nothing downstream could replay.
		g.bag.SetRNG(g.customRNG)
	}
}

// Seed returns the seed this game's bag was seeded with, or the zero value if
// SeedBag was never called. Callers that need their own deterministic
// randomness (a simulation, say) should derive it from this rather than borrow
// the game's RNG, whose stream has to stay tied to the tile draws alone.
func (g *Game) Seed() [32]byte {
	return g.seed
}

// SetUidFromSeed sets the game UID based on the seed for deterministic identification.
// Format: "seed:<base64_encoded_seed>"
func (g *Game) SetUidFromSeed(seed [32]byte) {
	// Use URL-safe encoding to avoid filesystem-unfriendly characters like / and +
	g.history.Uid = "seed:" + base64.RawURLEncoding.EncodeToString(seed[:])
}

func (g *Game) SetCrossSetGen(gen cross_set.Generator) {
	g.crossSetGen = gen
}

func (g *Game) CrossSetGen() cross_set.Generator {
	return g.crossSetGen
}

// ValidateMove validates the given move. It is meant to be used to validate
// user input games (perhaps from live play or GCGs). It does not check the
// validity of the words formed (unless the challenge rule is VOID),
// but it validates that the rules of the game are followed.
// It returns an array of `tilemapping.MachineWord`s formed, or an error if
// the play is not game legal.
func (g *Game) ValidateMove(m *move.Move) ([]tilemapping.MachineWord, error) {
	if g.playing == pb.PlayState_GAME_OVER {
		return nil, errors.New("cannot play a move on a game that is over")
	}
	if m.Action() == move.MoveTypeExchange {
		if g.playing == pb.PlayState_WAITING_FOR_FINAL_PASS {
			return nil, errors.New("you can only pass or challenge")
		}
		if g.exchangeLimit == 0 {
			// get rid of this when we're sure this can't ever happen.
			panic("unexpected exchange limit 0")
		}
		if g.bag.TilesRemaining() < g.exchangeLimit {
			return nil, fmt.Errorf("not allowed to exchange with fewer than %d tiles in the bag",
				g.exchangeLimit)
		}
		// Make sure we have the tiles we are trying to exchange.
		for _, t := range m.Tiles() {
			// Leave implicitly checks the tiles here.
			_, err := tilemapping.Leave(g.players[g.onturn].rack.TilesOn(), m.Tiles(), false)
			if err != nil {
				return nil, err
			}

			if !g.players[g.onturn].rack.Has(t) {
				return nil, fmt.Errorf("your play contained a tile not in your rack: %v",
					t.UserVisible(g.alph, false))
			}
		}
		// no error, all tiles are here.
		return nil, nil
	} else if m.Action() == move.MoveTypePass {
		// This is always valid.
		return nil, nil
	} else if m.Action() == move.MoveTypeChallenge {
		// This is always valid.
		return nil, nil
	} else if m.Action() == move.MoveTypeUnsuccessfulChallengePass {
		return nil, nil
	} else if m.Action() == move.MoveTypePlay {
		if g.playing == pb.PlayState_WAITING_FOR_FINAL_PASS {
			return nil, errors.New("you can only pass or challenge")
		}
		return g.validateTilePlayMove(m)
	} else {
		return nil, fmt.Errorf("move type %v is not user-inputtable", m.Action())
	}
}

func (g *Game) validateTilePlayMove(m *move.Move) ([]tilemapping.MachineWord, error) {
	if m.TilesPlayed() > RackTileLimit {
		return nil, errors.New("your play contained too many tiles")
	}
	// Check that our move actually uses the tiles on our rack.
	_, err := tilemapping.Leave(g.players[g.onturn].rack.TilesOn(), m.Tiles(), true)
	if err != nil {
		return nil, err
	}

	row, col, vert := m.CoordsAndVertical()
	err = g.Board().ErrorIfIllegalPlay(row, col, vert, m.Tiles())
	if err != nil {
		return nil, err
	}

	// The play is legal. What words does it form?
	formedWords, err := g.Board().FormedWords(m)
	if err != nil {
		return nil, err
	}
	if g.history != nil && g.history.ChallengeRule == pb.ChallengeRule_VOID {
		// Actually check the validity of the words.
		illegalWords := validateWords(g.lexicon, formedWords, g.rules.Variant())

		if len(illegalWords) > 0 {
			return nil, fmt.Errorf("the play contained invalid words: %v",
				strings.Join(illegalWords, ", "))
		}
	}
	return formedWords, nil
}

func (g *Game) endOfGameCalcs(onturn int, addToHistory bool) {
	unplayedPts := g.calculateRackPts(otherPlayer(onturn)) * 2

	g.players[onturn].points += unplayedPts
	if addToHistory {
		g.turnnum++ // since we're adding a new event.
		g.addEventToHistory(g.endRackEvt(onturn, unplayedPts))
	}
	// log.Debug().Int("onturn", onturn).Int("unplayedpts", unplayedPts).Interface("players", g.players).
	// 	Msg("endOfGameCalcs")
}

func (g *Game) SetMaxScorelessTurns(m int) {
	g.maxScorelessTurns = m
}

func (g *Game) SetScorelessTurns(n int) {
	g.lastScorelessTurns = g.scorelessTurns
	g.scorelessTurns = n
}

func (g *Game) SetEndgameMode(m bool) {
	if m {
		g.sturnsBackup = g.scorelessTurns
		// Set max scoreless turns to 2 in the endgame so we don't generate
		// unnecessary sequences of passes.
		// We must edit the current value of scoreless turns "relative" to max
		// so that the endgame solver doesn't think the game is over next turn
		// if there have been any scoreless turns.
		if g.scorelessTurns+1 >= g.maxScorelessTurns {
			g.scorelessTurns = 1
		} else {
			g.scorelessTurns = 0
		}
		g.maxScorelessTurns = 2
	} else {
		g.maxScorelessTurns = DefaultMaxScorelessTurns
		g.scorelessTurns = g.sturnsBackup
	}
}

// Convert the slice of MachineWord to user-visible, using the game's lexicon.
func convertToVisible(words []tilemapping.MachineWord,
	alph *tilemapping.TileMapping) []string {

	uvstrs := make([]string, len(words))
	for idx, w := range words {
		uvstrs[idx] = w.UserVisible(alph)
	}
	return uvstrs
}

// PlayMove plays a move on the board. This function is meant to be used
// by simulators as it implements a subset of possible moves, and by remote
// gameplay engines as much as possible.
// If the millis argument is passed in, it adds this value to the history
// as the time remaining for the user (when they played the move).
func (g *Game) PlayMove(m *move.Move, addToHistory bool, millis int) error {
	return g.playMove(m, addToHistory, millis, true)
}

// PlayMoveNoCrossSet is like PlayMove but skips cross-set recalculation.
// Use this when no move generation will happen from the resulting position
// (e.g. the last ply of a Monte Carlo simulation), so the cross-set work
// would be discarded by UnplayLastMove anyway.
func (g *Game) PlayMoveNoCrossSet(m *move.Move, addToHistory bool, millis int) error {
	return g.playMove(m, addToHistory, millis, false)
}

func (g *Game) playMove(m *move.Move, addToHistory bool, millis int, updateCrossSets bool) error {

	// We need to handle challenges separately.
	if m.Action() == move.MoveTypeChallenge {
		_, err := g.ChallengeEvent(0, 0)
		return err
	}

	if g.backupMode != NoBackup {
		g.backupState()
	}
	if addToHistory {
		// Also, validate that the move follows the rules.
		wordsFormed, err := g.ValidateMove(m)
		if err != nil {
			return err
		}
		g.lastWordsFormed = wordsFormed
	}

	switch m.Action() {
	case move.MoveTypePlay:
		g.board.PlayMove(m)
		if updateCrossSets {
			// Calculate cross-sets.
			g.crossSetGen.UpdateForMove(g.board, m)
		}
		score := m.Score()
		// no international rule counts a score of 0 as a scoreless turn
		// if it's from tiles being played on the board (like a blank next
		// to another blank) so always reset this.
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns = 0
		g.players[g.onturn].points += score
		g.players[g.onturn].turns += 1
		if m.TilesPlayed() == RackTileLimit {
			g.players[g.onturn].bingos++
		}
		drew := g.drawAtMostFor(g.onturn, m.TilesPlayed(), g.players[g.onturn].placeholderRack)
		copy(g.players[g.onturn].placeholderRack[drew:], []tilemapping.MachineLetter(m.Leave()))
		g.players[g.onturn].setRackTiles(g.players[g.onturn].placeholderRack[:drew+len(m.Leave())], g.alph)

		if addToHistory {
			evt := g.EventFromMove(m)
			evt.MillisRemaining = int32(millis)
			evt.WordsFormed = convertToVisible(g.lastWordsFormed, g.alph)
			g.history.LastKnownRacks[g.onturn] = g.RackLettersFor(g.onturn)
			g.addEventToHistory(evt)
		}

		if g.players[g.onturn].rack.NumTiles() == 0 {
			// make sure not in sim mode. sim mode (montecarlo, endgame, etc) does not
			// generate end-of-game passes.
			if g.backupMode != SimulationMode && g.history != nil && g.history.ChallengeRule != pb.ChallengeRule_VOID {
				// Basically, if the challenge rule is not void,
				// wait for the final pass (or challenge).
				g.playing = pb.PlayState_WAITING_FOR_FINAL_PASS
				g.history.PlayState = g.playing
				log.Trace().Msg("waiting for final pass... (commit pass)")
			} else {
				g.playing = pb.PlayState_GAME_OVER
				if addToHistory {
					g.history.PlayState = g.playing
				}
				g.endOfGameCalcs(g.onturn, addToHistory)
				if addToHistory {
					g.AddFinalScoresToHistory()
				}
			}
		}

	case move.MoveTypePass, move.MoveTypeUnsuccessfulChallengePass:
		if g.playing == pb.PlayState_GAME_OVER {
			log.Warn().Msg("adding a pass when game is already over")
		}
		// Add the pass first so it comes before the end rack bonus
		if addToHistory {
			evt := g.EventFromMove(m)
			evt.MillisRemaining = int32(millis)
			g.addEventToHistory(evt)
		}
		if g.playing == pb.PlayState_WAITING_FOR_FINAL_PASS {
			g.playing = pb.PlayState_GAME_OVER
			g.history.PlayState = g.playing
			log.Trace().Msg("waiting -> gameover transition")
			// Note that the player "on turn" changes here, as we created
			// a fake virtual turn on the pass. We need to calculate
			// the final score correctly.
			g.endOfGameCalcs((g.onturn+1)%2, addToHistory)
			if addToHistory {
				g.AddFinalScoresToHistory()
			}
		} else {
			// it's a regular pass
			g.lastScorelessTurns = g.scorelessTurns
			g.scorelessTurns++
			g.players[g.onturn].turns += 1
		}

	case move.MoveTypeExchange:
		err := g.exchangeFor(g.onturn, []tilemapping.MachineLetter(m.Tiles()), g.players[g.onturn].placeholderRack)
		if err != nil {
			return err
		}
		copy(g.players[g.onturn].placeholderRack[len(m.Tiles()):], []tilemapping.MachineLetter(m.Leave()))
		g.players[g.onturn].setRackTiles(g.players[g.onturn].placeholderRack[:len(m.Tiles())+len(m.Leave())], g.alph)
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns++
		g.players[g.onturn].turns += 1
		if addToHistory {
			evt := g.EventFromMove(m)
			evt.MillisRemaining = int32(millis)
			g.history.LastKnownRacks[g.onturn] = g.RackLettersFor(g.onturn)
			g.addEventToHistory(evt)
		}
	}

	gameEnded, err := g.handleConsecutiveScorelessTurns(addToHistory)
	if err != nil {
		return err
	}
	if !gameEnded {
		g.onturn = (g.onturn + 1) % len(g.players)
	}

	g.turnnum++

	// log.Debug().Interface("history", g.history).Int("onturn", g.onturn).Int("turnnum", g.turnnum).
	// 	Msg("newhist")
	return nil
}

// PlaySmallMove plays a SmallMove in the game. SmallMove can only be a pass
// or a tile move play right now. It is meant to be used for pre-endgames and
// endgames. It is meant for "simulation" mode as opposed to real play mode.
// A lot of this function is copied from PlayMove. We should try to unite
// those somehow.
func (g *Game) PlaySmallMove(m *tinymove.SmallMove) (
	*[board.MaxBoardDim]tilemapping.MachineLetter, error) {
	return g.playSmallMove(m, true)
}

// PlaySmallMoveNoCrossSet is like PlaySmallMove but skips cross-set
// recalculation. Use this when the resulting position will be immediately
// unplayed without generating any moves from it (e.g. at negamax leaf depth),
// so the cross-set work would be discarded by UnplayLastMove anyway.
func (g *Game) PlaySmallMoveNoCrossSet(m *tinymove.SmallMove) (
	*[board.MaxBoardDim]tilemapping.MachineLetter, error) {
	return g.playSmallMove(m, false)
}

// SetSmallMoveHook sets a function that PlaySmallMove and
// PlaySmallMoveNoCrossSet call with each move just before playing it (nil
// removes it). The endgame solver uses it to keep its incremental move lists
// in step with the game. Copies of the game do not inherit it.
func (g *Game) SetSmallMoveHook(f func(m *tinymove.SmallMove)) {
	g.smallMoveHook = f
}

// StateStackDepth is the number of moves on the backup stack: how many
// UnplayLastMove calls the game can take. Only meaningful in SimulationMode.
func (g *Game) StateStackDepth() int {
	return g.stackPtr
}

func (g *Game) playSmallMove(m *tinymove.SmallMove, updateCrossSets bool) (
	*[board.MaxBoardDim]tilemapping.MachineLetter, error) {

	if g.smallMoveHook != nil {
		g.smallMoveHook(m)
	}
	if g.backupMode != NoBackup {
		g.backupState()
	}
	if m.IsPass() {
		if g.playing == pb.PlayState_GAME_OVER {
			log.Warn().Msg("adding a pass when game is already over")
		}
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns++
		g.players[g.onturn].turns += 1
	} else {
		// It's a tile-play move.
		g.board.PlaySmallMove(m, &g.stripBackup, g.players[g.onturn].rack)
		if updateCrossSets {
			// Calculate cross-sets.
			g.crossSetGen.UpdateForSmallMove(g.board, m, &g.stripBackup)
		}
		score := int(m.Score())

		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns = 0
		g.players[g.onturn].points += score
		g.players[g.onturn].turns += 1
		if m.TilesPlayed() == RackTileLimit {
			g.players[g.onturn].bingos++
		}
		// XXX: assume we are only using this for endgames! Drawing doesn't work
		// right now.
		if g.players[g.onturn].rack.NumTiles() == 0 {
			g.playing = pb.PlayState_GAME_OVER
			g.endOfGameCalcs(g.onturn, false)
		}

	}

	gameEnded, err := g.handleConsecutiveScorelessTurns(false)
	if err != nil {
		return nil, err
	}
	if !gameEnded {
		g.onturn = (g.onturn + 1) % len(g.players)
	}

	g.turnnum++

	// log.Debug().Interface("history", g.history).Int("onturn", g.onturn).Int("turnnum", g.turnnum).
	// 	Msg("newhist")
	return &g.stripBackup, nil

}

// PlaySmallMoveWithDraw plays a SmallMove and draws replacement tiles from the
// bag into the rack. After board.PlaySmallMove the rack already holds the leave
// (played tiles were removed via rack.Take); we draw up to TilesPlayed() new
// tiles and add them with rack.Add — zero heap allocations.
func (g *Game) PlaySmallMoveWithDraw(m *tinymove.SmallMove) (
	*[board.MaxBoardDim]tilemapping.MachineLetter, error) {

	if g.backupMode != NoBackup {
		g.backupState()
	}
	if m.IsPass() {
		if g.playing == pb.PlayState_GAME_OVER {
			log.Warn().Msg("adding a pass when game is already over")
		}
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns++
		g.players[g.onturn].turns += 1
	} else {
		g.board.PlaySmallMove(m, &g.stripBackup, g.players[g.onturn].rack)
		g.crossSetGen.UpdateForSmallMove(g.board, m, &g.stripBackup)
		score := int(m.Score())

		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns = 0
		g.players[g.onturn].points += score
		g.players[g.onturn].turns += 1
		if m.TilesPlayed() == RackTileLimit {
			g.players[g.onturn].bingos++
		}

		// Draw replacement tiles from the bag directly into the rack.
		// placeholderRack is a pre-allocated scratch buffer; Add is zero-alloc.
		drew := g.drawAtMostFor(g.onturn, int(m.TilesPlayed()), g.players[g.onturn].placeholderRack)
		for i := 0; i < drew; i++ {
			g.players[g.onturn].rack.Add(g.players[g.onturn].placeholderRack[i])
		}

		if g.players[g.onturn].rack.NumTiles() == 0 {
			g.playing = pb.PlayState_GAME_OVER
			g.endOfGameCalcs(g.onturn, false)
		}
	}

	gameEnded, err := g.handleConsecutiveScorelessTurns(false)
	if err != nil {
		return nil, err
	}
	if !gameEnded {
		g.onturn = (g.onturn + 1) % len(g.players)
	}

	g.turnnum++

	return &g.stripBackup, nil
}

// AddFinalScoresToHistory adds the final scores and winner to the history.
func (g *Game) AddFinalScoresToHistory() {
	g.history.FinalScores = make([]int32, len(g.players))
	for pidx, p := range g.players {
		g.history.FinalScores[pidx] = int32(p.points)
	}
	if g.history.FinalScores[0] > g.history.FinalScores[1] {
		g.history.Winner = 0
	} else if g.history.FinalScores[0] < g.history.FinalScores[1] {
		g.history.Winner = 1
	} else {
		g.history.Winner = -1
	}
	log.Debug().Interface("finalscores", g.history.FinalScores).Msg("added-final-scores")
}

func (g *Game) handleConsecutiveScorelessTurns(addToHistory bool) (bool, error) {
	var ended bool
	if g.scorelessTurns == g.maxScorelessTurns {
		ended = true
		g.playing = pb.PlayState_GAME_OVER
		if addToHistory {
			g.history.PlayState = g.playing
		}
		pts := g.calculateRackPts(g.onturn)
		g.players[g.onturn].points -= pts
		if addToHistory {
			penaltyEvt := g.endRackPenaltyEvt(pts)
			g.turnnum++

			g.addEventToHistory(penaltyEvt)
		}
		g.onturn = (g.onturn + 1) % len(g.players)
		pts = g.calculateRackPts(g.onturn)
		g.players[g.onturn].points -= pts
		if addToHistory {
			penaltyEvt := g.endRackPenaltyEvt(pts)
			g.turnnum++

			g.addEventToHistory(penaltyEvt)
			g.AddFinalScoresToHistory()
		}
	}
	return ended, nil
}

// PlayScoringMove plays a move on a board that is described by the
// coordinates and word only. It returns the move.
func (g *Game) PlayScoringMove(coords, word string, addToHistory bool) (*move.Move, error) {
	playerid := g.onturn
	rack := g.RackFor(playerid).String()

	m, err := g.CreateAndScorePlacementMove(coords, word, rack, false)
	if err != nil {
		log.Error().Msgf("Trying to create and score move, err was %v", err)
		return nil, err
	}
	// Actually make the play on the board:
	err = g.PlayMove(m, addToHistory, 0)
	return m, err
}

// CreateAndScorePlacementMove creates a *move.Move from the coords and
// given tiles. It scores the move, calculates the leave, etc. This should
// be used when a person is interacting with the interface.
func (g *Game) CreateAndScorePlacementMove(coords string, tiles string, rack string, transpose bool) (*move.Move, error) {

	row, col, vertical := move.FromBoardGameCoords(coords, transpose)

	// convert tiles to MachineWord
	mw, err := tilemapping.ToMachineWord(tiles, g.alph)
	if err != nil {
		return nil, err
	}
	rackmw, err := tilemapping.ToMachineWord(rack, g.alph)
	if err != nil {
		return nil, err
	}

	err = modifyForPlaythrough(mw, g.board, vertical, row, col)
	if err != nil {
		return nil, err
	}

	leavemw, err := tilemapping.Leave(rackmw, mw, true)
	if err != nil {
		return nil, err
	}
	err = g.Board().ErrorIfIllegalPlay(row, col, vertical, mw)
	if err != nil {
		return nil, err
	}
	// Notes: the cross direction is in the opposite direction that the
	// play is actually in. Additionally, we transpose the board if
	// the play is vertical, due to how the scoring routine works.
	// We transpose it back at the end.
	crossDir := board.VerticalDirection
	if vertical {
		crossDir = board.HorizontalDirection
		row, col = col, row
		g.Board().Transpose()
	}
	tilesPlayed := len(rackmw) - len(leavemw)

	// ScoreWord assumes the play is always horizontal, so we have to
	// do the transpositions beforehand.
	score := g.Board().ScoreWord(mw, row, col, tilesPlayed,
		crossDir, g.bag.LetterDistribution())
	// reset row, col back for the actual creation of the play.
	if vertical {
		row, col = col, row
		g.Board().Transpose()
	}
	m := move.NewScoringMove(score, mw, leavemw, vertical, tilesPlayed,
		g.alph, row, col)
	return m, nil

}

func (g *Game) calculateRackPts(onturn int) int {
	rack := g.players[onturn].rack
	return rack.ScoreOn(g.bag.LetterDistribution())
}

func otherPlayer(idx int) int {
	return (idx + 1) % 2
}

func (g *Game) AddNote(note string) error {
	if g.history == nil {
		return errors.New("nil history")
	}
	evtNum := g.turnnum - 1
	if evtNum < 0 {
		return errors.New("event number is negative")
	}
	g.history.Events[evtNum].Note = note
	return nil
}

func (g *Game) PlayToTurn(turnnum int) error {
	log.Debug().Int("turnnum", turnnum).Msg("playing to turn")
	if turnnum < 0 || turnnum > len(g.history.Events) {
		return fmt.Errorf("game has %v turns, you have chosen a turn outside the range",
			len(g.history.Events))
	}
	if g.board == nil {
		return fmt.Errorf("board does not exist")
	}
	if g.bag == nil {
		return fmt.Errorf("bag has not been initialized; need to start game")
	}

	g.board.Clear()
	g.bag.Refill()
	g.players.resetScore()
	g.players.resetRacks()
	g.turnnum = 0
	g.onturn = 0
	g.playing = pb.PlayState_PLAYING
	g.history.PlayState = g.playing
	var t int

	// Set backup mode to interactive gameplay mode so that we always have
	// a backup available while playing through the events.
	oldbackupMode := g.backupMode
	g.SetBackupMode(InteractiveGameplayMode)
	g.SetStateStackLength(1)
	for t = 0; t < turnnum; t++ {
		err := g.PlayTurn(t)
		if err != nil {
			return err
		}
		// g.onturn will get rewritten in the next iteration
		g.onturn = (g.onturn + 1) % 2
		log.Trace().Int("turn", t).Msg("played turn")
	}
	g.SetBackupMode(oldbackupMode)

	if t >= len(g.history.Events) {
		if len(g.history.LastKnownRacks[0]) > 0 && len(g.history.LastKnownRacks[1]) > 0 {
			g.SetRacksForBoth([]*tilemapping.Rack{
				tilemapping.RackFromString(g.history.LastKnownRacks[0], g.alph),
				tilemapping.RackFromString(g.history.LastKnownRacks[1], g.alph),
			})
		} else if len(g.history.LastKnownRacks[0]) > 0 {
			// Rack1 but not rack2
			err := g.SetRackFor(0, tilemapping.RackFromString(g.history.LastKnownRacks[0], g.alph))
			if err != nil {
				return err
			}
		} else if len(g.history.LastKnownRacks[1]) > 0 {
			// Rack2 but not rack1
			err := g.SetRackFor(1, tilemapping.RackFromString(g.history.LastKnownRacks[1], g.alph))
			if err != nil {
				return err
			}
		} else {
			// They're both blank.
			// We don't have a recorded rack, so set it to a random one.
			g.SetRandomRack(g.onturn, nil)
		}

		log.Debug().Str("r0", g.players[0].rackLetters()).Str("r1", g.players[1].rackLetters()).Msg("PlayToTurn-set-racks")

	} else {
		// playTurn should have refilled the rack of the relevant player,
		// who was on turn.
		// So set the currently on turn's rack to whatever is in the history.
		log.Trace().Int("turn", t).Msg("setting rack from turn")
		switch g.history.Events[t].Type {
		case pb.GameEvent_TILE_PLACEMENT_MOVE, pb.GameEvent_EXCHANGE:
			err := g.SetRackFor(g.onturn, tilemapping.RackFromString(
				g.history.Events[t].Rack, g.alph))
			if err != nil {
				return err
			}
		case pb.GameEvent_PHONY_TILES_RETURNED,
			pb.GameEvent_CHALLENGE_BONUS,
			pb.GameEvent_END_RACK_PTS:
			// In this case, g.onturn shouldn't actually change, so just ignore
		case pb.GameEvent_PASS, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
			err := g.setRecordedRack(g.onturn, g.history.Events[t].Rack)
			if err != nil {
				return err
			}
		default:
			// do the same as in the first case for now?
			err := g.SetRackFor(g.onturn, tilemapping.RackFromString(
				g.history.Events[t].Rack, g.alph))
			if err != nil {
				return err
			}
		}
	}

	for _, p := range g.players {
		if p.rack.NumTiles() == 0 {
			log.Debug().Msgf("Player %v has no tiles, game might be over.", p)
			if len(g.history.FinalScores) == 0 {
				// This game has never ended before, so it must not have gotten
				// past this "final pass" state.
				log.Debug().Msg("restoring waiting for final pass state")
				g.playing = pb.PlayState_WAITING_FOR_FINAL_PASS
			} else {
				g.playing = pb.PlayState_GAME_OVER
			}
			g.history.PlayState = g.playing

			break
		}
	}
	return nil
}

// PlayLatestEvent "plays" the latest event on the board. This is used for
// replaying a game from a GCG.
func (g *Game) PlayLatestEvent() error {
	return g.PlayTurn(len(g.history.Events) - 1)
}

func (g *Game) PlayTurn(t int) error {
	// XXX: This function is pretty similar to PlayMove above. It has a
	// subset of the functionality as it's designed to replay an already
	// recorded turn on the board.
	evt := g.history.Events[t]
	log.Trace().Int("event-type", int(evt.Type)).Int("turn", t).Msg("playTurn")
	g.onturn = int(evt.PlayerIndex)
	m, err := MoveFromEvent(evt, g.alph, g.board)
	if err != nil {
		return err
	}
	log.Trace().Int("movetype", int(m.Action())).Msg("move-action")
	switch m.Action() {
	case move.MoveTypePlay:
		// Set the rack for the user on turn to the rack in the history.
		err := g.SetRackFor(g.onturn, tilemapping.RackFromString(evt.Rack, g.alph))
		if err != nil {
			return err
		}
		// We validate tile play moves only.
		wordsFormed, err := g.ValidateMove(m)
		if err != nil {
			return err
		}

		g.lastWordsFormed = wordsFormed
		// We back up the board and bag since there's a possibility
		// this play will have to be taken back, if it's a challenged phony.
		g.backupState()

		g.board.PlayMove(m)
		g.crossSetGen.UpdateForMove(g.board, m)
		g.players[g.onturn].points += m.Score()
		if m.TilesPlayed() == RackTileLimit {
			g.players[g.onturn].bingos++
		}
		evt.WordsFormed = convertToVisible(g.lastWordsFormed, g.alph)
		// Note that what we draw here (and in exchange, below) may not
		// be what was recorded. That's ok -- we always set the rack
		// at the beginning to whatever was recorded. Drawing like
		// normal, though, ensures we don't have to reconcile any
		// tiles with the bag.
		if cap(g.players[g.onturn].placeholderRack) < m.TilesPlayed()+len(m.Leave()) {
			g.players[g.onturn].placeholderRack = make([]tilemapping.MachineLetter, m.TilesPlayed()+len(m.Leave()))
		}
		drew := g.bag.DrawAtMost(m.TilesPlayed(), g.players[g.onturn].placeholderRack)
		copy(g.players[g.onturn].placeholderRack[drew:], []tilemapping.MachineLetter(m.Leave()))
		g.players[g.onturn].setRackTiles(g.players[g.onturn].placeholderRack[:drew+len(m.Leave())], g.alph)
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns = 0
		// Don't check game end logic here, as we assume we have the
		// right event for that (move.MoveTypeEndgameTiles for example).
	case move.MoveTypePhonyTilesReturned:
		// Unplaying the last move restores the state as it was prior
		// to the phony being played.
		g.UnplayLastMove()
		g.lastWordsFormed = nil
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns++

	case move.MoveTypeChallengeBonus, move.MoveTypeEndgameTiles,
		move.MoveTypeLostTileScore, move.MoveTypeLostScoreOnTime:

		// The score should already have the proper sign at creation time.
		g.players[g.onturn].points += m.Score()
		g.lastWordsFormed = nil // prevent another +5 on app restart

	case move.MoveTypeExchange:
		// Set the rack for the user on turn to the rack in the history.
		err := g.SetRackFor(g.onturn, tilemapping.RackFromString(evt.Rack, g.alph))
		if err != nil {
			return err
		}
		err = g.bag.Exchange([]tilemapping.MachineLetter(m.Tiles()), g.players[g.onturn].placeholderRack)
		if err != nil {
			panic(err)
		}
		copy(g.players[g.onturn].placeholderRack[len(m.Tiles()):], []tilemapping.MachineLetter(m.Leave()))
		g.players[g.onturn].setRackTiles(g.players[g.onturn].placeholderRack[:len(m.Tiles())+len(m.Leave())], g.alph)
		g.players[g.onturn].turns += 1
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns++

	case move.MoveTypePass, move.MoveTypeUnsuccessfulChallengePass:
		err := g.setRecordedRack(g.onturn, evt.Rack)
		if err != nil {
			return err
		}
		g.lastScorelessTurns = g.scorelessTurns
		g.scorelessTurns++

	default:
		// Nothing

	}

	g.turnnum++
	return nil
}

// SetRackFor sets the player's current rack. It throws an error if
// the rack is impossible to set from the current unseen tiles. It
// puts tiles back from opponent racks and our own racks, then sets the rack,
// and finally redraws for opponent.
func (g *Game) SetRackFor(playerIdx int, rack *tilemapping.Rack) error {
	// Put our tiles back in the bag, as well as our opponent's tiles.
	g.ThrowRacksIn()
	// Check if we can actually set our rack now that these tiles are in the
	// bag.
	log.Trace().Str("rack", rack.TilesOn().UserVisible(g.alph)).Msg("removing from bag")
	err := g.bag.RemoveTiles(rack.TilesOn())
	if err != nil {
		log.Error().Msgf("Unable to set rack for: %v", err)
		return err
	}

	// success; set our rack
	g.players[playerIdx].rack = rack
	// And redraw a random rack for opponent.
	g.SetRandomRack(otherPlayer(playerIdx), nil)

	return nil
}

// setRecordedRack sets the player's rack to the one a turn records. A pass
// can be recorded without its rack (an annotator may not know it). The player
// then gets a random rack, as at the end of a game whose racks are unknown;
// an empty one would read as their having gone out.
func (g *Game) setRecordedRack(playerIdx int, rack string) error {
	if rack != "" {
		return g.SetRackFor(playerIdx, tilemapping.RackFromString(rack, g.alph))
	}
	// As SetRackFor does, but drawing this player's rack too.
	g.ThrowRacksIn()
	g.SetRandomRack(playerIdx, nil)
	g.SetRandomRack(otherPlayer(playerIdx), nil)
	return nil
}

// SetRackForOnly is like SetRackFor, but it doesn't redraw random racks for
// opponent, or throw racks in. It assumes these tasks have already been done,
// or will be done properly.
func (g *Game) SetRackForOnly(playerIdx int, rack *tilemapping.Rack) error {
	err := g.bag.RemoveTiles(rack.TilesOn())
	if err != nil {
		log.Error().Msgf("Unable to set rack (only): %v", err)
		return err
	}
	// success; set our rack
	g.players[playerIdx].rack = rack
	return nil
}

// SetRacksForBoth sets both racks at the same time.
func (g *Game) SetRacksForBoth(racks []*tilemapping.Rack) error {
	g.ThrowRacksIn()
	for _, rack := range racks {
		err := g.bag.RemoveTiles(rack.TilesOn())
		if err != nil {
			log.Error().Msgf("both: Unable to set rack: %v", err)
			return err
		}
	}
	for idx, player := range g.players {
		player.rack = racks[idx]
	}
	if g.history != nil {
		g.history.LastKnownRacks[0] = g.RackLettersFor(0)
		g.history.LastKnownRacks[1] = g.RackLettersFor(1)
	}
	return nil
}

// ThrowRacksIn throws both players' racks back in the bag.
func (g *Game) ThrowRacksIn() {
	for _, p := range g.players {
		p.throwRackIn(g.bag)
	}
}

func (g *Game) ThrowRacksInFor(pidx int) {
	g.players[pidx].throwRackIn(g.bag)
}

// SetRandomRack sets the player's  rack to a random rack drawn from the bag.
// It tosses the current rack back in first. This is used for simulations.
// If a second argument (knownRack) is provided, the randomRack will contain
// the known rack. Any extra drawn tiles are returned as well, in this case.
func (g *Game) SetRandomRack(playerIdx int, knownRack []tilemapping.MachineLetter) ([]tilemapping.MachineLetter, error) {
	n := g.RackFor(playerIdx).NoAllocTilesOn(g.players[1-playerIdx].placeholderRack)
	var extraDrawn []tilemapping.MachineLetter
	if len(knownRack) == 0 {
		// we're using the other player's rack as a placeholder. This is ugly.
		ndrawn := g.bag.Redraw(g.players[1-playerIdx].placeholderRack[:n],
			g.players[playerIdx].placeholderRack)
		// note that ndrawn does not need to match n
		g.players[playerIdx].setRackTiles(g.players[playerIdx].placeholderRack[:ndrawn], g.alph)
	} else {
		// we're using the other player's rack as a placeholder. This is ugly!
		g.bag.PutBack(g.players[1-playerIdx].placeholderRack[:n])
		err := g.bag.RemoveTiles(knownRack)
		if err != nil {
			// if there is an error we need to undo the PutBack!
			fixerr := g.bag.RemoveTiles(g.players[1-playerIdx].placeholderRack[:n])
			if fixerr != nil {
				panic(fixerr)
			}
			return nil, err
		}
		// In case we didn't have a full rack.
		nTilesToDraw := lo.Max([]int{n, RackTileLimit}) - len(knownRack)

		copy(g.players[1-playerIdx].placeholderRack, knownRack)
		ndrawn := g.bag.DrawAtMost(nTilesToDraw, g.players[1-playerIdx].placeholderRack[len(knownRack):])
		g.players[playerIdx].setRackTiles(g.players[1-playerIdx].placeholderRack[:len(knownRack)+ndrawn], g.alph)
		extraDrawn = g.players[1-playerIdx].placeholderRack[len(knownRack) : len(knownRack)+ndrawn]
	}
	// log.Debug().Int("player", playerIdx).Str("newrack", g.players[playerIdx].rackLetters).
	// 	Msg("set random rack")
	return extraDrawn, nil
}

// SetRandomRackSeeded is SetRandomRack with the draw made from rng, and made
// the same for the same rng whatever order the bag's tiles and the player's
// old rack were in: the old rack goes back, the bag is put in a fixed order,
// and only then are the tiles drawn. Two copies of a position given equal
// sources therefore deal the same rack, which is what lets a sim roll its
// plays out against common luck. The bag keeps rng for its later draws.
func (g *Game) SetRandomRackSeeded(playerIdx int, knownRack []tilemapping.MachineLetter, rng *frand.RNG) error {
	return g.setRandomRackSeeded(playerIdx, knownRack, rng, 0)
}

// SetRandomRackCycled is SetRandomRackSeeded with no known tiles and the
// unseen tiles' order, once shuffled, moved round by rotation racks. Rotation
// 0 is SetRandomRackSeeded. Over the rotations 0 to
// BagCycleRotations-1 of one rng, every unseen tile starts on the player's
// rack once (some twice, when the tiles do not divide into racks), so the
// mean of their results has less of the luck of the draw in it than as many
// independent deals. The bag has to be in fixed-order mode, as a sim's is.
func (g *Game) SetRandomRackCycled(playerIdx int, rng *frand.RNG, rotation int) error {
	return g.setRandomRackSeeded(playerIdx, nil, rng, rotation)
}

// BagCycleRotations is how many rotations of the unseen tiles (the bag and
// the player's rack) it takes for each to start on the player's rack.
func (g *Game) BagCycleRotations(playerIdx int) int {
	unseen := g.bag.TilesRemaining() + int(g.RackFor(playerIdx).NumTiles())
	if unseen <= RackTileLimit {
		return 1
	}
	return (unseen + RackTileLimit - 1) / RackTileLimit
}

func (g *Game) setRandomRackSeeded(playerIdx int, knownRack []tilemapping.MachineLetter, rng *frand.RNG, rotation int) error {
	other := g.players[1-playerIdx].placeholderRack
	n := g.RackFor(playerIdx).NoAllocTilesOn(other)
	g.bag.PutBack(other[:n])
	slices.Sort(g.bag.Tiles())
	g.bag.SetRNG(rng)
	// A bag in fixed-order mode (a sim's) hands out its tiles from the end
	// as they lie, so the order has to come from rng here.
	g.bag.Shuffle()
	if rotation > 0 {
		// Move the order round to the right, so that the tiles drawn first
		// are the ones rotation racks before the end.
		tiles := g.bag.Tiles()
		if k := rotation * RackTileLimit % max(len(tiles), 1); k > 0 {
			slices.Reverse(tiles)
			slices.Reverse(tiles[:k])
			slices.Reverse(tiles[k:])
		}
	}
	if len(knownRack) == 0 {
		ndrawn := g.bag.DrawAtMost(RackTileLimit, g.players[playerIdx].placeholderRack)
		g.players[playerIdx].setRackTiles(g.players[playerIdx].placeholderRack[:ndrawn], g.alph)
		return nil
	}
	if err := g.bag.RemoveTiles(knownRack); err != nil {
		// Undo the PutBack: the player keeps the rack it had.
		if fixerr := g.bag.RemoveTiles(other[:n]); fixerr != nil {
			panic(fixerr)
		}
		return err
	}
	// RemoveTiles rebuilds the bag's tiles and shuffles them with rng, which
	// is as good an order as the sorted one: it depends only on rng.
	nTilesToDraw := max(n, RackTileLimit) - len(knownRack)
	copy(other, knownRack)
	ndrawn := g.bag.DrawAtMost(nTilesToDraw, other[len(knownRack):])
	g.players[playerIdx].setRackTiles(other[:len(knownRack)+ndrawn], g.alph)
	return nil
}

// RackFor returns the rack for the player with the passed-in index
func (g *Game) RackFor(playerIdx int) *tilemapping.Rack {
	return g.players[playerIdx].rack
}

// RackLettersFor returns a user-visible representation of the player's rack letters
func (g *Game) RackLettersFor(playerIdx int) string {
	return g.RackFor(playerIdx).String()
}

// PointsFor returns the number of points for the given player
func (g *Game) PointsFor(playerIdx int) int {
	return g.players[playerIdx].points
}

func (g *Game) PointsForNick(nick string) int {
	for i := range g.players {
		if g.players[i].Nickname == nick {
			return g.players[i].points
		}
	}
	return 0
}

func (g *Game) BingosForNick(nick string) int {
	for i := range g.players {
		if g.players[i].Nickname == nick {
			return g.players[i].bingos
		}
	}
	return 0
}

func (g *Game) TurnsForNick(nick string) int {
	for i := range g.players {
		if g.players[i].Nickname == nick {
			return g.players[i].turns
		}
	}
	return 0
}

func (g *Game) SpreadFor(playerIdx int) int {
	return g.PointsFor(playerIdx) - g.PointsFor(otherPlayer(playerIdx))
}

// NumPlayers is always 2.
func (g *Game) NumPlayers() int {
	return 2
}

// Bag returns the current bag
func (g *Game) Bag() *tilemapping.Bag {
	return g.bag
}

// Board returns the current board state.
func (g *Game) Board() *board.GameBoard {
	return g.board
}

func (g *Game) SetBoard(b *board.GameBoard) {
	g.board = b
}

func (g *Game) Turn() int {
	return g.turnnum
}

func (g *Game) Uid() string {
	return g.history.Uid
}

func (g *Game) Playing() pb.PlayState {
	return g.playing
}

func (g *Game) SetPlaying(s pb.PlayState) {
	g.playing = s
}

func (g *Game) PlayerOnTurn() int {
	return g.onturn
}

func (g *Game) NextPlayer() int {
	return (g.onturn + 1) % g.NumPlayers()
}

func (g *Game) NickOnTurn() string {
	return g.players[g.onturn].Nickname
}

func (g *Game) PlayerIDOnTurn() string {
	return g.players[g.onturn].UserId
}

func (g *Game) SetPlayerOnTurn(onTurn int) {
	g.onturn = onTurn
}

func (g *Game) SetPointsFor(player, pts int) {
	g.players[player].points = pts
}

func (g *Game) Alphabet() *tilemapping.TileMapping {
	return g.alph
}

func (g *Game) CurrentSpread() int {
	return g.PointsFor(g.onturn) - g.PointsFor((g.onturn+1)%2)
}

func (g *Game) History() *pb.GameHistory {
	return g.history
}

func (g *Game) SetHistory(h *pb.GameHistory) {
	g.history = h
}

func (g *Game) FirstPlayer() *pb.PlayerInfo {
	return &g.players[0].PlayerInfo
}

func (g *Game) RecalculateBoard() {
	// Recalculate cross-sets and anchors for move generator
	g.crossSetGen.GenerateAll(g.board)
	g.board.UpdateAllAnchors()
}

func (g *Game) ScorelessTurns() int {
	return g.scorelessTurns
}

func (g *Game) LastScorelessTurns() int {
	return g.lastScorelessTurns
}

func (g *Game) ExchangeLimit() int {
	return g.exchangeLimit
}

// ToCGP converts the game to a CGP string. See cgp directory.
func (g *Game) ToCGP(formatForBot bool) string {
	fen := g.board.ToFEN(g.alph)
	ourRack := g.curPlayer().rack.TilesOn().UserVisible(g.alph)
	theirRack := g.oppPlayer().rack.TilesOn().UserVisible(g.alph)
	ourScore := g.curPlayer().points
	theirScore := g.oppPlayer().points
	zeroPt := g.scorelessTurns
	lex := g.lexicon.Name()
	ld := ""
	if g.history != nil {
		ld = g.history.LetterDistribution
	}
	lastMove := ""
	if formatForBot {
		// The bot knows of the opponent's rack only what it saw: the tiles
		// of a phony of theirs it challenged off, less those played since.
		theirRack = tilemapping.MachineWord(g.knownOppTiles()).UserVisible(g.alph)
		lastMove = g.lastMoveCGP()
	}

	cgp := fmt.Sprintf("%s %s/%s %d/%d %d lex %s;",
		fen, ourRack, theirRack, ourScore, theirScore, zeroPt, lex)
	if ld != "" {
		cgp += fmt.Sprintf(" ld %s;", ld)
	}
	// The variant and the board, when not the classic game's: a reader
	// (the bot Lambda, an engine) takes a CGP without them for one.
	if v := g.rules.Variant(); v != "" && v != VarClassic {
		cgp += fmt.Sprintf(" var %s;", v)
	}
	if b := g.rules.BoardName(); b != "" && b != board.CrosswordGameLayout {
		cgp += fmt.Sprintf(" bdn %s;", b)
	}
	if lastMove != "" {
		// The move that led here, for a bot that reads what the opponent
		// kept.
		cgp += fmt.Sprintf(" lm %s;", lastMove)
	}

	return cgp
}
