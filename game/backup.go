package game

import (
	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/board"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"google.golang.org/protobuf/proto"
)

type BackupMode int

const (
	// NoBackup never backs the game up, so no move can be taken back.
	NoBackup BackupMode = iota
	// InteractiveGameplayMode backs the game up before each move, so that a
	// move challenged off can be taken back (UnplayLastMove).
	InteractiveGameplayMode
)

// stateBackup is what a move changes in a Game, saved before it is played.
type stateBackup struct {
	board          *board.GameBoard
	bag            *tilemapping.Bag
	playing        pb.PlayState
	scorelessTurns int
	players        playerStates
}

func (g *Game) SetBackupMode(m BackupMode) {
	g.backupMode = m
}

// backupState saves the state before a move.
func (g *Game) backupState() {
	if g.backup == nil {
		g.backup = &stateBackup{
			board:   g.board.Copy(),
			bag:     g.bag.Copy(),
			players: copyPlayers(g.players),
		}
	} else {
		g.backup.board.CopyFrom(g.board)
		g.backup.bag.CopyFrom(g.bag)
		g.backup.players.copyFrom(g.players)
	}
	g.backup.playing = g.playing
	g.backup.scorelessTurns = g.scorelessTurns
}

func copyPlayers(ps playerStates) playerStates {
	// Make a deep copy of the player slice.
	p := make([]*playerState, len(ps))
	for idx, porig := range ps {
		p[idx] = &playerState{
			PlayerInfo: pb.PlayerInfo{
				Nickname: porig.Nickname,
				RealName: porig.RealName,
			},
			points: porig.points,
			bingos: porig.bingos,
			turns:  porig.turns,
			rack:   porig.rack.Copy(),
			// Just need to allocate, no need to actually copy it.
			placeholderRack: make([]tilemapping.MachineLetter, len(porig.placeholderRack)),
		}
	}
	return p
}

func (ps *playerStates) copyFrom(other playerStates) {
	for idx := range other {
		// Note: this ugly pointer nonsense is purely to make this as fast
		// as possible and avoid allocations.
		(*ps)[idx].rack.CopyFrom(other[idx].rack)
		(*ps)[idx].Nickname = other[idx].Nickname
		(*ps)[idx].RealName = other[idx].RealName
		// XXX: Do I have to copy all the other auto-generated protobuf nonsense fields?
		(*ps)[idx].points = other[idx].points
		(*ps)[idx].bingos = other[idx].bingos
		(*ps)[idx].turns = other[idx].turns
	}
}

// UnplayLastMove takes back the last move: the game is as it was before
// it, but for the turn number and who is on turn, which a move challenged
// off leaves as they are.
func (g *Game) UnplayLastMove() {
	b := g.backup
	g.board.CopyFrom(b.board)
	g.bag.CopyFrom(b.bag)
	g.playing = b.playing
	g.players.copyFrom(b.players)
	g.scorelessTurns = b.scorelessTurns
}

// Copy creates a deep copy of Game for the most part. The lexicon and
// alphabet are not deep-copied because these are not expected to change.
// The history is not copied because this only changes with the main Game,
// and not these copies.
func (g *Game) Copy() *Game {
	copy := &Game{
		config:             g.config,
		onturn:             g.onturn,
		turnnum:            g.turnnum,
		board:              g.board.Copy(),
		bag:                g.bag.Copy(),
		lexicon:            g.lexicon,
		alph:               g.alph,
		playing:            g.playing,
		scorelessTurns:     g.scorelessTurns,
		maxScorelessTurns:  g.maxScorelessTurns,
		exchangeLimit:      g.exchangeLimit,
		players:            copyPlayers(g.players),
		rules:              g.rules,
		seed:               g.seed,
		startingPlayerIdx:  g.startingPlayerIdx,
		letterDistribution: g.letterDistribution,
		start:              g.start,
	}
	// A copy is never itself a paired game, so the copied bag must not come
	// out of here still locked into the original's fixed tile order.
	if g.pairedBag {
		copy.bag.SetFixedOrder(false)
	}
	return copy
}

// CopyWithHistory creates a deep copy of Game including a deep copy of the history.
// This is specifically for the variation system where each variation needs its own
// independent history. Use Copy() for performance-critical paths like simulations.
func (g *Game) CopyWithHistory() *Game {
	copy := g.Copy()

	// Deep copy the history so variations don't share the same history object
	if g.history != nil {
		copy.history = proto.Clone(g.history).(*pb.GameHistory)
	}

	return copy
}
