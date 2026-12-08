package session

import (
	"hash/fnv"
	"math/rand/v2"
	"slices"
	"strconv"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// A record knows only some of a rack's tiles: those typed, those a move
// was made from, and what a move left (a play's or an exchange's leave, a
// passed rack, a phony's tiles taken back). The tiles a player draws stay
// unseen. The record never holds tiles nobody typed. To show a position
// and search it, At tops each rack up to a full one with tiles drawn at
// random from those no rack is known to hold: the same draw each time the
// position is shown, as long as what's known doesn't change. Both players
// are treated alike.

// Known is the tiles known to be on a player's rack at a turn: the rack
// the record gives them there, else what their last move before it left
// them ("" if nothing).
func (s *Session) Known(turn, player int) string {
	if r := s.RecordedRack(turn, player); r != "" {
		return r
	}
	evts := s.lines.cur.history.Events
	return lastKnown(evts[:min(turn, len(evts))], player, s.rules.LetterDistribution().TileMapping())
}

// lastKnown is what a player's last move among evts left on their rack, as
// far as the record knows it, and whether they made one.
func lastKnown(evts []*pb.GameEvent, player int, alph *tilemapping.TileMapping) string {
	r, _ := lastKnownOf(evts, player, alph)
	return r
}

func lastKnownOf(evts []*pb.GameEvent, player int, alph *tilemapping.TileMapping) (string, bool) {
	for i := len(evts) - 1; i >= 0; i-- {
		e := evts[i]
		if int(e.PlayerIndex) != player {
			continue
		}
		var removed string
		play := false
		switch e.Type {
		case pb.GameEvent_PHONY_TILES_RETURNED, pb.GameEvent_PASS, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
			// The rack kept (a phony's event holds the rack it was made
			// from).
			return e.Rack, true
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			removed, play = e.PlayedTiles, true
		case pb.GameEvent_EXCHANGE:
			removed = e.Exchanged
		default:
			// A challenge's bonus, the end's rack points, a time penalty:
			// the rack is as the move before left it.
			continue
		}
		if e.Rack == "" {
			return "", true
		}
		rack, err := tilemapping.ToMachineLetters(e.Rack, alph)
		if err != nil {
			return "", true
		}
		tiles, err := tilemapping.ToMachineLetters(removed, alph)
		if err != nil {
			return "", true
		}
		leave, err := tilemapping.Leave(rack, tiles, play)
		if err != nil {
			return "", true
		}
		return tilemapping.MachineWord(leave).UserVisible(alph), true
	}
	return "", false
}

// rackSizes is how many tiles each player holds after evts, offBoard
// tiles not being on the board: a full rack each while the bag can give
// them; once it's empty, the player who emptied it held the tiles the
// other's full rack left, and each has played some since.
func rackSizes(evts []*pb.GameEvent, offBoard int, alph *tilemapping.TileMapping) [2]int {
	full := game.RackTileLimit
	sizes := [2]int{full, full}
	if offBoard >= 2*full {
		return sizes
	}
	placed := [2]int{}
	for i := len(evts) - 1; i >= 0; i-- {
		e := evts[i]
		if e.Type != pb.GameEvent_TILE_PLACEMENT_MOVE ||
			(i+1 < len(evts) && evts[i+1].Type == pb.GameEvent_PHONY_TILES_RETURNED) {
			continue
		}
		mls, err := tilemapping.ToMachineLetters(e.PlayedTiles, alph)
		if err != nil {
			continue
		}
		n := 0
		for _, ml := range mls {
			if ml != 0 {
				n++
			}
		}
		p := int(e.PlayerIndex) % 2
		if offBoard+placed[0]+placed[1]+n > 2*full {
			sizes[p] = offBoard + placed[0] + placed[1] - full
			break
		}
		placed[p] += n
	}
	return [2]int{max(sizes[0]-placed[0], 0), max(sizes[1]-placed[1], 0)}
}

// fill tops up both racks of g, the game at a turn: the tiles known on
// each (Known), and the rest of a full rack drawn at random from the
// tiles not on the board nor known on a rack, the player on turn first.
// The draw is seeded by the game, the turn and what's known, so a
// position shows the same racks each time. A rack that can't be made (the
// known tiles don't fit) leaves g as it was.
func (s *Session) fill(g *game.Game, turn int) {
	if g.Playing() != pb.PlayState_PLAYING {
		return
	}
	alph := g.Alphabet()
	var known [2][]tilemapping.MachineLetter
	var knownText [2]string
	for p := range 2 {
		knownText[p] = s.Known(turn, p)
		mls, err := tilemapping.ToMachineLetters(knownText[p], alph)
		if err != nil {
			return
		}
		known[p] = mls
	}
	was := []*tilemapping.Rack{g.RackFor(0).Copy(), g.RackFor(1).Copy()}
	g.ThrowRacksIn()
	pool := g.Bag().Peek()
	evts := s.lines.cur.history.Events
	sizes := rackSizes(evts[:min(turn, len(evts))], len(pool), s.rules.LetterDistribution().TileMapping())
	rest, err := tilemapping.Leave(pool, append(slices.Clone(known[0]), known[1]...), false)
	if err != nil {
		_ = g.SetRacksForBoth(was)
		return
	}
	h := fnv.New64a()
	for _, part := range []string{s.lines.cur.history.Uid, strconv.Itoa(turn), knownText[0], knownText[1]} {
		h.Write([]byte(part))
		h.Write([]byte{0})
	}
	rng := rand.New(rand.NewPCG(h.Sum64(), 0x6d61636f6e646f))
	rng.Shuffle(len(rest), func(i, j int) { rest[i], rest[j] = rest[j], rest[i] })
	racks := make([]*tilemapping.Rack, 2)
	on := g.PlayerOnTurn()
	for _, p := range []int{on, 1 - on} {
		n := min(max(sizes[p]-len(known[p]), 0), len(rest))
		r := tilemapping.NewRack(alph)
		r.Set(append(slices.Clone(known[p]), rest[:n]...))
		rest = rest[n:]
		racks[p] = r
	}
	if err := g.SetRacksForBoth(racks); err != nil {
		_ = g.SetRacksForBoth(was)
	}
}

// Drawn is the tiles of a rack the record doesn't know: those fill drew
// at random, rack less the known tiles.
func Drawn(rack, known string, alph *tilemapping.TileMapping) string {
	r, err := tilemapping.ToMachineLetters(rack, alph)
	if err != nil {
		return ""
	}
	k, err := tilemapping.ToMachineLetters(known, alph)
	if err != nil {
		return ""
	}
	d, err := tilemapping.Leave(r, k, false)
	if err != nil {
		return ""
	}
	return tilemapping.MachineWord(d).UserVisible(alph)
}
