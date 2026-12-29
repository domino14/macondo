package session

import (
	"fmt"
	"hash/fnv"
	"maps"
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
	return s.knownIn(s.lines.cur.history, turn, player)
}

// knownIn is Known in the record h.
func (s *Session) knownIn(h *pb.GameHistory, turn, player int) string {
	if r := recordedRack(h, turn, player); r != "" {
		return r
	}
	evts := h.Events
	return lastKnown(evts[:min(turn, len(evts))], player, s.rules.LetterDistribution().TileMapping())
}

// playerNameIn is a player's name in the record h.
func playerNameIn(h *pb.GameHistory, p int) string {
	if h != nil && p < len(h.Players) {
		if n := h.Players[p].RealName; n != "" {
			return n
		}
		if n := h.Players[p].Nickname; n != "" {
			return n
		}
	}
	return fmt.Sprintf("Player %d", p+1)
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
		rack, err := tilemapping.ToRackLetters(e.Rack, alph)
		if err != nil {
			return "", true
		}
		// A play's tiles as played (a blank designated), an exchange's
		// as rack tiles.
		read := tilemapping.ToRackLetters
		if play {
			read = tilemapping.ToMachineLetters
		}
		tiles, err := read(removed, alph)
		if err != nil {
			return "", true
		}
		leave, err := alph.Leave(rack, tiles, play)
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
func rackSizes(evts []*pb.GameEvent, offBoard int, alph *tilemapping.TileMapping, full int) [2]int {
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

// stands is whether the event at i is a play that wasn't taken back, as
// far as evts go.
func stands(evts []*pb.GameEvent, i int) bool {
	return evts[i].Type == pb.GameEvent_TILE_PLACEMENT_MOVE &&
		!(i+1 < len(evts) && evts[i+1].Type == pb.GameEvent_PHONY_TILES_RETURNED)
}

// draws is, for each of evts, whether its player drew tiles then, offBoard
// tiles not being on the board after them all: an exchange does, and a play
// that stands while the bag has any.
func draws(evts []*pb.GameEvent, offBoard int, alph *tilemapping.TileMapping, full int) []bool {
	drew := make([]bool, len(evts))
	for i := len(evts) - 1; i >= 0; i-- {
		if evts[i].Type == pb.GameEvent_EXCHANGE {
			drew[i] = true
		} else if stands(evts, i) {
			offBoard += len(usedTiles(evts, i, alph))
			drew[i] = offBoard > 2*full
		}
	}
	return drew
}

// usedTiles is the tiles that left the player's rack at the event at i, as
// rack tiles: those of a play that stands, or those exchanged (none for an
// exchange recorded as a number of tiles).
func usedTiles(evts []*pb.GameEvent, i int, alph *tilemapping.TileMapping) []tilemapping.MachineLetter {
	switch {
	case evts[i].Type == pb.GameEvent_EXCHANGE:
		if exchangedUnknown(evts[i], alph) {
			return nil
		}
		mls, err := tilemapping.ToRackLetters(evts[i].Exchanged, alph)
		if err != nil {
			return nil
		}
		return mls
	case stands(evts, i):
		played, err := tilemapping.ToMachineLetters(evts[i].PlayedTiles, alph)
		if err != nil {
			return nil
		}
		var used []tilemapping.MachineLetter
		for _, ml := range played {
			if ml != 0 { // 0: through a tile on the board
				used = append(used, alph.RackLetter(ml))
			}
		}
		return used
	}
	return nil
}

// exchangedUnknown is whether an exchange is recorded as a number of tiles.
func exchangedUnknown(e *pb.GameEvent, alph *tilemapping.TileMapping) bool {
	_, err := game.ExchangedCount(e.Exchanged, alph)
	return err == nil
}

// lastDraw is the event at which a player last drew tiles (drew: draws),
// -1 if they hold what's left of their opening rack.
func lastDraw(evts []*pb.GameEvent, drew []bool, player int) int {
	for i := len(evts) - 1; i >= 0; i-- {
		if drew[i] && int(evts[i].PlayerIndex) == player {
			return i
		}
	}
	return -1
}

// tally counts tiles by letter.
type tally map[tilemapping.MachineLetter]int

func tallyOf(mls []tilemapping.MachineLetter) tally {
	t := tally{}
	for _, ml := range mls {
		t[ml]++
	}
	return t
}

// backInBag is the tiles exchanged since a player last drew (at their own
// exchange, or by the other player after it) that are still neither on the
// board nor among those the other is known to hold (theirs): the player
// can't hold them, as an exchange's tiles go back in the bag only after its
// new ones are drawn.
//
// It follows the game from that draw. An exchange's tiles go in the bag.
// Tiles the other player turns out to hold, more than they kept from their
// last move, may be some of those in the bag when they last drew, and are
// taken to be. An exchange recorded as a number of tiles doesn't say which
// went back.
func backInBag(evts []*pb.GameEvent, drew []bool, player int, theirs []tilemapping.MachineLetter, alph *tilemapping.TileMapping) tally {
	back := tally{}      // in the bag since the player drew
	couldDraw := tally{} // those of them there when the other last drew
	kept := tally{}      // what the other kept from their last move
	shown := func(rack tally) {
		for ml, n := range rack {
			if more := n - kept[ml]; more > 0 {
				took := min(more, couldDraw[ml])
				back[ml] -= took
				couldDraw[ml] -= took
				kept[ml] = n
			}
		}
	}
	last := lastDraw(evts, drew, player)
	if last >= 0 && evts[last].Type == pb.GameEvent_EXCHANGE {
		back = tallyOf(usedTiles(evts, last, alph))
	}
	for i := last + 1; i < len(evts); i++ {
		e := evts[i]
		if int(e.PlayerIndex) == player || !startsTurn(e.Type) {
			continue
		}
		used := usedTiles(evts, i, alph)
		if rack, err := tilemapping.ToRackLetters(e.Rack, alph); err == nil {
			shown(tallyOf(rack))
		}
		shown(tallyOf(used))
		if drew[i] {
			couldDraw = maps.Clone(back)
		}
		for _, ml := range used {
			kept[ml]--
			if e.Type == pb.GameEvent_EXCHANGE {
				back[ml]++
			}
		}
		if e.Type == pb.GameEvent_EXCHANGE && exchangedUnknown(e, alph) {
			kept = tally{} // any of them may have gone
		}
	}
	shown(tallyOf(theirs))
	maps.DeleteFunc(back, func(_ tilemapping.MachineLetter, n int) bool { return n == 0 })
	return back
}

// drawFrom draws n tiles from the front of rest, passing over those in
// back, and gives the tiles left, in their order. ok is false if there
// aren't n others.
func drawFrom(rest []tilemapping.MachineLetter, n int, back tally) (drawn, left []tilemapping.MachineLetter, ok bool) {
	can := tallyOf(rest)
	for _, ml := range rest {
		if len(drawn) < n && can[ml] > back[ml] {
			can[ml]--
			drawn = append(drawn, ml)
		} else {
			left = append(left, ml)
		}
	}
	return drawn, left, len(drawn) == n
}

// fill tops up both racks of g, the game at a turn: the tiles known on
// each (Known), and the rest of a full rack drawn at random from the
// tiles not on the board nor known on a rack. The players draw in the order
// they last drew in the game, each from the tiles that could be in the bag
// then: not those exchanged since (backInBag), which are there for the
// player who drew later. If the tiles don't make both racks, the record
// contradicts itself, an error. Where neither has drawn, the player on turn
// is first.
// The draw is seeded by the game, the turn and what's known, so a
// position shows the same racks each time. A rack that can't be made (the
// known tiles don't fit) leaves g as it was. h is the record g is of.
func (s *Session) fill(g *game.Game, h *pb.GameHistory, turn int) error {
	if g.Playing() != pb.PlayState_PLAYING {
		return nil
	}
	alph := g.Alphabet()
	var known [2][]tilemapping.MachineLetter
	var knownText [2]string
	for p := range 2 {
		knownText[p] = s.knownIn(h, turn, p)
		mls, err := tilemapping.ToRackLetters(knownText[p], alph)
		if err != nil {
			return nil
		}
		known[p] = mls
	}
	was := []*tilemapping.Rack{g.RackFor(0).Copy(), g.RackFor(1).Copy()}
	g.ThrowRacksIn()
	pool := g.Bag().Peek()
	evts := h.Events
	evts = evts[:min(turn, len(evts))]
	sizes := rackSizes(evts, len(pool), s.rules.LetterDistribution().TileMapping(), s.rules.RackSize())
	rest, err := tilemapping.Leave(pool, append(slices.Clone(known[0]), known[1]...), false)
	if err != nil {
		_ = g.SetRacksForBoth(was)
		return nil
	}
	seed := fnv.New64a()
	for _, part := range []string{h.Uid, strconv.Itoa(turn), knownText[0], knownText[1]} {
		seed.Write([]byte(part))
		seed.Write([]byte{0})
	}
	rng := rand.New(rand.NewPCG(seed.Sum64(), 0x6d61636f6e646f))
	rng.Shuffle(len(rest), func(i, j int) { rest[i], rest[j] = rest[j], rest[i] })
	racks := make([]*tilemapping.Rack, 2)
	drew := draws(evts, len(pool), alph, s.rules.RackSize())
	first := g.PlayerOnTurn()
	if lastDraw(evts, drew, 1-first) < lastDraw(evts, drew, first) {
		first = 1 - first
	}
	for _, p := range []int{first, 1 - first} {
		n := min(max(sizes[p]-len(known[p]), 0), len(rest))
		r := tilemapping.NewRack(alph)
		drawn, left, ok := drawFrom(rest, n, backInBag(evts, drew, p, known[1-p], alph))
		if !ok {
			_ = g.SetRacksForBoth(was)
			return fmt.Errorf("after turn %d, there aren't enough tiles for %s's rack without those exchanged since they last drew", turn, playerNameIn(h, p))
		}
		rest = left
		r.Set(append(slices.Clone(known[p]), drawn...))
		racks[p] = r
	}
	if err := g.SetRacksForBoth(racks); err != nil {
		_ = g.SetRacksForBoth(was)
	}
	return nil
}

// fits is whether the record h can be shown at each turn from turn on: in
// a game with an exchange, that the racks can be filled there (fill).
// Whether h replays at all is for its caller to check.
func (s *Session) fits(h *pb.GameHistory, turn int) error {
	_, err := s.firstUnfit(h, turn)
	return err
}

// firstUnfit is the first turn, from turn on, that keeps h from fitting
// (fits), and why.
func (s *Session) firstUnfit(h *pb.GameHistory, turn int) (int, error) {
	first := slices.IndexFunc(h.Events, func(e *pb.GameEvent) bool { return e.Type == pb.GameEvent_EXCHANGE })
	if first < 0 {
		return 0, nil
	}
	for t := max(turn, first+1); t <= len(h.Events); t++ {
		if _, err := s.at(h, t); err != nil {
			return t, err
		}
	}
	return 0, nil
}

// dropUnfitRacks is the record h of a game saved before racks were checked
// against its exchanges (fits), without the racks that contradict them:
// where a turn can't be shown, the racks known there are cut down to the
// tiles their moves used. h itself if it fits, an error if it can't be made
// to.
func (s *Session) dropUnfitRacks(h *pb.GameHistory) (*pb.GameHistory, error) {
	alph := s.rules.LetterDistribution().TileMapping()
	for {
		t, err := s.firstUnfit(h, 0)
		if err == nil {
			return h, nil
		}
		dropped := false
		// The rack recorded there first, then what the moves before left.
		for _, d := range []func(*pb.GameHistory) bool{
			func(h *pb.GameHistory) bool { return dropEndRack(h, t, 0, alph) },
			func(h *pb.GameHistory) bool { return dropEndRack(h, t, 1, alph) },
			func(h *pb.GameHistory) bool {
				a, b := dropEndRack(h, t, 0, alph), dropEndRack(h, t, 1, alph)
				return a || b
			},
			func(h *pb.GameHistory) bool { return t < len(h.Events) && dropRack(h.Events, t, alph) },
			func(h *pb.GameHistory) bool {
				any := false
				for i := range min(t, len(h.Events)) {
					any = dropRack(h.Events, i, alph) || any
				}
				a, b := dropEndRack(h, t, 0, alph), dropEndRack(h, t, 1, alph)
				return any || a || b
			},
		} {
			c := clone(h)
			if !d(c) {
				continue
			}
			if _, err := s.newGame(clone(c), len(c.Events)); err != nil {
				continue
			}
			if _, err := s.at(c, t); err != nil {
				continue
			}
			h, dropped = c, true
			break
		}
		if !dropped {
			return nil, err
		}
	}
}

// dropEndRack makes the rack h knows for a player at its end, if turn is
// that, what their last move left them, and is whether that changed it.
func dropEndRack(h *pb.GameHistory, turn, player int, alph *tilemapping.TileMapping) bool {
	if turn != len(h.Events) || player >= len(h.LastKnownRacks) {
		return false
	}
	left := lastKnown(h.Events, player, alph)
	if h.LastKnownRacks[player] == left {
		return false
	}
	h.LastKnownRacks[player] = left
	return true
}

// dropRack cuts the rack of the event at i down to the tiles its move used
// (none for a pass; a phony taken back holds its play's), and is whether
// that changed it. An exchange of a number of tiles needs its rack.
func dropRack(evts []*pb.GameEvent, i int, alph *tilemapping.TileMapping) bool {
	e := evts[i]
	if e.Rack == "" || !startsTurn(e.Type) || (e.Type == pb.GameEvent_EXCHANGE && exchangedUnknown(e, alph)) {
		return false
	}
	// evts[i:i+1]: a play's tiles, taken back after or not.
	rack := tilemapping.MachineWord(usedTiles(evts[i:i+1], 0, alph)).UserVisible(alph)
	if len(rack) >= len(e.Rack) {
		return false
	}
	e.Rack = rack
	if i+1 < len(evts) && evts[i+1].Type == pb.GameEvent_PHONY_TILES_RETURNED {
		evts[i+1].Rack = rack
	}
	return true
}

// replays is whether the record h replays to its end and can be shown at
// each turn (fits).
func (s *Session) replays(h *pb.GameHistory) error {
	if _, err := s.newGame(clone(h), len(h.Events)); err != nil {
		return err
	}
	return s.fits(h, 0)
}

// Drawn is the tiles of a rack the record doesn't know: those fill drew
// at random, rack less the known tiles.
func Drawn(rack, known string, alph *tilemapping.TileMapping) string {
	r, err := tilemapping.ToRackLetters(rack, alph)
	if err != nil {
		return ""
	}
	k, err := tilemapping.ToRackLetters(known, alph)
	if err != nil {
		return ""
	}
	d, err := tilemapping.Leave(r, k, false)
	if err != nil {
		return ""
	}
	return tilemapping.MachineWord(d).UserVisible(alph)
}

// startsTurn is whether an event is a player's turn, made from the rack
// they hold (not a challenge's bonus, a phony's tiles taken back, the
// end's rack points or a time penalty).
func startsTurn(t pb.GameEvent_Type) bool {
	switch t {
	case pb.GameEvent_TILE_PLACEMENT_MOVE, pb.GameEvent_EXCHANGE, pb.GameEvent_PASS, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
		return true
	}
	return false
}

// carryLeave carries a corrected rack's leave forward: h is was with the
// rack of the player's move at turn changed, and where the rack they next
// hold (their next move's, or the one known at the line's end) holds what
// the move left them before and not what it leaves now, it's carried
// there: the new leave in place of the old, with the tiles drawn kept. So
// on through their later moves, while each one's leave changes. A rack
// typed there with the new leave in it stays as it is. Whether it changed
// anything; the line may not fit what it changed (a later move made from
// tiles the move no longer leaves), which the caller checks.
func carryLeave(was, h *pb.GameHistory, turn, player int, alph *tilemapping.TileMapping) bool {
	changed := false
	for {
		next := turn + 1
		for next < len(h.Events) && (int(h.Events[next].PlayerIndex) != player || !startsTurn(h.Events[next].Type)) {
			next++
		}
		before, _ := lastKnownOf(was.Events[:next], player, alph)
		after, _ := lastKnownOf(h.Events[:next], player, alph)
		var rack *string
		switch {
		case next < len(h.Events):
			rack = &h.Events[next].Rack
		case player < len(h.LastKnownRacks):
			rack = &h.LastKnownRacks[player]
		default:
			return changed
		}
		carried, ok := swapLeave(*rack, before, after, alph)
		if !ok {
			return changed
		}
		*rack = carried
		changed = true
		if next >= len(h.Events) {
			return true
		}
		// A phony taken back holds the rack it was made from.
		if r := next + 1; r < len(h.Events) && h.Events[r].Type == pb.GameEvent_PHONY_TILES_RETURNED && int(h.Events[r].PlayerIndex) == player {
			h.Events[r].Rack = carried
		}
		turn = next
	}
}

// swapLeave is rack with leave now in place of leave was, where it holds
// was and not now (and both are known and differ); the rack in the
// record's order.
func swapLeave(rack, was, now string, alph *tilemapping.TileMapping) (string, bool) {
	if rack == "" || was == "" || now == "" {
		return "", false
	}
	have, err1 := tilemapping.ToRackLetters(rack, alph)
	old, err2 := tilemapping.ToRackLetters(was, alph)
	leave, err3 := tilemapping.ToRackLetters(now, alph)
	if err1 != nil || err2 != nil || err3 != nil {
		return "", false
	}
	if _, err := tilemapping.Leave(have, leave, false); err == nil {
		return "", false // it holds the new leave (or the two are the same)
	}
	rest, err := tilemapping.Leave(have, old, false)
	if err != nil {
		return "", false
	}
	r := tilemapping.NewRack(alph)
	r.Set(append(rest, leave...))
	return r.String(), true
}
