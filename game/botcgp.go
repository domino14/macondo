package game

import (
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/cgp/cgpops"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// What the player on turn knows of the game from its record, for a bot's CGP
// (ToCGP(true)): only what both players saw, never the opponent's racks the
// record holds.

// eventTiles is the tiles an event placed (a play's or a phony's), blanks as
// blanks, the tiles it played through left out.
func (g *Game) eventTiles(evt *pb.GameEvent) []tilemapping.MachineLetter {
	mls, err := tilemapping.ToMachineLetters(evt.PlayedTiles, g.alph)
	if err != nil {
		return nil
	}
	out := mls[:0]
	for _, t := range mls {
		if t == 0 {
			// Played through.
			continue
		}
		out = append(out, g.alph.RackLetter(t))
	}
	return out
}

// KnownOppTiles is the tiles the player on turn knows are on the
// opponent's rack (knownOppTiles): those a bot or an analysis deals them.
func (g *Game) KnownOppTiles() []tilemapping.MachineLetter {
	return g.knownOppTiles()
}

// knownOppTiles is the tiles the player on turn knows are on the opponent's
// rack: those of a phony of theirs that was challenged off, less the tiles
// they have played since. A later phony adds its tiles (they hold at least as
// many of each letter as either showed); an exchange, whose tiles the player
// on turn doesn't see, forgets them all.
func (g *Game) knownOppTiles() []tilemapping.MachineLetter {
	if g.history == nil {
		return nil
	}
	opp := uint32(otherPlayer(g.onturn))
	counts := make([]int, tilemapping.MaxAlphabetSize+1)
	var beforePlay []int
	for _, evt := range g.history.Events[:g.turnnum] {
		if evt.PlayerIndex != opp {
			continue
		}
		switch evt.Type {
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			beforePlay = append(beforePlay[:0], counts...)
			for _, t := range g.eventTiles(evt) {
				if counts[t] > 0 {
					counts[t]--
				}
			}
		case pb.GameEvent_PHONY_TILES_RETURNED:
			// The play came off the board: the rack is as it was before it,
			// and holds the phony's tiles.
			if beforePlay != nil {
				copy(counts, beforePlay)
			}
			phony := make([]int, len(counts))
			for _, t := range g.eventTiles(evt) {
				phony[t]++
			}
			for i, n := range phony {
				counts[i] = max(counts[i], n)
			}
		case pb.GameEvent_EXCHANGE:
			clear(counts)
		}
	}
	var out []tilemapping.MachineLetter
	for i, n := range counts {
		for range n {
			out = append(out, tilemapping.MachineLetter(i))
		}
	}
	return out
}

// cgpTile writes a tile as CGP's lm does: a blank as the lowercase letter
// it stands for, or after a "?" for a tile without case (OMGNums' ?8,
// ?[15], as in SIU moves), a tile of more than one character in brackets.
func (g *Game) cgpTile(ml tilemapping.MachineLetter) string {
	s := ml.UserVisible(g.alph, false)
	if utf8.RuneCountInString(s) > 1 && !strings.HasPrefix(s, "[") && !strings.HasPrefix(s, "?") {
		return "[" + s + "]"
	}
	return s
}

// placementNotation writes a play's or a phony's event as CGP's lm does:
// its coordinates and its main word, the tiles it played through (read from
// the board, which holds them) in parentheses.
func (g *Game) placementNotation(evt *pb.GameEvent) string {
	mls, err := tilemapping.ToMachineLetters(evt.PlayedTiles, g.alph)
	if err != nil {
		return ""
	}
	var sb strings.Builder
	sb.WriteString(evt.Position)
	sb.WriteString(".")
	row, col := int(evt.Row), int(evt.Column)
	vertical := evt.Direction == pb.GameEvent_VERTICAL
	open := false
	for i, ml := range mls {
		if ml == 0 {
			if !open {
				sb.WriteString("(")
				open = true
			}
			r, c := row, col+i
			if vertical {
				r, c = row+i, col
			}
			sb.WriteString(g.cgpTile(g.board.GetLetter(r, c)))
			continue
		}
		if open {
			sb.WriteString(")")
			open = false
		}
		sb.WriteString(g.cgpTile(ml))
	}
	if open {
		sb.WriteString(")")
	}
	return sb.String()
}

// RefereeCGP is the position as the referee of a game sees it: both racks as
// they are, and the opponent's move that led to it (lm), for an engine that
// plays one side's turn as its own autoplay would.
func (g *Game) RefereeCGP() string {
	cgp := g.ToCGP(false)
	if lm := g.lastMoveCGP(); lm != "" {
		cgp += " lm " + lm + ";"
	}
	return cgp
}

// lastMoveCGP is the opponent's move that led to the position, in CGP's lm
// notation with its score (the move's alone, without a challenge bonus), as
// the player on turn saw it: an exchange by its number of tiles. Empty if the
// opponent has made no move, or the last event isn't theirs.
func (g *Game) lastMoveCGP() string {
	if g.history == nil {
		return ""
	}
	if g.turnnum == 0 {
		// A game loaded from a CGP: the move its lm opcode says led there.
		return cgpOpcode(g.history.StartingCgp, "lm")
	}
	opp := uint32(otherPlayer(g.onturn))
	evts := g.history.Events[:g.turnnum]
	i := len(evts) - 1
	// A challenge bonus follows the play it was for.
	for i >= 0 && evts[i].PlayerIndex == opp && evts[i].Type == pb.GameEvent_CHALLENGE_BONUS {
		i--
	}
	if i < 0 || evts[i].PlayerIndex != opp {
		return ""
	}
	evt := evts[i]
	switch evt.Type {
	case pb.GameEvent_TILE_PLACEMENT_MOVE:
		if n := g.placementNotation(evt); n != "" {
			return n + " " + strconv.Itoa(int(evt.Score))
		}
	case pb.GameEvent_PHONY_TILES_RETURNED:
		// Its squares are the play's, the event before it.
		if i > 0 && evts[i-1].PlayerIndex == opp && evts[i-1].Type == pb.GameEvent_TILE_PLACEMENT_MOVE {
			if n := g.placementNotation(evts[i-1]); n != "" {
				return "phony." + n + " 0"
			}
		}
	case pb.GameEvent_EXCHANGE:
		n := int(evt.NumTilesFromRack)
		if n == 0 {
			mls, err := tilemapping.ToRackLetters(evt.Exchanged, g.alph)
			if err != nil {
				return ""
			}
			n = len(mls)
		}
		return "ex." + strconv.Itoa(n) + " 0"
	case pb.GameEvent_PASS, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
		return "pass 0"
	}
	return ""
}

// EarlierReadCGP is the position for a two-turn read's earlier read (SIU's
// `position ... earlier <cgp>`): the position right after the opponent's
// play before their last, as ToCGP(true) writes it, that play its last
// move. That play is their latest tile play or exchange before their last
// move, their moves between them only passes and phonies taken back (a
// two-turn read holds a read over those). "" when there is none.
func (g *Game) EarlierReadCGP() (string, error) {
	if g.history == nil || g.turnnum == 0 {
		return "", nil
	}
	opp := uint32(otherPlayer(g.onturn))
	evts := g.history.Events[:g.turnnum]
	// The opponent's turns in order: where each ends (after its phony's
	// return and any challenge bonus), and whether it can be read.
	type turn struct {
		end      int
		readable bool
	}
	var theirs []turn
	for i := 0; i < len(evts); i++ {
		e := evts[i]
		t := turn{end: i + 1}
		switch e.Type {
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			t.readable = true
			if t.end < len(evts) && evts[t.end].Type == pb.GameEvent_PHONY_TILES_RETURNED {
				t.readable = false
				t.end++
			}
			for t.end < len(evts) && evts[t.end].Type == pb.GameEvent_CHALLENGE_BONUS {
				t.end++
			}
		case pb.GameEvent_EXCHANGE:
			t.readable = true
		case pb.GameEvent_PASS, pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
		default:
			continue
		}
		if e.PlayerIndex == opp {
			theirs = append(theirs, t)
		}
		i = t.end - 1
	}
	for j := len(theirs) - 2; j >= 0; j-- {
		if !theirs[j].readable {
			continue
		}
		c := g.CopyWithHistory()
		if err := c.PlayToTurn(theirs[j].end); err != nil {
			return "", err
		}
		return c.ToCGP(true), nil
	}
	return "", nil
}

// cgpOpcode is the value of a CGP's opcode (`-lm 8D.QI 22` or `lm 8D.QI
// 22;` -> "8D.QI 22"), "" if it has none.
func cgpOpcode(cgp, name string) string {
	fields := strings.SplitN(strings.TrimSpace(cgp), " ", 5)
	if len(fields) < 5 {
		return ""
	}
	return cgpops.Operation(fields[4], name)
}
