package shell

import (
	"fmt"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/siuengine"
)

const pegBoxBar = "═══════════════════════════════════════════════════"

// pegVerdictBox writes an eventuality's explanation (ev the tiles in the
// order they are drawn) as Macondo's shell has shown it: our play and the
// racks and bag around it, the opponent's deciding reply, and each later
// turn of ours with tiles in the bag, with the play chosen across the
// orderings we can't tell apart and each one's result. g is the
// pre-endgame's position, the player solved for on turn; the moves are
// replayed on a copy of it, for their notation and scores.
func pegVerdictBox(g *game.Game, ev string, x *siuengine.PegExplanation) string {
	c := g.Copy()
	us := c.PlayerOnTurn()
	// move reads a move of the line (player 0 us, 1 the opponent), our
	// rack and theirs set first, and plays it on the copy: its notation,
	// and its score after it for a tile play.
	move := func(siu string, player int, ours, theirs string) (string, string) {
		racks := make([]*tilemapping.Rack, 2)
		racks[us] = tilemapping.RackFromString(ours, c.Alphabet())
		racks[1-us] = tilemapping.RackFromString(theirs, c.Alphabet())
		if err := c.SetRacksForBoth(racks); err != nil {
			return siu, ""
		}
		c.SetPlayerOnTurn((us + player) % 2)
		m, err := siuengine.MoveFromSIU(c, siu)
		if err != nil {
			return siu, ""
		}
		desc, score := strings.TrimSpace(c.Board().MoveDescriptionWithPlaythrough(m)), ""
		if m.TilesPlayed() > 0 {
			score = fmt.Sprintf(" +%d", m.Score())
		}
		_ = c.PlayMove(m, false, 0)
		return desc, score
	}
	play := func(siu string, player int, ours, theirs string) string {
		desc, score := move(siu, player, ours, theirs)
		return desc + score
	}
	bag := func(s string) string { return "[" + s + "]" }

	var b strings.Builder
	fmt.Fprintf(&b, "%s\n", pegBoxBar)
	ourPlay, ourScore := move(x.Play, 0, x.Rack, x.OppRack)
	fmt.Fprintf(&b, " Eventuality verdict: %s for %s\n", strings.ToUpper(x.Outcome), ourPlay)
	fmt.Fprintf(&b, " Bag order: %s (bags are written in the order their tiles are drawn)\n", strings.ToUpper(ev))
	fmt.Fprintf(&b, "%s\n\n", pegBoxBar)

	fmt.Fprintf(&b, " We play  %s%s\n", ourPlay, ourScore)
	fmt.Fprintf(&b, "   Rack before: %s   Bag before: %s   Opp: %s\n", x.Rack, bag(x.Bag), x.OppRack)
	fmt.Fprintf(&b, "   Rack after:  %s   Bag after:  %s\n", x.Drawn, bag(x.BagAfter))

	switch {
	case x.Replies == 0 && x.BagAfter == "":
		b.WriteString("\n Our play empties the bag: the endgame after it decides.\n")
	case x.Replies > 0:
		fmt.Fprintf(&b, "\n Opp replies checked: %d\n", x.Replies)
		if x.Reply == "" {
			b.WriteString(" (all replies handled — none beats or ties us)\n")
		} else {
			fmt.Fprintf(&b, " Decisive reply: %s\n", play(x.Reply, 1, x.Drawn, x.OppRack))
			fmt.Fprintf(&b, "   Opp rack after: %s   Bag after: %s\n", x.OppRackThen, bag(x.BagThen))
		}
	}

	for _, n := range x.Nested {
		fmt.Fprintf(&b, "\n ── Nested pre-endgame (depth %d) ──\n", n.Depth)
		fmt.Fprintf(&b, "   Our rack: %s   Opp: %s   Bag: %s\n", n.Rack, n.OppRack, bag(n.Bag))
		fmt.Fprintf(&b, "   Unseen pool: %s\n", pegPool(n.Unseen))
		fmt.Fprintf(&b, "   Best play under uncertainty:  %s\n", play(n.Best, 0, n.Rack, n.OppRack))
		for _, o := range n.Orderings {
			label := o.Bag
			if o.Count > 1 {
				label = fmt.Sprintf("%s ×%d", o.Bag, o.Count)
			}
			marker := ""
			if o.Actual {
				marker = "   ← actual bag content"
			}
			fmt.Fprintf(&b, "     %-10s → %s%s\n", label, strings.ToUpper(o.Outcome), marker)
		}
		fmt.Fprintf(&b, "   Verdict at depth %d: %s\n", n.Depth, strings.ToUpper(n.Verdict))
		if n.Reply != "" {
			fmt.Fprintf(&b, "   Decisive reply: %s\n", play(n.Reply, 1, "", n.OppRack))
		}
	}
	fmt.Fprintf(&b, "\n%s\n", pegBoxBar)
	return b.String()
}

// pegPool writes tiles with their counts: EEEILNRS as E×3 I L N R S.
func pegPool(tiles string) string {
	rs := []rune(tiles)
	var out []string
	for i := 0; i < len(rs); {
		j := i
		for j < len(rs) && rs[j] == rs[i] {
			j++
		}
		if j-i > 1 {
			out = append(out, fmt.Sprintf("%c×%d", rs[i], j-i))
		} else {
			out = append(out, string(rs[i]))
		}
		i = j
	}
	return strings.Join(out, " ")
}
