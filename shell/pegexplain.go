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
	verdict := strings.ToUpper(x.Outcome)
	if x.Outcome == "mixed" {
		verdict = pegChance(x.Win, x.Draw, x.Loss)
	}
	fmt.Fprintf(&b, " Eventuality verdict: %s for %s\n", verdict, ourPlay)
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

	pegTurnsBox(&b, c, us, x)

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

// pegChance writes our chances: "WIN" if sure, else "WIN 67% LOSS 33%".
func pegChance(win, draw, loss float64) string {
	var out []string
	for _, c := range []struct {
		name string
		p    float64
	}{{"WIN", win}, {"DRAW", draw}, {"LOSS", loss}} {
		if c.p > 0.9999 {
			return c.name
		}
		if c.p > 0.0001 {
			out = append(out, fmt.Sprintf("%s %.0f%%", c.name, 100*c.p))
		}
	}
	return strings.Join(out, " ")
}

// pegTurnsBox writes the practical model's turns: each side's best plays
// over what it can't see, and our chances after each of those tied, for the
// bag as it is; a turn is set in below the play that leads to it. c is the
// game after our play, us the player solved for.
func pegTurnsBox(b *strings.Builder, c *game.Game, us int, x *siuengine.PegExplanation) {
	if len(x.Turns) == 0 {
		return
	}
	var turn func(i int, g *game.Game, indent string)
	turn = func(i int, g *game.Game, indent string) {
		t := x.Turns[i]
		who, player := "Opp", 1-us
		if t.Us {
			who, player = "We", us
		}
		hold, pick, they := "holds", "Best", "they"
		if t.Us {
			hold, they = "hold", "we"
		}
		fmt.Fprintf(b, "\n%s%s %s %s, bag [%s]; can't see %s\n", indent, who, hold, t.Rack, t.Bag, pegPool(t.Unseen))
		if t.Tied > 1 {
			pick = fmt.Sprintf("Best (%d tied, each as likely)", t.Tied)
		}
		fmt.Fprintf(b, "%s  %s: %.4g of the %.0f orderings %s can't tell apart\n", indent, pick, t.Points, t.Total, they)
		if t.Tied > len(t.Choices) {
			fmt.Fprintf(b, "%s  (the first %d)\n", indent, len(t.Choices))
		}
		for ci, ch := range t.Choices {
			after := g.Copy()
			racks := make([]*tilemapping.Rack, 2)
			racks[player] = tilemapping.RackFromString(t.Rack, g.Alphabet())
			racks[1-player] = tilemapping.RackFromString(t.OppRack, g.Alphabet())
			desc := ch.Move
			if after.SetRacksForBoth(racks) == nil {
				after.SetPlayerOnTurn(player)
				if m, err := siuengine.MoveFromSIU(after, ch.Move); err == nil {
					desc = strings.TrimSpace(after.Board().MoveDescriptionWithPlaythrough(m))
					if m.TilesPlayed() > 0 {
						desc += fmt.Sprintf(" +%d", m.Score())
					}
					_ = after.PlayMove(m, false, 0)
				}
			}
			fmt.Fprintf(b, "%s    %-24s → %s for us\n", indent, desc, pegChance(ch.Win, ch.Draw, ch.Loss))
			for j := range x.Turns {
				if f := x.Turns[j].From; f != nil && f.Turn == i && f.Choice == ci {
					turn(j, after, indent+"      ")
				}
			}
		}
	}
	turn(0, c, " ")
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
