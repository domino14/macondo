package siuengine

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
)

// Reading the engine's result lines (SIU's `info` lines for sims, endgames
// and pre-endgames).

// SimPlay is a play of a sim as the engine reports it: `info sim move <m>
// score <n> leave <l> wp <x> wpse <x> eq <x> eqse <x> iters <n> [endgames
// <n> endgamewp <x>] [rollouttime <ms>] [pruned 1] [ply<k>score <x>
// ply<k>sd <x> ply<k>bingo <x> ply<k>iters <n> [ply<k>searched <n>] ...]`.
type SimPlay struct {
	Move string
	// Win % and its standard error, equity and its standard error.
	WinPct, WinPctSE, Equity, EquitySE float64
	Iters                              int
	// The rollouts an endgame search scored, and their win %.
	EndgameRollouts int
	EndgameWinPct   float64
	// The time the play's rollouts took, in milliseconds, over all threads.
	RolloutMs float64
	Pruned    bool
	// Exact: the play empties the bag and was scored by every endgame it
	// can lead to (the engine's leafenum), so its win % and equity have
	// no sampling error. Of those endgames: how many, how many it loses
	// and ties, and how likely the deal is to lead to a loss or a tie (%).
	Exact         bool
	ExactEndgames int
	ExactLost     int
	ExactTied     int
	ExactLostPct  float64
	ExactTiedPct  float64
	Plies         []SimPly
}

// SimPly is what the rollouts made at a ply after the play: the mean and
// standard deviation of their scores, the share of bingos (a %), and how
// many rollouts reached it.
type SimPly struct {
	Score, Stdev, BingoPct float64
	Iters                  int
	// Searched: of those rollouts, the ones that reached the ply along an
	// endgame search's line (the rollout scored at the empty bag).
	Searched int
}

// ParseSimPlay reads an `info sim move` line.
func ParseSimPlay(line string) (SimPlay, bool) {
	f := strings.Fields(line)
	if len(f) < 4 || f[0] != "info" || f[1] != "sim" || f[2] != "move" {
		return SimPlay{}, false
	}
	p := SimPlay{Move: f[3]}
	for i := 4; i+1 < len(f); i += 2 {
		key, v := f[i], f[i+1]
		x, _ := strconv.ParseFloat(v, 64)
		switch key {
		case "wp":
			p.WinPct = x
		case "wpse":
			p.WinPctSE = x
		case "eq":
			p.Equity = x
		case "eqse":
			p.EquitySE = x
		case "iters":
			p.Iters = int(x)
		case "endgames":
			p.EndgameRollouts = int(x)
		case "endgamewp":
			p.EndgameWinPct = x
		case "rollouttime":
			p.RolloutMs = x
		case "pruned":
			p.Pruned = v == "1"
		case "exact":
			p.Exact = v == "1"
		case "exactendgames":
			p.ExactEndgames = int(x)
		case "exactlost":
			p.ExactLost = int(x)
		case "exacttied":
			p.ExactTied = int(x)
		case "exactlostpct":
			p.ExactLostPct = x
		case "exacttiedpct":
			p.ExactTiedPct = x
		default:
			var k int
			var what string
			if n, _ := fmt.Sscanf(key, "ply%d%s", &k, &what); n == 2 && k >= 1 {
				for len(p.Plies) < k {
					p.Plies = append(p.Plies, SimPly{})
				}
				switch what {
				case "score":
					p.Plies[k-1].Score = x
				case "sd":
					p.Plies[k-1].Stdev = x
				case "bingo":
					p.Plies[k-1].BingoPct = x
				case "iters":
					p.Plies[k-1].Iters = int(x)
				case "searched":
					p.Plies[k-1].Searched = int(x)
				}
			}
		}
	}
	return p, true
}

// SimStatus is a sim's status line: `info sim status <reason> iters <n>
// [rollouts <n> time <ms> threads <n> nodes <n> rolloutms <ms>]`. Iters
// counts a best-arm run's samples (a bag cycle is one), Rollouts every
// rollout, TimeMs the time since the sim began (a read first included),
// Nodes the moves the rollouts made, RolloutMs the time since they
// started (after a read or an enumeration of endgames): their speed is
// Nodes over RolloutMs.
type SimStatus struct {
	Reason                  string
	Iters, Rollouts, TimeMs int64
	Threads                 int
	Nodes, RolloutMs        int64
}

// FinalSimStatus is the last status line of a sim's lines.
func FinalSimStatus(lines []string) (SimStatus, bool) {
	for i := len(lines) - 1; i >= 0; i-- {
		f := strings.Fields(lines[i])
		if len(f) < 4 || f[0] != "info" || f[1] != "sim" || f[2] != "status" {
			continue
		}
		st := SimStatus{Reason: f[3]}
		for j := 4; j+1 < len(f); j += 2 {
			n, _ := strconv.ParseInt(f[j+1], 10, 64)
			switch f[j] {
			case "iters":
				st.Iters = n
			case "rollouts":
				st.Rollouts = n
			case "time":
				st.TimeMs = n
			case "threads":
				st.Threads = int(n)
			case "nodes":
				st.Nodes = n
			case "rolloutms":
				st.RolloutMs = n
			}
		}
		return st, true
	}
	return SimStatus{}, false
}

// FinalSimPlays are a sim's final report of its plays, best first: the
// play lines after its status line.
func FinalSimPlays(lines []string) []SimPlay {
	var out []SimPlay
	final := false
	for _, l := range lines {
		if strings.HasPrefix(l, "info sim status ") {
			final, out = true, nil
			continue
		}
		if !final {
			continue
		}
		if p, ok := ParseSimPlay(l); ok {
			out = append(out, p)
		}
	}
	return out
}

// EndgameLine is an `info endgame [rank <k>] depth <d> move <m> spread <n>
// exact <0|1> nodes <n> time <ms> line <m> ... [| <m> ...]` line.
type EndgameLine struct {
	Rank   int
	Depth  int
	Move   string
	Spread int
	Exact  bool
	// Line is the moves, Searched how many of them the search looked at
	// (the rest are its estimate of how the game finishes).
	Line     []string
	Searched int
}

// ParseEndgameLine reads an `info endgame` line.
func ParseEndgameLine(line string) (EndgameLine, bool) {
	f := strings.Fields(line)
	if len(f) < 3 || f[0] != "info" || f[1] != "endgame" {
		return EndgameLine{}, false
	}
	var el EndgameLine
	for i := 2; i < len(f); i++ {
		if f[i] == "line" {
			el.Searched = -1
			for _, m := range f[i+1:] {
				if m == "|" {
					el.Searched = len(el.Line)
					continue
				}
				el.Line = append(el.Line, m)
			}
			if el.Searched < 0 {
				el.Searched = len(el.Line)
			}
			break
		}
		if i+1 >= len(f) {
			break
		}
		switch f[i] {
		case "rank":
			el.Rank, _ = strconv.Atoi(f[i+1])
		case "depth":
			el.Depth, _ = strconv.Atoi(f[i+1])
		case "move":
			el.Move = f[i+1]
		case "spread":
			el.Spread, _ = strconv.Atoi(f[i+1])
		case "exact":
			el.Exact = f[i+1] == "1"
		}
	}
	return el, el.Move != ""
}

// EndgameResult is an endgame search's answer: its best line, and the
// lines ranked (with `top` or `also`), best first.
func EndgameResult(lines []string) (best *EndgameLine, ranked []EndgameLine) {
	for _, l := range lines {
		el, ok := ParseEndgameLine(l)
		if !ok {
			continue
		}
		if el.Rank > 0 {
			ranked = append(ranked, el)
			continue
		}
		e := el
		best = &e
	}
	if len(ranked) > 0 {
		best = &ranked[0]
	}
	return best, ranked
}

// PegPlay is a pre-endgame play's result: `info peg move <m> points <p> win
// <n> draw <n> loss <n> [spread <n>]`, or `info peg move <m> cut 1`. The
// wins, draws and losses are whole but for the practical model's, which are
// sums of chances.
type PegPlay struct {
	Move                string
	Points              float64
	Wins, Draws, Losses float64
	Spread              int
	HasSpread, Cut      bool
}

// Orderings are the orderings the play was valued over.
func (p PegPlay) Orderings() int { return int(math.Round(p.Wins + p.Draws + p.Losses)) }

// PegPlays reads a pre-endgame's result lines, best first.
func PegPlays(lines []string) []PegPlay {
	var out []PegPlay
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 5 || f[0] != "info" || f[1] != "peg" || f[2] != "move" {
			continue
		}
		p := PegPlay{Move: f[3]}
		for i := 4; i+1 < len(f); i += 2 {
			v := f[i+1]
			switch f[i] {
			case "points":
				p.Points, _ = strconv.ParseFloat(v, 64)
			case "win":
				p.Wins, _ = strconv.ParseFloat(v, 64)
			case "draw":
				p.Draws, _ = strconv.ParseFloat(v, 64)
			case "loss":
				p.Losses, _ = strconv.ParseFloat(v, 64)
			case "spread":
				p.Spread, _ = strconv.Atoi(v)
				p.HasSpread = true
			case "cut":
				p.Cut = v == "1"
			}
		}
		out = append(out, p)
	}
	return out
}

// PegStatus is a pre-endgame's status line: `info peg status <status>
// depth <d> endgames <n> time <ms> orderings <n> [model practical]`. Status
// is done, movetime (the time ran out) or stopped; Depth the depth of its
// endgames last finished; Orderings those of the bag each play is valued
// over; Model pessimistic or practical.
type PegStatus struct {
	Status           string
	Depth            int
	Endgames, TimeMs int64
	Orderings        int
	Model            string
}

// FinalPegStatus is the last status line of a pre-endgame's lines.
func FinalPegStatus(lines []string) (PegStatus, bool) {
	for i := len(lines) - 1; i >= 0; i-- {
		f := strings.Fields(lines[i])
		if len(f) < 4 || f[0] != "info" || f[1] != "peg" || f[2] != "status" {
			continue
		}
		st := PegStatus{Status: f[3], Model: "pessimistic"}
		for j := 4; j+1 < len(f); j += 2 {
			n, _ := strconv.ParseInt(f[j+1], 10, 64)
			switch f[j] {
			case "depth":
				st.Depth = int(n)
			case "endgames":
				st.Endgames = n
			case "time":
				st.TimeMs = n
			case "orderings":
				st.Orderings = int(n)
			case "model":
				st.Model = f[j+1]
			}
		}
		return st, true
	}
	return PegStatus{}, false
}

// PegPrelim is a running pre-endgame's last finished depth and its plays'
// results then (`info pegplay depth <d> move <m> ...`, ended by the depth's
// `info peg depth <d> ...` line), best first as the engine sends them;
// depth 0 and no plays before the first depth ends.
func PegPrelim(lines []string) (depth int, plays []PegPlay) {
	var cur []string
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case len(f) >= 6 && f[0] == "info" && f[1] == "pegplay" && f[2] == "depth":
			// As `info peg move <m> ...`: the move and what follows.
			cur = append(cur, "info peg "+strings.Join(f[4:], " "))
		case len(f) >= 4 && f[0] == "info" && f[1] == "peg" && f[2] == "depth":
			if d, err := strconv.Atoi(f[3]); err == nil && len(cur) > 0 {
				depth, plays = d, PegPlays(cur)
			}
			cur = nil
		}
	}
	return depth, plays
}

// PegOutcome is an ordering of a pre-endgame's unseen tiles and its
// result for a play: `info outcome move <m> bag <tiles> outcome
// <win|draw|loss> count <n>`, the tiles in the order they are drawn; or
// `outcome mixed count <n> win <p> draw <p> loss <p>`, where the players'
// choices among plays tied for best decide it (the practical model). Win,
// Draw and Loss are the chances of each, 1 and 0s for a sure outcome.
type PegOutcome struct {
	Bag             string
	Outcome         string
	Count           int
	Win, Draw, Loss float64
}

// PegOutcomes reads `result outcomes` lines.
func PegOutcomes(lines []string) []PegOutcome {
	var out []PegOutcome
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 10 || f[0] != "info" || f[1] != "outcome" || f[4] != "bag" || f[6] != "outcome" || f[8] != "count" {
			continue
		}
		n, _ := strconv.Atoi(f[9])
		o := PegOutcome{Bag: f[5], Outcome: f[7], Count: n}
		o.Win, o.Draw, o.Loss = pegChances(f[7], f)
		out = append(out, o)
	}
	return out
}

// pegChances are the chances a line gives for an outcome: its win, draw and
// loss, or a 1 for the sure outcome.
func pegChances(outcome string, f []string) (win, draw, loss float64) {
	switch outcome {
	case "win":
		return 1, 0, 0
	case "draw":
		return 0, 1, 0
	case "loss":
		return 0, 0, 1
	}
	win, _ = strconv.ParseFloat(fieldOf(f, "win"), 64)
	draw, _ = strconv.ParseFloat(fieldOf(f, "draw"), 64)
	loss, _ = strconv.ParseFloat(fieldOf(f, "loss"), 64)
	return win, draw, loss
}

// ReplayLine reads a line of moves the engine wrote as moves of g's game,
// each on the game as it stands when it is made (a copy of g).
func ReplayLine(g *game.Game, line []string) ([]*move.Move, error) {
	c := g.Copy()
	var out []*move.Move
	for _, text := range line {
		m, err := MoveFromSIU(c, text)
		if err != nil {
			return out, err
		}
		out = append(out, m)
		if err := c.PlayMove(m, false, 0); err != nil {
			return out, err
		}
	}
	return out, nil
}

// SetRackField writes a CGP with the opponent's rack field set to opp
// (tiles known to be on their rack).
func SetRackField(cgp, opp string) (string, error) {
	f := strings.SplitN(cgp, " ", 3)
	if len(f) < 3 {
		return "", fmt.Errorf("siuengine: bad CGP %q", cgp)
	}
	ours, _, _ := strings.Cut(f[1], "/")
	return f[0] + " " + ours + "/" + opp + " " + f[2], nil
}
