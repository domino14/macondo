package explainer

import (
	"fmt"
	"sort"
	"strings"

	"github.com/domino14/macondo/inference"
	"github.com/domino14/macondo/simstats"
)

// Rendering the fact pack for the model. Everything here is derived from
// PositionFacts, so the tables and the tool answers can never disagree - which
// is exactly what happened when the tools parsed the tables back out of the
// prompt.

// promptTables is what the model gets, as opposed to what `sim playstats`
// shows a person. The opponent's highest-scoring replies are left out
// entirely: they are the tail of the distribution, each one a fraction of a
// percent, and reading them next to real percentages invites the model to
// treat a one-in-five-hundred bingo as a threat. Their frequent replies are
// cut to the handful that actually recur. Our own follow-ups stay long,
// because that is where the plays worth building a turn around live.
var promptTables = simstats.RenderOptions{
	OppTopScoring: false,
	OppReplies:    5,
	Followups:     0, // everything computed
}

// Ask is the question the explanation has to answer, which is a different
// question when the reader has a play of their own on the table.
func (f *PositionFacts) Ask() string {
	c := f.Comparison
	if c == nil || c.Rival == nil {
		return "Your explanation for why " + f.Best.Play + " is best:"
	}
	whose := "they asked about"
	if c.FromHistory {
		whose = "they played"
	}
	if c.WasBest {
		return fmt.Sprintf("Your explanation for why %s, the play %s, is the right one here, "+
			"and what it beat:", c.Play, whose)
	}
	return fmt.Sprintf("Your explanation for why %s beats %s, the play %s:",
		f.Best.Play, c.Rival.Play, whose)
}

// Render writes the position, the candidates, and what the simulation saw
// happen next.
func (f *PositionFacts) Render() string {
	var ss strings.Builder
	ss.WriteString(f.renderPosition())
	ss.WriteString("\n")
	ss.WriteString(f.renderCandidates())
	ss.WriteString("\n")
	ss.WriteString(f.renderPlies())
	if s := f.renderEndgames(); s != "" {
		ss.WriteString("\n")
		ss.WriteString(s)
	}
	if s := f.renderFollowupVerdicts(); s != "" {
		ss.WriteString("\n")
		ss.WriteString(s)
	}
	if s := f.renderComparison(); s != "" {
		ss.WriteString("\n")
		ss.WriteString(s)
	}
	if f.PlayStats != nil {
		ss.WriteString("\n### What the simulation saw after " + f.Best.Play + "\n\n")
		ss.WriteString(f.PlayStats.RenderWith(promptTables))
	}
	if c := f.Comparison; c != nil && c.RivalPlayStats != nil {
		ss.WriteString("\n### What the simulation saw after " + c.Rival.Play + "\n\n")
		ss.WriteString(c.RivalPlayStats.RenderWith(promptTables))
	}
	if s := f.renderBoardFindings(); s != "" {
		ss.WriteString("\n")
		ss.WriteString(s)
	}
	if s := f.renderInference(); s != "" {
		ss.WriteString("\n")
		ss.WriteString(s)
	}
	return ss.String()
}

// renderInference describes the read on the opponent's rack, and what having
// it changed. It writes nothing at all unless both are worth saying - the
// deciding is done in buildInference, against the numbers.
func (f *PositionFacts) renderInference() string {
	inf := f.Inference
	if inf == nil || !inf.Matters {
		return ""
	}
	s := inf.Summary
	var ss strings.Builder
	ss.WriteString("### What the opponent's last play gave away\n")
	fmt.Fprintf(&ss, "Their last play was run through an inference: every rack they could be "+
		"holding, weighted by how likely it is that a good player would have made that play "+
		"from it. %d leaves came out of it", s.NumRacks)
	if s.ESS > 0 {
		fmt.Fprintf(&ss, ", with the top three holding %.0f%% of the weight (effective sample size %.1f)",
			s.TopWeightPct, s.ESS)
	}
	ss.WriteString(".\n")

	if len(s.Racks) > 0 {
		ss.WriteString("\nMost likely racks:\n")
		for _, r := range s.Racks {
			fmt.Fprintf(&ss, "  %-10s %5.1f%% of the posterior\n", dashIfEmpty(r.Leave), r.Pct)
		}
	}

	// A read is sometimes about the makeup of the rack and not about any one
	// tile. When it is, no letter is worth naming and this is the entire
	// finding, so it comes first.
	if sh := inf.ShapeRead; sh != nil {
		fmt.Fprintf(&ss, "\nThe shape of their rack: %.2f consonants and %.2f vowels, where a "+
			"random rack from this pool holds %.2f and %.2f. They are %s by about %s.\n",
			sh.Consonants.Read, sh.Vowels.Read, sh.Consonants.Chance, sh.Vowels.Chance,
			shapeWord(sh), tileCount(abs(sh.Vowels.Diff())))
		if len(sh.VowelCount) > 0 {
			ss.WriteString("  vowels held    with the read   by chance\n")
			for k, pair := range sh.VowelCount {
				if pair.Read < 0.5 && pair.Chance < 0.5 {
					continue
				}
				fmt.Fprintf(&ss, "  %d                    %5.1f%%      %5.1f%%\n",
					k, pair.Read, pair.Chance)
			}
		}
	}

	if len(inf.Outliers) > 0 {
		ss.WriteString("\nWhat they are holding, against what a random rack would hold:\n")
		for _, t := range inf.Outliers {
			word := "more"
			if t.Tiles < 0 {
				word = "fewer"
			}
			fmt.Fprintf(&ss, "  %-4s holding one %.1f%% of the time, against %.1f%% by chance"+
				"  (%+.2f tiles %s than chance; %d unseen)\n",
				t.Tile, t.HoldsPct, t.ChanceHoldsPct, t.Tiles, word, t.Unseen)
		}
	}

	ss.WriteString("\nWhat the read changed:\n")
	ss.WriteString(f.renderReadEffect())
	return ss.String()
}

// shapeWord names which way the read went. Vowels decide it: the blank barely
// moves, so consonants are just vowels read backwards.
func shapeWord(sh *inference.RackShape) string {
	if sh.Vowels.Diff() < 0 {
		return "consonant-heavy"
	}
	return "vowel-heavy"
}

// tileCount says a fraction of a tile the way a person would. "0.38 of a tile"
// is precise and unreadable; a third of a tile is what it means.
func tileCount(tiles float64) string {
	switch {
	case tiles < 0.4:
		return "a third of a tile"
	case tiles < 0.6:
		return "half a tile"
	case tiles < 0.9:
		return "three quarters of a tile"
	case tiles < 1.5:
		return "a whole tile"
	}
	return fmt.Sprintf("%.1f tiles", tiles)
}

// renderReadEffect says what believing the read does to the recommendation.
//
// When the top play changes, the interesting figures are the two plays' standings
// within each simulation - which one is ahead, and by how much - not either play's
// win% across them. The two sims assume different things about the opponent's rack,
// so a play's win% in one is not the same quantity as its win% in the other; the
// ordering within a single sim is what a player acts on.
func (f *PositionFacts) renderReadEffect() string {
	inf := f.Inference
	var ss strings.Builder

	if !inf.ChangedTopPlay || inf.BaselineBest == nil {
		fmt.Fprintf(&ss, "  The recommendation is %s either way.\n", f.Best.Play)
		if b := inf.BaselineOfBest; b != nil {
			fmt.Fprintf(&ss, "  Believing the read moves its win%% from %.2f%% to %.2f%% (%+.2f), "+
				"which is %s.\n", b.WinPct, f.Best.WinPct, inf.WinPctShift,
				establishedPhrase(inf))
		}
		return ss.String()
	}

	fmt.Fprintf(&ss, "  Without the read, %s was the best play. With it, %s is.\n",
		inf.BaselineBest.Play, f.Best.Play)

	// The same two plays as each simulation ranked them.
	withRival := findCandidate(f.Candidates, inf.BaselineBest.Play)
	withoutBest := inf.BaselineOfBest
	if withRival != nil && withoutBest != nil {
		fmt.Fprintf(&ss, "  Ignoring the read: %s %.2f%%, %s %.2f%% - %s ahead by %.2f.\n",
			inf.BaselineBest.Play, inf.BaselineBest.WinPct,
			f.Best.Play, withoutBest.WinPct,
			inf.BaselineBest.Play, inf.BaselineBest.WinPct-withoutBest.WinPct)
		fmt.Fprintf(&ss, "  Believing it:      %s %.2f%%, %s %.2f%% - %s ahead by %.2f.\n",
			f.Best.Play, f.Best.WinPct,
			inf.BaselineBest.Play, withRival.WinPct,
			f.Best.Play, f.Best.WinPct-withRival.WinPct)
		ss.WriteString("  Compare the two plays inside each simulation rather than one play across " +
			"them: the two runs assume different things about the opponent's rack, so the same " +
			"play's win% in each is not quite the same quantity.\n")
	}
	return ss.String()
}

func establishedPhrase(inf *InferenceFacts) string {
	switch {
	case inf.Decisive:
		return "outside both sims' confidence intervals and big enough to matter"
	case inf.Established:
		return "outside the confidence intervals, but small enough that the read is not what " +
			"makes this play right"
	default:
		return "inside the confidence intervals, so the read did not measurably change this " +
			"play's chances"
	}
}

func findCandidate(candidates []simstats.CandidateStats, play string) *simstats.CandidateStats {
	for i := range candidates {
		if candidates[i].Play == play {
			return &candidates[i]
		}
	}
	return nil
}

// renderComparison is the head-to-head. Everything here is arithmetic the
// model would otherwise have to do across two tables, which is exactly the
// kind of work it gets wrong.
func (f *PositionFacts) renderComparison() string {
	c := f.Comparison
	if c == nil || c.Rival == nil {
		return ""
	}
	var ss strings.Builder

	if c.WasBest {
		fmt.Fprintf(&ss, "### Head to head: %s is the top play\n", c.Play)
		fmt.Fprintf(&ss, "%s is the play %s, and the simulation ranks it first. "+
			"The comparison below is against the runner-up, %s.\n",
			c.Play, playSource(c), c.Rival.Play)
		ss.WriteString(wordNote(c.Play, c.Rival.Play))
	} else {
		fmt.Fprintf(&ss, "### Head to head: %s versus %s\n", f.Best.Play, c.Rival.Play)
		fmt.Fprintf(&ss, "%s is the play %s. Figures below are %s minus %s, so a "+
			"positive number is the recommended play's advantage.\n",
			c.Rival.Play, playSource(c), f.Best.Play, c.Rival.Play)
		ss.WriteString(wordNote(f.Best.Play, c.Rival.Play))
	}

	d := c.Deltas
	if d.Established {
		fmt.Fprintf(&ss, "The win%% gap is established: the 99%% confidence intervals do not overlap.\n")
	} else {
		fmt.Fprintf(&ss, "The win%% gap is NOT established: the 99%% confidence intervals overlap, "+
			"so the simulation has not shown one of these plays to be better than the other.\n")
	}

	fmt.Fprintf(&ss, "%-26s %+.2f\n", "Win% difference", d.WinPct)
	fmt.Fprintf(&ss, "%-26s %+.2f\n", "Equity difference", d.Equity)
	fmt.Fprintf(&ss, "%-26s %+d\n", "Score difference", d.Score)
	fmt.Fprintf(&ss, "%-26s %+.2f  (%s vs %s)\n", "Leave value difference", d.LeaveValue,
		dashIfEmpty(f.Best.Leave), dashIfEmpty(c.Rival.Leave))
	fmt.Fprintf(&ss, "%-26s %+.2f mean, %+.2f bingo%%\n", "Opponent's reply", d.OppMeanScore, d.OppBingoPct)
	fmt.Fprintf(&ss, "%-26s %+.2f mean, %+.2f bingo%%\n", "Our next turn", d.OurMeanScore, d.OurBingoPct)
	// Expected points, not a count of chances: the number is what each play's
	// big follow-ups add to its next turn over a turn without them.
	fmt.Fprintf(&ss, "%-26s %s after %s, %s after %s\n", "Big follow-up upside",
		upsidePhrase(d.BestUpside), f.Best.Play, upsidePhrase(d.RivalUpside), c.Rival.Play)
	// Which makes the next-turn line above divisible, and it has to be
	// divided: the mean difference and the upside difference are one fact
	// counted twice, and a model given both without the split will argue from
	// each of them in turn.
	if d.SplitKnown {
		fmt.Fprintf(&ss, "The %+.2f next-turn difference is %+.2f of big chances and %+.2f of "+
			"ordinary turns.\n", d.OurMeanScore, d.ChancesShare, d.OrdinaryShare)
	}

	// What their play had going for it, worked out here so it doesn't have to
	// be guessed at from a table of figures that are all against it.
	if len(c.RivalStrengths) > 0 {
		fmt.Fprintf(&ss, "What %s had going for it: %s.\n", c.Rival.Play,
			strings.Join(c.RivalStrengths, "; "))
	} else {
		fmt.Fprintf(&ss, "%s leads on nothing measured here - not the score, not the "+
			"leave, not what the opponent gets back.\n", c.Rival.Play)
	}

	writeOpportunities(&ss, "Chances only in the sampled follow-ups after "+f.Best.Play, c.OnlyBest)
	writeOpportunities(&ss, "Chances only in the sampled follow-ups after "+c.Rival.Play, c.OnlyRival)

	// The rival's own chances, so "your play had nothing like this" is a
	// statement about data rather than an absence the model has to infer.
	if s := renderChances("Follow-up chances after "+c.Rival.Play+":",
		c.Rival, c.ChanceBaseline, c.RivalChances); s != "" {
		ss.WriteString(s)
	} else {
		fmt.Fprintf(&ss, "No follow-up after %s clears the bar for a big chance.\n", c.Rival.Play)
	}
	return ss.String()
}

// upsidePhrase is what a play's big chances are worth, or that it has none.
// Zero is not a small upside, it is the absence of a chance that cleared the
// bar, and the two have to read differently: every figure in this section is
// one the model is instructed to quote, so a zero formatted like a
// measurement comes back out at the reader as "your follow-up upside is 0.0"
// - a field name and a number, which tells a player nothing and sounds like
// a verdict on their play. Words can only be paraphrased.
func upsidePhrase(upside float64) string {
	if upside <= 0 {
		return "no big follow-up chance"
	}
	return fmt.Sprintf("%.1f pts", upside)
}

// hiddenWord is the word a play's notation hides, and nothing when it hides
// none: a play with no playthrough is already spelled out, and annotating
// 2J TOQUE with "makes TOQUE" is noise on every row that needs no help.
func hiddenWord(play string) string {
	if !strings.Contains(play, "(") {
		return ""
	}
	return WordFormed(play)
}

// wordNote spells out whichever plays in the head-to-head have a word hidden
// by their notation. The reader's own play is usually the one that does, and
// this is the section the explanation gets written around, so naming BELFRIED
// here is what stops a player being told about the play FRIED - which is not
// the play they made, and not a word they can look up.
func wordNote(plays ...string) string {
	seen := map[string]bool{}
	out := []string{}
	for _, p := range plays {
		w := hiddenWord(p)
		if w == "" || seen[p] {
			continue
		}
		seen[p] = true
		out = append(out, fmt.Sprintf("%s makes the word %s", p, w))
	}
	if len(out) == 0 {
		return ""
	}
	return strings.Join(out, ", and ") + ". Name each play by the whole word it makes, " +
		"never by the letters outside the parentheses alone.\n"
}

func playSource(c *Comparison) string {
	if c.FromHistory {
		return "the reader actually made"
	}
	return "the reader asked about"
}

func writeOpportunities(ss *strings.Builder, heading string, fs []*FollowupFact) {
	if len(fs) == 0 {
		return
	}
	fmt.Fprintf(ss, "%s:\n", heading)
	for _, fu := range fs {
		kind := "big chance"
		if fu.IsSetup {
			kind = "setup"
		}
		fmt.Fprintf(ss, "  %-22s %8s pts  %5.2f%% of the time  upside %+.1f  (%s)\n",
			fu.Play, scoreRange(fu.MinScore, fu.MaxScore), fu.Pct, fu.Upside, kind)
	}
}

func (f *PositionFacts) renderPosition() string {
	var ss strings.Builder
	ss.WriteString("### Position\n")
	fmt.Fprintf(&ss, "Our rack: %s (%s). Phase: %s.\n", f.Rack, f.Lexicon, f.Phase)
	switch {
	case f.Spread == 0:
		ss.WriteString("The game is tied.\n")
	case f.Spread > 0:
		fmt.Fprintf(&ss, "We are ahead by %d points.\n", f.Spread)
	default:
		fmt.Fprintf(&ss, "We are behind by %d points.\n", -f.Spread)
	}
	fmt.Fprintf(&ss, "%d tiles are unseen to us: %d in the bag and %d on our opponent's rack.\n",
		f.UnseenCount, f.BagCount, f.OppRackSize)
	fmt.Fprintf(&ss, "Unseen tiles: %d vowels, %d consonants, %d blanks.\n",
		f.UnseenVowels, f.UnseenConsonants, f.UnseenBlanks)
	if len(f.UnseenPowerTiles) > 0 {
		fmt.Fprintf(&ss, "Unseen power tiles: %s.\n", strings.Join(f.UnseenPowerTiles, " "))
	}
	return ss.String()
}

func (f *PositionFacts) renderCandidates() string {
	var ss strings.Builder
	// A sim with a stopping condition rolls the plays in contention out far
	// more than the ones it gave up on, so one count for the whole sim would
	// hide how little some of these numbers rest on.
	uneven := false
	for i := range f.Candidates {
		if f.Candidates[i].Rollouts != f.Candidates[0].Rollouts {
			uneven = true
			break
		}
	}
	switch {
	case uneven:
		ss.WriteString("### Candidate plays, best first\n")
	case f.BestArm:
		// Its budget ran out before any play was preferred: every play had
		// the same rollouts, and the pick still goes first.
		fmt.Fprintf(&ss, "### Candidate plays, best first (%d iterations)\n", f.Iterations)
	default:
		fmt.Fprintf(&ss, "### Candidate plays, best win%% first (%d iterations)\n", f.Iterations)
	}
	ss.WriteString("Intervals are 99% confidence. ❌ marks plays the sim cut off early.\n")
	if uneven {
		ss.WriteString("The sim spent its rollouts on the plays in contention: " +
			"a play with few rollouts was clearly worse, and its numbers are rough.\n")
	}
	if uneven || f.BestArm {
		ss.WriteString("The first play is the sim's pick; a play it could not tell apart from it may show a slightly higher win%.\n")
	}
	fmt.Fprintf(&ss, "%-20s %-12s %-6s %-15s %s", "Play", "Leave", "Score", "Win%", "Equity")
	if uneven {
		ss.WriteString("          Rollouts")
	}
	ss.WriteString("\n")
	for i := range f.Candidates {
		c := &f.Candidates[i]
		mark := ""
		if c.Ignored {
			mark = " ❌"
		}
		notes := []string{}
		// The word first: everything else about a play is a fact about a word
		// the reader has to have read correctly to begin with.
		if w := hiddenWord(c.Play); w != "" {
			notes = append(notes, "makes "+w)
		}
		if c.IsBingo {
			notes = append(notes, "bingo")
		}
		if c.UsesBlank {
			notes = append(notes, "spends a blank")
		}
		note := ""
		if len(notes) > 0 {
			note = "  (" + strings.Join(notes, ", ") + ")"
		}
		equity := fmt.Sprintf("%.2f±%.2f", c.Equity, c.EquityCI)
		if uneven {
			equity = fmt.Sprintf("%-16s %-8d", equity, c.Rollouts)
		}
		fmt.Fprintf(&ss, "%-20s %-12s %-6d %-15s %s%s%s\n",
			c.Play, dashIfEmpty(c.Leave), c.Score,
			fmt.Sprintf("%.2f±%.2f", c.WinPct, c.WinPctCI),
			equity, note, mark)
	}
	if f.Flags["equity_sacrifice"] {
		if f.bestHasTopWinPct() {
			fmt.Fprintf(&ss, "Note: %s has the highest equity but %s has the highest win%%.\n",
				f.BestByEquity.Play, f.Best.Play)
		} else {
			fmt.Fprintf(&ss, "Note: %s has the highest equity, but the sim picked %s.\n",
				f.BestByEquity.Play, f.Best.Play)
		}
	}
	return ss.String()
}

// bestHasTopWinPct is whether no candidate shows a higher win% than the
// best play (a best-arm sim's pick may not).
func (f *PositionFacts) bestHasTopWinPct() bool {
	for i := range f.Candidates {
		if f.Candidates[i].WinPct > f.Best.WinPct {
			return false
		}
	}
	return true
}

// renderPlies shows only the next two plies. The simulation looks further than
// that, and the win% already accounts for it, but nobody can reason usefully
// about the mean score five plies out.
func (f *PositionFacts) renderPlies() string {
	var ss strings.Builder
	ss.WriteString("### Next two plies per candidate\n")
	// Where rollouts reached an empty bag, their moves after it are those
	// of the endgame search's line: a column says how many.
	searched := false
	for i := range f.Candidates {
		for _, p := range f.Candidates[i].Plies {
			searched = searched || p.Searched > 0
		}
	}
	if searched {
		ss.WriteString("Endgame%: of the rollouts at that ply, the share whose move there came from an " +
			"endgame search's line, the bag having emptied: a move the search found that wins (or " +
			"the best try where none does), not necessarily the highest scoring.\n")
	}
	for ply := 1; ply <= 2; ply++ {
		who := "opponent's reply"
		if ply == 2 {
			who = "our next turn"
		}
		fmt.Fprintf(&ss, "Ply %d (%s)\n", ply, who)
		// The share of big replies goes in this table rather than in a section
		// of its own: it is the same measurement as the mean beside it, and it
		// is the one that says whether a play left the board dangerous. The
		// stdev barely moves between plays that differ a lot in it.
		big := ""
		if ply == 1 {
			big = fmt.Sprintf("%d+%%", simstats.BigReplyScore)
		}
		eg := ""
		if searched {
			eg = "Endgame%"
		}
		writeRow(&ss, fmt.Sprintf("%-20s %-9s %-9s %-9s %-9s %s", "Play", "Mean", "Stdev", "Bingo%", eg, big))
		for i := range f.Candidates {
			c := &f.Candidates[i]
			for _, p := range c.Plies {
				if p.Ply != ply {
					continue
				}
				share := ""
				if searched && p.Iterations > 0 {
					share = fmt.Sprintf("%.0f", 100*float64(p.Searched)/float64(p.Iterations))
				}
				writeRow(&ss, fmt.Sprintf("%-20s %-9.2f %-9.2f %-9.2f %-9s %s", c.Play,
					p.MeanScore, p.Stdev, p.BingoPct, share, bigReplyCell(f.Lanes, c.Play, ply)))
			}
		}
		ss.WriteString("\n")
	}
	return ss.String()
}

// renderEndgames says, for each candidate, how many of its rollouts emptied
// the bag and were scored by searching the endgame, and how those came out:
// near the end, that is most of what decides the win %.
func (f *PositionFacts) renderEndgames() string {
	reached := false
	for i := range f.Candidates {
		reached = reached || f.Candidates[i].EndgameRollouts > 0
	}
	if !reached {
		return ""
	}
	var ss strings.Builder
	ss.WriteString("### Endgames the rollouts reached\n")
	ss.WriteString("Rollouts that emptied the bag were scored by searching the endgame (a short " +
		"search, then played out to the end), not played on with static moves.\n")
	writeRow(&ss, fmt.Sprintf("%-20s %-12s %s", "Play", "Reached%", "Won%"))
	for i := range f.Candidates {
		c := &f.Candidates[i]
		if c.EndgameRollouts == 0 || c.Rollouts == 0 {
			continue
		}
		writeRow(&ss, fmt.Sprintf("%-20s %-12.0f %.1f", c.Play,
			100*float64(c.EndgameRollouts)/float64(c.Rollouts), c.EndgameWinPct))
	}
	return ss.String()
}

// renderFollowupVerdicts is the part that used to be the model's job: working
// out which follow-up plays are worth building a turn around. Both judgments
// here are ones it does badly - whether a play is a setup comes from replaying
// the position, and whether a chance is big comes from weighing its size
// against how often it happens, which a percentage on its own hides.
func (f *PositionFacts) renderFollowupVerdicts() string {
	return renderChances("### Follow-up chances after "+f.Best.Play+
		" (already checked against the board)", f.Best, f.ChanceBaseline, f.Chances)
}

func renderChances(heading string, play *simstats.CandidateStats,
	baseline float64, chances []*FollowupCluster) string {

	worth := []*FollowupCluster{}
	for _, ch := range chances {
		if ch.Worthwhile() {
			worth = append(worth, ch)
		}
	}
	if len(worth) == 0 {
		return ""
	}
	// Biggest first: the ordering is itself a hint about what to lead with.
	sort.Slice(worth, func(i, j int) bool { return worth[i].Upside > worth[j].Upside })

	var ss strings.Builder
	ss.WriteString(heading + "\n")
	// Only the baseline: the play's mean next turn is already in the ply
	// table, and why the baseline leaves these chances out is a fact about
	// this code rather than about the position. Naming the number is enough
	// to read it by; explaining it invites the model to explain it back.
	fmt.Fprintf(&ss, "An ordinary next turn here - one where none of these chances comes up - "+
		"is worth about %.0f points. Upside is what a chance is worth on top of that: how "+
		"often it comes up times how much bigger it is.\n", baseline)
	for _, ch := range worth {
		draw := "no draw needed"
		if d := drawList(ch.NeededDraws()); d != "" {
			draw = "needs " + d
		}
		notes := []string{}
		if ch.IsSetup {
			notes = append(notes, "SETUP: does not exist on the board until we play "+play.Play)
		} else {
			// Not a setup in the board sense, but still a consequence of this
			// play: every follow-up here is conditioned on the leave it left.
			notes = append(notes, "the board already allows it; the leave "+
				dashIfEmpty(play.Leave)+" plus the draw is what makes it available")
		}
		if ch.Requirement() == "requires opponent play" {
			notes = append(notes, "the opponent has to play something first for it to be legal")
		}
		fmt.Fprintf(&ss, "%-22s %8s pts  %5.2f%% of the time  upside %+.1f  (%s) - %s\n",
			ch.Label(), scoreRange(ch.MinScore, ch.MaxScore), ch.Pct, ch.Upside, draw,
			strings.Join(notes, "; "))
		// One hook reached four ways is one chance, but a coach still has to
		// name the play. Without this the reader is told about "(QUAD) in row
		// 2" and never learns that the 52-pointer is RUPLY.
		if ch.Grouped() {
			for _, p := range ch.Plays {
				fmt.Fprintf(&ss, "    %-20s %4d pts  %5.2f%% of the time\n",
					p.Play, int(p.AvgScore()+0.5), p.Pct)
			}
		}
	}
	return ss.String()
}

// renderBoardFindings is the whole of what the prompt says about the board.
// It used to be a set of lane tables and a page of rules for reading them; the
// tables turned out to be raw material for a defensive story about whichever
// play was being explained, since some lane is always quieter after one play
// than another. What ships now is the conclusion, and only when there is one:
// no finding means the board is not the reason, and an absent section asks for
// nothing back.
func (f *PositionFacts) renderBoardFindings() string {
	if len(f.BoardFindings) == 0 {
		return ""
	}
	var ss strings.Builder
	ss.WriteString("### What the board does\n")
	ss.WriteString("Checked against the simulation and against the board. This is the " +
		"only positional fact you have: say it in your own words and stop there.\n")
	for _, fi := range f.BoardFindings {
		ss.WriteString(boardFindingText(f.Best.Play, fi))
	}
	return ss.String()
}

func boardFindingText(bestPlay string, fi *BoardFinding) string {
	var ss strings.Builder
	// Led by whichever of the two measures actually established the finding. A
	// play can hold the opponent to the same mean and still take away the big
	// turns, and quoting the two means first would have the reader checking a
	// difference of half a point.
	if abs(fi.Best.MeanScore-fi.RivalReply.MeanScore) >= defenseMeanMin {
		holds := "holds the opponent to less than"
		if !fi.Tighter {
			holds = "leaves the opponent better off than"
		}
		fmt.Fprintf(&ss, "%s %s %s: their next turn averages %.1f against %.1f, and is "+
			"worth %d or more %.1f%% of the time against %.1f%%.\n",
			bestPlay, holds, fi.Rival, fi.Best.MeanScore, fi.RivalReply.MeanScore,
			simstats.BigReplyScore, fi.Best.BigPct, fi.RivalReply.BigPct)
	} else {
		gives := "gives the opponent fewer big turns than"
		if !fi.Tighter {
			gives = "gives the opponent more big turns than"
		}
		fmt.Fprintf(&ss, "%s %s %s: a reply worth %d or more comes %.1f%% of the time "+
			"against %.1f%%, though their mean next turn is much the same either way "+
			"(%.1f against %.1f).\n",
			bestPlay, gives, fi.Rival, simstats.BigReplyScore, fi.Best.BigPct,
			fi.RivalReply.BigPct, fi.Best.MeanScore, fi.RivalReply.MeanScore)
	}
	if fi.Lane == "" {
		return ss.String()
	}
	// Busy side first, with its mean. The other side's mean is a handful of
	// samples and says nothing; what the reader needs is what the lane was
	// paying whoever had it, and then that it dries up.
	busy, busyPct, busyMean := fi.Rival, fi.RivalPct, fi.RivalMean
	quiet, quietPct := bestPlay, fi.BestPct
	if fi.BestPct > fi.RivalPct {
		busy, busyPct, busyMean = bestPlay, fi.BestPct, fi.BestMean
		quiet, quietPct = fi.Rival, fi.RivalPct
	}
	fmt.Fprintf(&ss, "  It is %s that separates them: after %s, %.1f%% of their replies "+
		"land there for a mean of %.1f, against %.1f%% after %s.%s\n",
		fi.Lane, busy, busyPct, busyMean, quietPct, quiet, mechanismClause(fi))
	return ss.String()
}

// mechanismClause says how the lane got that way, and says nothing when the
// two plays' own squares don't settle it. Being in a lane is not by itself
// blocking it - a play can just as easily give the opponent something to hook
// onto - so the clause is only ever the geometry and the measured shares read
// together.
func mechanismClause(fi *BoardFinding) string {
	switch fi.Mechanism {
	case MechanismTakesSpot:
		return fmt.Sprintf(" %s is played in %s itself, taking the scoring spot in it.",
			fi.MechanismPlay, fi.Lane)
	case MechanismCrosses:
		return fmt.Sprintf(" %s puts its own tiles across %s.", fi.MechanismPlay, fi.Lane)
	case MechanismOpens:
		return fmt.Sprintf(" %s runs its own tiles through %s, which is what the replies "+
			"there are answering.", fi.MechanismPlay, fi.Lane)
	}
	return ""
}

// writeRow writes a padded table row without the padding that ran off the end
// of it: the last column is empty on the ply we have no big-reply figures for.
func writeRow(ss *strings.Builder, row string) {
	ss.WriteString(strings.TrimRight(row, " ") + "\n")
}

// bigReplyCell is how often the opponent's reply was a big one, for the plays
// we have logged replies for. It is blank for the rest rather than zero: a
// play whose replies were never sampled did not hold anyone to anything.
func bigReplyCell(lanes []*LaneComparison, play string, ply int) string {
	if ply != 1 {
		return ""
	}
	for _, lc := range lanes {
		if lc.Play == play && lc.Reply.Known {
			return fmt.Sprintf("%.2f", lc.Reply.BigPct)
		}
	}
	return "-"
}

func footprintOf(lc *LaneComparison) *simstats.Footprint {
	if lc == nil || lc.Stats == nil {
		return nil
	}
	return lc.Stats.Footprint
}

func abs(f float64) float64 {
	if f < 0 {
		return -f
	}
	return f
}

func lanePct(l *simstats.LaneStat) float64 {
	if l == nil {
		return 0
	}
	return l.Pct
}

func laneMean(l *simstats.LaneStat) float64 {
	if l == nil {
		return 0
	}
	return l.MeanScore
}

func dashIfEmpty(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func scoreRange(lo, hi int) string {
	if lo == hi {
		return fmt.Sprintf("%d", hi)
	}
	return fmt.Sprintf("%d-%d", lo, hi)
}

// drawList renders the alternative draws that unlock a play: "{B} or {C}".
// An empty alternative means one route needs no draw at all.
func drawList(draws []string) string {
	opts := []string{}
	for _, d := range draws {
		if d == "" {
			opts = append(opts, "no draw")
			continue
		}
		opts = append(opts, "{"+d+"}")
	}
	if len(opts) == 0 {
		return ""
	}
	return strings.Join(opts, " or ")
}
