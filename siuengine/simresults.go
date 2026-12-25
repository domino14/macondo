package siuengine

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/simstats"
	"github.com/domino14/macondo/turnplayer"
)

// SimResults reads the engine's last sim's results (SIU's `result`
// queries, kept until the engine's next `position` or `go`) for simstats:
// the heat maps, follow-ups, scores, lanes and tiles behind the shell's
// `sim heatmap`, `playstats` and `tilestats`, and the GUI's sim details.
// Plays are written as the shell writes them (simstats.Normalize reads
// them).
type SimResults struct {
	Engine *Engine
	// Game is the position simmed.
	Game *game.Game
	// Lowercase reads plays' tiles written in lower case (the shell's
	// `set lower`).
	Lowercase bool
	// Plies is a simmed play's last report by ply (for BingoPct), false
	// if it wasn't simmed.
	Plies func(m *move.Move) ([]SimPly, bool)
	// Failed, if set, is an engine failure as the caller words it.
	Failed func(error) error
}

var _ simstats.EngineResults = (*SimResults)(nil)

// query runs `result <args>` and returns its lines.
func (r *SimResults) query(args string) ([]string, error) {
	lines, err := r.Engine.Command("result " + args)
	var refused *RefusedError
	if errors.As(err, &refused) && strings.HasPrefix(refused.Msg, "bad-move ") {
		return nil, errors.New("that play wasn't among the plays simmed")
	}
	if refused != nil && refused.Msg == "no-result no-summaries" {
		return nil, errors.New("the sim didn't keep what followed its plays (too many of them, for the memory it takes): sim fewer")
	}
	if err != nil && r.Failed != nil {
		return nil, r.Failed(err)
	}
	return lines, err
}

// SIUPlay writes a play written as the shell writes it (`8D QAT`, `8D
// Q(A)T`, `(Pass)`, `(exch ABC)`) in SIU's notation.
func (r *SimResults) SIUPlay(play string) (string, error) {
	norm := simstats.Normalize(play)
	if norm == "pass" {
		return "pass", nil
	}
	if ex, ok := strings.CutPrefix(norm, "exchange "); ok {
		return "ex." + ex, nil
	}
	tp := &turnplayer.BaseTurnPlayer{Game: r.Game}
	m, err := tp.ParseMove(r.Game.PlayerOnTurn(), r.Lowercase, strings.Fields(norm), false)
	if err != nil {
		return "", err
	}
	return MoveToSIU(m, r.Game.Board(), r.Game.Alphabet()), nil
}

func (r *SimResults) Heatmap(play string, ply int) ([]int, error) {
	p, err := r.SIUPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("heatmap %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	f := lineWith(lines, "info heatmap ")
	for i, t := range f {
		if t == "counts" {
			out := make([]int, 0, len(f)-i-1)
			for _, c := range f[i+1:] {
				n, err := strconv.Atoi(c)
				if err != nil {
					return nil, err
				}
				out = append(out, n)
			}
			return out, nil
		}
	}
	return nil, errors.New("the engine gave no heat map")
}

func (r *SimResults) Followups(play string, ply int) ([]simstats.Followup, error) {
	p, err := r.SIUPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("followups %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	var out []simstats.Followup
	for _, l := range lines {
		f := strings.Fields(l)
		if len(f) < 2 || f[1] != "followup" {
			continue
		}
		count, _ := strconv.Atoi(fieldOf(f, "count"))
		score, _ := strconv.Atoi(fieldOf(f, "score"))
		out = append(out, simstats.Followup{
			Play:  ShellDescription(fieldOf(f, "reply")),
			Count: count,
			Score: score,
			Bingo: fieldOf(f, "bingo") == "1",
		})
	}
	return out, nil
}

func (r *SimResults) Scores(play string, ply int) (map[int]int, error) {
	p, err := r.SIUPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("scores %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	out := map[int]int{}
	f := lineWith(lines, "info scores ")
	for i, t := range f {
		if t != "counts" {
			continue
		}
		for _, sc := range f[i+1:] {
			a, b, ok := strings.Cut(sc, ":")
			if !ok {
				continue
			}
			score, err1 := strconv.Atoi(a)
			n, err2 := strconv.Atoi(b)
			if err1 != nil || err2 != nil {
				return nil, fmt.Errorf("bad score count %q", sc)
			}
			out[score] = n
		}
	}
	return out, nil
}

func (r *SimResults) Tiles() (map[tilemapping.MachineLetter]int, map[tilemapping.MachineLetter]int, int, error) {
	lines, err := r.query("tiles")
	if err != nil {
		return nil, nil, 0, err
	}
	present := map[tilemapping.MachineLetter]int{}
	count := map[tilemapping.MachineLetter]int{}
	racks := 0
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case len(f) >= 8 && f[1] == "tiles" && f[2] == "tile":
			mls, err := tilemapping.ToMachineLetters(f[3], r.Game.Alphabet())
			if err != nil || len(mls) != 1 {
				continue
			}
			present[mls[0]], _ = strconv.Atoi(fieldOf(f, "present"))
			count[mls[0]], _ = strconv.Atoi(fieldOf(f, "count"))
		case len(f) >= 4 && f[1] == "tiles":
			racks, _ = strconv.Atoi(fieldOf(f, "racks"))
		}
	}
	return present, count, racks, nil
}

func (r *SimResults) Leave(play string) (string, error) {
	p, err := r.SIUPlay(play)
	if err != nil {
		return "", err
	}
	m, err := MoveFromSIU(r.Game, p)
	if err != nil {
		return "", err
	}
	return m.LeaveString(), nil
}

func (r *SimResults) BingoPct(play string, ply int) (float64, error) {
	p, err := r.SIUPlay(play)
	if err != nil {
		return 0, err
	}
	m, err := MoveFromSIU(r.Game, p)
	if err != nil {
		return 0, err
	}
	if r.Plies == nil {
		return 0, errors.New("the sim's report isn't kept")
	}
	plies, ok := r.Plies(m)
	if !ok {
		return 0, errors.New("that play wasn't among the plays simmed")
	}
	if ply < len(plies) {
		return plies[ply].BingoPct, nil
	}
	return 0, nil
}

func (r *SimResults) Lanes(play string, ply int) (*simstats.EngineLanes, error) {
	p, err := r.SIUPlay(play)
	if err != nil {
		return nil, err
	}
	lines, err := r.query(fmt.Sprintf("lanes %s %d", p, ply+1))
	if err != nil {
		return nil, err
	}
	return parseLanes(lines, r.Game.Board().Dim()), nil
}

// parseLanes reads the engine's lanes: `info lane move <m> ply <n> lane
// <row or column> count ...` each, then `info lanes move <m> ply <n>
// total ...`.
func parseLanes(lines []string, dim int) *simstats.EngineLanes {
	el := &simstats.EngineLanes{}
	for _, l := range lines {
		f := strings.Fields(l)
		switch {
		case len(f) > 8 && f[1] == "lane":
			// The lane's own key, past the line's tag (also "lane").
			lane := fieldOf(f[2:], "lane")
			e := simstats.EngineLane{}
			if n, err := strconv.Atoi(lane); err == nil {
				e.Index = n - 1
			} else if len(lane) == 1 && lane[0] >= 'A' && int(lane[0]-'A') < dim {
				e.Vertical, e.Index = true, int(lane[0]-'A')
			} else {
				continue
			}
			e.Count, _ = strconv.Atoi(fieldOf(f, "count"))
			e.MeanScore, _ = strconv.ParseFloat(fieldOf(f, "meanscore"), 64)
			e.MaxScore, _ = strconv.Atoi(fieldOf(f, "maxscore"))
			e.Bingos, _ = strconv.Atoi(fieldOf(f, "bingos"))
			e.Best = ShellDescription(fieldOf(f, "best"))
			el.Lanes = append(el.Lanes, e)
		case len(f) > 8 && f[1] == "lanes":
			el.Total, _ = strconv.Atoi(fieldOf(f, "total"))
			el.Placements, _ = strconv.Atoi(fieldOf(f, "placements"))
			el.SingleTile, _ = strconv.Atoi(fieldOf(f, "single"))
			el.Scoreless, _ = strconv.Atoi(fieldOf(f, "scoreless"))
		}
	}
	return el
}

// ShellDescription writes a move the engine wrote (`8D.Q(A)T`, `ex.ABC`,
// `pass`) as the shell describes moves (MoveDescriptionWithPlaythrough).
func ShellDescription(siu string) string {
	switch {
	case siu == "pass":
		return "(Pass)"
	case strings.HasPrefix(siu, "ex."):
		return "(exch " + strings.TrimPrefix(siu, "ex.") + ")"
	}
	coords, word, ok := strings.Cut(siu, ".")
	if !ok {
		return siu
	}
	return fmt.Sprintf("%3v %s", coords, word)
}

// fieldOf is the value after key in fields, or "".
func fieldOf(fields []string, key string) string {
	for i := 0; i+1 < len(fields); i++ {
		if fields[i] == key {
			return fields[i+1]
		}
	}
	return ""
}

// lineWith is the first of lines starting with prefix, split.
func lineWith(lines []string, prefix string) []string {
	for _, l := range lines {
		if strings.HasPrefix(l, prefix) {
			return strings.Fields(l)
		}
	}
	return nil
}
