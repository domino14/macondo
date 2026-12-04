// Package session holds a game being looked at and edited: its record,
// the game at any turn of it, and edits made at any turn (plays,
// exchanges, passes, challenges, racks). A move made at an earlier turn
// starts a variation, a line of its own, and keeps the line it parts from,
// as the shell's variations do. The GUI edits games through it.
package session

import (
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/domino14/word-golib/tilemapping"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

// Session is a game's lines, the rules they are played under, and the
// line being looked at, its current line.
type Session struct {
	rules *game.GameRules
	// lines are the main line, then the variations, in the order they
	// were made. A line is a whole record: where two part is where their
	// moves first differ.
	lines  []*Line
	cur    *Line
	nextID int
}

// Line is a line of play: the main line, whose ID is 0, or a variation.
type Line struct {
	ID      int
	history *pb.GameHistory
}

// History is the line's record. It is the session's own: don't change it.
func (l *Line) History() *pb.GameHistory { return l.history }

func newSession(rules *game.GameRules, h *pb.GameHistory) *Session {
	main := &Line{ID: 0, history: h}
	return &Session{rules: rules, lines: []*Line{main}, cur: main, nextID: 1}
}

// Load loads a game's record from source (as gamesource.History takes it).
func Load(cfg *config.Config, source string) (*Session, error) {
	h, err := gamesource.History(cfg, source)
	if err != nil {
		return nil, err
	}
	return FromHistory(cfg, h)
}

// NewGame is what a new game is played with.
type NewGame struct {
	// Players are the players' names, the one who goes first first.
	Players [2]string
	// Lexicon is the lexicon, "" for the config's default.
	Lexicon string
	// Variant is the variant, "" for classic; the super variants play on
	// the 21x21 board.
	Variant       game.Variant
	ChallengeRule pb.ChallengeRule
}

// New starts a game: no turns yet, and no racks known (a play draws its
// tiles, as where a record doesn't say). Its lexicon is fetched if it
// isn't on disk.
func New(cfg *config.Config, ng NewGame) (*Session, error) {
	players := make([]*pb.PlayerInfo, 2)
	for i, name := range ng.Players {
		name = strings.Join(strings.Fields(name), " ")
		if name == "" {
			name = fmt.Sprintf("Player %d", i+1)
		}
		// A nickname is one word, as a GCG writes it.
		players[i] = &pb.PlayerInfo{Nickname: strings.ReplaceAll(name, " ", "_"), RealName: name}
	}
	if players[0].Nickname == players[1].Nickname {
		return nil, errors.New("the players need different names")
	}
	lexicon := strings.ToUpper(strings.TrimSpace(ng.Lexicon))
	if lexicon == "" {
		lexicon = strings.ToUpper(cfg.GetString(config.ConfigDefaultLexicon))
	}
	if _, err := tilemapping.ProbableLetterDistributionName(lexicon); err != nil {
		return nil, fmt.Errorf("Macondo can't tell which tiles %s plays with", lexicon)
	}
	variant, layout := ng.Variant, board.CrosswordGameLayout
	switch variant {
	case "":
		variant = game.VarClassic
	case game.VarClassic, game.VarWordSmog:
	case game.VarClassicSuper, game.VarWordSmogSuper:
		layout = board.SuperCrosswordGameLayout
	default:
		return nil, fmt.Errorf("there's no variant %q", variant)
	}
	h := &pb.GameHistory{
		Players:        players,
		Lexicon:        lexicon,
		Variant:        string(variant),
		BoardLayout:    layout,
		ChallengeRule:  ng.ChallengeRule,
		LastKnownRacks: []string{"", ""},
	}
	g, err := gamesource.Game(cfg, h)
	if err != nil {
		return nil, err
	}
	return newSession(g.Rules(), h), nil
}

// FromHistory makes a session of a record, which must replay to its end.
// A record without a challenge rule (GCG records none) gets DOUBLE, under
// which a phony in it replays.
func FromHistory(cfg *config.Config, h *pb.GameHistory) (*Session, error) {
	if h.ChallengeRule == pb.ChallengeRule_VOID {
		h.ChallengeRule = pb.ChallengeRule_DOUBLE
	}
	g, err := gamesource.Game(cfg, h)
	if err != nil {
		return nil, err
	}
	s := newSession(g.Rules(), h)
	if _, err := s.At(s.Turns()); err != nil {
		return nil, fmt.Errorf("the record doesn't replay: %w", err)
	}
	return s, nil
}

// History is the current line's record. It is the session's own: don't
// change it.
func (s *Session) History() *pb.GameHistory { return s.cur.history }

// Rules are the game's rules.
func (s *Session) Rules() *game.GameRules { return s.rules }

// Turns is the number of events in the record; the game is at turn t
// before its event t, and at Turns() at its end.
func (s *Session) Turns() int { return len(s.cur.history.Events) }

// At is the game at a turn, made from a copy of the record.
func (s *Session) At(turn int) (*game.Game, error) {
	if turn < 0 || turn > s.Turns() {
		return nil, fmt.Errorf("no turn %d: the game has %d", turn, s.Turns())
	}
	return game.NewFromHistory(clone(s.cur.history), s.rules, turn)
}

// Rack is the rack the record gives the player on turn at a turn, "" if
// it doesn't say (the game then deals them a random one).
func (s *Session) Rack(turn int) (string, error) {
	g, err := s.At(turn)
	if err != nil {
		return "", err
	}
	return s.RecordedRack(turn, g.PlayerOnTurn()), nil
}

// RecordedRack is the rack the record gives a player at a turn: at each
// turn before the end the player on turn's (the other's is ""), at the end
// both players'. "" where it doesn't say.
func (s *Session) RecordedRack(turn, player int) string {
	if turn < s.Turns() {
		if e := s.cur.history.Events[turn]; int(e.PlayerIndex) == player {
			return e.Rack
		}
		return ""
	}
	if r := s.cur.history.LastKnownRacks; len(r) > player {
		return r[player]
	}
	return ""
}

// Play plays a word at a turn: coords as in a GCG ("8D" across, "D8"
// down), word its letters from the first square (a lower-case letter is a
// blank; letters already on the board may be written or given as ".").
// rack is the rack the player holds; "" takes the record's, or, where the
// record doesn't say, exactly the tiles played, drawn from those unseen.
func (s *Session) Play(turn int, rack, coords, word string) error {
	return s.edit(turn, func(g *game.Game) (string, error) {
		coords = strings.ToUpper(strings.TrimSpace(coords))
		if !coordsRe.MatchString(coords) {
			return "", fmt.Errorf("%q isn't a square: 8D plays across from 8D, D8 down", coords)
		}
		if r, c, _ := move.FromBoardGameCoords(coords, false); r >= g.Board().Dim() || c >= g.Board().Dim() {
			return "", fmt.Errorf("%s isn't on the board", coords)
		}
		need := func() ([]tilemapping.MachineLetter, error) { return placed(g, coords, word) }
		if err := s.holdRack(g, turn, rack, need); err != nil {
			return "", err
		}
		m, err := g.CreateAndScorePlacementMove(coords, word, g.RackLettersFor(g.PlayerOnTurn()), false)
		if err != nil {
			return "", err
		}
		return "", g.PlayMove(m, true, 0)
	})
}

// Exchange exchanges tiles at a turn; rack as for Play.
func (s *Session) Exchange(turn int, rack, tiles string) error {
	return s.edit(turn, func(g *game.Game) (string, error) {
		mw, err := tilemapping.ToMachineWord(strings.ToUpper(tiles), g.Alphabet())
		if err != nil {
			return "", err
		}
		if len(mw) == 0 {
			return "", errors.New("no tiles to exchange")
		}
		need := func() ([]tilemapping.MachineLetter, error) { return mw, nil }
		if err := s.holdRack(g, turn, rack, need); err != nil {
			return "", err
		}
		leave, err := tilemapping.Leave(g.RackFor(g.PlayerOnTurn()).TilesOn(), mw, false)
		if err != nil {
			return "", fmt.Errorf("the rack doesn't hold %s", strings.ToUpper(tiles))
		}
		return "", g.PlayMove(move.NewExchangeMove(mw, leave, g.Alphabet()), true, 0)
	})
}

// Pass passes at a turn; rack as for Play (a pass needs none, and keeps
// the rack, so a known one stays known).
func (s *Session) Pass(turn int, rack string) error {
	return s.edit(turn, func(g *game.Game) (string, error) {
		p := g.PlayerOnTurn()
		if err := s.holdRack(g, turn, rack, nil); err != nil {
			return "", err
		}
		kept := ""
		if rack != "" || s.RecordedRack(turn, p) != "" {
			kept = g.RackLettersFor(p)
		}
		if err := g.PlayMove(move.NewPassMove(g.RackFor(p).TilesOn(), g.Alphabet()), true, 0); err != nil {
			return "", err
		}
		if kept == "" {
			// The rack the game dealt in place of the unknown one isn't
			// the record's.
			evts := g.History().Events
			evts[len(evts)-1].Rack = ""
		}
		return kept, nil
	})
}

// Challenge challenges the play just made, at the turn after it: a phony
// comes off, and a good play gets its bonus or costs the challenger the
// turn, by the game's challenge rule.
func (s *Session) Challenge(turn int) error {
	return s.edit(turn, func(g *game.Game) (string, error) {
		if turn == 0 || s.cur.history.Events[turn-1].Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
			return "", errors.New("there's no play to challenge")
		}
		_, err := g.ChallengeEvent(0, 0)
		return "", err
	})
}

// SetRack sets the rack a player holds at a turn. The record keeps the
// rack of the player on turn at each turn, which must hold the tiles that
// player then played, and both players' racks at its end.
func (s *Session) SetRack(turn, player int, rack string) error {
	if turn < 0 || turn > s.Turns() {
		return fmt.Errorf("no turn %d: the game has %d", turn, s.Turns())
	}
	if player != 0 && player != 1 {
		return fmt.Errorf("no player %d", player)
	}
	h := clone(s.cur.history)
	g, err := game.NewFromHistory(clone(h), s.rules, turn)
	if err != nil {
		return err
	}
	rack = strings.ToUpper(strings.TrimSpace(rack))
	mls, err := tilemapping.ToMachineLetters(rack, g.Alphabet())
	if err != nil {
		return err
	}
	if len(mls) > game.RackTileLimit {
		return fmt.Errorf("a rack holds at most %d tiles", game.RackTileLimit)
	}
	r := tilemapping.NewRack(g.Alphabet())
	r.Set(mls)
	rack = r.String() // in order, as the record keeps racks
	if turn < s.Turns() {
		e := h.Events[turn]
		if int(e.PlayerIndex) != player {
			return errors.New("the record keeps only the rack of the player on turn before the end")
		}
		if e.Type == pb.GameEvent_TILE_PLACEMENT_MOVE || e.Type == pb.GameEvent_EXCHANGE {
			m, err := game.MoveFromEvent(e, g.Alphabet(), g.Board())
			if err != nil {
				return err
			}
			if _, err := tilemapping.Leave(mls, m.Tiles(), m.Action() == move.MoveTypePlay); err != nil {
				return fmt.Errorf("%s doesn't hold the tiles played then", rack)
			}
		}
		e.Rack = rack
	} else {
		for len(h.LastKnownRacks) < 2 {
			h.LastKnownRacks = append(h.LastKnownRacks, "")
		}
		h.LastKnownRacks[player] = rack
	}
	if _, err := game.NewFromHistory(clone(h), s.rules, len(h.Events)); err != nil {
		return fmt.Errorf("%s doesn't fit the game: %w", rack, err)
	}
	// The lines that share the turn have the same rack there.
	if turn < s.Turns() {
		var shared []*pb.GameHistory
		for _, l := range s.lines {
			if l == s.cur || commonMoves(l.history.Events, h.Events) <= turn {
				continue
			}
			lh := clone(l.history)
			lh.Events[turn].Rack = rack
			if _, err := game.NewFromHistory(clone(lh), s.rules, len(lh.Events)); err != nil {
				return fmt.Errorf("%s doesn't fit variation %d: %w", rack, l.ID, err)
			}
			shared = append(shared, lh)
		}
		i := 0
		for _, l := range s.lines {
			if l != s.cur && commonMoves(l.history.Events, h.Events) > turn {
				l.history = shared[i]
				i++
			}
		}
	}
	s.cur.history = h
	return nil
}

// edit makes an edit on a copy of the current line, at a turn, and keeps
// the copy only if the edit succeeds (see keep). The copy then knows the
// racks that are known: at its end the opponent's if the line knew it
// there, not the mover's (they drew tiles; f may say otherwise, as a pass
// does).
func (s *Session) edit(turn int, f func(*game.Game) (moverRack string, err error)) error {
	if turn < 0 || turn > s.Turns() {
		return fmt.Errorf("no turn %d: the game has %d", turn, s.Turns())
	}
	h := clone(s.cur.history)
	g, err := game.NewFromHistory(h, s.rules, turn)
	if err != nil {
		return err
	}
	if g.Playing() == pb.PlayState_GAME_OVER {
		return errors.New("the game is over")
	}
	known := []string{"", ""}
	if turn == s.Turns() {
		copy(known, s.cur.history.LastKnownRacks)
	}
	mover := g.PlayerOnTurn()
	rack, err := f(g)
	if err != nil {
		return err
	}
	known[mover] = rack
	h.LastKnownRacks = known
	s.keep(turn, h)
	return nil
}

// keep keeps h, the current line cut at a turn with a move made there. A
// line that already has h's moves becomes the current line: the move made
// is the one it has. Otherwise h continues the current line if the turn is
// its end, and is a new variation if not.
func (s *Session) keep(turn int, h *pb.GameHistory) {
	for _, l := range s.lines {
		if commonMoves(l.history.Events, h.Events) == len(h.Events) {
			s.cur = l
			return
		}
	}
	if turn == s.Turns() {
		s.cur.history = h
		return
	}
	l := &Line{ID: s.nextID, history: h}
	s.nextID++
	s.lines = append(s.lines, l)
	s.cur = l
}

// Lines are the game's lines: the main line, then the variations.
func (s *Session) Lines() []*Line { return s.lines }

// Line is the current line.
func (s *Session) Line() *Line { return s.cur }

// Switch makes the line with an ID the current line.
func (s *Session) Switch(id int) error {
	l, _ := s.line(id)
	if l == nil {
		return fmt.Errorf("there's no variation %d", id)
	}
	s.cur = l
	return nil
}

// Delete deletes a line. The game keeps at least one; if the main line
// goes, the next line is the main line. If the current line goes, the
// main line is the current one.
func (s *Session) Delete(id int) error {
	l, i := s.line(id)
	if l == nil {
		return fmt.Errorf("there's no variation %d", id)
	}
	if len(s.lines) == 1 {
		return errors.New("the game has no other line")
	}
	s.lines = append(s.lines[:i], s.lines[i+1:]...)
	if i == 0 {
		s.lines[0].ID = 0
	}
	if s.cur == l {
		s.cur = s.lines[0]
	}
	return nil
}

// Promote makes a variation the main line; the main line takes its ID.
func (s *Session) Promote(id int) error {
	l, i := s.line(id)
	if l == nil {
		return fmt.Errorf("there's no variation %d", id)
	}
	if i == 0 {
		return nil
	}
	main := s.lines[0]
	main.ID, l.ID = l.ID, 0
	s.lines[0], s.lines[i] = l, main
	return nil
}

func (s *Session) line(id int) (*Line, int) {
	for i, l := range s.lines {
		if l.ID == id {
			return l, i
		}
	}
	return nil, -1
}

// Branch is where another line parts from the current one: at a turn of
// the current line (its end, if the other line goes on past it), the
// other line's move.
type Branch struct {
	Turn  int
	Line  int
	Event *pb.GameEvent
}

// Branches are where the other lines part from the current line, by turn,
// then in the lines' order. A line the current one goes on past has none.
func (s *Session) Branches() []Branch {
	var out []Branch
	for _, l := range s.lines {
		if l == s.cur {
			continue
		}
		n := commonMoves(l.history.Events, s.cur.history.Events)
		if n < len(l.history.Events) {
			out = append(out, Branch{Turn: n, Line: l.ID, Event: l.history.Events[n]})
		}
	}
	slices.SortStableFunc(out, func(a, b Branch) int { return a.Turn - b.Turn })
	return out
}

// Parts is the turn where a line parts from the main line: the number of
// moves they share.
func (s *Session) Parts(l *Line) int {
	return commonMoves(l.history.Events, s.lines[0].history.Events)
}

// commonMoves is the number of moves two records start with in common: the
// same kind of move by the same player, at the same place with the same
// tiles (their racks may differ, where one record knows a rack the other
// doesn't).
func commonMoves(a, b []*pb.GameEvent) int {
	n := 0
	for n < len(a) && n < len(b) && sameMove(a[n], b[n]) {
		n++
	}
	return n
}

func sameMove(a, b *pb.GameEvent) bool {
	return a.Type == b.Type && a.PlayerIndex == b.PlayerIndex && a.Position == b.Position &&
		a.PlayedTiles == b.PlayedTiles && a.Exchanged == b.Exchanged
}

// holdRack gives the player on turn the rack they play from: rack if
// given, else the record's, else (need, if not nil) exactly the tiles the
// move needs.
func (s *Session) holdRack(g *game.Game, turn int, rack string, need func() ([]tilemapping.MachineLetter, error)) error {
	p := g.PlayerOnTurn()
	switch {
	case rack != "":
		r, err := tilemapping.ToMachineLetters(strings.ToUpper(rack), g.Alphabet())
		if err != nil {
			return err
		}
		return setRack(g, p, r)
	case s.RecordedRack(turn, p) != "" || need == nil:
		return nil
	default:
		tiles, err := need()
		if err != nil {
			return err
		}
		return setRack(g, p, tiles)
	}
}

func setRack(g *game.Game, player int, tiles []tilemapping.MachineLetter) error {
	if len(tiles) > game.RackTileLimit {
		return fmt.Errorf("a rack holds at most %d tiles", game.RackTileLimit)
	}
	r := tilemapping.NewRack(g.Alphabet())
	r.Set(tiles)
	if err := g.SetRackFor(player, r); err != nil {
		return fmt.Errorf("%s aren't all unseen", tilemapping.MachineWord(tiles).UserVisible(g.Alphabet()))
	}
	return nil
}

// coordsRe matches a play's coordinates: row then column across, column
// then row down.
var coordsRe = regexp.MustCompile(`^(?:[1-9][0-9]?[A-Z]|[A-Z][1-9][0-9]?)$`)

// placed is the tiles a play takes from the rack: its letters on empty
// squares, a blank as the blank.
func placed(g *game.Game, coords, word string) ([]tilemapping.MachineLetter, error) {
	row, col, vertical := move.FromBoardGameCoords(coords, false)
	mw, err := tilemapping.ToMachineWord(word, g.Alphabet())
	if err != nil {
		return nil, err
	}
	b := g.Board()
	var tiles []tilemapping.MachineLetter
	for i, ml := range mw {
		r, c := row, col+i
		if vertical {
			r, c = row+i, col
		}
		if r >= b.Dim() || c >= b.Dim() {
			return nil, errors.New("the play runs off the board")
		}
		if ml == 0 || b.GetLetter(r, c) != 0 {
			continue // through a tile on the board
		}
		tiles = append(tiles, ml.IntrinsicTileIdx())
	}
	if len(tiles) == 0 {
		return nil, errors.New("the play places no tiles")
	}
	return tiles, nil
}

func clone(h *pb.GameHistory) *pb.GameHistory { return proto.Clone(h).(*pb.GameHistory) }
