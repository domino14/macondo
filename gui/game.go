package main

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/domino14/word-golib/tilemapping"
	"github.com/wailsapp/wails/v3/pkg/application"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

// Letter is one letter of the game's alphabet: as written, its score and
// how many of it the bag starts with ("?" is the blank).
type Letter struct {
	Letter string `json:"letter"`
	Score  int    `json:"score"`
	Count  int    `json:"count"`
}

// Tile is a tile on a square: its letter (lower case for a blank) and score.
type Tile struct {
	Row    int    `json:"row"`
	Col    int    `json:"col"`
	Letter string `json:"letter"`
	Blank  bool   `json:"blank"`
	Score  int    `json:"score"`
}

// Turn is one event of the game's record.
type Turn struct {
	Player     int    `json:"player"`
	Rack       string `json:"rack"`
	Kind       string `json:"kind"`
	Move       string `json:"move"`
	Score      int    `json:"score"`
	Cumulative int    `json:"cumulative"`
	Bingo      bool   `json:"bingo"`
	Note       string `json:"note"`
}

// Position is the game after a number of its turns.
type Position struct {
	Turns  int    `json:"turns"`
	OnTurn int    `json:"onTurn"`
	Scores []int  `json:"scores"`
	Tiles  []Tile `json:"tiles"`
	// Rack is the rack of the player on turn, "" when the record doesn't
	// say.
	Rack string `json:"rack"`
	// Last are the squares the last play covered.
	Last [][2]int `json:"last"`
	// Unseen is each letter's count not on the board or the rack on turn.
	Unseen  map[string]int `json:"unseen"`
	InBag   int            `json:"inBag"`
	Playing bool           `json:"playing"`
}

// GameView is a loaded game, every position of it included, so the
// frontend can go through it without asking again.
type GameView struct {
	Source    string     `json:"source"`
	Lexicon   string     `json:"lexicon"`
	Players   []string   `json:"players"`
	Dim       int        `json:"dim"`
	Bonuses   [][]string `json:"bonuses"`
	Alphabet  []Letter   `json:"alphabet"`
	Turns     []Turn     `json:"turns"`
	Positions []Position `json:"positions"`
}

// GenMove is a move from the engine's list.
type GenMove struct {
	Move   string  `json:"move"`
	Score  int     `json:"score"`
	Equity float64 `json:"equity"`
	Leave  string  `json:"leave"`
	Bingo  bool    `json:"bingo"`
	// Tiles are the tiles it places, to show on the board.
	Tiles []Tile `json:"tiles"`
}

// GameService loads games and lists their moves.
type GameService struct {
	cfg    *config.Config
	engine *Engine
	// initial is the game named on the command line, if any.
	initial string

	mu      sync.Mutex
	history *pb.GameHistory
	rules   *game.GameRules
}

// Load loads a game: a GCG file's path, a Woogles game's URL or woog:<id>,
// xt:<id> for cross-tables, or any URL of a GCG.
func (s *GameService) Load(source string) (*GameView, error) {
	source = strings.TrimSpace(source)
	if source == "" {
		return nil, errors.New("nothing to load")
	}
	h, err := gamesource.History(s.cfg, source)
	if err != nil {
		return nil, err
	}
	// GCG records no challenge rule, and under VOID a phony in the
	// record wouldn't replay: as the shell does, DOUBLE.
	if h.ChallengeRule == pb.ChallengeRule_VOID {
		h.ChallengeRule = pb.ChallengeRule_DOUBLE
	}
	g, err := gamesource.Game(s.cfg, h)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.history, s.rules = h, g.Rules()
	s.mu.Unlock()
	return s.view(source, h, g.Rules())
}

func (s *GameService) at(turns int) (*game.Game, error) {
	s.mu.Lock()
	h, rules := s.history, s.rules
	s.mu.Unlock()
	if h == nil {
		return nil, errors.New("no game loaded")
	}
	return game.NewFromHistory(h, rules, turns)
}

func (s *GameService) view(source string, h *pb.GameHistory, rules *game.GameRules) (*GameView, error) {
	ld := rules.LetterDistribution()
	tm := ld.TileMapping()
	v := &GameView{Source: source, Lexicon: h.Lexicon}
	for _, p := range h.Players {
		v.Players = append(v.Players, p.Nickname)
	}
	dist := ld.Distribution()
	for i := range int(tm.NumLetters()) {
		ml := tilemapping.MachineLetter(i)
		v.Alphabet = append(v.Alphabet, Letter{Letter: ml.UserVisible(tm, false), Score: ld.Score(ml), Count: int(dist[i])})
	}
	for _, e := range h.Events {
		v.Turns = append(v.Turns, turnOf(e))
	}
	var prev map[[2]int]bool
	for t := 0; t <= len(h.Events); t++ {
		g, err := game.NewFromHistory(h, rules, t)
		if err != nil {
			return nil, fmt.Errorf("turn %d: %w", t, err)
		}
		if t == 0 {
			b := g.Board()
			v.Dim = b.Dim()
			for r := range v.Dim {
				row := make([]string, v.Dim)
				for c := range v.Dim {
					row[c] = b.GetBonus(r, c).Name()
				}
				v.Bonuses = append(v.Bonuses, row)
			}
		}
		pos := position(g, ld, t)
		now := map[[2]int]bool{}
		for _, tl := range pos.Tiles {
			sq := [2]int{tl.Row, tl.Col}
			now[sq] = true
			if prev != nil && !prev[sq] {
				pos.Last = append(pos.Last, sq)
			}
		}
		prev = now
		v.Positions = append(v.Positions, pos)
	}
	return v, nil
}

func position(g *game.Game, ld *tilemapping.LetterDistribution, turns int) Position {
	tm := ld.TileMapping()
	b := g.Board()
	pos := Position{
		Turns:   turns,
		OnTurn:  g.PlayerOnTurn(),
		Scores:  []int{g.PointsFor(0), g.PointsFor(1)},
		Rack:    g.RackLettersFor(g.PlayerOnTurn()),
		InBag:   g.Bag().TilesRemaining(),
		Playing: g.Playing() == pb.PlayState_PLAYING,
		Unseen:  map[string]int{},
	}
	counts := append([]uint8(nil), ld.Distribution()...)
	for r := range b.Dim() {
		for c := range b.Dim() {
			ml := b.GetLetter(r, c)
			if ml == 0 {
				continue
			}
			pos.Tiles = append(pos.Tiles, tileOf(r, c, ml, ld))
			counts[ml.IntrinsicTileIdx()]--
		}
	}
	if rack := g.RackFor(g.PlayerOnTurn()); rack != nil {
		for _, ml := range rack.TilesOn() {
			counts[ml.IntrinsicTileIdx()]--
		}
	}
	for i, n := range counts {
		if n > 0 {
			pos.Unseen[tilemapping.MachineLetter(i).UserVisible(tm, false)] = int(n)
		}
	}
	return pos
}

func tileOf(r, c int, ml tilemapping.MachineLetter, ld *tilemapping.LetterDistribution) Tile {
	return Tile{Row: r, Col: c, Letter: ml.UserVisible(ld.TileMapping(), false), Blank: ml.IsBlanked(), Score: ld.Score(ml)}
}

func turnOf(e *pb.GameEvent) Turn {
	t := Turn{Player: int(e.PlayerIndex), Rack: e.Rack, Score: int(e.Score), Cumulative: int(e.Cumulative), Bingo: e.IsBingo, Note: e.Note}
	switch e.Type {
	case pb.GameEvent_TILE_PLACEMENT_MOVE:
		t.Kind, t.Move = "play", e.Position+" "+e.PlayedTiles
	case pb.GameEvent_EXCHANGE:
		t.Kind, t.Move = "exchange", "exch "+e.Exchanged
	case pb.GameEvent_PASS:
		t.Kind, t.Move = "pass", "pass"
	case pb.GameEvent_PHONY_TILES_RETURNED:
		t.Kind, t.Move = "phony", "phony taken off"
		t.Score = -int(e.LostScore)
	case pb.GameEvent_CHALLENGE_BONUS:
		t.Kind, t.Move = "bonus", "challenge bonus"
		t.Score = int(e.Bonus)
	case pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
		t.Kind, t.Move = "challenge", "challenge lost"
	case pb.GameEvent_CHALLENGE:
		t.Kind, t.Move = "challenge", "challenge"
	case pb.GameEvent_END_RACK_PTS:
		t.Kind, t.Move = "end", "2 × "+e.Rack
		t.Score = int(e.EndRackPoints)
	case pb.GameEvent_END_RACK_PENALTY:
		t.Kind, t.Move = "end", "− "+e.Rack
		t.Score = -int(e.LostScore)
	case pb.GameEvent_TIME_PENALTY:
		t.Kind, t.Move = "time", "time penalty"
		t.Score = -int(e.LostScore)
	}
	return t
}

// Moves lists the moves of the player on turn after turns of the game's
// turns, best first by static equity, at most n of them.
func (s *GameService) Moves(turns, n int) ([]GenMove, error) {
	g, err := s.at(turns)
	if err != nil {
		return nil, err
	}
	if g.RackFor(g.PlayerOnTurn()).NumTiles() == 0 {
		return nil, errors.New("the record doesn't say what the player on turn holds")
	}
	e, err := s.engine.get()
	if err != nil {
		return nil, err
	}
	moves, err := e.ListMoves(g, nil)
	if err != nil {
		return nil, err
	}
	ld := g.Rules().LetterDistribution()
	out := make([]GenMove, 0, min(n, len(moves)))
	for _, m := range moves[:min(n, len(moves))] {
		out = append(out, genMove(m, g.Board(), ld))
	}
	return out, nil
}

func genMove(m *move.Move, b *board.GameBoard, ld *tilemapping.LetterDistribution) GenMove {
	tm := ld.TileMapping()
	gm := GenMove{Move: m.ShortDescription(), Score: m.Score(), Equity: m.Equity(), Leave: m.Leave().UserVisible(tm), Bingo: m.BingoPlayed()}
	if m.Action() != move.MoveTypePlay {
		return gm
	}
	row, col, vertical := m.CoordsAndVertical()
	for i, ml := range m.Tiles() {
		r, c := row, col+i
		if vertical {
			r, c = row+i, col
		}
		if ml != 0 && b.GetLetter(r, c) == 0 {
			gm.Tiles = append(gm.Tiles, tileOf(r, c, ml, ld))
		}
	}
	return gm
}

// Initial is the game the app was started with (its command line's
// argument: a GCG file's path or any source Load takes), "" if none.
func (s *GameService) Initial() string {
	return s.initial
}

// OpenFile asks for a GCG file and returns its path, "" if none was chosen.
func (s *GameService) OpenFile() (string, error) {
	return application.Get().Dialog.OpenFile().
		SetTitle("Open a game").
		AddFilter("Games (*.gcg)", "*.gcg").
		PromptForSingleSelection()
}
