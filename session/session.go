// Package session holds a game being looked at and edited: its record,
// the game at any turn of it, and edits made at any turn (plays,
// exchanges, passes, challenges, racks). A move made at an earlier turn
// starts a variation, a line of its own, and keeps the line it parts from,
// as the shell's variations do. The GUI edits games through it.
package session

import (
	"context"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/domino14/word-golib/tilemapping"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/cgp/cgpops"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/omgnums"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/turnplayer"
)

// Session is a game's lines (see Lines), and the rules they are played
// under. Its edits are made on the current line.
type Session struct {
	rules *game.GameRules
	lines *Lines
	// start is the position a game loaded from a CGP starts at (its
	// lines' moves are made from it); nil for a game from the empty board.
	start *game.Game
	// startMove is the move that led to start, by the CGP's lm; nil if it
	// has none. cgpNote: see CGPNote.
	startMove *siuengine.LastMove
	cgpNote   string
	// guessed is whether the challenge rule was guessed (guessRule: a CGP,
	// or a record that doesn't say), and not set since: only then can it be
	// set.
	guessed bool
	// keepDraws: see KeepDraws.
	keepDraws bool
	// loose is whether a record opened contradicts itself about an exchange
	// (open).
	loose bool
}

// KeepDraws makes the record keep, or no longer keep, the tiles a player
// draws after a move at the line's end, where both racks are known there:
// a game being played, not one written down. They are the tiles the game
// drew from the bag for the move (an exchange's, before those exchanged
// went back), so the rack is dealt once, when the move is made.
func (s *Session) KeepDraws(keep bool) { s.keepDraws = keep }

func newSession(rules *game.GameRules, h *pb.GameHistory) *Session {
	return &Session{rules: rules, lines: NewLines(h)}
}

// Load loads a game's record from source (as gamesource.History takes
// it), or a position: a CGP (with or without "cgp " before it), or a .cgp
// file holding one.
func Load(cfg *config.Config, source string) (*Session, error) {
	return LoadAs(cfg, source, "")
}

// LoadAs is Load, a GCG that doesn't name its lexicon read with lexicon
// ("": the default one; see gamesource.HistoryAs).
func LoadAs(cfg *config.Config, source, lexicon string) (*Session, error) {
	if text, ok := cgpOf(source); ok {
		return FromCGP(cfg, text)
	}
	h, err := gamesource.HistoryAs(cfg, source, lexicon)
	if err != nil {
		return nil, err
	}
	return fromHistory(cfg, h, gamesource.HasRule(source))
}

// wooglesRuleWait is how long loading a record waits for Woogles to give
// its game's challenge rule (wooglesRule).
const wooglesRuleWait = 5 * time.Second

// wooglesRule sets the challenge rule of a Woogles game's record that
// isn't Woogles' own (a GCG downloaded from Woogles, which keeps the game's
// #id but not its rule), from Woogles: true if it did. Not got (offline,
// say), it's guessed, as for any GCG.
func wooglesRule(h *pb.GameHistory) bool {
	if h.IdAuth != "io.woogles" || h.Uid == "" {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), wooglesRuleWait)
	defer cancel()
	rule, err := gamesource.WooglesRule(ctx, h.Uid)
	if err != nil {
		return false
	}
	h.ChallengeRule = rule
	return true
}

// cgpOf is the CGP source is, or holds (a .cgp file's); false if it's
// none.
func cgpOf(source string) (string, bool) {
	source = strings.TrimSpace(source)
	if strings.HasSuffix(strings.ToLower(source), ".cgp") {
		if b, err := os.ReadFile(gamesource.ExpandHome(source)); err == nil {
			source = strings.TrimSpace(string(b))
		}
	}
	source = strings.TrimSpace(strings.TrimPrefix(source, "cgp "))
	f := strings.Fields(source)
	// The board's rows, the racks, the scores, the scoreless turns.
	if len(f) >= 4 && strings.Count(f[0], "/") >= 10 && strings.Contains(f[2], "/") {
		return source, true
	}
	return "", false
}

// FromCGP makes a session of a position: a game with no moves yet, at the
// CGP's position (its board, racks, scores and scoreless turns), the
// player to move first. Moves made from it go on from there; its
// challenge rule is its lexicon's usual one (LexiconRule). The last move it
// gives (lm) is put right, or left out if it doesn't fit the board: CGPNote
// says so.
func FromCGP(cfg *config.Config, text string) (*Session, error) {
	f := strings.Fields(text)
	if len(f) >= 5 {
		if lex := cgpops.Operation(strings.Join(f[4:], " "), "lex"); lex != "" {
			if err := turnplayer.EnsureKWG(lex, cfg.WGLConfig()); err != nil {
				return nil, fmt.Errorf("could not get lexicon %s: %w", lex, err)
			}
		}
	}
	parsed, err := cgp.ParseCGP(cfg, text)
	if err != nil {
		return nil, fmt.Errorf("the CGP: %w", err)
	}
	text, last, note := readLastMove(parsed.Game, text)
	parsed.History().StartingCgp = text
	gamesource.EnsureLeaves(cfg, parsed.Rules().LexiconName(), parsed.Board().Dim() == 21)
	h := parsed.History()
	h.ChallengeRule = guessRule(h)
	for i, p := range h.Players {
		if p.RealName == "" {
			p.RealName = fmt.Sprintf("Player %d", i+1)
		}
	}
	s := &Session{rules: parsed.Rules(), lines: NewLines(h), start: parsed.Game.Copy(), startMove: last, cgpNote: note, guessed: true}
	if _, err := s.At(0); err != nil {
		return nil, fmt.Errorf("the CGP: %w", err)
	}
	return s, nil
}

// readLastMove reads the last move (lm) of a CGP, g its position: nil if
// it has none. One that leaves out which tiles it played through is put
// right where its score says which they are, and another the board doesn't
// show is left out (the engine would refuse the position with it): the CGP
// returned has it so, and note says what was done.
func readLastMove(g *game.Game, text string) (fixed string, last *siuengine.LastMove, note string) {
	f := strings.Fields(text)
	if len(f) < 5 {
		return text, nil, ""
	}
	ops := strings.Join(f[4:], " ")
	lm := cgpops.Operation(ops, "lm")
	if lm == "" {
		return text, nil, ""
	}
	with := func(lm string) string {
		return strings.TrimSpace(strings.Join(f[:4], " ") + " " + cgpops.With(ops, "lm", lm))
	}
	last, err := siuengine.ReadLastMove(g, lm)
	if err == nil {
		return text, last, ""
	}
	if right, ok := siuengine.RepairLastMove(g, lm); ok {
		if last, rerr := siuengine.ReadLastMove(g, right); rerr == nil {
			return with(right), last, fmt.Sprintf("The CGP's last move, %s, was read as %s: the tiles it played through go in parentheses.", lm, right)
		}
	}
	return with(""), nil, fmt.Sprintf("The CGP's last move, %s, was left out: %s. The position has loaded without it, so there's no last play to read. The tiles a play goes through go in parentheses, as in 8G.S(CAT)TER.", lm, err)
}

// StartMove is the move that led to the position the game starts from, the
// opponent's of the player to move first: nil for a game from the empty
// board, or a CGP without one (lm).
func (s *Session) StartMove() *siuengine.LastMove { return s.startMove }

// CGPNote is what was done with the last move of the CGP the game was
// loaded from, where it didn't fit the board; "" otherwise.
func (s *Session) CGPNote() string { return s.cgpNote }

// newGame is the game of a record at a turn: replayed from the empty
// board, or from the session's start.
func (s *Session) newGame(h *pb.GameHistory, turn int) (*game.Game, error) {
	if s.start == nil {
		g, err := game.NewFromHistory(h, s.rules, turn)
		if err != nil {
			return nil, err
		}
		waitForFinalPass(g, h, turn)
		return g, nil
	}
	if turn < 0 || turn > len(h.Events) {
		return nil, fmt.Errorf("no turn %d: the game has %d", turn, len(h.Events))
	}
	if h.LastKnownRacks == nil {
		h.LastKnownRacks = []string{"", ""}
	}
	g := s.start.Copy()
	g.SetHistory(h)
	if err := g.PlayToTurn(turn); err != nil {
		return nil, err
	}
	waitForFinalPass(g, h, turn)
	return g, nil
}

// waitForFinalPass makes g, the game of record h at a turn just after a
// play that went out, wait for the final pass or a challenge of the play,
// as the game did then (PlayToTurn takes a game whose record has final
// scores to be over wherever a rack is empty). At the record's end too: one
// with final scores but no rack points after the play is a variation saved
// with the final scores of the line it was cut from. Under void, going out
// ends the game, and under triple a challenge of the play can have ended it
// there with no event.
func waitForFinalPass(g *game.Game, h *pb.GameHistory, turn int) {
	if turn == 0 || turn > len(h.Events) || g.Playing() != pb.PlayState_GAME_OVER ||
		h.ChallengeRule == pb.ChallengeRule_VOID ||
		(turn == len(h.Events) && h.ChallengeRule == pb.ChallengeRule_TRIPLE) {
		return
	}
	if e := h.Events[turn-1]; e.Type != pb.GameEvent_TILE_PLACEMENT_MOVE || g.RackFor(int(e.PlayerIndex)).NumTiles() != 0 {
		return
	}
	g.SetPlaying(pb.PlayState_WAITING_FOR_FINAL_PASS)
}

// Waiting is whether the game at a turn waits for the final pass: the
// player before went out, and the player on turn can challenge the play
// or let it stand (pass), which ends the game.
func (s *Session) Waiting(turn int) bool {
	if turn < 0 || turn > s.Turns() {
		return false
	}
	g, err := s.newGame(clone(s.lines.cur.history), turn)
	return err == nil && g.Playing() == pb.PlayState_WAITING_FOR_FINAL_PASS
}

// letStand is record h with the play that went out at its end let stand,
// where its game waits there for the final pass (ok false, and h, where
// it doesn't): the other player's tiles count twice to the one who went
// out, and the game is over. As in a GCG, the record has no final pass,
// only the rack points.
func (s *Session) letStand(h *pb.GameHistory) (out *pb.GameHistory, ok bool, err error) {
	g, err := s.newGame(clone(h), len(h.Events))
	if err != nil {
		return nil, false, err
	}
	if g.Playing() != pb.PlayState_WAITING_FOR_FINAL_PASS {
		return h, false, nil
	}
	p := g.PlayerOnTurn()
	if err := g.PlayMove(move.NewPassMove(g.RackFor(p).TilesOn(), g.Alphabet()), true, 0); err != nil {
		return nil, false, err
	}
	out = g.History()
	n := len(out.Events)
	if n < 2 || out.Events[n-2].Type != pb.GameEvent_PASS || out.Events[n-1].Type != pb.GameEvent_END_RACK_PTS {
		return nil, false, errors.New("the final pass didn't end the game")
	}
	out.Events = slices.Delete(out.Events, n-2, n-1)
	return out, true, nil
}

// Record is the current line's record to save: History, but a game that
// waits at its end for the final pass has the play let stand, as a
// record that ends there is read (FromHistory).
func (s *Session) Record() (*pb.GameHistory, error) {
	h, _, err := s.letStand(s.History())
	return h, err
}

// NewGame is what a new game is played with.
type NewGame struct {
	// Players are the players' names, the one who goes first first.
	Players [2]string
	// Lexicon is the lexicon, "" for the config's default.
	Lexicon string
	// Tiles is the letter distribution of a lexicon whose name doesn't
	// tell it, "" for the one known (lexicon.Tiles).
	Tiles string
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
	lex := strings.ToUpper(strings.TrimSpace(ng.Lexicon))
	if lex == "" {
		lex = strings.ToUpper(cfg.GetString(config.ConfigDefaultLexicon))
	}
	tiles := ""
	if ng.Variant == game.VarOMGNums {
		// Equations, not a lexicon's words.
		lex = omgnums.LexiconName
	} else if _, err := tilemapping.ProbableLetterDistributionName(lex); err != nil {
		// The record says them, as its lexicon's name doesn't.
		if tiles = ng.Tiles; tiles == "" {
			if tiles, err = lexicon.Tiles(cfg.WGLConfig(), lex); err != nil {
				return nil, fmt.Errorf("Macondo can't tell which tiles %s plays with", lex)
			}
		}
	}
	variant, layout := ng.Variant, board.CrosswordGameLayout
	switch variant {
	case "":
		variant = game.VarClassic
	case game.VarClassic, game.VarWordSmog:
	case game.VarClassicSuper, game.VarWordSmogSuper:
		layout = board.SuperCrosswordGameLayout
		if tiles != "" {
			tiles += "_super"
		}
	case game.VarOMGNums:
		layout = board.OMGNumsLayout
	default:
		return nil, fmt.Errorf("there's no variant %q", variant)
	}
	h := &pb.GameHistory{
		Players:        players,
		Lexicon:        lex,
		Variant:        string(variant),
		BoardLayout:    layout,
		ChallengeRule:  ng.ChallengeRule,
		LastKnownRacks: []string{"", ""},

		LetterDistribution: tiles,
	}
	g, err := gamesource.Game(cfg, h)
	if err != nil {
		return nil, err
	}
	// The record says which tiles it's played with (Spanish's, say), as a
	// game the engine is given must.
	h.LetterDistribution = g.Rules().LetterDistributionName()
	return newSession(g.Rules(), h), nil
}

// FromHistory makes a session of a record, which must replay to its end.
// A record without a challenge rule (GCG records none) gets its lexicon's
// usual one, unless its challenges were ruled otherwise (guessRule); under
// any of them a phony in it replays. A record that stops just after a
// player went out, with no challenge of the play nor the rack points, had
// the play stand: the game ends, the other player's tiles counted to the
// one who went out.
func FromHistory(cfg *config.Config, h *pb.GameHistory) (*Session, error) {
	return fromHistory(cfg, h, false)
}

// fromHistory is FromHistory; ruleKnown is whether the record's challenge
// rule is the game's own (a Woogles game's), not to be guessed even when
// it's void: VOID is also what a record that doesn't say has.
func fromHistory(cfg *config.Config, h *pb.GameHistory, ruleKnown bool) (*Session, error) {
	g, err := gamesource.Game(cfg, h) // names the lexicon, if the record doesn't
	if err != nil {
		return nil, err
	}
	ruleKnown = ruleKnown || wooglesRule(h)
	guessed := !ruleKnown && h.ChallengeRule == pb.ChallengeRule_VOID
	if guessed {
		h.ChallengeRule = guessRule(h)
	}
	s := newSession(g.Rules(), h)
	s.guessed = guessed
	if _, err := s.newGame(clone(h), len(h.Events)); err != nil {
		return nil, fmt.Errorf("the record doesn't replay: %w", err)
	}
	if err := s.open(h); err != nil {
		return nil, fmt.Errorf("the record doesn't replay: %w", err)
	}
	ended, _, err := s.letStand(s.History())
	if err != nil {
		return nil, fmt.Errorf("the record's end: %w", err)
	}
	s.lines.cur.history = ended
	return s, nil
}

// History is the current line's record. It is the session's own: don't
// change it.
func (s *Session) History() *pb.GameHistory { return s.lines.cur.history }

// Rules are the game's rules.
func (s *Session) Rules() *game.GameRules { return s.rules }

// Turns is the number of events in the record; the game is at turn t
// before its event t, and at Turns() at its end.
func (s *Session) Turns() int { return len(s.lines.cur.history.Events) }

// At is the game at a turn, made from a copy of the record, each rack
// the tiles known on it topped up at random (see fill).
func (s *Session) At(turn int) (*game.Game, error) {
	if turn < 0 || turn > s.Turns() {
		return nil, fmt.Errorf("no turn %d: the game has %d", turn, s.Turns())
	}
	return s.at(s.lines.cur.history, turn)
}

// at is At for the record h.
func (s *Session) at(h *pb.GameHistory, turn int) (*game.Game, error) {
	g, err := s.newGame(clone(h), turn)
	if err != nil {
		return nil, err
	}
	if err := s.fill(g, h, turn); err != nil {
		return nil, err
	}
	return g, nil
}

// LineAt is the game of a line (not only the current one) at a turn.
func (s *Session) LineAt(l *Line, turn int) (*game.Game, error) {
	if turn < 0 || turn > len(l.history.Events) {
		return nil, fmt.Errorf("no turn %d: the line has %d", turn, len(l.history.Events))
	}
	return s.newGame(clone(l.history), turn)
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
	return recordedRack(s.lines.cur.history, turn, player)
}

// recordedRack is RecordedRack in the record h.
func recordedRack(h *pb.GameHistory, turn, player int) string {
	if turn < len(h.Events) {
		e := h.Events[turn]
		switch {
		case int(e.PlayerIndex) != player:
			return ""
		case e.Type == pb.GameEvent_PHONY_TILES_RETURNED, e.Type == pb.GameEvent_CHALLENGE_BONUS:
			// A challenge's outcome belongs to the player who made the
			// play, who is not on turn. Its rack is the one the play was
			// made from, not the one the player holds after the play.
			return ""
		}
		return e.Rack
	}
	if r := h.LastKnownRacks; len(r) > player {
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
		mw, err := tilemapping.ToRackLetters(strings.ToUpper(tiles), g.Alphabet())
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
// the rack, so a known one stays known). Where the player before went out
// (Waiting), it's the final pass: the play stands, and the game ends.
func (s *Session) Pass(turn int, rack string) error {
	return s.edit(turn, func(g *game.Game) (string, error) {
		p := g.PlayerOnTurn()
		if err := s.holdRack(g, turn, rack, nil); err != nil {
			return "", err
		}
		// The final pass, after the other player went out, ends the game:
		// the bag is empty, so the rack is known.
		final := g.Playing() == pb.PlayState_WAITING_FOR_FINAL_PASS
		kept := ""
		if rack != "" || s.RecordedRack(turn, p) != "" || final {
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

// ChallengedWord is a word a play formed, and whether the lexicon has it.
type ChallengedWord struct {
	Word  string
	Valid bool
}

// Words are the words the play before a turn formed, for a challenge
// there, each with whether the lexicon has it.
func (s *Session) Words(turn int) ([]ChallengedWord, error) {
	if turn <= 0 || turn > s.Turns() || s.lines.cur.history.Events[turn-1].Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
		return nil, errors.New("there's no play to challenge")
	}
	g, err := s.At(turn)
	if err != nil {
		return nil, err
	}
	var out []ChallengedWord
	for _, w := range g.LastWordsFormed() {
		out = append(out, ChallengedWord{Word: w.UserVisible(g.Alphabet()),
			Valid: g.ValidateWords(g.Lexicon(), []tilemapping.MachineWord{w}) == nil})
	}
	return out, nil
}

// Challenge challenges the play just made, at the turn after it: words
// are the words challenged (nil for all the play formed). A phony comes
// off, and a good play gets its bonus or costs the challenger the turn, by
// the game's challenge rule; under a 5- or 10-point rule perWord gives
// the bonus for each word challenged, not once for the play.
func (s *Session) Challenge(turn int, words []string, perWord bool) error {
	return s.edit(turn, func(g *game.Game) (string, error) {
		if turn == 0 || s.lines.cur.history.Events[turn-1].Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
			return "", errors.New("there's no play to challenge")
		}
		formed := g.LastWordsFormed()
		challenged := formed
		if len(words) > 0 {
			challenged = nil
			for _, w := range words {
				i := slices.IndexFunc(formed, func(f tilemapping.MachineWord) bool {
					return strings.EqualFold(f.UserVisible(g.Alphabet()), strings.TrimSpace(w))
				})
				if i < 0 {
					return "", fmt.Errorf("the play didn't form %s", strings.ToUpper(w))
				}
				if !slices.ContainsFunc(challenged, func(c tilemapping.MachineWord) bool { return slices.Equal(c, formed[i]) }) {
					challenged = append(challenged, formed[i])
				}
			}
		}
		bonus := 0
		if perWord && len(challenged) > 1 {
			switch g.History().ChallengeRule {
			case pb.ChallengeRule_FIVE_POINT:
				bonus = 5 * (len(challenged) - 1)
			case pb.ChallengeRule_TEN_POINT:
				bonus = 10 * (len(challenged) - 1)
			}
		}
		challenger := g.PlayerOnTurn()
		if _, err := g.ChallengeWords(challenged, bonus, 0); err != nil {
			return "", err
		}
		// A challenge that cost the turn records the challenger's rack:
		// only the tiles known on it, not a rack the game dealt them.
		evts := g.History().Events
		if e := evts[len(evts)-1]; e.Type == pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS && int(e.PlayerIndex) == challenger {
			e.Rack = s.Known(turn, challenger)
		}
		return "", nil
	})
}

// SetChallengeRule sets the challenge rule the game was played under, in
// every line, where it was guessed (RuleGuessed): a game's rule is its
// own, chosen as it starts or come with its record, and a guess is set
// once, to the rule it was. The challenges already ruled must fit it (see
// RuleFits).
func (s *Session) SetChallengeRule(rule pb.ChallengeRule) error {
	if !s.guessed {
		return errors.New("the game's challenge rule is its own: it can't change while the game goes on")
	}
	if err := s.RuleFits(rule); err != nil {
		return err
	}
	for _, l := range s.lines.lines {
		l.history.ChallengeRule = rule
	}
	s.guessed = false
	return nil
}

// RuleGuessed is whether the game's challenge rule is a guess (its record
// doesn't say, or it's a position), which can be set once.
func (s *Session) RuleGuessed() bool { return s.guessed }

// RuleFits says why the game can't be played under a challenge rule, nil
// if it can: a challenge of a good play in one of its lines was ruled
// otherwise (its bonus, or the challenger's lost turn, is the rule's
// doing; a phony comes off under any rule), or, for void, a phony was
// played.
func (s *Session) RuleFits(rule pb.ChallengeRule) error {
	for _, l := range s.lines.lines {
		if why := ruledOtherwise(l.history, rule); why != "" {
			return fmt.Errorf("the game's challenges were ruled otherwise: %s", why)
		}
		if rule == pb.ChallengeRule_VOID {
			h := clone(l.history)
			h.ChallengeRule = rule
			if _, err := s.newGame(h, len(h.Events)); err != nil {
				return fmt.Errorf("the game can't be void: %w", err)
			}
		}
	}
	return nil
}

// ruledOtherwise is a record's first challenge of a good play that a rule
// would have ruled otherwise, as words; "" if there's none. A bonus of 0
// is single's, of 5s the 5-point rule's (for the play or each word), of
// 10s the 10-point rule's; a lost turn is double's.
func ruledOtherwise(h *pb.GameHistory, rule pb.ChallengeRule) string {
	for i, e := range h.Events {
		switch e.Type {
		case pb.GameEvent_CHALLENGE_BONUS:
			b, ok := e.Bonus, false
			switch rule {
			case pb.ChallengeRule_SINGLE:
				ok = b == 0
			case pb.ChallengeRule_FIVE_POINT:
				ok = b > 0 && b%5 == 0
			case pb.ChallengeRule_TEN_POINT:
				ok = b > 0 && b%10 == 0
			}
			if !ok {
				return fmt.Sprintf("move %d gave a good play a %d-point bonus", i+1, b)
			}
		case pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS:
			if rule != pb.ChallengeRule_DOUBLE {
				return fmt.Sprintf("move %d cost a challenger of a good play their turn", i+1)
			}
		}
	}
	return ""
}

// guessRule is the challenge rule of a record that doesn't say: its
// lexicon's usual one (LexiconRule), unless the record's challenges were
// ruled otherwise, then the first rule they fit.
func guessRule(h *pb.GameHistory) pb.ChallengeRule {
	usual, _ := LexiconRule(h.Lexicon)
	for _, r := range []pb.ChallengeRule{usual, pb.ChallengeRule_DOUBLE, pb.ChallengeRule_FIVE_POINT,
		pb.ChallengeRule_TEN_POINT, pb.ChallengeRule_SINGLE} {
		if ruledOtherwise(h, r) == "" {
			return r
		}
	}
	return usual
}

// LexiconRule is the challenge rule games in a lexicon are usually played
// under, for a record that doesn't say: the CSW family's 5 points for each
// word challenged, NWL's (and TWL's, its earlier name) and OMGNums' double,
// and 10 points for the play in any other. perWord is whether a 5- or
// 10-point bonus is for each word challenged.
func LexiconRule(lexicon string) (rule pb.ChallengeRule, perWord bool) {
	lex := strings.ToUpper(strings.TrimSpace(lexicon))
	switch {
	case strings.HasPrefix(lex, "CSW"):
		return pb.ChallengeRule_FIVE_POINT, true
	case strings.HasPrefix(lex, "NWL"), strings.HasPrefix(lex, "TWL"), lex == strings.ToUpper(omgnums.LexiconName):
		// OMGNums too (omgnums/RULES.md).
		return pb.ChallengeRule_DOUBLE, false
	default:
		return pb.ChallengeRule_TEN_POINT, false
	}
}

// TimePenalty is the points a player lost on time at the game's end, 0 if
// none.
func (s *Session) TimePenalty(player int) int {
	for _, e := range slices.Backward(s.lines.cur.history.Events) {
		if e.Type != pb.GameEvent_TIME_PENALTY {
			break
		}
		if int(e.PlayerIndex) == player {
			return int(e.LostScore)
		}
	}
	return 0
}

// SetTimePenalty sets the points a player lost on time (0: none): the
// record keeps it after the game's last move, and the final scores count
// it. The game must be over.
func (s *Session) SetTimePenalty(player, points int) error {
	if player != 0 && player != 1 {
		return fmt.Errorf("no player %d", player)
	}
	if points < 0 {
		return errors.New("a time penalty is the points lost: 0 or more")
	}
	h := clone(s.lines.cur.history)
	end := len(h.Events)
	for end > 0 && h.Events[end-1].Type == pb.GameEvent_TIME_PENALTY {
		end--
	}
	penalties := slices.DeleteFunc(slices.Clone(h.Events[end:]), func(e *pb.GameEvent) bool { return int(e.PlayerIndex) == player })
	h.Events = h.Events[:end]
	g, err := s.newGame(clone(h), end)
	if err != nil {
		return err
	}
	if g.Playing() != pb.PlayState_GAME_OVER {
		return errors.New("a time penalty comes at the game's end: the game isn't over")
	}
	h.Events = append(h.Events, penalties...)
	if points > 0 {
		h.Events = append(h.Events, &pb.GameEvent{
			PlayerIndex: uint32(player),
			Type:        pb.GameEvent_TIME_PENALTY,
			LostScore:   int32(points),
			Cumulative:  int32(g.PointsFor(player) - points),
			Rack:        g.RackLettersFor(player),
		})
	}
	g, err = s.newGame(clone(h), len(h.Events))
	if err != nil {
		return err
	}
	h.FinalScores = []int32{int32(g.PointsFor(0)), int32(g.PointsFor(1))}
	h.Winner = winner(h, -1)
	s.lines.cur.history = h
	return nil
}

// EndOnTime ends the game, which isn't over, with player lost on time:
// the other wins, whatever the scores. Each player loses penalties[p]
// points (0: none; the player losing on time last, as the record's last
// move): a game whose record ends with a time penalty before it's
// otherwise over was lost on time (EndedOnTime), so a GCG of it says so
// too.
func (s *Session) EndOnTime(player int, penalties [2]int) error {
	if player != 0 && player != 1 {
		return fmt.Errorf("no player %d", player)
	}
	h := clone(s.lines.cur.history)
	g, err := s.newGame(clone(h), len(h.Events))
	if err != nil {
		return err
	}
	if g.Playing() == pb.PlayState_GAME_OVER {
		return errors.New("the game is over")
	}
	for _, p := range []int{1 - player, player} {
		if penalties[p] < 0 {
			return errors.New("a time penalty is the points lost: 0 or more")
		}
		if penalties[p] == 0 && p != player {
			continue
		}
		h.Events = append(h.Events, &pb.GameEvent{
			PlayerIndex: uint32(p),
			Type:        pb.GameEvent_TIME_PENALTY,
			LostScore:   int32(penalties[p]),
			Cumulative:  int32(g.PointsFor(p) - penalties[p]),
			Rack:        g.RackLettersFor(p),
		})
	}
	h.Events[len(h.Events)-1].Note = "lost on time"
	g, err = s.newGame(clone(h), len(h.Events))
	if err != nil {
		return err
	}
	h.FinalScores = []int32{int32(g.PointsFor(0)), int32(g.PointsFor(1))}
	h.PlayState = pb.PlayState_GAME_OVER
	h.Winner = winner(h, player)
	s.lines.cur.history = h
	return nil
}

// EndedOnTime is the player who lost the game on time, if it was: its
// record ends with time penalties, and without them the game isn't over.
// The last of them is that player's.
func (s *Session) EndedOnTime() (int, bool) {
	return s.endedOnTime(s.lines.cur.history)
}

// endedOnTime is EndedOnTime of a record h.
func (s *Session) endedOnTime(h *pb.GameHistory) (int, bool) {
	end := len(h.Events)
	for end > 0 && h.Events[end-1].Type == pb.GameEvent_TIME_PENALTY {
		end--
	}
	if end == len(h.Events) {
		return -1, false
	}
	// The final scores kept: a game that went out is over, not waiting
	// for the final pass.
	before := clone(h)
	before.Events = before.Events[:end]
	g, err := s.newGame(before, end)
	if err != nil || g.Playing() == pb.PlayState_GAME_OVER {
		return -1, false
	}
	return int(h.Events[len(h.Events)-1].PlayerIndex), true
}

// winner is the winner of a game over with these final scores: the other
// player, where lostOnTime lost on time (else -1), or the higher score
// (-1 for a tie).
func winner(h *pb.GameHistory, lostOnTime int) int32 {
	switch {
	case lostOnTime == 0 || lostOnTime == 1:
		return int32(1 - lostOnTime)
	case h.FinalScores[0] > h.FinalScores[1]:
		return 0
	case h.FinalScores[0] < h.FinalScores[1]:
		return 1
	}
	return -1
}

// SetRack sets the rack a player holds at a turn. The record keeps the
// rack of the player on turn at each turn, and both players' racks at its
// end. A rack that holds the tiles the player then played, and fits the
// rest of the line (the tiles drawn and played later), is set there; one
// that doesn't cuts the line there, as Quackle and Woogles' editor do:
// the line's moves from that turn go, and it ends with the rack on turn.
// What the move then leaves goes on to the player's later racks, in place
// of what it left before, where those hold the old leave (carryLeave).
func (s *Session) SetRack(turn, player int, rack string) error {
	_, err := s.setRack(turn, player, rack, false)
	return err
}

// RackCuts is whether setting a rack (SetRack) would cut the line at its
// turn, deleting the moves from there, without setting it; an error if it
// can't be set at all.
func (s *Session) RackCuts(turn, player int, rack string) (bool, error) {
	return s.setRack(turn, player, rack, true)
}

// setRack is SetRack, or with dry, only whether it would cut the line.
func (s *Session) setRack(turn, player int, rack string, dry bool) (cuts bool, err error) {
	if turn < 0 || turn > s.Turns() {
		return false, fmt.Errorf("no turn %d: the game has %d", turn, s.Turns())
	}
	if player != 0 && player != 1 {
		return false, fmt.Errorf("no player %d", player)
	}
	cut := func() (bool, error) {
		if dry {
			_, err := s.cutAt(turn, player, rack)
			return err == nil, err
		}
		return true, s.cut(turn, player, rack)
	}
	h := clone(s.lines.cur.history)
	g, err := s.newGame(clone(h), turn)
	if err != nil {
		return false, err
	}
	rack = strings.ToUpper(strings.TrimSpace(rack))
	mls, err := tilemapping.ToRackLetters(rack, g.Alphabet())
	if err != nil {
		return false, err
	}
	if len(mls) > g.RackSize() {
		return false, fmt.Errorf("a rack holds at most %d tiles", g.RackSize())
	}
	r := tilemapping.NewRack(g.Alphabet())
	r.Set(mls)
	rack = r.String() // in order, as the record keeps racks
	if turn < s.Turns() {
		e := h.Events[turn]
		if int(e.PlayerIndex) != player {
			return false, errors.New("the record keeps only the rack of the player on turn before the end")
		}
		if g.Bag().TilesRemaining() > 0 {
			// It can't hold tiles the other is known to hold. (At the
			// end, the record holds both racks, and the replay checks
			// them.)
			if err := setRack(g.CopyWithHistory(), player, mls, s.Known(turn, 1-player)); err != nil {
				return false, fmt.Errorf("%s doesn't fit the game: %w", rack, err)
			}
		}
		if e.Type == pb.GameEvent_TILE_PLACEMENT_MOVE || e.Type == pb.GameEvent_EXCHANGE {
			m, err := game.MoveFromEvent(e, g.Alphabet(), g.Board())
			if err != nil {
				return false, err
			}
			if _, err := tilemapping.Leave(mls, m.Tiles(), m.Action() == move.MoveTypePlay); err != nil {
				return cut() // it doesn't hold the tiles played then
			}
		}
		e.Rack = rack
		if r := turn + 1; r < len(h.Events) && h.Events[r].Type == pb.GameEvent_PHONY_TILES_RETURNED && int(h.Events[r].PlayerIndex) == player {
			h.Events[r].Rack = rack // a phony taken back holds the rack it was made from
		}
		// What the move leaves now goes on to the player's later racks,
		// where it fits the line.
		alph := g.Alphabet()
		if carried := clone(h); carryLeave(s.lines.cur.history, carried, turn, player, alph) {
			if s.replays(carried) == nil {
				h = carried
			}
		}
		if s.replays(h) != nil {
			return cut() // the tiles drawn or played later aren't left
		}
	} else {
		for len(h.LastKnownRacks) < 2 {
			h.LastKnownRacks = append(h.LastKnownRacks, "")
		}
		h.LastKnownRacks[player] = rack
		if other, ok := s.restOfUnseen(turn, player, mls); ok {
			h.LastKnownRacks[1-player] = other
		}
	}
	if err := s.replays(h); err != nil {
		return false, fmt.Errorf("%s doesn't fit the game: %w", rack, err)
	}
	// The lines that share the turn have the same rack there.
	if turn < s.Turns() {
		var shared []*pb.GameHistory
		for _, l := range s.lines.lines {
			if l == s.lines.cur || commonMoves(l.history.Events, h.Events) <= turn {
				continue
			}
			lh := clone(l.history)
			lh.Events[turn].Rack = rack
			if r := turn + 1; r < len(lh.Events) && lh.Events[r].Type == pb.GameEvent_PHONY_TILES_RETURNED && int(lh.Events[r].PlayerIndex) == player {
				lh.Events[r].Rack = rack
			}
			if carried := clone(lh); carryLeave(l.history, carried, turn, player, g.Alphabet()) {
				if s.replays(carried) == nil {
					lh = carried
				}
			}
			if err := s.replays(lh); err != nil {
				return false, fmt.Errorf("%s doesn't fit variation %d: %w", rack, l.ID, err)
			}
			shared = append(shared, lh)
		}
		if dry {
			return false, nil
		}
		i := 0
		for _, l := range s.lines.lines {
			if l != s.lines.cur && commonMoves(l.history.Events, h.Events) > turn {
				l.history = shared[i]
				i++
			}
		}
	}
	if dry {
		return false, nil
	}
	s.lines.cur.history = h
	return false, nil
}

// restOfUnseen is, where the bag is empty at a turn and the game is on,
// the other player's rack once player holds rack (all their tiles): the
// unseen tiles it doesn't take. The rack the line gave the other there may
// have been dealt at random (a play from an unknown rack at an empty bag
// keeps the rack the game dealt), and the one set now outranks it: kept,
// it could hold a tile that's now on this rack, and the two wouldn't fit.
func (s *Session) restOfUnseen(turn, player int, rack []tilemapping.MachineLetter) (string, bool) {
	shown, err := s.At(turn)
	if err != nil || shown.Bag().TilesRemaining() != 0 || shown.Playing() != pb.PlayState_PLAYING ||
		len(rack) != int(shown.RackFor(player).NumTiles()) {
		return "", false
	}
	unseen := append(shown.RackFor(player).TilesOn(), shown.RackFor(1-player).TilesOn()...)
	rest, err := tilemapping.Leave(unseen, rack, false)
	if err != nil {
		return "", false
	}
	r := tilemapping.NewRack(shown.Alphabet())
	r.Set(rest)
	return r.String(), true
}

// cut cuts the current line at a turn, before its move there, and gives
// the player on turn there a rack (cutAt).
func (s *Session) cut(turn, player int, rack string) error {
	h, err := s.cutAt(turn, player, rack)
	if err != nil {
		return err
	}
	s.lines.cur.history = h
	return nil
}

// cutAt is the current line's record as cut makes it: it ends at the turn,
// the players' known tiles those its moves before left them. An error if
// the rack doesn't fit even so.
func (s *Session) cutAt(turn, player int, rack string) (*pb.GameHistory, error) {
	h := clone(s.lines.cur.history)
	h.Events = h.Events[:turn]
	h.PlayState = pb.PlayState_PLAYING
	h.FinalScores = nil
	h.Winner = 0
	alph := s.rules.LetterDistribution().TileMapping()
	known := []string{lastKnown(h.Events, 0, alph), lastKnown(h.Events, 1, alph)}
	known[player] = rack
	h.LastKnownRacks = known
	if err := s.replays(h); err != nil {
		return nil, fmt.Errorf("%s doesn't fit the game: %w", rack, err)
	}
	return h, nil
}

// edit makes an edit on a copy of the current line, at a turn, and keeps
// the copy only if the edit succeeds (see keep). The copy then knows, at
// its end, the tiles known on each rack: what a player's moves in the edit
// left them (a play's or an exchange's leave, a passed rack, a phony's
// tiles taken back; the tiles they drew only with KeepDraws), and for a
// player who made none, the rack the line knew there.
func (s *Session) edit(turn int, f func(*game.Game) (moverRack string, err error)) error {
	if turn < 0 || turn > s.Turns() {
		return fmt.Errorf("no turn %d: the game has %d", turn, s.Turns())
	}
	h := clone(s.lines.cur.history)
	g, err := s.newGame(h, turn)
	if err != nil {
		return err
	}
	if g.Playing() == pb.PlayState_GAME_OVER {
		return errors.New("the game is over")
	}
	before := []string{"", ""}
	if turn == s.Turns() {
		copy(before, s.lines.cur.history.LastKnownRacks)
	}
	if _, err := f(g); err != nil {
		return err
	}
	evts := g.History().Events
	alph := g.Alphabet()
	known := []string{"", ""}
	for p := range known {
		known[p] = before[p]
		if r, moved := lastKnownOf(evts[min(turn, len(evts)):], p, alph); moved {
			known[p] = r
		} else if turn < s.Turns() {
			known[p] = lastKnown(evts, p, alph)
		}
	}
	if n := len(evts) - 1; s.keepDraws && turn == s.Turns() && before[0] != "" && before[1] != "" &&
		n >= turn && (stands(evts, n) || evts[n].Type == pb.GameEvent_EXCHANGE) && g.Playing() == pb.PlayState_PLAYING {
		p := int(evts[n].PlayerIndex)
		known[p] = g.RackLettersFor(p)
	}
	h.LastKnownRacks = known
	// The line kept must replay: a move made from tiles a rack known
	// later holds would leave a game that can't be shown or saved.
	if _, err := s.newGame(clone(h), len(h.Events)); err != nil {
		return err
	}
	if err := s.fits(h, turn); err != nil {
		return err
	}
	s.lines.Keep(turn, h)
	return nil
}

// Lines are the game's lines: the main line, then the variations.
func (s *Session) Lines() []*Line { return s.lines.All() }

// Line is the current line.
func (s *Session) Line() *Line { return s.lines.Current() }

// Switch makes the line with an ID the current line.
func (s *Session) Switch(id int) error { return s.lines.Switch(id) }

// Delete deletes a line (see Lines.Delete).
func (s *Session) Delete(id int) error { return s.lines.Delete(id) }

// Promote makes a variation the main line.
func (s *Session) Promote(id int) error { return s.lines.Promote(id) }

// Branches are where the other lines part from the current one.
func (s *Session) Branches() []Branch { return s.lines.Branches() }

// Parts is the turn where a line parts from the main line.
func (s *Session) Parts(l *Line) int { return s.lines.Parts(l) }

// holdRack gives the player on turn the rack they play from: rack if
// given, else the record's, else (need, if not nil) exactly the tiles the
// move needs.
//
// With the bag empty, a rack not given is the one shown (At), and the
// opponent's too: no tiles are left to draw, so the tiles a player holds
// decide the game's end. Its unseen tiles are the two racks; a player
// playing only the tiles their move needs would go out holding tiles they
// were shown, and the other would hold none to count against them.
func (s *Session) holdRack(g *game.Game, turn int, rack string, need func() ([]tilemapping.MachineLetter, error)) error {
	p := g.PlayerOnTurn()
	// The rack is made from the unseen tiles the other isn't known to
	// hold. (With the bag empty, the two racks are the unseen tiles, and
	// the racks shown say which holds which.)
	theirs := ""
	if g.Bag().TilesRemaining() > 0 {
		theirs = s.Known(turn, 1-p)
	}
	if rack == "" {
		if shown, err := s.At(turn); err == nil && shown.Bag().TilesRemaining() == 0 && shown.Playing() == pb.PlayState_PLAYING {
			if racks, ok := shownRacks(shown, p, need); ok && g.SetRacksForBoth(racks) == nil {
				return nil
			}
		}
	}
	switch {
	case rack != "":
		r, err := tilemapping.ToRackLetters(strings.ToUpper(rack), g.Alphabet())
		if err != nil {
			return err
		}
		return setRack(g, p, r, theirs)
	case need == nil:
		return nil
	case s.RecordedRack(turn, p) != "":
		// The record's rack, or, where it knows only some of the tiles
		// (a leave) and the move needs others, those and the others,
		// drawn from the unseen tiles.
		known, err := tilemapping.ToRackLetters(s.RecordedRack(turn, p), g.Alphabet())
		if err != nil {
			return err
		}
		tiles, err := need()
		if err != nil {
			return err
		}
		if _, err := tilemapping.Leave(known, tiles, false); err == nil {
			return nil
		}
		have := map[tilemapping.MachineLetter]int{}
		for _, t := range known {
			have[t]++
		}
		both := slices.Clone(known)
		for _, t := range tiles {
			if have[t] > 0 {
				have[t]--
			} else {
				both = append(both, t)
			}
		}
		if len(both) > g.RackSize() {
			return fmt.Errorf("the rack is known to hold %s, and the move needs %s too: more than a rack holds",
				s.RecordedRack(turn, p), tilemapping.MachineWord(both[len(known):]).UserVisible(g.Alphabet()))
		}
		return setRack(g, p, both, theirs)
	default:
		tiles, err := need()
		if err != nil {
			return err
		}
		return setRack(g, p, tiles, theirs)
	}
}

// shownRacks is the racks of shown, a game with the bag empty, for player
// p to make a move from: as shown, but where the move needs tiles shown on
// the other's rack (all of them unseen to p), p holds those, with as many
// of their own as make up their rack, and the other the rest.
func shownRacks(shown *game.Game, p int, need func() ([]tilemapping.MachineLetter, error)) ([]*tilemapping.Rack, bool) {
	alph := shown.Alphabet()
	own, other := shown.RackFor(p).TilesOn(), shown.RackFor(1-p).TilesOn()
	if need != nil {
		tiles, err := need()
		if err != nil {
			return nil, false
		}
		if _, err := tilemapping.Leave(own, tiles, false); err != nil {
			unseen := append(slices.Clone(own), other...)
			if _, err := tilemapping.Leave(unseen, tiles, false); err != nil {
				return nil, false
			}
			mine, played := slices.Clone(tiles), slices.Clone(tiles)
			for _, t := range own {
				if len(mine) >= len(own) {
					break
				}
				// Each of their own the move doesn't play. (Not each still
				// unseen: that could be the other's.)
				if i := slices.Index(played, t); i >= 0 {
					played = slices.Delete(played, i, i+1)
				} else {
					mine = append(mine, t)
				}
			}
			rest, err := tilemapping.Leave(unseen, mine, false)
			if err != nil {
				return nil, false
			}
			own, other = mine, rest
		}
	}
	racks := make([]*tilemapping.Rack, 2)
	racks[p], racks[1-p] = tilemapping.NewRack(alph), tilemapping.NewRack(alph)
	racks[p].Set(own)
	racks[1-p].Set(other)
	return racks, true
}

// setRack gives a player a rack of tiles, from those unseen less theirs,
// the tiles the other player is known to hold, which the other keeps (and
// tiles drawn at random from the rest).
func setRack(g *game.Game, player int, tiles []tilemapping.MachineLetter, theirs string) error {
	alph := g.Alphabet()
	if len(tiles) > g.RackSize() {
		return fmt.Errorf("a rack holds at most %d tiles", g.RackSize())
	}
	r := tilemapping.NewRack(alph)
	r.Set(tiles)
	if err := g.SetRackFor(player, r); err != nil {
		return fmt.Errorf("%s aren't all unseen", tilemapping.MachineWord(tiles).UserVisible(alph))
	}
	other, err := tilemapping.ToRackLetters(theirs, alph)
	if err != nil || len(other) == 0 {
		return err
	}
	g.ThrowRacksInFor(1 - player)
	if _, err := g.SetRandomRack(1-player, other); err != nil {
		return fmt.Errorf("%s aren't all unseen: %s is known to hold %s",
			tilemapping.MachineWord(tiles).UserVisible(alph), playerNameIn(g.History(), 1-player), theirs)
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
		tiles = append(tiles, g.Alphabet().RackLetter(ml))
	}
	if len(tiles) == 0 {
		return nil, errors.New("the play places no tiles")
	}
	return tiles, nil
}

func clone(h *pb.GameHistory) *pb.GameHistory { return proto.Clone(h).(*pb.GameHistory) }
