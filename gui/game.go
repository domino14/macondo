package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/explainer"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
	"github.com/domino14/macondo/omgnums"
	"github.com/domino14/macondo/session"
	"github.com/domino14/macondo/siuengine"
	"github.com/domino14/macondo/turnplayer"
)

// Letter is one letter of the game's alphabet: as written, its score and
// how many of it the bag starts with ("?" is the blank).
type Letter struct {
	Letter string `json:"letter"`
	Score  int    `json:"score"`
	Count  int    `json:"count"`
	// Vowel: the distribution's vowels (the blank is neither vowel nor
	// consonant).
	Vowel bool `json:"vowel"`
	// Face is how the letter is drawn where it isn't the letter itself:
	// OMGNums' ⊕, the choice tile ± played as +, is drawn +.
	Face string `json:"face"`
	// Rack is the rack tile the letter is played from where it isn't the
	// letter itself: ± for OMGNums' ⊕.
	Rack string `json:"rack"`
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
	// ScoredAs is the score a play was written down with, where that
	// isn't its worth (its note says so); Sheet the player's total as
	// written down then, where it isn't Cumulative. Worth is what a play
	// the record scores wrong is worth on the board; Bonus how far over
	// its worth it's scored, if that may be a challenge's bonus folded in
	// (5 or 10 points: see ChallengeBonuses).
	ScoredAs *int `json:"scoredAs"`
	Sheet    *int `json:"sheet"`
	Worth    *int `json:"worth"`
	Bonus    *int `json:"bonus"`
}

// Position is the game after a number of its turns.
type Position struct {
	Turns  int   `json:"turns"`
	OnTurn int   `json:"onTurn"`
	Scores []int `json:"scores"`
	// Written are the totals as written down, where a play was written
	// down wrong before here (nil if they're the scores).
	Written []int  `json:"written"`
	Tiles   []Tile `json:"tiles"`
	// Rack is the rack of the player on turn: the tiles the record knows on
	// it, topped up at random while the game is on.
	Rack string `json:"rack"`
	// Drawn is the tiles of Rack the record doesn't know: drawn at random
	// from the unseen tiles to show the position and search it, the same
	// each time (session.Session.At). "" when the whole rack is known.
	Drawn string `json:"drawn"`
	// Last are the squares the last play covered.
	Last [][2]int `json:"last"`
	// Unseen is each letter's count not on the board or the rack on turn
	// (or, where the game is shown to the other player, Held).
	Unseen map[string]int `json:"unseen"`
	// Held is, where the game is shown to one player (GameView.Viewer)
	// and the other is on turn, the rack the viewer holds; Rack and Drawn
	// are then "", the other's rack hidden. HeldDrawn is the tiles of Held
	// the record doesn't know, as Drawn is of Rack.
	Held      string `json:"held"`
	HeldDrawn string `json:"heldDrawn"`
	InBag     int    `json:"inBag"`
	Playing   bool   `json:"playing"`
	// Waiting is whether the player before went out, and the player on
	// turn can challenge the play or let it stand (a pass), which ends the
	// game; Rack is then their rack, the tiles that count. Playing is
	// false.
	Waiting bool `json:"waiting"`
}

// GameView is a loaded game, every position of it included, so the
// frontend can go through it without asking again.
type GameView struct {
	Source string `json:"source"`
	// Copy, in a game just loaded, says why it's the library's copy of
	// the game (kept with its analysis): its file is gone.
	Copy string `json:"copy"`
	// LoadNote, in a game just loaded, says what was done with a CGP's last
	// move that didn't fit its board; "" otherwise.
	LoadNote string `json:"loadNote"`
	// StartMove is the opponent's move that led to the position the game
	// starts from (a CGP's lm), as the app writes moves; "" if there's none.
	StartMove string `json:"startMove"`
	// SavedAs is the GCG file the game was opened from or last saved as
	// (SaveGCG saves it there), "" if none; SavedLine the line kept there.
	SavedAs   string `json:"savedAs"`
	SavedLine int    `json:"savedLine"`
	Lexicon   string `json:"lexicon"`
	// LexiconDefault: the lexicon is the app's default, the record (a GCG)
	// not naming one; it may be another's whose tiles are the same (a CSW
	// game read as NWL23), and LoadAs reads it as another.
	LexiconDefault bool `json:"lexiconDefault"`
	// Challenge is the challenge rule: void, single, double, triple, 5pt
	// or 10pt.
	Challenge string `json:"challenge"`
	// PerWord is whether a 5- or 10-point bonus is usually for each word
	// challenged in the game's lexicon (the CSW family's), not once for
	// the play: the challenge dialog's first choice.
	PerWord bool `json:"perWord"`
	// RuleGuessed is whether the challenge rule is a guess (the record
	// doesn't say, or the game is from a position), which can be set once;
	// a game's own rule can't change. RuleLocks says, of each rule the
	// guess can't be set to, why: the challenges already ruled don't fit it.
	RuleGuessed bool              `json:"ruleGuessed"`
	RuleLocks   map[string]string `json:"ruleLocks"`
	Players     []string          `json:"players"`
	// Variant is the game's variant (classic, wordsmog, omgnums, ...);
	// RackSize the tiles a rack holds, and a bingo BingoTiles tiles for
	// BingoBonus points.
	Variant    string `json:"variant"`
	RackSize   int    `json:"rackSize"`
	BingoTiles int    `json:"bingoTiles"`
	BingoBonus int    `json:"bingoBonus"`
	// Transferred is the going-out rule where the player going out gains
	// the other rack's tiles and the other player loses them (OMGNums');
	// otherwise the player going out gains twice them.
	Transferred bool       `json:"transferred"`
	Dim         int        `json:"dim"`
	Bonuses     [][]string `json:"bonuses"`
	Alphabet    []Letter   `json:"alphabet"`
	Turns       []Turn     `json:"turns"`
	Positions   []Position `json:"positions"`
	// Usernames are the players' Woogles usernames, in a game from Woogles
	// (an annotated game's may be names typed in, which no user has).
	Usernames []string `json:"usernames"`
	// Line is the ID of the line shown (0 is the main line), Lines all the
	// game's lines, and Branches where the others part from the one shown.
	Line     int          `json:"line"`
	Lines    []LineView   `json:"lines"`
	Branches []BranchView `json:"branches"`
	// Misscored is how many plays the record scores other than the board
	// does (see Turn.Worth).
	Misscored int `json:"misscored"`
	// Viewer is the player the game is shown to (SetViewer), nil for the
	// player on turn at each position.
	Viewer *int `json:"viewer"`
	// Mode is what the game is shown for, which the app's panels follow:
	// "" for analysis; its owner (owner.go) may say otherwise.
	Mode string `json:"mode"`
	// Limits are what its owner doesn't let the user do, for the app to
	// offer only the rest; nil for none.
	Limits *Limits `json:"limits"`
	// Clock is the game's clock as its owner keeps it, nil for none.
	// LostOnTime is the player who lost the game on time, if one did
	// (Session.EndedOnTime).
	Clock      *ClockView `json:"clock"`
	LostOnTime *int       `json:"lostOnTime"`
}

// LineView is a line of the game: the main line (ID 0) or a variation, how
// many turns it has, and where it parts from the main line: the turn, and
// its move there.
type LineView struct {
	ID    int    `json:"id"`
	Turns int    `json:"turns"`
	Parts int    `json:"parts"`
	Move  string `json:"move"`
}

// BranchView is where another line parts from the one shown: at a turn of
// it, the other line's move.
type BranchView struct {
	Turn  int    `json:"turn"`
	Line  int    `json:"line"`
	Move  string `json:"move"`
	Score int    `json:"score"`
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
	// Kind is play, exchange or pass; a play's Coords and Word are as Play
	// takes them ("." for a tile on the board), an exchange's Exchanged its
	// tiles. Siu is the move in the engine's notation, which names it in
	// the sim's results.
	Kind      string `json:"kind"`
	Coords    string `json:"coords"`
	Word      string `json:"word"`
	Exchanged string `json:"exchanged"`
	Siu       string `json:"siu"`
}

// GameService loads games, edits them, and lists their moves.
type GameService struct {
	cfg    *config.Config
	engine *Engine
	// initial is the game named on the command line, or given to the app
	// (dropped on its icon) before its page asked for it, if any; asked,
	// that the page has asked (Initial), files given later going to it
	// as they come (Opened). initialMu guards both.
	initialMu sync.Mutex
	initial   string
	asked     bool
	// settingsPath is the settings file's (settings.go).
	settingsPath string

	mu     sync.Mutex
	game   *session.Session
	source string
	// owner is the open game's owner (owner.go), nil for an analysis
	// game; replaceGame and setOwner change it.
	owner gameOwner
	// viewer is the player the game is shown to (viewer.go), nil for the
	// player on turn; replaceGame clears it.
	viewer *int
	// nextOwner is the owner of the next game started (expectOwner).
	nextOwner gameOwner
	// lexiconDefault: the game's lexicon is the default, its record naming
	// none (GameView.LexiconDefault).
	lexiconDefault bool
	// saved is the game's key (savedKey) as loaded, started or last saved:
	// the game has changes not saved where it's another. quitting is set
	// once the app may quit with them (quit.go).
	saved string
	// keptAs is the saved game the open game is, in a browser (saved.go):
	// saving it again saves over it.
	keptAs string
	// gcgFile is the GCG file the open game was opened from or last saved
	// as, on the desktop, and gcgLine the line kept in it (the line, not
	// its ID, which a variation promoted takes): Save (SaveGCG) writes
	// that line there, without asking where (export.go).
	gcgFile  string
	gcgLine  *session.Line
	quitting atomic.Bool
	// quitAsks counts the times the page was asked to ask whether to quit,
	// and quitAnswers the asks it had said it was asking at (QuitAsked).
	quitAsks, quitAnswers atomic.Int64
	onQuit                func()
	// sim is the sim running or the last one (sim.go), simID the last
	// one's; onSim, in tests, takes its updates instead of the app.
	sim   *sim
	simID int
	onSim func(SimUpdate)
	// endgame is the endgame search running or the last one (endgame.go);
	// onEndgame, in tests, takes its updates instead of the app.
	endgame   *endgame
	onEndgame func(EndgameUpdate)
	// infer is the read running or the last one (infer.go); onInfer, in
	// tests, takes its updates instead of the app.
	infer   *inferRead
	onInfer func(InferUpdate)
	// peg is the pre-endgame running or the last one (peg.go), pegExplain
	// stops an eventuality being explained; onPeg and onPegOrder, in
	// tests, take its updates and an eventuality's progress instead of the
	// app.
	peg        *pegSearch
	pegExplain func()
	// pegLast is the last eventuality explained (PegEndgame).
	pegLast    *pegExplained
	onPeg      func(PegUpdate)
	onPegOrder func(PegOrderProgress)
	// explain is the explanation under way or the last one (explain.go),
	// explainID the last one's, explainer the service that asks the model;
	// onExplain, in tests, takes its updates instead of the app.
	explain   *explanation
	explainID int
	explainer *explainer.Service
	onExplain func(ExplainUpdate)
	// updater installs and updates the app (update.go).
	updater updater
	// engineUses counts the engine's searches: a sim's results last until
	// its next.
	engineUses int
	// volunteer is the volunteering under way or the last (volunteer.go),
	// speed the last speed test's result; onVolunteer, in tests, takes its
	// updates instead of the app. historyMu guards the volunteer's history
	// file.
	volunteer   *volunteering
	speed       *SpeedResult
	onVolunteer func(VolunteerUpdate)
	historyMu   sync.Mutex
	// analysis is the game's analysis under way or the last (analysis.go),
	// analysisID the last one's; onAnalysis, in tests, takes its updates
	// instead of the app. loaded names the moves of the game as loaded
	// (eventsKey), to tell it unedited; storeDir is the analysis store's
	// folder in tests (else the data folder).
	analysis   *gameAnalysis
	analysisID int
	onAnalysis func(AnalysisUpdate)
	loaded     string
	storeDir   string
	// appSt are the settings the searches read themselves (settings.go).
	appSt appSettings
	// tuneAnalysis, in tests, changes how games are analyzed.
	tuneAnalysis func(*gameanalysis.AnalysisConfig)
	// written is whether searches start from the totals as written down
	// (SetScoresAsWritten).
	written bool
	// batch is the batch of games under way or the last (library.go),
	// batchID the last one's; onBatch, in tests, takes its updates.
	batch   *batchRun
	batchID int
	// batchLoaded are the games BatchGames read, by source, for the
	// batch started next.
	batchLoaded map[string]batchLoad
	onBatch     func(BatchUpdate)
}

// Load loads a game: a GCG file's path, a Woogles game's or annotated
// game's URL or woog:<id>, xt:<id> for cross-tables, or any URL of a GCG;
// or a position to go on from: a CGP, or a .cgp file's path; or one of
// the guide's examples, example:<name> (examples.go); or, in a browser, a
// game saved there, saved:<id> (saved.go).
func (s *GameService) Load(source string) (*GameView, error) {
	return s.LoadAs(source, "")
}

// LoadAs is Load, a GCG that doesn't name its lexicon read with lexicon
// ("": the default one): one of those LexiconsFor gives.
func (s *GameService) LoadAs(source, lexicon string) (*GameView, error) {
	source = strings.TrimSpace(source)
	if source == "" {
		return nil, errors.New("nothing to load")
	}
	if id, ok := strings.CutPrefix(source, savedPrefix); ok {
		return s.OpenSavedGame(id)
	}
	var sess *session.Session
	var err error
	copied := ""
	if name, ok := exampleName(source); ok {
		sess, err = loadExample(s.cfg, name)
	} else {
		sess, err = session.LoadAs(s.cfg, source, lexicon)
		if err != nil {
			if c, cerr := s.libraryCopy(source); cerr == nil && c != nil {
				sess, err = c, nil
				copied = goneNote(source)
			}
		}
	}
	if err != nil {
		return nil, err
	}
	s.StopSim()
	s.StopEndgame()
	s.StopPeg()
	s.StopExplain()
	s.StopAnalysis()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.replaceGame(sess)
	s.source, s.loaded = source, eventsKey(sess.History())
	s.saved, s.keptAs, s.gcgFile = savedKey(sess), "", ""
	if copied == "" { // the library's copy: its file is gone
		s.gcgFile, s.gcgLine = openedGCG(source), sess.Line()
	}
	// Read as the default lexicon, not one chosen, its record naming none.
	_, example := exampleName(source)
	s.lexiconDefault = lexicon == "" && !example && !gamesource.NamesLexicon(source) && copied == ""
	v, err := s.view()
	if v != nil {
		v.Copy, v.LoadNote = copied, sess.CGPNote()
	}
	return v, err
}

// libraryCopy is the game the library kept with its analysis of source, a
// file that no longer exists; nil if source is there, or the library has
// no copy of it.
func (s *GameService) libraryCopy(source string) (*session.Session, error) {
	if _, err := os.Stat(source); !errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	name := gamesource.Name(source)
	if name == "" {
		return nil, nil
	}
	store, err := s.analysisStore()
	if err != nil {
		return nil, err
	}
	defer store.Close()
	gcg, err := store.GCG(name)
	if err != nil || gcg == "" {
		return nil, err
	}
	h, err := gcgio.ParseGCGFromReader(s.cfg, strings.NewReader(gcg))
	if err != nil {
		return nil, fmt.Errorf("the library's copy of %s: %w", source, err)
	}
	return session.FromHistory(s.cfg, h)
}

// NewGameOptions are what a new game is played with.
type NewGameOptions struct {
	// Players are the players' names, the one who goes first first.
	Players []string `yaml:"players" json:"players"`
	Lexicon string   `yaml:"lexicon" json:"lexicon"`
	// Tiles is the letter distribution the user said Lexicon plays with,
	// where its name doesn't tell (LexiconInfo's AskTiles); it's kept for
	// the lexicon's next games. "" otherwise.
	Tiles string `yaml:"-" json:"tiles"`
	// Variant is classic, wordsmog, classic_super, wordsmog_super or
	// omgnums (which plays no lexicon: Lexicon is ignored).
	Variant string `yaml:"variant" json:"variant"`
	// Challenge is void, single, double, triple, 5pt or 10pt.
	Challenge string `yaml:"challenge" json:"challenge"`
}

// New starts a game. Its lexicon is downloaded if it isn't on disk.
func (s *GameService) New(o NewGameOptions) (*GameView, error) {
	ng := session.NewGame{Lexicon: o.Lexicon, Tiles: o.Tiles, Variant: game.Variant(o.Variant)}
	copy(ng.Players[:], o.Players)
	rule, err := turnplayer.ParseChallengeRule(o.Challenge)
	if err != nil {
		return nil, err
	}
	ng.ChallengeRule = rule
	sess, err := session.New(s.cfg, ng)
	if err != nil {
		return nil, err
	}
	if o.Tiles != "" && ng.Variant != game.VarOMGNums {
		if err := s.SetLexiconTiles(o.Lexicon, o.Tiles); err != nil {
			return nil, err
		}
	}
	s.StopSim()
	s.StopEndgame()
	s.StopPeg()
	s.StopExplain()
	s.StopAnalysis()
	s.mu.Lock()
	defer s.mu.Unlock()
	err = s.startGame(sess)
	s.source, s.loaded, s.lexiconDefault = "", "", false
	s.saved, s.keptAs, s.gcgFile = savedKey(sess), "", ""
	if err != nil {
		return nil, err
	}
	return s.view()
}

// LexiconFit is what to do with a GCG that doesn't name its lexicon and
// can't be read with the default one (Default): load it as one of Lexica,
// those whose tiles its plays are made of; Pick is the one to offer first
// (newestOfCommonest).
type LexiconFit struct {
	Default string   `json:"default"`
	Lexica  []string `json:"lexica"`
	Pick    string   `json:"pick"`
}

// LexiconsFor are the lexica a GCG that couldn't be loaded can be loaded
// with (LoadAs), if it doesn't name its lexicon; none otherwise.
func (s *GameService) LexiconsFor(source string) LexiconFit {
	all := s.Lexica()
	fit := LexiconFit{Lexica: gamesource.LexiconsFor(s.cfg, strings.TrimSpace(source), all)}
	if len(all) > 0 {
		fit.Default = all[0]
	}
	fit.Pick = newestOfCommonest(fit.Lexica)
	return fit
}

// lexiconEdition splits a lexicon's name into its family and its edition:
// CSW24 is CSW's 24, CSW19X CSW's 19; a name without a number (CGL) is a
// family of one, edition 0.
var lexiconEdition = regexp.MustCompile(`^(.*?)(\d+)\D*$`)

// newestOfCommonest is the newest edition of the family with the most
// editions among lexica (CSW24 of CSW and NWL, RD29 of RD and CGL); the
// family first in lexica if two have as many, and the first of its newest
// editions. "" for none.
func newestOfCommonest(lexica []string) string {
	type family struct {
		n, edition int
		newest     string
	}
	families := map[string]*family{}
	var order []string
	for _, lex := range lexica {
		name, edition := lex, 0
		if m := lexiconEdition.FindStringSubmatch(lex); m != nil && m[1] != "" {
			name = m[1]
			edition, _ = strconv.Atoi(m[2])
		}
		f, ok := families[name]
		if !ok {
			f = &family{edition: -1}
			families[name] = f
			order = append(order, name)
		}
		f.n++
		if edition > f.edition {
			f.edition, f.newest = edition, lex
		}
	}
	var best *family
	for _, name := range order {
		if f := families[name]; best == nil || f.n > best.n {
			best = f
		}
	}
	if best == nil {
		return ""
	}
	return best.newest
}

// Lexica are the lexica a new game can be played with: those Woogles
// plays and those on disk, the default one first.
func (s *GameService) Lexica() []string {
	def := strings.ToUpper(s.cfg.GetString(config.ConfigDefaultLexicon))
	var names []string
	for n := range lexiconAbout {
		names = append(names, n)
	}
	dir := filepath.Join(s.cfg.GetString(config.ConfigDataPath), "lexica", "gaddag")
	if files, err := os.ReadDir(dir); err == nil {
		for _, f := range files {
			if name, ok := strings.CutSuffix(f.Name(), ".kwg"); ok && !f.IsDir() {
				names = append(names, strings.ToUpper(name))
			}
		}
	}
	slices.Sort(names)
	names = slices.Compact(names)
	if def != "" {
		names = append([]string{def}, slices.DeleteFunc(names, func(n string) bool { return n == def })...)
	}
	return names
}

// Play plays a word at a turn: coords as in a GCG ("8D" across, "D8"
// down), word its letters (lower case for a blank, "." or the letter for a
// tile on the board). rack is the player's rack, "" for the record's or,
// where it has none, exactly the tiles played. Later turns are cut.
func (s *GameService) Play(turn int, rack, coords, word string) (*GameView, error) {
	return s.edit(gameEdit{kind: editMove, turn: turn, player: -1, rack: rack}, func(g *session.Session) error { return g.Play(turn, rack, coords, word) })
}

// Exchange exchanges tiles at a turn; rack as for Play.
func (s *GameService) Exchange(turn int, rack, tiles string) (*GameView, error) {
	return s.edit(gameEdit{kind: editMove, turn: turn, player: -1, rack: rack}, func(g *session.Session) error { return g.Exchange(turn, rack, tiles) })
}

// Pass passes at a turn; rack as for Play.
func (s *GameService) Pass(turn int, rack string) (*GameView, error) {
	return s.edit(gameEdit{kind: editMove, turn: turn, player: -1, rack: rack}, func(g *session.Session) error { return g.Pass(turn, rack) })
}

// ChallengeWord is a word a play formed, and whether the lexicon has it.
type ChallengeWord struct {
	Word  string `json:"word"`
	Valid bool   `json:"valid"`
}

// ChallengeWords are the words the play before a turn formed, to
// challenge there.
func (s *GameService) ChallengeWords(turn int) ([]ChallengeWord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return nil, errors.New("no game loaded")
	}
	ws, err := s.game.Words(turn)
	if err != nil {
		return nil, err
	}
	out := make([]ChallengeWord, len(ws))
	for i, w := range ws {
		out[i] = ChallengeWord{Word: w.Word, Valid: w.Valid}
	}
	return out, nil
}

// Challenge challenges the play before a turn: words are the words
// challenged (none: all it formed); perWord gives a 5- or 10-point bonus
// for each word challenged, not once for the play.
func (s *GameService) Challenge(turn int, words []string, perWord bool) (*GameView, error) {
	return s.edit(gameEdit{kind: editChallenge, turn: turn, player: -1}, func(g *session.Session) error { return g.Challenge(turn, words, perWord) })
}

// SetChallengeRule sets the game's challenge rule, where it was guessed
// (session.SetChallengeRule): void, single, double,
// triple, 5pt or 10pt.
func (s *GameService) SetChallengeRule(rule string) (*GameView, error) {
	r, err := turnplayer.ParseChallengeRule(rule)
	if err != nil {
		return nil, err
	}
	return s.edit(gameEdit{kind: editRule, turn: -1, player: -1}, func(g *session.Session) error { return g.SetChallengeRule(r) })
}

// FixScores gives the plays the record scores wrong the score they're
// worth, noting the score they had as what they were scored as. A game as
// loaded stays so: its analysis is kept and shown as before.
func (s *GameService) FixScores() (*GameView, error) {
	return s.annotate(gameEdit{kind: editScores, turn: -1, player: -1}, func(g *session.Session) error { return g.FixScores() })
}

// ChallengeBonuses takes the challenge's bonus folded into the scores of
// plays at turns out of them: each scores its worth and gets the bonus
// after it. It adds moves, so it's an edit: the game's analysis isn't
// kept.
func (s *GameService) ChallengeBonuses(turns []int) (*GameView, error) {
	return s.edit(gameEdit{kind: editScores, turn: -1, player: -1}, func(g *session.Session) error { return g.ChallengeBonuses(turns) })
}

// SetScoredAs notes that the play at a turn was written down as scoring
// points (its worth: no note). A game as loaded stays so.
func (s *GameService) SetScoredAs(turn, points int) (*GameView, error) {
	return s.annotate(gameEdit{kind: editScores, turn: turn, player: -1}, func(g *session.Session) error { return g.SetScoredAs(turn, points) })
}

// annotate is an edit that leaves the game's moves as they were: a game as
// loaded stays so.
func (s *GameService) annotate(e gameEdit, f func(*session.Session) error) (*GameView, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return nil, errors.New("no game loaded")
	}
	if err := s.mayEdit(e); err != nil {
		return nil, err
	}
	unedited := s.loaded != "" && eventsKey(s.game.History()) == s.loaded
	if err := f(s.game); err != nil {
		return nil, err
	}
	s.changed()
	if unedited {
		s.loaded = eventsKey(s.game.History())
	}
	return s.view()
}

// SetTimePenalty sets the points a player lost on time at the game's end
// (0: none).
func (s *GameService) SetTimePenalty(player, points int) (*GameView, error) {
	return s.edit(gameEdit{kind: editScores, turn: -1, player: player}, func(g *session.Session) error { return g.SetTimePenalty(player, points) })
}

// SetRack sets a player's rack at a turn.
func (s *GameService) SetRack(turn, player int, rack string) (*GameView, error) {
	return s.edit(gameEdit{kind: editRack, turn: turn, player: player, rack: rack}, func(g *session.Session) error { return g.SetRack(turn, player, rack) })
}

// RackCuts is whether setting a rack (SetRack) would cut the line at its
// turn, deleting the moves from there: the app asks first.
func (s *GameService) RackCuts(turn, player int, rack string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return false, errors.New("no game loaded")
	}
	return s.game.RackCuts(turn, player, rack)
}

// edit makes the change f, which does as e says, to the open game, if
// the game's owner lets it.
func (s *GameService) edit(e gameEdit, f func(*session.Session) error) (*GameView, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.game == nil {
		return nil, errors.New("no game loaded")
	}
	if err := s.mayEdit(e); err != nil {
		return nil, err
	}
	if err := f(s.game); err != nil {
		return nil, err
	}
	s.changed()
	return s.view()
}

// at is the position after turns moves, for a look at it as kind says,
// if the game's owner lets the user look.
func (s *GameService) at(kind lookKind, turns int) (*game.Game, *session.Session, error) {
	s.mu.Lock()
	sess, written, o := s.game, s.written, s.owner
	s.mu.Unlock()
	if sess == nil {
		return nil, nil, errors.New("no game loaded")
	}
	g, err := sess.At(turns)
	if err == nil {
		err = mayLook(o, sess, gameLook{kind: kind, turns: turns}, g)
	}
	if err == nil && written {
		// The searches start from the totals as written down.
		off := sess.Written(turns)
		for p := range off {
			g.SetPointsFor(p, g.PointsFor(p)+off[p])
		}
	}
	return g, sess, err
}

// SetScoresAsWritten makes the searches of a position (sims, reads,
// explanations, pre-endgames, endgames) start from the players' totals as
// written down, where a play was written down wrong before it, or from
// the scores (the record's) again. A game's analysis keeps the scores.
func (s *GameService) SetScoresAsWritten(on bool) {
	s.mu.Lock()
	s.written = on
	s.mu.Unlock()
}

// view is the game as the frontend shows it; s.mu is held.
func (s *GameService) view() (*GameView, error) {
	v, err := viewOf(s.game, s.source)
	if v != nil {
		v.LexiconDefault = s.lexiconDefault
		if v.SavedAs = s.savedAsLocked(); v.SavedAs != "" {
			v.SavedLine = s.gcgLine.ID
		}
		if p, ok := s.game.EndedOnTime(); ok {
			v.LostOnTime = &p
		}
		if s.viewer != nil {
			if err := seenBy(s.game, v, *s.viewer); err != nil {
				return nil, err
			}
		}
		if s.owner != nil {
			s.owner.show(s.game, v)
		}
	}
	return v, err
}

// viewOf is a game as the frontend shows it, loaded from source.
func viewOf(sess *session.Session, source string) (*GameView, error) {
	h, rules := sess.History(), sess.Rules()
	ld := rules.LetterDistribution()
	tm := ld.TileMapping()
	v := &GameView{Source: source, Lexicon: h.Lexicon, Challenge: turnplayer.ShowChallengeRule(h.ChallengeRule)}
	_, v.PerWord = session.LexiconRule(h.Lexicon)
	v.RuleGuessed = sess.RuleGuessed()
	v.RuleLocks = map[string]string{}
	for _, name := range []string{"void", "single", "double", "triple", "5pt", "10pt"} {
		if r, err := turnplayer.ParseChallengeRule(name); err == nil && r != h.ChallengeRule {
			if err := sess.RuleFits(r); err != nil {
				v.RuleLocks[name] = err.Error()
			}
		}
	}
	fromWoogles := strings.HasPrefix(gamesource.Name(source), "woog:")
	for _, p := range h.Players {
		v.Players = append(v.Players, playerName(h, p))
		if fromWoogles {
			v.Usernames = append(v.Usernames, p.Nickname)
		}
	}
	dist := ld.Distribution()
	for i := range int(tm.NumLetters()) {
		ml := tilemapping.MachineLetter(i)
		l := Letter{Letter: ml.UserVisible(tm, false), Score: ld.Score(ml), Count: int(dist[i]), Vowel: i > 0 && ml.IsVowel(ld)}
		if r := tm.RackLetter(ml); r != ml {
			l.Rack = r.UserVisible(tm, false)
		}
		if f := omgnums.Shown(l.Letter); f != l.Letter {
			l.Face = f
		}
		v.Alphabet = append(v.Alphabet, l)
	}
	off := [2]int{} // the totals written down, less the record's
	for _, e := range h.Events {
		t := turnOf(e)
		if t.ScoredAs != nil {
			off[t.Player%2] += *t.ScoredAs - t.Score
		}
		if o := off[t.Player%2]; o != 0 {
			t.Sheet = ptr(t.Cumulative + o)
		}
		v.Turns = append(v.Turns, t)
	}
	if bad, err := sess.Misscored(); err == nil {
		for _, b := range bad {
			v.Turns[b.Turn].Worth = ptr(b.Worth)
			if b.Bonus > 0 {
				v.Turns[b.Turn].Bonus = ptr(b.Bonus)
			}
		}
		v.Misscored = len(bad)
	}
	v.Line = sess.Line().ID
	for _, l := range sess.Lines() {
		lv := LineView{ID: l.ID, Turns: len(l.History().Events), Parts: sess.Parts(l)}
		if evts := l.History().Events; lv.Parts < len(evts) && l.ID != 0 {
			lv.Move = turnOf(evts[lv.Parts]).Move
			if g, err := sess.LineAt(l, lv.Parts); err == nil {
				lv.Move = eventMove(evts[lv.Parts], g, lv.Move)
			}
		}
		v.Lines = append(v.Lines, lv)
	}
	for _, b := range sess.Branches() {
		t := turnOf(b.Event)
		// The other line's move, its tiles on the board then shown.
		if g, err := sess.At(b.Turn); err == nil {
			t.Move = eventMove(b.Event, g, t.Move)
		}
		v.Branches = append(v.Branches, BranchView{Turn: b.Turn, Line: b.Line, Move: t.Move, Score: t.Score})
	}
	start := sess.StartMove()
	if start != nil {
		v.StartMove = startMoveText(start)
	}
	var prev map[[2]int]bool
	for t := 0; t <= len(h.Events); t++ {
		g, err := sess.At(t)
		if err != nil {
			return nil, fmt.Errorf("turn %d: %w", t, err)
		}
		if t == 0 {
			b := g.Board()
			v.Variant = string(g.Rules().Variant())
			v.RackSize, v.BingoTiles, v.BingoBonus = g.RackSize(), b.BingoTiles(), b.BingoBonus()
			v.Transferred = g.Rules().GoingOut() == game.GoingOutTransferred
			v.Dim = b.Dim()
			for r := range v.Dim {
				row := make([]string, v.Dim)
				for c := range v.Dim {
					row[c] = b.GetBonus(r, c).Name()
				}
				v.Bonuses = append(v.Bonuses, row)
			}
		}
		if t < len(h.Events) {
			// The move made from here, the tiles on the board it plays
			// through shown, as the shell writes moves.
			v.Turns[t].Move = eventMove(h.Events[t], g, v.Turns[t].Move)
		}
		pos := position(g, ld, t, sess.Known(t, g.PlayerOnTurn()))
		if off := sess.Written(t); off != [2]int{} {
			pos.Written = []int{pos.Scores[0] + off[0], pos.Scores[1] + off[1]}
		}
		now := map[[2]int]bool{}
		for _, tl := range pos.Tiles {
			sq := [2]int{tl.Row, tl.Col}
			now[sq] = true
			if prev != nil && !prev[sq] {
				pos.Last = append(pos.Last, sq)
			}
		}
		if t == 0 && start != nil {
			pos.Last = start.Placed
		}
		prev = now
		v.Positions = append(v.Positions, pos)
	}
	return v, nil
}

// position is the game after some turns; known is the tiles the record
// knows on the rack of the player on turn. While the game is on, the rack
// shown is the game's, those tiles topped up at random (Drawn says which
// were drawn); once it's over, the known tiles alone.
func position(g *game.Game, ld *tilemapping.LetterDistribution, turns int, known string) Position {
	tm := ld.TileMapping()
	b := g.Board()
	rack, drawn := known, ""
	switch g.Playing() {
	case pb.PlayState_PLAYING:
		rack = g.RackLettersFor(g.PlayerOnTurn())
		drawn = session.Drawn(rack, known, tm)
	case pb.PlayState_WAITING_FOR_FINAL_PASS:
		// The bag is empty: the rack is the tiles left.
		rack = g.RackLettersFor(g.PlayerOnTurn())
	}
	pos := Position{
		Turns:   turns,
		OnTurn:  g.PlayerOnTurn(),
		Scores:  []int{g.PointsFor(0), g.PointsFor(1)},
		Rack:    rack,
		Drawn:   drawn,
		InBag:   g.Bag().TilesRemaining(),
		Playing: g.Playing() == pb.PlayState_PLAYING,
		Waiting: g.Playing() == pb.PlayState_WAITING_FOR_FINAL_PASS,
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
			// A blank's from the blanks, OMGNums' ⊕ from the ±s.
			counts[tm.RackLetter(ml)]--
		}
	}
	if rack != "" {
		for _, ml := range g.RackFor(g.PlayerOnTurn()).TilesOn() {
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
	t := Turn{Player: int(e.PlayerIndex), Rack: e.Rack, Score: int(e.Score), Cumulative: int(e.Cumulative), Bingo: e.IsBingo, Note: session.NoteText(e.Note)}
	if n, ok := session.ScoredAs(e.Note); ok && e.Type == pb.GameEvent_TILE_PLACEMENT_MOVE {
		t.ScoredAs = &n
	}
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

// MoveList is a position's moves, and the tiles they're made of where
// that is the rack's known tiles alone (From; "" for the whole rack).
type MoveList struct {
	Moves []GenMove `json:"moves"`
	From  string    `json:"from"`
	// Played is the move the record makes there, nil if it makes none.
	Played *PlayedMove `json:"played"`
}

// PlayedMove is the move played at a position whose moves are listed,
// in the list or not, and its rank by static equity among all the moves
// there: 1 is the best, 0 for one that isn't among them (a phony).
type PlayedMove struct {
	Move GenMove `json:"move"`
	Rank int     `json:"rank"`
}

// Moves lists the moves of the player on turn after turns of the game's
// turns, best first by static equity, at most n of them. Known: where the
// record knows only some of the rack's tiles, the moves of those alone,
// not of the rack they're topped up to at random; a move of them is made
// as well on the whole rack.
func (s *GameService) Moves(turns, n int, known bool) (MoveList, error) {
	g, sess, err := s.at(lookMoves, turns)
	if err != nil {
		return MoveList{}, err
	}
	var from string
	if known {
		if from, err = knownOnly(g, sess, turns); err != nil {
			return MoveList{}, err
		}
	}
	moves, played, err := s.moves(g, n, playedMove(sess.History().Events, g, turns))
	return MoveList{Moves: moves, From: from, Played: played}, err
}

// knownOnly leaves on the rack on turn only the tiles the record knows of
// it, if it knows some but not all, and gives them ("" if it changed
// nothing).
func knownOnly(g *game.Game, sess *session.Session, turns int) (string, error) {
	on := g.PlayerOnTurn()
	known := sess.Known(turns, on)
	if known == "" || session.Drawn(g.RackLettersFor(on), known, g.Alphabet()) == "" {
		return "", nil
	}
	mls, err := tilemapping.ToMachineLetters(known, g.Alphabet())
	if err != nil {
		return "", err
	}
	r := tilemapping.NewRack(g.Alphabet())
	r.Set(mls)
	g.ThrowRacksInFor(on)
	if err := g.SetRackForOnly(on, r); err != nil {
		return "", err
	}
	return known, nil
}

// moves lists g's moves, best first, at most n of them, and values made,
// the move played there (nil for none).
func (s *GameService) moves(g *game.Game, n int, made *move.Move) ([]GenMove, *PlayedMove, error) {
	if s.simming() {
		return nil, nil, errors.New("the engine is simming: stop the sim first")
	}
	if s.reading() {
		return nil, nil, errors.New("the engine is reading the opponent's leave: stop it first")
	}
	if s.solving() {
		return nil, nil, errors.New("the engine is solving the endgame: stop it first")
	}
	if s.pegging() {
		return nil, nil, errors.New("the engine is solving the pre-endgame: stop it first")
	}
	s.usedEngine()
	e, err := s.engine.get()
	if err != nil {
		return nil, nil, err
	}
	if made != nil {
		// As the board scores it and the rack leaves it, whatever the
		// record says.
		if made, err = siuengine.MoveFromSIU(g, siuengine.MoveToSIU(made, g.Board(), g.Alphabet())); err != nil {
			made = nil
		}
	}
	// Without made: a phony given to the engine comes back in the list.
	moves, err := e.ListTopMoves(g, nil, n)
	if err != nil {
		return nil, nil, err
	}
	ld := g.Rules().LetterDistribution()
	out := make([]GenMove, 0, min(n, len(moves)))
	for _, m := range moves[:min(n, len(moves))] {
		out = append(out, genMove(m, g.Board(), ld))
	}
	if made == nil {
		return out, nil, nil
	}
	same := func(m *move.Move) bool { return m.Equals(made, false, true) }
	if i := slices.IndexFunc(moves[:len(out)], same); i >= 0 {
		return out, &PlayedMove{Move: out[i], Rank: i + 1}, nil
	}
	// Below those listed: its rank is among them all.
	all, err := e.ListMoves(g, nil)
	if err != nil {
		return nil, nil, err
	}
	if i := slices.IndexFunc(all, same); i >= 0 {
		return out, &PlayedMove{Move: genMove(all[i], g.Board(), ld), Rank: i + 1}, nil
	}
	// A phony: just its equity.
	if _, err := e.ListTopMoves(g, made, 1); err != nil {
		return nil, nil, err
	}
	return out, &PlayedMove{Move: genMove(made, g.Board(), ld)}, nil
}

// wooglesIDAuth is the ID authority of Woogles' games (their GCGs'
// "#id io.woogles <id>").
const wooglesIDAuth = "io.woogles"

// playerName is how the app names a player of h's game: by their username
// in a Woogles game, where that is who they are; elsewhere by their name
// where the record gives one.
func playerName(h *pb.GameHistory, p *pb.PlayerInfo) string {
	if p.Nickname != "" && (p.RealName == "" || h.GetIdAuth() == wooglesIDAuth) {
		return p.Nickname
	}
	if p.RealName != "" {
		return p.RealName
	}
	return p.Nickname
}

func genMove(m *move.Move, b *board.GameBoard, ld *tilemapping.LetterDistribution) GenMove {
	tm := ld.TileMapping()
	gm := GenMove{Move: describe(m, b), Score: m.Score(), Equity: m.Equity(), Leave: m.Leave().UserVisible(tm), Bingo: m.BingoPlayed(),
		Siu: siuengine.MoveToSIU(m, b, tm)}
	switch m.Action() {
	case move.MoveTypeExchange:
		gm.Kind, gm.Exchanged = "exchange", m.TilesStringExchange()
		return gm
	case move.MoveTypePlay:
		gm.Kind, gm.Coords, gm.Word = "play", m.BoardCoords(), m.TilesString()
	default:
		gm.Kind = "pass"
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

// SwitchLine shows another line of the game.
func (s *GameService) SwitchLine(id int) (*GameView, error) {
	return s.edit(gameEdit{kind: editLine, turn: -1, player: -1}, func(g *session.Session) error { return g.Switch(id) })
}

// DeleteLine deletes a line of the game.
func (s *GameService) DeleteLine(id int) (*GameView, error) {
	return s.edit(gameEdit{kind: editLine, turn: -1, player: -1}, func(g *session.Session) error { return g.Delete(id) })
}

// PromoteLine makes a variation the main line.
func (s *GameService) PromoteLine(id int) (*GameView, error) {
	return s.edit(gameEdit{kind: editLine, turn: -1, player: -1}, func(g *session.Session) error { return g.Promote(id) })
}

// Initial is the game the app was started with (its command line's
// argument: a GCG file's path or any source Load takes), "" if none.
func (s *GameService) Initial() string {
	s.initialMu.Lock()
	defer s.initialMu.Unlock()
	s.asked = true
	return s.initial
}

// Opened takes a file given to the app (dropped on its icon, or opened
// with it from the Finder): the page loads it, or, not yet started, takes
// it as the game the app starts with.
func (s *GameService) Opened(path string) {
	s.initialMu.Lock()
	if !s.asked {
		s.initial = path
		s.initialMu.Unlock()
		return
	}
	s.initialMu.Unlock()
	hostEmit("open-file", path)
}

// OpenFile asks for a game (a GCG) or a position (a CGP) file and returns
// its path, "" if none was chosen.
func (s *GameService) OpenFile() (string, error) {
	return hostOpenFile("Open a game or a position", [][2]string{
		{"Games and positions (*.gcg, *.cgp)", "*.gcg;*.cgp"},
		{"Games (*.gcg)", "*.gcg"},
		{"Positions (*.cgp)", "*.cgp"},
	})
}

// describe is a move as the shell writes it: a play with the tiles on the
// board it plays through in parentheses ("E3 JAVE(LI)N"), read on the
// board before it; a pass or an exchange as is.
func describe(m *move.Move, b *board.GameBoard) string {
	if m.Action() != move.MoveTypePlay {
		return m.ShortDescription()
	}
	return strings.TrimSpace(b.MoveDescriptionWithPlaythrough(m))
}

// eventMove is a record's tile placement as the shell writes moves, on the
// game before it; any other move, or one that doesn't read, as written.
func eventMove(e *pb.GameEvent, g *game.Game, written string) string {
	if e.Type != pb.GameEvent_TILE_PLACEMENT_MOVE {
		return written
	}
	m, err := game.MoveFromEvent(e, g.Alphabet(), g.Board())
	if err != nil {
		return written
	}
	return describe(m, g.Board())
}

// startMoveText is a CGP's last move as the app writes moves: "J11 (WO)E".
func startMoveText(m *siuengine.LastMove) string {
	if play, ok := strings.CutPrefix(m.Move, "phony."); ok {
		return strings.TrimSpace(siuengine.ShellDescription(play)) + ", taken off"
	}
	return strings.TrimSpace(siuengine.ShellDescription(m.Move))
}

func ptr[T any](v T) *T { return &v }
