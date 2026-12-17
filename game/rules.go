package game

import (
	"errors"
	"fmt"

	"github.com/rs/zerolog/log"

	"github.com/domino14/word-golib/kwg"
	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/alphadawg"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/lexicon"
	"github.com/domino14/macondo/omgnums"
)

type Variant string

const (
	VarClassic  Variant = "classic"
	VarWordSmog Variant = "wordsmog"
	// Redundant information, but we are deciding to treat different board
	// layouts as different variants.
	VarClassicSuper  Variant = "classic_super"
	VarWordSmogSuper Variant = "wordsmog_super"
	// OMGNums, the crossword game of equations (omgnums/RULES.md): its
	// own board and tiles, 8-tile racks, and equations for words.
	VarOMGNums Variant = "omgnums"
)

// OMGNums' rules that differ from the Crossword Game's.
const (
	OMGNumsRackSize      = 8
	OMGNumsBingoBonus    = 40
	OMGNumsExchangeLimit = 5
	OMGNumsDistribution  = "omgnums"
)

// GoingOut is how the tiles left on the other rack score when a player
// goes out.
type GoingOut int

const (
	// GoingOutDoubled: the player going out scores twice the other
	// rack's tiles.
	GoingOutDoubled GoingOut = iota
	// GoingOutTransferred: the player going out scores the other rack's
	// tiles, and the other player loses them. The spread is the same.
	GoingOutTransferred
)

// IsWordSmog reports whether v is one of the WordSmog variants, where any
// anagram of a valid word is playable.
func IsWordSmog(v Variant) bool {
	return v == VarWordSmog || v == VarWordSmogSuper
}

const DefaultExchangeLimit = 7

// GameRules is a simple struct that encapsulates the instantiated objects
// needed to actually play a game.
type GameRules struct {
	cfg           *config.Config
	board         *board.GameBoard
	dist          *tilemapping.LetterDistribution
	lexicon       lexicon.Lexicon
	variant       Variant
	alphaDawg     *kwg.KWG
	boardname     string
	distname      string
	exchangeLimit int
	rackSize      int
	goingOut      GoingOut
}

// AlphaDawg returns the alpha dawg backing a WordSmog game, or nil for classic
// variants. Move generators need it to generate anagram plays.
func (g GameRules) AlphaDawg() *kwg.KWG {
	return g.alphaDawg
}

func (g GameRules) Config() *config.Config {
	return g.cfg
}

func (g GameRules) Board() *board.GameBoard {
	return g.board
}

func (g GameRules) LetterDistribution() *tilemapping.LetterDistribution {
	return g.dist
}

func (g GameRules) Lexicon() lexicon.Lexicon {
	return g.lexicon
}

func (g GameRules) LexiconName() string {
	return g.lexicon.Name()
}

func (g GameRules) BoardName() string {
	return g.boardname
}

func (g GameRules) LetterDistributionName() string {
	return g.distname
}

func (g GameRules) Variant() Variant {
	return g.variant
}

func (g GameRules) ExchangeLimit() int {
	return g.exchangeLimit
}

// RackSize is how many tiles a rack holds.
func (g GameRules) RackSize() int {
	return g.rackSize
}

// GoingOut is how the other rack's tiles score when a player goes out.
func (g GameRules) GoingOut() GoingOut {
	return g.goingOut
}

// SetGoingOut sets how the other rack's tiles score when a player goes
// out: a house rule for any variant, and OMGNums' own rule.
func (g *GameRules) SetGoingOut(o GoingOut) {
	g.goingOut = o
}

// loadKWG loads a lexicon's word graph, after making sure, once per process,
// that the file is on disk and is the published one. Every game gets its
// rules here, so this covers the programs that never go through the shell's
// `set lexicon`: the bot, autoplay, the analysis tools.
func loadKWG(cfg *config.Config, lexiconName, letterDistributionName string) (*kwg.KWG, error) {
	if err := lexicon.EnsureLexiconFileOnce(lexiconName, ".kwg", cfg.WGLConfig()); err != nil {
		log.Info().Err(err).Str("lexicon", lexiconName).
			Msg("could not download word graph; will try to load from disk")
	}
	return kwg.GetKWG(cfg.WGLConfig(), lexiconName, kwg.WithDistribution(letterDistributionName))
}

func NewBasicGameRules(cfg *config.Config,
	lexiconName, boardLayoutName, letterDistributionName string,
	variant Variant) (*GameRules, error) {

	if variant == VarOMGNums {
		return newOMGNumsRules(cfg)
	}
	dist, err := tilemapping.GetDistribution(cfg.WGLConfig(), letterDistributionName)
	if err != nil {
		return nil, err
	}

	var bd []string
	switch boardLayoutName {
	case board.CrosswordGameLayout, "":
		bd = board.CrosswordGameBoard
	case board.SuperCrosswordGameLayout:
		bd = board.SuperCrosswordGameBoard
	default:
		return nil, errors.New("unsupported board layout")
	}

	// WordSmog plays out of an alpha dawg -- a word graph of alphagrams -- so
	// word validation uses it instead of the gaddag. Leaves are the classic
	// ones for the lexicon.
	wordSmog := IsWordSmog(variant)
	var kad *kwg.KWG
	if wordSmog && lexiconName != "" {
		if err := alphadawg.EnsureKAD(lexiconName, cfg.WGLConfig()); err != nil {
			log.Info().Err(err).Str("lexicon", lexiconName).
				Msg("could not download alpha dawg; will try to load from disk")
		}
		kad, err = alphadawg.Get(cfg.WGLConfig(), lexiconName, letterDistributionName)
		if err != nil {
			return nil, fmt.Errorf("WordSmog needs an alpha dawg for %s: %w", lexiconName, err)
		}
	}

	// The words a play may form: any at all without a lexicon, else the
	// lexicon's (in WordSmog, any anagram of one).
	var lex lexicon.Lexicon
	switch {
	case lexiconName == "":
		lex = &lexicon.AcceptAll{Alph: dist.TileMapping()}
	case wordSmog:
		lex = &alphadawg.Lexicon{KWG: kad}
	default:
		k, err := loadKWG(cfg, lexiconName, letterDistributionName)
		if err != nil {
			return nil, err
		}
		lex = &kwg.Lexicon{KWG: *k}
	}

	exchLimit := DefaultExchangeLimit
	if lexicon.IsSpanish(lexiconName) {
		// XXX: It's a little bit ghetto, for sure.
		exchLimit = 1
	}

	rules := &GameRules{
		cfg:           cfg,
		dist:          dist,
		distname:      letterDistributionName,
		board:         board.MakeBoard(bd),
		boardname:     boardLayoutName,
		lexicon:       lex,
		variant:       variant,
		alphaDawg:     kad,
		exchangeLimit: exchLimit,
		rackSize:      RackTileLimit,
	}
	return rules, nil
}

// newOMGNumsRules is OMGNums' rules: its own board, tiles and equations,
// whatever lexicon, layout or distribution the caller had (a shell's
// defaults, say).
func newOMGNumsRules(cfg *config.Config) (*GameRules, error) {
	dist, err := tilemapping.GetDistribution(cfg.WGLConfig(), OMGNumsDistribution)
	if err != nil {
		return nil, err
	}
	bd := board.MakeBoard(board.OMGNumsBoard)
	bd.SetBingo(OMGNumsRackSize, OMGNumsBingoBonus)
	return &GameRules{
		cfg:           cfg,
		dist:          dist,
		distname:      OMGNumsDistribution,
		board:         bd,
		boardname:     board.OMGNumsLayout,
		lexicon:       &omgnums.Lexicon{Alph: dist.TileMapping()},
		variant:       VarOMGNums,
		exchangeLimit: OMGNumsExchangeLimit,
		rackSize:      OMGNumsRackSize,
		goingOut:      GoingOutTransferred,
	}, nil
}

// MaxCanExchange is the most tiles a player can exchange with inbag tiles
// in the bag, under the Crossword Game's rack size.
func MaxCanExchange(inbag, exchLimit int) int {
	return MaxCanExchangeRack(inbag, exchLimit, RackTileLimit)
}

// MaxCanExchangeRack is MaxCanExchange for racks of rackSize tiles: no
// exchange with fewer than exchLimit tiles in the bag, and no more tiles
// than the bag holds.
func MaxCanExchangeRack(inbag, exchLimit, rackSize int) int {
	if inbag < exchLimit {
		return 0
	}
	return min(inbag, rackSize)
}
