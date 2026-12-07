package main

import (
	"errors"
	"fmt"
	"math"
	"strings"

	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/word-golib/tilemapping"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/siuengine"
)

// The value nets: the net value column of the moves (the engine's
// `mleval`). A net runs on this computer (ONNX Runtime; the net and the
// library are downloaded the first time) or on a Triton server. Each
// family of lexica has its net: English (NWL and the other English
// lexica but Collins), Collins, and each other alphabet.

// NetSettings are where the value nets run (Triton: on the Triton server
// at TritonURL, "host:port"; else on this computer) and the net of each
// family of lexica (Models, by family: see netFamily), "" or missing the
// default. Unsaved, they are the configuration's (config.yaml's
// triton-use-triton and triton-http-url).
type NetSettings struct {
	Triton    bool              `yaml:"triton" json:"triton"`
	TritonURL string            `yaml:"triton-url,omitempty" json:"tritonURL"`
	Models    map[string]string `yaml:"models,omitempty" json:"models"`
}

// NetFamily is a family of lexica with its own net: its key in
// NetSettings.Models, its name, the default net, and the published nets
// it can play with (the default first).
type NetFamily struct {
	Key     string   `json:"key"`
	Name    string   `json:"name"`
	Default string   `json:"default"`
	Nets    []string `json:"nets"`
}

// NetChoices are the families and their nets, and the configuration's
// settings, for the settings unsaved.
type NetChoices struct {
	Families []NetFamily `json:"families"`
	Config   NetSettings `json:"config"`
}

// netFamily is the family of a lexicon: "english", "collins", or another
// alphabet's letter distribution ("spanish"), as the nets' names have it.
func netFamily(lexicon string, ld *tilemapping.LetterDistribution) string {
	switch suffix := game.MLModelSuffix(lexicon, ld); suffix {
	case "":
		return "english"
	case "csw":
		return "collins"
	default:
		return suffix
	}
}

// NetChoices are the families of lexica that have nets, and their nets:
// those published at the revision this Macondo downloads from
// (config.DefaultMLModelsURL).
func (s *GameService) NetChoices() NetChoices {
	base := s.cfg.GetString(config.ConfigTritonModelName)
	return NetChoices{
		Families: []NetFamily{
			{Key: "english", Name: "English (NWL and others)", Default: base, Nets: []string{"macondo-tf", "macondo-tf-selfplay"}},
			{Key: "collins", Name: "Collins", Default: base + "-csw", Nets: []string{"macondo-tf-csw", "macondo-tf", "macondo-tf-selfplay"}},
			{Key: "spanish", Name: "Spanish", Default: base + "-spanish", Nets: []string{"macondo-tf-spanish"}},
		},
		Config: s.configNets(),
	}
}

// configNets are the configuration's net settings.
func (s *GameService) configNets() NetSettings {
	return NetSettings{
		Triton:    s.cfg.GetBool(config.ConfigTritonUseTriton),
		TritonURL: s.cfg.GetString(config.ConfigTritonHTTPURL),
	}
}

// nets are the net settings: the app's, else the configuration's.
func (s *GameService) nets() NetSettings {
	s.loadAppSettings()
	s.appSt.mu.Lock()
	saved := s.appSt.netsSaved
	s.appSt.mu.Unlock()
	if !saved {
		return s.configNets()
	}
	return s.netSettings()
}

// netFor is the net a game plays with, made available to the engine, and
// the engine's options to run it: the family's net if the settings name
// one, else the configured net (triton-model-name) for the lexicon.
func (s *GameService) netFor(g *game.Game) (string, [][2]string, error) {
	ns := s.nets()
	triton := ""
	if ns.Triton {
		triton = strings.TrimSpace(ns.TritonURL)
		if triton == "" {
			return "", nil, errors.New("the value nets run on a Triton server, but its address isn't set")
		}
	}
	ld := g.Rules().LetterDistribution()
	lexicon := g.LexiconName()
	name := strings.TrimSpace(ns.Models[netFamily(lexicon, ld)])
	var err error
	switch {
	case name == "":
		name, err = game.EngineMLModelOn(s.cfg, s.cfg.GetString(config.ConfigTritonModelName), lexicon, ld, triton)
	case triton == "":
		err = game.EnsureEngineMLModel(s.cfg, name, lexicon)
	}
	if err != nil {
		return "", nil, err
	}
	return name, game.EngineMLOptionsOn(s.cfg, triton), nil
}

// NetValue is the value net's verdict on a move (in the engine's
// notation): the player's chance to win (draws half), the spread it
// expects at the game's end, and where the net has them (Opp true), the
// chance the opponent bingos next and their next score.
type NetValue struct {
	Siu      string  `json:"siu"`
	Win      float64 `json:"win"`
	Spread   float64 `json:"spread"`
	Opp      bool    `json:"opp"`
	OppBingo float64 `json:"oppBingo"`
	OppScore float64 `json:"oppScore"`
}

// NetValues are the value net's verdicts on moves of the player on turn
// after turns of the line shown (in the engine's notation), and the net's
// name. The opponent's turns since their last bingo are the record's (all
// of them where it doesn't go back to one).
func (s *GameService) NetValues(turns int, sius []string) ([]NetValue, string, error) {
	g, sess, err := s.at(turns)
	if err != nil {
		return nil, "", err
	}
	if len(sius) == 0 {
		return nil, "", nil
	}
	if sess.RecordedRack(turns, g.PlayerOnTurn()) == "" {
		return nil, "", errors.New("the record doesn't say what the player on turn holds: set their rack")
	}
	if g.Playing() != pb.PlayState_PLAYING {
		return nil, "", errors.New("the game is over here")
	}
	if s.simming() || s.reading() || s.solving() || s.pegging() {
		return nil, "", errors.New("the engine is busy: stop its search first")
	}
	name, opts, err := s.netFor(g)
	if err != nil {
		return nil, "", err
	}
	s.usedEngine()
	e, err := s.engine.get()
	if err != nil {
		return nil, "", err
	}
	for _, o := range append(opts, [2]string{"Model", name}) {
		if _, err := e.Command("setoption name " + o[0] + " value " + o[1]); err != nil {
			return nil, "", err
		}
	}
	if _, err := e.SetPosition(g.ToCGP(true)); err != nil {
		return nil, "", err
	}
	oppBingo, _ := g.MLTurnsSinceOppBingo()
	lines, err := e.Command(fmt.Sprintf("mleval oppbingo %d %s", oppBingo, strings.Join(sius, " ")))
	if err != nil {
		return nil, "", fmt.Errorf("the value net %s: %w", name, err)
	}
	out, err := siuengine.ParseMLEval(lines, len(sius))
	if err != nil {
		return nil, "", err
	}
	spread := float64(g.SpreadFor(g.PlayerOnTurn()))
	vals := make([]NetValue, len(sius))
	for i, siu := range sius {
		m, err := siuengine.MoveFromSIU(g, siu)
		if err != nil {
			return nil, "", err
		}
		x := math.Max(-0.999999, math.Min(0.999999, float64(out.Spread[i])))
		v := NetValue{
			Siu:    siu,
			Win:    50 * (1 + float64(out.Value[i])),
			Spread: spread + float64(m.Score()) + float64(game.MLSpreadScale)*math.Atanh(x),
		}
		if i < len(out.BingoProb) && i < len(out.OppScore) {
			v.Opp, v.OppBingo, v.OppScore = true, 100*float64(out.BingoProb[i]), float64(out.OppScore[i])
		}
		vals[i] = v
	}
	return vals, name, nil
}
