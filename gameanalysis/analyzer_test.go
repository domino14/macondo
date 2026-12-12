package gameanalysis

import (
	"context"
	"strings"
	"testing"

	"github.com/domino14/macondo/config"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

func TestAnalyzerCreation(t *testing.T) {
	cfg := &config.Config{}
	analysisCfg := DefaultAnalysisConfig()

	analyzer := New(cfg, analysisCfg, "")
	if analyzer == nil {
		t.Fatal("expected non-nil analyzer")
	}

	if analyzer.cfg != cfg {
		t.Error("analyzer config not set correctly")
	}

	if analyzer.analysisCfg != analysisCfg {
		t.Error("analyzer analysis config not set correctly")
	}
}

func TestDefaultAnalysisConfig(t *testing.T) {
	cfg := DefaultAnalysisConfig()

	if cfg.SimPlaysEarlyMid != 100 {
		t.Errorf("expected SimPlaysEarlyMid=100, got %d", cfg.SimPlaysEarlyMid)
	}

	if cfg.SimPliesEarlyMid != 5 {
		t.Errorf("expected SimPliesEarlyMid=5, got %d", cfg.SimPliesEarlyMid)
	}

	if cfg.SimStopEarlyMid != 99 {
		t.Errorf("expected SimStopEarlyMid=99, got %d", cfg.SimStopEarlyMid)
	}

	if cfg.SimPlaysEarlyPreEndgame != 100 {
		t.Errorf("expected SimPlaysEarlyPreEndgame=100, got %d", cfg.SimPlaysEarlyPreEndgame)
	}

	if cfg.SimPliesEarlyPreEndgame != 10 {
		t.Errorf("expected SimPliesEarlyPreEndgame=10, got %d", cfg.SimPliesEarlyPreEndgame)
	}

	if cfg.PEGEarlyCutoff != true {
		t.Error("expected PEGEarlyCutoff=true")
	}

	if cfg.OnlyPlayer != -1 {
		t.Errorf("expected OnlyPlayer=-1, got %d", cfg.OnlyPlayer)
	}

	if cfg.UseExposedOppRacks != true {
		t.Error("expected UseExposedOppRacks=true")
	}
}

func TestPhaseString(t *testing.T) {
	tests := []struct {
		phase    GamePhase
		expected string
	}{
		{PhaseEarlyMid, "Early"},
		{PhaseEarlyPreEndgame, "EarlyPE"},
		{PhasePreEndgame, "PEG"},
		{PhaseEndgame, "Endgame"},
	}

	for _, tt := range tests {
		if got := tt.phase.String(); got != tt.expected {
			t.Errorf("phase %d: expected %q, got %q", tt.phase, tt.expected, got)
		}
	}
}

func TestDeterminePhase(t *testing.T) {
	cfg := &config.Config{}
	analyzer := New(cfg, DefaultAnalysisConfig(), "")

	tests := []struct {
		tilesInBag int
		expected   GamePhase
	}{
		{10, PhaseEarlyMid},
		{8, PhaseEarlyMid},
		{7, PhaseEarlyPreEndgame},
		{5, PhaseEarlyPreEndgame},
		{2, PhaseEarlyPreEndgame},
		{1, PhasePreEndgame},
		{0, PhaseEndgame},
	}

	for _, tt := range tests {
		got := analyzer.determinePhase(tt.tilesInBag)
		if got != tt.expected {
			t.Errorf("tilesInBag=%d: expected %s, got %s", tt.tilesInBag, tt.expected, got)
		}
	}

	// The pre-endgame solved with up to 2 tiles in the bag; never more
	// than AnalyzerPEGMaxBag.
	ac := DefaultAnalysisConfig()
	ac.PEGMaxBag = 2
	two := New(cfg, ac, "")
	for bag, want := range map[int]GamePhase{3: PhaseEarlyPreEndgame, 2: PhasePreEndgame, 1: PhasePreEndgame, 0: PhaseEndgame} {
		if got := two.determinePhase(bag); got != want {
			t.Errorf("PEGMaxBag 2, tilesInBag=%d: expected %s, got %s", bag, want, got)
		}
	}
	ac.PEGMaxBag = 7
	if got := New(cfg, ac, "").determinePhase(4); got != PhaseEarlyPreEndgame {
		t.Errorf("PEGMaxBag 7 (capped), tilesInBag=4: expected %s, got %s", PhaseEarlyPreEndgame, got)
	}
}

func TestTiebreakByEquity(t *testing.T) {
	tests := []struct {
		name                          string
		optimalWinProb, playedWinProb float64
		expected                      bool
	}{
		{"ordinary position", 0.62, 0.55, false},
		// The whole field is hopeless: the optimal play is the maximum, so
		// nothing else can be above it either.
		{"optimal hopeless", 0.001, 0.0, true},
		{"both locked up", 0.9999, 0.999, true},
		// Reported in #503: the best play is a lock but the played move still
		// loses 15.8% of the time, which is a real win% difference.
		{"only optimal locked up", 0.9999, 0.842, false},
		{"just inside threshold", 0.9999, 0.9949, false},
	}

	for _, tt := range tests {
		got := tiebreakByEquity(tt.optimalWinProb, tt.playedWinProb)
		if got != tt.expected {
			t.Errorf("%s: tiebreakByEquity(%v, %v) = %v, expected %v",
				tt.name, tt.optimalWinProb, tt.playedWinProb, got, tt.expected)
		}
	}
}

// TestCategorizeMistake_SaturatedTopPlay covers the position from #503: B1 COD
// sims at 100% with +3.1 equity, the played B2 ODIC at 84.2% with -11.4. The
// equity tiebreak must stay off, so the 15.8% win probability loss grades as
// Large rather than the 14.5-point equity gap grading as Medium.
func TestCategorizeMistake_SaturatedTopPlay(t *testing.T) {
	const optimalWinProb, playedWinProb = 0.9999, 0.842
	const optimalEquity, playedEquity = 3.1, -11.4

	analysis := &TurnAnalysis{
		Phase:          PhaseEarlyPreEndgame,
		OptimalWinProb: optimalWinProb,
		PlayedWinProb:  playedWinProb,
		WinProbLoss:    optimalWinProb - playedWinProb,
		WasOptimal:     false,
	}

	// Mirrors what analyzeWithSim does once the sim finishes.
	if tiebreakByEquity(analysis.OptimalWinProb, analysis.PlayedWinProb) {
		if equityDiff := optimalEquity - playedEquity; equityDiff > 0.5 {
			analysis.SpreadLoss = int16(equityDiff + 0.5)
		}
	}

	if analysis.SpreadLoss != 0 {
		t.Errorf("expected no equity tiebreak, got SpreadLoss=%d", analysis.SpreadLoss)
	}
	if got := categorizeMistake(analysis); got != "Large" {
		t.Errorf("expected Large, got %q", got)
	}
}

// TestFinalizeGrade covers #454: a play that ties the engine's move costs
// nothing and is optimal, even though it is a different move.
func TestFinalizeGrade(t *testing.T) {
	tests := []struct {
		name             string
		analysis         TurnAnalysis
		expectedOptimal  bool
		expectedCategory string
	}{
		{
			name:            "played the engine's move",
			analysis:        TurnAnalysis{Phase: PhaseEarlyMid, WasOptimal: true},
			expectedOptimal: true,
		},
		{
			// Several endgame moves can share the best final spread; the solver
			// proved they are worth the same, so a different move is still optimal.
			name:            "endgame ties the best final spread",
			analysis:        TurnAnalysis{Phase: PhaseEndgame, SpreadLoss: 0},
			expectedOptimal: true,
		},
		{
			name: "endgame gives up spread",
			analysis: TurnAnalysis{Phase: PhaseEndgame, SpreadLoss: 3,
				OptimalFinalSpread: 20, CurrentSpread: 50}, // still winning, so not blown
			expectedOptimal:  false,
			expectedCategory: "Small",
		},
		{
			// Below the noise threshold the sim cannot tell the plays apart.
			name:            "sim loss within noise",
			analysis:        TurnAnalysis{Phase: PhaseEarlyPreEndgame, WinProbLoss: 0.001},
			expectedOptimal: true,
		},
		{
			name:             "sim loss above noise",
			analysis:         TurnAnalysis{Phase: PhaseEarlyPreEndgame, WinProbLoss: 0.004},
			expectedOptimal:  false,
			expectedCategory: "Small",
		},
		{
			// Tied on win%, but the equity tiebreak separates them.
			name:             "tied win% but loses spread",
			analysis:         TurnAnalysis{Phase: PhasePreEndgame, WinProbLoss: 0, SpreadLoss: 9},
			expectedOptimal:  false,
			expectedCategory: "Medium",
		},
	}

	for _, tt := range tests {
		analysis := tt.analysis
		finalizeGrade(&analysis)

		if analysis.WasOptimal != tt.expectedOptimal {
			t.Errorf("%s: WasOptimal = %v, expected %v", tt.name, analysis.WasOptimal, tt.expectedOptimal)
		}
		if analysis.MistakeCategory != tt.expectedCategory {
			t.Errorf("%s: MistakeCategory = %q, expected %q",
				tt.name, analysis.MistakeCategory, tt.expectedCategory)
		}
		// Every turn is either optimal or carries a category, never both or neither.
		if analysis.WasOptimal == (analysis.MistakeCategory != "") {
			t.Errorf("%s: optimal=%v and category=%q disagree",
				tt.name, analysis.WasOptimal, analysis.MistakeCategory)
		}
	}
}

func TestAnalyzeGame_NilHistory(t *testing.T) {
	cfg := &config.Config{}
	analyzer := New(cfg, DefaultAnalysisConfig(), "")

	ctx := context.Background()
	_, err := analyzer.AnalyzeGame(ctx, nil)
	if err == nil {
		t.Error("expected error for nil history")
	}
}

func TestPlayerIndexByName(t *testing.T) {
	// A GCG player line is `#player1 <nickname> <full name>`, so the nickname
	// never contains a space and a two-word filter can only be a full name.
	players := []*pb.PlayerInfo{
		{Nickname: "esmith", RealName: "Eric Smith"},
		{Nickname: "sammy", RealName: "Sammy Okosagah"},
	}

	tests := []struct {
		name string
		want int
	}{
		{"esmith", 0},
		{"Eric Smith", 0},
		{"eric smith", 0},
		{"  Eric Smith  ", 0},
		{"SAMMY", 1},
		{"Sammy Okosagah", 1},
		{"Eric", -1},
		{"Smith", -1},
		{"", -1},
	}

	for _, tt := range tests {
		if got := playerIndexByName(players, tt.name); got != tt.want {
			t.Errorf("playerIndexByName(%q) = %d, want %d", tt.name, got, tt.want)
		}
	}
}

// A -player filter that matches nobody must fail loudly. Analyzing zero turns
// and calling it a success is indistinguishable from a game with no mistakes.
func TestAnalyzeGame_UnknownPlayerName(t *testing.T) {
	analysisCfg := DefaultAnalysisConfig()
	analysisCfg.OnlyPlayerByName = "Nobody Here"
	analyzer := New(&config.Config{}, analysisCfg, "")

	_, err := analyzer.AnalyzeGame(context.Background(), &pb.GameHistory{
		Players: []*pb.PlayerInfo{
			{Nickname: "esmith", RealName: "Eric Smith"},
			{Nickname: "sammy", RealName: "Sammy Okosagah"},
		},
	})
	if err == nil {
		t.Fatal("expected an error for a player name that matches neither player")
	}
	if !strings.Contains(err.Error(), "Eric Smith") {
		t.Errorf("error should name the players actually in the game, got: %v", err)
	}
}

func TestGameAnalysisResult_Covers(t *testing.T) {
	players := []*pb.PlayerInfo{
		{Nickname: "esmith", RealName: "Eric Smith"},
		{Nickname: "sammy", RealName: "Sammy Okosagah"},
	}
	result := func(turns0, turns1 int) *GameAnalysisResult {
		return &GameAnalysisResult{PlayerSummaries: [2]*PlayerSummary{
			{PlayerName: "esmith", TurnsPlayed: turns0},
			{PlayerName: "sammy", TurnsPlayed: turns1},
		}}
	}
	full, firstOnly := result(12, 11), result(12, 0)

	tests := []struct {
		name     string
		result   *GameAnalysisResult
		cfg      *AnalysisConfig
		players  []*pb.PlayerInfo
		expected Coverage
	}{
		{"both players, full analysis", full, &AnalysisConfig{OnlyPlayer: -1}, nil, CoverageComplete},
		{"both players, one-sided analysis", firstOnly, &AnalysisConfig{OnlyPlayer: -1}, nil, CoveragePartial},
		{"player 0, one-sided analysis", firstOnly, &AnalysisConfig{OnlyPlayer: 0}, nil, CoverageComplete},
		{"player 1, one-sided analysis", firstOnly, &AnalysisConfig{OnlyPlayer: 1}, nil, CoveragePartial},
		{"nickname resolvable from summaries", firstOnly,
			&AnalysisConfig{OnlyPlayer: -1, OnlyPlayerByName: "esmith"}, nil, CoverageComplete},
		{"other nickname, not analyzed", firstOnly,
			&AnalysisConfig{OnlyPlayer: -1, OnlyPlayerByName: "sammy"}, nil, CoveragePartial},
		// Summaries hold nicknames, so a full name needs the player list.
		{"full name without players", firstOnly,
			&AnalysisConfig{OnlyPlayer: -1, OnlyPlayerByName: "Eric Smith"}, nil, CoverageUnknown},
		{"full name with players", firstOnly,
			&AnalysisConfig{OnlyPlayer: -1, OnlyPlayerByName: "Eric Smith"}, players, CoverageComplete},
		{"full name with players, not analyzed", firstOnly,
			&AnalysisConfig{OnlyPlayer: -1, OnlyPlayerByName: "Sammy Okosagah"}, players, CoveragePartial},
		{"name belonging to neither player", full,
			&AnalysisConfig{OnlyPlayer: -1, OnlyPlayerByName: "Nobody"}, players, CoveragePartial},
	}

	for _, tt := range tests {
		if got := tt.result.Covers(tt.cfg, tt.players); got != tt.expected {
			t.Errorf("%s: Covers = %v, expected %v", tt.name, got, tt.expected)
		}
	}
}

func TestAnalyzeGame_EmptyHistory(t *testing.T) {
	t.Skip("Skipping test that requires full config setup")

	// This test would require proper config initialization with data paths, etc.
	// In a real test environment, we would set up a proper test config with:
	// - Lexicon data files
	// - Letter distributions
	// - Board layouts
	// For now, we skip this integration test and rely on manual testing.
}

func TestIsAnalyzableEvent(t *testing.T) {
	cfg := &config.Config{}
	analyzer := New(cfg, DefaultAnalysisConfig(), "")

	tests := []struct {
		eventType pb.GameEvent_Type
		rack      string
		expected  bool
	}{
		{pb.GameEvent_TILE_PLACEMENT_MOVE, "AEINRST", true},
		{pb.GameEvent_EXCHANGE, "AEINRST", true},
		{pb.GameEvent_PASS, "AEINRST", true},
		// A challenge that cost the turn, graded as a pass.
		{pb.GameEvent_UNSUCCESSFUL_CHALLENGE_TURN_LOSS, "AEINRST", true},
		{pb.GameEvent_CHALLENGE, "AEINRST", false},
		{pb.GameEvent_END_RACK_PTS, "AEINRST", false},
		{pb.GameEvent_PHONY_TILES_RETURNED, "AEINRST", false},
		// Recorded without a rack.
		{pb.GameEvent_TILE_PLACEMENT_MOVE, "", false},
		{pb.GameEvent_EXCHANGE, "", false},
		{pb.GameEvent_PASS, "", false},
	}

	for _, tt := range tests {
		evt := &pb.GameEvent{Type: tt.eventType, Rack: tt.rack}
		got := analyzer.isAnalyzableEvent(evt)
		if got != tt.expected {
			t.Errorf("event type %v, rack %q: expected %v, got %v", tt.eventType, tt.rack, tt.expected, got)
		}
	}
}

func TestCalculatePlayerSummaries(t *testing.T) {
	// Create a simple test case with summaries already populated
	// (as they would be after the main analysis loop)
	result := &GameAnalysisResult{
		Turns: []*TurnAnalysis{
			{
				PlayerIndex:     0,
				Phase:           PhaseEarlyMid,
				WasOptimal:      true,
				WinProbLoss:     0.0,
				OptimalWinProb:  0.5,
				PlayedWinProb:   0.5,
				MistakeCategory: "",
			},
			{
				PlayerIndex:     0,
				Phase:           PhaseEarlyMid,
				WasOptimal:      false,
				WinProbLoss:     0.1,
				OptimalWinProb:  0.6,
				PlayedWinProb:   0.5,
				MistakeCategory: "Large",
			},
			{
				PlayerIndex:     1,
				Phase:           PhaseEndgame,
				WasOptimal:      true,
				SpreadLoss:      0,
				MistakeCategory: "",
			},
		},
		PlayerSummaries: [2]*PlayerSummary{
			{PlayerName: "Player 1", TurnsPlayed: 2, OptimalMoves: 1},
			{PlayerName: "Player 2", TurnsPlayed: 1, OptimalMoves: 1},
		},
	}

	cfg := &config.Config{}
	analyzer := New(cfg, DefaultAnalysisConfig(), "")
	analyzer.calculatePlayerSummaries(result)

	// Check that mistake index was calculated correctly
	// Player 0: 1 optimal (0 pts) + 1 non-optimal with 10% loss = Large mistake (1.0 pts)
	expectedMistakeIndex := 1.0
	if result.PlayerSummaries[0].MistakeIndex != expectedMistakeIndex {
		t.Errorf("player 0: expected mistake index %.1f, got %.1f",
			expectedMistakeIndex, result.PlayerSummaries[0].MistakeIndex)
	}

	// Player 1: 1 optimal = 0 mistake points
	expectedMistakeIndex1 := 0.0
	if result.PlayerSummaries[1].MistakeIndex != expectedMistakeIndex1 {
		t.Errorf("player 1: expected mistake index %.1f, got %.1f",
			expectedMistakeIndex1, result.PlayerSummaries[1].MistakeIndex)
	}

	// Check average win prob loss for player 0
	// Player 0 has 2 turns with win prob losses of 0.0 and 0.1
	// Average = 0.05
	expectedAvgLoss := 0.05
	if result.PlayerSummaries[0].AvgWinProbLoss != expectedAvgLoss {
		t.Errorf("player 0: expected avg win prob loss %.2f, got %.2f",
			expectedAvgLoss, result.PlayerSummaries[0].AvgWinProbLoss)
	}
}

// The defaults give every depth and time; a config that leaves one out
// (zero) is refused, not taken as a default.
func TestConfigCheck(t *testing.T) {
	if err := DefaultAnalysisConfig().check(); err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string]func(*AnalysisConfig){
		"no PEG plies":     func(c *AnalysisConfig) { c.PEGPlies = 0 },
		"no endgame plies": func(c *AnalysisConfig) { c.EndgamePlies = 0 },
		"no PEG time":      func(c *AnalysisConfig) { c.PEGTime = 0 },
		"no endgame time":  func(c *AnalysisConfig) { c.EndgameTime = 0 },
		"no PEG bag":       func(c *AnalysisConfig) { c.PEGMaxBag = 0 },
		"too full a bag":   func(c *AnalysisConfig) { c.PEGMaxBag = AnalyzerPEGMaxBag + 1 },
		"no such model":    func(c *AnalysisConfig) { c.PEGModel = "hopeful" },
	} {
		c := DefaultAnalysisConfig()
		f(c)
		if c.check() == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
