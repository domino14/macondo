package shell

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	aibot "github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/automatic"
	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gamesource"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/puzzles"
)

// pgRun carries one puzzlegen invocation's settings and running totals, so the
// four game sources can share the same collect/emit path.
type pgRun struct {
	sc      *ShellController
	req     *pb.PuzzleGenerationRequest
	filter  predicate
	eqLoss  int
	lexicon string // -lexicon override; "" means take it from the game
	show    pgShow
	out     *os.File
	gcgDir  string
	max     int // 0 = unlimited
	seed    string

	totalAll     int
	totalMatched int
	tagCounts    map[string]int
	gcgWritten   map[string]bool
}

// full reports whether -max has been reached, at which point every remaining
// game and puzzle is skipped.
func (r *pgRun) full() bool {
	return r.max > 0 && r.totalMatched >= r.max
}

// collect runs one game's puzzles through the filter, printing and writing the
// ones that match. The game must still hold the history the puzzles came from;
// emit seeks it around, so nothing may generate from it afterwards.
func (r *pgRun) collect(g *game.Game, pzls []*pb.PuzzleCreationResponse) (all, matched int) {
	for _, pz := range pzls {
		if r.full() {
			break
		}
		// Count only what we actually looked at, so that a run cut short by
		// -max reports "3/9" rather than "3/40" for a game it barely entered.
		all++
		r.totalAll++
		if r.filter != nil && !r.filter(pz) {
			continue
		}
		matched++
		r.totalMatched++
		for _, t := range pz.GetTags() {
			r.tagCounts[t.String()]++
		}
		if err := r.emit(g, pz); err != nil {
			r.sc.showMessage(fmt.Sprintf("  emit error: %v", err))
		}
	}
	return all, matched
}

// emit renders one matched puzzle to the terminal, the -out file, and -gcgdir.
func (r *pgRun) emit(g *game.Game, pz *pb.PuzzleCreationResponse) error {
	pos, err := pgSeekTo(g, pz.GetTurnNumber())
	if err != nil {
		return err
	}
	if r.show.any() {
		r.sc.showMessage(strings.TrimRight(pgFormatFull(pz, pos, r.show), "\n"))
	}
	if r.out != nil {
		rec, err := pgBuildRecord(g, pz, pos, r.seed)
		if err != nil {
			return err
		}
		line, err := json.Marshal(rec)
		if err != nil {
			return err
		}
		if _, err := r.out.Write(append(line, '\n')); err != nil {
			return err
		}
	}
	if r.gcgDir != "" && !r.gcgWritten[pz.GetGameId()] {
		path, err := pgWriteGCG(r.gcgDir, g)
		if err != nil {
			return err
		}
		r.gcgWritten[pz.GetGameId()] = true
		r.sc.showMessage("  wrote " + path)
	}
	return nil
}

// puzzlegen generates puzzles from game sources and prints matching ones.
// See "help puzzlegen" for full documentation and filter language reference.
func (sc *ShellController) puzzlegen(cmd *shellcmd) (*Response, error) {
	if len(cmd.args) == 0 {
		return nil, fmt.Errorf("usage: puzzlegen <woogles|gcg|xt|selfplay> [args...] [options]")
	}

	source := strings.ToLower(cmd.args[0])
	sourceArgs := cmd.args[1:]

	filterExpr := cmd.options.String("filter")
	lexiconOverride := cmd.options.String("lexicon")

	equityMargin := 10.0
	if s := cmd.options.String("equity-margin"); s != "" {
		f, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid -equity-margin %q: %w", s, err)
		}
		equityMargin = f
	}
	scoreMargin := 10.0
	if s := cmd.options.String("score-margin"); s != "" {
		f, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid -score-margin %q: %w", s, err)
		}
		scoreMargin = f
	}
	numGames, err := cmd.options.IntDefault("numgames", 1)
	if err != nil {
		return nil, err
	}
	maxPuzzles, err := cmd.options.IntDefault("max", 0)
	if err != nil {
		return nil, err
	}
	show, err := parseShow(cmd.options.String("show"))
	if err != nil {
		return nil, err
	}

	// The bot only matters for selfplay, but parse it up front so a typo is
	// reported before a long run starts.
	botCode := pb.BotRequest_HASTY_BOT
	if s := cmd.options.String("bot"); s != "" {
		code, exists := pb.BotRequest_BotCode_value[strings.ToUpper(s)]
		if !exists {
			return nil, fmt.Errorf("unknown bot code %q", s)
		}
		botCode = pb.BotRequest_BotCode(code)
	}

	// A common-word bot loses equity to a full-lexicon evaluator on nearly
	// every turn -- that is what it is for -- so the equity-loss guard, which
	// exists to throw out sloppy human games, would discard every game it
	// played. Default it off for those bots; an explicit -eqloss-limit wins.
	defaultEqLoss := 1000
	if source == "selfplay" && aibot.IsCommonWordBot(botCode) {
		defaultEqLoss = math.MaxInt32
	}
	eqLossLimit, err := cmd.options.IntDefault("eqloss-limit", defaultEqLoss)
	if err != nil {
		return nil, err
	}

	var filter predicate
	if filterExpr != "" {
		filter, err = compileFilter(filterExpr)
		if err != nil {
			return nil, fmt.Errorf("invalid -filter: %w", err)
		}
	}

	req := &pb.PuzzleGenerationRequest{
		EquityMargin: equityMargin,
		ScoreMargin:  scoreMargin,
		Buckets:      []*pb.PuzzleBucket{{Includes: []pb.PuzzleTag{}, Excludes: []pb.PuzzleTag{}}},
	}
	if err := puzzles.InitializePuzzleGenerationRequest(req); err != nil {
		return nil, err
	}

	run := &pgRun{
		sc:         sc,
		req:        req,
		filter:     filter,
		eqLoss:     eqLossLimit,
		lexicon:    lexiconOverride,
		show:       show,
		gcgDir:     cmd.options.String("gcgdir"),
		max:        maxPuzzles,
		seed:       cmd.options.String("seed"),
		tagCounts:  map[string]int{},
		gcgWritten: map[string]bool{},
	}

	if outPath := cmd.options.String("out"); outPath != "" {
		f, err := os.OpenFile(outPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
		if err != nil {
			return nil, fmt.Errorf("could not open -out %q: %w", outPath, err)
		}
		defer f.Close()
		run.out = f
	}
	if run.gcgDir != "" {
		if err := os.MkdirAll(run.gcgDir, 0755); err != nil {
			return nil, fmt.Errorf("could not create -gcgdir %q: %w", run.gcgDir, err)
		}
	}

	switch source {
	case "woogles", "gcg", "xt":
		if len(sourceArgs) == 0 {
			return nil, fmt.Errorf("puzzlegen %s requires at least one %s", source,
				map[string]string{"woogles": "game ID", "gcg": "file path", "xt": "cross-tables game ID"}[source])
		}
		for _, arg := range sourceArgs {
			if run.full() {
				break
			}
			var gh *pb.GameHistory
			var err error
			switch source {
			case "woogles":
				sc.showMessage(fmt.Sprintf("Fetching %s...", arg))
				gh, err = gamesource.Woogles(sc.config, arg)
			case "gcg":
				gh, err = gcgio.ParseGCG(sc.config, gamesource.ExpandHome(arg))
			case "xt":
				sc.showMessage(fmt.Sprintf("Fetching cross-tables game %s...", arg))
				gh, err = gamesource.CrossTables(sc.config, arg)
			}
			if err != nil {
				sc.showMessage(fmt.Sprintf("  [%s] error: %v", arg, err))
				continue
			}
			all, matched := run.processPuzzleHistory(gh)
			sc.showMessage(fmt.Sprintf("  [%s] %d/%d puzzles matched", arg, matched, all))
		}

	case "selfplay":
		lexicon := lexiconOverride
		if lexicon == "" {
			lexicon = sc.config.GetString(config.ConfigDefaultLexicon)
		}
		// Temporarily set the lexicon on config so NewGameRunner picks it up.
		origLexicon := sc.config.GetString(config.ConfigDefaultLexicon)
		if lexiconOverride != "" {
			sc.config.Set(config.ConfigDefaultLexicon, lexicon)
			defer sc.config.Set(config.ConfigDefaultLexicon, origLexicon)
		}
		players := []automatic.AutomaticRunnerPlayer{{BotCode: botCode}, {BotCode: botCode}}

		var baseSeed [32]byte
		if run.seed != "" {
			baseSeed, err = pgParseSeed(run.seed)
			if err != nil {
				return nil, err
			}
		}

		// The engine plays the bots; Macondo keeps the games' records.
		r := automatic.NewGameRunner(nil, sc.config)
		defer r.Close()
		for i := 0; i < numGames && !run.full(); i++ {
			sc.showMessage(fmt.Sprintf("Self-play game %d/%d...", i+1, numGames))
			var seed [32]byte
			if run.seed != "" {
				seed = pgDeriveSeed(baseSeed, i)
			}
			if err := r.CompVsCompStaticBots(true, players, i, seed); err != nil {
				sc.showMessage(fmt.Sprintf("  [game %d] error: %v", i+1, err))
				continue
			}
			g := r.Game()
			pzls, err := puzzles.CreatePuzzlesFromGame(sc.config, run.eqLoss, g, req, sc.engineMoveLister)
			if err != nil {
				sc.showMessage(fmt.Sprintf("  [game %d] puzzle error: %v", i+1, err))
				continue
			}
			all, matched := run.collect(g, pzls)
			sc.showMessage(fmt.Sprintf("  [game %d] %d/%d puzzles matched", i+1, matched, all))
		}

	default:
		return nil, fmt.Errorf("unknown source %q; use woogles, gcg, xt, or selfplay", source)
	}

	sc.showMessage(fmt.Sprintf("\n━━━ SUMMARY: %d matched / %d total ━━━",
		run.totalMatched, run.totalAll))
	if len(run.tagCounts) > 0 {
		sc.showMessage("Tag distribution (matched puzzles):")
		type kv struct {
			k string
			v int
		}
		sorted := make([]kv, 0, len(run.tagCounts))
		for k, v := range run.tagCounts {
			sorted = append(sorted, kv{k, v})
		}
		sort.Slice(sorted, func(i, j int) bool { return sorted[i].k < sorted[j].k })
		for _, pair := range sorted {
			sc.showMessage(fmt.Sprintf("  %-42s %d", pair.k, pair.v))
		}
	}
	return nil, nil
}

// processPuzzleHistory converts one GameHistory into puzzles and streams matches.
func (r *pgRun) processPuzzleHistory(gh *pb.GameHistory) (all, matched int) {
	sc := r.sc
	lexicon := gh.GetLexicon()
	if r.lexicon != "" {
		lexicon = r.lexicon
	}
	if lexicon == "" {
		lexicon = sc.config.GetString(config.ConfigDefaultLexicon)
	}
	letterDist := strings.ToLower(sc.config.GetString(config.ConfigDefaultLetterDistribution))
	if letterDist == "" {
		letterDist = "english"
	}

	// VOID triggers lexicon word-checking during replay; override so phonies don't block puzzle gen.
	if gh.GetChallengeRule() == pb.ChallengeRule_VOID {
		gh.ChallengeRule = pb.ChallengeRule_DOUBLE
	}

	rules, err := game.NewBasicGameRules(sc.config, lexicon, board.CrosswordGameLayout, letterDist, game.VarClassic)
	if err != nil {
		sc.showMessage(fmt.Sprintf("  rules error: %v", err))
		return
	}
	g, err := game.NewFromHistory(gh, rules, 0)
	if err != nil {
		sc.showMessage(fmt.Sprintf("  history error: %v", err))
		return
	}
	pzls, err := puzzles.CreatePuzzlesFromGame(sc.config, r.eqLoss, g, r.req, sc.engineMoveLister)
	if err != nil {
		sc.showMessage(fmt.Sprintf("  puzzle error: %v", err))
		return
	}
	return r.collect(g, pzls)
}

// pgFormatPuzzle formats a single puzzle response for display.
func pgFormatPuzzle(pz *pb.PuzzleCreationResponse) string {
	s := pz.GetStats()
	ans := pz.GetAnswer()
	line := fmt.Sprintf("  turn%3d  %-5s %-18s  score=%3d  eq_adv=%+6.2f  score_adv=%+4d",
		pz.GetTurnNumber(),
		ans.GetPosition(),
		ans.GetPlayedTiles(),
		s.GetScore(),
		s.GetEquityAdvantage(),
		s.GetScoreAdvantage(),
	)
	line += fmt.Sprintf("  words=%d  maxCross=%d", s.GetWordsFormed(), s.GetMaxCrossWordLength())
	if s.GetBonusSquaresCovered() > 0 {
		line += fmt.Sprintf("  bonus=%s", pgBonusSummary(s))
	}
	if s.GetLongestHookedWordLength() > 0 {
		line += fmt.Sprintf("  hook=%d", s.GetLongestHookedWordLength())
	}
	if s.GetLongestExtendedWordLength() > 0 {
		line += fmt.Sprintf("  ext=%d", s.GetLongestExtendedWordLength())
	}
	if s.GetMaxPlayedThroughTileScore() > 0 {
		line += fmt.Sprintf("  thruScore=%d", s.GetMaxPlayedThroughTileScore())
	}
	if s.GetMaxFreshTileFaceValueOnLetterBonusWithCrossword() > 0 {
		line += fmt.Sprintf("  DLS/TLS×cross=%d", s.GetMaxFreshTileFaceValueOnLetterBonusWithCrossword())
	}
	line += fmt.Sprintf("  rack_max=%d", s.GetMaxRackTileScore())
	line += fmt.Sprintf("\n           tags: %s", strings.Join(pgTagNames(pz.GetTags()), " "))
	return line
}

func pgBonusSummary(s *pb.PuzzleStats) string {
	var parts []string
	if s.GetTwsCovered() > 0 {
		parts = append(parts, fmt.Sprintf("TWS×%d", s.GetTwsCovered()))
	}
	if s.GetDwsCovered() > 0 {
		parts = append(parts, fmt.Sprintf("DWS×%d", s.GetDwsCovered()))
	}
	if s.GetTlsCovered() > 0 {
		parts = append(parts, fmt.Sprintf("TLS×%d", s.GetTlsCovered()))
	}
	if s.GetDlsCovered() > 0 {
		parts = append(parts, fmt.Sprintf("DLS×%d", s.GetDlsCovered()))
	}
	if len(parts) == 0 {
		return "none"
	}
	return strings.Join(parts, " ")
}

func pgTagNames(tags []pb.PuzzleTag) []string {
	out := make([]string, len(tags))
	for i, t := range tags {
		out[i] = t.String()
	}
	return out
}

// ─── filter expression compiler ──────────────────────────────────────────────

// predicate is a compiled filter expression.
type predicate func(*pb.PuzzleCreationResponse) bool

type pgTokKind int

const (
	pgTokIdent  pgTokKind = iota // field name or value
	pgTokOp                      // >=, <=, !=, =, >, <
	pgTokAnd                     // AND / and
	pgTokOr                      // OR  / or
	pgTokNot                     // NOT / not
	pgTokLParen                  // (
	pgTokRParen                  // )
	pgTokEOF
)

type pgTok struct {
	kind pgTokKind
	val  string
}

func pgTokenize(s string) ([]pgTok, error) {
	var toks []pgTok
	for i := 0; i < len(s); {
		c := s[i]
		if c == ' ' || c == '\t' {
			i++
			continue
		}
		switch {
		case c == '(':
			toks = append(toks, pgTok{pgTokLParen, "("})
			i++
		case c == ')':
			toks = append(toks, pgTok{pgTokRParen, ")"})
			i++
		case i+1 < len(s) && (c == '>' || c == '<' || c == '!') && s[i+1] == '=':
			toks = append(toks, pgTok{pgTokOp, s[i : i+2]})
			i += 2
		case c == '>' || c == '<' || c == '=' || c == '!':
			if c == '!' {
				return nil, fmt.Errorf("bare '!' at position %d; did you mean '!='?", i)
			}
			toks = append(toks, pgTok{pgTokOp, string(c)})
			i++
		case pgIsWordChar(c):
			j := i
			for j < len(s) && pgIsWordChar(s[j]) {
				j++
			}
			word := s[i:j]
			switch strings.ToLower(word) {
			case "and":
				toks = append(toks, pgTok{pgTokAnd, word})
			case "or":
				toks = append(toks, pgTok{pgTokOr, word})
			case "not":
				toks = append(toks, pgTok{pgTokNot, word})
			default:
				toks = append(toks, pgTok{pgTokIdent, word})
			}
			i = j
		default:
			return nil, fmt.Errorf("unexpected character %q at position %d in filter", c, i)
		}
	}
	toks = append(toks, pgTok{pgTokEOF, ""})
	return toks, nil
}

func pgIsWordChar(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		(c >= '0' && c <= '9') || c == '_' || c == '.'
}

// compileFilter parses expr and returns a predicate, or nil for an empty expression.
func compileFilter(expr string) (predicate, error) {
	if strings.TrimSpace(expr) == "" {
		return nil, nil
	}
	toks, err := pgTokenize(expr)
	if err != nil {
		return nil, err
	}
	p, pos, err := pgParseExpr(toks, 0)
	if err != nil {
		return nil, err
	}
	if toks[pos].kind != pgTokEOF {
		return nil, fmt.Errorf("unexpected token %q in filter", toks[pos].val)
	}
	return p, nil
}

// expr := term ( 'or' term )*
func pgParseExpr(toks []pgTok, pos int) (predicate, int, error) {
	left, pos, err := pgParseTerm(toks, pos)
	if err != nil {
		return nil, pos, err
	}
	for pos < len(toks) && toks[pos].kind == pgTokOr {
		pos++
		right, newPos, err := pgParseTerm(toks, pos)
		if err != nil {
			return nil, newPos, err
		}
		pos = newPos
		l, r := left, right
		left = func(pz *pb.PuzzleCreationResponse) bool { return l(pz) || r(pz) }
	}
	return left, pos, nil
}

// term := factor ( 'and' factor )*
func pgParseTerm(toks []pgTok, pos int) (predicate, int, error) {
	left, pos, err := pgParseFactor(toks, pos)
	if err != nil {
		return nil, pos, err
	}
	for pos < len(toks) && toks[pos].kind == pgTokAnd {
		pos++
		right, newPos, err := pgParseFactor(toks, pos)
		if err != nil {
			return nil, newPos, err
		}
		pos = newPos
		l, r := left, right
		left = func(pz *pb.PuzzleCreationResponse) bool { return l(pz) && r(pz) }
	}
	return left, pos, nil
}

// factor := 'not' factor | '(' expr ')' | atom
func pgParseFactor(toks []pgTok, pos int) (predicate, int, error) {
	if pos >= len(toks) || toks[pos].kind == pgTokEOF {
		return nil, pos, fmt.Errorf("unexpected end of filter expression")
	}
	switch toks[pos].kind {
	case pgTokNot:
		inner, newPos, err := pgParseFactor(toks, pos+1)
		if err != nil {
			return nil, newPos, err
		}
		return func(pz *pb.PuzzleCreationResponse) bool { return !inner(pz) }, newPos, nil
	case pgTokLParen:
		inner, newPos, err := pgParseExpr(toks, pos+1)
		if err != nil {
			return nil, newPos, err
		}
		if newPos >= len(toks) || toks[newPos].kind != pgTokRParen {
			return nil, newPos, fmt.Errorf("missing closing ')' in filter expression")
		}
		return inner, newPos + 1, nil
	case pgTokRParen:
		return nil, pos, fmt.Errorf("unexpected ')' in filter expression")
	default:
		return pgParseAtom(toks, pos)
	}
}

// atom := IDENT OP VALUE
func pgParseAtom(toks []pgTok, pos int) (predicate, int, error) {
	if toks[pos].kind != pgTokIdent {
		return nil, pos, fmt.Errorf("expected field name, got %q", toks[pos].val)
	}
	if pos+1 >= len(toks) || toks[pos+1].kind != pgTokOp {
		return nil, pos + 1, fmt.Errorf("expected operator after %q", toks[pos].val)
	}
	if pos+2 >= len(toks) || toks[pos+2].kind == pgTokEOF || toks[pos+2].kind != pgTokIdent {
		return nil, pos + 2, fmt.Errorf("expected value after %q %q", toks[pos].val, toks[pos+1].val)
	}

	field := strings.ToLower(toks[pos].val)
	op := toks[pos+1].val
	valueStr := toks[pos+2].val

	if field == "tag" {
		if op != "=" && op != "!=" {
			return nil, pos + 1, fmt.Errorf("operator %q not allowed for 'tag' (use = or !=)", op)
		}
		tagVal, ok := pgResolveTag(strings.ToUpper(valueStr))
		if !ok {
			return nil, pos + 2, fmt.Errorf("unknown tag %q (valid: BINGO, EQUITY, ONLY_BINGO, BLANK_BINGO, NON_BINGO, POWER_TILE, BINGO_NINE_OR_ABOVE, CEL_ONLY, POINTS)", valueStr)
		}
		if op == "=" {
			return func(pz *pb.PuzzleCreationResponse) bool {
				for _, t := range pz.GetTags() {
					if t == tagVal {
						return true
					}
				}
				return false
			}, pos + 3, nil
		}
		return func(pz *pb.PuzzleCreationResponse) bool {
			for _, t := range pz.GetTags() {
				if t == tagVal {
					return false
				}
			}
			return true
		}, pos + 3, nil
	}

	getter, ok := pgResolveStatField(field)
	if !ok {
		return nil, pos, fmt.Errorf("unknown field %q (valid stat fields: score, equity_advantage, score_advantage, words_formed, main_word_length, tiles_played, top_score_play_tiles_played, max_cross_word_length, min_cross_word_length, longest_hooked_word_length, longest_extended_word_length, tws_covered, dws_covered, tls_covered, dls_covered, bonus_squares_covered, max_played_through_tile_score, max_rack_tile_score, total_rack_tile_score, max_fresh_tile_face_value_on_tls, max_fresh_tile_face_value_on_dls, max_fresh_tile_face_value_on_letter_bonus_with_crossword)", toks[pos].val)
	}

	threshold, err := strconv.ParseFloat(valueStr, 64)
	if err != nil {
		return nil, pos + 2, fmt.Errorf("invalid numeric value %q for field %q", valueStr, field)
	}

	var cmp func(a, b float64) bool
	switch op {
	case ">=":
		cmp = func(a, b float64) bool { return a >= b }
	case "<=":
		cmp = func(a, b float64) bool { return a <= b }
	case ">":
		cmp = func(a, b float64) bool { return a > b }
	case "<":
		cmp = func(a, b float64) bool { return a < b }
	case "=":
		cmp = func(a, b float64) bool { return a == b }
	case "!=":
		cmp = func(a, b float64) bool { return a != b }
	default:
		return nil, pos + 1, fmt.Errorf("unknown operator %q", op)
	}

	th := threshold
	return func(pz *pb.PuzzleCreationResponse) bool {
		return cmp(getter(pz.GetStats()), th)
	}, pos + 3, nil
}

func pgResolveTag(name string) (pb.PuzzleTag, bool) {
	v, ok := pb.PuzzleTag_value[name]
	return pb.PuzzleTag(v), ok
}

func pgResolveStatField(name string) (func(*pb.PuzzleStats) float64, bool) {
	switch name {
	case "score":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetScore()) }, true
	case "words_formed":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetWordsFormed()) }, true
	case "main_word_length":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMainWordLength()) }, true
	case "tiles_played":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetTilesPlayed()) }, true
	case "equity_advantage":
		return func(s *pb.PuzzleStats) float64 { return s.GetEquityAdvantage() }, true
	case "score_advantage":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetScoreAdvantage()) }, true
	case "top_score_play_tiles_played":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetTopScorePlayTilesPlayed()) }, true
	case "tws_covered":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetTwsCovered()) }, true
	case "dws_covered":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetDwsCovered()) }, true
	case "dls_covered":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetDlsCovered()) }, true
	case "tls_covered":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetTlsCovered()) }, true
	case "bonus_squares_covered":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetBonusSquaresCovered()) }, true
	case "max_cross_word_length":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMaxCrossWordLength()) }, true
	case "min_cross_word_length":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMinCrossWordLength()) }, true
	case "longest_hooked_word_length":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetLongestHookedWordLength()) }, true
	case "longest_extended_word_length":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetLongestExtendedWordLength()) }, true
	case "max_played_through_tile_score":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMaxPlayedThroughTileScore()) }, true
	case "max_fresh_tile_face_value_on_letter_bonus_with_crossword":
		return func(s *pb.PuzzleStats) float64 {
			return float64(s.GetMaxFreshTileFaceValueOnLetterBonusWithCrossword())
		}, true
	case "max_rack_tile_score":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMaxRackTileScore()) }, true
	case "max_fresh_tile_face_value_on_tls":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMaxFreshTileFaceValueOnTls()) }, true
	case "max_fresh_tile_face_value_on_dls":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetMaxFreshTileFaceValueOnDls()) }, true
	case "total_rack_tile_score":
		return func(s *pb.PuzzleStats) float64 { return float64(s.GetTotalRackTileScore()) }, true
	}
	return nil, false
}
