package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/gameanalysis"
	"github.com/domino14/macondo/gamesource"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/session"
)

// The library: the games analyzed, kept in the analysis store (analysis.db
// in the data folder, the shell's), browsed and opened; batches of them;
// and each player's mistake index across their games. A batch analyzes
// games one after another (GCG files, folders of them, Woogles and
// cross-tables games, URLs), each kept in the store in the batch; the
// engine is the batch's meanwhile, and the app is told how it stands by
// "batch" events.

// LibraryPlayer is a player of a game in the library: their moves analyzed
// (0 if theirs weren't), the mistake index they made and the rating it
// suggests.
type LibraryPlayer struct {
	Name         string  `json:"name"`
	Turns        int     `json:"turns"`
	MistakeIndex float64 `json:"mistakeIndex"`
	Rating       float64 `json:"rating"`
}

// LibraryGame is a game in the library: the name it is kept under (a GCG's
// path, woog:<id>, xt:<id> or a URL, which load it), its lexicon and
// batch, when it was analyzed (ms), the turns analyzed, its players; Old
// if an earlier Macondo analyzed it, which reports less.
type LibraryGame struct {
	Name    string          `json:"name"`
	Lexicon string          `json:"lexicon"`
	Batch   string          `json:"batch"`
	When    int64           `json:"when"`
	Turns   int             `json:"turns"`
	Players []LibraryPlayer `json:"players"`
	Old     bool            `json:"old"`
}

// LibraryQuery is which of the library's games to list: of a batch ("" any),
// played by a player ("" anyone), whose name or players hold some text; a
// page of them, of a size.
type LibraryQuery struct {
	Batch  string `json:"batch"`
	Player string `json:"player"`
	Text   string `json:"text"`
	Page   int    `json:"page"`
	Size   int    `json:"size"`
}

// LibraryPage is a page of the library's games, the latest analyzed first:
// the page (from 0), the pages and the games the query found; and the
// library's batches and players, to choose from.
type LibraryPage struct {
	Games   []LibraryGame  `json:"games"`
	Page    int            `json:"page"`
	Pages   int            `json:"pages"`
	Total   int            `json:"total"`
	All     int            `json:"all"`
	Batches []LibraryBatch `json:"batches"`
	Players []PlayerCount  `json:"players"`
}

// LibraryBatch is a batch: its games, when the latest was analyzed, and
// its players by games played, each with their average mistake index and
// the rating it suggests.
type LibraryBatch struct {
	Name    string        `json:"name"`
	Games   int           `json:"games"`
	When    int64         `json:"when"`
	Players []BatchPlayer `json:"players"`
}

// BatchPlayer is a player over a batch's games (or the library's): the
// games of theirs analyzed, their average mistake index and the rating it
// suggests.
type BatchPlayer struct {
	Name         string  `json:"name"`
	Games        int     `json:"games"`
	MistakeIndex float64 `json:"mistakeIndex"`
	Rating       float64 `json:"rating"`
}

// PlayerCount is a player and the games of theirs analyzed.
type PlayerCount struct {
	Name  string `json:"name"`
	Games int    `json:"games"`
}

// PlayerHistory is a player's games analyzed, the first analyzed first,
// and over them their average mistake index and the rating it suggests.
type PlayerHistory struct {
	Name         string       `json:"name"`
	Games        []PlayerGame `json:"games"`
	MistakeIndex float64      `json:"mistakeIndex"`
	Rating       float64      `json:"rating"`
}

// PlayerGame is a game of a player's: its name in the library, the
// opponent, when it was analyzed (ms), the player's turns, mistake index
// and the rating it suggests, and its batch.
type PlayerGame struct {
	Name         string  `json:"name"`
	Opponent     string  `json:"opponent"`
	When         int64   `json:"when"`
	Turns        int     `json:"turns"`
	MistakeIndex float64 `json:"mistakeIndex"`
	Rating       float64 `json:"rating"`
	Batch        string  `json:"batch"`
}

// library is the store's games, the latest analyzed first.
func (s *GameService) library() ([]LibraryGame, error) {
	store, err := s.analysisStore()
	if err != nil {
		return nil, err
	}
	defer store.Close()
	sums, err := store.Summaries()
	if err != nil {
		return nil, err
	}
	games := make([]LibraryGame, 0, len(sums))
	for _, a := range sums {
		g := LibraryGame{Name: a.Name, Lexicon: a.Lexicon, Batch: a.BatchName, When: a.UpdatedAt.UnixMilli(),
			Turns: a.Turns, Old: a.AnalysisVersion < gameanalysis.CurrentAnalysisVersion, Players: []LibraryPlayer{}}
		for _, p := range a.Players {
			g.Players = append(g.Players, LibraryPlayer{Name: p.PlayerName, Turns: int(p.TurnsPlayed),
				MistakeIndex: p.MistakeIndex, Rating: p.EstimatedElo})
		}
		if len(g.Players) == 0 {
			// Only the row's "a vs b" names them.
			for _, n := range strings.SplitN(a.PlayerInfo, " vs ", 2) {
				g.Players = append(g.Players, LibraryPlayer{Name: n})
			}
		}
		games = append(games, g)
	}
	return games, nil
}

// samePlayer is whether two names are one player's: the store keeps the
// names the records give, whose case varies.
func samePlayer(a, b string) bool {
	return strings.EqualFold(strings.TrimSpace(a), strings.TrimSpace(b))
}

// Library lists the library's games a query asks for.
func (s *GameService) Library(q LibraryQuery) (*LibraryPage, error) {
	games, err := s.library()
	if err != nil {
		return nil, err
	}
	out := &LibraryPage{Games: []LibraryGame{}, All: len(games), Batches: batches(games), Players: players(games)}
	found := q.find(games)
	size := cmp.Or(max(q.Size, 0), 25)
	out.Total = len(found)
	out.Pages = max(1, (len(found)+size-1)/size)
	out.Page = min(max(q.Page, 0), out.Pages-1)
	from := out.Page * size
	out.Games = append(out.Games, found[from:min(from+size, len(found))]...)
	return out, nil
}

// find is the games the query asks for (its page aside), in their order.
func (q LibraryQuery) find(games []LibraryGame) []LibraryGame {
	text := strings.ToLower(strings.TrimSpace(q.Text))
	var found []LibraryGame
	for _, g := range games {
		if q.Batch != "" && g.Batch != q.Batch {
			continue
		}
		if q.Player != "" && !slices.ContainsFunc(g.Players, func(p LibraryPlayer) bool { return samePlayer(p.Name, q.Player) }) {
			continue
		}
		if text != "" {
			hay := strings.ToLower(g.Name + " " + g.Batch + " " + g.Lexicon)
			for _, p := range g.Players {
				hay += " " + strings.ToLower(p.Name)
			}
			if !strings.Contains(hay, text) {
				continue
			}
		}
		found = append(found, g)
	}
	return found
}

// batches are the library's batches, the latest first.
func batches(games []LibraryGame) []LibraryBatch {
	var out []LibraryBatch
	for _, g := range games {
		if g.Batch == "" {
			continue
		}
		i := slices.IndexFunc(out, func(b LibraryBatch) bool { return b.Name == g.Batch })
		if i < 0 {
			out = append(out, LibraryBatch{Name: g.Batch, When: g.When})
			i = len(out) - 1
		}
		out[i].Games++
	}
	for i := range out {
		var in []LibraryGame
		for _, g := range games {
			if g.Batch == out[i].Name {
				in = append(in, g)
			}
		}
		out[i].Players = averages(in)
	}
	return out
}

// averages are the players of games, by the games of theirs analyzed,
// with their average mistake index.
func averages(games []LibraryGame) []BatchPlayer {
	var out []BatchPlayer
	for _, g := range games {
		for _, p := range g.Players {
			if p.Turns == 0 {
				continue
			}
			i := slices.IndexFunc(out, func(b BatchPlayer) bool { return samePlayer(b.Name, p.Name) })
			if i < 0 {
				out = append(out, BatchPlayer{Name: p.Name})
				i = len(out) - 1
			}
			out[i].Games++
			out[i].MistakeIndex += p.MistakeIndex
		}
	}
	for i := range out {
		out[i].MistakeIndex /= float64(out[i].Games)
		out[i].Rating = gameanalysis.EstimateELO(out[i].MistakeIndex)
	}
	slices.SortStableFunc(out, func(a, b BatchPlayer) int { return b.Games - a.Games })
	return out
}

// players are the library's players whose moves were analyzed, by games.
func players(games []LibraryGame) []PlayerCount {
	var out []PlayerCount
	for _, p := range averages(games) {
		out = append(out, PlayerCount{Name: p.Name, Games: p.Games})
	}
	return out
}

// PlayerHistory is a player's games in the library.
func (s *GameService) PlayerHistory(name string) (*PlayerHistory, error) {
	games, err := s.library()
	if err != nil {
		return nil, err
	}
	out := &PlayerHistory{Name: name, Games: []PlayerGame{}}
	for _, g := range slices.Backward(games) {
		for i, p := range g.Players {
			if p.Turns == 0 || !samePlayer(p.Name, name) {
				continue
			}
			pg := PlayerGame{Name: g.Name, When: g.When, Turns: p.Turns, MistakeIndex: p.MistakeIndex,
				Rating: p.Rating, Batch: g.Batch}
			if len(g.Players) == 2 {
				pg.Opponent = g.Players[1-i].Name
			}
			out.Games = append(out.Games, pg)
			out.Name = p.Name
			out.MistakeIndex += p.MistakeIndex
			break
		}
	}
	if n := len(out.Games); n > 0 {
		out.MistakeIndex /= float64(n)
		out.Rating = gameanalysis.EstimateELO(out.MistakeIndex)
	}
	return out, nil
}

// DeleteAnalysis deletes a game's analysis from the library.
func (s *GameService) DeleteAnalysis(name string) error {
	store, err := s.analysisStore()
	if err != nil {
		return err
	}
	defer store.Close()
	return store.Delete(name)
}

// OpenFolder asks for a folder.
func (s *GameService) OpenFolder(title string) (string, error) {
	return hostOpenFolder(title)
}

// OpenGames asks for GCG files, given in their names' order (the dialog's
// may be the order they were picked in).
func (s *GameService) OpenGames() ([]string, error) {
	paths, err := hostOpenFiles("Add games", [][2]string{{"Games (*.gcg)", "*.gcg"}})
	slices.SortFunc(paths, gamesource.CompareNames)
	return paths, err
}

// BatchSettings are a batch to analyze: its name, its games (each a GCG's
// path, a folder of them, woog:<id> or a Woogles game's or annotated game's URL, xt:<id>, or a
// GCG's URL), whose moves ("" both players', or only those of the player
// of this name, but in the games of Both, the games listed by BatchGames
// whose both players' moves are), on how many threads (0: every core; from
// the app's engine settings, settings.go), and whether the
// games already in the library are analyzed again (else they join the
// batch as they are).
type BatchSettings struct {
	Name    string   `yaml:"-" json:"name"`
	Sources []string `yaml:"-" json:"sources"`
	Player  string   `yaml:"player" json:"player"`
	Both    []string `yaml:"-" json:"both"`
	// Lexicon is the lexicon a game whose record names none (a GCG without
	// #lexicon) is read as ("" the app's default); Lexica, by source,
	// those chosen for some of them.
	Lexicon string            `yaml:"-" json:"lexicon"`
	Lexica  map[string]string `yaml:"-" json:"lexica"`
	Threads int               `yaml:"-" json:"-"`
	Again   bool              `yaml:"again" json:"again"`
	// Analysis is how its games are analyzed: the app's analysis settings
	// (their Player aside).
	Analysis AnalysisSettings `yaml:"-" json:"analysis"`
}

// BatchGame is a game of a batch done: where it came from, its name in the
// library ("" if it has none), its players, how it went ("analyzed",
// "kept": its analysis was already in the library, or "failed", and
// why), and how long it took.
type BatchGame struct {
	Source  string `json:"source"`
	Name    string `json:"name"`
	Players string `json:"players"`
	Outcome string `json:"outcome"`
	Error   string `json:"error"`
	Ms      int64  `json:"ms"`
}

// BatchUpdate is how a batch stands: running or not (stopped by the user,
// or ended by an error), since when, its games, the game under way and the
// turns of it analyzed so far, and the games done.
type BatchUpdate struct {
	ID      int         `json:"id"`
	Name    string      `json:"name"`
	Running bool        `json:"running"`
	Stopped bool        `json:"stopped"`
	Error   string      `json:"error"`
	Started int64       `json:"started"`
	Ms      int64       `json:"ms"`
	Total   int         `json:"total"`
	Current string      `json:"current"`
	Done    int         `json:"done"`
	Turns   int         `json:"turns"`
	Games   []BatchGame `json:"games"`
}

// batchRun is a batch under way, or the last.
type batchRun struct {
	mu     sync.Mutex
	u      BatchUpdate
	cancel context.CancelFunc
	done   chan struct{}
}

var errBatch = errors.New("the engine is analyzing a batch of games: stop the batch first")

// batchSources are the games a batch's sources stand for: a folder's GCGs,
// each once.
func batchSources(sources []string) ([]string, error) {
	var out []string
	for _, src := range sources {
		src = strings.TrimSpace(src)
		if src == "" || strings.HasPrefix(src, "#") {
			continue
		}
		if path := gamesource.ExpandHome(src); !strings.Contains(src, "://") {
			if info, err := os.Stat(path); err == nil && info.IsDir() {
				paths, err := gamesource.GCGFiles(path)
				if err != nil {
					return nil, err
				}
				if len(paths) == 0 {
					return nil, fmt.Errorf("no games (.gcg files) in %s", src)
				}
				out = append(out, paths...)
				continue
			}
		}
		out = append(out, src)
	}
	seen := map[string]bool{}
	out = slices.DeleteFunc(out, func(src string) bool {
		n := cmp.Or(gamesource.Name(src), src)
		if seen[n] {
			return true
		}
		seen[n] = true
		return false
	})
	if len(out) == 0 {
		return nil, errors.New("no games to analyze")
	}
	return out, nil
}

// BatchChoice is a game a batch would analyze, as BatchGames lists it:
// where it comes from, its players, and for each how many moves the
// record has them make (Moves) and gives the whole rack of (Whole), the
// moves that can be judged. Error: why it can't be read.
type BatchChoice struct {
	Source  string    `json:"source"`
	Name    string    `json:"name"`
	Players [2]string `json:"players"`
	Whole   [2]int    `json:"whole"`
	Moves   [2]int    `json:"moves"`
	Error   string    `json:"error"`
	// Lexicon is the lexicon it's read as. Named is whether its record
	// names it; if not, it's the batch's lexicon for those that don't,
	// Lexica are those it can be read as (its tiles theirs), and Pick
	// the likeliest of them.
	Lexicon string   `json:"lexicon"`
	Named   bool     `json:"named"`
	Lexica  []string `json:"lexica"`
	Pick    string   `json:"pick"`
}

// batchLoad is a game BatchGames read: whether its record names its
// lexicon, and if not the lexicon it was read as ("" the default).
type batchLoad struct {
	sess    *session.Session
	named   bool
	lexicon string
}

// BatchGames lists the games a batch's sources stand for (a folder's
// GCGs, each once), each read: for choosing, game by game, whose moves
// are analyzed, and the lexicon of those whose record names none (read
// as lexicon, "" the app's default). The batch started next analyzes them
// as read here (a Woogles game isn't fetched again) where it reads them
// as the same lexicon.
func (s *GameService) BatchGames(sources []string, lexicon string) ([]BatchChoice, error) {
	srcs, err := batchSources(sources)
	if err != nil {
		return nil, err
	}
	out := make([]BatchChoice, 0, len(srcs))
	loaded := map[string]batchLoad{}
	lexicon = strings.TrimSpace(lexicon)
	all := s.Lexica()
	for _, src := range srcs {
		c := BatchChoice{Source: src, Name: gamesource.Name(src), Named: gamesource.NamesLexicon(src)}
		lex := lexicon
		if c.Named {
			lex = ""
		} else {
			c.Lexica = gamesource.LexiconsFor(s.cfg, src, all)
			c.Pick = newestOfCommonest(c.Lexica)
		}
		sess, err := session.LoadAs(s.cfg, src, lex)
		if err != nil {
			c.Error = err.Error()
			out = append(out, c)
			continue
		}
		loaded[src] = batchLoad{sess: sess, named: c.Named, lexicon: lex}
		h := proto.Clone(sess.History()).(*pb.GameHistory)
		c.Lexicon = h.Lexicon
		for i, p := range h.Players[:min(2, len(h.Players))] {
			c.Players[i] = p.Nickname
		}
		// Replayed as the analysis does: a phony taken back, whatever the
		// rule.
		if h.ChallengeRule == pb.ChallengeRule_VOID {
			h.ChallengeRule = pb.ChallengeRule_DOUBLE
		}
		c.Whole, c.Moves = gameanalysis.RackCounts(h, sess.Rules())
		out = append(out, c)
	}
	s.mu.Lock()
	s.batchLoaded = loaded
	s.mu.Unlock()
	return out, nil
}

// DeleteBatch deletes a batch from the library: with analyses, its games'
// analyses too; else they stay, in no batch.
func (s *GameService) DeleteBatch(name string, analyses bool) error {
	s.mu.Lock()
	b := s.batch
	s.mu.Unlock()
	if b != nil {
		b.mu.Lock()
		running := b.u.Running && b.u.Name == name
		b.mu.Unlock()
		if running {
			return errors.New("the batch is being analyzed: stop it first")
		}
	}
	store, err := s.analysisStore()
	if err != nil {
		return err
	}
	defer store.Close()
	games, err := store.ListByBatch(name)
	if err != nil {
		return err
	}
	if name == "" || len(games) == 0 {
		return fmt.Errorf("no batch %q in the library", name)
	}
	for _, g := range games {
		if analyses {
			err = store.Delete(g.Name)
		} else {
			err = store.SetBatch(g.Name, "")
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// StartBatch analyzes a batch of games, one after another; the app's
// searches stop first, and the engine is the batch's until it's done.
func (s *GameService) StartBatch(st BatchSettings) (*BatchUpdate, error) {
	name := strings.TrimSpace(st.Name)
	if name == "" {
		return nil, errors.New("name the batch")
	}
	sources, err := batchSources(st.Sources)
	if err != nil {
		return nil, err
	}
	an := st.Analysis
	an.Threads = st.Threads
	ac, err := s.analysisConfig(an)
	if err != nil {
		return nil, err
	}
	if p := strings.TrimSpace(st.Player); p != "" {
		ac.OnlyPlayerByName = p
	}
	// The games of Both: both players' moves.
	both := *ac
	both.OnlyPlayerByName = ""

	s.StopBatch()
	s.stopSearches()
	s.StopAnalysis()
	if err := s.engine.hold(errBatch); err != nil {
		return nil, err
	}
	s.usedEngine()
	ctx, cancel := context.WithCancel(context.Background())
	b := &batchRun{cancel: cancel, done: make(chan struct{})}
	s.mu.Lock()
	s.batchID++
	b.u = BatchUpdate{ID: s.batchID, Name: name, Running: true, Started: time.Now().UnixMilli(),
		Total: len(sources), Games: []BatchGame{}}
	s.batch = b
	loaded := s.batchLoaded
	s.batchLoaded = nil
	s.mu.Unlock()

	go func() {
		defer func() {
			s.engine.release()
			b.mu.Lock()
			b.u.Running = false
			b.u.Current, b.u.Done, b.u.Turns = "", 0, 0
			b.u.Ms = time.Now().UnixMilli() - b.u.Started
			b.u.Stopped = ctx.Err() != nil
			u := b.update()
			b.mu.Unlock()
			close(b.done)
			s.emitBatch(u)
		}()
		for _, src := range sources {
			if ctx.Err() != nil {
				return
			}
			b.mu.Lock()
			b.u.Current, b.u.Done, b.u.Turns = src, 0, 0
			u := b.update()
			b.mu.Unlock()
			s.emitBatch(u)
			start := time.Now()
			gac := ac
			if slices.Contains(st.Both, src) {
				gac = &both
			}
			lex := strings.TrimSpace(cmp.Or(st.Lexica[src], st.Lexicon))
			var sess *session.Session
			if l, ok := loaded[src]; ok && (l.named || l.lexicon == lex) {
				sess = l.sess // as read: in its record's lexicon, or this one
			}
			g := s.batchGame(ctx, b, name, src, sess, lex, gac, st.Again)
			if ctx.Err() != nil {
				return // the game under way isn't done
			}
			g.Ms = time.Since(start).Milliseconds()
			b.mu.Lock()
			b.u.Games = append(b.u.Games, g)
			b.mu.Unlock()
		}
	}()
	b.mu.Lock()
	u := b.update()
	b.mu.Unlock()
	return &u, nil
}

// batchGame analyzes one game of a batch and keeps it in the library:
// sess, if not nil, the game as BatchGames loaded it; else it's read, as
// lexicon if its record names none ("" the default).
func (s *GameService) batchGame(ctx context.Context, b *batchRun, batch, src string, sess *session.Session, lexicon string, ac *gameanalysis.AnalysisConfig, again bool) BatchGame {
	g := BatchGame{Source: src, Name: gamesource.Name(src)}
	fail := func(err error) BatchGame {
		g.Outcome, g.Error = "failed", err.Error()
		return g
	}
	if g.Name == "" {
		return fail(errors.New("a position, not a game"))
	}
	if sess == nil {
		var err error
		if sess, err = session.LoadAs(s.cfg, src, lexicon); err != nil {
			return fail(err)
		}
	}
	h := proto.Clone(sess.History()).(*pb.GameHistory)
	if len(h.Players) == 2 {
		g.Players = h.Players[0].Nickname + " vs " + h.Players[1].Nickname
	}
	store, err := s.analysisStore()
	if err != nil {
		return fail(err)
	}
	defer store.Close()
	if !again && kept(store, g.Name, ac, h.Players) {
		if err := store.SetBatch(g.Name, batch); err != nil {
			return fail(err)
		}
		g.Outcome = "kept"
		return g
	}
	if len(h.Events) == 0 {
		return fail(errors.New("the game has no moves"))
	}
	if err := gameanalysis.ValidateHistory(h, sess.Rules().LetterDistribution().TileMapping()); err != nil {
		return fail(fmt.Errorf("the record is corrupt: %w", err))
	}
	eng, err := s.engine.getHeld()
	if err != nil {
		return fail(err)
	}
	a := gameanalysis.New(s.cfg, ac, GitVersion)
	a.SetEngine(eng)
	a.SetRestart(s.engine.restart)
	a.SetWatch(gameanalysis.Watch{Turn: func(done, total, _ int) {
		b.mu.Lock()
		b.u.Done, b.u.Turns = done, total
		u := b.update()
		b.mu.Unlock()
		s.emitBatch(u)
	}})
	result, err := a.AnalyzeGame(ctx, h)
	if err != nil {
		return fail(err)
	}
	p := result.ToProto()
	j, err := protojson.Marshal(p)
	if err != nil {
		return fail(err)
	}
	if err := store.Save(g.Name, batch, g.Players, h.Lexicon, int(p.AnalysisVersion), p.AnalyzerVersion, j); err != nil {
		return fail(err)
	}
	if err := store.KeepGame(g.Name, h); err != nil {
		return fail(err)
	}
	g.Outcome = "analyzed"
	return g
}

// kept is whether the library's analysis of a game answers what a batch
// asks: made by this analysis, of the moves asked for, and with reads if
// the batch reads (one that read answers a batch that doesn't).
func kept(store *gameanalysis.AnalysisStore, name string, ac *gameanalysis.AnalysisConfig, players []*pb.PlayerInfo) bool {
	sa, err := store.Get(name)
	if err != nil || sa.AnalysisVersion < gameanalysis.CurrentAnalysisVersion {
		return false
	}
	p := &pb.GameAnalysisResult{}
	if gameanalysis.ReadJSON.Unmarshal(sa.ResultJSON, p) != nil {
		return false
	}
	if ac.ReadBudget > 0 && p.ReadBudget == 0 {
		return false
	}
	return gameanalysis.GameAnalysisResultFromProto(p).Covers(ac, players) == gameanalysis.CoverageComplete
}

// StopBatch stops the batch running, if any, and waits for it to end. The
// game under way isn't kept; those done are.
func (s *GameService) StopBatch() {
	s.mu.Lock()
	b := s.batch
	s.mu.Unlock()
	if b == nil {
		return
	}
	b.cancel()
	<-b.done
}

// BatchState is the last batch, nil if there was none.
func (s *GameService) BatchState() *BatchUpdate {
	s.mu.Lock()
	b := s.batch
	s.mu.Unlock()
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	u := b.update()
	return &u
}

func (s *GameService) emitBatch(u BatchUpdate) {
	if s.onBatch != nil {
		s.onBatch(u)
		return
	}
	hostEmit("batch", u)
}

// update is a copy of how the batch stands; b.mu is held.
func (b *batchRun) update() BatchUpdate {
	u := b.u
	u.Games = slices.Clone(b.u.Games)
	return u
}
