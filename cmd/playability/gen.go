package main

import (
	"crypto/sha256"
	"flag"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/playability"
	"github.com/domino14/macondo/siuengine"
)

type worker struct {
	g   *game.Game
	eng *siuengine.Engine
	ev  playability.Evaluator
}

func newConfig(lexicon, ld string) *config.Config {
	cfg := config.DefaultConfig()
	cfg.Set(config.ConfigDefaultLexicon, lexicon)
	cfg.Set(config.ConfigDefaultLetterDistribution, ld)
	return cfg
}

// newWorker is a game and an engine of its own, which lists the moves
// HastyBot chooses from (every move, by static equity).
func newWorker(cfg *config.Config) (*worker, error) {
	rules, err := game.NewBasicGameRules(cfg, cfg.GetString(config.ConfigDefaultLexicon),
		board.CrosswordGameLayout, cfg.GetString(config.ConfigDefaultLetterDistribution),
		game.CrossScoreAndSet, game.VarClassic)
	if err != nil {
		return nil, err
	}
	g, err := game.NewGame(rules, []*pb.PlayerInfo{{Nickname: "p1"}, {Nickname: "p2"}})
	if err != nil {
		return nil, err
	}
	path := cfg.ZigEnginePath()
	if path == "" {
		return nil, fmt.Errorf("no Zig engine (macondo-zig beside this binary, or MACONDO_ZIG_ENGINE)")
	}
	eng, err := siuengine.Start(path, siuengine.Options{
		DataPath:      cfg.GetString(config.ConfigDataPath),
		KWGPathPrefix: cfg.GetString(config.ConfigKWGPathPrefix),
		Threads:       1,
		Other:         [][2]string{{"FullRacks", "true"}},
	})
	if err != nil {
		return nil, err
	}
	return &worker{g: g, eng: eng}, nil
}

func gameSeed(shard, gi int) [32]byte {
	return sha256.Sum256([]byte(fmt.Sprintf("playability/%d/%d", shard, gi)))
}

// playShard plays one shard's games and returns the accumulated regrets.
func (w *worker) playShard(idx, games int) (*playability.Shard, error) {
	sh := playability.NewShard(idx)
	for gi := 0; gi < games; gi++ {
		w.g.SeedBag(gameSeed(idx, gi))
		w.g.StartGame()
		for w.g.Playing() == pb.PlayState_PLAYING {
			bag := w.g.Bag().TilesRemaining()
			plays, err := w.eng.ListMoves(w.g, nil)
			if err != nil {
				return nil, err
			}
			if len(plays) == 0 {
				return nil, fmt.Errorf("the engine listed no moves")
			}
			best := plays[0]
			wrs, ars := w.ev.Regrets(w.g.Board(), plays)
			ph := playability.Phase(bag)
			sh.Turns++
			sh.PhaseN[ph]++
			for _, wr := range wrs {
				st := sh.Words[wr.Word]
				if st == nil {
					st = &playability.Stat{}
					sh.Words[wr.Word] = st
				}
				st.Add(wr.Regret, wr.Main, ph)
			}
			for _, ar := range ars {
				st := sh.Alphas[ar.Alpha]
				if st == nil {
					st = &playability.Stat{}
					sh.Alphas[ar.Alpha] = st
				}
				st.Add(ar.Regret, false, ph)
			}
			if err := w.g.PlayMove(best, false, 0); err != nil {
				return nil, err
			}
		}
		sh.Games++
	}
	return sh, nil
}

func runGen(args []string) error {
	fs := flag.NewFlagSet("gen", flag.ExitOnError)
	out := fs.String("out", "", "output directory for shards")
	shards := fs.Int("shards", 100, "total number of shards wanted (existing ones are skipped)")
	gamesPer := fs.Int("games-per-shard", 2000, "games per shard (keep fixed for a run)")
	workers := fs.Int("workers", 3, "worker goroutines")
	lexicon := fs.String("lexicon", "NWL23", "lexicon")
	ld := fs.String("ld", "english", "letter distribution")
	fs.Parse(args)
	if *out == "" {
		return fmt.Errorf("-out is required")
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	cfg := newConfig(*lexicon, *ld)

	var todo []int
	for i := 0; i < *shards; i++ {
		if _, err := os.Stat(playability.ShardPath(*out, i)); err != nil {
			todo = append(todo, i)
		}
	}
	log.Info().Int("todo", len(todo)).Int("done", *shards-len(todo)).Msg("shards")
	jobs := make(chan int)
	go func() {
		for _, i := range todo {
			jobs <- i
		}
		close(jobs)
	}()
	var gamesDone atomic.Int64
	start := time.Now()
	var wg sync.WaitGroup
	errc := make(chan error, *workers)
	for wi := 0; wi < *workers; wi++ {
		wk, err := newWorker(cfg)
		if err != nil {
			return err
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer wk.eng.Close()
			for idx := range jobs {
				sh, err := wk.playShard(idx, *gamesPer)
				if err != nil {
					errc <- err
					return
				}
				if err := playability.WriteAtomic(playability.ShardPath(*out, idx), sh); err != nil {
					errc <- err
					return
				}
				n := gamesDone.Add(sh.Games)
				el := time.Since(start).Seconds()
				log.Info().Int("shard", idx).Int64("games", n).
					Float64("games/s", float64(n)/el).
					Float64("turns/game", float64(sh.Turns)/float64(sh.Games)).
					Int("words", len(sh.Words)).Msg("shard-done")
			}
		}()
	}
	wg.Wait()
	close(errc)
	return <-errc
}
