# Macondo Zig core: plan

## Goal

A small, separate, fast engine core written in Zig that can play or analyze a
crossword game at high speed, and that speaks one line-based protocol (SIU,
specified in woogles-io/open-protocols; this engine's dialect in `SIU.md`)
to any interface:

- the Macondo shell (stays in Go) and other Go tools,
- a new native or browser GUI,
- an in-browser analyzer for Woogles, built as multithreaded WASM.

SIU is meant to be a shared standard, so that other engines (MAGPIE,
wolges) can speak it too and interfaces can swap engines. What this engine
learns a protocol needs goes into the SIU spec.

The port is done module by module. Each module is checked against the Go
implementation before the next one starts, and the Go code stays in place
until its Zig replacement passes.

## Architecture

```
 Go shell / GUI / Woogles analyzer
          |  SIU lines over stdio (native), postMessage (WASM),
          |  or a socket bridge (optional, later)
 +--------v-------------------------------------------------+
 | Adapters   stdio loop | WASM exports | socket bridge     |  thin; the only
 +----------------------------------------------------------+  layer that does I/O
 | Engine     SIU parser, search control, stop/info,        |
 |            thread pool (native) / Web Worker pool (WASM) |
 +----------------------------------------------------------+
 | Compute    movegen, equity, sim, BAI, inference,         |  pure: no I/O,
 |            endgame, preendgame, autoplay, ML features    |  no std.Io
 +----------------------------------------------------------+
 | Data       KWG, KLV2, WMP, KAD, letter distributions,    |
 |            board layouts (loaded from bytes)             |
 +----------------------------------------------------------+
```

Rules for the layers:

- **Compute and data take no I/O.** Files are loaded by the adapters and handed
  in as byte slices. This keeps Zig's I/O-related breaking changes contained
  in the adapter layer, and it is what makes the WASM build possible.
- **Allocators are passed in**, never global.
- **Every search can be stopped** (an atomic flag checked in the hot loops)
  and reports progress through a callback the engine turns into `info` lines.
- **Determinism:** with one thread and a fixed seed, every search must give
  the same result as the Go code. This is what the cross-checks rely on.
  Matching Go bit for bit takes Go's own algorithms where they decide a
  result: its sort (pdqsort's order of equal elements), math/rand, the
  ChaCha8 stream of its frand, its amd64 `exp`/`log` and `Lgamma`. These
  live apart from the engine (see Source layout) and go once Go is no
  longer the reference (step 18).

### Source layout

`src/` is grouped by subsystem, as the Go code is by package:

| Folder | What |
|---|---|
| `src/` | `root.zig` (the module's exports), `siu.zig` (the engine) |
| `src/adapter/` | the native adapter: `main.zig`, `files.zig`, `bench.zig` |
| `src/data/` | `tiles.zig`, `kwg.zig`, `data.zig` (loading), `wmp.zig`, `wmp_maker.zig`, `rit.zig` |
| `src/board/` | `board.zig`, `cross_set.zig`, `move.zig`, `cgp.zig`, `position.zig` |
| `src/movegen/` | `movegen.zig`, `shadow.zig`, `wmp_movegen.zig`, `wordmap_gen.zig`, `leavemap.zig`, `carry.zig` |
| `src/equity/` | `equity.zig` |
| `src/game/` | `game.zig` (bag, turns, autoplay) |
| `src/montecarlo/` | `sim.zig`, `bai.zig`, `classic.zig` |
| `src/rangefinder/` | `infer.zig` |
| `src/endgame/` | `endgame.zig`, `ttable.zig`, `zobrist.zig`, `pathlists.zig`, `wordprune.zig` |
| `src/gocompat/` | Go-exact algorithms and their golden files: `gosort.zig`, `gorand.zig`, `gomath.zig`, `chacha8.zig` (frand's generator, which the bag draws with) |
| `src/testing/` | `testdata.zig` |

A folder is only grouping: Zig's privacy is per file (a declaration
without `pub` is private to its file) and its package boundary is the
module `build.zig` declares, so there is no folder-level `internal` as in
Go. New subsystems (pre-endgame, WordSmog, ML) get a folder of their own.

## What moves to Zig and what stays in Go

### Moves to Zig

| Area | Go packages today | Notes |
|---|---|---|
| Tiles and lexica | `word-golib` (`tilemapping`, `kwg`, `cache`, letter distributions) | Port the parts the engine uses: machine letters, racks, distributions, KWG reading. Go keeps `word-golib` for the shell. |
| Word maps | `wmp` (reader, lookup, maker, `movegen.go`, `bitrack.go`, `policy.go`) | The maker too, with Go's output byte for byte: word maps are tens of times the size of their KWGs and aren't published, so an engine with no Go beside it (the WASM build above all) makes its own. The engine makes one in memory when the file is missing; writing it to disk is the adapter's choice. |
| Rack info tables | none in Go: MAGPIE's `rack_info_table` and its maker | Ported from MAGPIE with exact leave values (MAGPIE rounds to thousandths), so results stay Go's: they only make the best-play search faster. Optional (`rack-tables`), made and saved on request; checked against MAGPIE's tables made from the same files. |
| WordSmog | `alphadawg`, `cross_set/alpha_cross_set.go`, `movegen/alpha_gen.go`, `ai/turnplayer/wordsmog.go` | `.kad` files are plain DAWG-only KWGs. |
| Board and rules | `board` (incl. layouts, cross-sets), `cross_set`, `zobrist`, the rules part of `game` (`rules.go`, `turn.go`, `pairedbag.go`, bag and racks, challenge rules) | Game history, GCG, display and backup stay in Go. |
| Moves | `move`, `tinymove`, `leavemap` | |
| Move generation | `movegen` (incl. shadow, row cache, wordmap gen, `wordprune`) | First big milestone. |
| Equity | `equity` (KLV2 reader, exhaustive leave, opening, endgame and preendgame adjustments, combined) | |
| Static players | `ai/turnplayer`, `ai/simplesimmer` | |
| Simulation | `montecarlo` (incl. `bai`, stopping conditions, paired stops, candidates, endgame leaves) | The core records each rollout (step 9); what `montecarlo/stats` builds from the records (heat maps, play stats, lanes, tile stats) is presentation, outside the engine. |
| Inference | `rangefinder` | |
| Endgame | `endgame/negamax` (TT, ABDADA, PV split, heuristics, prefetch) | Assembly prefetch becomes `@prefetch`. Huge pages become an adapter option. |
| Preendgame | `preendgame` | |
| Best-move policy | the algorithm choice in `ai/bot/elite.go` (static / sim / preendgame / endgame by bag size) | Exposed as `go auto`, so the bot, the shell and the browser all play the same way. |
| Autoplay | the game loop of `automatic` (`game_runner.go`) | For fast self-play and data generation. The engine plays whole games (a turn through the protocol costs more than a static turn's search); Go's `autoplay` sends one command and writes the log. Log analysis, corpora and divergence tools stay in Go. |
| Filtering bots | `ai/bot/filters.go` (common words, findability) | Engine options with numbers (findability chances, a common-word word graph), so autoplay, the bot server and the browser share them; the table of bot levels stays in Go. |
| ML features | `game/mlbytes.go`, `game/mlhelper.go` (vector building), `game/mllayout.go` | Feature extraction runs per move inside searches, so it belongs in the core. |
| Local ML inference | Go's ONNX Runtime through cgo (removed) | Zig calls the ONNX Runtime C API directly, loading the library at run time (`src/adapter/ort.zig`); Macondo itself runs nets on Triton only. Not available in the WASM build at first. |

### Stays in Go

- `shell`, `cmd/*` (the many lab and tooling commands), `config` (viper)
- `gcgio`, game history and display, `cgp` parsing for the shell side
  (the core gets its own CGP parser)
- `bot` (NATS, Woogles), `worker` (the Woogles client `volunteer` uses), `cmd/lambda`
- `gameanalysis`, `puzzles`: orchestration in Go, the heavy calls go to the core
- `explainer` (LLM)
- `triton` client, `pytorch`, `notebooks`, model downloading (`game/mlfetch.go`,
  `dataloaders`)
- The table of bot levels (which findability numbers and word list each bot
  code uses); the filtering itself moves to Zig.
- `ai/externalengine`: becomes the SIU client (it already runs an external
  engine binary per turn; generalize it to a persistent SIU session).
- `playability`, `stats`: research tools; can call the core later.

The browser build is the engine's own (step 20); Go has none.

### Neural network evaluation

The Go code builds feature vectors for each move and evaluates them with ONNX
Runtime (cgo) or Triton (gRPC). Plan:

1. **Until the Zig ML phase**, the core has no NN evaluation. The NN bot path
   keeps using the Go engine.
2. **Feature extraction moves to Zig** with byte-for-byte tests against the
   Go vectors (`game/mlalphabet_test.go`, `mllayout_test.go` give fixtures).
3. **The core gets an `Evaluator` interface** with these backends, both
   in the adapters (the core does no I/O):
   - `ort`: ONNX Runtime's C API, loaded at run time (the engine starts
     without it; a net needs it), running the model file in the engine's
     process. Replaces cgo in Go. Not in the WASM build at first.
   - `triton`: Triton's HTTP protocol (KServe v2) straight from the
     engine, the board planes as binary uint8: the GPU runs, where a turn
     is about a megabyte of planes, too much to pass through Go over SIU.
   - Later, optionally: `onnxruntime-web` through JS imports for WASM.

## Port order

Each step is done when its cross-check passes (see Testing). Check items off
as they land.

- [x] **0. Scaffolding.** `zigcore/` with `build.zig`, pinned Zig version, CI
      job, a `macondo-zig` binary that answers `siu` / `isready` / `quit`, and the
      Go cross-check harness skeleton (`zigcore/crosscheck`, a Go test
      package that starts the binary).
- [x] **1. Data and board.** Machine letters, letter distributions, racks,
      KWG reader, KLV2 reader, board layouts, board state, cross-sets and
      cross-scores (with anchors and extension sets), CGP parsing;
      `position cgp`, `load`, and the debug commands `crosssets` and
      `leave`. Check: every square identical to Go on positions from random
      games and on random-tile boards (phonies), for several lexica and both
      board sizes; leave values identical.
- [x] **2. Movegen + minimal protocol.** GADDAG generation of every move
      (tile plays, exchanges, pass) with scores; `gen` (debug list of all
      moves). Check: identical move lists and scores on the step 1
      positions (random games and random-tile boards, several lexica, both
      board sizes).
- [x] **3. Equity and static player.** Leave values, opening and endgame
      adjustments; best-play search with shadow pruning and WMP-based
      generation (these only pay off when looking for the best play, so
      they are checked here); static best move; `go static`.
      Check: identical equities and best moves.
- [x] **4. Game rules and autoplay.** Bag, racks, turn logic, paired bags;
      `autoplay` command. Check: identical games from the same seed (port
      `frand`'s ChaCha generator exactly). Challenge rules are left for
      step 15: autoplay and sims play with VOID.
- [x] **5. Montecarlo sim + BAI.** Sim, BAI, stopping conditions, endgame
      leaves; `go sim`, streaming `info`. Check: identical results with one
      thread and a fixed seed; statistical agreement with many threads.
      Plain sims (until stopped, or for a number of iterations or a time)
      and best-arm sims (the elite bot's rule) on any number of threads, as
      a std.Io group, best-arm results the same on any number; `go sim` in
      the background with progress, `stop` and `time`; endgame leaves (with
      two tiles or fewer in the bag a rollout's endgame is searched, each
      once a sim), the cross-check simming such positions too. Go's other
      stopping rules for `go sim` (classic, paired) are left out: the bots
      use best-arm, and the inference's mini-sim has the classic rule.
- [x] **6. Inference.** `rangefinder`; `go infer`. Check: identical with one
      thread and a fixed seed.
      The opponent's last move comes in the CGP's `lm` opcode (through
      tiles in parentheses, as open-protocols now specifies); the engine
      takes it back to get the position before it. Ported: the elite bot's
      path in budget mode (the deterministic one): mini-sims under the
      classic Stop99 rule (ported for them only), exhaustive enumeration
      of small leave spaces, prior sampling, the imputed complete
      posterior (marginal lifts to order 3, the value-first term for
      six-tile leaves, cross-fitted calibration), refinement rounds, and
      exchanges read by leave value. Leaves are dealt in Go's single-thread
      order and their mini-sims run in parallel, so the read is Go's
      one-thread read on any number of threads. `go sim ... infer <budget>`
      deals the opponent's racks from the posterior (best-arm and plain
      sims). Not ported: time-limited reads (not reproducible in Go
      either), the exchange sampler modes, order-4 marginals and other
      tuning knobs the bot leaves at their defaults, and two-turn (carry)
      reads.
- [x] **7. Endgame.** Zobrist hashing, negamax, TT, ABDADA, PV split;
      `go endgame`. Of the parallel searches only PV split and ABDADA are
      ported; the others in `endgame/negamax` are slower. (The Go Zobrist keys come from an unseeded RNG, so
      hashes are compared by property, e.g. incremental = from scratch.)
      Check: identical values (not PVs; ties can differ) on the endgame
      test suite.
      Done: the single-threaded search (`go endgame`), with Go's keys handed
      over (`zobrist-file`) and the same table size identical to Go's in
      value, best move and positions searched (`TestEndgameCrossCheck`),
      incremental move lists, keep-one and out-reply bounds and the pruned
      word graph included. From MAGPIE, by default: its move ordering
      (Go's magpieOrdering) with its lazy selection and stable root
      sort, aspiration windows, first replies one ply above the leaves,
      capped leaves in the first depth of a deeper search, both sides'
      root lists, playouts whose first move comes from the move lists,
      and its cached best-play search; the board keeps its squares as
      MAGPIE's does. The defaults search MAGPIE's tree and solve at its
      speed with its values. On several threads (the `threads` option),
      PV split by default, as Go's, or MAGPIE's ABDADA (`abdada`: each
      thread deepens on its own, the helpers starting deeper, and a
      younger move whose position another thread is in waits for a
      second pass); the threads keep their caches between solves
      (Workspace). The cross-check runs
      Go's ordering and MAGPIE's node for node, and the defaults by
      value, on one thread and on four with each parallel search.
- [x] **8. Preendgame.** `go preendgame`. Check: identical results.
      Done: Macondo's pessimistic pre-endgame with all its options (the
      plies, iterative deepening, `max-tiles-left`, `max-nested-depth`,
      the spread tiebreak, the early cutoff, given plays, a known opponent
      rack, eventualities with their explanations), run in the background
      with `stop`, a time limit and a progress line a depth. Its results
      match Go's golden files (`src/preendgame/testdata`), the manual's
      examples among them, on one thread and on four. From MAGPIE: draws
      split by multiset, one pruned word graph for all the endgames, and
      idle threads taking the opponent's replies when there are fewer
      plays and orderings than threads. The endgames' greedy playouts find Go's pick best first,
      and a pre-endgame's endgames share their caches.
- [x] **9. What the interfaces read from searches.** The shell, the game
      analyzer, the bot and the ML explainer use more than a search's best
      move. The engine speaks SIU (woogles-io/open-protocols `siu/`, draft
      0.3, shaped by this step; `SIU.md`), and answers over it, never through
      files, so that an interface can reach it over a network:
      - Sim summaries kept as the rollouts go, of a fixed size whatever
        the sim's length (heat maps, score histograms, lanes, follow-up
        tables, the opponent's racks), answered after the search by
        `result` queries. Check: on one thread with a fixed seed, the
        answers are what Macondo's `montecarlo/stats` reads from the Go
        sim's rollout log.
      - Per-ply stats (mean score, its deviation, bingo rate) on the `info
        sim` lines, and why a sim stopped.
      - The sim's candidates given as moves (`only`, `also`), not only the best by static equity.
      - Tiles known to be on the opponent's rack (the CGP's opponent
        field) dealt in sims. Check: Go's sims with a known rack.
      - The endgame's best several moves (`top`) and the value of a
        given move (`also`). Check: Go's multiple variations
        and also-solve move.
      - The best several static plays (`go gen top`); a pre-endgame's
        orderings and per-tile results (`result outcomes`, `pegtiles`);
        inference in the background, stopped by `stop` or `movetime`.
      Check besides: SIU's conformance harness
      (`bench/siu_conformance.sh`).
- [x] **10. Best-move policy.** `go auto`: the elite bot's turn. The
      endgame with seven tiles or fewer unseen (a move that goes out and
      wins played at once), the pre-endgame with eight, else inference
      then a best-arm sim of the hundred best plays, five plies deep or as
      deep as the tiles left in the late game. `movetime` caps the whole
      turn (default 180 s, the bot Lambda's limit); the read gets a fifth
      of it, at most 20 s. Check: on one thread with a fixed seed, the
      elite bot's move (Go's `BestPlay`, inference in budget mode, the
      opponent's rack unknown) at turns of every phase; endgame moves
      chosen by the two searches as good by an exact solve.
- [x] **11. The bot Lambda on the Zig engine.** The Lambda runs the
      engine as a child process over SIU, kept between invocations: the
      bot server's CGP in (last move, the opponent's tiles known), `go auto`
      with the turn's time limit, the move back as an event. The engine
      reads the Lambda's data volume as it is laid out (its word graphs
      under a path prefix), and its word maps compressed (zstd), never
      making one, none over a size cap (a lexicon with a larger one plays
      on its word graph), at most a budget of them kept at once; the Go
      bot stays as the fallback. Check: the
      Lambda's handler plays whole games through the engine, every move
      legal in the Go game.
- [x] **12. WordSmog.** Alpha DAWG (`.kad`), alpha cross-sets, alpha
      movegen with shadow's full-rack check, and move lists as pools of the
      best (every arrangement of a word's tiles being a play). No endgame
      or pre-endgame search yet, as in Go: `go auto` sims. Check: WordSmog
      games in Go, every turn the same cross-sets, the same pool of best
      moves with their equities and order, the same best move, and every
      few turns the same sims, plain and best-arm.
The steps from here close the rows of `SURFACE.md` (what ships, option by
option): each `wire`, `port` and `fix` row lands in the step that names its
area, and each `drop` row with it. A release waits for every such row.

- [x] **13. Autoplay and the bots in the engine.** The Go engine is
      retired, so the Go side plays through the Zig engine, with no
      fallback:
      - **Autoplay in the engine.** `autoplay` grows a player spec per side:
        static, no-leave, filtering bots, and searching players given as
        their `go` parameters (`go auto`, a sim of n plies and candidates).
        Games run in parallel on the engine's threads, seeded and paired
        as Go's autoplay, with one line per turn in the columns of Go's
        autoplay log. Go's `autoplay` command starts the engine, sends the
        command and writes the lines to the log, so `pairs-stats` and the
        log tools keep working. A searching player plays the elite bot's
        turn (`go auto`'s choice of search) with its game's own endgame
        table, every search of a game on its worker's thread and seeded by
        the game and the turn, bounded by budgets rather than time: a run
        replays exactly on any number of workers. Bots that don't solve
        endgames may play close ones with a quick search; random openings
        are sampled as Go's autoplay samples them, with Go's random
        numbers. ML bots come with step 16. A custom bot's games Go
        referees, the engine playing the other side's turns (`go turn`).
      - **Filtering bots.** `go gen` options for Macondo's filter: plays in
        order of equity, the first to pass taken (a pass if none does);
        a common-word word graph (ECWL, CGL; optionally any two-letter word
        of the game's lexicon), and findability chances (base, per extra
        word formed, long words weighted by how likely their tiles are;
        exchanges a base-chance roll), rolled from the engine's seed. Go
        maps each bot code to those numbers. The engine's bots choose by a
        softmax instead (`softmax`, `longweight`): one roll a turn, the
        findability chances as log weights, each level's temperature and
        long-word weight fitted so that it wins half its games against the
        walk of the same level and bingos as often.
      - **Autoplay's other options** (`SURFACE.md`, Autoplay): the
        no-leave bot and the softmax bot of every turn; oracle reads (the
        engine knows the true leave in its own games); a leave file and a
        pre-endgame table per player (`peg <file>`); the read's `tau`,
        `taucap` and `iterations` passed on; each read's grade in the turn
        log; a custom bot against an engine bot, Go refereeing. Every run
        is seeded (a run given no seed picks one and logs it), each run's
        endgame table per game is a setting of the run, and the callers
        name their sim caps. Quick endgames never prune and have no time
        cap.
      - **Settings as JSON only**: `autoplay` takes a file or the JSON
        itself, with `-set <path>=<value>` overriding a key; the per-key
        flags go (the scripts that used them move to JSON or `-set`). A
        player is a bot code, through Go's table of bot levels, or an
        engine spec passed through for the engine to validate; an unknown
        bot code is an error.
      Check: autoplay games identical to the engine's own static games
      from the same seeds; filter bots choose as Go's filter given the
      same rolls; the new options' games identical to Go's, where Go's
      are seeded.
- [x] **14. Engine ports for the shell.** What the shell asks of the
      engine that it can't do yet:
      - **Two-turn reads**: a read reweighted by the read of the
        opponent's play before (power, least bag), as Macondo's
        `rangefinder.CarryFrom`, also across a withdrawn phony or a pass
        (the opponent holds the same rack; the phony's known tiles are in
        it): `carry <power>` and `carrybag <n>` on `go infer`, `go sim`
        and `go auto`, the earlier position given with `position ...
        earlier <cgp>`.
      - **The sim's rollout log**: Go's YAML records written to a file, so
        `montecarlo/stats` and the notebooks read it.
      - **Word map files**: an engine command that writes `.wmp` files
        (replacing `make_wmp`, `make_all_wmps` and `build-wmp`).
      - **Sim caps**: `cap` unset is 10,000,000; `bestcap` settable
        everywhere.
      - **A read's leaves after it**: `bits` on the summary (Macondo's
        `InfoBits`); each leave's rank, prior, likelihood and whether it
        was measured or imputed; `result leave`, `leaves` and
        `leavetiles` to look up any leave, browse the leaves holding some
        tiles, and each tile's chance of being kept, after `go infer` or a
        sim's read.
      Check: two-turn reads identical to Go's where Go reads them; rollout
      records identical to Go's on one thread; `.wmp` files identical to
      Go's byte for byte.
- [x] **15. The shell, the bots and analysis on the engine.** Every
      `wire` row: the shell's searches (`gen`, `sim`, `infer`, `endgame`,
      `peg`, `explain`, `aiplay`, `speedtest`), `leave` and `winpct`,
      `puzzlegen`, game analysis and `volunteer`, through one persistent
      session (`siuengine`); Lua scripts keep working through the shell's
      commands. Each search option in `shell/specs.go` names the engine
      parameter it becomes, and one function builds the `go` line from
      them; the engine validates the values, the help comes from the same
      table, and only options needing Go's work (known tiles in the
      position, files Go writes, table sizes) have code of their own.
      - **Busy state**: one search at a time, derived from the session's
        search in flight (a `go` or `autoplay` until its `bestmove`,
        `autoplayok` or error); the engine refuses a second search as
        well, and Go's autoplay check-then-start becomes one atomic step.
      - **Table size**: `set endgame-hash`, a size in MB (or a share of
        RAM, turned into a size), a power of two; an old
        `ttable-mem-fraction` counts while it is unset; a size too big for
        the machine is cut for the session.
      - **The NATS bot server** (`bot/`, `cmd/bot`; the macondo-bot
        deployment of liwords). It plays the static bots: HastyBot and
        the filtering levels, classic and WordSmog. Each request's move
        comes from one engine session kept open across requests (`go gen`
        with the bot's filter options); simming bots still go to the
        Lambda. Static moves need nothing but the word graphs: the
        session is started with no word maps and no rack tables, so it
        reads only the lexicons' `.kwg` (and `.kad` for WordSmog) and
        leaves, and stays small and quick to start. Go keeps the rest:
        parsing the request, challenging a phony last play, and building
        the reply. The evaluation requests (each of a player's moves
        against the best by equity: equity lost, missed bingos, star plays)
        come from the engine's move lists, the played move scored with
        `also`. Check: the bot server's tests pass on the engine, and its
        moves match Go's for the same requests (HastyBot exactly; filter
        bots given the same rolls).
      - **Challenge rules** (single, double, void, five-point): Go keeps
        refereeing the game; the engine is told what changes its values.
        Bot codes the engine doesn't play are refused with an error.
      - **The bot Lambda**: the engine's `go gen` when a search fails; no
        Go elite bot.
      - **`volunteer`**: a game that fails its analysis is reported, after
        one retry on a restarted engine, with the failing turn's position;
        heartbeats carry the turn; the volunteer's own thread count.
      - **Everything else**: the `fix` rows of the shell, the bots and the
        config; the `drop` rows removed from the code, the help and the
        specs (with `bin/analyzer-worker` and the lab binaries); the HTTP
        server off unless `MACONDO_SERVE` names an address, reading only
        autoplay logs; every command's help matching its spec.
      Check: the shell's and the bot server's tests pass on the engine;
      the bot server's moves match Go's for the same requests (HastyBot
      exactly; filter bots given the same rolls); games played through
      the shell and autoplay end to end.
- [x] **16. ML.** Feature extraction, `Evaluator` interface, `ort` and
      `triton` backends; the ML bots in autoplay, `mleval`, and
      `mlproducer`'s feature vectors from the engine (its labels are the
      games' own results).
- [x] **17. Install and update.** `SURFACE.md`, Shipping and Install and
      update: the release zips carry `macondo-zig`, cross-compiled for
      Linux, macOS (Intel and Apple Silicon) and Windows, with SHA-256
      checksums; the bot image carries it too. `macondo install` puts the
      binaries in one per-user place and the data in a per-user data
      directory (`data-path` overrides it), and moves an old installation's
      data there on request. `update` downloads the release, checks it,
      runs the new version's `install --replace`, and restarts on request;
      binaries are replaced by renaming, never written over. One Go
      library does this for the shell and, later, the GUI. ONNX Runtime
      isn't shipped: the first time a net runs without Triton, Macondo
      downloads Microsoft's release of it for the system (the wheel on
      PyPI, where Intel Macs are no longer covered), checks it against a
      SHA-256 pinned in Macondo, and keeps its library in the data
      directory (`onnxruntime-lib` overrides it), as it does the models;
      the Linux engine is linked against glibc so it can load it. A
      release started from where it was unpacked (double-clicked) offers
      to install itself and starts the installed copy; each zip has a
      `START-HERE.txt` for its system. Previews are tagged `vX.Y.Z-rc.N`
      and published as pre-releases, which `update` offers only to people
      running a preview; the next stable release is the GUI's (step 19),
      with the terminal program's zips beside it.
      Check: install, update and restart from the previous release on all
      three systems, and a migration from an old layout (done with the
      first two previews; `test/drive/drive.py` drives a clone or a zip
      end to end).
- [ ] **18. Retire the Go reference.** Once the last port that checks
      against Go has landed, Go's answers on the cross-check positions are
      kept as golden files the engine's tests go on checking. Then Go's
      searches (bot move generation, sims, endgame, pre-endgame,
      inference, Go's word maps), `zigcore/crosscheck` and the lab
      binaries are deleted; later changes are checked against an older
      Macondo or MAGPIE. The Go side keeps game records and rules (`game`,
      `board`, `cross_set`, GCG, CGP, lexica), freed of what only the
      searches needed. The engine uses Zig's own sort, `std.Random`
      (ChaCha) and `std.math` instead of `src/gocompat/`, which goes with
      its golden files and `tools/gogolden`. Seeded results change, so the
      tests that pin them are re-baselined in the same step against the
      engine's own results. The filter's walk goes with Go's filter: the
      softmax bots' options are restated in their own terms (equity points
      a level gives up per extra word formed and per long word, and the
      findability slope), converted exactly from the walk's chances and the
      fitted weights, so the bots play the same.
- [ ] **19. GUI.** A desktop app on the same Go library as the shell (game
      records, rules, data and updates), its searches over SIU: Wails
      around a web frontend, starting from the jade prototype. The 3D
      board becomes one package used by the GUI, liwords and `macondo
      render`.
- [ ] **20. WASM build.** `wasm32` with shared memory and a Web Worker pool
      (or the `wasm32-emscripten` target with pthreads; decide at this step),
      postMessage adapter, a demo page. Needs COOP/COEP headers on Woogles.

## Testing

- **Port the Go tests** for each module, including their fixtures in
  `testdata`.
- **Cross-check harness** (Go, in `zigcore/crosscheck`): generates random
  positions with the Go engine, sends them to the Zig binary over SIU and
  compares results. CI runs a quick pass (a case or two per lexicon, in
  `-short` mode, a few minutes); the full cross-checks run locally when a
  step is checked off. The harness is scaffolding for the port: the Go
  engine is to be retired.
- **Golden files:** once a module's port matches Go, its Go results on a
  fixed set of inputs can be written once into golden files (a generator
  in the harness, the files committed with a README) that `zig build test`
  checks without Go. Modules ported from here on (the pre-endgame first)
  start that way, and the live cross-checks move to golden files over
  time, so that retiring the Go engine leaves the tests in place.
- **Every way to reach a board:** a board the engine reaches without
  loading it (moves played on with incremental cross-set updates, a move
  played and taken back, a position loaded with its last move and taken
  back, as inference does) must give the same squares, moves, scores and
  best move as Go's board loaded from scratch (`TestBoardPathsCrossCheck`,
  `-crosscheck.pathgames`, `-crosscheck.takebacks`, using the debug
  commands `play`, `takeback` and `cgp`). Any new way of changing a board
  joins this test.
- **Memory:** unit tests allocate through `std.testing.allocator`, which
  fails a test that leaks or frees twice. Debug and ReleaseSafe builds of
  the engine report leaks at exit, and the cross-check harness fails a test
  whose engine reports one (CI runs it on a ReleaseSafe build). Long
  searches (sims, endgames) also get a soak test that watches the
  process's memory over many runs (`TestSoak`, `-crosscheck.soak <n>`:
  resident anonymous memory must stop growing after warm-up; mapped files
  don't count).
- **Determinism first:** compare single-threaded, fixed-seed results exactly.
  Multithreaded results are compared statistically.
- **Benchmarks:** keep a `zig build bench` with movegen-per-second,
  sim-iterations-per-second and endgame nodes-per-second, and record numbers
  next to Go and MAGPIE on the same machine. For the best-move search, the
  positions come from `TestWritePositions` in the cross-check package, Go
  times them with `BenchmarkStatic` and MAGPIE with
  `bench/magpie_bench.sh`; `zig build bench` can also break the search into
  phases (`BENCH_MODE=phases`) and sample a profile
  (`BENCH_PROFILE=<file>`, read with `llvm-symbolizer --inlining`). Sims
  are timed on the same kind of file (midgame positions): `BENCH_MODE=sim`
  (the second argument is the iterations; BENCH_PLIES, BENCH_THREADS,
  BENCH_BAI, BENCH_RIT), Go's `BenchmarkSim` and `bench/magpie_sim.sh`
  (a driver timing MAGPIE's own commands by wall clock: the sim time
  MAGPIE's CLI prints leaves part of the work out). Pre-endgames:
  `BENCH_MODE=peg` (the second argument is the endgame plies;
  BENCH_THREADS, BENCH_NO_ID, BENCH_MAX_TILES_LEFT).
  `zig build test -Dtsan=true` runs the tests under ThreadSanitizer.

## Zig version policy

- Pin one Zig release (`minimum_zig_version` in `build.zig.zon`, exact
  version in CI). Start on 0.17.x.
- Upgrades are their own PRs: read the release notes, update the adapters
  and `build.zig`, and keep the full test suite and cross-checks passing.
  No feature work in an upgrade PR.

## Borrowing from MAGPIE

MAGPIE (jvc56/MAGPIE, C, GPL) and Macondo share data formats and ideas.
Improvements there can be ported here, keeping attribution in comments. The
Zig core is GPL-3.0 like the rest of Macondo; the WASM build shipped on
Woogles needs its source available.

## Open questions

- WASM threading: the core takes its concurrency from a `std.Io` passed in
  (worker groups, mutexes, events), so the WASM build supplies one: Zig's
  `Io.Threaded` on wasm32 with atomics and shared memory, or an `Io` of our
  own over a Web Worker pool. Which, and on which target, is decided at
  step 20.
- Results too big for `info` lines (heat maps, follow-ups, a pre-endgame's
  orderings) come from SIU's `result` queries after a search, from
  summaries of fixed size kept by the engine, not from files: an interface
  may reach the engine over a network. An endgame result keeps saying
  whether its value is exact (proven: no line behind it stopped short of
  the game's end).
- Should weaker bot levels (`ai/bot/filters.go`) move into the core so bots
  can run in the browser?
- Does the socket bridge belong in the Zig binary (`--listen`) or in a small
  separate proxy?
