# A tour of the Zig core

How the engine is put together and why, for a reader who knows Macondo but
not Zig. `PLAN.md` says what is ported and in what order; `SIU.md` what the
engine says over its protocol. This file says how the code is organized, the
Zig you need to read it, and the choices behind it.

## The Zig you need

Zig is a small language. A few features carry most of this code:

- **Allocators are passed in.** Nothing allocates behind your back: a
  function that needs heap memory takes an `Allocator` (usually named
  `gpa`, "general purpose allocator") and the caller decides where memory
  comes from. Every allocation is freed explicitly. In tests the allocator
  is `std.testing.allocator`, which fails the test if anything leaks or is
  freed twice, so leaks are caught as they are written.
- **Errors are values.** `fn f() Error!T` returns either an error from the
  set `Error` or a `T`. `try x` returns the error to the caller;
  `x catch |err| ...` handles it. There are no exceptions and no hidden
  control flow; an error set lists everything that can go wrong
  (`error{ OutOfMemory, Stopped, ... }`).
- **`defer` and `errdefer`.** `defer gpa.free(buf);` runs when the scope
  ends; `errdefer` only if it ends with an error. This is how cleanup is
  written next to the allocation it undoes.
- **Optionals.** `?T` is a `T` or `null`; `x orelse y` and
  `if (x) |v| ...` unwrap it. Pointers can't be null unless they are `?*T`.
- **Slices and arrays.** `[]T` is a pointer and a length; `[N]T` an array of
  fixed size, a value that is copied on assignment. The board, racks and
  moves are fixed-size arrays, so copying a position is a plain copy, with
  no heap involved.
- **`comptime`.** Code can run at compile time; generic types are functions
  of types: `bai.Runner(Sample)` is the best-arm runner specialized for a
  sim's samples, written once as `fn Runner(comptime Held: type) type`.
- **Tests live beside the code.** A `test "..." { ... }` block in any file
  is a test; `zig build test` runs them all, `-Dtest-filter=...` some.
- **Build modes.** Debug and ReleaseSafe check array bounds, integer
  overflow and null unwraps at run time and stop with a stack trace;
  ReleaseFast drops the checks. Tests run in Debug, timing in ReleaseFast.

## The layers

```
 src/adapter/   main.zig (stdin/stdout), files.zig (reads and maps data files), bench.zig
 src/siu.zig    the protocol: commands in, lines out, searches in the background
 compute        board/ movegen/ equity/ game/ montecarlo/ rangefinder/ endgame/ preendgame/
 src/data/      word graphs, leave values, word maps, rack tables: parsed from bytes
 src/gocompat/  Go's random numbers, sort and math, reproduced bit for bit
```

The rule that shapes it (`CLAUDE.md`): **compute code does no I/O.** Data
comes in as byte slices, allocators are passed in, and searches report
progress through callbacks and stop when a flag is set. Only `src/adapter/`
touches files or the process. That keeps the core usable from a browser
(WASM) unchanged: the adapter there will hand it bytes fetched over the
network instead of read from disk.

`data.Source` is the seam: a small interface (a context pointer and function
pointers, Zig's way of writing an interface) through which the engine asks
for a file's bytes. The native adapter reads files, and maps the big rack
info tables into memory (`std.posix.mmap`) so that gigabytes are used in
place rather than read.

## The data

All formats are read in place from their bytes, without unpacking:

- **KWG** (`data/kwg.zig`): the word graph (a GADDAG), Andy Kurnia's
  format, as Macondo and MAGPIE use it: an array of 32-bit nodes.
- **KLV2** (`data/kwg.zig`): leave values, indexed through a word graph of
  leaves.
- **Word maps** (`data/wmp.zig`, MAGPIE's WMP): for a rack and a length,
  the words its tiles make, found by hashing; they let the best-play search
  skip generating plays that can't win.
- **Rack info tables** (`data/rit.zig`): per full rack, what the search
  works out before looking at the board (leave values, the best exchange,
  which words subracks make). Made once and saved; they make searches
  faster, never different.

## Positions and moves

- `board/board.zig`: the board as fixed arrays of squares, with two
  *views*: one row by row for horizontal plays, one column by column for
  vertical plays (MAGPIE's lanes). Each square carries its cross-set (the
  letters that fit, as a bit mask), cross-score and anchor bits, per
  direction.
- Playing a move brings the cross-sets up to date incrementally, only
  around the tiles placed (`board/cross_set.zig`), with a cache of
  cross-sets keyed by the words beside a square. To take a move back, the
  board keeps a `Journal`: the squares as they were, restored in reverse.
  Searches that play and unplay millions of moves (sims, endgames) never
  recompute the board.
- `board/move.zig`: a `Move` is a small struct (kind, place, direction,
  tiles, score), copied by value. `board/position.zig` is a position from a
  CGP: board, racks, scores, the last move.

## Move generation

`movegen/movegen.zig` generates every move with the GADDAG, as Macondo
does. Searches rarely want every move, so there are faster paths:

- **Shadow** (`movegen/shadow.zig`, from MAGPIE): before generating at an
  anchor, an upper bound on what any play there can score or be worth.
  Anchors are visited best bound first, and generation stops once no bound
  can beat the best play found: the best play without the full list.
- **bestsmall** (`movegen/bestsmall.zig`): the same idea for the endgame's
  greedy playouts, with caches of bounds by lane and rack.
- **Word maps** (`movegen/wmp_movegen.zig`): the words a rack can make, from
  the word map, instead of walking the graph.
- **The best-move memory** (`movegen/carry.zig`): what the last search found
  for a rack, carried to the next turn of a rollout.

Each fast path is checked against the full generation in tests: the same
best move, always.

## Equity, games, sims

- `equity/equity.zig`: static equity (score, leave value, opening,
  pre-endgame and endgame adjustments), Macondo's.
- `game/game.zig`: a game as the sims play it: bag, racks, turns, drawing
  with Go's random numbers so that a seed deals what Go deals.
- `montecarlo/sim.zig`: the sim. A `Sim` owns one `Worker` per thread; each
  worker has its own game copy, move generator and caches, so the workers
  share nothing while they roll out. A plain run gives each worker whole
  iterations; a best-arm run (`montecarlo/bai.zig`) hands out single
  samples and folds them back in a fixed order, so its result is the same
  on any number of threads. `montecarlo/summary.zig` keeps what interfaces
  read afterwards (heat maps, follow-ups...), of a fixed size.
- `rangefinder/infer.zig`: inference. Mini-sims measure how likely the
  opponent's move was with a candidate leave; a model of how sub-leaves
  lift that likelihood imputes the leaves not measured; rounds of
  measurement drawn from the posterior refine it.

## The endgame

`endgame/endgame.zig` is a negamax search with alpha-beta pruning and
iterative deepening, Macondo's with MAGPIE's speedups:

- **Transposition table** (`endgame/ttable.zig`): positions already
  searched, keyed by Zobrist hashes (`endgame/zobrist.zig`). It is shared
  by threads without locks: each entry is written and read as a seqlock (a
  version word checked before and after), so a torn read is detected and
  ignored.
- **Parallel search**: ABDADA (`endgame/abdada.zig`: threads search the
  same tree and skip moves another thread is searching) and PV splitting
  (the root's first move alone, then the rest shared out).
- **Greedy playouts** value the positions where the search stops: each
  side plays its best move until the game ends.
- **Exactness**: the search tracks whether a value rests on any playout. A
  value that doesn't is proven, and the search stops there.
- **Pruned word graph** (`endgame/wordprune.zig`): only the words the
  endgame's tiles can make, so that generation walks a tiny graph.
- **Incremental move lists** (`endgame/pathlists.zig`): a child's moves
  derived from its parent's rather than generated afresh.

### The move "arena" is a stack

Each node of the search generates its moves, searches them, and is done
with them before its parent goes on. So the moves live in one growable
array, `arena: std.ArrayList(SmallMove)`, used as a stack: a node notes the
array's length (`arena_mark`), appends its moves, and on the way out
`defer self.arena.shrinkRetainingCapacity(arena_mark)` drops them. The array
keeps its capacity, so once it has grown to the deepest line no search
allocates again.

This is not Zig's `std.heap.ArenaAllocator`, which frees everything at
once: it can't give back just the last node's moves, so a long search would
grow it without bound, and its memory isn't contiguous for sorting. The one
place the code does use an `ArenaAllocator` is building a word map
(`data/wmp_maker.zig`): many small allocations, all freed together at the
end.

A `SmallMove` packs a move into 16 bytes: its place and tiles in one
64-bit word (`tm`, Macondo's TinyMove encoding), its score and ordering
estimate. Full `Move`s are made only for the line reported.

## The pre-endgame

`preendgame/peg.zig` values every play over every ordering of the unseen
tiles, solving the endgames each ordering leads to, and nested
pre-endgames where tiles remain (Macondo's pessimistic model: the opponent
knows the bag). Orderings that only differ in tiles nobody draws are
counted together, with their multiplicity (from MAGPIE). Threads take
(play, ordering) jobs; idle threads join the long endgames.

## Concurrency

Threads come in as a `std.Io` (worker groups, mutexes, events), the only
thing the compute code gets from outside, so that a WASM build can supply
its own. The patterns, and what they protect:

- **Workers own their state.** A sim's workers, the pre-endgame's threads
  and the endgame's helpers each have their own board, generator and
  caches; what they share is read-only during the search, or atomic.
- **Hand-offs are locked.** Where one thread reads what another writes
  (a progress report reading a sim's statistics, the best-arm runner
  folding samples), a `std.Io.Mutex` guards both sides. One rule learned
  the hard way: a progress report must not merge statistics the run keeps
  elsewhere, and a pointer to a runner must be cleared under the same lock
  the readers take, before the runner goes away.
- **Stopping is an atomic flag** (`std.atomic.Value(bool)`), checked in the
  search loops: `stop`, time limits and `quit` all set it.
- **The protocol adapter** (`siu.zig`) runs each search in the background:
  the command loop keeps reading (`stop`, `isready`), and the search's
  thread writes its lines under the output lock.

## Matching Go exactly

The port is checked against Macondo's Go code: on one thread with the same
seed, the same numbers. That takes care in places a port would normally not
care about:

- `src/gocompat/`: Go's ChaCha8 and `math/rand` generators, its `sort.Slice`
  (not stable: the order of equal elements is part of the result), and
  `math` functions that Go computes differently from Zig's (`Log`, `Lgamma`),
  reproduced and checked against golden files written by Go.
- Floats are printed as the shortest decimal that reads back as the same
  64-bit float (`{d}`), so comparisons can be exact.
- Golden files of the Go engine's answers (`src/golden/testdata`, and the
  pre-endgames') are checked by `zig build test`; Macondo's Go cross-checks
  compared with Go's answers over SIU until the Go engine was removed.
  Where the Zig engine is faster by searching differently (MAGPIE's
  ordering, sure bounds), options turn the differences off so the search
  can be compared node for node.

Once Go is retired (`PLAN.md` step 18), the Go-exact code goes and the
engine uses Zig's own generator and sort.

## Reading order

1. `src/data/tiles.zig` (machine letters, racks), `src/board/board.zig`,
   `src/board/move.zig`: the vocabulary.
2. `src/movegen/movegen.zig`: the GADDAG generator, then `shadow.zig`.
3. `src/equity/equity.zig`, `src/game/game.zig`.
4. `src/montecarlo/sim.zig` and `bai.zig`.
5. `src/endgame/endgame.zig`, from `solve` down to `negamax`.
6. `src/siu.zig`: how a command becomes a search and its lines.

Run `zig build test -Dtest-filter="<name>"` on a test near what you are
reading; the tests are short examples of each piece in use.
