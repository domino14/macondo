# Engine decisions

Why the engine works the way it does where the choice wasn't obvious: what
was measured, what was chosen, and what was left out. SIU.md says what the
commands do; this file says why. Each section names the code it is about.

Keeping it current:

- A change to a behavior described here updates this file in the same
  commit, with the new measurement if the reason was one.
- The **Numbers** tables are checked by tests (`src/decisions.zig`,
  `cmd/lambda`, `gameanalysis`). Change a constant without its row here
  and a test fails.
- Write it for a reader who wasn't there: no dates, machine names or
  plans. Measurements say what was measured, on what, and how many.
- Say which numbers were measured and which were only chosen, so that a
  chosen one is known to be open to a measurement.

## Sims: endgame leaves

`src/montecarlo/sim.zig`. A rollout that empties the bag (from a position
with at most `leafbag` tiles in it) stops there, and the endgame is scored
by a search instead of by playing static moves to the end.

Ported from the Go engine's sims, which chose 2 plies, a 60-point
margin (now 100, measured: below) and 1 or 2 in the bag; those were
chosen, not measured. What
was measured there: static moves name the wrong winner in about one
close endgame in twelve, and a bot searching its sims' endgames with 2
in the bag beat one that didn't by about 0.6 points of win % (two sets of
positions, 51.09 ± 0.99 and 50.41 ± 0.64), its decisions taking about 3.7
times as long.

- **The search is result-only.** It looks for who wins (a window of -1 to
  1 around a tie), 2 plies deep, then plays the rest out greedily. The
  winner is exact; the size of the final spread is an estimate, which the
  rollout's equity uses.
- **A losing side's move is the one its ordering puts first.** Where
  the player to move loses whatever they play, every move fails low and
  its value is only an upper bound; the highest of those is no better a
  move than the others, and is often a pass, whose subtree cuts off
  soonest. Such a node's move, in the line and in the table, is the first
  one searched, and the root keeps its order rather than sorting by those
  bounds. The values don't change, so neither do the winners or the
  spreads, but the lines do, and the rollouts follow them: the replies,
  heat maps and per-ply scores the sim reports. In Woogles game
  8uqr76g6p2, CANN (below), passes were 11.9% of the replies the sim
  listed, though none of the 64 endgames' full searches passes; after,
  none, and the replies averaged 35.0 points instead of 18.2. The time
  was the same (3.6 s against 3.7 s, 8 threads).
- **Only close endgames are searched.** Those where the player on turn
  leads or trails by more than 100 are taken as decided and played out.
  It was 60, which a bingo and the tiles left on the other rack can make
  up: played out greedily, nobody blocks the bingo, so a play that never
  wins could be credited with wins, and enumerated, called exact. Four
  such plays from real games, with 1 or 2 in the bag, had 8.3 to 25% at
  60 points and have 0% at 100; solving the endgame for every rack the
  opponent could hold finds no win in any of them. The errors go both
  ways, and average out to about none.

  Measured on 98 positions from bot games (14 for each of 1 to 7 in the
  bag; 10 candidates, 500 iterations of 10 plies, `leafbag 7 leafenum
  1000`, 14 threads), against the same sims with every endgame searched
  (so not against perfect play):

  | Margin | Time | Mean win % error | Largest | Off by over 5 |
  |---|---|---|---|---|
  | 60 | 76 s | 0.37 | 38.4 | 6 of 980 plays |
  | 80 | 98 s | 0.23 | 6.4 | 1 |
  | 100 | 130 s | 0.19 | 1.8 | 0 |
  | 150 | 195 s | 0.20 | 2.3 | 0 |
  | none | 248 s | | | |

  The 0.2 left at 100 is likely the run-to-run difference of sims with
  leaves, as 150 does no better. With the app's settings (100
  candidates, best-arm at 99%, 10 plies) the same positions took a
  median of 2.8 s against 1.1 s at 60, and a mean of 7.2 s against
  4.1 s; the longest 64 s against 45 s. Not measured: what it does to a
  bot's play, whose timed turns pay for it in rollouts.
- **A search is bounded by positions, not time:** it stops at a million
  positions and keeps the deepest depth it finished (deepening one depth
  at a time). A count doesn't depend on the machine's speed (Go stopped
  a search at 100 ms). The million is chosen, not measured: at the
  half-million positions a second one thread searches a 7-tile endgame,
  about 2 s. Deepening
  is built in, not an option: without it, searches took about twice as
  long, as each depth orders the next one's moves.
- **One store of results per sim**, shared by its threads under a mutex:
  the rollouts meet the same few endgames, each searched once. A lookup
  copies the line out while it holds the lock, since another thread's
  store can move the buffer. Two threads missing the same endgame at once
  both search it; the second result is dropped. On 16 threads this cut
  searches 3 to 4 times but time only 11%: the shared table (below)
  already made a repeat cheap.
- **Sims with leaves aren't reproducible.** The searches share the
  engine's endgame table, kept from sim to sim. What the table already
  holds decides the spread's estimate and whether a search reaches its
  position limit, so results differ a little from run to run and by
  thread count. Making them reproducible would need a table per search.

### Enumerated endgames

A candidate play that empties the bag is scored by every endgame it can
lead to rather than by the endgames its rollouts happen to meet
(`leafenum`, the most endgames a play may have), if a first round of
rollouts leaves it in the running.

- **The endgames** are the distinct racks of 7 the opponent can hold from
  the unseen tiles (the player draws the rest), each weighted by how
  likely the sim's deal makes it: at random, from the opponent's known
  tiles, or from an inference's leaves. Repeated letters merge racks:
  three in the bag with 10 unseen is 120 deals, but 64 endgames when
  three of the unseen tiles are R.
- **At most 1000 endgames a play** (the analyzer's and app's
  `leafenum`); a play with more is sampled. Chosen, not measured: with n
  in the bag there are at most C(n+7, 7) endgames (8, 36, 120, 330, 792
  for 1 to 5; 1716 and 3432 for 6 and 7), so every play that empties a
  bag of 5 or fewer is enumerated, and one that empties 6 or 7 only when
  repeated letters bring it under 1000. What the cap really does is
  bound a play's work at 1000 searches.
- **Two plies first, four for the close ones.** Every endgame is searched
  2 plies; one that ends within 25 points either way is searched again 4
  plies deep. Endgames past the 100-point margin are played out greedily.
  Most of the time goes to the 4-ply searches (about 20 times a 2-ply
  search of a 7-tile endgame), so the 25-point margin is the knob.
- **The play's numbers are exact** for the depth: no sampling error. Its
  rollouts still each meet one of its endgames and follow that
  endgame's line, so the per-ply details keep working.
- **Only the plays still in the running.** The rollouts start first: a
  best-arm sim's minimum samples (128 a play), a plain sim's first 128
  iterations, with 2-ply endgame searches as usual. Then the plays that
  empty the bag whose win % is within 3 standard errors of the leader's
  (a play given with `also`, such as the analyzer's played move,
  always) are enumerated, best first, and the run goes on. With 100
  candidates there can be tens of thousands of endgames otherwise,
  most of them of plays far behind.
- **The first round isn't wasted.** An enumerated play's first-round
  samples are drawn again (the same deals, now meeting its enumerated
  endgames, which takes no search), so its statistics are as if it had
  been enumerated from the start; a test checks that a best-arm run ends
  exactly as one that enumerated first. The other plays keep their
  samples. Rollout summaries and logs keep the rollouts as they were
  played.
- **Time:** with a `movetime`, the first round gets at most a quarter of
  it and enumeration runs until half of it, so that the rollouts (which
  every play needs, including those that don't empty the bag) get the
  rest. A first round cut short before every play has 8 rollouts ranks
  nothing: every play that empties the bag is queued, in the candidates'
  (static equity) order. A play whose endgames weren't all searched by
  half the time is sampled as before, and the endgames it did search
  aren't lost: each is kept in the sim's leaf store as it's searched, so
  that play's rollouts read the ones they meet instead of searching them
  again (unless a first-round search of the same endgame got there
  first). Without a `movetime` it runs to the end. The quarter and half
  are chosen, not measured.

Measured on 36 positions with 1 to 3 in the bag (10 candidates,
best-arm at 99%, 16 threads, a fresh engine for each run so no table
was warm), against the same plays' endgames searched 25 plies deep. Win %
error is the mean error on the plays that empty the bag.

| Leaves | Time | Win % error | Top play right |
|---|---|---|---|
| 2-ply, sampled | 1.0× | 1.77 | 28/36 |
| 2-ply, enumerated | 1.0× | 1.52 | 31/36 |
| 4-ply where within 10, enumerated | 2.5× | 0.42 | 33/36 |
| 4-ply where within 25, enumerated | 3.4× | 0.30 | 35/36 |
| 4-ply, sampled | 5× | 0.82 | 27/36 |

- Depth does about half the work; enumeration removes most of the rest.
  At 2 plies it costs the same as sampling, and enumeration that deepens
  only the close endgames took two thirds of sampled 4-ply's time.
- With 4 to 7 in the bag (12 positions each, same settings) the sims
  took the same time with enumeration as without: few candidates empty
  a bag that full (no position with 6 in it had one), and the endgames
  after a bingo were mostly past the margin, then 60 points, played out in
  microseconds (a bag of 7: 856 endgames in 0.3 s). The longest
  enumeration was 2.9 s, with 5 in the bag. The worst case is a close
  game where several plays empty a full bag: up to 1000 4-ply searches
  a play (about 100 ms each on one thread), tens of seconds on 16
  threads. That case wasn't among the positions measured.
- The case that started it: Woogles game 8uqr76g6p2, CANN with three in
  the bag. Its one tied endgame needs a setup play at the third ply, so
  2-ply searches called CANN a sure win; 4-ply enumeration gives 98.75%.

The 3 standard errors, measured on the 27 of 60 positions (1 to 5 in the
bag, 10 candidates) with at least two plays that empty the bag, 5 seeds
each: 128 rollouts a play with 2-ply endgame searches, against the
plays' endgames searched 25 plies deep.

| Standard errors | Runs leaving out the best play that empties the bag | Its plays enumerated |
|---|---|---|
| 1 | 4 of 135 | 70% |
| 2 | 4 of 135 | 74% |
| 3 | 0 of 135 | 78% |
| 4 | 0 of 135 | 81% |

The 4 misses were one position where the leader, which doesn't empty
the bag, wins 12.3% and the play left out 3.3%: they cost nothing.

Enumerating only the plays in the running, against enumerating them all
before the rollouts (same settings as above, 4-ply within 25):

| Positions | Candidates | Time | Endgames searched | Same top play |
|---|---|---|---|---|
| 60, 1 to 5 in the bag | 10 | 0.88× | 0.77× | 60/60 |
| 36, 1 to 3 in the bag | 100 | 0.70× | 0.46× | 36/36 |

- On the plays within 2 points of the best the win % error is the same
  (0.033). The plays left out are sampled like any play that doesn't
  empty the bag, and the further behind, the fewer rollouts the
  best-arm sim gives them: the error on plays 2 to 10 points behind went
  from 0.19 to 0.43, on those more than 10 behind from 1.0 to 4.1.
- The worst case is still a decided game: when every play wins, every
  play that empties the bag is within 3 errors of the leader, and all
  are enumerated (66 of 69 in one position, 54 s, as before).

Who uses it: the game analyzer and the app's sims (`leafenum 1000`). The
bots don't (the Lambda's line is commented out) until a match says the
time taken from the rollouts is worth it.

### Numbers

| Constant | Value | Meaning |
|---|---|---|
| `leaf_max_bag` | 2 | The engine's default `leafbag`; the analyzer and app use 7 |
| `leaf_plies` | 2 | Depth of a sampled leaf's search |
| `leaf_default_margin` | 100 | Endgames further apart are played out |
| `leaf_node_limit` | 1000000 | Positions a leaf search may visit |
| `leaf_enum_plies` | 4 | Depth of a close enumerated endgame |
| `leaf_enum_default_close` | 25 | What counts as close |
| `enum_contention_z` | 3 | Standard errors from the leader a play may be and be enumerated |
| `enum_first_round` | 128 | A plain sim's first round, in iterations |
| `enum_min_ranked` | 8 | Fewer first-round rollouts rank nothing |
| `analyzerLeafEnum` | 1000 | The analyzer's `leafenum` (the app's too) |

## Sims: the best-arm pick

A sim with a stopping confidence (`stopcondition`: the shell's `sim
-stop`, the app's default, the elite bot's) is a best-arm search, and it
ranks plays by a reward, not by win % alone (`baiReward`):

    reward = (win + 0.1 × σ(final spread / 100)) / 1.1

`win` is a rollout's win probability, `final spread` the spread it leads
to (the starting spread plus the rollout's equity) and σ the logistic
function (`default_bai_spread_weight`, `bai_spread_scale`).

- **Why a spread term.** In a decided game every play wins (or loses)
  about as often, and win probability can't tell them apart: the term
  ranks them by margin. Between plays whose win % the sim can't separate,
  it breaks the near-tie the same way. Near an even game one point of win
  % is worth about 40 points of final spread (50 at ±100, 95 at ±200), so
  it decides only between plays within a fraction of a point.
- **The pick goes first** (`Sim.ranked`); the other plays follow by win
  %, then equity. So the first play can show a slightly lower win % than
  the next, also after a run whose budget ended it before it preferred
  any play, when every play has the same rollouts. The explainer is told
  so (`PositionFacts.BestArm`).
- **The weight trades a sliver of win % for equity.** Measured on 1,195
  NWL23 positions where the elite bot sims (from 60 HastyBot games, the
  opponent's rack unseen), each simmed at weights 0, 0.1 and 0.5 on the
  same seed (2 plies, 15 candidates, 99%, cap 1000, bag cycling); where
  the pick changed, the picks alone simmed again, 20,000 rollouts each,
  by win % alone. Against 0, a weight of 0.1 changes the pick in 4.5% of
  positions, at −0.031 ± 0.010 win % and +7.3 ± 1.1 equity a change:
  over every sim turn, −0.0014 win % and +0.33 equity, so about 3 points
  of equity a game for one game in 7,000. 0.5 changes 6.5% of picks, at
  four times the win % (−0.0055 a sim turn) for a third more equity
  (+0.45). A match can't measure a cost that size. 0.1 came over from
  Go's best-arm sims; MAGPIE's sims use the same reward, with a default
  weight of 0.5.
- A sim without a stopping confidence ranks by win %, then equity, and
  has no pick.

| Constant | Value | |
|---|---|---|
| `default_bai_spread_weight` | 0.1 | The spread term's weight (win probability's is 1) |
| `bai_spread_scale` | 100 | The spread the sigmoid is scaled by |

## Pre-endgames: the practical model

`go peg model practical` (`src/preendgame/practical.zig`) has both sides
solve the pre-endgame from what they can see.

- **Ties are equally likely**, rather than going to the better spread:
  people can't work out spread at the board either, and it would need
  full-window endgames at every turn. So an ordering's result is the
  average over the tied plays, not the worst (the pessimistic model) nor
  the first (MAGPIE's rational mode).
- **No conclusions from plays.** Every ordering a player can't tell apart
  stays equally likely, whatever the other side's plays suggest. Reading
  them would make each side's choice depend on the other's.
- **One solve for each information state**, kept for the solve: a player's
  choice depends on their rack, the board and what is unseen, not on the
  ordering. After a one-tile play with three in the bag, the opponent has
  at most 120 racks for 720 orderings, and each state's values for every
  ordering serve all the orderings it can't tell apart.
- **Every later turn is solved** (`nested` is the pessimistic model's). A
  turn estimated by score plus leave would give the opponent a play they
  didn't choose, the one thing this model is for.

## Time limits

- **The engine keeps to `movetime`.** Searches check their stop flag as
  they go, a rollout's endgame search included: stopped, it gives up at
  once rather than at its position limit (seconds on a slow machine),
  and keeps nothing. Measured: `go auto movetime 2000` on 4 threads over 84 positions with 1 to 7 in the bag,
  pre-endgames and sims with endgame leaves included, ended at most
  0.25 s late. Those positions had no last move, so no read of the
  opponent: the read stops between its mini-sims (not between batches
  of 64, which once took 12 to 17 s for a read given half a second, on
  one or two cores without a word map) and keeps those it measured; a
  read then ends at most one mini-sim late (about 0.3 s in that case).
  On two cores without a word map, a bot's whole game through the
  Lambda's code, 12 pre-endgames and 12 sims with 2 in the bag (endgame
  leaves on) all ended within 0.1 s of their limits.
- **A sim that runs out of time** before telling the best play apart
  plays its leader: the play with the highest mean reward (mostly win
  %) so far. Rollouts are dealt to the plays in rounds, so their counts
  are close when it stops: a short turn makes a noisier choice, never a
  missing one. A play enumeration finished keeps its exact numbers.
  Stopped during its first round, a sim enumerates nothing.
- **A sim's read gets at most half its `movetime`**, whatever the read's
  own budget and time. The limit runs from the start of the read, and a
  read that used it all left a sim of no rollouts, with 0 for every win %
  and equity (issue 811: 15 s, all of it spent on 500 mini-sims). The
  enumeration's half and its first round's quarter are of the time the
  read leaves.
- **An endgame that runs out of time** in `go auto` plays the deepest
  depth it finished: the bot's endgames and pre-endgames deepen (`id`),
  two plies at a time after the first. At `depth` alone a search stopped before it finishes
  has no move, and its bestmove is a pass. Measured on a 13-ply BestBot
  endgame from Woogles, 4 threads: the full depth took 7.7 s, so with
  5 s it passed; deepening, it played its depth 1 move at 50 ms, depth 3
  at 500 ms and depth 7 at 5 s. Of 787 BestBot endgames in two weeks,
  26 had under 20 s.
- **The bot's endgame is twice the tiles on both racks deep**, at most
  25: lines with passes and one-tile plays are searched to the end too,
  and deepening stops at the first depth whose value is exact, so the
  depth past it costs nothing. Measured on 30 BestBot endgames from
  Woogles (the 8 slowest of two weeks and 22 others), 20 s each on 4
  threads: against the tiles on both racks less one, a mean of 1.71 s
  against 1.65 s (median 0.05 s both), 22 exact results against 20,
  and the same move in 28 (the other two tied).
- **The bot's pre-endgame searches its endgames at their depth alone**
  (no `endgameid`): an endgame the movetime stops is thrown away either
  way, so deepening them only changes the time. Measured on 40 BestBot
  pre-endgames from Woogles (one in the bag), 4 threads, each at most
  60 s: of the 26 both finished, 423 s against 450 s deepened, faster in
  18; of the 14 the movetime stopped, one depth deeper in one and the
  same depth in the others; the same move in all 40.
- **The game analyzer has no time limit** on its sims: they stop when
  the best play is clear at 99% or at the rollout cap, or when the user
  cancels. The volunteer's heartbeats keep the job while it runs.
- **The bot Lambda** (`cmd/lambda`) gives a turn its share of the bot's
  clock, at most 180 s, and never more than the Lambda's own deadline
  less 25 s. The 25 s cover the engine overrunning (stopped 5 s past
  the limit, given up on 5 s later), the static move it falls back on (on
  a new engine if the old one died), and sending the move. The 5 s and 25
  s are chosen: 5 s is twenty times the longest overrun measured, and 25
  s leaves 15 s for the fallback and the send. The deadline
  comes with the request, so this holds whatever timeout the Lambda is
  deployed with. The share (`ai/bot.TurnShare`) is the clock less 5 s
  over the turns the bot has left, estimated at 4.25 tiles a turn and
  half the tiles still to be drawn.

### Numbers

| Constant | Value | Meaning |
|---|---|---|
| `default_auto_ms` | 180000 | `go auto`'s turn when no `movetime` is given |
| `HardTimeLimit` | 180 | The Lambda's longest turn, in seconds |
| `lambdaReserve` | 25s | The Lambda's time no search gets |
| `zigStopGrace` | 5s | Past the limit before `stop`, then before giving up |

## Concurrency

Compute code gets threads only through the `std.Io` it is given (a WASM
build supplies its own), and shares state only under a lock, through
atomics, or across an await.

- **Who locks what.** A sim's statistics: `stats_mutex`, which a progress
  report holds while it reads the plays; each worker's own: its `mutex`.
  The leaf store: `leaf_mutex`. The engine's output: `out_mutex`. Locks
  are taken in one order (`stats_mutex`, then a runner's or worker's,
  then a log's). The one held across an await is the output lock, while
  the engine waits for a search that has finished writing.
- **Results cross threads at awaits.** A task's results are read after
  its group or future is awaited, never polled, except progress, which
  reads atomics or takes the lock the writer holds. Counters a thread
  keeps for itself (an endgame helper's node count) are summed only
  after it has stopped.
- **Labels from flags.** Whether a search was stopped by `stop` or by its
  time comes from `requested`, which `stop` sets before the stop flag
  and which nothing else sets, so no other flag has to cross threads.
- **Pre-endgames share what is left** (`peg.Solver.help`, and
  `practical.Run.loop` for the practical model). Plays are handed out
  whole, and they take very different times: a pass, or a play that leaves
  tiles in the bag, has every reply to try. A thread that finds no play
  left takes replies from a loop another thread is in (the practical
  model: plays from a state another is solving), the one nearest the root
  first. A reply that beats us stops the others on the same loop. Measured
  on 16 threads, 2 plies: a solve with one tile in the bag whose pass took
  most of the time, 29 s to 10 s; with three in the bag, 43 s to 21 s; one
  one-tile play alone, 63 s to 50 s. The results are the same; a few more
  endgames are searched, those begun before a reply that beats us is
  found.
- **The endgame table is lockless** (`src/endgame/ttable.zig`). An entry
  is two words, the second the best move. The first is stored XORed
  with the second (Hyatt's lockless hashing): a read of words from two
  different stores (two threads storing to one slot at once, a store
  under way, reads seen out of order on ARM) unXORs to a stray key and
  isn't found. Without it, a slot could end up holding one position's
  value with another's move (harmless to values, as the move only orders
  the search). Measured on the 86
  golden endgames: on one thread, 4 plies, the same value, move and node
  count for every one, in the same time; on 16 threads, 6 plies, the same
  values and the same time (29.5 s against 29.8 to 31.1); and sims with
  endgame leaves on 16 threads took the same time with the same results.
- **Checking.** `zig build test -Dtsan=true` runs the tests under
  ThreadSanitizer (the full suite takes over an hour; filter it).
  Suppress `race:heap.SafeAllocator` (in a file named by `TSAN_OPTIONS=
  suppressions=<file>`): Zig makes the mremap call itself, so the
  sanitizer doesn't see the kernel hand one thread's freed address to
  another. Tests that time a search (a 100 ms `movetime`) fail under the
  sanitizer's slowdown.

## The browser build

`zig build wasm` makes the engine for the browser (`src/adapter/wasm.zig`,
run by `web/engine.js`); the analysis board (`gui/web`) runs it.

- **wasm32-wasi with wasi-threads, Zig's own `Io.Threaded`.** The engine
  takes its threads from the `std.Io` it is given, and Zig's threaded one
  works on WASI with shared memory, but its threads need an allocator for
  their stacks that the standard library's copy doesn't pass, so the
  adapter has its own copy (`wasm_threaded.zig`, one change). No
  Emscripten: nothing but the adapter knows it is in a browser.
- **A pool of workers made up front.** `thread-spawn` hands a thread to
  an idle Web Worker the page made at the start, through a shared control
  array: a worker made on demand starts only once its maker's event loop
  runs, and the maker may be blocked waiting for it. Each worker keeps the
  thread it gets (Io.Threaded's pool keeps its threads), so the pool is
  the search threads and one for the search in the background.
- **Output in order.** Lines come from whichever worker writes them (the
  command's, a search's), each piece numbered from a shared counter; the
  page puts them back in order. Messages from different workers can
  arrive out of order.
- **Data by synchronous requests.** The engine reads a file while a
  command runs; a worker may make a synchronous XMLHttpRequest, so data
  files are fetched when first needed, only the lexicon the game uses.
- **Its own allocator** (`wasm_alloc.zig`): small blocks in power-of-two
  classes, big ones in exact runs of 64 KB pages reused first-fit, all
  under one lock. WebAssembly memory never shrinks; rounding big blocks
  to powers of two (as Zig's BrkAllocator does) doubled a 256 MB endgame
  table and ran a 2 GB page out of memory.
- **All the memory at the start.** The allocator takes the whole budget
  when the engine starts and hands it out from there; it never grows the
  memory while threads run. V8 traps a thread that touches memory
  another thread has just grown: searches of six threads or more lost
  threads to traps, then hung or crawled waiting for them (the endgame
  below took 18.8 s in Chrome). Memory taken but not written costs
  nothing; the memory the engine reports is what it has handed out.
- **Thread stacks below their blocks.** Zig's WASI threads start with
  their stack pointer at the bottom of the stack they allocate, and
  WebAssembly stacks grow down: a thread had the 64 KB guard page under
  it, then wrote over the block allocated before its own. The adapter's
  copy of `Io.Threaded` gives `std.Thread.spawn` an allocator that puts
  each thread's 2 MB stack below its block, where it grows.
- **A trapped thread ends the engine.** The page drops the engine's
  workers and ends its output, as a process's ends when it dies, and the
  app starts a new engine for its next search.
- **64-bit atomics by inline assembly** (`src/atomic.zig`): Zig takes
  atomics of 32 bits at most on wasm32, though WebAssembly has 64-bit ones.
- **Memory by device.** The page reserves the memory up front, less after
  each refusal (as lichess does), 2 GB on a desktop and 768 MB on a phone
  (384 MB where the browser says it has 2 GB or less), and the engine is
  told its budget, so a word map is made only where it fits: the 384 MB
  devices go without. The word map is made in the browser (the site
  doesn't serve one): about a second for NWL23 at 120 MB, for sims five
  times faster. Phones get four threads at most and a 32 MB endgame
  table; no rack tables anywhere.

### Numbers

Chromium 159 against the native engine (ReleaseFast, built for the
machine) on one machine (16 cores), alike in everything else: the same
threads, the default 256 MB endgame table, the word map read from the
same file, a fresh engine for each. Node's V8 gives the same numbers.

| Search | Browser | Native | Native ÷ browser |
| --- | --- | --- | --- |
| Opening sim, 4 s (NWL23), iterations per play, 1 thread | 7,285 | 10,052 | 1.38 |
| The same, 15 threads | 62,574 | 91,616 | 1.46 |
| The same, 15 threads, no word map | 11,792 | | |
| Golden endgame 1 (NWL20), depth 25, exact, 15 threads | 5.9 s, 182M nodes | 4.6 s, 181M nodes | 1.28 |

- What is left is V8's code against LLVM's: a native build for the
  plainest x86-64 sims 9,830 iterations, nearly as fast, and a wasm build
  with every feature Chromium has (multivalue, tail calls, relaxed SIMD)
  no faster.
- A browser that checks every memory access (V8 without its trap
  handler, as Flatpak's Chrome runs) is slower again: 5,585 and 44,000
  iterations, 7.0 s for the endgame.

## Leaves by census

`zig build census` (`src/census/`) is MAGPIE's census, itself a port of
Andy Kurnia's in wolges: each leave valued exactly on each of a few
hundred or thousand self-play boards, against the leaves of the
generation before, averaged over the boards.

- **MAGPIE's numbers, board by board.** On MAGPIE's five CSW21 test
  positions, with the same word graph and leaves, the play scores and
  every leave's value on the board, from leaves of zero and from CSW21's,
  are MAGPIE's exactly (`bench/magpie_census.sh`, checked by a test).
  Values are thousandths of a point, rounded where MAGPIE rounds, and the
  switch between pushing racks into their subracks and the superset sum
  is MAGPIE's: the two give the same sums but for the order of their
  additions.
- **The boards are this engine's games.** A run's boards come from its
  seed and their numbers alone, so a run is the same on any number of
  threads, but they aren't MAGPIE's boards for the same seed: its games
  draw with its own random numbers. Board sampling moves the first
  generation's baseline by about half a point either way (NWL23, 256
  boards: 39.68 and 40.52 for MAGPIE's seeds 1 and 2, 40.71 and 40.12
  for this engine's).
- **The play scores come from the move generator** (its census mode),
  not a second word-graph search, so they can't disagree with the moves
  the engine plays; a test checks them against its full move lists.
- **No scatter.** MAGPIE fills each rack's best by scattering each
  played group's score onto the racks that hold it; this engine searches
  each rack's splits, which gives the same values more slowly. On NWL23,
  4x256 from leaves of zero, 8 threads, timed with other work on the
  machine (a rough ratio, not a benchmark): 160 s against MAGPIE's 97 s,
  the first generation alike (17.7 s and 16.3 s), each later one 46 s
  against about 25 s. Porting the scatter is the way to close it.
- **Left out:** MAGPIE's rack value table (`.rvt`) and its table-only
  mode (the engine reads no such table), and its opening census, which
  only its inference uses.

Strength, HastyBot with each leave file against HastyBot with NWL23's
own leaves, 100,000 game pairs (seats swapped, a paired bag), NWL23:

| Leaves | Wins (95%) | Spread a game |
| --- | --- | --- |
| This engine's census, 4x256 from leaves of zero | 49.88% ± 0.14 | −0.41 ± 0.23 |
| MAGPIE's census, the same recipe | 49.89% ± 0.14 | −0.28 ± 0.23 |
| This engine's census blended half and half with NWL23's (`census blend`) | 50.04% ± 0.11 | −0.09 ± 0.18 |

The two censuses are as strong as each other, and a little weaker than
the self-play leaves NWL23 ships with; the blend is even with them.

### Numbers

| Constant | Value | Source |
| --- | --- | --- |
| `superset_sum_pool_min` | 36 | Chosen: wolges's crossover on English, as MAGPIE has it |

## Measuring speed

- **A fresh engine for each configuration.** The engine keeps its
  endgame table between `go`s, so configurations timed one after another
  in one engine inherit each other's work. Doing that once made the
  shared leaf store look 3 to 4 times faster when it was 11%.
- **Nothing else running** on the machine, builds included.
- **Optimized builds** (`-Doptimize=ReleaseFast`); a plain `zig build`
  is a debug build, several times slower.
