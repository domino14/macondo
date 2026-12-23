# OMGNums: where it stands

A solver for OMGNums, the crossword game of equations, built in this
repository's Zig engine. This page says what's done, how to run it and
what's next. The rules are in [RULES.md](RULES.md); how the engine plays
them, with measurements, is in [DESIGN.md](DESIGN.md).

## What's done

All of it lives in `zigcore/src/omgnums/`, apart from the engine
(nothing in it imports the rest of `zigcore` yet, and nothing outside
imports it but `root.zig`, for the tests).

| File | What |
|---|---|
| `tiles.zig` | The 26 faces (0–20, `+ - × ÷ =`), the 29 rack tiles (with the blank and the `+/-` and `×/÷` choice tiles), the 100-tile distribution and values, rack size 8, bingo 40, and the text form used in tests |
| `layout.zig` | The board's premium squares |
| `equation.zig` | Whether a line is a valid equation: a plain reading of RULES.md, exact fractions |
| `refgen.zig` | The reference move generator: every placement, every arrangement, every meaning of every blank and choice tile. Slow on purpose; the oracle |
| `move.zig` | Boards, moves, `apply` |
| `parse.zig` | Reading a line a tile at a time with its arithmetic, for the fast generator; and a blank left unknown and solved for |
| `movegen.zig` | The fast move generator, and `bestMoves`: the best `k` plays by equity, by score bounds on each start square |
| `leave.zig` | The heuristic leave (DESIGN.md's table, `Weights`), a census's table of leaves (`Table`, by `rank`), and the endgame leave (kept tiles count twice against you); leaves and equity in thousandths of a point (`scale`) |
| `fit.zig` | A linear model fitted to a census's leaves, for the leaves it didn't value (`fit`, `fill`) |
| `klv.zig` | Leaves as KLV2, the engine's leave format, a tile kind's machine letter its place in `data/letterdistributions/omgnums` |
| `census.zig` | Leaves by census, sampling racks (`generation`); the exact census's play scores, for measuring (`PlayScores`) |
| `autoplay.zig` | Self-play between two copies of the bot; a game record with the board; `Summary`, what many games add up to |
| `omgnums.zig` | The module |
| `../adapter/omgnums.zig` | The self-play program, `zig build omgnums`: many games on every core, or one game's record |

Also:

- `omgnums/games/selfplay-2026.txt`: one self-play game's record (seed
  2026, P1 542, P2 264). The repository ignores SVGs, so draw its board
  with the tool below.
- `omgnums/tools/board_svg.py`: draws a record's board as SVG.

### The rules implemented

Everything in RULES.md, with what we settled: equation grammar (signs
only at the start of a side, no two operators together, no leading
zeros, no `-0`, at most 3 digits, a 10–20 tile touches no other number),
exact fractions, `×÷` before `+-`, division by zero invalid, chained
`=`; cross lines and hooks checked and scored as in Scrabble (parallel
plays fall out: a 2-tile line is never an equation); the star triples
its tile; premiums only when first covered; bingo 40 for all 8 tiles.

Exchanges, as the rules say: any number of tiles (1 to 8), only with 5
or more in the bag and never more than it holds; the new tiles are
drawn before the old go back; an
exchange is a scoreless turn. The game ends when a player goes out with
the bag empty (they gain twice the other's rack) or after six scoreless
turns in a row, passes and exchanges both (each loses their own rack's
value), but not while the board is empty. Challenges aren't in: the bot only makes valid plays.

The bot: the best play by equity (score plus leave), or the exchange
keeping the tiles with the best leave when that's worth more, or a
pass. It doesn't make a sixth scoreless turn when it can play.

### How fast

A self-play game with the census leaves takes about 60 ms on one
thread, ReleaseFast. Every move of a position: 6.4 ms without blanks,
38 ms with one, 107 ms with two, seconds with four (millions of moves);
the best move: 2.3 ms, 4.9 ms, 7.6 ms. A 2-ply sim's rollout takes
8.0 ms. The tables, and where the search spends its steps, are in
DESIGN.md.

### How it's checked

- The line reader against `equation.check`: every line of up to 4
  tiles, and random longer ones; the blank-solving against trying each
  value.
- The fast generator against the reference: every position of random
  games (blanks taken off), positions with one blank, short racks with
  two and four blanks.
- `bestMoves` against the full list's best 1 and 5, on random games;
  and the adapter's `check`, its best play against the best of every
  play by any leaves file, on self-play positions, with up to four
  blanks.
- Hand-worked cases: scores of the rules' example, hooks, bingos,
  through-plays, choice tiles, the star.
- A game keeps its 100 tiles and its scores add up.

## Running it

You need the pinned Zig, 0.17.1 (`zigcore/build.zig.zon`). In the cloud
session it came from PyPI's `ziglang` wheel, as ziglang.org wasn't
reachable; on your computer install it however you like.

From `zigcore/`:

```
zig test src/omgnums/omgnums.zig                 # all OMGNums tests, debug: ~25 s
zig test -O ReleaseSafe src/omgnums/omgnums.zig  # with the long comparisons: ~3 min
zig build test -Dtest-filter=omgnums             # through the engine's build
zig fmt --check . && zig build lint
```

The debug build cuts the comparisons with the reference to the quick
ones (`thorough` in `movegen.zig`); an optimised build runs them all.

Self-play, from `zigcore/` (the program is
`src/adapter/omgnums.zig`, built as `macondo-zig-omgnums`):

```
zig build omgnums -Doptimize=ReleaseFast -- games 10000            # what they add up to
zig build omgnums -Doptimize=ReleaseFast -- games 10000 -games g.tsv   # and a row per game
zig build omgnums -Doptimize=ReleaseFast -- show 2026 > game.txt   # one game's record
zig build omgnums -Doptimize=ReleaseFast -- census 5 -tiles 5      # time a census's play scores
zig build omgnums -Doptimize=ReleaseFast -- leaves 4x256 -o c4x256  # leaves by census, sampling racks
zig build omgnums -Doptimize=ReleaseFast -- leaves 3x256,2048 -o c3x256_2048  # more boards in the last generation
zig build omgnums -Doptimize=ReleaseFast -- fit c3x256_2048 -o c3x256_2048_fit  # fill the rest by a fitted model
zig build omgnums -Doptimize=ReleaseFast -- klv c3x256_2048_fit -o omgnums.klv2  # as KLV2, every dealable leave
zig build omgnums -Doptimize=ReleaseFast -- leave c3x256_2048 '?' '12='  # look leaves up (- for the heuristic; or a .klv2)
zig build omgnums -Doptimize=ReleaseFast -- games 2000 -a leaves=c3x256_2048_fit -b ''
zig build omgnums -Doptimize=ReleaseFast -- check 100 -leaves c3x256_2048_fit -blanks 4  # best play against every play
```

`leaves` writes each generation as `<file>_gen_<n>` and the last as
`<file>`; `-racks` sets the racks a board (2,000), `-from` the leaves to
start from (the heuristic), `-min` the times a leave must be dealt to be
valued (20). Leaves files are 33 MB: keep them out of the repository.

`games` plays seeds 1 to n (`-seed` moves the first) on every core
(`-threads` to change it), and prints P1's win rate and spread with
95% intervals, how games end, and what the turns were: plays, points,
bingos, exchanges (how big, how often with a play available), passes.
A seed always deals the same game, so two bots can be compared on the
same seeds. `-a <bot>` sets the bot, and with `-b <bot>` too each seed
is played twice, A first and then B first, and A's win rate and spread
come with 95% intervals from the pairs, then each bot's own turns. A
bot is `name=value,...` of the exchange `margin` (the kept tiles must
beat the best play's equity by more than this) and the leave's weights,
by their names in `leave.Weights`:

```
zig build omgnums -Doptimize=ReleaseFast -- games 2000 -a margin=-10 -b margin=0
zig build omgnums -Doptimize=ReleaseFast -- games 2000 -a balance=-3,blank=10
```

Draw a record's board with
`python3 omgnums/tools/board_svg.py game.txt board.svg "title"`.

Text form: digits as themselves, `[13]` for a 10–20 tile, `* /` for
`× ÷`, `?` before a face for a blank (`?3`), `~` before an operator for
a choice tile (`~-`); on a rack `?` is a blank, `~+` a `+/-`, `~*` a
`×/÷`; in a move `.` is a board tile played through. In the board of a
record, `*` is × except on the empty centre square, where it's the star.

## What's next

In about this order:

1. **Leaves by census**: done by sampling racks (`leaves`), as listing
   every play a board has, MAGPIE's way, takes about two hours a board
   here. `3x256,2048` (about an hour on 16 threads), the leaves it
   didn't value filled by a fitted model (`fit`), beats the heuristic
   58.73% ± 0.46; DESIGN.md has the numbers and what's still to try
   (weighing the fit by the census's counts, MAGPIE's per-board mean,
   the fitted model as the default leave, the exchange margin with
   these leaves). A census 16 times bigger (`3x512,2048,32768`,
   December 22) gains only a little more: 50.33% ± 0.37. The leaves are
   a file, `OMGNums.klv2`, not in the repository.
2. **The endgame.** Games tend to end on six passes, both players stuck
   with numbers and no symbols. Better leaves help; an endgame search
   would more.
3. **Speed**: about 350 search steps per play found, nearly all
   partial lines that never balance, two thirds of them proving there
   is no bingo. Score bounds within a search, searching each second
   side once, and searching bingos apart don't help (DESIGN.md, "Where
   the search goes"); ruling out a bingo or a second side from the
   tiles left and the value it must reach would.
4. **The engine** plays it: `position cgp ... var omgnums;`, `go gen`
   (plays, exchanges, a pass) and `go sim` (zigcore/SIU.md); `go
   endgame`, `go peg` and `go infer` are refused, and `go auto` sims.
   Left: an endgame search (sims play endgames out), inference, and a
   speedier move generator for sims (a 2-ply rollout is about 8 ms).
5. **Macondo** keeps its games: the variant `omgnums` (`game.VarOMGNums`:
   its board, tiles, 8-tile racks, a bingo of 40, exchanges with 5 in
   the bag and no more than it holds), equations checked in place of a
   lexicon (`omgnums/equation.go`, the engine's reference checker in
   Go), the going-out rule (the other player's tiles move to the player
   going out: `game.GoingOutTransferred`, a house rule for any variant),
   CGP, GCG and SIU notation (word-golib reads `?5` and the
   distribution's fifth column), sessions, and the shell (`set variant
   omgnums`, `new`, `hastyplay`). Left: the default bot's sims at
   OMGNums' speed.
6. **The app** plays and analyzes it: New Game's OMGNums variant, an
   8-tile rack, tiles drawn by their faces (`?5` as a blank's 5, ⊕ as
   +), typing equations (`-` `*` `/` for − × ÷, a ± as + or −, `[` and
   two digits for 10 to 20), the live score's bingo of 40, the squares'
   OMGNums names, moves and sims, and a game's analysis by sims to the
   end; no endgame, pre-endgame, inference or explanation. Its leaves
   are `OMGNums.klv2`, downloaded with the game where woogles.io
   publishes them (`lexicon.EnsureLexiconFileOnce`); without them the
   engine plays by its heuristic leaves.
7. Add OMGNums to `zigcore/PLAN.md` if it should be tracked with the
   rest of the port.
