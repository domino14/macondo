# OMGNums solver design

How the engine plays OMGNums. The rules are in [RULES.md](RULES.md).

OMGNums is Scrabble's game with equations in place of words. The board
and its premium squares work the same way: Piece squares multiply a
tile and Equation squares multiply a line. So do hooks, the bingo, the
bag, exchanges, challenges and the end of the game. The engine already
does all of that, and its sims, inference, endgame and pre-endgame only
need a move generator and the rules. What's new is how a line is
checked, and the move generator built on that check.

## Where it lives

In `zigcore`, as a game variant. The move generator is the part that
changes; the searches above it are shared. The code starts in
`zigcore/src/omgnums/`, self-contained, until the variant is wired into
the engine.

## Rules that become settings

The engine fixes these for Scrabble; OMGNums needs other values:

| Setting | Scrabble | OMGNums | Where now |
|---|---|---|---|
| Rack size | 7 | 8 | `rack_tile_limit` (`movegen/movegen.zig`, `board/position.zig`), `rack_size` (`board/move.zig`), Go's `RackTileLimit` |
| Bingo bonus | 50 | 40 | `bingo_bonus` (`movegen/movegen.zig`, `board/move.zig`) |
| Tiles in the bag to exchange | 7 (Spanish 1) | 5 | already a setting: `exchangeLimit` (`movegen/movegen.zig`, Go's `game/rules.go`), chosen by lexicon; OMGNums chooses it by variant |

`maxCanExchange` caps an exchange at `rack_tile_limit`, so it follows
the rack size.

## Tiles

26 faces: the numbers 0–20, `+`, `-`, `×`, `÷` and `=`. A cross-set of
faces fits a `u64`.

- Rack tiles: 0 is the blank, 1–26 the faces, 27 `+/-`, 28 `×/÷`.
- Board squares: the face, plus a bit for "played from a blank" (the
  engine's existing `0x80`) and a bit for "played from a choice tile"
  (`0x40`). A blank scores 0, a choice tile 1, anything else its face's
  value. A `+/-` played as `-` is a different tile from a `-`: it
  scores 1, not 2, and goes back to the rack as `+/-`.

Text form (provisional, for tests; the real notation for SIU and game
records is open): digits as themselves, big tiles in brackets (`[13]`),
`+ - * / =` for the operators (`x` also reads as `×`), `?` before a face
for a blank, `~` before an operator for a choice tile. On a rack `?` is
a blank, `~+` (or `~-`) a `+/-`, `~*` (or `~/`) a `×/÷`.

## Cross-checks

For an empty square with tiles beside it in the other direction, the
faces that make that cross line a valid equation, found by trying all
26. A square whose only perpendicular neighbour is a single tile allows
nothing: its cross line would be 2 tiles, and no equation is that short.
That is why parallel plays never happen.

## Move generation

`zigcore/src/omgnums/movegen.zig`. The anchor search, with two things in
place of the word graph:

- **A line reader** (`parse.zig`): a small automaton over faces (start
  of a side, after the sign, after an operator, in a number of 1–3
  digits with or without a leading 0 or one 10–20 tile) carrying the
  arithmetic: the side's sum so far, the term so far and the number
  being read, as exact fractions in `i128` (whole numbers skip the
  gcd). A tile either moves it on or ends the branch; at each `=` the
  finished side must equal the first. It is small enough to run left
  to right from each start square, so no GADDAG.
- **Cross-sets**: for each empty square and direction, the faces its
  cross line accepts (all 26 tried), and that line's score without the
  new tile.

Pruning beyond the reader: a start square is skipped when the line
can't connect within the rack's tiles, and a line with no `=` yet stops
when the rack has no `=` or blank and there's no `=` further along the
board.

**Blanks.** As an operator or `=` a blank tries each of the 5. As a
number on a square nothing crosses, it isn't tried as each of 0–20 but
left unknown (`parse.Stage`): the number `N` it is in is `na + nb·d` for
its value `d`, and appears once in its side, as `coef·N` or `coef/N`.
When that side is compared with another, `N` and then `d` are solved
for: no value, one, or every allowed value when `coef` is 0 (`?×0=0`).
The allowed values: 0–20 alone, 0–9 in a digit run, no leading 0, `N`
not 0 after a sign or a `÷`. Then the line is read again with `d` set
and the search goes on. One unknown at a time: a second blank meanwhile
tries its values one by one. On a crossed square a blank tries the
faces the cross-set allows. Choice tiles try both meanings.

**Speed**, in random games (best 5 moves each turn), ReleaseFast, 1,121
positions:

| Blanks on the rack | Positions | Moves | Time |
|---|---|---|---|
| 0 | 931 | 148 | 6.1 ms |
| 1 | 175 | 3,916 | 50 ms |
| 2 | 13 | 31,277 | 244 ms |
| 3 | 2 | 596,331 | 1.5 s |

Four blanks, the most a rack can have, fixed positions:

| Rack | Board | Moves | Time | Reference |
|---|---|---|---|---|
| `????` | mid-game | 3,916 | 7 ms | 1.0 s |
| `????=` | empty | 15,224 | 9 ms | 0.8 s |
| `????1` | mid-game | 12,135 | 34 ms | 8.5 s |
| `????1+3=` | empty | 1.8 million | 3.2 s | |
| `????1+3=` | mid-game | 2.4 million | 8.0 s | |
| `????~+~*6=` | mid-game | 4.0 million | 21.6 s | |

A full rack with four blanks has millions of moves, so listing them
all will stay slow, and the searches will need the best-move mode
below rather than the full list. The tests compare four-blank racks
with the reference only on short racks.

That's about 80 times the reference's speed without blanks. With blanks
the time follows the number of moves; without, it's about 650 search
steps per move found, nearly all of them partial lines that never
balance. Next: prune sides that can't reach the first side's value. Sims and
autoplay use the best-move search below instead of the full list.

## The reference generator

`zigcore/src/omgnums/refgen.zig`: every placement, every arrangement of
rack tiles, every meaning of each blank and choice tile, each line
checked by a plain parser of RULES.md (`equation.zig`) and scored as
the rules say. Slow on purpose, and the oracle the fast generator is
tested against on random positions, as the golden files test the
Scrabble engine.

How slow, on an empty board (only lines through the star), ReleaseFast:

| Rack | Moves | Time |
|---|---|---|
| `12+34=46` | 494 | 65 ms |
| `1~+3=5*7` | 0 | 23 ms |
| `?1+3=5*7` | 6,952 | 2.2 s |
| `??1+3=57` | 64,158 | 22 s |

Each blank multiplies the time by about 10–25, and a full board has many
more lines than the empty one. So the random tests use racks with at
most one blank, and the fast generator's blank handling gets its own
cases.

## Equity

Score plus a leave value. Until self-play can train leaves (MAGPIE's
census leave algorithm, ported), a heuristic leave:

| Feature | Value |
|---|---|
| Each blank | +12 |
| `=`: none / one / two kept | −6 / +3 / +1 |
| Each `=` beyond two | −4 |
| Each choice tile | +2 |
| Each 0–3 | +1 |
| 10, 12, 20 | −1 |
| 11, 14, 15, 16, 18 | −2 |
| 13, 17, 19 | −3 |
| Numbers against symbols | −2 × \|numbers − (operators + `=` + 1)\| |
| Each copy of an operator beyond the first | −2 |

Guesses: each is a parameter (`leave.Weights`), to be tuned by self-play and then
replaced by trained leaves.

`zigcore/src/omgnums/leave.zig` has it, and with the bag empty a leave of
twice the kept tiles' values against you.

## Best moves

`Generator.bestMoves` finds the best `k` plays by equity without
listing them all. First a bound for each square a main line can start
on: for every place the line could end, the board tiles' values, plus
the rack's tile values matched to the new squares' weights, highest to
highest (a square's weight is its piece multiplier times the line's
equation multiplier, plus the same for its cross line if it has one),
plus the bingo, plus the best leave of the tiles not played; equations
are ignored, so it is never too low. The bingo counts only if the tiles
it would make a line of, the rack's and the board's on it, could
balance by counting (`Tally.canBalance`: an equation's operators
between numbers are one fewer than its numbers, side by side, and a
number is one to three digits or a 10–20 tile). The start squares are
searched from the highest bound down, and the search stops when the
next bound can't beat the `k`-th best equity found.

It finds the full list's best `k` (tests, `k` = 1 and 5), and the
adapter's `check` compares its best play with the best of every play
by the census leaves: no differences in 4,873 positions of self-play
games, 2,822 of them also with the rack's first tiles made blanks, up
to four (549 positions with four). Speed, self-play positions with the
census leaves, one thread, ReleaseFast:

| Blanks on the rack | Every move | Best move |
|---|---|---|
| 0 | 6.4 ms | 2.3 ms |
| 1 | 38 ms | 4.9 ms |
| 2 | 107 ms | 7.6 ms |

A line's fractions are kept in `i64` (`parse.Rational`), and each step
tries only the kinds on the rack.

### Where the search goes

Without blanks, a best move takes about 80,000 search steps to find
about 230 plays. Of the 85 start squares a position has, the search
takes 44, and finds its best at the 14th; the rest of the time goes to
proving nothing beats it. About two thirds of the steps are in starts
whose bound comes from a bingo and that find nothing better, and three
quarters come after the line's first `=`: the second side, read again
for each first side.

What doesn't help, measured:

- A bound within a start's search, as tiles go down (the rack's tiles
  left matched to the squares left): 12% fewer steps, and slower, as
  each step costs more. The score isn't what fails; the arithmetic is.
- Searching each line's rest after its first `=` once, for every first
  side that ends on that square with those tiles, and joining by
  value: the rest from a square repeats 12 times, but read without the
  first side's value it can't be cut short where a side differs from
  it, and half its steps end a side to keep; slower. With the value in
  the key it repeats 1.7 times.
- Searching a start's bingos apart from its other plays, so that the
  others' bound leaves out the bingo: the bingos alone take nearly the
  whole search, as proving there is none means trying every order of
  the tiles. With the rest joined, and a bingo's score bounded as its
  tiles go down, still more steps than one search.

So what would help is a way to rule out a bingo, or a second side,
from the tiles left and the value it must reach, without trying the
orders.

## Autoplay

`zigcore/src/omgnums/autoplay.zig`: both players make the best play by
equity, or exchange (with 5 or more in the bag, and no more tiles than
it holds) when the best tiles to keep are worth more than that, or pass, but never a sixth scoreless turn when it
can play; the game ends by going out or after six scoreless turns, as
the rules say.

`zig build omgnums -- games <n>` plays seeds 1 to `n` on every core and
adds them up (`autoplay.Summary`). Ten thousand games, ReleaseFast, 16
threads, 83 s:

| | |
|---|---|
| P1 (first to play) wins | 51.78% ± 0.98 |
| Scores | P1 463.0, P2 454.9 |
| Ended on six scoreless turns | 59.0% (5.2 tiles left on the racks) |
| Turns a game | 21.5: 15.9 plays, 1.9 exchanges, 3.7 passes |
| Points a play | 57.6 |
| Bingos | 5.50 a game, 34.5% of plays |
| Exchanges | 5.5 tiles; 41.1% the whole rack; 42.2% with a play available |

Most games end with both players stuck, and four exchanges in ten
throw back a playable rack.

`-a` and `-b` play two bots (`autoplay.Bot`: the leave's weights, and a
margin the kept tiles' leave must beat the best play's equity by to
exchange), each seed both ways (`autoplay.Match`). Throwing back a
playable rack is right more often than not. Against the default
(margin 0), 2,000 pairs each:

| A's margin | A wins (95%, from the pairs) | A's spread a game |
|---|---|---|
| −10 | 51.76% ± 1.22 | +7.3 |
| −5 | 50.79% ± 0.93 | +3.4 |
| +5 | 49.23% ± 0.78 | −4.5 |
| +10 | 48.30% ± 0.93 | −7.7 |
| +20 | 47.80% ± 0.98 | −9.5 |
| never (1000; 300 pairs) | 46.75% ± 2.60 | −13.0 |

The more readily the bot exchanges, the better it does: the heuristic
leave undervalues a good keep against a poor play. The default margin
stays 0 until the leaves are measured (census), as the best margin
depends on the leave.

## Leaves by census

MAGPIE's census (from wolges) values every leave exactly on each of a
few thousand boards (MAGPIE's best recipe is 2,816 boards, `4x256`'s
1,024 almost as good). On each it needs the best play for every rack,
19 million full racks here (within the bag's counts), so rather than
generate each rack's moves it lists every play the board has for any
rack once, keeping the best score of each set of tiles played
(`census.PlayScores`, `Generator.generatePool`). Two things keep that
list small: the pool is the bag's tiles, each kind capped at 8, and a
play's unknown blank is recorded once, as it scores 0 whatever it
means.

It's still too big. `zig build omgnums -- census <seed>` times it line
by line; seed 5's board at 24 tiles, ReleaseFast, one thread, by the
most tiles a play places:

| Most tiles placed | Plays | Tile sets | Time |
|---|---|---|---|
| 3 | 246 | 146 | 0.0 s |
| 4 | 5,447 | 1,436 | 0.1 s |
| 5 | 48,712 | 9,124 | 1.6 s |
| 5, a blank in the pool | 193,022 | 21,333 | 3.4 s |
| 6 | 846,579 | 69,437 | 25.6 s |

The time grows about 16 times a tile, so a rack's 8 is about two hours
a board without blanks, more with them: 1,024 boards would take five
days on 16 threads. A word list bounds Scrabble's list; here any
balanced line is a play, and with every face in the pool nearly every
square takes 26. The search spends about 30 µs a play on dead ends, so
pruning sides that can't balance would help, but the plays alone grow
about 17 times a tile, to some 250 million a board.

So the census samples racks instead (`census.generation`, `zig build
omgnums -- leaves`). Each generation:

- **Boards.** Board `i` is a self-play game, the previous generation's
  leaves on both sides, stopped once it holds a number of tiles drawn
  from 0 to 60; boards with fewer than 21 tiles unseen (a rack, the
  opponent's, and an exchange's worth in the bag) are skipped. A board
  depends only on the seed and `i`, so a generation is the same on any
  number of threads.
- **Racks.** 2,000 a board, 8 tiles dealt at random from the board's
  unseen tiles, which deals each rack as often as the pool can (the
  weights MAGPIE gives it). A rack's value is its best play's equity
  by `bestMoves` with the previous leaves, or its best exchange, the
  best leave of any proper subset (the empty one worth 0), whichever
  is more: an exchange is taken to be always allowed, as MAGPIE does.
- **Leaves.** A rack's value counts toward every leave it holds, the
  empty one included; a leave's value is the mean over the racks
  holding it less the empty leave's mean (the baseline). A leave dealt
  fewer than 20 times keeps its previous value, which for a leave never
  valued is the heuristic's. MAGPIE takes each board's mean and then
  averages the boards; here racks from every board are pooled, so a
  board where a leave is more likely counts more. That is the expected
  value of holding the leave over the positions it occurs in, and needs
  half the memory.

The table is dense, by rank: every set of 0 to 7 tiles over the 29 kinds
(8,347,680, `leave.rank`), in thousandths of a point, written as
`OMGLEAV2`, the count, then each value as a little-endian i32 (33 MB);
an `OMGLEAV1` file holds whole points and still reads. A bot plays by one
with `leaves=<file>` (`leave.Table`, `Leave.table`). Leaves and equity
are in thousandths throughout (`leave.scale`), so that leaves less than
a point apart still rank plays; scores, the heuristic's weights and the
exchange margin are in points.

`leaves 4x256` (four generations of 256 boards, 2,000 racks each, seed
1), 16 threads, about five minutes a generation: each valued about
340,000 leaves, 402,033 by the end, with a baseline of about 62 points.
Against the heuristic, 2,000 pairs:

| Leaves | A wins (95%, from the pairs) | Spread a game |
|---|---|---|
| Generation 4 | 56.20% ± 1.46 | +28.7 |
| Generation 1 | 56.07% ± 1.44 | +28.1 |

and generation 4 against generation 1, 4,000 other pairs: 51.40% ±
0.95, +3.0. The census bot exchanges about as often but keeps more
(3.2 tiles thrown back, a whole rack 4% of the time against the
heuristic's 38%), and scores 65 points a play against 56. Some of its
leaves, in points, the heuristic's beside them:

| Leave | `?` | `=` | `==` | `===` | `+` | `-` | `×` | `~+` | `1` | `[13]` | `[20]` | `12+=` | `?=` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Census | 26 | 4 | −16 | −37 | 8 | 10 | 1 | 9 | 0 | −3 | −5 | 19 | 27 |
| Heuristic | 4 | −1 | −5 | −11 | −10 | −10 | −10 | −8 | −5 | −9 | −7 | 3 | 11 |

`leaves 3x256,2048` (MAGPIE's best recipe: three generations of 256
boards, then one of 2,048), in thousandths: about five minutes for each
small generation and 37 for the last, which values 1,207,156 leaves
(baseline 60.7). Against `4x256`'s, 20,000 pairs: 51.29% ± 0.43, +5.8 a
game. More generations of the same boards add little (generation 4
against 1 above); more boards in the last one do.

### The fitted fallback

A leave the census never dealt 20 times would take the heuristic's
value, on another scale (the heuristic counts operators against a leave
the census finds them good for). `fit` (`omgnums/fit.zig`) fits a
linear model to the valued leaves by least squares, with a ridge of 1:
a weight for each size (1 to 7), for each kind held 1 to 7 times, and
for each pair of kinds held, 616 in all; it gives every unvalued leave
the model's value, so the heuristic isn't used. Root-mean-square error
on every tenth valued leave held out, in points:

| Size | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Fitted model | 0.5 | 2.6 | 2.5 | 3.7 | 5.2 | 7.0 | 8.4 |
| Heuristic | 3.3 | 11.8 | 13.2 | 15.1 | 16.1 | 18.3 | 20.5 |

Part of the error at 5 to 7 tiles is the census's own noise: such a
leave is valued from as few as 20 racks. The fit weighs each valued
leave alike; a census that kept its counts could weigh them by those.
With `3x256,2048`'s leaves, 20,000 pairs each:

| A | B | A wins (95%) | Spread a game |
|---|---|---|---|
| Census, filled by the fit | Census, heuristic for the rest | 50.16% ± 0.09 | +0.6 |
| Census, filled by the fit | Heuristic | 58.73% ± 0.46 | +38.7 |

The two census bots almost always make the same play: the fallback
decides few moves, but the fit's choice is the better one. The model's
weights say what a leave is made of: a blank +31, a second +21, a third
+10; one `=` +9, a second −17; two operators of a family together about
−9 (`+` with `+/-`, `×` with `×/÷`).

### The leaves of December 22, 2026

Made again with a bigger census, and with the centre square tripling its
tile: the leaves published on December 17 are older than that rule. The
method and the fit are the ones above, unchanged (the same 616 weights
and ridge of 1). What's different is the recipe:

| | Before | Now |
|---|---|---|
| Boards a generation | 256, 256, 256, 2,048 | 512, 512, 512, 2,048, 32,768 |
| Racks in the last generation | 4,096,000 | 65,536,000 |
| Fewest racks to value a leave (`-min`) | 20 | 50 |
| Leaves valued by the census | 1,207,156 | 2,914,930 |

The fit gives the other 5,432,750 of the table's leaves their values.

```
zig build omgnums -Doptimize=ReleaseFast -- leaves 3x512,2048,32768 -min 50 -o big
zig build omgnums -Doptimize=ReleaseFast -- fit big -o big_fit
zig build omgnums -Doptimize=ReleaseFast -- klv big_fit -o OMGNums.klv2
```

The last generation took 84 minutes on 192 threads. The KLV2's sha256 is
`7b8379e8d41e0963bc6e1264df94e025f6f66a4fb091808b27f89f75baa1fa33`; the
one before it is
`1a9c4d338b4e80709908376a65ee40cc5138c188b7274670a2c0c26ca3333eb1`.

The fitted model's error on every tenth valued leave held out, in points
(not the same leaves as in the table above, as this census values more):

| Size | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Fitted model | 1.1 | 3.3 | 3.1 | 3.7 | 4.9 | 6.5 | 8.5 |
| Heuristic | 3.2 | 12.0 | 13.5 | 15.5 | 16.5 | 19.0 | 21.0 |

20,000 pairs each, every table filled by the fit. "Small" is
`3x256,2048` made again with the new centre square:

| A | B | A wins (95%) | Spread a game |
|---|---|---|---|
| Small | December 17's | 49.58% ± 0.38 | −1.3 ± 1.1 |
| Big | December 17's | 50.33% ± 0.37 | +1.5 ± 1.1 |
| Big | Small | 50.44% ± 0.37 | +2.3 ± 1.1 |

So 16 times the racks buys very little: more census isn't where the next
gain is. The bot exchanges about as often as before, 1.8 times a game,
62% of those with a play it could have made.

**Leaves for the opening, tried and dropped.** To see whether it
exchanges too much at the start, it was given a second table for
exchanges on an empty board (five generations of 1,536 empty boards),
with a margin there of its own, in points; a positive one favours
playing. Each against the big leaves alone, 20,000 pairs:

| Margin on an empty board | A wins (95%) | Spread a game | Exchanges a game |
|---|---|---|---|
| −30 | 49.67% ± 0.43 | −2.4 ± 1.3 | 2.1 |
| −15 | 49.91% ± 0.42 | −0.8 ± 1.2 | 2.0 |
| 0 | 49.39% ± 0.41 | −2.4 ± 1.2 | 1.8 |
| 15 | 48.66% ± 0.41 | −4.8 ± 1.2 | 1.5 |

None beats the one table, and the bot that exchanges least does worst.
The code for it isn't in the repository.

Still to try: weighing the fit by the census's counts, MAGPIE's
per-board mean, the fitted model as the leave a bot with no table
plays by, and the exchange margin again with these leaves. Games still
end on six scoreless turns 58% of the time: that's the endgame's to
fix.

## Order of work

1. The reference generator (rules, line checker, scoring). Done.
2. Rack size, bingo bonus and exchange limit as variant settings.
3. The fast generator, tested against the reference. Done (speed-ups to come).
4. The heuristic leave. Done.
5. Autoplay. Done (heuristic bot; many games with statistics).
6. Leave training: census, sampling racks. Done (see above).
7. Sims, then the other searches.
