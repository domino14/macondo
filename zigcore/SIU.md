# The engine's protocol: SIU

The engine speaks SIU, the open protocol between crossword game engines
and interfaces, modeled on chess's UCI. The specification lives in the
open-protocols repository (`siu/siu.md`, with a conformance harness in
`siu/conformance/`); this file says how this engine implements it: what
it declares, its own options and parameters, what its searches report, and
the debug commands the cross-checks use.

## Transport

- One command or response per line, UTF-8, ending in `\n`.
- **Native:** the interface starts the engine as a child process and talks
  over stdin/stdout. The engine writes nothing else to stdout; logs go to
  stderr.
- **WASM:** the engine runs in a Web Worker; each line is one `postMessage`
  string in each direction.
- **Socket (optional):** the same lines over TCP or WebSocket.

## Session

```
> siu
< id name MacondoZig 0.1
< id author the Macondo authors
< id protocol siu 0.3
< capability gen sim infer endgame peg auto stream stop seed
< option name Threads type spin default 1 min 1 max 512
< option name EndgameHash type spin default 256 min 1 max 65536
< option name DataPath type string default ./data
< option name Lexicon type string default NWL23
< option name LetterDistribution type string default english
< option name WordMaps type check default true
< option name RackTables type combo default auto var auto var true var false
< siuok
> setoption name Threads value 8
> isready
< readyok
> quit
```

- Option names are case-insensitive. `isready` is answered only when all
  earlier commands, including slow ones such as loading a lexicon, have
  finished.
- `EndgameHash` sizes the transposition table of endgames, pre-endgames
  and the endgames sims search (at least 2^24 entries).
- `Lexicon` and `LetterDistribution` apply to positions whose CGP names
  none.
- Errors are `info string error <code> [detail]`, and the engine carries
  on. An unknown command gets `unknown-command`.

## Setting up a position

```
> position cgp <CGP> [moves <move> ... [rack.<tiles>]]
```

CGP (see open-protocols' `cgp/`) carries the board, racks, scores,
scoreless turns and operations such as the lexicon and letter
distribution, written `-lex CSW24 -ld english` or in the deprecated form
`lex CSW24; ld english;`; the engine reads both. A position that fails
leaves none.

The opponent's rack field is the tiles known to be on their rack (`-oru`:
none are). A sim deals the opponent those tiles and the rest of a rack
from the bag every rollout (as Macondo's sims with a known opponent rack);
a pre-endgame solves with them on the opponent's rack; an endgame takes
the opponent's rack to be whatever is unseen, written or not.

`moves` plays moves on from the CGP: a tile play as `play` does (below), a
pass, an exchange or a phony as a turn without a score. `rack.<tiles>`, at
the end, gives the rack of the player then on turn. The last move becomes
the position's last move, which inference reads, as it reads the CGP's
`-lm` operation. The engine checks a `-lm` against the board: its new
tiles must be there, the word whole, the play touching what was on the
board before it, and the score (when given) right; otherwise `position`
fails with `bad-last-move`.

Data files are found under `DataPath`, laid out as in Macondo's `data/`
directory: `letterdistributions/<name>`, `lexica/gaddag/<lexicon>.kwg` and
`.klv2` (`super-<lexicon>.klv2` on the SuperCrosswordGame board), and
`strategy/<lexicon>/preendgame.json`. A lexicon without leave values of
its own uses those of the lexicon it is derived from (CSW19 uses CSW24's,
as in Macondo), and failing that plays by score alone. The engine loads
lexicon data on first use, or ahead of time with `load lex CSW24 dist
english`.

The best-play search uses the lexicon's word map, `lexica/<lexicon>.wmp`
(MAGPIE's format), on boards it is made for (15x15); without the file the
engine makes it from the word graph in memory, which takes a second or two
the first time. `setoption name WordMaps value false` turns them off. With
word maps it can also use a rack info table,
`lexica/<lexicon>.<leaves>.zrit`: what it works out for each full rack
before it looks at the board (leave values, the best exchange, which words
the rack's subracks can make), precomputed for every rack (MAGPIE's rack
info table, with exact leave values). It makes searches faster, not
different. `RackTables` `auto` (the default) uses one if it is there and
was made from the lexicon's word graph and leave file; `true` also makes
one if there isn't (about 20 seconds on every core and 2.3 GB for English)
and saves it; `false` never uses one.

## Moves

SIU notation: `8D.QUIZ` (row first means horizontal, column first means
vertical), through tiles in parentheses (`8G.S(CAT)TER`), lowercase for a
blank, `ex.ABC` for an exchange, `pass`. The engine also reads through
tiles unmarked (`8G.SCATTER`) or as dots (`8G.S...TER`), and `exch.ABC`.

## Searching

Every `go` but `go gen` runs in the background. While a
search runs the engine takes `stop`, `isready` and `quit`; any other
command gets `info string error busy`. A go that starts writes its
provenance line first and ends with exactly one `bestmove`; a go that is
refused (no position, a bad parameter) writes an error and no `bestmove`.
A parameter of the spec a mode doesn't use gets `info string ignored
<parameter>`; one the engine doesn't know refuses the go.

```
> go gen                          best play by static equity
> go sim depth 2                  Monte Carlo sim until stop
> go infer                        rack inference for the last opponent play
> go endgame                      endgame until solved
> go peg                          pre-endgame until done
> go                              (auto) endgame with the bag empty, else sim
> stop
```

### This engine's own parameters

SIU lets an engine add parameters to a mode; these are this engine's (the
spec's own, such as `depth`, `top`, `only`, `also`, `movetime`, are
described with each mode below).

| Mode | Parameter | Default | Meaning |
| --- | --- | --- | --- |
| sim | `cap <n>` | 1000 | Best-arm runs: stop once the sim has spent n rollouts per candidate |
| sim | `bestcap <n>` | 10000 | Best-arm runs: stop once the leader has n rollouts (0: no limit) |
| sim | `cycle 0\|1` | 0 | Best-arm runs: each sample a bag cycle (every unseen tile on the opponent's rack once), the elite bot's setting |
| sim | `leaves 0\|1` | 1 | With two tiles or fewer in the bag, search the endgames rollouts reach rather than play them out |
| sim | `inferbudget <n>` | | Read the opponent's leave first with n mini-sims (`useinference`: the default budget, 200) |
| sim | `summaries 0\|1` | 1 | Keep the summaries `result` queries read (about 1.5% of the sim's time) |
| infer | `budget <n>` | 200 | Mini-sims in all |
| infer | `tau <x>`, `taucap <x>` | by bag, 0.1 | The softmax temperature, and its cap |
| infer | `iterations <n>`, `plays <n>`, `plies <n>`, `rounds <n>` | 200, 10, 2, 6 | A mini-sim's iterations, plays and plies; refinement rounds |
| infer | `trace 0\|1` | 0 | Each mini-sim's leave and likelihood first |
| endgame | `noid`, `noheur`, `nolists`, `alldepths` | | No iterative deepening; no greedy playout at the horizon; no incremental move lists; every depth, not every other |
| endgame | `noforcedpass`, `nosureout`, `noprecisepure` | | Searches as Macondo's does (see below) |
| endgame | `winout` | | Before searching, play the move that goes out and wins by the most, if one does: a sure win, which only spread could better |
| endgame | `stable <n>` | | Stop once the best move has been the same for n depths in a row |
| endgame | `goorder`, `magpieorder`, `goplayout`, `gooutreply`, `nofirstreply`, `nolazyorder`, `nocap`, `noaspiration`, `abdada`, `pvsplit`, `checklists`, ... | | For the cross-checks: Macondo's move ordering and playout, MAGPIE's, the parallel searches, self-checks (`endgameFlag` in `src/siu.zig`) |
| peg | `maxtilesleft <n>` | 1 | Only plays leaving at most n tiles in the bag (-1: all) |
| peg | `nested <n>` | 1 | Levels of our turns with tiles in the bag that are solved (-1: all) |
| peg | `notiebreak`, `cutoff`, `skiploss`, `noid` | | No spread tiebreak; stop a play that can't be best; stop at its first loss; no iterative deepening |
| peg | `avoid <m> ...` | | Plays the cutoffs never stop (Macondo's avoid-prune) |
| peg | `outcomes` | | Each play's result for every ordering, with its line |
| peg | `eventuality <tiles>` | | Solve one ordering and explain it |

The auto mode is the engine's stand-in until it plays the elite bot's
policy: it says `info string mode endgame` or `info string mode sim`, then
searches as that mode does with the parameters given.

### go gen

`go gen [top <n>]` answers at once with the best `n` moves (default 1)
by static equity (score, leave value, and the opening, pre-endgame and
endgame adjustments):

```
< info gen move 8D.QUIZ score 84 eq 102.5 leave AE
< bestmove 8D.QUIZ
```

### go sim

`go sim [depth <n>] [candidates <n>] [top <n>] [seed <n>] [iterations <n>]
[movetime <ms>] [stopcondition <pct>] [only <m> ...]
[also <m> ...] [useinference] [threads <n>] [summaries 0]` sims the
`candidates` best plays by static equity (default 15), or the moves
`only` gives, plus any `also` adds, rolling each out
`depth` plies (default 2) with best static plays against a random opponent
rack, once an iteration, until `stop` (or for `iterations` iterations, or
`movetime` milliseconds). The game is seeded with SHA-256 of `seed`
(default 1) and 0, both big-endian u64s, at turn 0, and the bag starts in
machine-letter order, so on one thread the same command gives the same
numbers as Macondo's single-threaded sim of the same position with that
seed (on several, the same numbers in distribution). About once a second it
writes a progress line and the best `top` plays as they stand (default
all); it ends with a status line, the best `top` plays, best first by win
probability (then equity), and `bestmove`. A best-arm run spends its
rollouts on its leaders, so a small `top` shows the contenders; moves given
with `also` are reported in every set, wherever they rank:

```
> go sim depth 2 candidates 20 stopcondition 99 top 3
< info time 1000 nodes 41191 nps 41191 iters 13728 wp 23.07 eq 27.34 best 7J.MOB
< info sim move 7J.MOB score 20 leave EIQS wp 23.07 wpse 0.12 eq 27.34 eqse 0.39 iters 5052 ply1score 34.74 ply1sd 20.99 ...
< info sim move G6.SQ(U)IB score 27 leave EMO wp 22.62 ...
< info sim move 9E.QI score 13 leave BEMOS wp 21.57 ...
< info sim status sample-limit iters 20000
< info sim move 7J.MOB score 20 leave EIQS wp 23.03 ...
< ...
< bestmove 7J.MOB
```

(Numbers shortened here; the engine prints them in full, so that they read
back as the same 64-bit floats.) `score` and `leave` are the play's points
and what it keeps. `wp` is the win % and `wpse` its standard error, `eq` the mean equity
(spread gained plus the leftover leave values) and `eqse` its standard
error, `iters` the play's rollouts; per ply of the rollouts, the mean score
made, its standard deviation, and the % of bingos.

With two tiles or fewer in the bag (once the opponent holds a full rack:
a CGP without the opponent's rack has those tiles in the bag too), a
rollout that empties it stops there and its win is a quick result-only
endgame search's (2 plies, as Macondo's sim endgame leaves): win, loss or
tie for the player on turn, with the spread at the empty bag as its equity.
Only endgames within 60 points are searched, each once a sim; a search that
runs past a million positions leaves the rollout to play on. `leaves 0`
turns this off.

With `stopcondition <90|95|98|99|99.9>` the sim is a best-arm
identification run, as Macondo's elite bot runs its sims: each play gets
128 rollouts, then the rollouts go mostly to the leader and its closest
challenger, and the sim stops when the leader is told apart from every
other play with that confidence, when it has `bestcap` rollouts (default
10000), when the sim has spent `cap` rollouts per play (default 1000), or
when the game is decided (or at `stop` or `movetime`). `iterations`
doesn't apply. The rollouts it makes, and so its result, are the same on
any number of threads. With `cycle 1` (the elite bot's setting) each sample
is a bag cycle: one shuffle of the unseen tiles, rotated a rack at a time
so that every unseen tile starts on the opponent's rack once, and the
sample's reward is the mean of its rollouts (not with known opponent tiles,
as in Macondo). A best-arm run drops no play: the ones behind get fewer
rollouts. (`pruned 1` marks a play Macondo's classic rule dropped, in the
inference's mini-sims and `minisim`.) The status line says why the sim stopped: `threshold`,
`cutoff` (the game decided), `sample-limit`, `best-arm-limit`, `iterations`,
`movetime`, `stop`, or `decided` (the game was over).

With `useinference` (or `inferbudget <n>`) the sim first reads the
opponent's leave as `go infer` does with that budget (default 200; an `info
infer summary` line gives the read, or `info infer skipped` why there was
none), then deals their racks as a leave drawn from the posterior by weight
and the rest from the bag, as Macondo's elite bot sims after inference
(bag cycling is then off). A position with a last move (the CGP's `-lm`,
or `moves`) counts as turn 1 (the position before it as turn 0) and one
without as turn 0; the turn goes into the sim's seeds as the game's turn
number goes into Macondo's.

### go infer

`go infer [budget <n>] [seed <n>] [top <n>] [movetime <ms>]` reads what the opponent kept after the
position's last move, as Macondo's rangefinder does for its elite bot: for
a candidate leave, a mini-sim of the position before the move (the
opponent's ten best plays by static equity, and the one they made, 2 plies,
up to 200 iterations under Macondo's classic Stop99 rule) gives the
likelihood of their play, a softmax with temperature `tau` over the plays'
log-odds of winning. With few enough leaves (at most `budget`) every one is
measured; otherwise 40% of the budget measures leaves drawn from the prior,
a model of how sub-leaves lift the likelihood imputes the rest, and up to
six rounds of measurement drawn from that posterior refine it. An exchange
is read from leave values alone: the prior times exp(0.072 (value - best
value)). `budget` (default 200) is the number of mini-sims, and `seed`
seeds it as `go sim` is seeded, the position taken as turn 1 and the one
before the move as turn 0, so on one thread the read is the one Macondo's
rangefinder makes on one thread in budget mode. `tau` fixes the temperature
(default: by bag size, Macondo's fitted schedule, doubled for a one-tile
play with 21 or more in the bag) and `taucap` caps it (default 0.1, the
elite bot's); `iterations`, `plays`, `plies` and `rounds` shape the
mini-sims and the refinement. It ends with a summary, the leaves the
opponent could have kept with their probabilities and their weights
relative to the heaviest, most likely first (equal weights in Macondo's
order), `top` of them (default 100), then `bestmove none`; with `trace
1`, each mini-sim's leave and likelihood come first, in the order measured:

```
< info infer draw round 0 leave EIRS likelihood 0.41
< info infer summary leaves 3469 kept 3 tau 0.023 sims 200 measured 141 enumerated 0
< info infer leave ?AB prob 0.00002 weight 0.00085
< bestmove none
```

`stop` or `movetime` ends a read between batches of mini-sims, with the
posterior from what was measured so far: `info infer status stopped` (or
`movetime`) first, then the summary, the leaves and `bestmove none`.
A position without a last move, or whose last move was a pass, a phony or
a bingo, or with an empty bag, gets `info string error cannot-infer` and
the reason, and no `bestmove`.

### go endgame

`go endgame [depth <n>] [movetime <ms>] [infinite] [firstwin] [top
<n>] [only <m> ...] [also <m> ...]` solves the
endgame (the bag empty) on the `Threads` option's threads, deepening
iteratively to `depth` plies (default: as deep as a line can go, which the
search stops short of once the value is exact), with a transposition table
of `EndgameHash` MB. After each depth it writes the best move, the value
(the change in the spread of the player on turn), whether the value is
exact, the positions searched, the time, and the line of play, a `|` where
the search's moves end and its estimate of how the game finishes begins:

```
> position cgp 5BERGS5/4PA3U5/2QAID3R5/3BEE3F2S2/1P1ET2VIATIC2/MA1TAW3c2H2/ES3IS2E2A2/AT1FOLIA4V2/LI1L1EX1E6/1N1O1D2N2Y3/1GNU2C1JETE3/2ER2OHO2N3/2O3GOY6/1INDOW1U7/4DORR7 IKLMTZ/ 0/0 0 -lex NWL20
> go endgame depth 4
< info string provenance engine=MacondoZig/0.1.0 leaves=NWL20 winpct=default lexicon=NWL20
< info endgame depth 1 move 7I.Z(E)K spread -20 exact 0 nodes 112 time 46 line 7I.Z(E)K | N2.UNhAIR
< info endgame depth 2 move 7I.Z(E)K spread -26 exact 0 nodes 3015 time 77 line 7I.Z(E)K pass | N6.MI O7.tAURINE
< info endgame depth 4 move 7I.Z(E)K spread -14 exact 0 nodes 411732 time 692 line 7I.Z(E)K 8K.IN(V)AR 4J.(F)IL(S) E10.UsE
< bestmove 7I.Z(E)K
```

With `top <n>` it also finds the next best moves, each in a solve of
its own that leaves out the moves found (as Macondo's `-multiple-vars`),
and with `also` the value of each move given (Macondo's
`-also-solve-var`); `only` restricts the search to the moves given.
The lines found then come, numbered, before `bestmove`:

```
> go endgame depth 4 top 3 also pass
< ... (the best move's lines as it deepens)
< info endgame rank 1 depth 4 move 7I.Z(E)K spread -14 exact 0 nodes 411732 time 7475 line 7I.Z(E)K 8K.IN(V)AR 4J.(F)IL(S) E10.UsE
< info endgame rank 2 depth 4 move B13.T(I)Z spread -22 exact 0 nodes 2156978 time 7475 line B13.T(I)Z 8J.sUA(V)ER N8.(E)LK 10H.I(N)N
< info endgame rank 3 depth 4 move 4J.(F)IL(S) spread -26 exact 0 nodes 20274 time 7475 line 4J.(F)IL(S) 8K.RI(V)EN B13.T(I)Z M11.sAU
< info endgame rank 4 depth 4 move pass spread -47 exact 0 nodes 696321 time 7475 line pass 8J.REN(V)oI K11.(T)IZ 4M.(S)AU
< bestmove 7I.Z(E)K
```

(Depth 3 is skipped: a search to a fixed depth deepens by one ply at first,
then two at a time, ending on the depth asked for; `alldepths` deepens one
ply at a time.) `stop` or `movetime` ends it with the best move of the last
depth finished.

A value is exact when no line behind it stopped short of the game's end
(at a position valued by the greedy playout, or at a table entry that
depended on one): no deeper search can change it. The search then stops
there, and reports the value at the depth asked for. Two kinds of guess
don't count against it: a playout whose first move goes out ends the game
there, so its value is a sure minimum for the player who moves, and proves
a cutoff it reaches; and at a cutoff, the moves searched before the one
that cut off no longer matter. A player whose only move is a pass, after a
scoring turn, passes without the pass taking a ply (MAGPIE's forced-pass
bypass), which changes the values of searches that stop short of the end
of the game. `nosureout`, `noprecisepure` and `noforcedpass` turn these
off.

Two scoreless turns in a row end the game in the search, as in Macondo's
endgame mode. `firstwin` searches only whether the player on turn wins
(the window -1, 1); `noid`, `noheur` and `nolists` turn off iterative
deepening, the greedy playout that values the positions the search stops
at, and the incremental move lists. The cross-checks use more flags to
match the Go engine's search node for node (`goorder`, `goplayout`,
`gooutreply`, `nofirstreply`, `nolazyorder`, `nocap`, `noaspiration`,
`checklists`, `abdada`, `pvsplit`, ...; see `endgameFlag` in `src/siu.zig`).

### go peg

`go peg` solves a pre-endgame (one to six tiles in the bag; the player on
turn holds a full rack) as Macondo's pre-endgame solver does. Each play is
valued for every ordering of the tiles the player on turn can't see: the
opponent, who knows what is in the bag, tries every reply, and one that
beats us makes that ordering a loss (one that ties, a draw); when it is our
turn again with tiles in the bag, we choose a play across the orderings we
can't tell apart, and that ordering's result is the worst among the plays
tied for best. A play's points are its wins plus half its draws, each
ordering counted as often as the unseen tiles can make it. The endgames
are result-only searches to `depth` plies (default 3), deepening
iteratively from one (`noid`: at once). Parameters:

- `maxtilesleft <n>`: only plays leaving at most n tiles in the bag
  (default 1; -1 for all);
- `nested <n>`: how many levels of our turns with tiles still in the bag
  are solved (default 1; -1 for all); past them we play our best move by
  score plus leave value;
- `notiebreak`: don't tell the plays tied for first that empty the bag
  apart by spread (their total spread over the orderings, from
  full-window endgames; the best 20 by score);
- `cutoff`: stop solving a play once it has more losses than the best play
  that empties the bag can still have; `skiploss`: at its first loss (its
  line then says `cut 1`);
- `only <move> ...`: solve only these plays; `avoid <move> ...`:
  plays the cutoffs never stop; `also <move> ...`: plays solved whatever
  they leave in the bag, never stopped by the cutoffs, and reported
  whatever `top` says (the move made, in a game being annotated);
- `movetime <ms>`: stop after this many milliseconds;
- `top <n>`: write only the best n plays;
- `outcomes`: each play's result for every ordering, by the tiles in the
  bag in the order they are drawn (as `result outcomes` gives it);
- `eventuality <tiles>`: solve for this one ordering of the bag (all its
  tiles, in the order they are drawn) and explain the best play's result
  (use with `only` to choose the play): our play and draw; the
  opponent's reply that decides it (the first that beats us, else the
  first that ties) and how many replies were tried to find it; then at
  each of our turns with tiles in the bag, within `nested`, the nested
  pre-endgame: our best play across the orderings we can't tell apart,
  each ordering's verdict (`actual 1` the one the bag holds), and the
  opponent's deciding reply to that play.

It runs on the `Threads` option's threads, and gives the same results on
any number of threads (but for which plays the cutoffs stop). After each
endgame depth but the last it writes the best play so far; at the end, a
status line (the depth of its results, the endgames searched, the time and
the number of orderings of the unseen tiles), then the plays, each with its
points and its orderings won, drawn and lost, and `bestmove`:

```
> position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 -lex NWL20
> go peg outcomes top 1
< info string provenance engine=MacondoZig/0.1.0 leaves=NWL20 winpct=default lexicon=NWL20
< info peg depth 1 endgames 624 time 99 best N3.STYE points 1
< info peg depth 2 endgames 1253 time 543 best N3.STEY points 1
< info peg status done depth 3 endgames 1880 time 703 orderings 1
< info peg move N3.STEY points 1 win 1 draw 0 loss 0 spread 10
< info outcome move N3.STEY bag Y win count 1
< bestmove N3.STEY
```

`stop` (or `movetime`) ends it with the results of the last depth
finished, the status `stopped` (or `movetime`; if no depth was finished,
the results so far, which are partial), and without an eventuality's
explanation.

An eventuality (Macondo's manual's example, CSW21: 13M P(AH) when we draw
the G and the opponent the R, leaving the L):

```
> position cgp BEDEL10/R1R9U2/O1IT1Q5OM2/W1BIDI4YUM2/N2XI5AT3/E3G4T1R3/S1VOILE2OKA3/T3T1DISPACED1/9AWE1O1/9Z1s1FA/14R/13GO/13AH/3JUVIE4UTA/INRO3FLENCHES ?ANNOPY/ 344/368 0 -lex CSW21
> go peg only 13M.P(AH) eventuality GRL noid
< info string provenance engine=MacondoZig/0.1.0 leaves=CSW21 winpct=default lexicon=CSW21
< info peg status done depth 3 endgames 2469 time 4925 orderings 1
< info peg move 13M.P(AH) points 0 win 0 draw 0 loss 1
< info peg eventuality play 13M.P(AH) outcome loss rack ?ANNOPY opprack AEEEINS bag GRL
< info peg eventuality drawn rack ?AGNNOY bag RL
< info peg eventuality reply 10J.(Z)A(s) tried 9 opprack EEEINRS bag L
< info peg eventuality nested depth 1 rack ?AGNNOY opprack EEEINRS bag L unseen EEEILNRS best 1H.ANONYm verdict loss
< info peg eventuality nested depth 1 bag E count 3 win
< info peg eventuality nested depth 1 bag I count 1 win
< info peg eventuality nested depth 1 bag L count 1 loss actual 1
< info peg eventuality nested depth 1 bag N count 1 win
< info peg eventuality nested depth 1 bag R count 1 win
< info peg eventuality nested depth 1 bag S count 1 win
< bestmove 13M.P(AH)
```

## Results after a search

The engine keeps its last search, once finished, until the next
`position`, `go` or `siunewgame`, and answers SIU's `result` queries from
it (plies count from 1, the opponent's reply):

```
> result heatmap G6.SQ(U)IB 1
< info heatmap move G6.SQ(U)IB ply 1 total 200 counts 0 0 0 0 0 1 0 1 0 3 4 0 0 0 0 ...
< resultok
> result lanes G6.SQ(U)IB 1
< info lane move G6.SQ(U)IB ply 1 lane 11 count 38 meanscore 45.526315789473685 maxscore 115 bingos 8 best 11E.MISFILE
< ...
< info lanes move G6.SQ(U)IB ply 1 total 200 placements 198 single 0 scoreless 2
< resultok
> result followups G6.SQ(U)IB 1
< info followup move G6.SQ(U)IB ply 1 reply L4.BONN(Y) count 2 score 20 bingo 0
< ...
< info followups move G6.SQ(U)IB ply 1 total 200 other 0
< resultok
```

After a sim: `heatmap`, `scores`, `lanes` and `followups` (plies 1 and 2)
by candidate and ply, and `tiles`. The sim keeps them as it goes, in
summaries of a fixed size (src/montecarlo/summary.zig): a counter per
square, per score and per lane, and follow-up tables of at most 2048
moves, counting the rest. Every rollout is counted, best-arm samples as
they fold (so the summaries are the same on any number of threads); on
one thread they are exactly what Macondo's montecarlo/stats reads from its
rollout log. Keeping them slows a sim by about 1.5%; `go sim ...
summaries 0` doesn't.

After a pre-endgame: `outcomes` (each ordering's result) and `pegtiles`
(the orderings by each tile the player on turn draws after the play) for
any play solved.

## Not yet implemented

Parts of SIU 0.3 the engine doesn't answer yet: the `Model` option and
remote evaluation.

## Debug and test commands

Used by the cross-check harness; engines may omit them.

```
> gen                    list every legal move for the player on turn, one per line
< move 8D.QUIZ score 84 equity 102.5
< genok count 4211
> crosssets              every square's cross-set data, both directions
< cs 7 8 h set 3fffffffffffffff score 0 anchor 1 lext 7ffffff rext 3fffffffffffffff
< crosssetsok
> leave AEST             leave value of the tiles, from the lexicon's leave file
< leave 18.48235
> autoplay games 100 seed 42 [pairs] [moves]
< move 0 8D.QUIZ score 84 equity 102.5
< game 0 score 412 388 turns 24
< autoplayok games 100
> minisim plies 2 plays 10 iterations 200 seed 7
< info sim move 8D.QUIZ wp 61.0 wpse 3.4 eq 12.5 eqse 1.9 iters 192 ...
< bestmove 8D.QUIZ
> play 8D.QUIZ rack AEFNST?
< playok score 32
> takeback rack ADIQSUZ
< takebackok
> cgp
< cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ADIQSUZ/AEINRST 0/0 0
```

`setoption name ZobristFile value <path>` loads the keys the endgame
hashes positions with from a file in the format of Macondo's Zobrist.Dump
(JSON), so that a search can be compared with Macondo's node for node;
otherwise the engine makes its own.

`play` plays a tile play for the player on turn as a game does: the tiles
go on the board, the cross-sets are brought up to date incrementally rather
than worked out again, the tiles come off the mover's rack (those it
holds), and the turn passes; nothing is drawn, and `rack` gives the mover's
rack afterwards. `takeback` takes the last move back (the CGP's lm, or
the last `play`), as inference does; `rack` gives the rack of the player
then on turn, which the position doesn't know. `cgp` writes the position's
first four CGP fields. The cross-checks use them to reach boards other
than by loading a CGP.

`minisim` runs the inference's mini-sim on the position: the top plays by
static equity, simmed on one thread for at most `iterations` iterations
under Macondo's classic Stop99 rule (checked every 64 iterations; it drops
plays it rules out and stops early), seeded as `go sim` is.

`autoplay` plays games between static players (best move by static
equity) on the position's board layout and lexicon. Game i is seeded with
SHA-256 of the master seed and i, both as big-endian u64s, which is how
Macondo's autoplay seeds its games, so the same command plays the same
games in both engines; with `pairs`, games 2i and 2i+1 share pair i's seed
and draw from a paired bag (each seat from its own end). `moves` lists each
move before the game's result.

`gen` lists the moves best first by static equity (a pass, listed only
when there is no tile play, gets equity -50); `gen raw` lists the tile
plays in the order the move generator makes them. `crosssets` prints one
`cs <row> <col> <h|v>` line per square and direction (rows and columns
from 0): the cross-set and the left and right extension sets as hex bit
masks (bit n = machine letter n), the cross-score, and whether the square
is an anchor. `leave` prints the value exactly as stored (a 32-bit float),
from the leave values the position's lexicon is played with (0 if it has
none). Equities are printed so that they read back as the same 64-bit
float.

## Error codes

`unknown-command`, `unknown-option`, `bad-value`, `bad-option`,
`bad-position <reason>`, `bad-move <move>`, `bad-go <parameter>`,
`unsupported-mode`, `no-position`, `busy`, `cannot-infer <reason>`,
`rack-too-big`, `bad-load`, `bad-name`, `bad-tiles`, `no-last-move`,
`data-not-found <path>`, `data-read-failed <path>`, `data-invalid
<path>`, `line-too-long`, and `sim-failed`, `endgame-failed`, `peg-failed`
when a search breaks.

## To decide

- Whether multiple named positions or searches can run at once.
- How lexicon data is passed to a WASM engine (bytes through postMessage,
  or URLs the worker fetches).
