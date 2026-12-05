# Golden files

Macondo's own answers, recorded by its Go engine before the Go engine was
removed. `src/golden/golden.zig` checks the engine against them through
SIU, as Macondo's cross-checks did against the Go engine. The Go writers
that made them are in git history (`zigcore/crosscheck/golden_*_test.go`).

These are the deterministic answers: move lists, scores, equities,
cross-sets and leave values. Seeded results (sims, inference, autoplay) are
pinned by the engine's own tests instead.

Moves are written in SIU's notation, as the engine writes them: tiles
played through in parentheses (`8G.S(CAT)TER`), `ex.ABC`, `pass`.

## positions-*.txt

One file per board case: a lexicon, its letter distribution and a board
layout. Each file holds the positions of two games, half of their moves
the top scorer and half any tile play, followed by 20 boards of random
tiles. The random boards add phonies and shapes that no game reaches.

```
case <lexicon> <distribution> <layout> <pre-endgame table: true|false>
position <CGP>
moves <count> <hash>
raw <count> <hash>
best <score> <equity bits> <move>[,<move>...]
board <hash>
leave <tiles or -> <value bits>      (game positions only, four each)
```

- `moves`: every move with its score and equity, as `<move> <score>
  <equity's float64 bits in hex>`, the lines sorted byte by byte.
- `raw`: the move generator's tile plays in the order it makes them,
  unsorted, as `<move> <score>`. Searches that keep the first of equal
  moves depend on this order.
- `best`: the best move by static equity, as the best-move search finds
  it: its score, its equity's bits, and every move of that equity. Any
  one of those moves passes.
- `board`: every square's cross-sets, cross-scores, anchors and extension
  sets, as the engine's `crosssets` lines, sorted.
- `leave`: the value of keeping those tiles, as float32 bits.

`hash` is the SHA-256, in hex, of the lines joined by newlines.

The case with a pre-endgame table uses Quackle's
(`strategy/default/quackle_preendgame.json`). Its exchanges' equities are
the engine's, not Go's: Go gave an exchange the table's adjustment as if it
had emptied the bag by the tiles thrown back, and the engine, as MAGPIE,
gives only tile placements one (4 positions' move lists rewritten, 124
exchanges, no best move changed).

## wordsmog-*.txt

The same records for WordSmog positions, where any arrangement of a word's
tiles is a word: two games each in NWL23 and CSW21, played on alpha DAWGs
(`.kad`). There are no `raw` lines, because the engine's WordSmog generator
makes moves in its own order, and no leaves.

## endgames.txt

Endgames from games played until the bag is empty, six for each board case
at 1 to 4 plies, and four for each 15x15 case solved for several moves:

```
case <lexicon> <distribution> <layout>
position <CGP>
endgame <plies> <value>
top <plies> <move> <value>,<value>,...
```

- `endgame`: the value at that depth, the spread the side on turn ends
  with, as `go endgame depth <plies>` finds it under
  `noforcedpass nosureout noprecisepure`. Those options leave out the
  proofs the Go solver lacked. The lines past the depth are played out
  greedily with the going-out bonus counted (MAGPIE's pick), where Go's
  playouts took the highest score alone, so these values are the
  engine's own, recorded when that pick was removed; the positions and
  depths are Go's.
- `top`: the values of the three best moves, in order, and then of the
  given move (the side's lowest-scoring tile play), with `top 3 also
  <move>` under the same options.

Node counts aren't kept: they depend on move ordering, which the engine's
search is free to improve.

## filters.txt

Go's filtering bots (Macondo's weaker levels) took a move with a chance
that depends on the words it forms: 0 for a word off the bot's common-word
list, otherwise a base chance, times a lower one for each word after the
first and, for a long word, a long-word chance and how findable it is.
These are every bot's chances on every third position of a game in NWL23,
CSW24 and RD29, and of a WordSmog game in NWL23:

```
case <lexicon> <distribution> <layout> <variant>
position <CGP>
filter <bot code> <count> <hash> <the bot's options in Go's terms>
```

The options are Go's: the common-word list and `filter <base> <long>
<parallel>`. `hash` covers the moves with a chance above 0, as sorted lines
`<move> <chance × 10⁹, rounded>`. The rounding is there because the engine
works out the long-word factor with its own logarithm, which can differ
from Go's in the last bit. The moves are all of them, or in WordSmog the
best 20 by equity, the pool the bot chooses from.

The engine values moves by costs in equity points instead: a chance c is
a cost of -ln c at temperature 1. The test runs `go gen` with `wordcost
-ln parallel`, `longcost -ln long` and `findslope 1`, whose trace gives
every move the bot could choose with its cost, and checks base e^-cost.

## mlvec.txt

The value net's input features for 13 candidates per turn (the
top-scoring move and 12 random ones, exchanges and passes included) in
two games each in NWL23 and FILE2017:

```
case <lexicon> <distribution>
position <CGP with its last move>
mlvec <opponent's turns since their last bingo> <move> <hash>
```

`hash` covers the engine's two lines for the move, `mlvec planes ...` and
`mlvec scalars ...`, as Go computed them.

## Word maps

The SHA-256 of NWL20's word map as Go's `cmd/make_wmp` made it, and of the
word graph it was made from, is `nwl20_golden` in
`src/data/wmp_maker.zig`. MAGPIE's maker agrees with it. The tests that
make NWL20's word map compare it with that hash, and skip when the word
graph on disk is a different one.
