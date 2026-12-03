# Golden files

Macondo's own answers, recorded by its Go engine before the Go engine was
removed. `src/golden/golden.zig` checks the engine against them through
SIU, as Macondo's cross-checks did against the Go engine. The Go writers
that made them are in git history (`zigcore/crosscheck/golden_*_test.go`).

These are the deterministic answers: move lists, scores, equities,
cross-sets and leave values. Seeded results (sims, inference, autoplay) are
pinned by the engine's own tests instead.

Moves are written in SIU's notation, except that each tile played through
is a dot (`8G.S...TER` for `8G.S(CAT)TER`), as the Go engine wrote them.
The test rewrites the engine's moves the same way before comparing.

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
(`strategy/default/quackle_preendgame.json`).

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
  `noforcedpass nosureout noprecisepure goplayout`. Those options value
  the lines past the depth as the Go solver did and leave out the proofs
  it lacked, so the values at a depth are its values.
- `top`: the values of the three best moves, in order, and then of the
  given move (the side's lowest-scoring tile play), with `top 3 also
  <move>` under the same options.

Node counts aren't kept: they depend on move ordering, which the engine's
search is free to improve.
