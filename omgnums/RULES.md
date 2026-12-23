# OMGNums rules (solver spec)

The rules the OMGNums solver implements. OMGNums is a crossword game of
equations: players lay number and operator tiles on a 15×15 board, and
every line they make must be a true equation.

Scope: two players.

## Equipment

### Board

15×15, with four kinds of premium square:

| Code | Colour | Name | Effect |
|---|---|---|---|
| `R` | red | Triple Equation (3E) | the whole equation scores ×3 |
| `Y` | yellow | Double Equation (2E) | the whole equation scores ×2 |
| `B` | blue | Triple Piece (3P) | the tile on it scores ×3 |
| `O` | orange | Double Piece (2P) | the tile on it scores ×2 |

The centre square (`*`, marked with a star) is a blue Triple Piece
square. The first play must cover it.

The layout is Scrabble's, with red for triple word, yellow for double
word, blue for triple letter and orange for double letter, except at
five squares: E5, K5, E11 and K11, double word in Scrabble, are Triple
Piece here, and so is the centre.

```
     A B C D E F G H I J K L M N O
 1   R . . O . . . R . . . O . . R
 2   . Y . . . B . . . B . . . Y .
 3   . . Y . . . O . O . . . Y . .
 4   O . . Y . . . O . . . Y . . O
 5   . . . . B . . . . . B . . . .
 6   . B . . . B . . . B . . . B .
 7   . . O . . . O . O . . . O . .
 8   R . . O . . . * . . . O . . R
 9   . . O . . . O . O . . . O . .
10   . B . . . B . . . B . . . B .
11   . . . . B . . . . . B . . . .
12   O . . Y . . . O . . . Y . . O
13   . . Y . . . O . O . . . Y . .
14   . Y . . . B . . . B . . . Y .
15   R . . O . . . R . . . O . . R
```

### Tiles

100 tiles. Racks hold 8.

| Tile | Count | Value | | Tile | Count | Value |
|---|---|---|---|---|---|---|
| `0` | 5 | 1 | | `11` | 1 | 4 |
| `1` | 6 | 1 | | `12` | 2 | 3 |
| `2` | 6 | 1 | | `13` | 1 | 6 |
| `3` | 5 | 1 | | `14` | 1 | 4 |
| `4` | 5 | 2 | | `15` | 1 | 4 |
| `5` | 4 | 2 | | `16` | 1 | 4 |
| `6` | 4 | 2 | | `17` | 1 | 6 |
| `7` | 4 | 2 | | `18` | 1 | 4 |
| `8` | 4 | 2 | | `19` | 1 | 7 |
| `9` | 4 | 2 | | `20` | 1 | 5 |
| `10` | 2 | 3 | | `+` | 4 | 2 |
| `-` | 4 | 2 | | `+/-` | 5 | 1 |
| `×` | 4 | 2 | | `÷` | 4 | 2 |
| `×/÷` | 4 | 1 | | `=` | 11 | 1 |
| blank | 4 | 0 | | | | |

60 number tiles (47 single digits, 13 two-digit tiles), 40 others.

- **Choice tiles.** `+/-` is played as `+` or `-`, and `×/÷` as `×` or
  `÷`. The player picks when placing it, and it keeps that meaning for
  good, in every equation that uses it, the same way a blank keeps its
  letter. It keeps its value of 1.
- **Blanks** stand for any one tile: `0`–`20`, `+`, `-`, `×`, `÷` or
  `=`. The blank's meaning is fixed when it is placed. It scores 0.

Single digits are `0`–`9`. Two-digit tiles are `10`–`20`.

## Plays

A turn is one of: place tiles, exchange, or pass.

### Placing tiles

- All placed tiles go in one row or one column. Together with the board
  tiles between and beside them, they form one unbroken line, the
  *main line*. It runs to the first empty square at each end and is at
  least 2 tiles long.
- The first play covers the star. Every later play uses at least one
  tile already on the board, within its main line.
- **Cross lines.** A placed tile with a board tile directly beside it in
  the other direction forms a *cross line*: the unbroken line through it
  in that direction. As in Scrabble, the main line and every cross line
  must be valid equations (below).
- A hook is a cross line: playing `4-1=3` across so that its `1` lands
  just above a vertical `5×0=0` turns that into `15×0=0`, which is fine.
- Parallel plays (tiles laid alongside a board line, like Scrabble's
  two-letter overlaps) can't happen: each placed tile would make a
  2-tile cross line such as `34`, and no equation is shorter than 3
  tiles (`6=6`). Nothing forbids them; they're just never valid.

Extending an equation at either end, or through the middle where there
are gaps, is an ordinary play under these rules, e.g.
`3+2×1=10×1-5` → `12÷3+2×1=10×1-5+1`, or `4+5=3×3÷1` →
`4+5=3×3÷1=81÷9`. Placing a digit beside a board digit changes that
number (`2` → `12`). That's allowed; the whole line just has to be valid.

### Valid equations

The tiles of a line, read in order (left to right, or top to bottom),
must match this grammar:

```
equation := side ( "=" side )+
side     := [ "-" ] number ( op number )*   ; no "-" before a lone 0
op       := "+" | "-" | "×" | "÷"
number   := big | digits
big      := one tile 10–20
digits   := 1 to 3 single-digit tiles; the first is not 0 unless it is the only one
```

What the grammar implies:

- There's at least one `=`, and there may be several: `6=6=6`,
  `2+2=4=8÷2`. A number alone is a side: `6=6`.
- Numbers: up to 3 digits (`120` from `1`,`2`,`0`; no 4-digit numbers).
  No leading zeros (`05`, `00`, `012`), but `0` alone is a number. A
  two-digit tile can't touch another number tile: `1` beside `10` is
  invalid, not 110.
- Minus as a sign: only as the first tile of a side, i.e. at the start
  of the line or right after `=` (`-6=4-10`, `-5=-5`, `-13=-13`). Never
  after another operator (`6+-13`, `2×-4=-8`). No leading `+`. A sign
  never goes on zero (`-0=0`): numbers are written as succinctly as
  possible, which is also why there are no leading zeros.
- Two operators never touch. No side starts with an operator other
  than that sign, and no side ends with one. No `=` starts or ends a
  line, and two `=` never touch.

Then evaluate each side:

- `×` and `÷` before `+` and `-`, each left to right.
- Exact rational arithmetic. Fractions are allowed anywhere: `2÷3=4÷6`,
  `6÷4=3÷2`, `1÷3×3=1`.
- Dividing by zero anywhere makes the line invalid (`5÷0`, `0÷0`).
  `0÷5` is 0.

The line is valid when every side has the same value.

### Scoring

The score of a play is the sum of the scores of every equation it forms
(the main line and each cross line), plus the bingo. Each equation
scores like this:

1. Add up the values of every tile in the line. A placed tile on `B` or
   `O`/`*` has its value tripled or doubled. Board tiles and premiums
   covered on earlier turns count at face value.
2. Multiply by the product of the `R` (×3) and `Y` (×2) squares this play
   covers in that line (two of them multiply: ×4, ×6, ×9).

Then, once per play, placing all 8 rack tiles adds 40 (a bingo).
Cross lines score exactly like Scrabble's cross words: a placed tile's
premiums count in each equation it is part of.

An example: `7-7=6×0` with the first 7 on `B`, `=` on `O`
and `×` on `Y`:
[(2×3) + 2 + 2 + (1×2) + 2 + 2 + 1] × 2 = 17 × 2 = 34.

### Exchanging and passing

- Exchange any number of tiles (1 to 8) instead of placing tiles, only
  while the bag holds 5 or more, and no more tiles than the bag holds:
  the new tiles are drawn before the old go back. With 5 in the bag, at
  most 5.
- A player may pass.

### Challenges

Double challenge. A wrong play is taken back and scores 0, and its
player loses the turn. If a challenged play is right, the challenger
loses their next turn.

## End of the game

- **Going out.** When the bag is empty and a player places their last
  tile, the game ends. That player adds twice the value of the
  opponent's rack. The opponent's score doesn't change.
- **Six scoreless turns.** When the players have made six scoreless
  turns in a row between them (passes, exchanges, plays taken back
  after a challenge), the game ends. Each player subtracts the value of
  their own rack (blanks are 0, not doubled). This doesn't apply until
  a play is on the board: before then the players may pass and exchange
  any number of times (an opening play taken back after a challenge
  doesn't count as one).

The solver ignores clocks.
