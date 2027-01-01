# This engine's SIU

The engine speaks SIU 0.3, specified in the open-protocols repository
(`siu/siu.md`, with a conformance harness in `siu/conformance/`; run it with
`bench/siu_conformance.sh`). This file covers only what is particular to
this engine: what it declares, its defaults, its own options and
parameters, how its searches behave beyond what the spec says, and the
debug commands the cross-checks use.

## Handshake and options

```
< id name MacondoZig <version>
< id protocol siu 0.3
< capability gen sim infer endgame peg auto stream stop seed top
< results heatmap scores lanes followups tiles outcomes pegtiles leave leaves leavetiles
< option name Threads type spin default 1 min 1 max 512
< option name EndgameHash type spin default 256 min 1 max 65536
< option name DataPath type string default ./data
< option name KWGPathPrefix type string default <empty>
< option name Lexicon type string default NWL23
< option name LetterDistribution type string default english
< option name Leaves type string default <empty>
< option name PreEndgameTable type string default <empty>
< option name WordMaps type combo default true var true var read var false
< option name WordMapMaxMB type spin default 0 min 0 max 65536
< option name WordMapBudgetMB type spin default 0 min 0 max 1048576
< option name RackTables type combo default auto var auto var true var false
< option name FullRacks type check default true
< option name Model type string default <empty>
< option name ModelVersion type string default 1
< option name OnnxRuntimeLib type string default <empty>
< option name OnnxThreads type spin default 0 min 0 max 512
< option name TritonUrl type string default <empty>
< option name TritonCompression type combo default none var none var gzip
```

- String options that may be empty (`KWGPathPrefix`, `Lexicon`,
  `LetterDistribution`, `Leaves`, `PreEndgameTable`, `Model`,
  `ModelVersion`, `OnnxRuntimeLib`, `TritonUrl`) are cleared with `value
  <empty>`, UCI's way, or no value at all. An empty `ModelVersion` is 1
  for a model file and the latest on a Triton server.
- `Lexicon`, `LetterDistribution`, `Leaves`, `PreEndgameTable`, `WordMaps`,
  `RackTables` and `FullRacks` are read when a position is set: a change
  applies from the next `position` on.
- `Leaves`: the leave values every search and bot values moves with, a
  file by name, in place of the lexicon's own: `leaves.klv2` (or
  `super-leaves.klv2`) names the lexicon's own, any other name a file in
  the lexicon's strategy folders (`strategy/<lexicon>/`, then that of the
  lexicon it derives from, or `strategy/` itself for one that derives from
  none, then `strategy/default/`), as Macondo finds a `leaveFile`. A file that isn't there refuses the position
  (`data-not-found`). The provenance's `leaves=` names the file. A rack
  info table (`RackTables`) is one leave file's: one is made or read for
  the file chosen.
- `PreEndgameTable` (the engine's own): the pre-endgame table every search
  and bot values moves with, a JSON array of adjustments indexed by tiles
  in the bag less tiles played plus 7, by name from the lexicon's strategy
  folders as `Leaves`, in place of the lexicon's `preendgame.json` (found
  as its leaves are: a lexicon without one of its own uses
  `strategy/default/preendgame.json`, fitted on NWL23 with the engine's
  bots, `autoplay ... pegfit`); `none` is no table, and
  `quackle_preendgame.json` is Quackle's. It applies to tile placements
  with tiles in the bag. The provenance line adds `preendgame=<file>`.
- An autoplay player takes its own of either (`autoplayer ... leavefile
  <file>`, `pegfile <file>`, `noleave`: Autoplay).
- `KWGPathPrefix` (the engine's own): the folder under `lexica/gaddag/`
  holding the word graphs and leaves, as Macondo's kwg path prefix lays
  out a data volume (the bot Lambda's: `2024`).
- `EndgameHash` sizes the table that endgames, pre-endgames and sims'
  endgame searches share, in MB: the largest power of two of 16-byte
  entries that fits, at least 2^20 (16 MB). Pre-endgames and a sim's
  endgame searches keep the table from one to the next (they value
  positions alike), so a bigger one makes such a sim faster (up to about
  1 GB for a sim from five tiles in the bag on 16 threads); it is made
  anew after a `go endgame`, or for another lexicon, letter distribution
  or board.
- `WordMaps` (the engine's own): the best-play search uses the lexicon's
  word map (MAGPIE's format) on 15x15 boards: `lexica/<lexicon>.wmp.zst`
  (zstd, about a sixth of the size), else `lexica/<lexicon>.wmp`. With
  `true` one is made from the word graph (a second or two) when there is
  no file, and written to `lexica/<lexicon>.wmp` for the next session
  where the data folder can be written to; `read` never makes one (it takes several times the
  map's size in memory); `false` uses none. A word map makes sims about
  three times faster. Making one uses at most seven eighths of the memory
  the machine has free (on Linux, MemAvailable, or less where a cgroup
  caps the engine); one that needs more isn't made (`info string wordmap
  <lexicon> not made: ...`) and the lexicon is played on its word graph.
  NWL23's, 122 MB, takes about 720 MB to make. `wordmap make` keeps to the
  same limit. A letter distribution that can't have a word map (more
  than two blanks, as a super game's) plays on the word graph, said once
  for each lexicon and distribution (`info string wordmap <lexicon> none
  for <distribution>: ...`); the lexicon's games with another
  distribution still get its map.
- `WordMapMaxMB`: a lexicon whose word map is larger is played on its word
  graph alone (0: any size; a plain file's size is checked before it is
  read, a compressed one's from its header).
- `WordMapBudgetMB`: the most word maps kept at once; the least recently
  used are given back when a position needs room for another (0: no
  limit).
- `RackTables` (the engine's own): a rack info table,
  `lexica/<lexicon>.<leaves>.zrit`, precomputes per full rack what the
  search works out before looking at the board (MAGPIE's, with exact leave
  values). `auto` uses one if it is there and matches the word graph and
  leaves; `true` also makes and saves one (about 20 s on every core and
  2.3 GB for English); `false` never. Faster, never different.
- `FullRacks` (the engine's own): the opponent's rack is full whatever
  the CGP knows of it, as in a game: it holds seven tiles (every unseen
  tile when seven or fewer are left), the unknown ones not in the bag, so
  the static equity sees the bag as it is and, with it empty, the
  opponent's rack as every unseen tile. `false` counts the opponent's
  unknown tiles as in the bag, as Macondo reads a CGP (the cross-checks
  against it).
- `Model`, `ModelVersion` (the engine's own): the value net, by name and
  version: `strategy/<lexicon>/models/<name>/<version>/model.onnx` under
  `DataPath`, else the same under `strategy/default/` (Macondo's layout,
  which Triton serves). The engine reads model files but never downloads
  one; choosing a lexicon's variant of a net is up to the interface. A
  model whose board takes uint8 gets its planes as bytes, else as floats.
  `info string error model-failed <name> <why>` if it can't be run: no
  file, a model of another alphabet, or no ONNX Runtime. With `TritonUrl`
  set the net runs on that server instead, by the same name and version
  (an empty version: the server's latest).
- `OnnxRuntimeLib`, `OnnxThreads` (the engine's own): ONNX Runtime's
  shared library, loaded the first time a net is run (its path, or empty
  for `libonnxruntime.so`, `.dylib` or `onnxruntime.dll` on the system's
  search path; 1.16 or later), and the threads each model runs on (0: ONNX
  Runtime's default). A build without the system's C library (the static
  Linux builds) can't load it.
- `TritonUrl`, `TritonCompression` (the engine's own): a Triton server's
  HTTP address (`host:port` or `http://host:port`; plain HTTP only, so a
  remote server is reached through a tunnel) to run the value net on,
  over Triton's HTTP protocol (KServe v2) with binary tensors; empty runs
  it on ONNX Runtime in the engine. `gzip` compresses the requests, for a
  server across a slow link; on the same machine it only costs time.
- Not offered: `WinPctTable`, `ChallengeRule`, `Variant`.

## Positions and data

- Data files are under `DataPath`, laid out as Macondo's `data/`:
  `letterdistributions/<name>`, `lexica/gaddag/<lexicon>.kwg` and `.klv2`
  (`super-<lexicon>.klv2` on the SuperCrosswordGame board),
  `strategy/<lexicon>/preendgame.json`. A lexicon without leaves of its own
  uses those of the lexicon it derives from (CSW19: CSW24's), else plays by
  score. `Leaves` and `PreEndgameTable` choose other files.
- Each search says what produced it first: `info string provenance
  engine=MacondoZig/<version> leaves=<leave file's name> winpct=default
  lexicon=<lexicon>`, and `preendgame=<file>` with a `PreEndgameTable`.
- A CGP's `-lm` is checked against the board: the new tiles there, the word
  whole, the play touching what was on the board before it, the score right
  when given; otherwise `bad-position bad-last-move`.
- In `moves`, what is known of the mover's rack (the CGP's racks to
  start with) follows the moves: a play takes its tiles off it, a phony
  shows tiles on it (each letter at least as many times as the phony
  has it), a pass leaves it as it was, and an exchange leaves it unknown.
- The opponent's known tiles (the CGP's opponent field) are dealt to them in
  sims, as Macondo's known opponent rack is; with the bag empty the
  opponent holds whatever is unseen. A read of their last move takes them
  to be tiles they kept (a phony's tiles, less those played since): see
  Infer.
- Moves are read only in SIU's notation, the one the engine writes:
  through tiles in parentheses as the letters they are (`8G.S(CAT)TER`),
  `ex.ABC`, `pass`. Through tiles unmarked or as dots, and Macondo's
  `exch.`, are `bad-move`.
- `position cgp <CGP> [moves ...] earlier <CGP>` gives, for two-turn reads
  (`carry`, see Infer), the position right after the opponent's play
  before their last, that play its `lm` (else `bad-position
  earlier-without-last-move`). The client picks it: the opponent's latest
  tile play or exchange before their last move, their moves between them
  only passes and phonies taken back. The position itself is as without
  it.
- `wordmap make <lexicon>... [dist <name>]` makes each lexicon's word map
  from `lexica/gaddag/<lexicon>.kwg` and writes it to
  `lexica/<lexicon>.wmp` under `DataPath` (byte for byte the word maps
  Macondo's Go maker made), for the distribution given (the `Distribution` option's,
  else `english`): `info string wordmap <lexicon> made from the word
  graph, <n> MB, in <ms> ms, written to <path>` for each, a lexicon whose
  alphabet can't have one (over 32 letters) said and skipped, then
  `wordmapok made <n>`. English takes about a second. An engine that can't
  write files answers `cannot-save`.
- `lexicon make <name> [dist <name>] from <path>` makes a lexicon's word
  graph (its DAWG and GADDAG, the bytes wolges' `buildlex <dist>-kwg`
  writes for the same words) from the word list at `<path>`, the rest of
  the line, as the user gave it (not under `DataPath`), and writes it to
  `lexica/gaddag/<name>.kwg` under `DataPath`, in the distribution given
  (the `Distribution` option's, else `english`). A line's word is its
  first field (up to a space, tab, comma or semicolon: a definition after
  it goes), less the marks lists put around words (`#`, `+`, digits...),
  in either case; empty lines and lines starting with `#` or `//` are
  skipped. It says `info string lexicon <name> <n> words from <m> lines,
  <k> skipped`, up to five of the skipped as `info string lexicon skipped
  line <i> <why>: <line>` (`why`: `unknown_letter`, `one_letter`,
  `too_long`), `info string lexicon <name> made, <n> MB, in <ms> ms,
  written to <path>`, then `lexiconok <name> words <n>`. A word map made
  from an earlier graph of the name (`lexica/<name>.wmp`) is removed, to
  be made again from this one. A lexicon the engine has loaded isn't made
  again (`lexicon-in-use`): a new engine makes it. CSW24 takes under a
  second (ReleaseFast), the engine using about 75 MB at its peak.
- **WordSmog** (CGP `var wordsmog` or `wordsmog_super`): any arrangement of
  a word's tiles is a word. The engine plays it out of the lexicon's alpha
  DAWG, `lexica/gaddag/<lexicon>.kad`. Every arrangement being a separate
  play, the move lists (`go gen top`, a sim's candidates, an inference's
  mini-sims) are pools of the best, as Macondo's: between 20 and 100, a
  pass always among them; a move given with `only` or `also` is checked on
  its own. There is no endgame or pre-endgame search
  (`unsupported-variant wordsmog`): `go auto` sims in every phase, and sims
  play their endgames out. No word maps or rack tables.
- **OMGNums** (CGP `var omgnums`; omgnums/RULES.md): a crossword game of
  equations, with no lexicon. The board is `OMGNums` and the tiles are
  `letterdistributions/omgnums`, unless the CGP names others; the leaves
  are `lexica/gaddag/OMGNums.klv2`. Racks hold eight tiles, a bingo is
  eight for 40, and an exchange needs five tiles in the bag and throws
  back no more than it holds. Moves come from the OMGNums move generator
  (`go gen`, and sims). There is no endgame, pre-endgame or inference
  search yet: `go endgame`, `go peg` and `go infer` are refused
  (`unsupported-variant omgnums`), and `go auto` sims. Notation:
  - Numbers 10 to 20 are bracketed (`[13]`), so that `123` is 1, 2, 3.
  - A blank played as a tile with no lower case is written after a `?`
    (`?5`, `?[13]`, `?+`); in a rack, `?5` is a blank and a 5.
  - A choice tile (`±`, `[×÷]`) played as an operator is `⊕ ⊖ ⊗ ⊘`.
  - The operators are `+ − × ÷ =` (Unicode minus, times and divide).
  - In CGP rows a digit tile is bracketed (`[5]`, `[?5]`), as a digit
    there counts empty squares; in an exchange too (`ex.[5][5]`), as
    `ex.5` is five tiles not shown.

## Searches

Every `go` but `go gen` runs in the background. Defaults and this engine's
own parameters, by mode:

| Mode | Parameter | Default | Meaning |
| --- | --- | --- | --- |
| gen | `top <n>` | 1 | |
| gen | `softmax <temperature>` | | A filtering bot's temperature (below) |
| gen | `wordcost <p>`, `longcost <p>`, `findslope <p>` | 0, 0, 0 | A filtering bot's costs in equity points (below) |
| gen | `commonwords <lexicon>` | | A filtering bot's common-word list (`ECWL`, `CGL`) |
| gen | `twos 0\|1` | 0 | With `commonwords`, any two-letter word of the game's lexicon passes too |
| gen | `seed <n>`, `trace 0\|1` | 1, 0 | A filtering bot's roll; each move it could choose first |
| sim | `candidates <n>`, `depth <n>`, `top <n>` | 15, 2, all | |
| sim | `also <m> ...` | | Plays simmed and reported whatever they rank, and kept: a best-arm run never merges them with similar plays, and when it stops (but for `stop`) samples each until it has as many samples as the most sampled play, on the same luck as the others' at the same ordinals; one that ends up ahead becomes the pick (Macondo's AvoidPruningMoves) |
| sim | `cap <n>` | 10000000 | Best-arm runs: stop once n rollouts per candidate are spent (no practical limit unless given; `go auto` and the searching autoplayers use 1000) |
| sim | `bestcap <n>` | 10000 | Best-arm runs: stop once the leader has n rollouts (0: no limit) |
| sim | `log <path>` | | Writes Macondo's rollout log to the file at `path` (emptied first) as the sim goes: its YAML records (as Macondo's Go sims wrote them), a record per iteration with every play, or per best-arm sample with its play (a bag cycle's first rollout), the same bytes as Macondo's Go sims on one thread. Closed before `bestmove`. `cannot-log` if the engine can't write files, `log-failed <path>` if it couldn't write |
| sim | `cycle 0\|1` | 0 | Best-arm runs: each sample a bag cycle (every unseen tile on the opponent's rack once), the elite bot's setting |
| sim | `leaves 0\|1` | 1 | With two tiles or fewer in the bag, search the endgames rollouts reach |
| sim | `leafbag <n>` | 2 | Search the endgames rollouts reach from positions with n tiles or fewer in the bag, those their last plies reach too |
| sim | `leafplies <n>` | 2 | How deep those endgame searches go; 0 plays the endgames out greedily, with no search |
| sim | `leafmargin <n>` | 100 | Search only those endgames whose player on turn leads or trails by n points or fewer; the others are played out with static moves |
| sim | `inferbudget <n>` | | Read the opponent's leave first, with n mini-sims (`useinference`: 200; 0: no read, even with `useinference` or `infertime`) |
| sim | `infertime <ms>` | | With `inferbudget`, stop the read this long after the start, the sim going on from what it measured; without it, read first for that long (as many mini-sims as fit: see Infer) |
| sim | `infertau <x>`, `infertaucap <x>`, `inferiterations <n>` | by bag, 0.1, 200 | The read's temperature pinned, its cap (0: none), a mini-sim's iterations (`go infer`'s `tau`, `taucap`, `iterations`) |
| sim | `inferplays <n>`, `inferplies <n>`, `inferrounds <n>` | 10, 2, 6 | A mini-sim's plays and plies, the read's refinement rounds (`go infer`'s `plays`, `plies`, `rounds`) |
| sim | `lastread` | | Deal from the read the last `go infer` kept (`keep 1`) instead of reading (see Infer); the read options are then ignored |
| sim | `summaries 0\|1` | 1 | Keep the summaries `result` queries read: for each play on each thread, so gigabytes for thousands of plays |
| sim | `carry <power>`, `carrybag <n>` | 0, 0 | A two-turn read (see Infer), with at least n tiles in the bag; the sim deals from it |
| infer | `budget <n>`, `top <n>` | 200, 100 | Mini-sims in all (with `movetime` and no `budget`: as many as fit in the time; see Infer); leaves listed |
| infer | `tau <x>`, `taucap <x>` | by bag, 0.1 | The softmax temperature, and its cap |
| infer | `iterations <n>`, `plays <n>`, `plies <n>`, `rounds <n>` | 200, 10, 2, 6 | A mini-sim's iterations, plays and plies; refinement rounds |
| infer | `trace 0\|1` | 0 | Each mini-sim's leave and likelihood first |
| infer | `keep 0\|1` | 0 | Keep the read once done, for `go sim lastread` (see Infer) |
| infer | `carry <power>`, `carrybag <n>` | 0, 0 | A two-turn read (below), with at least n tiles in the bag (0 power: none) |
| endgame | `depth <n>`, `top <n>` | 25, 1 | |
| endgame | `winout` | | Before searching, play the move that goes out and wins by the most, if any |
| endgame | `id` | off | Iterative deepening: search at 1 ply, then more, up to `depth`, so a search stopped by `movetime` or `stop` answers with the last depth it finished; without it the search is at `depth` alone |
| endgame | `stable <n>` | | Stop once the best move has been the same for n depths in a row (with `id`) |
| endgame | `noheur`, `nolists`, `alldepths` | | No greedy playout at the horizon; no incremental move lists; every depth (with `id`) |
| endgame | `noforcedpass`, `nosureout`, `noprecisepure` | | Value searches short of the game's end as Macondo does |
| endgame | `goorder`, `magpieorder`, `checklists`, `abdada`, `pvsplit`, ... | | For the cross-checks (`endgameFlag` in `src/siu/endgame.zig`) |
| peg | `depth <n>`, `top <n>` | 3, all | Plies of each endgame |
| peg | `model <pessimistic\|practical>` | pessimistic | How the turns after a play are played (below) |
| peg | `maxtilesleft <n>` | 1 | Only plays leaving at most n tiles in the bag (-1: all) |
| peg | `nested <n>` | 1 | Levels of our later turns with tiles in the bag that are solved (-1: all); the practical model solves every later turn, whatever it says |
| peg | `id` | off | Iterative deepening: solve at 1 ply, then 2, up to `depth`, each depth ranking the plays for the next one's cutoffs, and a solve stopped answering with the last depth it finished; without it, at `depth` alone |
| peg | `endgameid` | off | Search each endgame inside at 1 ply, then more, up to `depth`, rather than at `depth` alone (as Macondo's Go solver did): the same results, in more or less time |
| peg | `notiebreak`, `cutoff`, `skiploss` | | No spread tiebreak; stop a play that can't be best; stop at its first loss |
| peg | `skipdeeppass` | | At our later turns with tiles in the bag, try our pass only right after the opponent's (or when it is our only move): faster where plays leave tiles in the bag, and it can miss a pass that wins. The practical model: at either side's later turns |
| peg | `also <m> ...` | | Plays solved and reported whatever `top` and `maxtilesleft` say, never stopped by the cutoffs, and solved by the tiebreak if tied for first and emptying the bag (Macondo's avoid-prune) |
| peg | `outcomes` | | Each play's orderings with its line |
| peg | `eventuality <tiles>` | | Solve one ordering and explain it (`id` adds shallower passes it has no use for: send it without) |

### Gen

`go gen` answers at once. With `filter` or `commonwords` it is one of
Macondo's filtering bots (its weaker levels) value each move (in
WordSmog, of the pool for one move) at its static equity less what it
costs the level to find, in points: `wordcost` for each word a tile play
forms after the first, and for a main word of seven letters or more (in
every game) `longcost`, and `findslope` for each unit of -ln of its
probable findability (min(log10(draws) / (length - 1), 1), the draws
counted Zyzzyva's way with up to two blanks). Exchanges and passes cost
nothing. With `softmax <temperature>` the bot chooses a move with
probability proportional to exp(value / temperature), one roll a turn
from `seed`; without, it takes the move of the highest value (of equals,
the first by equity). With `commonwords`, a play forming a word off the
list (in WordSmog, with no anagram on it) is never chosen. The bot passes
only when it has no other move: no tile play or exchange, or none its
list allows. The temperature sets the strength; the costs keep a level's
flavour, plays making several words and bingos found less often, and at
the same strength the long-word costs move how often it bingos. With
`trace 1` each move it could choose comes first: `info filter move <move>
eq <e> cost <c> prob <p>` (without a temperature, prob 1 for the move
taken and 0 for the others). Macondo keeps its table of bot levels and
sends their numbers.

### Sim

- **Seeded as Macondo.** The game is seeded with SHA-256 of `seed`
  (default 1) and the turn (1 after a last move, else 0), the bag in
  machine-letter order: on one thread a sim is Macondo's single-threaded
  sim of the same position and seed, number for number; on several, the
  same in distribution.
- **Best-arm runs** (`stopcondition 90|95|98|99|99.9`), as the elite bot's:
  128 rollouts each, then mostly the leader and its closest challenger,
  until the leader is told apart, or `bestcap`, `cap`, the game decided,
  `stop` or `movetime`. No play is dropped. Samples fold in a fixed order,
  so the result is the same on any number of threads (not with endgame
  leaves: below). Bag cycles are off
  with known opponent tiles or an inference, as in Macondo.
- **Endgame leaves**: a rollout that empties the bag (two tiles or fewer
  in it) is scored by a 2-ply result-only search, as Macondo's sims do;
  only endgames within 100 points, each once a sim (one store for all the
  threads), deepening, and valued at the deepest depth finished if a
  million positions (`leafnodes`) stop it first (Macondo: 100 ms).
  The searches share the engine's endgame table, kept from sim to sim: a
  leaf's winner is exact, but the size of its final spread, and whether
  `leafnodes` stops it, depend on what the table already holds, so sims
  with leaves can differ a little from run to run and by thread count.
- **Enumerated endgames** (`leafenum <n>`): a play that empties the bag
  is scored by every endgame it can lead to (which of the unseen tiles
  the opponent holds, the player drawing the rest), each as likely as the
  sim deals it (at random, from the opponent's known tiles, or from an
  inference's leaves), when there are at most n of them, rather than by
  the endgames its rollouts happen to meet. They are searched before the
  rollouts, `leafenumplies` deep (4), after a 2-ply search finds them
  within `leafenumclose` points (25; 0 searches them all deep); those
  further apart than `leafmargin` are played out greedily. With a
  `movetime`, the enumeration gets at most half of it; a play whose
  endgames weren't all searched by then is sampled. The play's rollouts
  each meet one of its endgames and count the play's own win % and
  equity: its numbers have no sampling error. What it costs and gains:
  DECISIONS.md.
- **What the result lines add** to the spec's:
  - `info sim move ... iters <n> [endgames <n> endgamewp <pct>]
    [rollouttime <ms>] ... ply<k>iters <n>`: how many of the play's
    rollouts an endgame search scored (endgame leaves) and their win %;
    the time its rollouts took, added up over the threads; and the
    rollouts that reached ply k, with `ply<k>searched` those of them that
    reached it along an endgame search's line. A rollout scored by an
    endgame search goes on, for these figures and the summaries
    (heatmap, lanes, follow-ups), with the moves of the line the search
    found, up to the sim's depth: the searched plies (`leafplies`), a
    line a result-only search found rather than the best one (a player
    who loses whatever they play makes the move searched first, not a
    pass because its bound was the loosest: DECISIONS.md). It is
    scored by the search all the same. Past the line, it reaches no
    further ply.
  - `info sim status <reason> iters <n> rollouts <n> time <ms> threads
    <n> nodes <n> rolloutms <ms> [leafsearches <n> leafhits <n> leaffailures <n> leaftime <ms>]
    [enumplays <n> enumendgames <n> enumsearches <n> enumquick <n>
    enumtime <ms> enumqueued <n> enumemptying <n>]`: `iters` is a best-arm run's samples (a bag cycle's
    rollouts are one sample), `rollouts` every rollout, `time` the
    milliseconds since `go` (a read first included), `nodes` the moves
    the rollouts made and `rolloutms` the milliseconds since they
    started (after a read; an enumeration of endgames left out): their speed.
    Progress lines carry `rolloutms` too, and their `nps` is over it.
    With endgame leaves:
    the endgames searched, those found already searched, the searches
    that finished no depth, and their time added up over the threads;
    with enumerated endgames, the plays scored so, the endgames each can
    lead to, the searches, those the 2-ply search settled, the
    enumeration's time, and the plays queued to be enumerated of those
    that empty the bag.
  - `exact 1 exactendgames <n> exactlost <n> exacttied <n> exactlostpct
    <pct> exacttiedpct <pct>` on a play's line: it is scored by its
    enumerated endgames; of them, how many it loses and ties, and how
    likely the deal is to lead to a loss or a tie (why an exact play can
    be short of 100%).
  - `info progress ... enumsearches <n> enumjobs <n> enumendgames <n>
    enumrunning <0|1> enumemptying <n>`: with enumerated endgames, those
    searched so far of all there are to search (the plays queued times
    the endgames each has, `enumendgames`; `leafenum` caps the endgames
    a play may have), whether the enumeration is under way, and the
    plays that empty the bag. A first round of rollouts comes first (a
    best-arm run's minimum samples, 128 iterations of a plain run; at
    most a quarter of the `movetime`); the plays that empty the bag and
    are still in the running after it (within three standard errors of
    the leader's win %, or given with `also`) are enumerated, best
    first, until done or half the `movetime`; then the rollouts go on,
    an enumerated play's first-round rollouts scored again by its
    endgames. A first round cut short before every play has 8 rollouts
    queues all the plays that empty the bag, in the candidates' order.
    (zigcore/DECISIONS.md.)
- **Status reasons**: `threshold`, `cutoff` (decided), `sample-limit`,
  `best-arm-limit`, `iterations`, `movetime`, `stop`, `decided` (the game
  was over).
- **Summaries** for `result` queries cost about 1.5% of a sim's time.
  Follow-ups are tabled for plies 1 and 2, at most 2048 moves each. Every
  rollout is counted; on one thread the answers are what Macondo's Go sim
  stats read from its rollout log.

### Infer

Macondo's Go inference (rangefinder) in budget mode, so a seed gives the same read on one
thread: mini-sims of the position before the move (the opponent's ten best
plays and the one made, 2 plies, up to 200 iterations, the classic Stop99
rule) give each leave's likelihood. Every leave is measured if there are no
more than `budget`; otherwise 40% of the budget measures leaves drawn from
the prior, a model of how sub-leaves lift the likelihood imputes the rest,
and up to six rounds drawn from the posterior refine it (a leave of six
tiles, after a one-tile play, is read value first). An exchange is read
from leave values alone, with no mini-sims. `stop` or `movetime` ends a read
between batches with the posterior from what was measured.

**A read given a time and no budget** (`go infer movetime <ms>`, `go sim
infertime <ms>`) takes about that long: its first batch of mini-sims (twice
the threads, at least 8) is timed, its budget set to the mini-sims the rest
of the time holds, a tenth spared, and the read then goes as a read of that
budget, its exploration and refinement rounds included; the time stops it
if it runs over. The timed batch's measurements are not kept. Its reads
differ from run to run as the machine's speed does; a budget is what
replays.

**In a sim given a `movetime`**, the read gets at most half of it, whatever
its own budget and time: the rest is the rollouts'.

The summary line ends with `bits`, how far the read moved from the tile
counts alone: the posterior's KL divergence from the prior, in bits, as
Macondo's `InfoBits` (none for an exchange). Each leave line gives its
probability, its weight relative to the likeliest leave, its rank, its
prior (the chance of drawing it from the pool) and its likelihood (of the
play made, holding it), the weight being their product, and where the
likelihood came from: `measured <n>` (that many mini-sims), `imputed 1`
(from how its sub-leaves lifted the measured likelihoods), `valued 1` (an
exchange's, from leave values) or `known 1`. The summary comes first:

```
info infer leaves 9139 kept 4 tau 0.05 sims 200 measured 200 enumerated 0 known 0 bits 1.2
```

```
info infer leave NORS prob 0.0134 weight 1 rank 1 prior 0.00033 likelihood 0.53 measured 1
```

`result leave`, `result leaves` and `result leavetiles` look up any leave
after the read (Results).

**A sim from the read made** (`go infer ... keep 1`, then `go sim ...
lastread`): a read made with `keep 1` is kept once done, whatever
positions and other searches come after it, until the next `go infer`
(kept or not, refused or not) or `siunewgame`, or until a sim deals from
it; at most one read is kept. A sim of the same position (its `position`
command the same, word for word) can deal the opponent's racks from it,
with no new read: the sim writes the read's lines as its own read's and
its `result` queries answer from it, the read moving to it (a read is
dealt from once). With no read kept, or one of another position, the sim
is refused with `no-read` (`no-read other-position`).

**Two-turn reads** (`carry <power>`, given an `earlier` position): the
opponent's rack this turn was the leave they kept on their play before
and the tiles they drew to it, so the read of that play informs this one.
The engine reads the earlier position too (same parameters and seed; a
read given a time and no budget gives each read half of it, and a cap
from `movetime` or `infertime` covers both), and weighs each leave of
this turn's read by the mean, over the ways that leave and the tiles
played could hold a leave of the earlier read's size, of the earlier
read's likelihood ratio (its posterior over its prior), raised to
`power`: 1 takes the earlier read at its word, less tempers it (autoplay's
`carry`). When
their last move was a pass or a phony taken back, there is nothing new to
read: they hold the rack they had after the earlier play, so the earlier
read is held over to it, each of its leaves weighed by its chance from
the tiles unseen now and holding a phony's tiles (a read that would be
refused with `cannot-infer move-not-supported` is made). Nothing is
carried with fewer than `carrybag` tiles in the bag, when either read
fails, or when either is an exchange's.

After the read's own summary (none when held over) come `info infer read
earlier leaves ...`, the earlier read's summary, and `info infer-carry
power <p> held <0|1> leaves <n>`; the leave lines are the carried
posterior's. A carried read's lines keep this turn's prior, likelihood and
source, with the carried weight; a read held over has the earlier read's
leaves, each line ending `held 1` after its rank. `result` queries answer
from the carried posterior (a leave a held-over read doesn't list is
`excluded unlisted held 1`). In a sim the carry's lines follow the read's, `info infer skipped
NothingToCarry` when there was none to hold over.

Tiles known on the opponent's rack are in their leave for certain: they
come out of the pool, and the read is over the rest of the leave alone,
drawn from the tiles left as the tiles played are; every leave holds them
(`known <n>` on the summary line), and the sim deals from that. The whole
rack known (`cannot-infer rack-known`) leaves nothing to read, and more
tiles known than were kept (`known-not-kept`) can't be.

### Endgame

- **Progress**: once a second, `info progress time <ms> nodes <n> nps <n>`, with
  the best move of the last depth finished (`depth <d> spread <n> best
  <m>`) once there is one; and after each depth, its line.
- **Exactness.** A value is exact when no line behind it stopped short of
  the game's end; the search then stops, reporting the value at the depth
  asked for. A playout whose first move goes out, and the moves searched
  before a cutoff, don't count against it.
- **Forced passes** (MAGPIE's): a player whose only move is a pass, after
  a scoring turn, passes without the pass taking a ply.
- **Depths**: one ply at first, then two at a time, ending on the depth
  asked for (`alldepths`: every depth).
- **`top` and `also`**: each further best move from a solve of its own
  that leaves out the moves found (Macondo's `-multiple-vars`), each move
  given from a solve of it alone (`-also-solve-var`). A move of `also` is
  solved as deep as the best line was, with a `movetime` of its own once
  the solves before it are over, however they ended but for `stop` (a
  `stop` ends the search). A solve stopped before its first depth gives no
  line.
- **Moves given** (`only`, `also`): a one-tile play matches the move
  generator's however it is written (the line has the generator's), and a
  tile play the player can place but the generator doesn't make (a phony
  that stood) is solved as given; one the player can't place is a
  `bad-move`.
- **`winout`** is for bots that play to win: a move that goes out and wins
  is a sure win, which a search can only better by spread.
- Two scoreless turns end the game, as in Macondo's endgame mode.

### Pre-endgame

- **Progress**: once a second, `info progress time <ms> nodes <n> nps <n> endgames
  <n>` (the endgames' positions, and the endgames solved); how far through
  its depth the search is, once it has shared out that depth's work
  (`searching <plies> stage <solve|tiebreak> done <n> total <n> unit
  <plays|orderings|replies|racks>`: the depth being solved, whether it is the
  solve or the tiebreak after it, and of its jobs, those done and in all,
  each job a play, one ordering of a play's, an opponent's reply to a
  play in one ordering, or, with the practical model, a rack the opponent
  can hold after a play; jobs take very different times, so the share done
  is not the share of the time); with the best play of the last depth
  finished (`depth <d> points <p> best <m>`) once there is one; and after
  each depth but the last, its line.
- **Each depth's plays**: after each depth but the last, every play's
  results at that depth, `info pegplay depth <d> move <m>` and then what
  `info peg move` says of it (`top` and `also` as for those), before the
  depth's line (`info peg depth <d> endgames <n> time <ms> best <m> points
  <p>`), which ends them. An interface can show them as preliminary
  results until the search ends.
- **`also`**: as for the endgame, a one-tile play matches however it is
  written, and a tile play the generator doesn't make (a phony that
  stood) is solved as given.
- **Kept from one `go peg` to the next**: the nested pre-endgames solved
  (each one's verdict for every ordering and the play chosen), while the
  position, `depth` and `nested` are the same, and the endgames' table (see
  `EndgameHash`). An `eventuality` after the play's pre-endgame finds what
  that solved: on 13M P(AH) of the manual (1 ply), the LAG ordering alone
  searches 63,686 endgames, after the play's whole pre-endgame 282. The
  nested results are small (413 for that whole pre-endgame).

- **`model practical`**: both sides solve the pre-endgame. At every turn
  with tiles in the bag, the player on turn values each play over every
  ordering of the tiles they can't see, all equally likely, the other side
  answering the same way, and makes the best; of plays tied for best, each
  as often as the others. An ordering then comes to a chance of a win, a
  draw and a loss. `info peg status` ends with `model practical`; a play's
  `win`, `draw`, `loss` and `points` are sums of chances, to a thousandth;
  an ordering that a tie decides is `info outcome move <m> bag <tiles>
  outcome mixed count <n> win <p> draw <p> loss <p>`, the chances of one of
  its `count` orderings. Neither side draws conclusions from the other's
  plays.
- **`model practical` with `eventuality`**: for a play that leaves tiles in
  the bag, the `play` line ends with `model practical` (and the chances, if
  mixed), and after `drawn` come the turns its tied plays lead to, `info
  peg-eventuality step turn id <i> [from <choice>] side <us|opp> rack
  <tiles> opprack <tiles> bag <tiles> unseen <tiles> points <p> of <n> tied <k>`
  (the rack of the player on turn, what they can't see, their best plays'
  points over its `n` orderings, and how many tie; `from` the choice that
  led there), then the plays tied, the first 8 of each turn, `info
  peg-eventuality step choice id <j> turn <i> move <m> win <p> draw <p> loss
  <p>`, the solving player's chances after each for this ordering. A
  turn's choices average to the choice it comes from (if all are listed).

The default, Macondo's pessimistic model: each play valued over every
ordering of the unseen tiles, the opponent knowing the bag and trying every
reply; at our later turns with tiles in the bag, the play chosen across the
orderings we can't tell apart, each ordering's result the worst among the
plays tied for best. Orderings that differ only in tiles nobody draws are counted together
(from MAGPIE). The same results on any number of threads, but for which
plays the cutoffs stop.

### Auto

The elite bot's turn, by the tiles the player on turn can't see:

- **Seven or fewer: the endgame**, `depth` 2 × (unseen + tiles on the
  rack), at most 25, with `winout` and `id`: it stops at the first depth
  whose value is exact, and a search `movetime` stops plays the deepest
  depth it finished.
- **Eight (one in the bag): the pre-endgame**, its endgames 2, 3, 4 or 5
  plies deep as the spread is 100, 75, 50 or less, with `cutoff` and
  `id` (its endgames at that depth alone).
- **More: inference, then a sim** of the 100 best plays by static equity,
  as deep as the tiles unseen up to 14, else 5 plies: Stop99 best-arm runs
  (`cap` 1000, `bestcap` 10000, bag cycles), endgame leaves, the read's
  budget 1000 mini-sims (about 65 ms each on one thread). Nothing to read
  (no last move, a pass, a bingo) and the sim deals random racks.

Parameters: `movetime` caps the whole turn (default 180000, the bot
Lambda's limit); the read stops at `infertime` (default: a fifth of the
turn, at most 20000) with the posterior from what it measured, and the
sim has the rest. `inferbudget <n>` (0: no read), `depth`, `top`, `only`,
`also`, `threads`, `firstwin` (endgame), and the sim's `seed`,
`candidates`, `iterations`, `stopcondition`, `cap`, `bestcap`, `leaves`,
`leafbag`, `leafplies`, `leafmargin`, `leafnodes`, `leafenum`,
`leafenumplies`, `leafenumclose`, `summaries`, `infertau`, `infertaucap`,
`inferiterations`, `inferplays`, `inferplies`, `inferrounds`, `carry` and
`carrybag` are passed on; any other parameter refuses the `go`.

## Autoplay

Games between two bots, the game loop in the engine (Macondo's `autoplay`
sends one command and writes the lines to its logs):

- `autoplayer <1|2> <name> gen [<gen options>]` sets player 1 or 2: the
  name the log gives it, and `go gen`'s options: none for HastyBot, or a
  filtering bot's (`filter`, `commonwords`, `twos`). Kept until changed.
  `random <temperature> <bag>` is Macondo's RANDOM_BOT_WITH_TEMPERATURE:
  while more than `bag` tiles are in the bag, a softmax over static
  equity (`temperature` in points) across the best 50 moves, drawn from
  the game's seed as a filtering bot's rolls are; then the best move.
- `autoplayer <1|2> <name> auto [<options>]` sets a searching bot, which
  plays the elite bot's turn as `go auto` chooses its search (the
  endgame with seven tiles or fewer unseen, the pre-endgame with eight,
  else a best-arm sim of the best moves by static equity), seeing only
  its own rack and the opponent's last move. `sim 0`, `endgame 0`, `peg 0`
  go without that search, the best move by static equity in its place.
  The sim: `depth <n>` every sim that deep (without it, as deep as the
  tiles left in the late game, else `minplies <n>`, default 2),
  `candidates <n>` (100), `stopcondition <c>` (99), `cap <n>` (1000),
  `bestcap <n>` (10000), `cycle 0|1` (1), `leaves 0|1` (1), `leafbag
  <n>` and `leafplies <n>` (as `go sim`'s: 2 and 2), and
  `inferbudget <n>`, an inference read of that many mini-sims first
  (default none), with `infertau`, `infertaucap`, `inferiterations`,
  `inferplays`, `inferplies` and `inferrounds` as `go sim` takes them. `oracle` deals the opponent the leave they
  really kept, in place of the read (Macondo's oracleInference: the most
  a read could give); a read is still made, and graded. `carry <power>`
  makes two-turn reads (0, the default, none), from `carrybag <n>` tiles
  in the bag up (default 0): the bot keeps its last read in the game, and the read of
  the opponent's next play is reweighted by it (rangefinder/carry.zig:
  each leave by the mean of the earlier read's likelihood ratio, to the
  power, over the ways the earlier leave fits in this turn's rack, the
  leave and the tiles played); after a pass of theirs or a phony taken
  back, which leave nothing to read, the earlier read is carried over to
  the rack they still hold (a phony's tiles in it). The read graded in
  the log is the read itself. Each game's
  searches run on its worker's thread, with the game's own endgame table
  (`gamehash`), seeded by the game's seed and the turn: a run plays the
  same games on any number of workers. No time
  limits: the budgets bound the searches.
- `autoplayer <1|2> <name> ml [model <name>] [candidates <n>] [decided
  <x>]` sets the ML bot (Macondo's FAST_ML_BOT): the best `candidates`
  moves by static equity (50), each valued by the value net (`model`, else
  the option `Model`) in the position right after it, the best value
  played; equal values (within 10^-6) go to the play using more tiles.
  Once the best value is `decided` (0.97; 0: never) or beyond either way,
  the moves within 0.01 of it go by expected final spread: the spread
  after the move plus the net's predicted change to the end. With the bag
  empty it plays the best move by static equity. The net is opened when a
  run or turn starts (`model-failed`); every game of a run shares it.
- Every kind of bot takes its own equity values, in place of the
  lexicon's: `leavefile <file>` and `pegfile <file>`, a leave file and a
  pre-endgame table from the lexicon's strategy folders as Macondo finds
  a player's `leaveFile` and `pegFile` (`leaves.klv2` is the lexicon's
  own leaves, `pegfile none` no table), or `noleave`, neither (Macondo's NO_LEAVE_BOT: score and
  the opening and endgame adjustments alone). They value the bot's moves,
  its searches' moves for both sides, and its reads. The files are read
  when `autoplay` starts (`data-not-found`, `bad-name`).
- Every kind of bot takes quick endgames, Macondo's for bots that don't
  solve endgames: `quick <plies>` searches its turns once the bag is
  empty, that many plies deep (no iterative deepening), the leaves valued
  by greedy playouts, looking only for the result (the window (-1, 1));
  `quickmargin <points>` only when the spread is at most that either way
  (default 0, every endgame). It generates over the lexicon's word graph
  (one pruned to the endgame's tiles costs more to make than a search this
  shallow saves), has no time limit (its depth bounds it), and each solve
  starts from an empty table of 2^18 entries. A searching bot with the
  endgame solves it instead.
- `go turn <1|2> [seed <s>] [turn <n>] [oppbingo <n>]` plays one turn of autoplayer 1
  or 2 on the position, for a game another program referees (Macondo,
  against a custom bot): its move as its turn in `autoplay` would be
  chosen (its quick endgames and equity values; a searching bot sees its
  own rack and the last move), its rolls and searches seeded by `seed`
  and the turn number `turn`. The position gives the mover's rack and the
  last move; with `FullRacks` the opponent's unknown tiles are on their
  rack, not in the bag, as in the refereed game. `oppbingo` is the
  opponent's turns since their last bingo (all of their turns if none),
  which the ML bot's features read (default 0). It answers `info turn eq
  <equity>`, the move's equity as the bot valued it (the autoplay log's
  `equity`), then `bestmove <move>`, before taking the next command.
- `autoplay games <n> seed <s> log [pairs] [threads <t>] [gamehash <mb>]
  [openings <mean> <temperature> <topn> <uniform>]` plays n games on
  the position's layout and lexicon, in the background on `threads`
  workers (the `Threads` option's by default), each game's endgame table
  `gamehash` MB (256 by default; at least 2^24 entries, 256 MB); `stop` ends it once the
  games under way are done. Game i is dealt from automatic.DeriveSeed(s,
  i) and player 1 moves first in even games; with `pairs` (n even), pair
  i is one seed played twice from a paired bag, the players swapping
  seats. A filtering bot's rolls come from its game's seed. With
  `openings`, each game's first K plies are sampled rather than played
  by the bots (Macondo's random openings): K is an exponential draw of
  mean `mean`, rounded; a sampled ply is, with probability `uniform`, any
  move alike, else a softmax over static equity (`temperature` in
  points; the best move below 1e-6) across the best `topn` (0 for 50).
  The draws are seeded from the game's seed, so a pair's two games sample
  the same opening.
- `autoplay games <n> seed <s> log ... pegfit <rollouts> <values>` fits a
  pre-endgame table (game/pegfit.zig, as MAGPIE's pegfit): in each
  position with 1 to `values - 1` tiles in the bag, the best play of each
  class (each table index a tile placement reaches; the base class, index
  `values`, for the rest and the exchanges) is played to the game's end
  `rollouts` times by the autoplayers, the opponent's rack and the bag
  dealt afresh, alike for every class. Each position writes `pegfit
  <game> <turn> <bag> <spread> <rollouts>` and ` <class>:<equity>:<spread
  change sum>:<win sum>` per class (the equity without the players'
  table), in place of the turn rows; `zigcore/bench/pegfit.py` fits them.
  Not with `pairs` or `openings`.
- Each game's lines come together, games in the order they finish:
  `logturn <row>` per turn and `loggame <row>` per game, Macondo's autoplay
  log rows (`playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore`;
  `gameID,<p1>_score,<p2>_score,<p1>_bingos,<p2>_bingos,<p1>_turns,<p2>_turns,first`,
  and with `pairs` the pair and whether its games diverged; when a bot
  reads, every turn's row has Macondo's read columns,
  `inferCount,trueLeave,truePost,truePrior,liftBits,trueRank,inferLeaves,trueMeasured`
  (the read's leaves, and its grade on the leave the opponent kept:
  infer.Grade), empty on a turn without a read; when a bot carries its
  reads (`carry`), then `carryBits`, how far the carry moved the share of
  the leave the opponent kept (log2 of carried over raw), empty on a turn
  not carried; with `openings`, each
  turn's row ends with the game's K), player IDs
  `p1` and `p2`, game IDs `seed:` and the seed in URL-safe base64. Then
  `autoplayok games <n>`, the games played.

## Results

`heatmap`, `scores`, `lanes`, `followups` (plies 1 and 2) and `tiles` after
a sim; `outcomes` and `pegtiles` after a pre-endgame; `leave`, `leaves`
and `leavetiles` after `go infer`, or after a sim that read first. Kept
until the next `position`, `go` or `siunewgame`.

| Query | Answer |
| --- | --- |
| `result leave <tiles> ...` | Each leave's line as `go infer` writes it, whatever its rank. One left out of the posterior says why: `excluded ruled-out` (measured, likelihood 0) or `excluded negligible` (a weight under 10^-15 of the likeliest), with its prior and what was measured (`likelihood <y> measured <n>`) or `imputed 1`; one they can't have kept (the wrong length, without the known tiles, tiles not unseen) is `excluded impossible` |
| `result leaves [contains <tiles>] [top <n>]` | The likeliest leaves holding those tiles (default 100), then `info infer matched <n> prob <p>`: how many leaves hold them and their chance in all |
| `result leavetiles` | `info infer leavetile <t> prob <p> expected <x>` for each tile they may have kept: the chance they kept one at least, and how many on average |

## Not yet implemented

Triton as a backend for the value net.

## Debug and test commands

Used by the cross-check harness.

| Command | Answer |
| --- | --- |
| `gen` | Every move, best first by static equity (`move <m> score <n> equity <x>`), then `genok count <n>` |
| `gen raw` | The tile plays in the order the generator makes them |
| `crosssets` | `cs <row> <col> <h\|v> set <hex> score <n> anchor <0\|1> lext <hex> rext <hex>` per square and direction, then `crosssetsok` |
| `leave <tiles>` | The leave value as stored (a 32-bit float) |
| `winpct <spread> <unseen>` | The win table's chance of winning `spread` ahead with `unseen` tiles unseen (the bag and the opponent's rack), the spread clamped to ±300: `winpct <p>` |
| `autoplay games <n> seed <s> [pairs] [moves]` (no `log`) | Games between static players, seeded as Macondo's autoplay, played at once; `game <i> score <a> <b> turns <t>`, then `autoplayok` |
| `minisim plies <n> plays <n> iterations <n> seed <s>` | The inference's mini-sim, reported as a sim |
| `play <m> [rack <tiles>]` | Plays a tile play as a game does, cross-sets brought up to date incrementally; `playok score <n>` |
| `takeback [rack <tiles>]` | Takes the last move back, as inference does; `takebackok` |
| `cgp` | The position's first four CGP fields |
| `mlvec [oppbingo <n>] <move>` | The value net's features of a move in the position, the opponent's turns since their last bingo given (0 if not): `mlvec planes` and the indexes of the board planes' ones, `mlvec scalars` and the scalars as hex f32 bits, then `mlvecok` |
| `mleval [oppbingo <n>] <move> ...` | The value net's answers (`Model`) for moves in the position, as one batch (`oppbingo`: the opponent's turns since their last bingo): `mleval <move> value <v> spread <s> [oppbingoprob <b>] [oppscore <o>]` each (f32 bits in hex; spread 0 if the model has none; the chance the opponent bingos next and their predicted score where it has them), then `mlevalok` |
| `load lex <name> [dist <name>]` | Loads data ahead of time |

`setoption name ZobristFile value <path>` takes the endgame's position keys
from Macondo's Zobrist.Dump, so that searches compare node for node.

## Error codes besides the spec's

`unsupported-variant`, `unknown-option`, `bad-value`, `rack-too-big`, `bad-load`, `bad-name`,
`bad-tiles`, `no-last-move`, `bad-result` (a result query's arguments), `bad-wordmap`, `bad-lexicon`, `bad-winpct`, `cannot-save`,
`cannot-read` (no way to read a file the user names), `no-words <path>`, `lexicon-in-use <name>`, `lexicon-too-big <name>`,
`save-failed <path>`, `cannot-log`, `log-failed <path>`, `data-not-found <path>`,
`data-read-failed <path>`, `data-invalid <path>`, `line-too-long` (over 8 MiB), and
`sim-failed`, `endgame-failed`, `peg-failed`, `infer-failed` when a search
breaks.

## To decide

- Whether several positions or searches can be held at once.
- How a WASM engine gets its data files.
