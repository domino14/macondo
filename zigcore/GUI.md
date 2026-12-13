# The GUI

Step 19 of `PLAN.md`: a desktop app for analyzing and playing, on the same
Go library as the shell, its searches over SIU. This is the review it
starts from: what the three existing front ends do, what the new one keeps
and adds, what each feature needs from the Go side and the engine, and the
order of the work.

## Principles

- **The engine thinks, Go referees, the frontend draws.** Every search is
  the engine's (`siuengine`). Game state, rules, records, data and updates
  are Go's (`game`, `board`, `gcgio`, `cgp`, `gameanalysis`, `installer`,
  `config`). The frontend holds no rules: it shows what Go says and sends
  what the user does. Live scoring while typing is the one exception (see
  Entering moves).
- **One board** for the GUI and `macondo render` (see Board). liwords keeps
  its own; ideas can move over later.
- **Everything the engine knows can be seen.** Sims, reads, endgames and
  pre-endgames stream `info` lines and keep results (`SIU.md`, Results);
  each gets a view, live while the search runs.
- **Keyboard first.** Every action has a key; a mouse is optional.

## What exists

| | jade (`~/code/jade`) | liwords (`liwords-ui`) | `macondo render` |
| --- | --- | --- | --- |
| Stack | Wails 2, React 19, Mantine 8, three 0.181 with react-three-fiber 9 and drei | React 19, antd 5 (moving to Mantine), three 0.160, react-dnd, recharts, zustand, TanStack Query, wolges-wasm | One HTML template (`shell/render_template.html`, `go:embed`), three 0.160 from a CDN |
| Board | 3D only, one scene with a top-down orthographic camera for "2D"; table, clock, HDRI | 2D DOM grid with 13 tile and 12 board themes, light/dark, flip; 3D scene (`board3d/scene.ts`, a port of Macondo's template) with tile and board colors, PNG export | 3D scene; heat map overlay; tile and board colors; PNG export |
| Entering moves | An arrow only; liwords' placement and scoring code copied but unused | Arrow and typing, drag and drop, blanks with Shift, live score, exchange and blank dialogs, rack editor | None |
| Game editor | None | Annotated-game editor: racks settable, an unknown rack drawn from the pool, editing a past move truncates and replaces (amendment), challenges with a words-challenged dialog, passes, exchanges, penalties | None |
| Analysis | None | Volunteer results (mistake index, per-turn table, top sims, top pre-endgame plays, endgame lines); a lab on wolges-wasm (sim, endgame, pre-endgame, read panels; threat and hook overlays; what-if moves) | Heat map of one play's replies |
| Other | GameDocument protobuf as bytes across the Wails boundary; `.gcg` file association | Scorecard, unseen pool (two layouts), comments, notepad, freehand drawing, definitions on hover, word check, blindfold mode, puzzles | |

jade's game state comes from liwords' `cwgame`, not Macondo's `game`, and
it reaches no engine. Its 3D board and Mantine shell are the parts to keep.
liwords has the most to borrow: its placement model, its editor and its
lab's panels are the reference for this app's entry and analysis, and its
3D scene is already a port of Macondo's.

## Architecture

```
React frontend (Mantine, react-three-fiber)
   │  Wails bindings: calls in, events out (protobuf bytes)
Go app layer (gui/): game sessions, the engine session, view models
   │
Go library: game, board, gcgio, cgp, gameanalysis, simstats, inference,
            installer, config, siuengine
   │  SIU over pipes
macondo-zig
```

- **Wails 3**: the OS webview, so the app stays small; multiple windows
  (a board on one screen, analysis on another), bindings generated from
  the Go code, events. jade is on Wails 2: its frontend moves over, its
  Go side is replaced.
- **Frontend:** React 19, TypeScript, Vite; Mantine for the UI (liwords is
  moving to it too); react-three-fiber and drei for 3D; zustand for app
  state. Protobuf bytes across the boundary, decoded with `@bufbuild`
  (jade's choice: Wails otherwise mangles byte fields).
- **One engine process, one search at a time.** While a search runs (a
  sim, a read, an endgame, a pre-endgame, a game's analysis), every action
  that would start another is disabled, a move list and a net evaluation
  included, and a Stop button ends it; the results so far stay to look at.
  The app layer owns the engine and gives the frontend one busy state:
  what is running, since when, and how far it has got.
- **Events.** Engine `info` lines become typed events (sim row updates,
  progress, endgame lines, pre-endgame plays), throttled to the display's
  frame rate.
- **Where the code lives:** `gui/` in this repository, a second `main`
  beside `cmd/shell`, built and released with it. jade's useful parts move
  here.

## Board

One board package in this repository, a react-three-fiber scene (from
liwords' `scene.ts`, itself a port of Macondo's template, and jade's rack
and cameras), used by the GUI and built into `macondo render`'s page
(`go:embed`) in place of the template. liwords keeps its own board.

- **2D is the same scene seen from above:** a perspective camera far away
  with a very narrow field of view, which looks orthographic. Turning to
  the 3D view animates the camera (a dolly zoom), so the two are one view
  with a smooth change between them. The distance needs a logarithmic
  depth buffer (or tight near and far planes) so tiles don't flicker into
  the board, and letters drawn as signed-distance-field text (drei's
  `Text`) so they stay crisp when the board is small.
- **Overlays**, the same in both views:
  - heat map of a play's replies or follow-ups (`result heatmap`);
  - lanes (`result lanes`): rows and columns a play opens or closes;
  - threats: the opponent's best reply per square;
  - hooks: front and back hooks on empty squares;
  - the tentative play with its live score; the last play;
  - arrows for a line (endgame, pre-endgame eventuality);
  - freehand drawing.
- **Animation:** tiles placed, taken back and drawn; a play shown and
  undone while browsing a line.
- **Themes:** tile and board colors (liwords' palette as a start), light
  and dark, flip.
- **Fonts and HDRIs bundled**, not fetched from the web (jade and the
  template load them from threejs.org and a CDN).
- **Export:** PNG.

## Entering moves

liwords' model, against Macondo's game:

- Click a square for an arrow (click again to turn it); type the word,
  skipping tiles on the board; Shift for a blank; Backspace takes back;
  Enter plays. Drag and drop from the rack and on the board.
- **Live score** in the frontend (liwords' `tile_placement.ts` and
  `scoring.ts`, already in jade) so typing never waits; Go checks the play
  when it is made (legality, words formed, phonies under the game's
  lexicon).
- **Racks are optional.** Set ours or theirs (rack editor: type it, or
  pick from the unseen tiles with counts). A play by a player whose rack
  isn't known draws its tiles from the unseen pool, as liwords' editor
  does; the rest of their rack stays unknown.
- **Exchanges, passes, challenges** (the challenge rule's dialog: which
  words, the bonus or the lost turn), phonies taken off, time penalties.
- **Editing the past:** go back and play or set a rack: the game is
  truncated there and continues from the new move (liwords' amendment).
  Or branch: the variations tree (`var` in the shell) keeps both.
- **Going through a game:** Home, PageUp/PageDown or `,`/`.`, End; a
  scorecard to click.

## Views

Each maps to what the engine and Go already give.

| View | Shows | From |
| --- | --- | --- |
| Moves | Move list: score, leave, equity; net value column (`mleval`); click to show on the board | `go gen`, `mleval` |
| Sim | Live table: win % ± interval, equity ± interval, iterations, pruned; per ply mean score, spread and bingo %; hold, drop or add a candidate (the board's play); stop, continue | `go sim` `info sim`, `info progress`, `also` |
| Sim detail (per play) | Heat map of replies and follow-ups; follow-ups (opponent's replies, our next plays with the draws they need); score histograms; lanes; tile chances | `result heatmap`, `followups`, `scores`, `lanes`, `tiles` |
| Read | The opponent's likeliest leaves and their sources; per tile held against chance; rack shape | `go infer`, `result leaves`, `leavetiles`; `inference` |
| Endgame | Best lines with spreads, exact or not, depth reached; step through a line on the board | `go endgame` `info endgame` (multiple lines) |
| Pre-endgame | Plays with wins, draws and losses, spread; each play's outcomes by bag order and by tile; an eventuality explorer: pick an order, step through our play, the draw, their deciding reply, nested levels | `go peg`, `result outcomes`, `pegtiles`, `info peg-eventuality` |
| Explain | The AI explainer's answer for a move, in a side panel | `explainer` |
| Game analysis | Per-turn table (mistake size, played against best, the best's sims or lines); mistake index and estimated Elo per player; a win % graph across the game; click a turn to go there | `gameanalysis` |
| Unseen | The unseen pool (two layouts), bag against their rack; draw odds for the next turn (a blank, an S, a bingo) | Go (`game`); the odds are new, Go |
| Word tools | Check words; a play's words formed, hooks and anagrams; definitions where a lexicon has them | Go (`lexicon`) |
| Engine | Threads, table size, speed, busy state, stop | `siuengine` |

## Modes

- **Analysis** (the default): a game loaded or entered, with the views.
- **Play the computer:** HastyBot, BestBot (`go auto`), the weaker levels,
  the value net's bot. Choose who starts, the lexicon, the challenge rule,
  optional clocks; show or hide the bot's thinking; analyze the game when
  it ends.
- **Volunteer:** the app analyzes Woogles games, full screen: the game
  being analyzed plays out on the board turn by turn as the analysis
  reaches it, its sim's plays stream beside it, with the turns analyzed.
  Everything else waits; one button stops it (after the current job, or
  at once, handing the job back). Before it, a speed test and the API key;
  after, a history of the games analyzed (the time each took, a link to
  its analysis on Woogles).
- **Library:** games analyzed (`analysis.db`), batches, a player's mistake
  index over time; import from Woogles (a URL, a username), cross-tables,
  GCG files, a folder.
- **Puzzles** (later): Macondo's puzzle generator, or puzzles from the
  user's own mistakes.
- **Autoplay** (later): bot matches with results as win % with an
  interval.

## Settings and data

- Lexica: the list available, download with progress, the default.
- Value nets: CPU (ONNX Runtime, downloaded) or Triton (address,
  compression), the net per lexicon.
- Engine: threads, endgame table size.
- AI explainer: provider, model, key.
- Woogles: API key (volunteer, imports).
- Updates in the app: check, download with progress, restart
  (`installer`, as `update` does).
- Settings are saved as the shell saves them (`config.Persist`): the
  shell and the GUI share one config file.

## The Go side

What the app layer needs from the library; most of it exists for the
shell.

| Need | State |
| --- | --- |
| Game sessions: new, load (GCG, CGP, Woogles, cross-tables), navigate, play, set racks, challenge, undo, amend, variations, export | In `game`, `gcgio`, `cgp`, `worker`; the shell's controller holds it today (`shell/shell.go`): move it into a library both front ends call |
| Placing a play from the board (coordinates and tiles) with its score, words and validity | `game.ValidateMove`, `board.FormedWords`; one call returning all three |
| Draw odds | New |
| An engine session with its busy state, stop, and typed events | New, over `siuengine` |
| Analysis of a game, with progress events | `gameanalysis` (has a progress callback) |
| Volunteer loop with events (job claimed, turn analyzed, done) | `volunteer`, shared with the shell; the analysis's events through `gameanalysis.Watch` |
| Install, update, data downloads with progress | `installer`, `lexicon`, `game` (nets, ONNX Runtime) |
| Settings | `config` |

From the engine, nothing is missing for the first release. Threats (the
opponent's best reply per square, as liwords' lab shows it) need a new
result: the best play over each square from a move list of the
opponent's, which the engine can make (`go gen` for the other side).

## Milestones

1. **Skeleton:** the Wails app in `gui/`; the board (top-down and 3D,
   with the change between them, in its styles)
   drawing a loaded game; going through it; the move list; the app's
   icon. Loading games (`gamesource/`) is shared with the shell.
2. **Entering moves:** typing and dragging, racks, unknown racks,
   challenges, amendments, variations; the Go game session library that
   edits a game's record, shared with the shell.
3. **Analysis views:** sim with its details and overlays, read, endgame,
   pre-endgame with the eventuality explorer, the AI explainer, the net
   column; the engine session (busy state, stop).
4. **Game analysis and volunteer mode;** the library.
5. **Settings, data downloads and updates in the app;** packaging (signed
   and notarized on macOS, an installer on Windows): this is 1.0.

After 1.0: playing the computer; the board in a browser, the engine in
WebAssembly (step 20 of PLAN.md), as an analysis board on Woogles; then
puzzles, autoplay, word tools, draw odds, multiple windows, translations.

## Checklist

Checked off in the commit that finishes each item.

**1. Skeleton**

- [x] The Wails 3 app in `gui/`, built and tested in CI
- [x] The board: top-down and 3D with the change between them, in three
      styles: Lagoon (flat, teal; the default), Studio (macondo render's,
      with tile and board colors), and Woogles (woogles.io's board, drawn
      in the page from its own styles, from above only)
- [x] Loading games (`gamesource`): GCG files, Woogles, cross-tables, a
      GCG's URL, a CGP
- [x] Going through a game: keys, the scorecard
- [x] The move list
- [x] The app's icon; its desktop entry on Linux
- [x] The full view: the board alone, the unseen tiles beside it, the rack
      keeping what the move shown leaves; a picture of the board (its heat
      map too) saved as a PNG

**2. Entering moves**

- [x] Arrow and typing, blanks with Shift, Space and Backspace, live score
- [x] The rack's tiles clicked one at a time after a square (a blank asks
      for its letter), for those without a keyboard
- [x] Racks set or unknown (a play by an unknown rack draws from the pool)
- [x] The rack editor picks from the unseen tiles
- [x] Exchanges, passes, challenges
- [x] The challenge dialog (the words challenged); time penalties
- [x] Scores written down wrong: a record's found and fixed, a play noted
      "scored as N" (a note a GCG carries), the totals as written down,
      which a position's searches can start from
- [x] Editing the past (amendment); variations
- [x] New games
- [x] Notes on moves, players' names, export to GCG

**3. Analysis views**

- [x] Sim: live table, settings, the user's plays matched to the leader
- [x] Sim details: by ply, replies, heat maps
- [x] Sim details: score histograms, lanes, tile chances
- [x] Read, and a sim from the read
- [x] Endgame: lines, stepped through on the board
- [x] Pre-endgame, with the eventuality explorer
- [x] The pre-endgame's own panel (Explore): the plays, each play's orders
  by result, filtered by a tile drawn or grouped, and each order explained
- [x] The AI explainer, with what an explanation cost
- [x] The net value column (`mleval`)
- [x] One search at a time, with a stop

**4. Game analysis, volunteer mode, the library**

- [x] Game analysis: live while it runs; a per-turn table (played against
      best, the cost, the mistake's size), each player's mistake index and
      estimated rating, a win % graph, a turn clicked to go there
- [x] An analysis kept in `analysis.db` (as the shell keeps it) and shown
      again when its game is loaded
- [x] Volunteer mode: the API key, a speed test, the game shown as it is
      analyzed, stop after the game or at once, a history
- [x] The library: the analyses kept, browsed; batches; a player's mistake
      index over time
- [x] Imports: a folder of GCGs (a batch's)

**5. Settings, data and updates; packaging (1.0)**

- [x] Lexica: the list (from woogles.io), downloads with progress, the
      default
- [x] Value nets: CPU or Triton, the net per lexicon
- [x] Engine: threads, table sizes, for every search (the Settings window)
- [x] AI explainer: provider, model, key
- [x] Woogles API key
- [x] Updates in the app: check, download, restart
- [ ] Packaging: signed and notarized on macOS, an installer on Windows

**The board, any time**

- [x] Overlays: heat maps, the last play, the play being placed, a line's
      moves
- [x] PNG export
- [x] Nothing fetched from the web: the HDRI bundled, letters drawn into
      textures

**After 1.0**

- [ ] Play the computer: the bots (HastyBot, BestBot, the weaker levels,
      the value net's), who starts, the lexicon, the challenge rule;
      clocks; the bot's thinking shown or hidden; the game analyzed when
      it ends
- [ ] The board and its panels in a browser, on the engine in WebAssembly:
      an analysis board on Woogles
- [ ] Drag and drop
- [ ] `macondo render` drawn by this board, in place of its template
- [ ] Imports: a Woogles username, cross-tables
- [ ] The pre-endgame's compare view: the top plays against the orders of
      the bag, where they differ
- [ ] Overlays: threats, hooks, lanes, arrows for a line, freehand drawing
- [ ] Animation: tiles placed, taken back, drawn
- [ ] A light theme; flip
- [ ] Unseen: two layouts, draw odds
- [ ] Word tools: check words, hooks, anagrams, definitions
- [ ] Puzzles; autoplay; multiple windows; translations

## Open decisions

- Signing and notarization for 1.0: certificates and the release
  workflow.
