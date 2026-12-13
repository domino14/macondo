# The Analysis Board on Woogles

Macondo as Woogles' analyzer for finished and annotated games, in the
player's browser: what it is, what it learns from lichess and chess.com,
and how it relates to annotation, which Woogles broadcasts.

## What other sites do

**lichess.** A finished game's page is its analysis board: the move tree
with side lines (promote, make main line, delete from here), keyboard
stepping, the local engine (Stockfish compiled to WebAssembly, in
threads), and the stored server analysis (fishnet, volunteers' machines)
with its chart and mistake marks. `/analysis` is a free-standing board
whose position is in its URL. The engine:

- Emscripten pthread builds, a small net by default and big nets on
  request, chosen by feature tests (shared memory, SIMD); single-threaded
  builds where there is no shared memory.
- Pages with the engine send COOP `same-origin` and COEP
  (`credentialless` where the browser has it, else `require-corp`); pages
  with third-party embeds (payments, video in broadcasts) don't, and
  fall back to a weaker engine there.
- Threads: the cores, less one if even. Hash: 512 MB on desktops, 64 MB on
  Android and iPads, 32 MB on iPhones ("budget Androids crash at 128").
  Memory is reserved up front, smaller after each refusal.
- Nets are stored in OPFS or IndexedDB under content-hashed names, and
  downloaded again if they fail to load. Safari versions with a broken
  shared memory get the single-threaded build.
- A private board's lines and evaluations stay in IndexedDB. What the
  server keeps: games, server analyses, studies, and a cache of
  evaluations from trusted users' engines (deep enough ones only).
- **Studies** are the shared, persistent boards: chapters, members who
  read or write, and live sync. A writer's changes go over the websocket
  to everyone; a viewer following ("sync") who plays a move makes a local
  side line, falls out of sync and sees how far behind they are.
  **Broadcasts** are studies whose chapters are games fed from outside.
- On a phone: board, then the step buttons and tool tabs, then the
  engine's lines and the move list in a panel under it; no eval bar.

**chess.com.** Game Review runs on its servers, rationed (one a day
free) because of what it costs; the analysis page's default engine is a
light one for the download's sake. Multithreaded engines can't share a
page with stream embeds, so broadcasts use a server engine.

**What follows for Woogles.** The heavy analysis (sims, endgames,
pre-endgames) costs nothing to run in the player's browser; the server's
volunteer analysis stays what is stored and shown to everyone. The board
is its own page, isolated, so the rest of the site keeps its embeds.

## What the board is

A private workbench, as lichess's analysis board: the game as it was
recorded, from which the user steps, sims, solves endgames and
pre-endgames, reads the opponent's rack, tries other plays (each a line
of its own), and saves a GCG. Nothing it does changes the game on
Woogles. It is opened from:

- a finished game's page (the Analysis Board button beside Analyze, which
  stays Woogles' own replay), and the examine menu of a game or annotated
  game (opening at the turn examined);
- `/analysis/<game id>[?turn=n]`, which sends the browser to the board's
  page (a full page load: the router can't give a page its headers).

It opens in a new tab, so the game room and its chat stay where they
were.

## Annotation and broadcasting

Woogles' annotated games are the server's: each edit is an event the
server checks, stores and sends to everyone watching (broadcasts'
annotators, collections' viewers). Macondo's editor is richer (lines,
variations, racks drawn from the unseen tiles, challenges) but local. Two
editors of one record would disagree about what the record is, so the
board doesn't annotate Woogles games in place. Instead:

1. **Read.** The board opens an annotated game as it stands (this
   branch).
2. **Follow.** A board opened from an annotation or broadcast page can
   follow it: the page posts the game's new events and the position it
   shows on a `BroadcastChannel` (same origin, no isolation needed on the
   broadcast page, so its video embeds stay), and the board appends them
   to its main line. The user's own lines stay local; a board that is on
   one of them says how far behind the live game it is (lichess's sync).
   An annotator keeps the engine open beside the annotation panel this
   way, without the broadcast page needing cross-origin isolation.
3. **Publish.** "Send to Woogles": the board's main line (and its notes)
   become a new annotated game (`ImportGCG`), or replace one the user
   owns (`ReplaceGameDocument`), in one write that Woogles then sends to
   its viewers as any edit. Side lines go in as notes, or as a game of
   their own in a collection: Woogles' record keeps one line.
4. **Share results.** An analysis the board made (a sim's table, an
   endgame's line, a pre-endgame's wins) can be attached to a turn of an
   annotated game as a structured note, so viewers see it without
   running it. For broadcasts' positions, a cache of results keyed by
   CGP, filled by the volunteers' analysis and by trusted users' boards
   (lichess's evaluation cache), saves everyone running the same sim.

## Memory and devices

- The engine starts at the first search, not with the page: a page
  opened to browse and load games fetches none of it. Its memory is
  reserved when it starts and taken all at once by the engine (it costs nothing until written to), and WebAssembly
  memory never shrinks: what a search frees is reused, never given back.
  The budget is the device's (`deviceLimits`); the engine makes a word
  map (120 to 170 MB for English, in about a second) only where it fits,
  and only the smallest devices (384 MB) go without one: sims are five
  times faster with it.
- Lexica are fetched when a game needs them; a word graph and its leaves
  are a few MB. Woogles serves them already, at `/wasm/<year>/`, for
  wolges; the board reads the same files, so the browser's cache has
  them once.
- The two modules are about 8 MB (the engine) and 35 MB (the app's Go
  side), 2.4 MB and 7 MB compressed: served compressed, and cached.

## To do

- A single-threaded build (no shared memory) for pages that can't be
  isolated and for browsers whose shared memory is broken.
- Keep the board's lines in IndexedDB, so a reload keeps them.
- Follow and publish (above).
- `credentialless` where the browser has it, so the board can show
  avatars and other cross-origin images.
- The board's speed: the browser's engine takes 1.3 to 1.5 times as
  long as the native one on the same machine, the gap being the
  browser's code generation (zigcore/DECISIONS.md, The browser build).
- The app's Go side is big; most of it is the protobuf runtime and
  reflection.
