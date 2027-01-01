# The analysis board: the app in a browser

The desktop app (`gui/`), unchanged, in a web page: Woogles' Analysis
Board. The engine is `macondo-zig.wasm` (`zigcore/`, `zig build wasm`),
the app's Go side `gui.wasm` (this folder's Go code built for `GOOS=js`),
the frontend the app's own (`gui/frontend`, entry `web.html`). Why it is
built this way, and what Woogles does with it: `DESIGN.md`.

```
 web.html  ──  the app's frontend (React), its Wails calls and events
   │             sent to Go through @wailsio/runtime's setTransport
   │
 gui.wasm  ──  GameService (games, rules, records), GOOS=js
   │             files: a file system of the page's (frontend/src/web/goFs.ts)
   │             SIU lines over postMessage
   │
 macondo-zig.wasm in Web Workers on one shared memory
                 (zigcore/web/engine.js and engine-worker.js)
```

## What changes in a browser

- **The engine** runs in Web Workers on a shared memory: one runs the
  commands, a pool made up front runs its threads. The page must be
  cross-origin isolated (COOP `same-origin`, COEP `require-corp` or
  `credentialless`) for `SharedArrayBuffer`. It starts at the first line
  Go sends it, at the first search or move list (`boot.ts`), so opening
  the board and browsing games fetch none of it.
- **Go's side** is the desktop app's: `host_js.go` stands in for Wails
  (events, file dialogs, the clipboard), `main_js.go` answers the
  frontend's calls by Wails' method ids and starts the engine session
  (`siuengine.StartPipes`). What a browser can't have stays out of that
  build: SQLite (analyses are kept in memory), the updater, the
  explainer's providers.
- **Files.** Go's `os` calls go to `goFs.ts`: `/data` is Macondo's data
  folder read over HTTP (listed by `manifest.json`, fetched when first
  opened), `/config` is kept in `localStorage`, a file closed under
  `/downloads` is handed to the user as a download (Save as GCG, PNGs,
  pre-endgame exports), a file the user picks goes under `/uploads`. The
  library's analyses (each with a copy of its game) are records of the
  page's IndexedDB (`web/library.ts`, `gameanalysis/store_js.go`), so
  they last across reloads, and so does the game open on the board, with
  its variations and notes (`web/board.ts`: a snapshot of it, after each
  edit; a page with no `game` or `gcgUrl` in its address reopens it);
  batches take files picked and addresses, not folders. The engine reads
  the same data folder itself, by synchronous requests from its workers.
- **Games saved here.** The board's Save keeps the game, every line and
  its notes, in IndexedDB's `games` records (`gui/saved.go`, through
  `webhost` and `web/library.ts`'s `recordsHost`); the Library's Saved tab
  and the load box list them, and `saved:<id>` loads one. Download as GCG
  is the GCG file the desktop's Save writes. The one switch is
  `keepsGames` (`host_js.go`, `host_desktop.go`) and, in the frontend,
  `savesInBrowser` (`src/phone.ts`), read by the store's `saveGame`.
  `isWeb` itself comes from the build (`__MACONDO_WEB__`,
  `vite.web.config.ts`).
- **Lexica made here.** A lexicon Woogles doesn't publish can be made from
  a word list the user picks (Settings, or a game in it): Go hands the list
  to the engine's worker (`engineFile`), the engine makes the word graph
  (`lexicon make`) and saves it (`data_save`, only
  `lexica/gaddag/*.kwg`), and the page keeps it, with Go's note of what it
  was made from (`<name>.user.json`), in IndexedDB's `lexica` store
  (`boot.ts`, `goFs.ts`'s `onLocal`). At boot the kept files go back into
  Go's data folder and, when the engine starts, into its worker's
  (`putFiles`), read before the server's.
- **Woogles games** load from the site serving the page (`/api/`, same
  origin): `woog:<id>`, played or annotated. cross-tables' games come from
  cross-tables' API and its `annotatedGcg` function, which any site's pages
  may read. Other sites' GCGs load only where the site allows it
  (`Access-Control-Allow-Origin`).
- **The load box finds games** (`src/panels/LoadSearch.tsx`, both apps):
  yours, the loaded game's players', the games annotated lately, Woogles
  players by name, and cross-tables games by name when asked (an entry to
  pick, never as you type). Who's logged in to Woogles comes
  from its socket token, as Woogles' own pages read it (`WooglesMe`); the
  desktop app has no Woogles session.
- **The board**: the Woogles style is drawn in the page (`FlatBoard`),
  and so is every style where the browser has no WebGL; on phones the
  layout is the board across the screen and the panels in tabs under it.
  It is Woogles' board: liwords' markup and class names and its own
  styles (`src/board/woogles.css`, made from a liwords checkout by
  `woogles-styles.mjs`; run it again when liwords' board changes). On
  Woogles the app takes the player's color mode, light or dark, from
  Woogles' settings, and the Woogles board its board and tile styles too
  (`src/board/look.ts`).
- **Memory and threads by device** (`zigcore/web/engine.js`,
  `deviceLimits`): a phone gets at most four threads, 768 MB (384 MB on a
  small one, which goes without a word map), a 32 MB endgame table and
  64 MB for a sim's endgames; a computer 2 GB and 256 MB tables. On a
  computer the settings' Engine memory (`src/engineMemory.ts`, kept in
  localStorage) asks for 3 or 4 GB at the next load instead; the tables
  can have up to half the engine's memory.
- **Word maps** (sims several times faster): read from
  `lexica/<lexicon>.wmp.zst` where the site serves one (Woogles: beside
  the lexica, in `/wasm/<year>/`) and lists it in the manifest; a
  device's engine is given only those that fit unpacked in three eighths
  of its memory (`boot.ts`). Reading one takes little more than the map;
  making one, about six times it. So a phone reads them and never makes
  one (`WordMaps read`, `main_js.go`), a computer makes those it isn't
  given where they fit, and a small phone has none.
- **What the browser leaves out** (`isWeb`, `src/phone.ts`):
  volunteering, the release notes, value nets (they run in the
  desktop app's engine), the lexica's downloads (the page reads Woogles'),
  explanations (no key in a page; a service on Woogles is planned in
  liwords' `docs/explain_service_plan.md`) and Ctrl+N (the browser's). The
  guide leaves their chapters out, and About points to the desktop app.

## Building

```
gui/web/build.sh                    # the engine, gui.wasm, the frontend: frontend/dist-web
gui/web/data.sh <data> <out> NWL23 CSW24   # a data folder and its manifest
```

`build.sh wasm` builds the two modules only, into
`frontend/public-web` (where the dev server serves them).

`bundle.sh <version> <out>` packs a build for a site to serve:
`analysis-board-<version>.tar.gz` and its sha256, with the page and its
files, the data folder without lexica (the site adds those to the
manifest) and `VERSION`. Each release has one, which Woogles pins.

## Developing

```
gui/web/build.sh wasm
gui/web/data.sh ~/path/to/macondo/data gui/web/data NWL23 CSW24
ln -sfn ../../web/data gui/frontend/public-web/data
cd gui/frontend && npm run dev:web
```

Then `http://127.0.0.1:9246/web.html?game=woog:<id>` (the dev server sends
`/api` to woogles.io), `?gcgUrl=<a GCG's URL>`, or `phone.html?...` (copy
it from here into `public-web`) for the board in a phone-sized frame.
Page options (query, `window.MACONDO_WEB` or `site.json` beside the page):
`game`, `gcgUrl`, `turn`, `lexicon`, `dataUrl`, `lexicaUrl`, `wooglesApi`,
`threads`, `memory` (MB; without them, the player's choices in
Settings, kept in the browser, else the device's defaults); and in `site.json`, `woogles` (the app's color
mode and the board follow the Woogles settings kept by the same site).
In the query only, `back`: a path on the same site that the header's
**Back to game** goes to (Woogles passes the game room the board was
opened from); another site's address is ignored.

The engine alone: `cd zigcore && zig build wasm && python3 web/serve.py`,
then `http://127.0.0.1:8723/demo.html` (SIU commands typed in).

## The live analysis for a stream

`obs.html` (`frontend/src/web/obs`) is the engine without the app, for an OBS
browser source on Woogles: it follows an annotated game through the events
Woogles sends its OBS sources, and shows the best plays in the position, by
the tiles in the bag: a sim, a pre-endgame (1 or 2 in the bag, after a short
sim with 2), or an endgame. It shows nothing until the record has the whole
rack, since the app tops up a rack it knows in part at random. Its options
are all in its address (`options.ts`): `source`, `show` (`live`, or `after`
the move is made), `rows`, `time`, `threads` (4: the stream's encoder needs
the computer too), and its look.

`view=live_win_pct` shows only who's favored: a bar between the players, each
one's win % at their end (`layout`, `color1`, `color2`); `win=1` puts it over
the plays. It is the best play's win % until the move is made, then that
move's where the search had it: a sim's; with 1 or 2 in the bag the
pre-endgame's orders won of them all (`win.ts` says why not a sim's); in an
endgame, once solved, 100, 50 or 0.

## In liwords

`install-liwords.sh <liwords-ui> <data> CSW24 NWL23 ...` puts the board
in `public/analysis-board/` with its data and a `site.json` that reads the
lexica from `/wasm/2026/`, where Woogles already serves them, and has the
board look as the player's Woogles does. liwords-ui's
dev server sends the isolation headers for `/analysis-board/` alone;
`LIWORDS_API_PROXY=https://woogles.io` points its `/api` at Woogles, to try
the board on real games without the backend. On woogles.io it is a
release's bundle, pinned by liwords (`liwords-ui/analysis-board.json`).
