# What ships, option by option

Every command and option of what Macondo ships, and what becomes of it
once the Zig engine is the only engine. Nothing is released while a row
is undecided or a **wire**, **port** or **fix** row is open.

- **engine**: already played or searched by the engine.
- **wire**: the engine has it; the Go command must go through `siuengine`.
- **port**: the engine lacks it; engine work first.
- **Go**: no search involved (game records, display, files, network,
  refereeing); stays in Go.
- **drop**: removed from the code, the help and the specs.
- **fix**: a bug or a help error on the Go side, besides its decision.

## Shipping

| What | Decision | Note |
| --- | --- | --- |
| Release zips (`tasks.py`) | fix | Ship `macondo-zig` beside the shell: Linux, macOS (Intel and Apple Silicon) and Windows, cross-compiled in the release workflow. |
| Bot image (`Dockerfile-bot-prod`) | fix | Ship `macondo-zig` in the image; without it the NATS bot plays on Go. |
| Bot Lambda | engine | Ships `macondo-zig` already. |
| `updater` (Windows) | fix | Swaps `macondo-zig` too. |
| No engine found | fix | Every command that searches says so and stops; no Go fallback anywhere (the engine's agreement with Go is settled by the cross-checks). The `engine` config key goes (**drop**); `zig-engine` stays. |
| Root `Dockerfile`, `Dockerfile-dev`, `Dockerfile-bot-dev`, `Dockerfile-kbuilder` | drop | Unused; the root one builds nothing. |

## Install and update

| What | Decision | Note |
| --- | --- | --- |
| Install location | port | Per user, no admin rights. Program (binaries, shipped files, Lua scripts): Linux `~/.local/share/macondo/app` with a link in `~/.local/bin`; macOS `Macondo.app` (the app bundle, which holds the shell, the engine and the shipped files) in Applications, the system's if the user can write it, else `~/Applications`; Windows `%LOCALAPPDATA%\Programs\Macondo`. |
| Data directory | port | Per user: Linux `~/.local/share/macondo/data`, macOS `~/Library/Application Support/Macondo/data`, Windows `%LOCALAPPDATA%\Macondo\data`: downloads (lexica, nets) and the user's own (`analysis.db`). `data-path` and `MACONDO_DATA_PATH` override it. The settings stay in the OS config directory (`config.yaml`). |
| Walking up from the executable to a `data` folder (`FindBasePath`) | drop | It can find any `data` folder above the install; a checkout sets `data-path` once. |
| A missing `data-path` falling back to `./data` | drop | The migration below handles a moved or deleted folder. |
| `macondo install` | port | The installer is the binary itself: copies itself, `macondo-zig` and the shipped files to the program location, and syncs the shipped data files into the data directory (never the downloads or the user's files). |
| `update`, `update install` | fix | Broken on Linux (overwrites the running binary: text file busy) and fragile on macOS. Becomes: check by version (no downgrades, dev builds told to update by hand), download with progress, verify a SHA-256 from the release, extract, run the new version's `install`; binaries replaced by rename (Windows: the running exe renamed to `.old`, removed on the next start); temporary files removed; asks to restart (Unix: exec in place; Windows: the new exe in the same console). |
| `updater.exe` | drop | The rename makes it unnecessary. |
| Install and update code | port | One library (check, download with progress, install, restart) that the shell and the GUI both call. |
| Migration | port | Once, on the first start of a version with the new layout: if the per-user data directory doesn't exist but old data does (`data/` beside the executable, as releases unpacked), an interactive shell offers to move it there (a rename on the same disk, else a copy); declined, the old path becomes `data-path` in the config; run from a script, it uses the old folder and says so. A `data-path` that is there is used as it is, without asking; a git checkout's `data/` (the shell beside it or in its `bin/`) is used where it is, never moved. Only a folder that looks like Macondo's data counts (a `data/` further up could be anything). |
| Release checksums | port | A SHA-256 file with each release. |
| Installers and macOS notarization | port | A macOS disk image (`.dmg`) with the app bundle, beside the zips; unsigned and not notarized, so a Mac user opens the first download with "Open Anyway" in Privacy & Security. `macondo install` and the app offer themselves only on release builds run from outside the install location. |

## Shell: searches

Each search option is a renaming of an engine parameter, so each option
in `shell/specs.go` names the parameter it becomes; one function builds
the `go` line from the options given, the engine validates the values,
and the help comes from the same table. Only options needing Go's work
have code (`-opprack` into the position, `-trace-file`, table sizes
from `endgame-hash`).

### `gen`, `aiplay`, `hastyplay`, `selftest`, `speedtest`

| Option | Decision | Note |
| --- | --- | --- |
| `gen [n]` | wire | `go gen top n`. |
| `aiplay`, `selftest` | wire | `go auto`. |
| `hastyplay` | wire | `go gen`. |
| `speedtest` | wire | A sim through the engine. |
| `speedtest -plies -threads -stop -opprack` | drop | Never read. |

### `sim`

| Option | Decision | Note |
| --- | --- | --- |
| `-plies` | wire | `depth`. |
| `-threads` | wire | `threads`. |
| `-stop 90/95/98/99/999` | wire | `stopcondition` (999 is 99.9). |
| `-stoprule bai` | wire | The engine's only rule. |
| `-stoprule classic/paired` | drop | |
| `-stopcap`, `-playcap` | wire | `cap`, `bestcap`, both settable everywhere. The shell sends `cap 1500` and the bots `cap 1000`; the engine's own `cap` default becomes 10,000,000 (no practical limit), so every caller names its cap. |
| `-bagcycle` | wire | `cycle`. |
| `-maxtime` | wire | `movetime`. |
| `-opprack` | wire | Known tiles on the opponent's rack, in the CGP. |
| `-useinferences weightedrandomracks` | wire | The engine's `useinference`. A sim reads only when asked: with it, the engine runs the read at the start of that sim and draws the opponent's racks from the read's complete posterior, as Go's `weightedrandomracks` does with a complete read, so no separate `infer` comes first. Without it, no read. |
| `-useinferences weightedrandomtiles` | drop | Deprecated in Go (it warns), and drawn in a Go map's order, so it never replays. |
| `-endgame-leaves` | wire | `leaves`. |
| `-collect-heatmap` | drop | The engine always keeps summaries (`summaries`). |
| `-also` (was `-avoid-prune`) | wire | `also`: the play is kept, and a best-arm sim tops it up to the leader's samples when it stops (Go's baiTopUp). |
| `-autostopcheckinterval`, `-stop-ppscaling`, `-stop-itercutoff` | drop | Classic auto-stop knobs. |
| `-fixedsimiters`, `-fixedsimplies`, `-fixedsimcount` | drop | Experiment mode. |
| `stop` | wire | `stop`. |
| `continue` | drop | The engine doesn't resume a sim; run it again with a larger budget. |
| `show`, `details`, `winner`, `output` | wire | From the engine's info lines and `result`. |
| `heatmap`, `playstats`, `tilestats` | wire | `result heatmap`, `scores`, `tiles`. |
| `log` | port | `go sim ... log <path>` writes Go's rollout log (the same YAML records, byte for byte on one thread) to a file, so the same tools read it. |
| `trim` | Go | Edits the play list for the next sim. |

### `infer`

| Option | Decision | Note |
| --- | --- | --- |
| `-threads`, `-tau`, `-budget`, `-rounds` | wire | Same names. |
| `-time` | wire | `movetime`. |
| `-inferenceiters` | wire | `iterations`. |
| `-maxleaves` | drop | The budget decides when every leave is measured. |
| `log`, `details`, `output`, `ranks`, `leave` | wire | From the read's lines. |

### `endgame`

| Option | Decision | Note |
| --- | --- | --- |
| `-plies` | wire | `depth`. |
| `-maxtime`, `-threads` | wire | `movetime`, `threads`. |
| `-multiple-vars` | wire | `top`. |
| `-also` (was `-also-solve-var`) | wire | `also`, repeatable. |
| `-disable-id` | wire | leaves out `id` (sent otherwise). |
| `-first-win-optim` | wire | `firstwin`. |
| `-heuristics false` | wire | `noheur`. |
| `-quick` | wire | `depth 2 firstwin`, as the bots' quick endgames. |
| `-parallel-algo pvsplit/abdada/auto` | wire | The engine's `pvsplit` (the default, and `auto`) and `abdada`. |
| `-parallel-algo lazysmp/treesplit` | drop | Slower; not ported. |
| `-disable-tt`, `-disable-negascout`, `-null-window`, `-prevent-slowroll`, `-log` | drop | Go solver internals. |
| `stop`, `output` | wire | |
| `metrics` | drop | Node counts come with the info lines. |

### `peg`

| Option | Decision | Note |
| --- | --- | --- |
| `-endgameplies` | wire | `depth`. |
| `-maxtime`, `-threads` | wire | `movetime`, `threads`. |
| `-maxsolutions` | wire, fix | `top`; 30, the help's 3 corrected. |
| `-max-tiles-left` | wire | `maxtilesleft`. |
| `-max-nested-depth` | wire | `nested`. |
| `-opprack` | wire | Known tiles, in the CGP. |
| `-only-solve`, `-also` (was `-avoid-prune`) | wire | `only`, `also` (the engine's `avoid` folded into `also`). |
| `-skip-loss`, `-early-cutoff`, `-skip-tiebreaker`, `-disable-id` | wire | `skiploss`, `cutoff`, `notiebreak`; `-disable-id` leaves out `id` (sent otherwise, but not with `-eventuality`). |
| `-endgame-id` | wire | `endgameid`. |
| `-eventuality`, `-trace-file` | wire | `eventuality`; Go writes its explanation to the file. |
| `-skip-deep-pass` | drop | |
| `-log` | drop | |
| `-skip-non-emptying` | drop | Deprecated. |
| `stop`, `output` | wire | |

### `explain`

| Option | Decision | Note |
| --- | --- | --- |
| `-plies`, `-stop`, `-threads`, `-opprack`, `-infer`, `-infer-time` | wire | Its sim and read through the engine. |
| `-vs`, `-model`, `-show-prompt`, `-show-previous-prompt`, `-prompt-out` | Go | |

### Game analysis: `analyze`, `analyze-batch`, `analyze-turn`, `volunteer`

| Option | Decision | Note |
| --- | --- | --- |
| The analysis itself (`gameanalysis`) | wire | Its sims, pre-endgames and endgames through the engine. |
| `analyze -json -force -player`, `analyze-batch` options, `analyze-view`, `analyze-browse` | Go | |
| `analyze-turn -turn` | fix | In the help, rejected by the spec. |

## Shell: everything else

| Command or option | Decision | Note |
| --- | --- | --- |
| `new`, `load`, `unload`, `n`, `p`, `last`, `turn`, `s`, `list`, `add`, `commit` (and `-tileorder`), `rack`, `name`, `note`, `challenge`, `var`, `export`, `cgp`, `gid`, `gamestate`, `check` | Go | Game records and refereeing. |
| `leave`, `winpct` | wire | The engine's leave and win tables, so Go reads no leave files. |
| `mleval` | port | ML (step 16). |
| `build-wmp` | drop | The engine makes word maps; its `wordmap make` writes them. |
| `puzzlegen` (analysis and `selfplay`) | wire | Static analysis by `go gen`, self-play by engine autoplay. |
| `puzzle`, `render`, `autoanalyze` | Go | |
| `autoanalyze -export` without `-half` | fix | Errors; the help says the default is 1. |
| `set lexicon/challenge/board/variant/lower` | Go | Sent with each position. |
| `set ttable-mem-fraction` | fix | Becomes `set endgame-hash <size>`: a size in MB, or a share of RAM (`25%`) turned into a size. Stored as MB, rounded down to a power of two (the table's size). Unset: a quarter of RAM. On load, a stored size more than half this machine's RAM (a config from a bigger machine) is cut to a quarter for the session, with a message, and not rewritten. Go sends it as `EndgameHash` for one search's table (`endgame`, `peg`, sim leaves). Autoplay's per-game table is a setting of the run (default 256 MB, never derived from the worker count, so runs replay on any machine); a run with a searching bot whose workers' tables exceed `endgame-hash` is refused, naming the threads that fit (static bots make no table). Quick endgames: 4 MB a worker, outside it. |
| `setconfig` | fix | Refuse keys that aren't config keys. |
| `alias`, `help`, `script`, `update`, `exit` | Go | |
| `script` | fix | Validate options as typed commands do. |
| `mode endgamedebug` | drop | No commands left in it. |
| `variations` | fix | Give it a spec, as `var` and `variation` have. |
| HTTP server on `:8180` (`MACONDO_SERVE`) | fix | It reads any local file by path for anyone who can reach the port. Off unless `MACONDO_SERVE` names an address; it reads only autoplay logs under the directory it started in. |

## Autoplay

`autoplay` takes its settings only as JSON: a file, or the JSON itself
quoted on the command line, with `-set <path>=<value>` overriding any
key (`-set player1.engine="auto sim 1 depth 3"`, `-set numGames=5000`).
A player is a bot code, through Go's table of bot levels, or an engine
spec (`engine`), passed through as written for the engine to validate.
The keys below are the JSON's; the per-key flags go. A run plays in the
engine whole, or Go referees it and
asks the engine for each engine bot's turn (a custom bot against an
engine bot: **port** this mixed path, since Go's own bots go).

### Run

| Key (flag) | Decision | Note |
| --- | --- | --- |
| `description`, `experimentId`, `lexicon`, `letterDistribution`, `numGames`, `threads`, `outputDir`, `block`, `gamePairs`, `seed` | engine | |
| `openingPliesMean`, `openingTemperature`, `openingTopN`, `openingUniformProb` | engine | |
| `seedFile`, `generateSeeds`, `deterministic` | drop | `seed`, the master seed, replays a run: each game's (or pair's) seed derives from it. |
| A run without `seed` | fix | Picks one and logs it, so every run replays. |
| `-logfile` | drop | Never read; `outputDir` and `experimentId` name the logs. |

### Players

| Key (flag) | Decision | Note |
| --- | --- | --- |
| `botCode`: HastyBot, the filtering levels, the searching bots | engine | |
| `botCode`: NO_LEAVE_BOT | port | `autoplayer ... gen noleave`: no leave values or pre-endgame table. |
| `botCode`: RANDOM_BOT_WITH_TEMPERATURE | port | `autoplayer ... gen random 1 60`: the openings' softmax while more than 60 tiles are in the bag, seeded (Macondo's draws can't be replayed). |
| `botCode`: FAST_ML_BOT; `tritonModel` | port | ML (step 16): `autoplayer ... ml [model <name>]`, the net run by ONNX Runtime in the engine or by Triton. |
| `botCode`: SIMMING_WITH_ML_EVAL_BOT | drop | Never had a search of its own: Macondo plays it as HastyBot. |
| `botCode`: CUSTOM_BOT; `externalEngineBinary`, `externalEngineArgs` | Go | The mixed path above: Macondo referees, and the engine plays the other side's turns (`go turn`). |
| `minSimPlies`, `fixedSimPlies`, `simPlays`, `simStopCap`, `simPlayCap`, `noSimEndgameLeaves`, `inferenceBudget` | engine | |
| `quickEndgamePlies`, `quickEndgameMargin` | engine | |
| `quickEndgameNoPrune` | drop | Quick endgames never prune: making the pruned word graph costs more than a 2-ply search saves (half the time without it). The engine's `quickprune` goes too. |
| `quickEndgameCapMs` | drop | The search is bounded by its depth, so runs replay; the cap barely ever ended one. The ML scripts lose their `-quickendgamecap 250`. |
| `simStopRule` | drop | Best-arm only. |
| `simThreads`, `endgameThreads`, `preendgameThreads` | drop | One thread per game; `threads` sets the games at once. Against an engine that stops on the clock (Quackle): one thread a game on both sides, Macondo's budgets set to its time per move. |
| `inferenceTimeSecs` | drop | `inferenceBudget` (`-inferencebudget1/2`) bounds reads: 200 mini-sims unless set. |
| `inferenceTau`, `inferenceTauCap`, `inferenceSimIters` | port | `autoplayer ... auto`'s `infertau`, `infertaucap` (a negative cap is `0`, none), `inferiterations`, as `go sim` takes them. |
| `inferenceMaxEnumeratedLeaves` | drop | As `infer -maxleaves`. |
| `oracleInference` | port | `autoplayer ... auto ... oracle`: the sim deals the leave the opponent kept (the engine knows it in its own games). |
| `leaveFile` | port | `autoplayer ... leavefile <file>`, from the lexicon's strategy folders; for every search, the `Leaves` option. |
| `pegFile` | port | The engine applies a lexicon's `preendgame.json`, else the default folder's (static equity, the shadow's bounds, the leave map: every bot and search); it takes a table chosen per player (`autoplayer ... pegfile <file>`, `none` for no table) or for every search (the `PreEndgameTable` option). The default table is fitted on NWL23 with the engine's own bots (`autoplay ... pegfit`): HastyBot with it against HastyBot with none, both with quick endgames (2 plies, margin 60), NWL23, wins 50.89% ± 0.08 (95%) over 100,000 pairs; MAGPIE's NWL23 table does as well (50.86%, and 50.03% head to head), Quackle's a little less (50.73%). |
| `stochasticStaticEval` | drop | |
| Infer columns in the turn log | port | The engine's rows carry Macondo's read columns when a bot reads: each read graded on the leave the opponent kept. |
| The per-key flags (`-botcode1`, `-quickendgame`, `-openingplies`, ...) | drop | JSON and `-set` only: no flag resets a JSON value or fails to turn one off. |
| `-set <path>=<value>` | Go | One generic override, by the key's path. |
| `engine` (a player's engine spec) | wire | Passed through; the engine's error (`bad-autoplayer ...`) comes back as is. |
| An unknown `botCode` | fix | An error, not HastyBot. |
| The scripts that pass flags (`pytorch/*.sh`) | fix | Converted to JSON files or `-set`, with the flags. |

## NATS bot (`bin/bot`) and `bot_shell`

| Option | Decision | Note |
| --- | --- | --- |
| HastyBot, filtering levels, evaluation requests | engine | |
| SIMMING_BOT, SIMMING_INFER_BOT | engine | Through the Lambda. |
| Other bot codes | fix | Refused with an error; they play the static move without saying so. |
| Go fallback for the filtering bots | drop | It has no softmax: the levels play differently without the engine. |
| `wolges-awsm-url` | drop | The engine plays WordSmog. |
| `triton-*` in the bot | drop | The bot never asks the net. |
| `-profilepath` (bot) | drop | Never parsed. |
| `nats-url`, `lambda-function-name`, `data-path`, `kwg-path-prefix`, `debug` | Go | |
| `millis_remaining` | Go | Forwarded to the Lambda. |
| `bot_shell` | drop | A shell that sent bot requests over NATS by hand; unused. |

## Bot Lambda

| Option | Decision | Note |
| --- | --- | --- |
| `cgp`, `botType` 11/13, `replyChannel`, `gameId`, `requestId` | engine | |
| Other `botType`s | fix | Refused with an error. |
| Go elite bot when no engine is set | drop | |
| HastyBot on an engine error | fix | The engine's `go gen`, not Go's. |
| `MACONDO_ZIG_ENGINE` | fix | One reader for the Lambda and the rest. |
| `MACONDO_ZIG_HASH_MB`, `MACONDO_ZIG_PRELOAD`, `MACONDO_WMP_MAX_MB`, `MACONDO_ZIG_WMP_BUDGET_MB` | engine | |
| `ttable-mem-fraction`, `MACONDO_WMP_BUILD_IF_MISSING`, the unused `lexicon` | drop | Go fallback only. |

## Analyzer worker (`bin/analyzer-worker`) and `volunteer`

| Option | Decision | Note |
| --- | --- | --- |
| `bin/analyzer-worker` (`cmd/analyzer-worker`, its Makefile target, `worker/worker.go`, `worker/config.go`) | drop | No users; volunteers run `volunteer`. `worker/client.go` and `worker/job.go` stay for it. |
| `volunteer`: the job's analysis settings | Go | Already applied. |
| `volunteer`: the job's `threads` | fix | The volunteer's own setting, not the server's. |
| `volunteer`: failures | fix | A game that fails its analysis is reported with `FailJob`, not handed back to fail again. With the searches in the engine, nothing panics on another goroutine: Go recovers a panic in the job's own goroutine, and an engine that dies is an error from `siuengine`. The engine restarts and the turn is tried once more; a second failure reports the job with the turn's position, to reproduce it. Network errors and missing data still hand the job back. |
| `volunteer`: heartbeat progress | fix | The turn being analyzed and the total, through a progress callback from the analysis. |
| `volunteer`: `volunteerBusy`, `volunteerStop` | fix | Shared between goroutines without a lock; folded into the engine's busy state. |

## Config keys and environment variables

| Key or variable | Decision | Note |
| --- | --- | --- |
| `data-path`, `kwg-path-prefix`, `default-lexicon`, `default-letter-distribution`, `default-board-layout`, `debug`, `aliases` | Go | Passed on to the engine where it reads data. |
| `ttable-mem-fraction` | fix | Becomes `endgame-hash`, a size in MB, a power of two (see `set ttable-mem-fraction`); an old fraction in the config file counts as that share of memory while `endgame-hash` is unset (the config is never rewritten unasked). |
| `engine` | drop | One engine. |
| `zig-engine` | Go | |
| `cpu-profile`, `mem-profile` | Go | |
| `magpie-data-path` | drop | Never read. |
| `genai-*`, `*-api-key`, `*-model`, `*-base-url` (explain) | Go | |
| `woogles-url`, `woogles-api-key` | Go | |
| `lambda-function-name`, `nats-url` | Go | |
| `wolges-awsm-url` | drop | |
| `triton-*`, `onnxruntime-lib`, `onnx-threads`, `ml-models-url`, `MACONDO_ML_TOPN`, `MACONDO_ML_DECIDED_THRESHOLD` | port | ML (step 16). |
| `MACONDO_WMP_ENABLED`, `MACONDO_WMP_BUILD_IF_MISSING`, `MACONDO_WMP_MAX_MB` (Go) | drop | Go's word maps go with Go's movegen. |
| `MACONDO_LEXICON_URL`, `MACONDO_LEXICON_AUTO_UPDATE` | Go | |
| `MACONDO_CARRY_POWER`, `MACONDO_CARRY_MINBAG` (two-turn reads) | port | `autoplayer ... auto ... carry <power> carrybag <n>` (rangefinder/carry.zig). Also carried across a pass or a withdrawn phony, after which the opponent holds the same rack (Go drops the carry there): the earlier read, its prior from the tiles unseen now, and for a phony the chance its tiles were drawn if the leave lacks them. For the shell's searches the engine needs the position's history (step 15). |
| `MACONDO_CARRY_DEBUG` | drop | Lab logging. |
| `MACONDO_NO_LLM`, `GENAI_QUIRKY`, `NO_COLOR` | Go | |
| `config.Load(args)` | fix | Takes no arguments, since none are read. |

## Other binaries

| Binary | Decision | Note |
| --- | --- | --- |
| `fetch_lexica` | Go | |
| `wasm/` (Go's browser build) and `analyzer` (its only user) | drop | The browser build is the engine's (`PLAN.md`, WASM). |
| `make_wmp`, `make_all_wmps` | port | `wordmap make <lexicon>... [dist <name>]` writes `.wmp` files, byte for byte Go's, for CI and the data volume. |
| `mlproducer` | port | Training data: its feature vectors come from the engine (`mlvec`); its labels are the logged games' results (the endgame labeler was shelved) and the win table, read as data. |
| `playability` | wire | Its self-play is engine autoplay. |
| `decidelab`, `inferlab`, `inferdiag`, `exfit`, `taufit`, `simlabel`, `mlreads`, `leaveval`, `shadow_test`, `wmp_test`, `eval` | drop | Lab tools; git history keeps them. |
| Go's searches (move generation for bots, sims, endgame, pre-endgame, inference, the bots' search paths, Go's word maps) and `zigcore/crosscheck` | drop | Once the last port that checks against them lands. Before deleting, their answers are frozen as golden files the engine's tests keep checking; later changes are checked against an older Macondo checkout or MAGPIE. The Go core keeps what it needs for game records and rules (`game`, `board`, `cross_set`, GCG, CGP, lexica), audited package by package. |

## Help text

Fixed with the commands they describe: `peg` (`-skip-loss`, no
`-first-win`, `-skip-deep-pass`, `-maxsolutions`), `endgame` (`-threads`,
the `-also-solve-var` timeout), `sim` (`-stop` values, `-threads`), `infer`
(`-maxleaves`, `-useinferences`), `load` (no `b`), `usage-standard` (`gen`
default, `sim` has no positional plies), `render` (no `-collect-heatmap`),
`autoanalyze` (defaults), `set` (`board`, `variant`, `lower`, `triple`),
`script` (`analyze`, `analyze-batch`, `sim_nodes`), `autoplay` (every key
and flag, the bot codes, `inferenceTau`), and a help file for each command
that has none.
