# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Macondo is a crossword board game solver written in Go, designed to be "the best one in the world." It supports various crossword-style games like Scrabble, Words with Friends, and similar tile-based word games.

## Build and Development Commands

### Core Build Commands
- `make` - Builds all main binaries (shell, bot, mlproducer), the Zig engine (bin/macondo-zig; needs the pinned Zig) and the desktop app (bin/macondo-gui; needs Node, and on Linux GTK 4 and WebKitGTK 6.0)
- `make backend` - All of those but the desktop app
- `make macondo_zig` - The Zig engine alone
- `make clean` - Remove all binaries from bin/ directory
- `go generate` - Generate protobuf files (requires protoc-gen-go)

### Individual Binary Builds
- `make macondo_shell` - Interactive shell interface (bin/shell)
- `make macondo_bot` - Bot client (bin/bot)
- `make mlproducer` - Machine learning data producer (bin/mlproducer)

### Testing
- `go test ./...` - Run all tests. Those that drive the engine use
  `zigcore/zig-out/bin/macondo-zig` (or `MACONDO_ZIG_ENGINE`) and skip
  without one
- `go test ./path/to/package` - Run tests for specific package

### Protobuf Generation
Requires: `go install google.golang.org/protobuf/cmd/protoc-gen-go@latest`
- `protoc --go_out=gen --go_opt=paths=source_relative ./api/proto/macondo/macondo.proto`

## Architecture Overview

The searches (move generation, sims, inference, endgames, pre-endgames,
the bots and the value nets) run in the Zig engine (`zigcore/`,
`bin/macondo-zig`), which Macondo drives over SIU (`siuengine/`). The Go
code keeps game records and rules, and the programs around the engine.

### Core Packages

**Game (`game/`, `board/`, `move/`)**
- `Game` manages a game's state: drawing tiles, playing moves, scoring,
  turns, challenges (taking a move back) and history; it referees games
  the engine plays
- `GameBoard` is the playing surface with premium squares, and the
  cross-scores that score tiles placed beside others

**Lexicon & Word Validation (`lexicon/`, `alphadawg/`)**
- Word graphs (KWG format from Andy Kurnia's Wolges), lexica (TWL, CSW,
  etc.), WordSmog's alpha DAWGs

**Records (`gcgio/`, `cgp/`)**
- GCG game files and CGP positions

**The engine (`siuengine/`)**
- Starts `macondo-zig` and speaks SIU to it: positions, searches, move
  notation (`MoveFromSIU`, `MoveToSIU`), results

**Around the engine**
- `shell/` - the interactive shell; its searches are the engine's
- `bot/` - the bot server for Woogles (one engine session)
- `automatic/` - autoplay and the referee for games the engine plays
- `ai/bot/` - the bot levels and their engine options
- `explainer/`, `simstats/`, `inference/` - the AI explainer and the sim
  and read results it reads
- `puzzles/`, `gameanalysis/`, `playability/` - puzzles, game analysis,
  word playability, on the engine's move lists
- `equity/` - leave files and the win-percentage table, for tools and tests

### Command Line Interfaces

**Shell (`cmd/shell/`, `shell/`)**
- Interactive command-line interface for game analysis
- Supports scripting with embedded help system
- Configuration via Viper (YAML/JSON config files)

**Bot (`cmd/bot/`, `bot/`)**
- Automated gameplay client
- Connects to external game servers
- Uses Wolges interface for communication

### Configuration System

Uses Viper for configuration management:
- Config files, environment variables, command-line flags
- Key config: lexicon paths, data directories, AI settings
- Supports relative paths adjusted from executable location

### Data Formats

- **KWG/KLV**: Andy Kurnia's efficient word graph and leave value formats
- **GCG**: Game notation format for importing/exporting games
- **Protobuf**: Internal APIs and data serialization

## Zig core (`zigcore/`)

The engine core is being ported to Zig, module by module. Read
`zigcore/PLAN.md` (architecture, what moves to Zig, port order with a
checklist) and `zigcore/SIU.md` (the engine's protocol, SIU; the spec is
`siu/siu.md` in woogles-io/open-protocols) before working on it.

- Work on the next unchecked step in `zigcore/PLAN.md`, and check it off in
  the PR that finishes it.
- Use the pinned Zig version only. A Zig upgrade is its own PR.
- Compute code does no I/O: data comes in as byte slices, allocators are
  passed in, searches can be stopped and report progress through callbacks.
  Concurrency comes in as a `std.Io` (worker groups, mutexes, events),
  used for nothing else, so a WASM build can supply its own.
- `zigcore/DECISIONS.md` says why the engine works as it does where the
  choice wasn't obvious (sims' endgame leaves, time limits, concurrency,
  how to measure). A change to a behavior it describes updates it in the
  same commit, with the new measurement; its Numbers tables are checked
  by tests. Add a section when a change settles a non-obvious choice.
- The engine's answers are checked by its own tests and by golden files of
  the Go engine's answers, frozen before it was removed
  (`zigcore/src/golden/testdata`). A change that alters a golden answer
  says why in its commit.

Commands (from `zigcore/`): `zig build` (engine binary at
`zig-out/bin/macondo-zig`), `zig build test` (unit tests and golden
files), `zig fmt --check .`, `zig build lint` (assignments whose aggregate
reads what it has already written, e.g. a swap `x = .{ x[1], x[0] }`), and
from the repo root `go test ./siuengine/ ./bot/ ./automatic/ ./shell/
./puzzles/ ./cmd/mlproducer/` (Macondo driving the engine; they skip if the binary isn't built, and use
`MACONDO_ZIG_ENGINE` if set). Speed: write positions with `go test
./automatic/ -run TestWritePositions -automatic.positions=<file>`, then
time them with `zig build bench -Doptimize=ReleaseFast -- <file>` and
against MAGPIE with `zigcore/bench/magpie_bench.sh <file>`; sims with
`BENCH_MODE=sim` (iterations as the second argument) and
`zigcore/bench/magpie_sim.sh`. Move generation against MAGPIE's:
`zigcore/bench/magpie_movegen.py <positions> <lexicon>`. The SIU
conformance harness (needs an open-protocols checkout beside this
repository): `zigcore/bench/siu_conformance.sh`. Leave values by census
(MAGPIE's): `zig build census -Doptimize=ReleaseFast -- <lexicon> <recipe>
[<output>] [null|leaves]` (4x256 is quick, 3x256,2048 the best measured),
and `zig build census -- blend <a.klv2> <b.klv2> <weight> <out.klv2>`.

## Releases

- A pull request with a change users would notice adds an entry under
  `# Unreleased` in `docs/changelog.md` (the website's change log, which
  the app shows as its release notes).
- A release: `/release-notes v1.0.3` writes the version's section from the
  pull requests merged since the last release and opens a pull request
  with it; merge that, then tag master. The release workflow refuses a
  release tag without a section (`release/notes.py`).

## Development Notes

- Go 1.24+ required (see go.mod)
- Uses structured logging with zerolog
- Extensive test coverage with table-driven tests
- Memory profiling and CPU profiling support built-in
- CI/CD via GitHub Actions with automated testing and Docker builds