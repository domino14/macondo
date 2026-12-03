# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Macondo is a crossword board game solver written in Go, designed to be "the best one in the world." It supports various crossword-style games like Scrabble, Words with Friends, and similar tile-based word games.

## Build and Development Commands

### Core Build Commands
- `make` - Builds all main binaries (shell, bot, mlproducer) and the Zig engine (bin/macondo-zig; needs the pinned Zig)
- `make macondo_zig` - The Zig engine alone
- `make clean` - Remove all binaries from bin/ directory
- `go generate` - Generate protobuf files (requires protoc-gen-go)

### Individual Binary Builds
- `make macondo_shell` - Interactive shell interface (bin/shell)
- `make macondo_bot` - Bot client (bin/bot)
- `make mlproducer` - Machine learning data producer (bin/mlproducer)

### Testing
- `go test ./...` - Run all tests
- `go test ./path/to/package` - Run tests for specific package

### Protobuf Generation
Requires: `go install google.golang.org/protobuf/cmd/protoc-gen-go@latest`
- `protoc --go_out=gen --go_opt=paths=source_relative ./api/proto/macondo/macondo.proto`

## Architecture Overview

### Core Packages

**Game Engine (`game/`)**
- `Game` struct manages complete game state and business logic
- Handles drawing tiles, making moves, scoring, turn management
- Integrates with board, lexicon, cross-sets, and move generation
- Game-agnostic - AI and human players operate at higher levels

**Move Generation (`movegen/`)**
- Generates all legal moves for a given board position and rack
- Uses GADDAG (Directed Acyclic Word Graph) for efficient word finding
- Integrates with cross-set generation for constraint checking

**Board Management (`board/`)**
- `GameBoard` represents the playing surface with premium squares
- Handles tile placement, scoring calculation, and board state
- Cross-set generation for legal tile placement constraints

**AI Components (`ai/`)**
- `ai/bot/` - Bot filters and decision-making logic
- `ai/turnplayer/` - Turn-based player implementations
- `ai/simplesimmer/` - Simple simulation engine

**Lexicon & Word Validation (`lexicon/`)**
- Manages word dictionaries (KWG format from Andy Kurnia's Wolges)
- Handles different lexicons (TWL, CSW, etc.)

**Equity Calculation (`equity/`)**
- Multiple equity calculators for different game phases
- Leave value calculations, opening/endgame/preendgame evaluators
- Supports neural network models (run by the engine, or Triton)

**Move Representation (`move/`, `tinymove/`)**
- `move/` - Full move representation with metadata
- `tinymove/` - Compressed move format for memory efficiency

### Neural Network Integration

The value nets run in the Zig engine (`mleval`, the ML bot in autoplay):
- **ONNX Runtime** (default): the engine loads the library at run time
  (`onnxruntime-lib`) and runs the model's `model.onnx` on the CPU
- **Triton Server** (recommended): NVIDIA's inference server, which the
  engine reaches over HTTP (`triton-http-url`)
  - Set `MACONDO_TRITON_USE_TRITON=true` environment variable
  - Models stored in `data/strategy/default/models/`
- Macondo's own Go code runs a net only on Triton, over gRPC (`triton-url`)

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
  the same PR that makes its cross-check pass.
- Use the pinned Zig version only. A Zig upgrade is its own PR.
- Compute code does no I/O: data comes in as byte slices, allocators are
  passed in, searches can be stopped and report progress through callbacks.
  Concurrency comes in as a `std.Io` (worker groups, mutexes, events),
  used for nothing else, so a WASM build can supply its own.
- Every ported module needs its Go tests ported and a passing cross-check
  against the Go implementation (single thread, fixed seed, exact match).
- Do not remove or change the Go implementation of a module while porting
  it; the Go code is the reference.

Commands (from `zigcore/`): `zig build` (engine binary at
`zig-out/bin/macondo-zig`), `zig build test` (unit tests),
`zig fmt --check .`, `zig build lint` (assignments whose aggregate reads
what it has already written, e.g. a swap `x = .{ x[1], x[0] }`), and from the repo root `go test ./zigcore/crosscheck/`
(cross-checks; they skip if the binary isn't built, and use
`MACONDO_ZIG_ENGINE` if set). Speed: write positions with
`go test ./zigcore/crosscheck/ -run TestWritePositions -crosscheck.positions
<file>`, then time them with `zig build bench -Doptimize=ReleaseFast --
<file>` and `go test ./zigcore/crosscheck/ -run XXX -bench BenchmarkStatic
-crosscheck.positions <file>`; sims with `BENCH_MODE=sim` (iterations as the
second argument), `-bench BenchmarkSim` and `zigcore/bench/magpie_sim.sh`. Move
generation against MAGPIE's: `zigcore/bench/magpie_movegen.py <positions>
<lexicon>`. The SIU conformance harness (needs an open-protocols checkout
beside this repository): `zigcore/bench/siu_conformance.sh`.

## Development Notes

- Go 1.24+ required (see go.mod)
- Uses structured logging with zerolog
- Extensive test coverage with table-driven tests
- Memory profiling and CPU profiling support built-in
- CI/CD via GitHub Actions with automated testing and Docker builds