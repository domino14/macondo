# macondo

A crossword board game solver. It may be the best one in the world (so far).

Current master build status:

![Build status](https://github.com/domino14/macondo/actions/workflows/build-and-deploy-bot.yml/badge.svg)

# What is a crossword board game?

A crossword board game is a board game where you take turns creating crosswords
with one or more players. Some examples are:

- Scrabble™️ Brand Crossword Game
- Words with Friends
- Lexulous
- Yahoo! Literati (defunct)

# How to use Macondo:

See the manual and information here:

https://domino14.github.io/macondo

## Installing and updating

Download the zip for your system from the
[releases](https://github.com/domino14/macondo/releases) (each release
lists the downloads' SHA-256 in `SHA256SUMS`), unpack it, and double-click
`macondo-gui`, the app (or run `./macondo-gui` in a terminal): it offers
to install itself and starts. The shell, `./macondo` in a terminal, offers
the same. On macOS, open the disk image (`.dmg`) and drag Macondo to
Applications. `START-HERE.txt` in the download has the steps for each
system, including getting past macOS's and Windows's warnings about
programs that aren't signed. `macondo install` installs without starting.
Macondo is installed for your user only, no admin rights needed:

| | Program | Data (lexica, nets, your files) |
| --- | --- | --- |
| Linux | `~/.local/share/macondo/app` (linked from `~/.local/bin/macondo` and `~/.local/bin/macondo-gui`) | `~/.local/share/macondo/data` |
| macOS | `Macondo.app` in Applications (the shell and the engine are in it, in `Contents/MacOS`) | `~/Library/Application Support/Macondo/data` |
| Windows | `%LOCALAPPDATA%\Programs\Macondo` | `%LOCALAPPDATA%\Macondo\data` |

Starting the downloaded `macondo` again starts the installed copy (a newer
download offers to replace it). `data-path` in the config (or
`MACONDO_DATA_PATH`) puts the data elsewhere. A data folder from an older release, unpacked with the
program, is offered to be moved there the first time. In the shell,
`update` says whether a newer release is out, `update install` installs
it (checked against its SHA-256), and `update restart` starts it.
Previews (tags like `v0.15.0-rc.1`) are pre-releases: `update` offers
them only to someone already running a preview, along with the release
that follows.

A checkout of this repository keeps using its own `data/` folder.

# protoc

To generate pb files, run this in the macondo directory:

`go generate`

Make sure you have done

`go install google.golang.org/protobuf/cmd/protoc-gen-go@latest`

# Creating a new release

(Notes mostly for myself)

Tag the release; i.e. `git tag vX.Y.Z` (or `vX.Y.Z-rc.1` for a preview, published as a pre-release), then `git push --tags`. This will kick off a github action that builds and uploads the latest binaries. Then you should generate some release notes manually.

# Using Triton

The value nets run on the CPU by default, through ONNX Runtime, which Macondo
downloads with the first net it needs (see the
[manual page](docs/manual/value-nets.md)). That is fine for `mleval` and a few
games. For many games, serve them from Triton on an NVIDIA GPU: it is hundreds
of times faster, but not trivial to run locally. You need Docker and
the NVIDIA Container Toolkit (for GPU access from Docker).

1. **Download the models.** They are not in this repository (see
   [Getting the models](#getting-the-models)). Triton reads them from
   `data/strategy/default/models/`, so fetch them there once:

   ```
   pytorch/fetch-models.sh
   ```

2. **Build the engines, once per machine.** Triton runs each model as a
   TensorRT engine (`model.plan`), compiled from the downloaded `model.onnx`
   for your GPU. Engines are not in git because one only loads on the GPU
   generation and TensorRT version that built it. This builds every missing
   or out-of-date engine inside the same Triton image the server uses, so
   the versions always match (about 20 s per model):

   ```
   pytorch/build-engines.sh
   ```

   Run it again after changing GPUs or the Triton image (set `TRITON_IMAGE`
   if you use a different one than below; `FORCE=1` rebuilds everything).

3. **Start Triton.** If your macondo directory is at `$HOME/code/macondo`:

   ```
   docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002     -v $HOME/code/macondo/data/strategy/default/models/:/models     nvcr.io/nvidia/tritonserver:26.08-py3     tritonserver --model-repository=/models
   ```

4. **Point macondo at it:** in the shell, `setconfig triton-use-triton true`
   (and `setconfig triton-http-url <host:port>` if Triton's HTTP port is not
   `localhost:8000`), or for one session the environment variables
   `MACONDO_TRITON_USE_TRITON=true` and `MACONDO_TRITON_HTTP_URL`. The engine
   reaches Triton over HTTP, and only there: with Triton on, a server it
   can't reach is an error, not a fallback to the CPU. For a Triton across a
   network, `triton-grpc-compression gzip` compresses its requests.

The model is chosen with `triton-model-name` and `triton-model-version` in
the config (or `MACONDO_TRITON_MODEL_NAME` / `MACONDO_TRITON_MODEL_VERSION`).
With `--model-control-mode=explicit`, Triton must also be told to load it
(`--load-model=<name>` or `pytorch/triton-models.sh load <name>`).

## Models

Four value nets are published at
[huggingface.co/domino14/macondo-value-nets](https://huggingface.co/domino14/macondo-value-nets).
All are transformers with a token per square, scoring each of the top 50
static-equity candidates by win probability. `macondo-tf` and
`macondo-tf-csw` have 12 layers of width 256 (9.6M parameters);
`macondo-tf-selfplay` and `macondo-tf-spanish` have 8 layers of width 192
(`macondo-tf-selfplay` has 3.7M parameters) and play about 1.6 times as
fast on a GPU:

| name | trained on | vs HastyBot | head to head |
|---|---|---|---|
| `macondo-tf` (default) | 81M HastyBot self-play games, 6 passes, one position per game per pass | 58.42% ± 0.18 | beats the 8 × 192 net on the same games (58.14%) 50.64% ± 0.16 |
| `macondo-tf-selfplay` | the 54M-game net fine-tuned on 3M of its own games (mixed 50/50 with 3M HastyBot games) | 57.07% ± 0.18 | beats the 54M-game net 50.37% ± 0.16 |
| `macondo-tf-csw` (Collins lexica) | 81M CSW24 HastyBot self-play games, 6 passes | 58.55% ± 0.18 (CSW24) | beats the 8 × 192 net on the same games (58.06%) 50.37% ± 0.16 |
| `macondo-tf-spanish` (Spanish letter distribution) | 27M FILE2017 HastyBot self-play games, 6 passes, three positions per game per pass | 58.21% ± 0.18 (FILE2017) | |

Win rates are 100k game pairs, ties counted half, with a 95% interval, in
NWL23 unless marked. The self-play net exploits HastyBot a little less but beats its parent head to
head. Training runs and matches are logged in `pytorch/RUNS.md` and
`pytorch/experiments.md`. To rebuild them, or train one for another lexicon
(any alphabet: see `pytorch/features.py`), follow `pytorch/TRAINING.md`.

To pick one for a whole session, set `triton-model-name` (e.g.
`MACONDO_TRITON_MODEL_NAME=macondo-tf-selfplay`). In `autoplay`, a
player's `tritonModel` gives it its own model, so the two can play each
other.

Each lexicon family can have its own net. The model name is a base: a game
plays with `<base>-csw` in the Collins lexica, and `<base>-<distribution>`
(`-german`, `-french`, ...) in other alphabets, when that model exists:
served by Triton, or (without Triton) on disk or published on Hugging Face. English lexica without their own model
fall back to the base model; another alphabet without one cannot use the
net, since a net only reads the alphabet it was trained on. Triton in its
default mode loads every model in the repository, a few hundred MB of GPU
memory each.

### Getting the models

The nets are published on Hugging Face, not kept in this repository. Each
version of macondo downloads from one fixed revision there
(`DefaultMLModelsURL` in `config/config.go`), the one it was tested with.
They go in `data/strategy/default/models/<name>/1/`, which is created if
it does not exist:

- **Without Triton** you need do nothing: the first time a game needs a
  net (a `FAST_ML_BOT` turn or `mleval`), macondo
  downloads it (15 to 40 MB) and keeps it. A lexicon with no published net
  gets an error saying so, e.g. `no french model for FRA24`.
- **With Triton**, which reads the folder directly, run
  `pytorch/fetch-models.sh` (just curl) once after cloning and again after
  pulling a version that moves the revision. Give it model names to fetch
  only those.
- **By hand**, each file is at
  `<DefaultMLModelsURL>/<name>/1/model.onnx` and `<name>/config.pbtxt`,
  or use the Hugging Face CLI:
  `hf download domino14/macondo-value-nets --revision <rev> --local-dir data/strategy/default/models --exclude README.md`.

Next to each downloaded `model.onnx`, `model.onnx.source` records the URL
it came from, so a newer revision replaces it. A `model.onnx` without one
(a net you trained, say) is never replaced. Setting `ml-models-url`
(`MACONDO_ML_MODELS_URL`) points the downloads elsewhere; an empty value
turns them off.

Each model folder holds:

- `model.onnx`: the model itself, its graph and full-precision (fp32)
  weights, in the portable ONNX format. This is what is published. The CPU
  path below runs it directly.
- `model.plan` (built by `pytorch/build-engines.sh`, not committed): the
  TensorRT engine Triton serves, the same net compiled for your GPU in half
  precision (fp16), which is much faster on NVIDIA tensor cores and changes
  the outputs only by rounding (win probabilities by about 0.002).
- `config.pbtxt`: Triton's description of the model's inputs and outputs.

# Running the neural network without a GPU

Without Triton (`triton-use-triton` false), the engine (`macondo-zig`)
runs the same model's `model.onnx` on the CPU with
[ONNX Runtime](https://github.com/microsoft/onnxruntime). Slower than a
GPU (a turn's 50 candidates take about a second on four cores), but
enough for `mleval` and the occasional game.

Nothing to set up on Linux (x86-64 and ARM), Apple Silicon Macs (macOS 14
or later) and Windows: the first time a net runs, macondo downloads ONNX
Runtime (Microsoft's release on PyPI, checked against a pinned SHA-256)
into `data/onnxruntime/`, and the model as below. Elsewhere (an Intel Mac),
or to use another copy:

1. Get ONNX Runtime 1.16 or later: `pip install onnxruntime` (the library
   is `onnxruntime/capi/libonnxruntime.*` in the package) or, on macOS,
   `brew install onnxruntime`.
2. Point macondo at the library, in the config or the environment:
   `onnxruntime-lib: /path/to/libonnxruntime.so`
   (`MACONDO_ONNXRUNTIME_LIB`); without it the engine looks on the
   system's library search path, which leaves out Homebrew's
   `/opt/homebrew/lib`.

Optional: `onnx-threads` (`MACONDO_ONNX_THREADS`), threads per
evaluation; ONNX Runtime picks one per core by default. The model is
picked as above (`triton-model-name`); macondo makes
`data/strategy/default/models/<name>/<version, default 1>/model.onnx`
available, downloading it the first time (see
[Getting the models](#getting-the-models)), and the engine loads it.

The engine needs a build linked against the system's C library to load
ONNX Runtime: native builds on Linux are, the static Linux builds are not.

# Acknowledgments

> If I have seen further, it is by standing on the shoulders of giants.
> — Isaac Newton

Macondo is built on the work of many people:

- **Maven** — Brian Sheppard. The first truly great crossword game AI. Its
  endgame algorithm may still have the best balance of speed and accuracy of
  any.
- **[Quackle](https://github.com/quackle/quackle)** — John O'Laughlin and
  Jason Katz-Brown. They generously open-sourced their engine, and it spread
  far and wide. Quackle introduced superleaves: a value for every possible
  leave.
- **[Wolges](https://github.com/andy-k/wolges)** — Andy Kurnia. His shadow
  move generation and his KWG word graphs (and WordSmog's) were a step change
  over our old GADDAG algorithms, and his leave values are the best we have.
  Macondo's KWG and KLV files are his formats.
- **Heuri** — Alejandro González Romero et al.
  ([paper](https://upcommons.upc.edu/server/api/core/bitstreams/0b2684a7-a1da-4e17-a795-43da2f8e5f47/content)).
  They created the word map algorithm, the basis of our word maps (WMP), the
  fastest method we know for best-first move generation.
- **Ortograf** — Gilles Blanchette and Francis Desjardins. Their exhaustive
  endgame and pre-endgame solvers are astonishing. They showed that truly
  fast endgames are possible with chess techniques such as NegaScout and
  parallel minimax, and they worked these out without reading the papers.
  Their endgame is likely still faster than ours.
- **[MAGPIE](https://github.com/jvc56/MAGPIE)** — Josh Castellano and John
  O'Laughlin. They heavily optimized many of Macondo's algorithms and invented
  new ones of their own. Macondo's Zig core is built largely on MAGPIE's
  optimizations.
- **Morris Greenberg** — a statistics PhD candidate who drew on his deep
  knowledge of Bayesian statistics to devise a better algorithm for range
  finding (inference).
- **David Shin** — whose ideas greatly improved our neural network.
- **All of you, and the Woogles community** — for patiently testing every one
  of our improvements.

Some of the code for the endgame solver was influenced by the MIT-licensed
chess engine Blunder: https://github.com/algerbrex/blunder
