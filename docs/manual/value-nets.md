# Value nets

- [Back to Manual](/macondo/manual)
- [Back to Main Page](/macondo)

Macondo has neural networks ("value nets") that judge a position: given the
best 50 moves by static equity, a net says how likely each one is to win the
game. They are trained on millions of bot games and play noticeably better
than static equity alone, in a fraction of the time a simulation takes.

## Where you meet them

- `mleval` shows the net's view of the moves you generated (`gen` first),
  or of one move: its win percentage, the mover's expected final spread, the
  chance the opponent bingos next and their expected next score.

  ```
  macondo> gen 3
  macondo> mleval
  1)  8B ANESTRI: value +0.3822, win 69.1%, final spread +52.1, opp bingo 25%, opp next score 37.5
  ```

  See `help mleval` for how it reads the game's history.
- In `autoplay`, a player with `"botCode": "FAST_ML_BOT"` picks its moves
  with the net. Give it `"tritonModel"` to use another net than the
  configured one, so that two nets can play each other.

## On your computer (the default)

Without any setup the nets run on your CPU, through
[ONNX Runtime](https://onnxruntime.ai). The first time a net is needed,
Macondo downloads two things into its data folder:

- the net itself (a few tens of MB), from
  [Hugging Face](https://huggingface.co/domino14/macondo-value-nets);
- ONNX Runtime, the library that runs it (about 30 MB), from
  Microsoft's release on PyPI, checked against a checksum built into
  Macondo.

This works on Linux, Windows and Apple Silicon Macs. On an Intel Mac, or to
use an ONNX Runtime you installed yourself, point Macondo at the library:

```
macondo> setconfig onnxruntime-lib /path/to/libonnxruntime.dylib
```

A CPU is fine for `mleval`, for trying a net and for playing a few games:
on a recent desktop a move takes about a second. For thousands of games,
use a GPU through Triton (below). `setconfig onnx-threads <n>` sets the
threads each net runs on (0, the default, leaves it to ONNX Runtime).

## On a GPU, with Triton

[Triton](https://github.com/triton-inference-server/server) is NVIDIA's
model server. On a GPU it evaluates positions hundreds of times faster
than a CPU (tens of thousands a second, against tens). Setting it up (Docker, the models, the GPU engines) is
described in the [README](https://github.com/domino14/macondo#using-triton).
Once it is running, tell Macondo to use it:

```
macondo> setconfig triton-use-triton true
```

- Macondo reaches Triton over HTTP, at `localhost:8000` unless you
  `setconfig triton-http-url <host:port>`. This is Triton's HTTP port, not
  its gRPC port.
- For a Triton across a network, `setconfig triton-grpc-compression gzip`
  compresses the requests.
- With Triton on, the nets run there only: if Triton can't be reached, you
  get an error rather than a slow evaluation on the CPU. `setconfig
  triton-use-triton false` goes back to the CPU.

`setconfig` takes effect at once and is saved for next time. To use Triton
for one session without changing your settings, start Macondo with the
environment variable `MACONDO_TRITON_USE_TRITON=true` (and
`MACONDO_TRITON_HTTP_URL` if needed). Every setting above can be given this
way: `MACONDO_` and the setting's name in capitals, with `_` for `-`. An
environment variable overrides what `setconfig` saved.

## Which net

`macondo-tf` is the default. `setconfig triton-model-name <name>` picks
another for every game (the setting is named for Triton but applies to the
CPU as well):

| Net | For |
|---|---|
| `macondo-tf` | the default; English lexica |
| `macondo-tf-csw` | Collins lexica (CSW): used automatically |
| `macondo-tf-spanish` | the Spanish letter distribution: used automatically |
| `macondo-tf-selfplay` | an English net trained further on its own games |

The configured name is a base. A game in a Collins lexicon plays with
`<name>-csw` and a game in another alphabet with `<name>-<distribution>`
(`-spanish`, `-german`, ...), when that net exists. English lexica without
their own net use the base net. Other alphabets need their own net: a net
only reads the alphabet it was trained on, so without one, `mleval` and
`FAST_ML_BOT` aren't available in that language.

How the nets were trained and how they compare is in the
[README](https://github.com/domino14/macondo#models).
