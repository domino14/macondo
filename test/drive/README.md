# Driving test

`drive.py` uses Macondo the way a new user does, then checks what it did.
It's meant to be run by hand, before a release or after a change to how
Macondo is set up, installed or run. It isn't part of CI.

## How it works

1. It clones this repository at a commit (`--ref`, `HEAD` by default) into
   a new work folder and builds the clone with `make`. With `--zip`, it
   unpacks a release zip and installs it as a user does: it starts the
   unpacked `macondo`, answers yes to installing, and checks that the
   installed copy starts (and, started again, starts without asking).
2. It makes up a new user: an empty home folder, so no config and nothing
   downloaded yet, and no `MACONDO_*` variables.
3. It runs the shell under a pseudo-terminal, as in a real terminal, and
   gives it commands one at a time.

Each step checks:
- the command's output;
- the files the shell wrote or downloaded;
- how long the command took.

Nothing outside the work folder is touched. Your own config and data are
never read or written.

| Session | What it covers |
| --- | --- |
| `first` | A first start: no errors logged; NWL23 downloaded; the word map made and saved; a bingo scored; a phony challenged off; `check`, `leave`, `winpct`. |
| `again` | A second start: nothing downloaded again; the saved word map read, not remade; the first `gen` under 3 s. |
| `analysis` | A GCG loaded; a sim to its stopping condition; other commands answering "busy" during a sim; `sim stop`; `infer`, and a sim using it; export and reload; an endgame and a pre-endgame solved (the pre-endgame's known answer). |
| `lexica` | CSW24 downloaded and its word map saved; a changed word graph downloaded again and its stale word map remade; Spanish (FILE2017); WordSmog. |
| `errors` | Bad input refused while the session goes on; the engine killed under the shell and a new one started; the shell killed mid-sim and its engine quitting too; `update` in a development build. |

After every session it checks that:
- `exit` ends the shell quietly;
- no engine process is left running;
- no temporary files are left in the data folder.

## Running it

```sh
test/drive/drive.py                            # HEAD of this checkout
test/drive/drive.py --ref v0.15.0-rc.1         # a tag or branch
test/drive/drive.py --zip macondo-v0.15.0-rc.1-linux-x86_64.zip
test/drive/drive.py --reuse /path/to/workdir   # reuse a clone and build
test/drive/drive.py --only first,errors        # some sessions only
```

`--reuse` is for iterating on the driver. It keeps the earlier run's clone
and binaries, but resets the home folder and the clone's `data/` to their
first-start state.

**Requirements:**
- Python 3 (standard library only), on Linux or macOS;
- `git`, Go and Zig, as `make` needs them (not with `--zip`);
- the network: lexica download as they would for a user, about 60 MB.

**Output:**
- one line per check, then a summary;
- the transcript of each session, in `<workdir>/transcripts/`;
- exit status 0 only when every check passes;
- a `WARN` doesn't fail the run.

Checks use what must hold rather than exact outputs: the number of moves
and their order, a known solution, which files exist, time limits. Sims
aren't the same from run to run, so their exact numbers aren't checked.
