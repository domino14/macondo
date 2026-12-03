#!/bin/bash
# Runs the SIU conformance harness (woogles-io/open-protocols,
# siu/conformance) against the Zig engine: the handshake, isready, stop,
# busy, refused gos, one bestmove per go, move syntax and provenance, for
# every mode the engine declares. It checks the protocol, not results; the
# engine's tests and golden files do that.
#
# The harness's positions name lexicons by their sources'; one whose word
# graph isn't under the data path is played with NWL20 instead (the
# positions' words needn't be valid for the checks). The engine runs where
# its default DataPath, ./data, is the data path.
#
# Usage: siu_conformance.sh [open-protocols checkout] [engine] [data path]
# (defaults: ../open-protocols beside this repository,
# zigcore/zig-out/bin/macondo-zig, and the repository's data/).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
protocols=$(realpath "${1:-$root/../open-protocols}")
engine=$(realpath "${2:-$root/zigcore/zig-out/bin/macondo-zig}")
data=$(realpath "${3:-$root/data}")
harness="$protocols/siu/conformance"
if [ ! -f "$harness/siu_conformance.py" ]; then
	echo "no SIU conformance harness at $harness" >&2
	exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python3 -I - "$harness/positions.json" "$data/lexica/gaddag" "$work/positions.json" <<'PY'
import json, os, sys
src, gaddag, dst = sys.argv[1:]
p = json.load(open(src))
for pos in p["positions"]:
    if not os.path.exists(os.path.join(gaddag, pos["lexicon"] + ".kwg")):
        pos["lexicon"] = "NWL20"
json.dump(p, open(dst, "w"), indent=1)
PY
ln -s "$data" "$work/data"
cd "$work"
python3 "$harness/siu_conformance.py" --timeout 30 --positions "$work/positions.json" -- "$engine"
