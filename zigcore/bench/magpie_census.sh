#!/bin/bash
# MAGPIE's census checksums (magpie_census.c) on the CGPs of
# src/census/census.zig's test_cgps, with Macondo's CSW21 word graph and
# leaves: the expected values of its "a board's census is MAGPIE's" test.
#
# Usage: magpie_census.sh [MAGPIE checkout] [Macondo data path]
# MAGPIE must have been built with `make magpie BUILD=no_pgo_release`.
set -euo pipefail
magpie=$(realpath "${1:-$HOME/code/magpie}")
data=$(realpath "${2:-$(dirname "$0")/../../data}")
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

objs=$(ls -d "$magpie"/obj/no_pgo_release-*-b15-r7 | head -1)
gcc -O3 -flto -march=native -DNDEBUG -DBOARD_DIM=15 -DRACK_SIZE=7 \
  -I"$magpie/src" -o "$work/magpie_census" "$here/magpie_census.c" \
  $(find "$objs/src" -name '*.o') -lm -lpthread

# MAGPIE's data layout, with Macondo's lexicon files.
mkdir -p "$work/data/lexica"
for d in "$magpie"/data/*; do
  [ "$(basename "$d")" = lexica ] || ln -s "$d" "$work/data/"
done
ln -s "$data/lexica/gaddag/CSW21.kwg" "$data/lexica/gaddag/CSW21.klv2" "$work/data/lexica/"

# The test's positions, without their lexicon field.
grep -o '"[0-9A-Za-z/?]* [A-Z?]*/[A-Z?]* [0-9]*/[0-9]* 0' "$here/../src/census/census.zig" | tr -d '"' > "$work/cgps.txt"
cd "$magpie"
"$work/magpie_census" "$work/data" < "$work/cgps.txt"
