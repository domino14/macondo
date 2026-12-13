#!/bin/sh
# Puts the analysis board into a liwords checkout, for its dev server:
#
#   gui/web/install-liwords.sh <liwords-ui folder> <Macondo data folder> CSW24 NWL23 ...
#
# public/analysis-board/ gets the board (dist-web), its data folder (no
# lexica) and site.json; public/wasm/2026/ gets the lexica's word graphs and
# leaves where they aren't there yet (Woogles serves them there for wolges;
# the board reads the same files). Run gui/web/build.sh first.
set -e
here=$(cd "$(dirname "$0")" && pwd)
ui=$1; data=$2; shift 2
board="$ui/public/analysis-board"
rm -rf "$board"
mkdir -p "$board" "$ui/public/wasm/2026"
cp -r "$here/../frontend/dist-web/." "$board/"
# The dev server's extras (its data, test games, the phone frame).
rm -rf "$board/data" "$board/games" "$board/phone.html"
LEXICA_ELSEWHERE=1 "$here/data.sh" "$data" "$board/data" "$@"
for lex in "$@"; do
  for ext in kwg klv2; do
    f="$data/lexica/gaddag/$lex.$ext"
    [ -f "$f" ] && [ ! -f "$ui/public/wasm/2026/$lex.$ext" ] && cp "$f" "$ui/public/wasm/2026/"
  done
done
cat > "$board/site.json" <<JSON
{ "dataUrl": "./data", "lexicaUrl": "/wasm/2026/", "woogles": true }
JSON
du -sh "$board"
