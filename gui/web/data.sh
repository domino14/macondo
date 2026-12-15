#!/bin/sh
# Makes the analysis board's data folder: what Macondo's data/ has that the
# app and the engine read, for the lexica named, and manifest.json (each
# file's path and size), which the page's file system lists.
#
#   gui/web/data.sh <Macondo data folder> <out folder> NWL23 CSW24 ...
#
# With LEXICA_ELSEWHERE=1 the lexica's files are listed (their sizes) but
# not copied: the site serves them elsewhere (lexicaUrl; Woogles' /wasm/<year>/).
#
# A lexicon's word map only compressed (lexica/<name>.wmp.zst, a sixth of
# its .wmp), where the data folder has one: the engine reads it, or makes
# one in memory where it has room, and the page lists only those that fit
# a device (web/boot.ts). Never a plain .wmp (hundreds of MB), and no rack
# tables.
set -e
src=$1; out=$2; shift 2
mkdir -p "$out"
rm -f "$out/.elsewhere"
cp -r "$src/letterdistributions" "$out/"
[ -d "$src/layouts" ] && cp -r "$src/layouts" "$out/"
mkdir -p "$out/strategy/default" "$out/lexica/gaddag"
for f in winpct.csv preendgame.json; do
  [ -f "$src/strategy/default/$f" ] && cp "$src/strategy/default/$f" "$out/strategy/default/"
done
[ -f "$src/strategy/winpct.csv" ] && cp "$src/strategy/winpct.csv" "$out/strategy/"
for lex in "$@"; do
  for ext in kwg klv2; do
    f="$src/lexica/gaddag/$lex.$ext"
    [ -f "$f" ] || continue
    if [ -n "$LEXICA_ELSEWHERE" ]; then
      echo "lexica/gaddag/$lex.$ext $(wc -c < "$f")" >> "$out/.elsewhere"
    else
      cp "$f" "$out/lexica/gaddag/"
    fi
  done
  f="$src/lexica/$lex.wmp.zst"
  if [ -f "$f" ]; then
    if [ -n "$LEXICA_ELSEWHERE" ]; then
      echo "lexica/$lex.wmp.zst $(wc -c < "$f")" >> "$out/.elsewhere"
    else
      cp "$f" "$out/lexica/"
    fi
  fi
  [ -d "$src/strategy/$lex" ] && [ -f "$src/strategy/$lex/preendgame.json" ] && mkdir -p "$out/strategy/$lex" && cp "$src/strategy/$lex/preendgame.json" "$out/strategy/$lex/"
done
cd "$out"
python3 - <<'PY'
import json, os
files = {}
if os.path.exists(".elsewhere"):
    for line in open(".elsewhere"):
        p, n = line.split()
        files[p] = int(n)
    os.remove(".elsewhere")
for root, _, names in os.walk("."):
    for n in names:
        if n == "manifest.json":
            continue
        p = os.path.join(root, n)[2:]
        files[p] = os.path.getsize(p)
json.dump({"files": files}, open("manifest.json", "w"), indent=0, sort_keys=True)
print(len(files), "files,", sum(files.values()) // 1024, "KB")
PY
