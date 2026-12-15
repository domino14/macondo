#!/bin/sh
# Packs the analysis board for a site to serve: analysis-board-<version>.tar.gz
# with the page and its files at the top (no folder of its own), data/ with
# its manifest, and VERSION. Run gui/web/build.sh first.
#
#   gui/web/bundle.sh v1.0.4 dist
#
# Writes <out folder>/analysis-board-<version>.tar.gz and its .sha256.
#
# What the site adds:
# - site.json beside the page (see boot.ts): where the data and the lexica
#   are, and whether it is Woogles.
# - The lexica: data/ has none, since a site serves its own (Woogles: the
#   files its analyzer uses, /wasm/<year>/). Each one the board may load goes
#   into data/manifest.json's files as "lexica/gaddag/<name>": <size>, and
#   each word map the site serves beside them (<lexicon>.wmp.zst; never a
#   plain .wmp) as "lexica/<lexicon>.wmp.zst": <size>.
#
# The board's files have no hashes in their names (gui.wasm, the engine and
# the page must come from one build), so a site serves each version from a
# folder of its own.
set -e
version=${1:?usage: gui/web/bundle.sh <version> <out folder>}
out=${2:?usage: gui/web/bundle.sh <version> <out folder>}
cd "$(dirname "$0")/../.."
web=gui/frontend/dist-web
[ -f "$web/web.html" ] || { echo "no $web/web.html: run gui/web/build.sh first" >&2; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -r "$web/." "$stage/"
# The dev server's extras, if any (its data, test games, the phone frame).
rm -rf "$stage/data" "$stage/games" "$stage/phone.html" "$stage/site.json"
gui/web/data.sh data "$stage/data"
echo "$version" > "$stage/VERSION"
mkdir -p "$out"
out=$(cd "$out" && pwd)
name="analysis-board-$version.tar.gz"
tar -czf "$out/$name" -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner .
cd "$out"
sha256sum "$name" > "$name.sha256"
cat "$name.sha256"
tar -tzf "$name" | grep -c . | sed 's/$/ files/'
du -h "$name" | cut -f1
