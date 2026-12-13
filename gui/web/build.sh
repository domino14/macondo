#!/bin/sh
# Builds the analysis board (the app in a browser) into gui/frontend/dist-web:
# the engine (zig build wasm), the app's Go side (GOOS=js) and the frontend.
#
#   gui/web/build.sh            # everything
#   gui/web/build.sh wasm       # the two wasm modules only (for npm run dev:web)
#
# The data is served separately: gui/web/data.sh makes a folder of it with
# its manifest.
set -e
cd "$(dirname "$0")/../.."
root=$(pwd)
out=gui/frontend/public-web
mkdir -p "$out"
version=$(git describe --tags --always 2>/dev/null || echo web)

(cd zigcore && zig build wasm -Doptimize=ReleaseFast -Dversion="$version")
cp zigcore/zig-out/web/macondo-zig.wasm "$out/"
(cd gui && GOOS=js GOARCH=wasm go build -trimpath -ldflags "-s -w -X main.GitVersion=$version" -o "$root/$out/gui.wasm" .)
cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" "$out/"
ls -la "$out"
[ "$1" = wasm ] && exit 0
cd gui/frontend && npm run build:web
