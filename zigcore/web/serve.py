#!/usr/bin/env python3
"""Serves the browser engine's demo with the headers SharedArrayBuffer needs.

    python3 web/serve.py [port]     (from zigcore/, after `zig build wasm`)

/ is web/, /wasm/ is zig-out/web/, /data/ is Macondo's data/ (or MACONDO_DATA_PATH).
"""
import http.server
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = {
    "/wasm/": os.path.join(HERE, "..", "zig-out", "web"),
    "/data/": os.environ.get("MACONDO_DATA_PATH", os.path.join(HERE, "..", "..", "data")),
}


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        for prefix, root in ROOTS.items():
            if clean.startswith(prefix):
                return os.path.join(root, clean[len(prefix):])
        return os.path.join(HERE, clean.lstrip("/"))

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


http.server.SimpleHTTPRequestHandler.extensions_map[".wasm"] = "application/wasm"
http.server.SimpleHTTPRequestHandler.extensions_map[".js"] = "text/javascript"
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8723
print(f"http://127.0.0.1:{port}/demo.html")
http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
