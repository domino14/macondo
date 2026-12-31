// The analysis board: the app in a browser (src/web). `npm run build:web`
// writes dist-web/, to serve with gui.wasm, macondo-zig.wasm and
// wasm_exec.js beside web.html (gui/web/build.sh puts them in public-web/)
// and the data where dataUrl says, under the headers that make the page
// cross-origin isolated (COOP same-origin, COEP require-corp or
// credentialless).
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
};

export default defineConfig({
  base: "./",
  publicDir: "public-web",
  // The browser's build (src/phone.ts's isWeb), known when the app's
  // modules are, whatever loads them first.
  define: { __MACONDO_WEB__: "true" },
  server: {
    host: "127.0.0.1",
    port: 9246,
    headers: isolation,
    // Woogles' API, as the board finds it when Woogles serves it.
    proxy: { "/api": { target: "https://woogles.io", changeOrigin: true } },
    fs: { allow: ["..", "../../zigcore/web", "../../docs/changelog.md"] },
  },
  preview: { headers: isolation },
  build: {
    outDir: "dist-web",
    // The board, and its analysis alone for a stream (src/web/obs).
    rollupOptions: { input: ["web.html", "obs.html"] },
  },
  worker: { format: "es" },
  plugins: [react()],
  assetsInclude: ["**/*.hdr"],
});
