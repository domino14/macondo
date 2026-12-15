import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import wails from "@wailsio/runtime/plugins/vite";

export default defineConfig({
  // The desktop app's build: not the browser's (src/phone.ts's isWeb).
  define: { __MACONDO_WEB__: "false" },
  server: {
    host: "127.0.0.1",
    port: Number(process.env.WAILS_VITE_PORT) || 9245,
    strictPort: true,
    // The icon is in ../build, beside the app's other icons; the release
    // notes are the website's change log (src/notes.ts).
    fs: { allow: ["..", "../../docs/changelog.md"] },
  },
  plugins: [react(), wails("./bindings")],
  assetsInclude: ["**/*.hdr"],
});
