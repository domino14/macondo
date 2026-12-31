// The app in a browser: the analysis board. Starts the engine
// (macondo-zig.wasm in Web Workers), then the app's Go side (gui.wasm, Go's
// js/wasm) on a file system of its own, and points the frontend's Wails
// calls and events at it. The frontend is the desktop app's, unchanged.
//
// The page is configured by site.json beside it, window.MACONDO_WEB (set by
// the page that hosts it) or the URL's query, the last first:
//
//   dataUrl      where Macondo's data folder is served (with manifest.json)
//   lexicaUrl    where its lexica/gaddag files are, if elsewhere (Woogles'
//                /wasm/<year>/, which its other tools load too)
//   turn         the turn to show first (with game)
//   wasmUrl      where macondo-zig.wasm and gui.wasm are (default: beside the page)
//   game         the game to open: a path in the page's file system, a URL
//                of a GCG, woog:<id>
//   gcgUrl       a GCG to fetch and open (same origin)
//   lexicon      the lexicon for games that don't name one
//   woogles      "true" on Woogles: the app follows the player's Woogles
//                look, and Woogles' board is its default style
//   back         a path on this site to go back to ("Back to game": the
//                Woogles game room it was opened from; read by web/back.ts)

import { followWooglesLook, wooglesDark } from "../board/look";
import { setTransport, objectNames } from "@wailsio/runtime";
import { startEngine, deviceLimits, canRunEngine } from "../../../../zigcore/web/engine.js";
import { makeGoFs } from "./goFs";
import { savedEngineMemory, savedEngineThreads } from "../engineMemory";
import { lexica, recordsHost } from "./library";

declare global {
  interface Window {
    MACONDO_WEB?: Record<string, string>;
    _wails: { dispatchWailsEvent?: (e: { name: string; data: unknown }) => void };
    Go: new () => { importObject: WebAssembly.Imports; run(i: WebAssembly.Instance): Promise<void>; argv: string[]; env: Record<string, string> };
    macondoHost: unknown;
    macondoBridge: { call(id: number, args: string): Promise<string>; engineLine(l: string): void; engineEnd(): void; ready: boolean };
  }
}

export type BootProgress = (what: string) => void;

// The site's settings (site.json beside the page, if any: where the site
// keeps the data and lexica), under window.MACONDO_WEB's and the URL's.
let site: Record<string, string> = {};

async function loadSite() {
  try {
    const r = await fetch("./site.json");
    if (r.ok && (r.headers.get("Content-Type") || "").includes("json")) site = await r.json();
  } catch {
    // None: the defaults.
  }
}

function config(): Record<string, string> {
  const out: Record<string, string> = { ...site, ...(window.MACONDO_WEB ?? {}) };
  const q = new URLSearchParams(location.search);
  for (const k of ["dataUrl", "lexicaUrl", "wasmUrl", "game", "gcgUrl", "turn", "lexicon", "threads", "memory", "wooglesApi"]) {
    const v = q.get(k);
    if (v) out[k] = v;
  }
  return out;
}

function loadScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error("couldn't load " + src));
    document.head.appendChild(s);
  });
}

function download(name: string, data: Uint8Array) {
  const blob = new Blob([data as BlobPart]);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(a.href);
    a.remove();
  }, 1000);
}

/** What the page's engine is, for the app's engine panel. */
export const webEngineInfo: { threads: number; memoryMB: number; mobile: boolean; files: Record<string, number> } = {
  threads: 0,
  memoryMB: 0,
  mobile: false,
  files: {},
};

/** The turn to show once the game is loaded (the page's turn=), if any. */
export function initialTurn(): number | null {
  const t = config().turn;
  return t !== undefined && t !== "" && Number.isFinite(Number(t)) ? Number(t) : null;
}

/** Whether the page names a game to open (game=, gcgUrl=): then none is reopened from the last visit. */
export function hasInitialGame(): boolean {
  const c = config();
  return !!(c.game || c.gcgUrl);
}

/** What boot gives the page: put writes a file into the app's file system
 * and returns its path there, which Load takes. */
export type Booted = { put(name: string, data: Uint8Array): string };

/** Boots the engine and the app's Go side. defaultThreads: the engine's
 * threads where the address doesn't say, in place of the player's choice
 * and the device's default. */
export async function boot(progress: BootProgress, defaultThreads?: number): Promise<Booted> {
  if (!canRunEngine()) {
    throw new Error(
      "This page can't run the engine: it needs SharedArrayBuffer, which a page has only when it is cross-origin isolated (served with Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers).",
    );
  }
  await loadSite();
  const cfg = config();
  // On Woogles (its site.json says so) the app looks as the player's
  // Woogles does: its color mode, and the board's and tiles' styles; the
  // page too while it loads.
  if (String(cfg.woogles) === "true") {
    followWooglesLook();
    document.documentElement.setAttribute("data-mantine-color-scheme", wooglesDark() ? "dark" : "light");
  }
  const dataUrl = new URL(cfg.dataUrl || "./data", location.href).href.replace(/\/$/, "");
  const lexicaUrl = cfg.lexicaUrl ? new URL(cfg.lexicaUrl, location.href).href : undefined;
  const wasmUrl = new URL(cfg.wasmUrl || "./", location.href).href.replace(/\/?$/, "/");
  const limits = deviceLimits();
  // The page's option, else the player's choice, else the device's
  // default.
  const threads = Number(cfg.threads) || defaultThreads || savedEngineThreads() || limits.threads;
  // The page's option, else the player's choice (a computer's), else the
  // device's default.
  const memoryMB = Number(cfg.memory) || (limits.mobile ? 0 : savedEngineMemory()) || limits.memoryMB;

  // The word maps the site serves (lexica/<name>.wmp.zst, a sixth of the
  // map): the engine reads those it's given, unpacking each to about six
  // times its file, the file still in memory: wordMapRead times it in all.
  // Given only where that fits in three eighths of the engine's memory (a
  // 768 MB phone gets each but RD29's), and none under 512 MB, which goes
  // without (main_js.go). Phones never make one; a computer makes any not
  // given where it fits (about six times the map, at its peak).
  const isWordMap = (p: string) => /^lexica\/[^/]+\.wmp\.zst$/.test(p);
  const wordMapRead = 7;
  const wordMapRoom = memoryMB < 512 ? 0 : (memoryMB * 1048576 * 3) / 8;

  progress("Reading the data's list");
  const manifestResp = await fetch(dataUrl + "/manifest.json");
  if (!manifestResp.ok) throw new Error(`no data at ${dataUrl} (manifest.json: ${manifestResp.status})`);
  const manifest = (await manifestResp.json()) as { files: Record<string, number> };

  // The lexica made in this browser (their word graphs and notes), kept
  // in IndexedDB: Go reads them in its data folder, the engine as its own
  // (its word graphs, given when it starts and as they change).
  const kept = await lexica.all().catch((e: unknown) => {
    console.warn("the lexica made here can't be read", e);
    return [];
  });
  const engineLocal = new Map<string, Uint8Array>();
  // Files for the engine to read once (a word list a lexicon is made
  // from), until it starts.
  const staged: { path: string; bytes: Uint8Array | null }[] = [];
  const toEngine = (files: { path: string; bytes: Uint8Array | null }[]) => {
    if (engine) engine.putFiles(files);
    else staged.push(...files);
  };
  const keep = (path: string, data: Uint8Array | null) => {
    (data ? lexica.put(path, data) : lexica.delete(path)).catch((e: unknown) => console.warn("a lexicon's file can't be kept", path, e));
    if (!path.endsWith(".kwg")) return;
    if (data) engineLocal.set(path, data);
    else engineLocal.delete(path);
    toEngine([{ path, bytes: data }]);
  };
  const { fs, putUpload, putLocal } = makeGoFs({
    dataUrl,
    lexicaUrl,
    manifest: manifest.files,
    onDownload: download,
    onFetch: (p, n) => (webEngineInfo.files[p] = n),
    onLocal: keep,
  });
  for (const f of kept) {
    putLocal(f.path, f.bytes);
    if (f.path.endsWith(".kwg")) engineLocal.set(f.path, f.bytes);
  }
  const g = globalThis as unknown as Record<string, unknown>;
  g.fs = fs;
  g.process = {
    getuid: () => -1,
    getgid: () => -1,
    geteuid: () => -1,
    getegid: () => -1,
    getgroups() {
      throw Object.assign(new Error("not implemented"), { code: "ENOSYS" });
    },
    pid: -1,
    ppid: -1,
    umask: () => 0o22,
    cwd: () => "/",
    chdir() {
      throw Object.assign(new Error("not implemented"), { code: "ENOSYS" });
    },
  };

  // The engine, started at the first line Go sends it (Go starts it at the
  // first search or move list): opening the board and browsing games
  // fetch and compile none of it. Its lines go to Go.
  let engine: {
    send(l: string): void;
    putFiles(files: { path: string; bytes: Uint8Array | null }[]): void;
    terminate(): void;
    threads: number;
    memoryMB: number;
  } | null = null;
  let starting: Promise<void> | null = null;
  // Which start is the current one: an engine that finishes starting after
  // the app has asked for another is stopped.
  let generation = 0;
  const queued: string[] = [];
  // Set when the engine crashed, until the app starts another: what the app
  // sends the dead one (its quit) goes nowhere.
  let crashed = false;
  const crash = (m: string) => {
    console.error("engine trap", m);
    if (crashed) return;
    crashed = true;
    engine?.terminate();
    engine = null;
    queued.length = 0;
    window.macondoBridge?.engineEnd();
  };
  const start = () => {
    const mine = ++generation;
    const s: Promise<void> = startEngine({
      wasmUrl: wasmUrl + "macondo-zig.wasm",
      workerUrl: new URL("../../../../zigcore/web/engine-worker.js", import.meta.url),
      dataUrl,
      lexicaUrl,
      // The data's list: a file not on it isn't asked for.
      dataFiles: Object.entries(manifest.files)
        .filter(([p, n]) => !isWordMap(p) || n * wordMapRead <= wordMapRoom)
        .map(([p]) => p),
      threads,
      memoryMB,
      onLine: (l: string) => window.macondoBridge?.engineLine(l),
      // A lexicon's word graph the engine made: kept, before the engine's
      // next line (its lexiconok) reaches Go.
      onSaved: (path: string, bytes: Uint8Array) => {
        putLocal(path, bytes);
        engineLocal.set(path, bytes);
        lexica.put(path, bytes).catch((e: unknown) => console.warn("the lexicon can't be kept in this browser", e));
        // Asked now, a lexicon made on purpose: the browser keeps what the
        // board stores when it runs short of room.
        navigator.storage?.persist?.().catch(() => {});
      },
      onTrap: crash,
    }).then((e: typeof engine) => {
      if (mine !== generation) {
        e!.terminate();
        return;
      }
      engine = e;
      webEngineInfo.threads = e!.threads;
      webEngineInfo.memoryMB = e!.memoryMB;
      webEngineInfo.mobile = limits.mobile;
      // The memory the browser gave, which can be less than asked for.
      (window.macondoHost as { limits: { memoryMB: number } }).limits.memoryMB = e!.memoryMB;
      // Its files first: the lexica made here, then what was staged.
      e!.putFiles([...[...engineLocal].map(([path, bytes]) => ({ path, bytes })), ...staged.splice(0)]);
      for (const l of queued.splice(0)) e!.send(l);
    });
    // An engine that can't start ends as one that crashed: the search
    // waiting on it fails, and the next starts another.
    s.catch((err: unknown) => {
      if (mine !== generation) return;
      starting = null;
      crash(err instanceof Error ? err.message : String(err));
    });
    starting = s;
    return s;
  };
  webEngineInfo.threads = threads;
  webEngineInfo.memoryMB = memoryMB;
  webEngineInfo.mobile = limits.mobile;

  let initialGame = cfg.game || "";
  if (cfg.gcgUrl) {
    progress("Fetching the game");
    const r = await fetch(cfg.gcgUrl, { credentials: "same-origin" });
    if (!r.ok) throw new Error(`couldn't fetch the game (${r.status})`);
    const name = (cfg.gcgName || "game") + ".gcg";
    initialGame = putUpload(name, new Uint8Array(await r.arrayBuffer()));
  }

  // A computer's tables: a quarter of the engine's memory (512 MB of the
  // default 2 GB, 1 GB of 4), as the desktop's are of a machine's. That
  // leaves room to make a word map (NWL23's takes about 720 MB at its
  // peak). A phone's stay small.
  let computerTableMB = 256;
  while (computerTableMB * 2 <= Math.min(memoryMB / 4, 1024)) computerTableMB *= 2;
  window.macondoHost = {
    limits: {
      threads,
      defaultThreads: limits.threads,
      memoryMB: webEngineInfo.memoryMB,
      tableMB: limits.mobile ? 32 : computerTableMB,
      simTableMB: limits.mobile ? 64 : computerTableMB,
      mobile: limits.mobile,
    },
    lexicon: cfg.lexicon || "",
    // On Woogles: its board's style is the default look.
    woogles: String(cfg.woogles) === "true",
    // Woogles' API: the site serving the board, unless told otherwise.
    wooglesApi: cfg.wooglesApi || location.origin + "/api/",
    initialGame,
    sendEngine(line: string) {
      if (crashed) return;
      if (engine) engine.send(line);
      else {
        queued.push(line);
        if (!starting) start();
      }
    },
    restartEngine() {
      if (engine) engine.terminate();
      engine = null;
      starting = null;
      generation++;
      crashed = false;
    },
    emit(name: string, json: string) {
      window._wails?.dispatchWailsEvent?.({ name, data: JSON.parse(json) });
    },
    pickFiles(_title: string, accept: string, multiple: boolean, done: (paths: string[]) => void) {
      const input = document.createElement("input");
      input.type = "file";
      input.accept = accept;
      input.multiple = multiple;
      input.onchange = async () => {
        const paths: string[] = [];
        for (const f of Array.from(input.files ?? [])) {
          paths.push(putUpload(f.name, new Uint8Array(await f.arrayBuffer())));
        }
        done(paths);
      };
      input.oncancel = () => done([]);
      input.click();
    },
    // A file of the page's (a word list) for the engine to read next.
    engineFile(path: string, bytes: Uint8Array) {
      toEngine([{ path, bytes }]);
    },
    clipboard(text: string) {
      navigator.clipboard?.writeText(text).catch(() => {});
    },
    ...recordsHost(),
  };

  progress("Starting the app");
  const goReady = new Promise<void>((resolve) => {
    (window.macondoHost as Record<string, unknown>).onBridgeReady = resolve;
  });
  await loadScript(new URL("./wasm_exec.js", wasmUrl).href);
  const go = new window.Go();
  const resp = fetch(wasmUrl + "gui.wasm");
  const { instance } = WebAssembly.instantiateStreaming
    ? await WebAssembly.instantiateStreaming(resp, go.importObject)
    : await WebAssembly.instantiate(await (await resp).arrayBuffer(), go.importObject);
  go.run(instance).then(() => console.error("the app's Go side exited"));
  await goReady;

  // The frontend's calls, as Wails' runtime makes them, to Go.
  setTransport({
    async call(objectID: number, method: number, _windowName: string, args: Record<string, unknown> | null) {
      switch (objectID) {
        case objectNames.Call: {
          if (method !== 0 || !args) return null; // a cancel: calls aren't cancelled here
          const res = await window.macondoBridge.call(args.methodID as number, JSON.stringify(args.args ?? []));
          return JSON.parse(res);
        }
        case objectNames.Browser:
          if (args && typeof args.url === "string") window.open(args.url, "_blank", "noopener");
          return null;
        case objectNames.Clipboard:
          if (args && typeof args.text === "string") await navigator.clipboard?.writeText(args.text);
          return args && "text" in args ? null : await navigator.clipboard?.readText();
        case objectNames.Window:
          // Fullscreen and back: the page's.
          if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
          else document.exitFullscreen?.().catch(() => {});
          return null;
        default:
          return null;
      }
    },
  });
  return { put: putUpload };
}
