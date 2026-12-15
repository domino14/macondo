// The engine's memory in a browser: the most it may take, set aside when
// the page loads (web/boot.ts). A page can't see the machine's memory, so
// a computer's default is 2 GB; the player may give it more, up to the
// 4 GB a WebAssembly memory can have, kept in this browser. Its threads
// too are set when the page loads (a Web Worker each), by default from
// the cores the browser reports, which some browsers understate.

const KEY = "macondo-engine-memory";
const THREADS_KEY = "macondo-engine-threads";

/** The most threads a player may give the engine in a browser. */
export const maxEngineThreads = 16;

/** The memory chosen, in MB; 0 for the device's default. */
export function savedEngineMemory(): number {
  try {
    return Number(localStorage.getItem(KEY)) || 0;
  } catch {
    return 0;
  }
}

export function saveEngineMemory(mb: number) {
  try {
    if (mb > 0) localStorage.setItem(KEY, String(mb));
    else localStorage.removeItem(KEY);
  } catch {
    // No storage: the default stays.
  }
}

/** The threads chosen; 0 for the device's default. */
export function savedEngineThreads(): number {
  try {
    return Math.min(Number(localStorage.getItem(THREADS_KEY)) || 0, maxEngineThreads);
  } catch {
    return 0;
  }
}

export function saveEngineThreads(n: number) {
  try {
    if (n > 0) localStorage.setItem(THREADS_KEY, String(n));
    else localStorage.removeItem(THREADS_KEY);
  } catch {
    // No storage: the default stays.
  }
}

type Running = { threads: number; defaultThreads: number; memoryMB: number; mobile: boolean };

/** The engine running now: its threads (and the device's default), its
 * memory (MB) and whether it's a phone's. */
export function runningEngine(): Running | null {
  const limits = (window as unknown as { macondoHost?: { limits?: Running } }).macondoHost?.limits;
  return limits ?? null;
}
