// The engine's memory in a browser: the most it may take, set aside when
// the page loads (web/boot.ts). A page can't see the machine's memory, so
// a computer's default is 2 GB; the player may give it more, up to the
// 4 GB a WebAssembly memory can have, kept in this browser.

const KEY = "macondo-engine-memory";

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

/** The engine running now: its memory (MB) and whether it's a phone's. */
export function runningEngine(): { memoryMB: number; mobile: boolean } | null {
  const limits = (window as unknown as { macondoHost?: { limits?: { memoryMB: number; mobile: boolean } } }).macondoHost?.limits;
  return limits ?? null;
}
