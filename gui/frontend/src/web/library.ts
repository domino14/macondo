// The library's analyses in IndexedDB, for gameanalysis/store_js.go: one
// record per game, keyed by its name, each a JSON string (the analysis and
// the game kept with it). Go keeps them in memory too, and writes through.

const DB = "macondo";
const STORE = "analyses";

let opened: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
  opened ??= new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") return reject(new Error("this browser has no IndexedDB"));
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error("the library is open in an older version of this page"));
  });
  // A failed open is tried again next time.
  opened.catch(() => (opened = null));
  return opened;
}

function run<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return open().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const tx = db.transaction(STORE, mode);
        const req = f(tx.objectStore(STORE));
        tx.oncomplete = () => resolve(req.result);
        tx.onerror = tx.onabort = () => reject(tx.error ?? req.error);
      }),
  );
}

function reason(e: unknown): string {
  const err = e as { name?: string; message?: string };
  if (err?.name === "QuotaExceededError") {
    return "The browser has no room left for the library: delete games from it, or free space on this device";
  }
  return err?.message ?? String(e);
}

// done(error, result): error is "" if all went well.
type Done = (error: string, result: string) => void;

export function libraryHost() {
  let asked = false;
  return {
    // Every record, as a JSON array.
    libraryLoad(done: Done) {
      run("readonly", (s) => s.getAll() as IDBRequest<string[]>).then(
        (rows) => done("", "[" + rows.join(",") + "]"),
        (e) => done(reason(e), ""),
      );
    },
    libraryPut(name: string, json: string, done: Done) {
      // Storage the browser may not clear when it is short of space.
      if (!asked) {
        asked = true;
        navigator.storage?.persist?.().catch(() => {});
      }
      run("readwrite", (s) => s.put(json, name)).then(
        () => done("", ""),
        (e) => done(reason(e), ""),
      );
    },
    libraryDelete(name: string, done: Done) {
      run("readwrite", (s) => s.delete(name)).then(
        () => done("", ""),
        (e) => done(reason(e), ""),
      );
    },
  };
}
