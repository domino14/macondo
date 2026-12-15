// The library's analyses in IndexedDB, for gameanalysis/store_js.go: one
// record per game, keyed by its name, each a JSON string (the analysis and
// the game kept with it). Go keeps them in memory too, and writes through.
// And the game open on the board (web/board.ts), one record of its own;
// and the lexica made in this browser from word lists (lexica): each file
// under the data folder, by its path ("lexica/gaddag/WOW24.kwg").

// Its own name: the page may run in another site's origin (Woogles').
const DB = "macondo-analysis-board";
const STORE = "analyses";
const BOARD = "board";
const LEXICA = "lexica";

let opened: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
  opened ??= new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") return reject(new Error("this browser has no IndexedDB"));
    // 2: the lexica.
    const req = indexedDB.open(DB, 2);
    req.onupgradeneeded = () => {
      for (const name of [STORE, BOARD, LEXICA]) {
        if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error("the library is open in an older version of this page"));
  });
  // A failed open is tried again next time.
  opened.catch(() => (opened = null));
  return opened;
}

function run<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>, store = STORE): Promise<T> {
  return open().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const tx = db.transaction(store, mode);
        const req = f(tx.objectStore(store));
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
  return {
    // Every record, as a JSON array.
    libraryLoad(done: Done) {
      run("readonly", (s) => s.getAll() as IDBRequest<string[]>).then(
        (rows) => done("", "[" + rows.join(",") + "]"),
        (e) => done(reason(e), ""),
      );
    },
    libraryPut(name: string, json: string, done: Done) {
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

// The open game's record: the app's snapshot of it (GameService.Snapshot)
// and the turn shown.
export type BoardRecord = { snapshot: string; turn: number; savedAt: number };

const BOARD_KEY = "current";

export const board = {
  get: () => run("readonly", (s) => s.get(BOARD_KEY) as IDBRequest<BoardRecord | undefined>, BOARD),
  put: (r: BoardRecord) => run("readwrite", (s) => s.put(r, BOARD_KEY), BOARD).then(() => {}),
};

// A lexicon's file, under the data folder.
export type LexiconFile = { path: string; bytes: Uint8Array };

export const lexica = {
  /** Every file kept. */
  all: (): Promise<LexiconFile[]> =>
    open().then(
      (db) =>
        new Promise<LexiconFile[]>((resolve, reject) => {
          const tx = db.transaction(LEXICA, "readonly");
          const out: LexiconFile[] = [];
          const req = tx.objectStore(LEXICA).openCursor();
          req.onsuccess = () => {
            const c = req.result;
            if (!c) return;
            out.push({ path: String(c.key), bytes: c.value as Uint8Array });
            c.continue();
          };
          tx.oncomplete = () => resolve(out);
          tx.onerror = tx.onabort = () => reject(tx.error ?? req.error);
        }),
    ),
  put: (path: string, bytes: Uint8Array) =>
    run("readwrite", (s) => s.put(bytes, path), LEXICA).then(
      () => {},
      (e) => Promise.reject(new Error(reason(e))),
    ),
  delete: (path: string) => run("readwrite", (s) => s.delete(path), LEXICA).then(() => {}),
};
