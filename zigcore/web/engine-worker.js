// A worker of the browser engine (macondo-zig.wasm, wasm32-wasi with
// threads). One script for both roles, told by its first message:
//
// - "engine": instantiates the module, starts the engine and handles the
//   SIU lines the page posts, one by one;
// - "thread": a worker of the pool. It instantiates the module on the same
//   memory and waits on its slot of the control array; a `thread-spawn`
//   (from any worker) hands it a thread to run (wasi_thread_start), after
//   which it waits again.
//
// The workers are made by the page, up front: a thread asked for while the
// asking worker is blocked must start without that worker's event loop.
//
// Output (siu_write) goes to the page from whichever worker writes it,
// numbered from a shared counter so the page puts the pieces back in order.
//
// Data files are read synchronously (siu asks while a command runs): with a
// synchronous XMLHttpRequest, which workers may make, under the page's data
// URL. Where the page gives the data's list (its manifest), a file not on
// it is missing without asking: the engine looks for files that may not be
// there (a word map, a lexicon's own pre-endgame table) before others, and
// each request holds up the search for a round trip, more on a phone.

/* global self */

const CONTROL_SEQ = 0; // next output sequence number
const CONTROL_NEXT_TID = 1; // next thread id
const CONTROL_SLOTS = 4; // first slot: [state, tid, arg] per pool worker
// Slot states.
const IDLE = 0;
const START = 1;
const RUNNING = 2;

let memory;
let control; // Int32Array over the shared control buffer
let instance;
let dataUrl;
// Where the word graphs and leaves are, if not under dataUrl (Woogles
// serves them at /wasm/<year>/, for its other tools too).
let lexicaUrl;
// The data's files (paths under the data folder), if the page gave them;
// null: ask the server for any.
let dataFiles = null;
let poolSize;
const pendingFiles = new Map(); // path -> Uint8Array (between size and read)
// Files the page gave (lexica made in this browser, a word list to make
// one from) and the word graphs the engine made, by their paths under the
// data folder (relOf): read before anything is asked of the server.
const localFiles = new Map();
const decoder = new TextDecoder();

function u8() {
  return new Uint8Array(memory.buffer);
}

function view() {
  return new DataView(memory.buffer);
}

function str(ptr, len) {
  // TextDecoder refuses views of shared memory: copy first.
  return decoder.decode(u8().slice(ptr, ptr + len));
}

function post(msg) {
  self.postMessage(msg);
}

// The engine's output, numbered.
function siuWrite(ptr, len) {
  const seq = Atomics.add(control, CONTROL_SEQ, 1);
  post({ type: "out", seq, text: str(ptr, len) });
}

// A data path as the engine names it (DataPath/rel) -> its path under the
// data folder.
function relOf(path) {
  let rel = path;
  for (const prefix of ["./data/", "data/", "/data/"]) {
    if (rel.startsWith(prefix)) {
      rel = rel.slice(prefix.length);
      break;
    }
  }
  return rel.replace(/^\/+/, "");
}

// A path under the data folder -> its URL: a word graph, a leave file or a
// word map (lexica/<name>.wmp.zst) under lexicaUrl if there is one, as
// Woogles serves them side by side; anything else under dataUrl.
function urlOf(rel) {
  if (lexicaUrl) {
    const name = rel.startsWith("lexica/gaddag/") ? rel.slice("lexica/gaddag/".length) : /^lexica\/[^/]+\.wmp\.zst$/.test(rel) ? rel.slice("lexica/".length) : null;
    if (name) return lexicaUrl.replace(/\/$/, "") + "/" + name;
  }
  return dataUrl.replace(/\/$/, "") + "/" + rel;
}

function fetchSync(path) {
  const rel = relOf(path);
  const local = localFiles.get(rel);
  if (local) return local;
  if (dataFiles && !dataFiles.has(rel)) return null;
  const url = urlOf(rel);
  const xhr = new XMLHttpRequest();
  xhr.open("GET", url, false);
  xhr.responseType = "arraybuffer";
  try {
    xhr.send();
  } catch (e) {
    return null;
  }
  if (xhr.status !== 200 || !xhr.response) return null;
  // A dev server answers a missing file with its index page.
  const type = xhr.getResponseHeader("Content-Type") || "";
  if (type.includes("text/html")) return null;
  post({ type: "file", path, bytes: xhr.response.byteLength });
  return new Uint8Array(xhr.response);
}

function dataSize(ptr, len) {
  const path = str(ptr, len);
  let bytes = pendingFiles.get(path);
  if (!bytes) {
    bytes = fetchSync(path);
    if (!bytes) return -1n;
    pendingFiles.set(path, bytes);
  }
  return BigInt(bytes.length);
}

function dataRead(ptr, len, dst, dstLen) {
  const path = str(ptr, len);
  let bytes = pendingFiles.get(path);
  pendingFiles.delete(path);
  if (!bytes) bytes = fetchSync(path);
  if (!bytes || bytes.length !== dstLen) return -1;
  u8().set(bytes, dst);
  return 0;
}

// A file the engine made: only a lexicon's word graph is kept (the page
// stores it), as the engine reads it next; others are refused.
function dataSave(pathPtr, pathLen, ptr, len) {
  const rel = relOf(str(pathPtr, pathLen));
  if (!/^lexica\/gaddag\/[^/]+\.kwg$/.test(rel)) return -1;
  // A copy: shared memory can't be posted, and the engine reuses it.
  const bytes = u8().slice(ptr, ptr + len);
  localFiles.set(rel, bytes);
  post({ type: "saved", path: rel, bytes });
  return 0;
}

// A file the engine removes (a word map of an earlier graph): this
// browser keeps no word maps, so there's only the local copy, if any.
function dataRemove(pathPtr, pathLen) {
  localFiles.delete(relOf(str(pathPtr, pathLen)));
  return 0;
}

// thread-spawn: hand the thread to an idle pool worker. -1 if none is.
function threadSpawn(arg) {
  for (let i = 0; i < poolSize; i++) {
    const s = CONTROL_SLOTS + 3 * i;
    if (Atomics.compareExchange(control, s, IDLE, START) === IDLE) {
      const tid = Atomics.add(control, CONTROL_NEXT_TID, 1);
      Atomics.store(control, s + 1, tid);
      Atomics.store(control, s + 2, arg);
      Atomics.notify(control, s);
      return tid;
    }
  }
  return -1;
}

// The few WASI calls the standard library makes.
const ERRNO_SUCCESS = 0;
const ERRNO_BADF = 8;
const ERRNO_NOSYS = 52;

function wasiImports() {
  const nosys = () => ERRNO_NOSYS;
  const sleeper = new Int32Array(new SharedArrayBuffer(4));
  return {
    random_get(buf, len) {
      // getRandomValues refuses shared memory: fill a copy.
      const tmp = new Uint8Array(len);
      for (let off = 0; off < len; off += 65536) {
        crypto.getRandomValues(tmp.subarray(off, Math.min(len, off + 65536)));
      }
      u8().set(tmp, buf);
      return ERRNO_SUCCESS;
    },
    clock_time_get(id, _precision, out) {
      let ns;
      if (id === 0) {
        ns = BigInt(Date.now()) * 1000000n;
      } else {
        ns = BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6));
      }
      view().setBigUint64(out, ns, true);
      return ERRNO_SUCCESS;
    },
    clock_res_get(_id, out) {
      view().setBigUint64(out, 1000n, true);
      return ERRNO_SUCCESS;
    },
    // Sleeps: the first subscription's timeout.
    poll_oneoff(inPtr, outPtr, nsubs, neventsPtr) {
      const dv = view();
      let timeoutNs = 0n;
      for (let i = 0; i < nsubs; i++) {
        const sub = inPtr + 48 * i;
        if (dv.getUint8(sub + 8) === 0) {
          timeoutNs = dv.getBigUint64(sub + 24, true);
          break;
        }
      }
      const ms = Number(timeoutNs / 1000000n);
      if (ms > 0) Atomics.wait(sleeper, 0, 0, ms);
      if (nsubs > 0) {
        const ev = outPtr;
        dv.setBigUint64(ev, dv.getBigUint64(inPtr, true), true);
        dv.setUint16(ev + 8, 0, true);
        dv.setUint8(ev + 10, 0);
      }
      dv.setUint32(neventsPtr, nsubs > 0 ? 1 : 0, true);
      return ERRNO_SUCCESS;
    },
    environ_sizes_get(countPtr, sizePtr) {
      view().setUint32(countPtr, 0, true);
      view().setUint32(sizePtr, 0, true);
      return ERRNO_SUCCESS;
    },
    environ_get() {
      return ERRNO_SUCCESS;
    },
    // stdout and stderr (the standard library's logs) to the console.
    fd_write(fd, iovs, iovsLen, nwritten) {
      const dv = view();
      let n = 0;
      let text = "";
      for (let i = 0; i < iovsLen; i++) {
        const p = dv.getUint32(iovs + 8 * i, true);
        const l = dv.getUint32(iovs + 8 * i + 4, true);
        text += str(p, l);
        n += l;
      }
      if (fd === 1 || fd === 2) post({ type: "log", text });
      else return ERRNO_BADF;
      dv.setUint32(nwritten, n, true);
      return ERRNO_SUCCESS;
    },
    fd_read: () => ERRNO_BADF,
    fd_pread: () => ERRNO_BADF,
    fd_pwrite: () => ERRNO_BADF,
    fd_close: () => ERRNO_BADF,
    fd_seek: () => ERRNO_BADF,
    fd_sync: () => ERRNO_BADF,
    fd_fdstat_get: () => ERRNO_BADF,
    fd_filestat_get: () => ERRNO_BADF,
    fd_filestat_set_times: () => ERRNO_BADF,
    fd_filestat_set_size: () => ERRNO_BADF,
    fd_readdir: () => ERRNO_BADF,
    path_open: nosys,
    path_filestat_get: nosys,
    path_create_directory: nosys,
    path_remove_directory: nosys,
    path_unlink_file: nosys,
    path_rename: nosys,
    path_link: nosys,
    path_symlink: nosys,
    path_readlink: nosys,
  };
}

async function instantiate(module) {
  const imports = {
    env: {
      memory,
      siu_write: siuWrite,
      data_size: dataSize,
      data_read: dataRead,
      data_save: dataSave,
      data_remove: dataRemove,
    },
    wasi: { "thread-spawn": threadSpawn },
    wasi_snapshot_preview1: wasiImports(),
  };
  instance = await WebAssembly.instantiate(module, imports);
}

function runPool(index) {
  const s = CONTROL_SLOTS + 3 * index;
  for (;;) {
    Atomics.wait(control, s, IDLE);
    if (Atomics.load(control, s) !== START) continue;
    Atomics.store(control, s, RUNNING);
    const tid = Atomics.load(control, s + 1);
    const arg = Atomics.load(control, s + 2);
    try {
      instance.exports.wasi_thread_start(tid, arg);
    } catch (e) {
      post({ type: "trap", where: "thread " + tid, message: String(e && e.stack || e) });
      return;
    }
    Atomics.store(control, s, IDLE);
  }
}

const enc = new TextEncoder();
let engineQueue = [];

function command(line) {
  const ex = instance.exports;
  const bytes = enc.encode(line);
  const cap = ex.siu_buffer_len();
  if (bytes.length > cap) {
    post({ type: "out", seq: Atomics.add(control, CONTROL_SEQ, 1), text: "info string error line-too-long\n" });
    return;
  }
  u8().set(bytes, ex.siu_buffer());
  let status;
  try {
    status = ex.siu_command(bytes.length);
  } catch (e) {
    post({ type: "trap", where: "engine", message: String(e && e.stack || e) });
    return;
  }
  if (status === 1) post({ type: "quit" });
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === "init") {
    memory = msg.memory;
    control = new Int32Array(msg.control);
    dataUrl = msg.dataUrl;
    lexicaUrl = msg.lexicaUrl;
    dataFiles = msg.dataFiles ? new Set(msg.dataFiles) : null;
    poolSize = msg.poolSize;
    await instantiate(msg.module);
    if (msg.role === "thread") {
      post({ type: "ready", role: "thread", index: msg.index });
      runPool(msg.index);
      return;
    }
    const rc = instance.exports.siu_start(msg.threads, msg.budgetMB);
    post({ type: "ready", role: "engine", rc });
    for (const l of engineQueue) command(l);
    engineQueue = [];
  } else if (msg.type === "line") {
    if (!instance) engineQueue.push(msg.line);
    else command(msg.line);
  } else if (msg.type === "files") {
    // Files to read as the data folder's (or a word list's): bytes null
    // drops one.
    for (const f of msg.files) {
      if (f.bytes) localFiles.set(relOf(f.path), f.bytes);
      else localFiles.delete(relOf(f.path));
    }
  } else if (msg.type === "memory") {
    post({ type: "memory", bytes: Number(instance.exports.siu_memory()) });
  }
};
