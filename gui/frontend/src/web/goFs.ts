// The file system Go's os package sees in the browser (wasm_exec.js calls
// globalThis.fs as Node's, callback style). Three parts:
//
// - /data: Macondo's data folder, read over HTTP. A manifest lists its
//   files and sizes (directories and stats without fetching); a file is
//   fetched when it is first opened and kept.
// - /config: settings, kept in localStorage.
// - /data/lexica/gaddag: also the lexica made in this browser, kept by the
//   page (onLocal: IndexedDB), and given back at boot (putLocal).
// - /downloads: a file closed here is handed to the user as a download.
// - anything else (files the user picks, under /uploads): memory only.

type Node = {
  dir: boolean;
  data?: Uint8Array;
  size: number;
  mtime: number;
  // A /data file not fetched yet: its URL.
  remote?: string;
  children?: Set<string>;
};

type Cb = (err: Error | null, ...res: unknown[]) => void;

const constants = {
  O_RDONLY: 0,
  O_WRONLY: 1,
  O_RDWR: 2,
  O_CREAT: 64,
  O_EXCL: 128,
  O_TRUNC: 512,
  O_APPEND: 1024,
  O_DIRECTORY: 65536,
};

const S_IFDIR = 0o040000;
const S_IFREG = 0o100000;
const CONFIG_KEY = "macondo-config-files";

function fsError(code: string, path?: string): Error {
  const e = new Error(`${code}${path ? ": " + path : ""}`) as Error & { code: string };
  e.code = code;
  return e;
}

function norm(p: string): string {
  const out: string[] = [];
  for (const part of p.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") out.pop();
    else out.push(part);
  }
  return "/" + out.join("/");
}

function parent(p: string): string {
  const i = p.lastIndexOf("/");
  return i <= 0 ? "/" : p.slice(0, i);
}

function base(p: string): string {
  return p.slice(p.lastIndexOf("/") + 1);
}

type OpenFile = { path: string; node: Node; flags: number; pos: number; dirty: boolean };

export type GoFsOptions = {
  dataUrl: string;
  // Where lexica/gaddag's files are, if not under dataUrl.
  lexicaUrl?: string;
  // Path -> size, relative to the data folder.
  manifest: Record<string, number>;
  onDownload: (name: string, data: Uint8Array) => void;
  onFetch?: (path: string, bytes: number) => void;
  // A file written (data) or removed (null) under /data/lexica/gaddag/, by
  // its path under the data folder, to keep.
  onLocal?: (path: string, data: Uint8Array | null) => void;
};

const localDir = "/data/lexica/gaddag/";

export function makeGoFs(opts: GoFsOptions) {
  const nodes = new Map<string, Node>();
  const now = Date.now();
  const ensureDir = (p: string) => {
    p = norm(p);
    if (nodes.has(p)) return nodes.get(p)!;
    const n: Node = { dir: true, size: 0, mtime: now, children: new Set() };
    nodes.set(p, n);
    if (p !== "/") ensureDir(parent(p)).children!.add(base(p));
    return n;
  };
  const addFile = (p: string, n: Node) => {
    p = norm(p);
    ensureDir(parent(p)).children!.add(base(p));
    nodes.set(p, n);
  };
  ensureDir("/");
  ensureDir("/data");
  ensureDir("/config");
  ensureDir("/downloads");
  ensureDir("/uploads");
  ensureDir("/tmp");
  const dataBase = opts.dataUrl.replace(/\/$/, "");
  const lexicaBase = opts.lexicaUrl?.replace(/\/$/, "");
  for (const [rel, size] of Object.entries(opts.manifest)) {
    // The lexica's files (word graphs, leaves, word maps) where the site
    // serves them, as the engine's workers find them (engine-worker.js).
    const lexicaName = rel.startsWith("lexica/gaddag/") ? rel.slice("lexica/gaddag/".length) : /^lexica\/[^/]+\.wmp\.zst$/.test(rel) ? rel.slice("lexica/".length) : null;
    const remote = lexicaBase && lexicaName ? lexicaBase + "/" + lexicaName : dataBase + "/" + rel;
    addFile("/data/" + rel, { dir: false, size, mtime: now, remote });
  }
  // Settings kept from earlier visits.
  try {
    const saved = JSON.parse(localStorage.getItem(CONFIG_KEY) || "{}") as Record<string, string>;
    for (const [p, b64] of Object.entries(saved)) {
      const data = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      ensureDir(parent(p));
      addFile(p, { dir: false, data, size: data.length, mtime: now });
    }
  } catch {
    // None, or unreadable: start afresh.
  }
  const persistConfig = () => {
    const out: Record<string, string> = {};
    for (const [p, n] of nodes) {
      if (!n.dir && p.startsWith("/config/") && n.data) {
        let s = "";
        for (const b of n.data) s += String.fromCharCode(b);
        out[p] = btoa(s);
      }
    }
    try {
      localStorage.setItem(CONFIG_KEY, JSON.stringify(out));
    } catch {
      // Storage full or refused: the settings last until the page closes.
    }
  };

  const fds = new Map<number, OpenFile>();
  let nextFd = 100;
  const decoder = new TextDecoder();
  let outBuf = "";

  const fetchNode = async (path: string, n: Node) => {
    if (n.data || !n.remote) return;
    const resp = await fetch(n.remote);
    if (!resp.ok) throw fsError("ENOENT", path);
    n.data = new Uint8Array(await resp.arrayBuffer());
    n.size = n.data.length;
    n.remote = undefined;
    opts.onFetch?.(path, n.size);
  };

  const stat = (n: Node) => ({
    dev: 1,
    ino: 1,
    mode: (n.dir ? S_IFDIR | 0o755 : S_IFREG | 0o644) >>> 0,
    nlink: 1,
    uid: 0,
    gid: 0,
    rdev: 0,
    size: n.size,
    blksize: 4096,
    blocks: Math.ceil(n.size / 512),
    atimeMs: n.mtime,
    mtimeMs: n.mtime,
    ctimeMs: n.mtime,
    isDirectory: () => n.dir,
  });

  const flush = (f: OpenFile) => {
    if (!f.dirty) return;
    f.dirty = false;
    if (f.path.startsWith("/config/")) persistConfig();
  };

  const fs = {
    constants,
    writeSync(fd: number, buf: Uint8Array) {
      if (fd === 1 || fd === 2) {
        outBuf += decoder.decode(buf);
        const nl = outBuf.lastIndexOf("\n");
        if (nl !== -1) {
          console.log(outBuf.substring(0, nl));
          outBuf = outBuf.substring(nl + 1);
        }
        return buf.length;
      }
      throw fsError("EBADF");
    },
    write(fd: number, buf: Uint8Array, offset: number, length: number, position: number | null, cb: Cb) {
      if (fd === 1 || fd === 2) {
        cb(null, fs.writeSync(fd, buf.subarray(offset, offset + length)));
        return;
      }
      const f = fds.get(fd);
      if (!f) return cb(fsError("EBADF"));
      const n = f.node;
      const at = position ?? (f.flags & constants.O_APPEND ? n.size : f.pos);
      const end = at + length;
      const old = n.data ?? new Uint8Array(0);
      if (end > old.length) {
        const grown = new Uint8Array(Math.max(end, old.length * 2));
        grown.set(old.subarray(0, n.size));
        n.data = grown;
      }
      n.data!.set(buf.subarray(offset, offset + length), at);
      n.size = Math.max(n.size, end);
      n.mtime = Date.now();
      if (position === null) f.pos = end;
      f.dirty = true;
      cb(null, length);
    },
    read(fd: number, buf: Uint8Array, offset: number, length: number, position: number | null, cb: Cb) {
      const f = fds.get(fd);
      if (!f) return cb(fsError("EBADF"));
      const at = position ?? f.pos;
      const data = f.node.data ?? new Uint8Array(0);
      const n = Math.max(0, Math.min(length, f.node.size - at));
      if (n > 0) buf.set(data.subarray(at, at + n), offset);
      if (position === null) f.pos += n;
      cb(null, n);
    },
    open(path: string, flags: number, _mode: number, cb: Cb) {
      path = norm(path);
      let n = nodes.get(path);
      if (n && flags & constants.O_CREAT && flags & constants.O_EXCL) return cb(fsError("EEXIST", path));
      if (!n) {
        if (!(flags & constants.O_CREAT)) return cb(fsError("ENOENT", path));
        const dir = nodes.get(parent(path));
        if (!dir || !dir.dir) return cb(fsError("ENOENT", path));
        n = { dir: false, data: new Uint8Array(0), size: 0, mtime: Date.now() };
        addFile(path, n);
      }
      const node = n;
      const done = () => {
        if (!node.dir && flags & constants.O_TRUNC) {
          node.data = new Uint8Array(0);
          node.size = 0;
        }
        const fd = nextFd++;
        fds.set(fd, { path, node, flags, pos: 0, dirty: !!(flags & (constants.O_TRUNC | constants.O_CREAT)) });
        cb(null, fd);
      };
      if (node.remote) fetchNode(path, node).then(done, (e) => cb(e));
      else done();
    },
    close(fd: number, cb: Cb) {
      const f = fds.get(fd);
      if (!f) return cb(fsError("EBADF"));
      fds.delete(fd);
      // A temporary file (written, then renamed: Save as GCG) is handed
      // over as it's renamed, under its own name.
      if (f.dirty && f.path.startsWith("/downloads/") && !f.path.endsWith(".tmp") && f.node.data) {
        opts.onDownload(base(f.path), f.node.data.slice(0, f.node.size));
      }
      if (f.dirty && f.path.startsWith(localDir) && f.node.data) {
        opts.onLocal?.(f.path.slice("/data/".length), f.node.data.slice(0, f.node.size));
      }
      flush(f);
      cb(null);
    },
    fstat(fd: number, cb: Cb) {
      const f = fds.get(fd);
      if (!f) return cb(fsError("EBADF"));
      cb(null, stat(f.node));
    },
    stat(path: string, cb: Cb) {
      const n = nodes.get(norm(path));
      if (!n) return cb(fsError("ENOENT", path));
      cb(null, stat(n));
    },
    lstat(path: string, cb: Cb) {
      fs.stat(path, cb);
    },
    readdir(path: string, cb: Cb) {
      const n = nodes.get(norm(path));
      if (!n) return cb(fsError("ENOENT", path));
      if (!n.dir) return cb(fsError("ENOTDIR", path));
      cb(null, [...n.children!].sort());
    },
    mkdir(path: string, _perm: number, cb: Cb) {
      path = norm(path);
      if (nodes.has(path)) return cb(fsError("EEXIST", path));
      if (!nodes.get(parent(path))?.dir) return cb(fsError("ENOENT", path));
      ensureDir(path);
      cb(null);
    },
    rmdir(path: string, cb: Cb) {
      path = norm(path);
      const n = nodes.get(path);
      if (!n || !n.dir) return cb(fsError("ENOENT", path));
      if (n.children!.size > 0) return cb(fsError("ENOTEMPTY", path));
      nodes.delete(path);
      nodes.get(parent(path))?.children?.delete(base(path));
      cb(null);
    },
    unlink(path: string, cb: Cb) {
      path = norm(path);
      const n = nodes.get(path);
      if (!n || n.dir) return cb(fsError("ENOENT", path));
      nodes.delete(path);
      nodes.get(parent(path))?.children?.delete(base(path));
      if (path.startsWith("/config/")) persistConfig();
      if (path.startsWith(localDir)) opts.onLocal?.(path.slice("/data/".length), null);
      cb(null);
    },
    rename(from: string, to: string, cb: Cb) {
      from = norm(from);
      to = norm(to);
      const n = nodes.get(from);
      if (!n) return cb(fsError("ENOENT", from));
      if (!nodes.get(parent(to))?.dir) return cb(fsError("ENOENT", to));
      nodes.delete(from);
      nodes.get(parent(from))?.children?.delete(base(from));
      addFile(to, n);
      if (to.startsWith("/downloads/") && n.data) opts.onDownload(base(to), n.data.slice(0, n.size));
      if (from.startsWith("/config/") || to.startsWith("/config/")) persistConfig();
      cb(null);
    },
    fsync(_fd: number, cb: Cb) {
      cb(null);
    },
    ftruncate(fd: number, length: number, cb: Cb) {
      const f = fds.get(fd);
      if (!f) return cb(fsError("EBADF"));
      f.node.size = Math.min(f.node.size, length);
      f.dirty = true;
      cb(null);
    },
    truncate(path: string, length: number, cb: Cb) {
      const n = nodes.get(norm(path));
      if (!n) return cb(fsError("ENOENT", path));
      n.size = Math.min(n.size, length);
      cb(null);
    },
    chmod: (_p: string, _m: number, cb: Cb) => cb(null),
    fchmod: (_fd: number, _m: number, cb: Cb) => cb(null),
    chown: (_p: string, _u: number, _g: number, cb: Cb) => cb(null),
    fchown: (_fd: number, _u: number, _g: number, cb: Cb) => cb(null),
    lchown: (_p: string, _u: number, _g: number, cb: Cb) => cb(null),
    utimes: (_p: string, _a: number, _m: number, cb: Cb) => cb(null),
    readlink: (p: string, cb: Cb) => cb(fsError("EINVAL", p)),
    link: (_p: string, _l: string, cb: Cb) => cb(fsError("ENOSYS")),
    symlink: (_p: string, _l: string, cb: Cb) => cb(fsError("ENOSYS")),
  };

  /** Writes a file the user picked; returns its path. */
  const putUpload = (name: string, data: Uint8Array) => {
    const p = norm("/uploads/" + name.replace(/[/\\]/g, "_"));
    addFile(p, { dir: false, data, size: data.length, mtime: Date.now() });
    return p;
  };

  /** Puts a file under the data folder (a kept lexicon's), by its path
   * there; null removes it. Not given back to onLocal. */
  const putLocal = (rel: string, data: Uint8Array | null) => {
    const p = norm("/data/" + rel);
    if (data) addFile(p, { dir: false, data, size: data.length, mtime: Date.now() });
    else if (nodes.get(p)) {
      nodes.delete(p);
      nodes.get(parent(p))?.children?.delete(base(p));
    }
  };

  return { fs, putUpload, putLocal };
}
