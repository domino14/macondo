// The browser engine, page side: starts macondo-zig.wasm in Web Workers on
// a shared memory and speaks SIU lines with it. Needs a cross-origin
// isolated page (COOP same-origin with COEP require-corp or credentialless)
// for SharedArrayBuffer.
//
//   const engine = await startEngine({ wasmUrl, workerUrl, dataUrl, onLine });
//   engine.send("siu");
//
// dataUrl is where Macondo's data/ folder is served: the engine reads
// lexica/gaddag/NWL23.kwg as dataUrl + "/lexica/gaddag/NWL23.kwg", or as
// lexicaUrl + "/NWL23.kwg" if lexicaUrl is given.

const CONTROL_SLOTS = 4;

/** What the device can give the engine: threads and memory (MB). */
export function deviceLimits() {
  const cores = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 2;
  const ua = (typeof navigator !== "undefined" && navigator.userAgent) || "";
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  // As lichess does: leave a core to the page; phones get few threads and a
  // small memory (budget phones die above a few hundred MB per tab).
  const threads = Math.max(1, Math.min(mobile ? 4 : 16, cores % 2 === 0 ? cores - 1 : cores));
  const deviceMem = (typeof navigator !== "undefined" && navigator.deviceMemory) || (mobile ? 4 : 8);
  let memoryMB = mobile ? 768 : 2048;
  if (deviceMem <= 2) memoryMB = 384;
  else if (deviceMem <= 4) memoryMB = Math.min(memoryMB, 768);
  return { threads, memoryMB, mobile };
}

/** Whether this page can run the threaded engine. */
export function canRunEngine() {
  return typeof SharedArrayBuffer !== "undefined" && typeof Atomics !== "undefined" && (typeof crossOriginIsolated === "undefined" || crossOriginIsolated);
}

// Reserves the memory up front, smaller after each refusal (browsers refuse a
// shared memory's maximum they can't reserve, iOS Safari above all).
function makeMemory(memoryMB) {
  const initial = 512; // pages: the module's static data and stacks
  let max = Math.max(initial, Math.floor((memoryMB * 1048576) / 65536));
  for (;;) {
    try {
      return { memory: new WebAssembly.Memory({ initial, maximum: max, shared: true }), maxMB: Math.floor((max * 65536) / 1048576) };
    } catch (e) {
      if (max <= initial * 2) throw e;
      max = Math.floor(max * 0.75);
    }
  }
}

/**
 * Starts the engine. Options: wasmUrl, workerUrl (engine-worker.js), dataUrl,
 * lexicaUrl, dataFiles (the paths under dataUrl there are: no other is asked
 * for; all are, without it), threads, memoryMB, onLine(line),
 * onFile(path, bytes), onSaved(path, bytes) (a word graph the engine made,
 * to keep), onTrap(message).
 * Returns { send(line), putFiles(files), memoryUsed(), terminate(), threads,
 * memoryMB }: putFiles([{ path, bytes }]) gives the engine files to read
 * before the server's (bytes null drops one), ahead of the lines sent after.
 */
export async function startEngine(opts) {
  if (!canRunEngine()) throw new Error("This page isn't cross-origin isolated: the engine needs SharedArrayBuffer");
  const limits = deviceLimits();
  const threads = opts.threads || limits.threads;
  const { memory, maxMB } = makeMemory(opts.memoryMB || limits.memoryMB);
  const module = await (WebAssembly.compileStreaming
    ? WebAssembly.compileStreaming(fetch(opts.wasmUrl))
    : WebAssembly.compile(await (await fetch(opts.wasmUrl)).arrayBuffer()));
  // The engine's threads: one per search thread and one for the search
  // running in the background (siu_start's concurrent limit), and a spare.
  const poolSize = threads + 2;
  const control = new SharedArrayBuffer(4 * (CONTROL_SLOTS + 3 * poolSize));
  const ctl = new Int32Array(control);
  ctl[1] = 1; // thread ids start at 1

  // Output, put back in order.
  let nextSeq = 0;
  const pending = new Map();
  let partial = "";
  const onOut = (seq, text) => {
    pending.set(seq, text);
    while (pending.has(nextSeq)) {
      partial += pending.get(nextSeq);
      pending.delete(nextSeq);
      nextSeq++;
    }
    let nl;
    while ((nl = partial.indexOf("\n")) >= 0) {
      const line = partial.slice(0, nl);
      partial = partial.slice(nl + 1);
      opts.onLine && opts.onLine(line);
    }
  };

  const workers = [];
  let memoryResolve = null;
  const onMessage = (ev) => {
    const m = ev.data;
    switch (m.type) {
      case "out":
        onOut(m.seq, m.text);
        break;
      case "log":
        console.debug("[macondo-zig]", m.text.trimEnd());
        break;
      case "file":
        opts.onFile && opts.onFile(m.path, m.bytes);
        break;
      case "saved":
        opts.onSaved && opts.onSaved(m.path, m.bytes);
        break;
      case "trap":
        console.error("[macondo-zig] trap in", m.where, m.message);
        opts.onTrap && opts.onTrap(m.message);
        break;
      case "memory":
        memoryResolve && memoryResolve(m.bytes);
        memoryResolve = null;
        break;
      case "quit":
        opts.onQuit && opts.onQuit();
        break;
    }
  };
  const base = { type: "init", module, memory, control, dataUrl: new URL(opts.dataUrl, location.href).href, lexicaUrl: opts.lexicaUrl ? new URL(opts.lexicaUrl, location.href).href : undefined, dataFiles: opts.dataFiles, poolSize };
  const ready = [];
  const spawn = (msg) => {
    const w = new Worker(opts.workerUrl, { type: "module", name: msg.role === "thread" ? `macondo-thread-${msg.index}` : "macondo-engine" });
    ready.push(
      new Promise((resolve, reject) => {
        const first = (ev) => {
          if (ev.data.type === "ready") {
            w.removeEventListener("message", first);
            resolve(ev.data);
          }
        };
        w.addEventListener("message", first);
        w.addEventListener("error", (e) => reject(new Error("engine worker: " + (e.message || "failed to load"))));
      }),
    );
    w.addEventListener("message", onMessage);
    w.postMessage(msg);
    workers.push(w);
    return w;
  };
  for (let i = 0; i < poolSize; i++) spawn({ ...base, role: "thread", index: i });
  const engineWorker = spawn({ ...base, role: "engine", threads, budgetMB: maxMB });
  const results = await Promise.all(ready);
  const eng = results.find((r) => r.role === "engine");
  if (eng.rc !== 0) throw new Error("the engine failed to start");

  return {
    threads,
    memoryMB: maxMB,
    send(line) {
      engineWorker.postMessage({ type: "line", line });
    },
    putFiles(files) {
      engineWorker.postMessage({ type: "files", files });
    },
    memoryUsed() {
      return new Promise((resolve) => {
        memoryResolve = resolve;
        engineWorker.postMessage({ type: "memory" });
      });
    },
    terminate() {
      for (const w of workers) w.terminate();
    },
  };
}
