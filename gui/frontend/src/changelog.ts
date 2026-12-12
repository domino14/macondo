// Reading the change log (docs/changelog.md, the website's too, which
// notes.ts builds into the app): a section for each release, "# v1.0.3 (December 2026)", newest
// first, and on top "# Unreleased" while changes wait for a release (never
// shown in the app). A release's section is written before it is tagged
// (the release-notes skill), and a release without one isn't published.

export type Release = {
  // The version (v1.0.3), the heading's title (v1.0.3 (December 2026)),
  // and its notes in markdown.
  version: string;
  title: string;
  notes: string;
};

const heading = /^# (v\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?)\b.*$/;

// parse reads a change log's releases, as it lists them.
export function parse(log: string): Release[] {
  const out: Release[] = [];
  let cur: Release | null = null;
  let lines: string[] = [];
  const close = () => {
    if (cur) out.push({ ...cur, notes: lines.join("\n").trim() });
    cur = null;
    lines = [];
  };
  for (const line of log.split("\n")) {
    if (line.startsWith("# ")) {
      close();
      const m = heading.exec(line);
      if (m) cur = { version: m[1], title: line.slice(2).trim(), notes: "" };
      continue;
    }
    if (cur) lines.push(line);
  }
  close();
  return out;
}

// version splits v1.2.3 or v1.2.3-rc.4 into its numbers and its preview
// part; null if it isn't a release's.
function version(v: string): { nums: number[]; pre: string } | null {
  const m = /^v(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.]+))?$/.exec(v.trim());
  if (!m) return null;
  return { nums: [Number(m[1]), Number(m[2]), Number(m[3])], pre: m[4] ?? "" };
}

// isRelease says whether v is a release's or a preview's version, not a
// development build's (v1.0.2-5-gabcdef0 has a commit, not a preview).
export function isRelease(v: string): boolean {
  return version(v) !== null;
}

// compare orders versions: negative if a is older than b. A preview is
// older than its release (v1.1.0-rc.2 before v1.1.0), previews in their
// numbers' order.
export function compare(a: string, b: string): number {
  const x = version(a);
  const y = version(b);
  if (!x || !y) return 0;
  for (let i = 0; i < 3; i++) if (x.nums[i] !== y.nums[i]) return x.nums[i] - y.nums[i];
  if (x.pre === y.pre) return 0;
  if (!x.pre) return 1;
  if (!y.pre) return -1;
  const xs = x.pre.split(".");
  const ys = y.pre.split(".");
  for (let i = 0; i < Math.max(xs.length, ys.length); i++) {
    if (xs[i] === undefined) return -1;
    if (ys[i] === undefined) return 1;
    const xn = Number(xs[i]);
    const yn = Number(ys[i]);
    const c = !isNaN(xn) && !isNaN(yn) ? xn - yn : xs[i].localeCompare(ys[i]);
    if (c) return c;
  }
  return 0;
}

// since is what changed after the release seen, up to the one running,
// newest first: the releases between them in the log. With none seen,
// only the running release's.
export function since(seen: string, running: string, log: Release[]): Release[] {
  if (!isRelease(running)) return [];
  if (!seen || !isRelease(seen)) return log.filter((r) => r.version === running);
  return log.filter((r) => compare(r.version, seen) > 0 && compare(r.version, running) <= 0);
}
