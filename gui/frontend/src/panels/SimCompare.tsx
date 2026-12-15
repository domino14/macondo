import { Stack, Table, Text, Tooltip } from "@mantine/core";
import { IconArrowNarrowDown, IconArrowNarrowUp, IconEye } from "@tabler/icons-react";
import type { SimPlay, SimUpdate, TileChance } from "../../bindings/github.com/domino14/macondo/gui/models";

// A sim that read the opponent's leave and compared (SimSettings.compare)
// simmed the same plays first with their racks at random, the baseline:
// what the read changed, play by play, and why.

// The chance, for the table as a whole, of telling a change that is only
// noise: each play is tested, so the tests are corrected for their number
// (Holm's), or one play in a table of twenty would move by chance in about
// one sim in six.
const alpha = 0.01;
// Fewer rollouts than this, either way, and a play's change isn't told.
const fewRollouts = 100;

export type Change = {
  base: SimPlay;
  // The read's win % less the baseline's.
  d: number;
  // up or down: beyond both sims' noise, for the table as a whole; same:
  // within it; few: too few rollouts one way or the other to tell.
  kind: "up" | "down" | "same" | "few";
  // Places moved up (positive) or down in the ranking with the read.
  moved: number;
};

// erfc to within 1.2e-7 (Numerical Recipes' erfcc).
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return x >= 0 ? r : 2 - r;
}

// The two-sided p-value of a difference d with standard error se.
function pValue(d: number, se: number): number {
  if (se === 0) return d === 0 ? 1 : 0;
  return erfc(Math.abs(d) / se / Math.SQRT2);
}

// holm says which of the p-values are told apart from noise at alpha for
// all of them together: the smallest against alpha/m, the next against
// alpha/(m-1), and so on until one isn't.
export function holm(ps: number[], a = alpha): boolean[] {
  const order = ps.map((p, i) => ({ p, i })).sort((x, y) => x.p - y.p);
  const out = ps.map(() => false);
  for (let k = 0; k < order.length; k++) {
    if (order[k].p > a / (order.length - k)) break;
    out[order[k].i] = true;
  }
  return out;
}

// changes are each play's change with the read, by its engine notation;
// empty without a baseline.
export function changes(sim: SimUpdate): Map<string, Change> {
  const out = new Map<string, Change>();
  const b = sim.baseline;
  if (!b || sim.phase === "baseline") return out;
  const baseRank = new Map(b.plays.map((p, i) => [p.move.siu, i]));
  const byMove = new Map(b.plays.map((p) => [p.move.siu, p]));
  const tested: { siu: string; p: number }[] = [];
  sim.plays.forEach((p, i) => {
    const base = byMove.get(p.move.siu);
    if (!base) return;
    const d = p.win - base.win;
    const few = (!p.exact && p.iters < fewRollouts) || (!base.exact && base.iters < fewRollouts);
    if (!few) tested.push({ siu: p.move.siu, p: pValue(d, Math.hypot(p.exact ? 0 : p.winSE, base.exact ? 0 : base.winSE)) });
    out.set(p.move.siu, {
      base,
      d,
      kind: few ? "few" : "same",
      moved: (baseRank.get(p.move.siu) ?? i) - i,
    });
  });
  holm(tested.map((t) => t.p)).forEach((told, k) => {
    const c = out.get(tested[k].siu)!;
    if (told) c.kind = c.d > 0 ? "up" : "down";
  });
  return out;
}

// The baseline's win % of a play, in its own column.
export function BaseWinCell({ c }: { c?: Change }) {
  if (!c) return <Table.Td />;
  return (
    <Table.Td ta="right">
      {c.base.iters === 0 && !c.base.exact ? (
        <Text span c="dimmed">
          –
        </Text>
      ) : (
        <Text span c="dimmed" size="sm">
          {c.base.win.toFixed(1)}
        </Text>
      )}
    </Table.Td>
  );
}

// The change with the read: green up, red down, ≈ within the noise, and
// the places it moved.
export function DeltaCell({ c }: { c?: Change }) {
  if (!c) return <Table.Td />;
  const sign = c.d > 0 ? "+" : c.d < 0 ? "−" : "";
  const num = `${sign}${Math.abs(c.d).toFixed(1)}`;
  const moved =
    c.moved !== 0 ? (
      <Text span size="xs" c="dimmed" ml={4} style={{ whiteSpace: "nowrap" }}>
        {c.moved > 0 ? <IconArrowNarrowUp size={11} style={{ verticalAlign: -1 }} /> : <IconArrowNarrowDown size={11} style={{ verticalAlign: -1 }} />}
        {Math.abs(c.moved)}
      </Text>
    ) : null;
  let cell;
  if (c.kind === "few")
    cell = (
      <Tooltip label="Too few rollouts, with or without the read, to tell" openDelay={300}>
        <Text span size="xs" c="dimmed" style={{ cursor: "help" }}>
          few
        </Text>
      </Tooltip>
    );
  else if (c.kind === "same")
    cell = (
      <Tooltip label={`${num}: within the sims' noise (99%, over the whole table)`} openDelay={300}>
        <Text span c="dimmed" style={{ cursor: "help" }}>
          ≈
        </Text>
      </Tooltip>
    );
  else
    cell = (
      <Text span fw={600} c={c.kind === "up" ? "teal" : "red"}>
        {num}
      </Text>
    );
  return (
    <Table.Td ta="right" style={{ whiteSpace: "nowrap" }}>
      {cell}
      {moved}
    </Table.Td>
  );
}

const pts = (x: number) => Math.abs(x).toFixed(1);

// Why a play's chances moved: what the rollouts after it did differently
// with the read; "" if nothing stands out.
export function why(p: SimPlay, base: SimPlay): string {
  const out: string[] = [];
  const r0 = p.plies?.[0];
  const b0 = base.plies?.[0];
  if (r0 && b0) {
    const ds = r0.score - b0.score;
    if (Math.abs(ds) >= 1) out.push(`their reply scores ${pts(ds)} ${ds < 0 ? "less" : "more"}`);
    const db = r0.bingo - b0.bingo;
    if (Math.abs(db) >= 1) out.push(`they bingo ${pts(db)}% ${db < 0 ? "less" : "more"} often`);
  }
  const r1 = p.plies?.[1];
  const b1 = base.plies?.[1];
  if (r1 && b1) {
    const ds = r1.score - b1.score;
    if (Math.abs(ds) >= 2) out.push(`your next turn scores ${pts(ds)} ${ds < 0 ? "less" : "more"}`);
  }
  return out.join(", ");
}

// How the read changed the racks dealt them: the tiles it made likelier
// or less likely by the most, against random racks.
function tileShift(read: TileChance[], base: TileChance[]): string {
  const b = new Map(base.map((t) => [t.letter, t.chance]));
  const moved = read
    .map((t) => ({ l: t.letter, r: t.chance, b: b.get(t.letter) ?? 0 }))
    .filter((t) => Math.abs(t.r - t.b) >= 10)
    .sort((x, y) => Math.abs(y.r - y.b) - Math.abs(x.r - x.b))
    .slice(0, 4);
  if (moved.length === 0) return "";
  const f = (t: { l: string; r: number; b: number }) => `${t.l === "?" ? "a blank" : t.l} ${t.r.toFixed(0)}% (${t.b.toFixed(0)}% at random)`;
  const up = moved.filter((t) => t.r > t.b).map(f);
  const down = moved.filter((t) => t.r < t.b).map(f);
  const parts = [up.length ? `likelier ${up.join(", ")}` : "", down.length ? `less likely ${down.join(", ")}` : ""].filter(Boolean);
  return `The read deals them ${parts.join("; ")}.`;
}

// The comparison in words, over the table: whether the read changes the
// pick; how their rack changed; the plays it moved most, and why.
export function CompareNote({ sim }: { sim: SimUpdate }) {
  const b = sim.baseline;
  if (!b) return null;
  if (sim.phase === "baseline") {
    return (
      <Group0>
        <Text size="xs" c="dimmed">
          Simming the plays with their racks at random first; the sim with the read follows, to compare.
        </Text>
      </Group0>
    );
  }
  if (!sim.plays.length || !b.plays.length) return null;
  const ch = changes(sim);
  const pick = sim.plays[0];
  const basePick = b.plays[0];
  const prefix = sim.running ? "So far: " : "";
  const told = [...ch.values()].filter((c) => c.kind === "up" || c.kind === "down").length;
  const head =
    pick.move.siu !== basePick.move.siu
      ? `${prefix}the read changes the pick: ${basePick.move.move.trim()} without it, ${pick.move.move.trim()} with it.`
      : `${prefix}the same pick either way, ${pick.move.move.trim()}; the read moved ${told === 0 ? "no play" : told === 1 ? "one play" : `${told} plays`} by more than the noise.`;
  const tiles = !sim.running && sim.tiles?.length && b.tiles?.length ? tileShift(sim.tiles, b.tiles) : "";
  const movers = explained(sim, ch);
  return (
    <Group0>
      <Stack gap={2}>
        <Text size="xs" fw={600}>
          {head.charAt(0).toUpperCase() + head.slice(1)}
        </Text>
        {tiles && (
          <Text size="xs" c="dimmed">
            {tiles}
          </Text>
        )}
        {!sim.running &&
          movers.map(({ p, c }) => {
            const w = why(p, c.base);
            return (
              <Text key={p.move.siu} size="xs" c="dimmed">
                <Text span ff="monospace" fw={600} c={c.kind === "up" ? "teal" : c.kind === "down" ? "red" : "dimmed"}>
                  {p.move.move.trim()} {c.kind === "up" || c.kind === "down" ? `${c.d > 0 ? "+" : "−"}${Math.abs(c.d).toFixed(1)}` : "≈"}
                </Text>
                {w ? `: with the read, ${w}` : ""}
              </Text>
            );
          })}
      </Stack>
    </Group0>
  );
}

// The plays to explain, at most three: those the decision is between.
// The pick with the read and the pick without it, if they differ; then
// the plays in the top five either way (those the read lifts into it
// too) that it changed beyond the noise, the most first. A weak play
// that fell further isn't one anyone would play either way.
export function explained(sim: SimUpdate, ch: Map<string, Change>): { p: SimPlay; c: Change }[] {
  const top = 5;
  const b = sim.baseline;
  if (!b || !sim.plays.length || !b.plays.length) return [];
  const baseRank = new Map(b.plays.map((p, i) => [p.move.siu, i]));
  const out: { p: SimPlay; c: Change }[] = [];
  const add = (p: SimPlay | undefined) => {
    const c = p && ch.get(p.move.siu);
    if (p && c && !out.some((x) => x.p.move.siu === p.move.siu)) out.push({ p, c });
  };
  if (sim.plays[0].move.siu !== b.plays[0].move.siu) {
    add(sim.plays[0]);
    add(sim.plays.find((p) => p.move.siu === b.plays[0].move.siu));
  }
  sim.plays
    .map((p, i) => ({ p, c: ch.get(p.move.siu), i }))
    .filter((x) => !!x.c && (x.c.kind === "up" || x.c.kind === "down") && (x.i < top || (baseRank.get(x.p.move.siu) ?? top) < top))
    .sort((x, y) => Math.abs(y.c!.d) - Math.abs(x.c!.d))
    .forEach((x) => add(x.p));
  return out.slice(0, 3);
}

function Group0({ children }: { children: React.ReactNode }) {
  return (
    <div
      style={{
        display: "flex",
        gap: 6,
        padding: "0 8px",
        alignItems: "flex-start",
      }}
    >
      <IconEye size={13} style={{ flexShrink: 0, marginTop: 2 }} color="var(--mantine-color-dimmed)" />
      {children}
    </div>
  );
}

// The sim to show while the baseline runs: its plays and progress, as a
// sim of its own.
export function baselineView(sim: SimUpdate): SimUpdate {
  const b = sim.baseline!;
  return {
    ...sim,
    plays: b.plays,
    infer: false,
    reading: false,
    rollouts: b.rollouts,
    threads: b.threads,
  } as SimUpdate;
}
