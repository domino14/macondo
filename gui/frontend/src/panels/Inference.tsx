import { useEffect, useMemo, useState } from "react";
import { drawerSize } from "../phone";
import { useBeside } from "./beside";
import {
  ActionIcon,
  Alert,
  Badge,
  Button,
  Drawer,
  Group,
  Loader,
  NumberInput,
  ScrollArea,
  SegmentedControl,
  Stack,
  Table,
  Tabs,
  Text,
  TextInput,
  Tooltip,
} from "@mantine/core";
import { IconPlayerPlayFilled, IconPlayerStopFilled, IconSettings } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { InferPairs, InferRanks, InferTile, InferUpdate } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { InferLeave } from "../../bindings/github.com/domino14/macondo/siuengine/models";
import { useApp } from "../store";
import { guide } from "../guide/targets";
import { InferSettingsModal } from "./InferSettingsModal";
import { useGrowing } from "./VirtualRows";

// A read of the opponent's leave from their last play, beside the board:
// what it was, each tile's chance against a random rack's, the likeliest
// leaves (and any leave looked up, with whether it was measured or
// imputed), and which tiles it has kept together. The leaves are the
// engine's until its next search.

// The colors: one hue for "more than chance", another for "less", gray
// where it's even; a single hue, light to dark, for the pair map.
const more = "var(--mantine-color-teal-6)";
const less = "var(--mantine-color-orange-6)";

export function Inference() {
  const open = useApp((s) => s.inferOpen);
  const infer = useApp((s) => s.infer);
  const inferError = useApp((s) => s.inferError);
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const { openInfer, startInfer, stopInfer, startSim } = useApp.getState();
  const [settings, setSettings] = useState(false);
  const shown = infer && game && infer.line === game.line && infer.turn === turn ? infer : null;
  const pos = game?.positions[turn];
  // Whether the read is of the position as it stands (a rack set since
  // makes it stale).
  const [fresh, setFresh] = useState(true);
  useEffect(() => {
    if (!shown || shown.running) return setFresh(true);
    let live = true;
    GameService.InferFresh(turn).then((f) => live && setFresh(f));
    return () => {
      live = false;
    };
  }, [game, turn, shown?.id, shown?.running]);
  const analyzing = useApp((s) => !!s.analysis?.running);
  const canRead = !!pos && pos.playing && (turn > 0 || !!game?.startMove) && !analyzing;

  useBeside("infer", open && !!game, 520);
  return (
    <Drawer
      opened={open && !!game}
      onClose={() => openInfer(false)}
      position="right"
      size={drawerSize(520)}
      withOverlay={false}
      lockScroll={false}
      title={<Text fw={700}>Inference</Text>}
      styles={{
        inner: { top: 56, height: "calc(100% - 56px)" },
        content: { height: "100%" },
        body: { height: "calc(100% - 60px)", display: "flex", flexDirection: "column" },
      }}
    >
      <Stack gap="sm" style={{ flex: 1, minHeight: 0 }}>
        <Group justify="space-between" wrap="nowrap">
          <Text size="sm" c="dimmed">
            {shown?.of ? (
              <>
                What {shown.by || "they"} kept from{" "}
                <Text span ff="monospace" fw={700} c="var(--mantine-color-text)">
                  {shown.of}
                </Text>
              </>
            ) : canRead ? (
              "What the opponent kept from their last play"
            ) : (
              "No play to read here: the opponent hasn't moved, or the game is over."
            )}
          </Text>
          <Group gap={6} wrap="nowrap">
            {shown?.running ? (
              <Button size="compact-xs" color="red" leftSection={<IconPlayerStopFilled size={12} />} onClick={stopInfer}>
                Stop
              </Button>
            ) : (
              <Button size="compact-xs" leftSection={<IconPlayerPlayFilled size={12} />} onClick={() => startInfer()} disabled={!canRead}>
                {shown ? "Read again" : "Read"}
              </Button>
            )}
            {shown && !shown.running && shown.read && (
              <Tooltip
                label={
                  shown.simmed
                    ? "A sim has dealt from this read: read again to sim again"
                    : "Sim the best plays, the opponent's racks dealt from this read (no new read)"
                }
                multiline
                w={280}
              >
                <Button
                  {...guide("sim-read")}
                  size="compact-xs"
                  variant="default"
                  disabled={!pos?.rack || shown.simmed || !fresh}
                  onClick={() => {
                    openInfer(false);
                    startSim({ lastRead: true });
                  }}
                >
                  Sim with this read
                </Button>
              </Tooltip>
            )}
            {shown && !shown.running && shown.read && (
              <Tooltip
                label={
                  shown.simmed
                    ? "A sim has dealt from this read: read again to sim again"
                    : "Sim the best plays twice, their racks at random and then from this read, to see which plays the read makes better or worse"
                }
                multiline
                w={280}
              >
                <Button
                  {...guide("sim-compare")}
                  size="compact-xs"
                  variant="default"
                  disabled={!pos?.rack || shown.simmed || !fresh}
                  onClick={() => {
                    openInfer(false);
                    startSim({ lastRead: true, compare: true });
                  }}
                >
                  Compare with no read
                </Button>
              </Tooltip>
            )}
            <Tooltip label="Inference settings">
              <ActionIcon size="sm" variant="default" onClick={() => setSettings(true)} aria-label="Inference settings">
                <IconSettings size={14} />
              </ActionIcon>
            </Tooltip>
          </Group>
        </Group>
        <InferSettingsModal opened={settings} onClose={() => setSettings(false)} />
        {inferError && (
          <Alert p="xs" color="red" withCloseButton onClose={() => useApp.setState({ inferError: null })}>
            <Text size="xs">{inferError}</Text>
          </Alert>
        )}
        {shown && <ReadStatus r={shown} />}
        {shown && !shown.running && !fresh && (
          <Alert p="xs" color="orange">
            <Text size="xs">The position has changed since this read (a rack set or changed): read again.</Text>
          </Alert>
        )}
        {shown && !shown.running && !shown.error && (shown.read?.kept ?? 0) > 0 && (
          <ReadTabs r={shown} ranks={GameService.InferRanks} look={GameService.InferLeave} />
        )}
      </Stack>
    </Drawer>
  );
}

// How a read's leaves are looked up in the engine: the Inference panel's
// read, or a sim's.
type Ranks = (contains: string, n: number, source: string) => Promise<InferRanks | null>;
type Look = (leaves: string) => Promise<InferLeave[] | null>;

// What a read found, in tabs: each tile's chance, the likeliest leaves, the
// tiles kept together, and any leave looked up. The sim's details show its
// own read so too.
export function ReadTabs({ r, ranks, look }: { r: InferUpdate; ranks: Ranks; look: Look }) {
  const [tab, setTab] = useState<string | null>("tiles");
  return (
    <Tabs value={tab} onChange={setTab} keepMounted={false} style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
      <Tabs.List>
        <Tabs.Tab value="tiles">Tiles</Tabs.Tab>
        <Tabs.Tab value="leaves">Leaves</Tabs.Tab>
        <Tabs.Tab value="pairs">Together</Tabs.Tab>
        <Tabs.Tab value="lookup">Look up</Tabs.Tab>
      </Tabs.List>
      <ScrollArea style={{ flex: 1, minHeight: 0 }} mt="xs">
        <Tabs.Panel value="tiles">
          <Tiles tiles={r.tiles} />
        </Tabs.Panel>
        <Tabs.Panel value="leaves">
          <Leaves r={r} ranks={ranks} />
        </Tabs.Panel>
        <Tabs.Panel value="pairs">{r.pairs && <Pairs pairs={r.pairs} />}</Tabs.Panel>
        <Tabs.Panel value="lookup">
          <LookUp r={r} look={look} />
        </Tabs.Panel>
      </ScrollArea>
    </Tabs>
  );
}

// Their last move says nothing of their rack (a pass, or a phony taken
// back): what is known all the same, the tiles of a phony of theirs, which
// a sim deals them; and, where they played before, that play's read held
// over, a two-turn read for this once.
function NothingToRead({ r }: { r: InferUpdate }) {
  const startInfer = useApp((s) => s.startInfer);
  return (
    <Alert p="xs" color="gray">
      <Stack gap={6}>
        <Text size="xs">{r.error}</Text>
        {r.known && (
          <Text size="xs">
            They hold{" "}
            <Text span ff="monospace" fw={700}>
              {spaced(r.known)}
            </Text>
            : the tiles of a phony of theirs taken back. A sim deals them these, and the rest of their rack at random.
          </Text>
        )}
        {r.earlier && (
          <Group gap="xs" wrap="nowrap">
            <Tooltip
              multiline
              w={300}
              label="A two-turn read, this once: the read of their play before, held over, with the tiles known on their rack. To do this every time, turn the two-turn read on in the settings."
            >
              <Button size="compact-xs" variant="light" onClick={() => startInfer({ carry: 1, carryBag: 0 })}>
                Hold over the read of {r.earlier}
              </Button>
            </Tooltip>
          </Group>
        )}
      </Stack>
    </Alert>
  );
}

// Tiles spaced out to read: "ILT" is "I L T" (a multi-letter tile, in
// brackets, kept whole).
function spaced(tiles: string): string {
  return (tiles.match(/\[[^\]]*\]|./gu) ?? []).join(" ");
}

// The read's status: running (and for how long), failed, or what it read.
export function ReadStatus({ r }: { r: InferUpdate }) {
  if (r.running) {
    return (
      <Alert p="xs" color="blue">
        <Group gap="xs" wrap="nowrap">
          <Loader size="xs" />
          <Text size="xs">Reading… {(r.ms / 1000).toFixed(0)} s</Text>
        </Group>
      </Alert>
    );
  }
  if (r.nothingToRead) return <NothingToRead r={r} />;
  if (r.error) {
    return (
      <Alert p="xs" color="orange">
        <Text size="xs">{r.error}</Text>
      </Alert>
    );
  }
  const s = r.read;
  if (!s) return null;
  const how =
    s.sims === 0
      ? "read from leave values (their exchange)"
      : s.enumerated
        ? "every leave measured"
        : `${s.measured.toLocaleString()} measured, the rest imputed`;
  return (
    <Stack gap={6}>
      <Group gap={6}>
        <Badge variant="light">
          {s.kept} {s.kept === 1 ? "tile" : "tiles"} kept
        </Badge>
        <Badge variant="light" color="gray">
          {s.leaves.toLocaleString()} leaves: {how}
        </Badge>
        <Badge variant="light" color="gray">
          {s.sims.toLocaleString()} mini-sims
        </Badge>
        <Badge variant="light" color="gray">
          τ {s.tau.toFixed(3)}
        </Badge>
        {s.hasBits && (
          <Tooltip label="How far the read moved from the tile counts alone (the posterior's divergence from the prior)">
            <Badge variant="light" color="gray">
              {s.bits.toFixed(2)} bits
            </Badge>
          </Tooltip>
        )}
        {s.known > 0 && (
          <Badge variant="light" color="gray">
            {s.known} known
          </Badge>
        )}
        {r.ms > 0 && (
          <Badge variant="light" color="gray">
            {(r.ms / 1000).toFixed(1)} s
          </Badge>
        )}
      </Group>
      {s.held && (
        <Text size="xs" c="dimmed">
          They passed or a phony came off since their play before: that play's read, held over (power {s.carry})
          {r.known ? `, with ${spaced(r.known)} on their rack, the tiles of a phony of theirs taken back` : ""}.
        </Text>
      )}
      {s.earlier && (
        <Text size="xs" c="dimmed">
          Carried from the read of their play before (power {s.carry}): {s.earlier.leaves.toLocaleString()} leaves of {s.earlier.kept} tiles,{" "}
          {s.earlier.bits.toFixed(2)} bits.
        </Text>
      )}
    </Stack>
  );
}

// Each tile: the chance they kept one at least, a bar, against a random
// rack's chance, a tick; the tiles that moved most first.
function Tiles({ tiles }: { tiles: InferTile[] }) {
  const [order, setOrder] = useState("moved");
  const sorted = useMemo(() => {
    const t = tiles.filter((x) => x.unseen > 0);
    return order === "moved" ? [...t].sort((a, b) => Math.abs(b.holdsPct - b.chancePct) - Math.abs(a.holdsPct - a.chancePct)) : t;
  }, [tiles, order]);
  return (
    <Stack gap="xs">
      <Group justify="space-between">
        <Text size="xs" c="dimmed" style={{ flex: 1 }}>
          The chance they kept at least one, the bar; a random rack's, the tick.
        </Text>
        <SegmentedControl
          size="xs"
          value={order}
          onChange={setOrder}
          data={[
            { value: "moved", label: "Most moved" },
            { value: "abc", label: "A–Z" },
          ]}
        />
      </Group>
      <Table verticalSpacing={3} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Tile</Table.Th>
            <Table.Th style={{ width: "100%" }}>Holds</Table.Th>
            <Table.Th ta="right">%</Table.Th>
            <Table.Th ta="right">Chance</Table.Th>
            <Table.Th ta="right">
              <Tooltip label="Tiles kept on average, more or fewer than chance">
                <span>± tiles</span>
              </Tooltip>
            </Table.Th>
            <Table.Th ta="right">Unseen</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {sorted.map((t) => {
            const d = t.holdsPct - t.chancePct;
            const color = Math.abs(d) < 1 ? "var(--mantine-color-gray-5)" : d > 0 ? more : less;
            return (
              <Tooltip
                key={t.tile}
                label={`${t.tile}: kept ${t.holdsPct.toFixed(1)}% of the time, against ${t.chancePct.toFixed(1)}% by chance; ${t.sharePct.toFixed(1)}% of the tiles kept, against ${t.poolPct.toFixed(1)}% of those unseen`}
                openDelay={300}
              >
                <Table.Tr>
                  <Table.Td ff="monospace" fw={700}>
                    {t.tile}
                  </Table.Td>
                  <Table.Td>
                    <div style={{ position: "relative", height: 10, borderRadius: 2, background: "var(--mantine-color-default-hover)" }}>
                      <div style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: `${t.holdsPct}%`, background: color, borderRadius: 2 }} />
                      <div
                        style={{
                          position: "absolute",
                          left: `calc(${t.chancePct}% - 1px)`,
                          top: -3,
                          bottom: -3,
                          width: 2,
                          background: "var(--mantine-color-text)",
                        }}
                      />
                    </div>
                  </Table.Td>
                  <Table.Td ta="right">{t.holdsPct.toFixed(1)}</Table.Td>
                  <Table.Td ta="right" c="dimmed">
                    {t.chancePct.toFixed(1)}
                  </Table.Td>
                  <Table.Td ta="right">{(t.tiles >= 0 ? "+" : "−") + Math.abs(t.tiles).toFixed(2)}</Table.Td>
                  <Table.Td ta="right" c="dimmed">
                    {t.unseen}
                  </Table.Td>
                </Table.Tr>
              </Tooltip>
            );
          })}
        </Table.Tbody>
      </Table>
    </Stack>
  );
}

// Where a leave's likelihood came from.
function Source({ l }: { l: InferLeave }) {
  switch (l.source) {
    case "measured":
      return (
        <Tooltip label={`Measured by ${l.measured} mini-sim${l.measured === 1 ? "" : "s"} of their play holding it`}>
          <Badge size="xs" variant="light" color="teal" style={{ minWidth: "max-content" }}>
            measured ×{l.measured}
          </Badge>
        </Tooltip>
      );
    case "imputed":
      return (
        <Tooltip label="Not measured: imputed from how its tiles lifted the leaves measured">
          <Badge size="xs" variant="light" color="gray" style={{ minWidth: "max-content" }}>
            imputed
          </Badge>
        </Tooltip>
      );
    default:
      return (
        <Badge size="xs" variant="light" color="gray">
          {l.source || "—"}
        </Badge>
      );
  }
}

// The likeliest leaves, a bar each, and their running total; holding some
// tiles, measured or imputed ones only, if asked.
function Leaves({ r, ranks }: { r: InferUpdate; ranks: Ranks }) {
  const [contains, setContains] = useState("");
  const [source, setSource] = useState("");
  const [n, setN] = useState(25);
  const [res, setRes] = useState<InferRanks | null>(null);
  const [error, setError] = useState<string | null>(null);
  const filtered = contains.trim() !== "" || source !== "" || n > r.top.length;
  useEffect(() => {
    if (!filtered) {
      setRes(null);
      setError(null);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      ranks(contains, n, source)
        .then((x) => live && (setRes(x), setError(null)))
        .catch((e) => live && setError(String(e?.message ?? e)));
    }, 200);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [contains, source, n, filtered, r.id]);
  const leaves = filtered ? (res?.leaves ?? []) : r.top.slice(0, n);
  const top = Math.max(...leaves.map((l) => l.prob), 1e-9);
  // Drawn a hundred rows at a time, as they're scrolled to.
  const [drawn, more] = useGrowing<HTMLTableRowElement>(leaves.length, 100, leaves);
  let cum = 0;
  return (
    <Stack gap="xs">
      <Group gap="xs" align="flex-end" wrap="nowrap">
        <TextInput
          size="xs"
          label="Holding"
          placeholder="Any tiles"
          value={contains}
          onChange={(e) => setContains(e.currentTarget.value.toUpperCase())}
          styles={{ input: { fontFamily: "monospace", letterSpacing: 2 } }}
          style={{ flex: 1 }}
        />
        <SegmentedControl
          size="xs"
          value={source}
          onChange={setSource}
          data={[
            { value: "", label: "All" },
            { value: "measured", label: "Measured" },
            { value: "imputed", label: "Imputed" },
          ]}
        />
        <NumberInput size="xs" label="Show" min={1} max={1000} step={25} value={n} onChange={(v) => setN(Number(v) || 25)} w={80} />
      </Group>
      {error && (
        <Text size="xs" c="orange">
          {error}
        </Text>
      )}
      {res && contains.trim() !== "" && (
        <Text size="xs" c="dimmed">
          {res.matched.toLocaleString()} leaves hold {contains.trim()}: {(100 * res.prob).toFixed(1)}% of the read.
        </Text>
      )}
      <Table verticalSpacing={2} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
        <Table.Thead>
          <Table.Tr>
            <Table.Th ta="right">Rank</Table.Th>
            <Table.Th>Leave</Table.Th>
            <Table.Th style={{ width: "100%" }} />
            <Table.Th ta="right">%</Table.Th>
            <Table.Th ta="right">Total</Table.Th>
            <Table.Th>Source</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {leaves.slice(0, drawn).map((l) => {
            cum += l.prob;
            return (
              <Table.Tr key={l.leave}>
                <Table.Td ta="right" c="dimmed">
                  {l.rank}
                </Table.Td>
                <Table.Td ff="monospace" fw={700} style={{ letterSpacing: 1 }}>
                  {l.leave}
                </Table.Td>
                <Table.Td>
                  <div style={{ height: 8, width: `${(100 * l.prob) / top}%`, background: "var(--mantine-color-blue-6)", borderRadius: "0 4px 4px 0" }} />
                </Table.Td>
                <Table.Td ta="right">{(100 * l.prob).toFixed(2)}</Table.Td>
                <Table.Td ta="right" c="dimmed">
                  {(100 * cum).toFixed(1)}
                </Table.Td>
                <Table.Td>
                  <Source l={l} />
                </Table.Td>
              </Table.Tr>
            );
          })}
          {drawn < leaves.length && <tr ref={more} style={{ height: 1 }} />}
        </Table.Tbody>
      </Table>
      {filtered && res && leaves.length === 0 && (
        <Text size="sm" c="dimmed">
          None.
        </Text>
      )}
    </Stack>
  );
}

// How often the read has two tiles kept together: a cell each, stronger as
// likelier; on the diagonal, two at least of the tile.
function Pairs({ pairs }: { pairs: InferPairs }) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  // The tiles they may well have kept: those in a leave 1% of the time.
  const keep = pairs.tiles.map((_, i) => i).filter((i) => pairs.prob[i].some((p) => p >= 0.01));
  const max = Math.max(...keep.flatMap((i) => keep.map((j) => (i === j ? 0 : pairs.prob[i][j]))), 1e-9);
  const cell = Math.max(14, Math.min(26, Math.floor(420 / Math.max(keep.length, 1))));
  const h = hover ? { a: pairs.tiles[hover[0]], b: pairs.tiles[hover[1]], p: pairs.prob[hover[0]][hover[1]] } : null;
  return (
    <Stack gap="xs">
      <Text size="xs" c="dimmed">
        The chance they kept both tiles (on the diagonal, two at least of one), stronger as likelier: what their leave holds together. From the{" "}
        {pairs.covered < 0.999 ? `likeliest leaves, ${(100 * pairs.covered).toFixed(1)}% of the read` : "whole read"}; tiles kept in under 1% of it
        left out.
      </Text>
      <Group gap={6} wrap="nowrap">
        <Text size="xs" c="dimmed">
          0%
        </Text>
        <div
          style={{
            flex: 1,
            maxWidth: 200,
            height: 8,
            borderRadius: 4,
            background: "linear-gradient(90deg, color-mix(in srgb, var(--mantine-color-blue-7) 8%, var(--mantine-color-body)), var(--mantine-color-blue-7))",
          }}
        />
        <Text size="xs" c="dimmed">
          {(100 * max).toFixed(0)}%
        </Text>
      </Group>
      <Text size="sm" fw={600} h={20}>
        {h ? (h.a === h.b ? `Two ${h.a}s or more: ${(100 * h.p).toFixed(1)}%` : `${h.a} and ${h.b}: ${(100 * h.p).toFixed(1)}%`) : " "}
      </Text>
      <div style={{ display: "grid", gridTemplateColumns: `${cell}px repeat(${keep.length}, ${cell}px)`, gap: 1, fontFamily: "monospace" }} onMouseLeave={() => setHover(null)}>
        <div />
        {keep.map((j) => (
          <div key={j} style={{ fontSize: 11, textAlign: "center", fontWeight: hover?.[1] === j ? 700 : 400 }}>
            {pairs.tiles[j]}
          </div>
        ))}
        {keep.map((i) => (
          <PairRow key={i} i={i} keep={keep} pairs={pairs} max={max} cell={cell} hover={hover} setHover={setHover} />
        ))}
      </div>
    </Stack>
  );
}

function PairRow({
  i,
  keep,
  pairs,
  max,
  cell,
  hover,
  setHover,
}: {
  i: number;
  keep: number[];
  pairs: InferPairs;
  max: number;
  cell: number;
  hover: [number, number] | null;
  setHover: (h: [number, number]) => void;
}) {
  return (
    <>
      <div style={{ fontSize: 11, lineHeight: `${cell}px`, textAlign: "center", fontWeight: hover?.[0] === i ? 700 : 400 }}>{pairs.tiles[i]}</div>
      {keep.map((j) => {
        const p = pairs.prob[i][j];
        // A square root: the likeliest pairs don't wash the rest out.
        const f = Math.sqrt(Math.min(1, p / max));
        return (
          <div
            key={j}
            onMouseEnter={() => setHover([i, j])}
            style={{
              height: cell,
              borderRadius: 2,
              background: p > 0 ? `color-mix(in srgb, var(--mantine-color-blue-7) ${Math.round(8 + 92 * f)}%, var(--mantine-color-body))` : "var(--mantine-color-default-hover)",
              outline: hover?.[0] === i && hover?.[1] === j ? "2px solid var(--mantine-color-text)" : undefined,
              outlineOffset: -1,
            }}
          />
        );
      })}
    </>
  );
}

// Leaves looked up: each one's chance, rank, prior and lift, and whether
// its likelihood was measured or imputed; or why it isn't in the read.
function LookUp({ r, look: ask }: { r: InferUpdate; look: Look }) {
  const [q, setQ] = useState("");
  const [res, setRes] = useState<InferLeave[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const look = () => {
    ask(q)
      .then((x) => (setRes(x), setError(null)))
      .catch((e) => (setRes(null), setError(String(e?.message ?? e))));
  };
  return (
    <Stack gap="xs">
      <Text size="xs" c="dimmed">
        Leaves of {r.read?.kept} {r.read?.kept === 1 ? "tile" : "tiles"}, a blank as ?; several at once, with spaces.
      </Text>
      <Group gap="xs" wrap="nowrap">
        <TextInput
          size="xs"
          placeholder={r.top[0]?.leave ?? "ERS"}
          value={q}
          onChange={(e) => setQ(e.currentTarget.value.toUpperCase())}
          onKeyDown={(e) => e.key === "Enter" && look()}
          styles={{ input: { fontFamily: "monospace", letterSpacing: 2 } }}
          style={{ flex: 1 }}
          aria-label="Leaves to look up"
        />
        <Button size="xs" onClick={look} disabled={!q.trim()}>
          Look up
        </Button>
      </Group>
      {error && (
        <Text size="xs" c="orange">
          {error}
        </Text>
      )}
      {res?.map((l) => (
        <Alert key={l.leave} p="xs" color={l.dropped ? "gray" : l.source === "measured" ? "teal" : "blue"} variant="light">
          <Group gap="xs" mb={4}>
            <Text ff="monospace" fw={700} style={{ letterSpacing: 1 }}>
              {l.leave}
            </Text>
            {!l.dropped && <Source l={l} />}
          </Group>
          <Text size="xs">{describe(l)}</Text>
        </Alert>
      ))}
    </Stack>
  );
}

function describe(l: InferLeave): string {
  switch (l.dropped) {
    case "impossible":
      return "They can't have kept it: the wrong length, without the tiles known, or tiles not unseen.";
    case "ruled-out":
      return `Ruled out: measured ${l.measured} time${l.measured === 1 ? "" : "s"}, and the play made is never chosen holding it.`;
    case "negligible":
      return `Not in the read: its weight is negligible (prior ${(100 * l.prior).toPrecision(3)}%).`;
  }
  const lift = l.prior > 0 ? ` (${(l.prob / l.prior).toPrecision(3)}×)` : "";
  return `${(100 * l.prob).toPrecision(3)}%, rank ${l.rank.toLocaleString()}, against ${(100 * l.prior).toPrecision(3)}% by chance${lift}. The likelihood of their play, holding it: ${l.likelihood.toPrecision(3)}.`;
}
