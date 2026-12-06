import { Fragment, useEffect, useState } from "react";
import {
  Badge,
  Button,
  Divider,
  Drawer,
  Fieldset,
  Group,
  Loader,
  Modal,
  NumberInput,
  ScrollArea,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Table,
  Text,
  TextInput,
  Tooltip,
} from "@mantine/core";
import { IconAlertTriangle, IconCircleCheckFilled, IconPinFilled, IconPlayerStopFilled, IconScissors } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { PegSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { EndgameStep, PegExplanation, PegOutcome, PegPlay, PegStep, PegUpdate, Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { pegDefaults } from "./pegSettings";

// The pre-endgame: with a few tiles in the bag, each play valued over every
// order the bag's tiles could come out in, the endgame each leads to
// solved. Its answer is each play's wins over those orders, and, for each
// order, whether the play wins, draws or loses it; clicking an order
// explains how that one plays out.

const tileChoices = (most: number, all: string) => [
  ...Array.from({ length: most + 1 }, (_, n) => ({ value: String(n), label: String(n) })),
  { value: "-1", label: all },
];

export function PegSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.pegSettings);
  const setPegSettings = useApp((s) => s.setPegSettings);
  const [st, setSt] = useState<PegSettings>(saved);
  const [cores, setCores] = useState(0);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
    GameService.Cores().then(setCores);
  }, [opened, saved]);
  const set = (p: Partial<PegSettings>) => setSt(new PegSettings({ ...st, ...p }));
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");
  return (
    <Modal opened={opened} onClose={onClose} title="Pre-endgame settings" size="lg" centered>
      <SimpleGrid cols={2} spacing="md">
        <Fieldset legend="The search">
          <Stack gap="xs">
            <NumberInput
              label="Endgame depth"
              description="Plies of each endgame it solves; past them, the game is played out greedily"
              min={1}
              max={25}
              value={st.plies}
              onChange={(v) => set({ plies: num(v) || 3 })}
            />
            <Select
              label="Plays that leave tiles in the bag"
              description="Solve plays leaving at most this many tiles in the bag: each one left makes the search much slower"
              data={tileChoices(5, "Any number (slow)")}
              value={String(st.maxTilesLeft ?? 1)}
              onChange={(v) => v !== null && set({ maxTilesLeft: Number(v) })}
              allowDeselect={false}
            />
            <Select
              label="Later turns with tiles in the bag"
              description="After a play that leaves tiles, how many more of your turns before the bag empties are solved; past them, only plays that empty it"
              data={tileChoices(3, "All (slow)")}
              value={String(st.nested ?? 1)}
              onChange={(v) => v !== null && set({ nested: Number(v) })}
              allowDeselect={false}
            />
            <Switch
              label="Spread tiebreak"
              description="Between plays that win as often, solve their endgames for the best spread (slower)"
              checked={!st.noTiebreak}
              onChange={(e) => set({ noTiebreak: !e.currentTarget.checked })}
            />
            <Switch
              label="Stop plays that can't be best"
              description="Faster; only the best play's results are then complete, and plays stopped are marked"
              checked={st.cutoff}
              onChange={(e) => set({ cutoff: e.currentTarget.checked })}
            />
            <Switch
              label="Stop a play at its first loss"
              description="Faster, when all you want are the plays that can't lose"
              checked={st.skipLoss}
              onChange={(e) => set({ skipLoss: e.currentTarget.checked })}
            />
          </Stack>
        </Fieldset>
        <Stack gap="md">
          <Fieldset legend="This search">
            <Stack gap="xs">
              <Switch
                label="Only your plays"
                description="Solve only the plays you've pinned (and the one played here)"
                checked={st.onlyPinned}
                onChange={(e) => set({ onlyPinned: e.currentTarget.checked })}
              />
              <TextInput
                label="The opponent's tiles"
                description="Tiles you know are on their rack, for this search"
                placeholder="None known"
                value={st.oppRack}
                onChange={(e) => set({ oppRack: e.currentTarget.value.toUpperCase() })}
              />
            </Stack>
          </Fieldset>
          <Fieldset legend="When to stop, and the machine">
            <Stack gap="xs">
              <NumberInput
                label="Time limit"
                description="Seconds: it answers with what it solved"
                placeholder="None"
                min={0}
                value={blank(st.maxTime)}
                onChange={(v) => set({ maxTime: num(v) })}
              />
              <NumberInput
                label="Threads"
                placeholder={cores ? `All ${cores}` : "All"}
                min={0}
                max={cores || undefined}
                value={blank(st.threads)}
                onChange={(v) => set({ threads: num(v) })}
              />
            </Stack>
          </Fieldset>
        </Stack>
      </SimpleGrid>
      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(new PegSettings({ ...pegDefaults, oppRack: st.oppRack, onlyPinned: st.onlyPinned }))}>
          Restore defaults
        </Button>
        <Group gap="xs">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setPegSettings(st);
              onClose();
            }}
          >
            Save
          </Button>
        </Group>
      </Group>
    </Modal>
  );
}

const pct = (p: PegPlay, n: number) => (n > 0 ? (100 * p.points) / n : 0);
const signed = (n: number) => (n > 0 ? `+${n}` : `${n}`);

// How the search stands, in a light bar: running (blue: depth, the best
// play so far, endgames solved, time), done (green), stopped, or failed.
export function PegStatus({ peg }: { peg: PegUpdate }) {
  const secs = peg.ms / 1000;
  const facts = [peg.endgames > 0 ? `${peg.endgames.toLocaleString()} endgames` : "", secs > 0 ? `${secs.toFixed(0)} s` : ""]
    .filter(Boolean)
    .join(" · ");
  let color: string, icon: React.ReactNode, text: string;
  if (peg.error) {
    [color, icon, text] = ["red", <IconAlertTriangle size={14} />, `The search failed: ${peg.error}`];
  } else if (peg.running) {
    [color, icon, text] = [
      "blue",
      <Loader size={12} color="blue" />,
      peg.best
        ? `Solving depth ${peg.depth + 1} of ${peg.plies} · best at depth ${peg.depth}: ${peg.best} (${peg.points} wins)${facts ? ` · ${facts}` : ""}`
        : `Solving…${facts ? ` · ${facts}` : ""}`,
    ];
  } else if (!peg.plays?.length) {
    [color, icon, text] = ["gray", <IconPlayerStopFilled size={12} />, "Stopped before it solved a play"];
  } else if (peg.status === "done") {
    [color, icon, text] = [
      "green",
      <IconCircleCheckFilled size={14} />,
      `Solved: ${peg.orderings.toLocaleString()} orders of the bag, endgames ${peg.depth} plies deep${facts ? ` · ${facts}` : ""}`,
    ];
  } else {
    [color, icon, text] = [
      "yellow",
      <IconPlayerStopFilled size={12} />,
      `${peg.status === "movetime" ? "Out of time" : "Stopped"} at depth ${peg.depth} of ${peg.plies}: what it solved so far${facts ? ` · ${facts}` : ""}`,
    ];
  }
  return (
    <Group
      gap={6}
      wrap="nowrap"
      px={8}
      py={4}
      style={{ borderRadius: 6, background: `var(--mantine-color-${color}-light)`, color: `var(--mantine-color-${color}-light-color)` }}
    >
      <span style={{ display: "flex", flexShrink: 0 }}>{icon}</span>
      <Text size="xs" c="inherit">
        {text}
      </Text>
    </Group>
  );
}

// How many plays the table shows before "show all".
const shownFirst = 30;

export function PegView({ peg }: { peg: PegUpdate }) {
  const selected = useApp((s) => s.selected);
  const { select, commitMove } = useApp.getState();
  const [open, setOpen] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const plays = peg.plays ?? [];
  const shown = all ? plays : plays.filter((p, i) => i < shownFirst || p.pinned);
  useEffect(() => setOpen(null), [peg.id]);
  return (
    <>
      <PegStatus peg={peg} />
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        {plays.length > 0 && (
          <Table highlightOnHover verticalSpacing={3} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Play</Table.Th>
                <Table.Th ta="right">
                  <Tooltip label="Orders of the bag the play wins, a draw counting half">
                    <span>Wins</span>
                  </Tooltip>
                </Table.Th>
                <Table.Th ta="right">Win %</Table.Th>
                <Table.Th ta="right">
                  <Tooltip label="The average final spread over the orders, for plays the tiebreak solved for spread">
                    <span>Spread</span>
                  </Tooltip>
                </Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {shown.map((p) => {
                const n = p.wins + p.draws + p.losses;
                const on = selected?.siu === p.move.siu;
                const expanded = open === p.move.siu;
                return (
                  <Fragment key={p.move.siu}>
                    <Table.Tr
                      onClick={() => {
                        select(on && expanded ? null : p.move);
                        setOpen(expanded ? null : p.move.siu);
                      }}
                      onDoubleClick={() => commitMove(p.move)}
                      bg={on ? "var(--mantine-color-teal-light)" : undefined}
                      style={{ cursor: "pointer", opacity: p.cut ? 0.55 : 1 }}
                    >
                      <Table.Td ff="monospace" fw={p.move.bingo ? 700 : undefined}>
                        <Group gap={4} wrap="nowrap">
                          {p.pinned && <IconPinFilled size={11} color="var(--mantine-color-dimmed)" />}
                          {p.move.move.trim()}
                          <Text span size="xs" c="dimmed">
                            {p.move.score}
                          </Text>
                        </Group>
                      </Table.Td>
                      {p.cut ? (
                        <Table.Td colSpan={3} ta="right">
                          <Tooltip label="Stopped once it couldn't be the best play">
                            <Group gap={4} justify="flex-end" wrap="nowrap">
                              <IconScissors size={12} />
                              <Text size="xs">cut off</Text>
                            </Group>
                          </Tooltip>
                        </Table.Td>
                      ) : (
                        <>
                          <Table.Td ta="right">
                            {p.points}
                            <Text span size="xs" c="dimmed">
                              /{n}
                            </Text>
                          </Table.Td>
                          <Table.Td ta="right">{pct(p, n).toFixed(1)}</Table.Td>
                          <Table.Td ta="right">{p.hasSpread ? (p.spread > 0 ? "+" : "") + p.spread.toFixed(1) : ""}</Table.Td>
                        </>
                      )}
                    </Table.Tr>
                    {expanded && !p.cut && (
                      <Table.Tr>
                        <Table.Td colSpan={4} style={{ whiteSpace: "normal" }}>
                          <PlayOrders play={p} inBag={peg.inBag} />
                        </Table.Td>
                      </Table.Tr>
                    )}
                  </Fragment>
                );
              })}
            </Table.Tbody>
          </Table>
        )}
        {shown.length < plays.length && (
          <Group justify="center" my="xs">
            <Button size="compact-xs" variant="subtle" onClick={() => setAll(true)}>
              Show all {plays.length} plays
            </Button>
          </Group>
        )}
        {plays.length > 0 && (
          <Text size="xs" c="dimmed" mt={4}>
            Click a play for the orders of the bag it wins and loses; double-click it to play it.
          </Text>
        )}
      </ScrollArea>
    </>
  );
}

const results = [
  { key: "win", label: "Wins", color: "green" },
  { key: "draw", label: "Draws", color: "yellow" },
  { key: "loss", label: "Losses", color: "red" },
] as const;

// A play's orders of the bag, by result, and how it does by the tile it
// draws; clicking an order explains it.
function PlayOrders({ play, inBag }: { play: PegPlay; inBag: number }) {
  const explained = useApp((s) => (s.eventuality?.play.move.siu === play.move.siu ? s.eventuality : null));
  const explainOrder = useApp((s) => s.explainOrder);
  const outcomes = play.outcomes ?? [];
  const draws = outcomes[0]?.ours.length ?? 0;
  const explain = (o: PegOutcome) => explainOrder(play, o);
  const sorted = (rs: PegOutcome[]) => [...rs].sort((a, b) => (a.ours + a.then).localeCompare(b.ours + b.then));
  return (
    <Stack gap={6} py={4}>
      <Text size="xs" c="dimmed">
        Each is an order the bag's {inBag} tile{inBag === 1 ? "" : "s"} could be drawn in, read left to right.{" "}
        {draws > 0 && (
          <>
            <Text span size="xs" c="violet">
              Boxed
            </Text>
            : the {draws === 1 ? "tile" : `${draws} tiles`} this play draws{draws === 2 ? ", in either order" : draws > 2 ? ", in any order" : ""}
            {draws < inBag ? "; after them, the tiles it leaves in the bag, in the order they'd be drawn" : ""}.
          </>
        )}
        {draws === 0 && outcomes.length > 0 && "This play draws nothing: the tiles are drawn in this order on later turns."}{" "}
        Click one to see how it plays out, beside the board.
      </Text>
      {results.map((r) => {
        const rs = outcomes.filter((o) => o.result === r.key);
        if (!rs.length) return null;
        const n = rs.reduce((a, o) => a + o.count, 0);
        return (
          <Group key={r.key} gap={6} align="flex-start" wrap="nowrap">
            <Badge color={r.color} variant="light" size="sm" w={78} style={{ flexShrink: 0 }}>
              {r.label} {n}
            </Badge>
            <Group gap={4}>
              {sorted(rs).map((o) => (
                <Order key={o.ours + "|" + o.then} o={o} color={r.color} on={explained?.draw === o.draw} onClick={() => explain(o)} />
              ))}
            </Group>
          </Group>
        );
      })}
      {(play.tiles?.length ?? 0) > 0 && <ByTile play={play} />}
    </Stack>
  );
}

// A small tile, as on the rack.
function Mini({ t, tone }: { t: string; tone?: string }) {
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        width: 15,
        height: 17,
        borderRadius: 3,
        fontFamily: "monospace",
        fontWeight: 700,
        fontSize: 11,
        background: tone ?? "var(--mantine-color-default)",
        border: "1px solid var(--mantine-color-default-border)",
      }}
    >
      {t}
    </span>
  );
}

// tileList writes tiles as a list: E; E and T; E, T, and S.
function tileList(ts: string[]): string {
  if (ts.length <= 2) return ts.join(" and ");
  return `${ts.slice(0, -1).join(", ")}, and ${ts[ts.length - 1]}`;
}

// leaving says what a draw leaves in the bag: E; E and T, to be drawn in
// that order.
export function leaving(ts: string[]): string {
  return `leaving ${tileList(ts)} in the bag${ts.length > 1 ? ", to be drawn in that order" : ""}`;
}

// An order of the bag: the tiles the play draws boxed, then those it leaves,
// in the order they'd be drawn.
function Order({ o, color, on, onClick }: { o: PegOutcome; color: string; on: boolean; onClick: () => void }) {
  const ours = [...o.ours];
  const then = [...o.then];
  const tip =
    (ours.length ? `You draw ${tileList(ours)}${ours.length === 2 ? " (in either order)" : ours.length > 2 ? " (in any order)" : ""}` : "You draw nothing") +
    (then.length ? `, ${leaving(then)}` : "") +
    (o.count > 1 ? `. ${o.count} orderings: the bag holds more than one of a tile, or tiles nobody draws.` : ".");
  return (
    <Tooltip label={tip} multiline maw={320}>
      <span
        onClick={onClick}
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 3,
          padding: "2px 4px",
          borderRadius: 5,
          cursor: "pointer",
          border: `1px solid var(--mantine-color-${color}-${on ? "filled" : "light"})`,
          background: on ? `var(--mantine-color-${color}-light)` : undefined,
        }}
      >
        {ours.length > 0 && (
          <span
            style={{
              display: "inline-flex",
              gap: 1,
              padding: 2,
              borderRadius: 4,
              border: "1.5px solid var(--mantine-color-violet-filled)",
              background: "var(--mantine-color-violet-light)",
            }}
          >
            {ours.map((t, i) => (
              <Mini key={i} t={t} />
            ))}
          </span>
        )}
        {then.map((t, i) => (
          <Mini key={i} t={t} />
        ))}
        {o.count > 1 && (
          <Text span size="xs" c="dimmed">
            ×{o.count}
          </Text>
        )}
      </span>
    </Tooltip>
  );
}

// How the play does by each tile it draws: the orders in which it draws
// one won, drawn and lost.
function ByTile({ play }: { play: PegPlay }) {
  return (
    <div>
      <Text size="xs" fw={700} c="dimmed" mb={2}>
        By the tile you draw
      </Text>
      <Group gap={10}>
        {play.tiles.map((t) => {
          const n = t.wins + t.draws + t.losses;
          const parts = [t.wins ? `${t.wins} won` : "", t.draws ? `${t.draws} drawn` : "", t.losses ? `${t.losses} lost` : ""].filter(Boolean);
          const color = t.losses === 0 && t.draws === 0 ? "green" : t.wins === 0 && t.draws === 0 ? "red" : "yellow";
          return (
            <Tooltip key={t.tile} label={`Of the ${n} orders in which you draw ${t.tile === "?" ? "a blank" : `a ${t.tile}`}: ${parts.join(", ")}`}>
              <Group gap={3} wrap="nowrap">
                <Mini t={t.tile} tone={`var(--mantine-color-${color}-light)`} />
                <Text size="xs">{n ? `${Math.round((100 * (t.wins + t.draws / 2)) / n)}%` : ""}</Text>
              </Group>
            </Tooltip>
          );
        })}
      </Group>
    </div>
  );
}

// A move of an explanation, with whose it is, to show on the board.
type Shown = { label: string; step: PegStep | EndgameStep; searched?: boolean };

// The panel beside the board where an order of the bag is explained for a
// pre-endgame's play.
export function Eventuality() {
  const ev = useApp((s) => s.eventuality);
  const game = useApp((s) => s.game);
  const closeEventuality = useApp((s) => s.closeEventuality);
  return (
    <Drawer
      opened={!!ev && !!game}
      onClose={closeEventuality}
      position="right"
      size={520}
      withOverlay={false}
      lockScroll={false}
      title={
        <Text fw={700}>
          How it plays out{" "}
          {ev && (
            <Text span ff="monospace" fw={700}>
              · {ev.play.move.move.trim()}
            </Text>
          )}
        </Text>
      }
      styles={{
        inner: { top: 56, height: "calc(100% - 56px)" },
        content: { height: "100%" },
        body: { height: "calc(100% - 60px)", display: "flex", flexDirection: "column" },
      }}
    >
      {ev && (
        <ScrollArea style={{ flex: 1, minHeight: 0 }}>
          <Explanation key={ev.play.move.siu + ev.draw} play={ev.play} draw={ev.draw} x={ev.x} error={ev.error} />
        </ScrollArea>
      )}
    </Drawer>
  );
}

// How one order of the bag plays out for the play: what each side holds and
// draws, the opponent's reply that decides it, our later turns, and (when
// the play empties the bag) the endgame. Clicking a move shows the moves up
// to it on the board.
function Explanation({ play, draw, x, error }: { play: PegPlay; draw: string; x: PegExplanation | null; error: string | null }) {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const showLine = useApp((s) => s.showLine);
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => () => showLine(null), []);
  useEffect(() => {
    setShown(null);
    showLine(null);
  }, [draw]);
  const pos = game.positions[turn];
  const me = game.players[pos.onTurn] ?? "You";
  const them = game.players[1 - pos.onTurn] ?? "The opponent";
  if (error)
    return (
      <Text size="sm" c="red">
        {error}
      </Text>
    );
  if (!x)
    return (
      <Group gap={6}>
        <Loader size={12} />
        <Text size="sm" c="dimmed">
          Solving this order…
        </Text>
        <Button size="compact-xs" variant="subtle" color="red" onClick={() => GameService.StopPeg()}>
          Stop
        </Button>
      </Group>
    );
  // The moves, in order, to show on the board up to one.
  const moves: Shown[] = [{ label: "play", step: x.play }];
  if (x.reply) moves.push({ label: "reply", step: x.reply });
  (x.later ?? []).forEach((l) => {
    moves.push({ label: `later ${l.depth}`, step: l.best });
    if (l.reply) moves.push({ label: `later reply ${l.depth}`, step: l.reply });
  });
  (x.endgame?.steps ?? []).forEach((s, i) => moves.push({ label: `endgame ${i}`, step: s, searched: s.searched }));
  const toggle = (k: number) => {
    const off = shown === k;
    setShown(off ? null : k);
    if (off) return showLine(null);
    const mine: Tile[] = [];
    const theirs: Tile[] = [];
    moves.slice(0, k + 1).forEach((m) => (m.step.player === 0 ? mine : theirs).push(...(m.step.move.tiles ?? [])));
    showLine({ mine, theirs });
  };
  const idx = (label: string) => moves.findIndex((m) => m.label === label);
  const Move = ({ label }: { label: string }) => {
    const k = idx(label);
    const m = moves[k];
    return (
      <Text
        span
        ff="monospace"
        fw={700}
        onClick={() => toggle(k)}
        style={{
          cursor: "pointer",
          borderRadius: 3,
          padding: "0 2px",
          background: shown !== null && k <= shown ? (m.step.player === 0 ? "var(--mantine-color-violet-light)" : "var(--mantine-color-teal-light)") : undefined,
        }}
      >
        {m.step.move.move.trim()}
      </Text>
    );
  };
  const rack = (r: string) => (
    <Text span ff="monospace">
      {r || "nothing"}
    </Text>
  );
  const verdict = (r: string) => (r === "win" ? "a win" : r === "draw" ? "a draw" : r === "loss" ? "a loss" : r);
  const color = (r: string) => (r === "win" ? "green" : r === "draw" ? "yellow" : "red");
  return (
    <Stack gap={6}>
      <Group gap={6}>
        <Text size="sm" fw={700}>
          The bag in the order
        </Text>
        <Group gap={1}>
          {[...draw].map((t, i) => (
            <Mini key={i} t={t} />
          ))}
        </Group>
        <Badge size="sm" variant="light" color={color(x.result)}>
          {verdict(x.result)} for {me}
        </Badge>
      </Group>
      <Text size="sm">
        1. {me} plays <Move label="play" />, holding {rack(x.rack)}; {them} holds {rack(x.oppRack)}.
      </Text>
      <Text size="sm">
        2. {me} draws, and holds {rack(x.drawn)}
        {x.bagAfter ? `, ${leaving([...x.bagAfter])}` : ", emptying the bag"}.
      </Text>
      {x.reply ? (
        <Text size="sm">
          3. {them}'s reply that decides it: <Move label="reply" /> (found among {x.tried} tried); they then hold {rack(x.oppRackThen)}
          {x.bagThen ? <>, the bag {rack(x.bagThen)}</> : ", the bag empty"}.
        </Text>
      ) : x.tried > 0 ? (
        <Text size="sm">3. None of {them}'s {x.tried} replies changes the result.</Text>
      ) : null}
      {(x.later ?? []).map((l) => (
        <Stack key={l.depth} gap={2} pl={10}>
          <Text size="sm">
            {me}'s turn with tiles still in the bag, holding {rack(l.rack)} ({them}: {rack(l.oppRack)}; the bag: {rack(l.bag)}). Not seeing{" "}
            {rack(l.unseen)}, {me} plays <Move label={`later ${l.depth}`} />, {verdict(l.verdict)} over the orders {me} can't tell apart:
          </Text>
          <Group gap={4} pl={10}>
            {(l.orderings ?? []).map((o, i) => (
              <Tooltip key={i} label={`${o.actual ? "This order" : "An order"} ${me} can't tell apart from it: ${verdict(o.result)}${o.count > 1 ? ` (${o.count} orderings)` : ""}`}>
                <Group gap={1} p={2} style={{ borderRadius: 4, border: `1px ${o.actual ? "solid" : "dashed"} var(--mantine-color-${color(o.result)}-filled)` }}>
                  {[...o.bag].map((t, j) => (
                    <Mini key={j} t={t} />
                  ))}
                </Group>
              </Tooltip>
            ))}
          </Group>
          {l.reply && (
            <Text size="sm">
              {them} replies <Move label={`later reply ${l.depth}`} />.
            </Text>
          )}
        </Stack>
      ))}
      {x.endgame && (
        <>
          <Text size="sm">
            {x.endgameFirst === 0 ? 4 : 3}. The endgame, {x.endgameFirst === 0 ? me : them} to move, searched {x.endgame.depth} plies deep as the
            pre-endgame searched it
            {x.endgame.steps.some((s) => !s.searched) ? " (faded: played out past that depth)" : ""}: {me} ends {signed(x.endSpread)}.
          </Text>
          <Group gap={6} pl={10}>
            {x.endgame.steps.map((s, i) => (
              <Group key={i} gap={2} wrap="nowrap" style={{ opacity: s.searched ? 1 : 0.55 }}>
                <Text size="sm" c="dimmed">
                  {s.player === 0 ? me : them}
                </Text>
                <Text size="sm">
                  <Move label={`endgame ${i}`} />
                </Text>
                <Text size="sm" c="dimmed">
                  {s.move.score}
                </Text>
              </Group>
            ))}
          </Group>
        </>
      )}
      {x.final && x.final.length === 2 && (
        <Group gap={6}>
          <Text size="sm" fw={700}>
            Final score
          </Text>
          <Text size="sm">
            {me} {x.final[0]}, {them} {x.final[1]}
          </Text>
          <Badge size="sm" variant="light" color={x.final[0] > x.final[1] ? "green" : x.final[0] === x.final[1] ? "yellow" : "red"}>
            {signed(x.final[0] - x.final[1])}
          </Badge>
        </Group>
      )}
      <Divider />
      <Text size="sm" c="dimmed">
        Click a move to see the moves up to it on the board ({me}'s in purple, {them}'s in teal).
      </Text>
    </Stack>
  );
}

// The user's pinned plays' results in the pre-endgame shown, for the pin
// list: its rank and wins, or that it wasn't solved.
export function pegRank(peg: PegUpdate | null, siu: string): string | null {
  if (!peg || peg.running) return null;
  const plays = peg.plays ?? [];
  const k = plays.findIndex((p) => p.move.siu === siu);
  if (k < 0) return "Not in the last pre-endgame: solve it again to include it";
  const p = plays[k];
  if (p.cut) return `#${k + 1} of ${plays.length} · cut off`;
  const n = p.wins + p.draws + p.losses;
  return `#${k + 1} of ${plays.length} · ${p.points}/${n} wins (${pct(p, n).toFixed(1)}%)`;
}

export function usePegShown(): PegUpdate | null {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const peg = useApp((s) => s.peg);
  if (!game || !peg || peg.line !== game.line || peg.turn !== turn) return null;
  return peg;
}

