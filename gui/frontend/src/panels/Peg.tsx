import { Fragment, useEffect, useState } from "react";
import {
  Badge,
  Button,
  Divider,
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
import { splitRack, tileFace } from "../tiles";

// The pre-endgame: with a few tiles in the bag, each play valued over every
// order the bag's tiles could come out in, the endgame each leads to
// solved. Its answer is each play's sure wins over those orders, and, for
// each order, whether the play is a sure win, a sure draw or can lose it
// (pegAssumes: the player solving plays their best, the opponent replies
// as if they knew the order); clicking an order explains how that one
// plays out.

const tileChoices = (most: number, all: string) => [
  ...Array.from({ length: most + 1 }, (_, n) => ({ value: String(n), label: String(n) })),
  { value: "-1", label: all },
];

// What a pre-endgame about to start solves, as the play picker has it:
// every play, or the plays picked (how many), one order of the bag or all.
// The settings opened from the picker grey out those it won't use.
export type PegSelection = { every: boolean; plays: number; oneOrder: boolean };

// Why a setting isn't used by the search `sel` describes; null if it is (or
// there's no selection, as from the gear).
function unused(sel: PegSelection | null | undefined) {
  const one = !!sel && !sel.every && sel.plays === 1;
  return {
    maxTilesLeft: sel && !sel.every ? "Only for every play: the plays you picked are solved whatever they leave in the bag" : null,
    id: sel?.oneOrder ? "With one order of the bag there are no plays to rank between passes, so it solves the full depth in one pass" : null,
    tiebreak: one ? "It tells apart plays with as many sure wins, and you're solving one" : null,
    cutoff: one ? "It stops plays that can't beat another, and you're solving one" : null,
    skipLoss: sel?.oneOrder ? "With one order of the bag, whether it can lose is its result" : null,
    maxTime: sel?.oneOrder ? "One order of the bag is solved to the end, to explain it" : null,
  };
}

// A setting's description, or why the search won't use it.
const why = (description: string, reason: string | null) => (reason ? `Not used here: ${reason}.` : description);

export function PegSettingsModal({ opened, onClose, selection }: { opened: boolean; onClose: () => void; selection?: PegSelection | null }) {
  const saved = useApp((s) => s.pegSettings);
  const setPegSettings = useApp((s) => s.setPegSettings);
  const [st, setSt] = useState<PegSettings>(saved);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
  }, [opened, saved]);
  const set = (p: Partial<PegSettings>) => setSt(new PegSettings({ ...st, ...p }));
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");
  const off = unused(selection);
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
              description={why(
                "When solving every play: those leaving at most this many tiles in the bag. Each one left makes the search much slower",
                off.maxTilesLeft,
              )}
              disabled={!!off.maxTilesLeft}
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
              label="Skip your passes in later turns"
              description="In those later turns, try your pass only right after your opponent's. Faster when plays leave tiles in the bag; it can miss a pass that wins"
              checked={st.skipDeepPass}
              onChange={(e) => set({ skipDeepPass: e.currentTarget.checked })}
            />
            <Switch
              label="Iterative deepening"
              description={why(
                "Solve the whole pre-endgame at 1 ply, then 2, up to the depth: each pass ranks the plays for the next one's cutoffs, and a search stopped early answers with the last pass it finished. Off, it makes one pass at the full depth. Not used for one order of the bag",
                off.id,
              )}
              disabled={!!off.id}
              checked={!st.noID}
              onChange={(e) => set({ noID: !e.currentTarget.checked })}
            />
            <Switch
              label="Deepen each endgame"
              description="Search each endgame inside at 1 ply, then 2, up to the depth, rather than at the depth alone (as Macondo always did). The same results; it can be faster or slower"
              checked={st.endgameID}
              onChange={(e) => set({ endgameID: e.currentTarget.checked })}
            />
            <Switch
              label="Spread tiebreak"
              description={why("Between plays with as many sure wins, solve their endgames for the best spread (slower)", off.tiebreak)}
              disabled={!!off.tiebreak}
              checked={!st.noTiebreak}
              onChange={(e) => set({ noTiebreak: !e.currentTarget.checked })}
            />
            <Switch
              label="Stop plays that can't be best"
              description={why(
                "Much faster, when solving several plays. The plays it doesn't stop get the same results as without it; those it stops are marked cut off",
                off.cutoff,
              )}
              disabled={!!off.cutoff}
              checked={st.cutoff ?? true}
              onChange={(e) => set({ cutoff: e.currentTarget.checked })}
            />
            <Switch
              label="Stop a play at the first order it can lose"
              description={why("Faster, when all you want are the plays that can't lose", off.skipLoss)}
              disabled={!!off.skipLoss}
              checked={st.skipLoss}
              onChange={(e) => set({ skipLoss: e.currentTarget.checked })}
            />
          </Stack>
        </Fieldset>
        <Stack gap="md">
          <Fieldset legend="This search">
            <Stack gap="xs">
              <TextInput
                label="The opponent's tiles"
                description="Tiles you know are on their rack, for this search"
                placeholder="None known"
                value={st.oppRack}
                onChange={(e) => set({ oppRack: e.currentTarget.value.toUpperCase() })}
              />
            </Stack>
          </Fieldset>
          <Fieldset legend="When to stop">
            <Stack gap="xs">
              <NumberInput
                label="Time limit"
                description={why("Seconds: it answers with what it solved. Not used for one order of the bag", off.maxTime)}
                placeholder="None"
                min={0}
                disabled={!!off.maxTime}
                value={blank(st.maxTime)}
                onChange={(v) => set({ maxTime: num(v) })}
              />
            </Stack>
          </Fieldset>
        </Stack>
      </SimpleGrid>
      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(new PegSettings({ ...pegDefaults, oppRack: st.oppRack }))}>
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

export const pct = (p: PegPlay, n: number) => (n > 0 ? (100 * p.points) / n : 0);
// A spread, signed: +12, +0 (a tie), -7.
const signed = (n: number) => (n >= 0 ? `+${n}` : `${n}`);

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
        ? `Solving depth ${peg.depth + 1} of ${peg.plies} · best at depth ${peg.depth}: ${peg.best} (${peg.points} sure wins)${facts ? ` · ${facts}` : ""}`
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

// The plays shown while the search runs are a depth's before the last.
export function PrelimNote({ peg }: { peg: PegUpdate }) {
  return (
    <Text size="xs" c="dimmed">
      Results at depth {peg.depth} of {peg.plies}, while depth {peg.depth + 1} is solved: they can change.
    </Text>
  );
}

// How many plays the table shows before "show all".
const shownFirst = 30;

export function PegView({ peg }: { peg: PegUpdate }) {
  const selected = useApp((s) => s.selected);
  const exploreOpen = useApp((s) => s.exploreOpen);
  const { select, commitMove, openExplore } = useApp.getState();
  const [all, setAll] = useState(false);
  const plays = peg.plays ?? [];
  const shown = all ? plays : plays.filter((p, i) => i < shownFirst || p.pinned);
  return (
    <>
      <PegStatus peg={peg} />
      {peg.prelim && <PrelimNote peg={peg} />}
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        {plays.length > 0 && (
          <Table highlightOnHover verticalSpacing={3} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Play</Table.Th>
                <Table.Th ta="right">
                  <Tooltip label={`Orders of the bag the play is sure to win, a sure draw counting half. ${pegAssumes("you", "your opponent")}`} multiline maw={360}>
                    <span>Sure wins</span>
                  </Tooltip>
                </Table.Th>
                <Table.Th ta="right">Sure-win %</Table.Th>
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
                return (
                  <Fragment key={p.move.siu}>
                    <Table.Tr
                      onClick={() => {
                        select(on ? null : p.move);
                        // The panel, open, shows the play picked.
                        if (!on && exploreOpen) openExplore(p.move.siu);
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
                      ) : n === 0 ? (
                        <Table.Td colSpan={3} ta="right">
                          <Tooltip label="It leaves more tiles in the bag than the pre-endgame settings solve plays for">
                            <Text size="xs" c="dimmed">
                              not solved
                            </Text>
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
            Click a play to show it on the board; double-click it to play it. Explore, above, for the orders of the bag each play is sure to win and can lose.
          </Text>
        )}
      </ScrollArea>
    </>
  );
}

// The results of a play for an order of the bag. They assume the player
// solving plays their best from here, without knowing the order, and that
// the opponent replies as if they knew it (pegAssumes): a sure win wins
// whatever the reply, a sure draw at least ties, and "can lose" means a
// reply beats them, not that they must lose.
export const results = [
  { key: "win", label: "Sure wins", one: "Sure win", color: "green" },
  { key: "draw", label: "Sure draws", one: "Sure draw", color: "yellow" },
  { key: "loss", label: "Can lose", one: "Can lose", color: "red" },
] as const;

// What the results assume, for `me` (the player solving) and `them`.
export function pegAssumes(me: string, them: string) {
  const you = me === "you";
  const plays = you ? "play your" : "plays their";
  return `This assumes ${me} ${plays} best at every turn from here, not knowing the order of the bag, and that ${them} replies as if they knew it. A sure win or a sure draw holds only if ${me} ${plays} best; "can lose" means ${them} has a reply that beats ${me} even then, not that ${me} must lose.`;
}

// A record of sure wins, sure draws and orders it can lose, as
// "5 sure wins · 1 sure draw · 2 can lose", leaving out the zeros.
export function pegRecord(wins: number, draws: number, losses: number, sep = " · ") {
  return [
    wins ? `${wins} sure win${wins === 1 ? "" : "s"}` : "",
    draws ? `${draws} sure draw${draws === 1 ? "" : "s"}` : "",
    losses ? `${losses} can lose` : "",
  ]
    .filter(Boolean)
    .join(sep);
}

// A small tile, as on the rack.
export function Mini({ t, tone }: { t: string; tone?: string }) {
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        minWidth: 15,
        padding: "0 2px",
        boxSizing: "border-box",
        height: 17,
        borderRadius: 3,
        fontFamily: "monospace",
        fontWeight: 700,
        fontSize: 11,
        background: tone ?? "var(--mantine-color-default)",
        border: "1px solid var(--mantine-color-default-border)",
      }}
    >
      {tileFace(t)}
    </span>
  );
}

// tileList writes tiles as a list: E; E and T; E, T, and S ([CH] as CH).
export function tileList(tiles: string[]): string {
  const ts = tiles.map(tileFace);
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
export function Order({ o, color, on, onClick }: { o: PegOutcome; color: string; on: boolean; onClick: () => void }) {
  const ours = splitRack(o.ours);
  const then = splitRack(o.then);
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
// one won, drawn and lost. With onPick, clicking a tile picks it (again:
// none), to show only the orders that draw it.
export function ByTile({ play, picked, onPick }: { play: PegPlay; picked?: string | null; onPick?: (t: string | null) => void }) {
  return (
    <div>
      <Text size="xs" fw={700} c="dimmed" mb={2}>
        By the tile you draw
      </Text>
      <Group gap={10}>
        {play.tiles.map((t) => {
          const n = t.wins + t.draws + t.losses;
          const record = pegRecord(t.wins, t.draws, t.losses, ", ");
          const color = t.losses === 0 && t.draws === 0 ? "green" : t.wins === 0 && t.draws === 0 ? "red" : "yellow";
          return (
            <Tooltip
              key={t.tile}
              label={`Of the ${n} orders in which you draw ${t.tile === "?" ? "a blank" : `a ${tileFace(t.tile)}`}: ${record}${onPick ? (picked === t.tile ? ". Click to show every order." : ". Click to show only these.") : ""}`}
            >
              <Group
                gap={3}
                wrap="nowrap"
                onClick={onPick ? () => onPick(picked === t.tile ? null : t.tile) : undefined}
                style={{
                  cursor: onPick ? "pointer" : undefined,
                  padding: "1px 3px",
                  borderRadius: 4,
                  outline: picked === t.tile ? "1.5px solid var(--mantine-color-violet-filled)" : undefined,
                  opacity: picked && picked !== t.tile ? 0.45 : 1,
                }}
              >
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

// How one order of the bag plays out for the play: what each side holds and
// draws, the opponent's reply that decides it, our later turns, and (when
// the play empties the bag) the endgame. Clicking a move shows the moves up
// to it on the board.
export function Explanation({ play, draw, x, error }: { play: PegPlay; draw: string; x: PegExplanation | null; error: string | null }) {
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
  const verdict = (r: string) => (r === "win" ? `A sure win for ${me}` : r === "draw" ? `A sure draw for ${me}` : r === "loss" ? `${me} can lose` : r);
  const color = (r: string) => (r === "win" ? "green" : r === "draw" ? "yellow" : "red");
  return (
    <Stack gap={6}>
      <Group gap={6}>
        <Text size="sm" fw={700}>
          The bag in the order
        </Text>
        <Group gap={1}>
          {splitRack(draw).map((t, i) => (
            <Mini key={i} t={t} />
          ))}
        </Group>
        <Badge size="sm" variant="light" color={color(x.result)}>
          {verdict(x.result)}
        </Badge>
      </Group>
      <Text size="xs" c="dimmed">
        {pegAssumes(me, them)}
      </Text>
      <Text size="sm">
        1. {me} plays <Move label="play" />, holding {rack(x.rack)}; {them} holds {rack(x.oppRack)}.
      </Text>
      <Text size="sm">
        2. {me} draws, and holds {rack(x.drawn)}
        {x.bagAfter ? `, ${leaving(splitRack(x.bagAfter))}` : ", emptying the bag"}.
      </Text>
      {x.reply ? (
        <Text size="sm">
          3. A reply by {them} that {x.result === "draw" ? `holds ${me} to a tie` : `beats ${me}`}: <Move label="reply" /> (the first found of {x.tried} tried); they
          then hold {rack(x.oppRackThen)}
          {x.bagThen ? <>, the bag {rack(x.bagThen)}</> : ", the bag empty"}.
        </Text>
      ) : x.tried > 0 ? (
        <Text size="sm">
          3. None of {them}'s {x.tried} replies {x.result === "win" ? `stops ${me} from winning` : "changes the result"}.
        </Text>
      ) : null}
      {(x.later ?? []).map((l) => {
        // A later turn of ours with tiles still in the bag: we can't see
        // which of the unseen tiles are in it, so the play is the best over
        // every bag we can't rule out (each box one, the actual one solid),
        // and the eventuality's result is its result for the actual bag.
        const ords = l.orderings ?? [];
        const total = ords.reduce((n, o) => n + o.count, 0);
        const tally = (r: string) => ords.filter((o) => o.result === r).reduce((n, o) => n + o.count, 0);
        const wins = tally("win");
        const draws = tally("draw");
        const n = splitRack(l.bag).length;
        const play = l.best.move.move.trim();
        const actual = ords.find((o) => o.actual)?.result ?? l.verdict;
        const record =
          wins === total
            ? `a sure win in all ${total}`
            : wins === 0 && draws === 0
              ? `one that can lose in all ${total}`
              : `a sure win in ${wins}${draws > 0 ? ` and a sure draw in ${draws}` : ""} of the ${total}`;
        const verb = (r: string) => (r === "win" ? `${me} is sure to win` : r === "draw" ? `${me} is sure of a draw` : r === "loss" ? `${me} can lose` : r);
        const holds = (bag: string) => {
          const ts = splitRack(bag).map(tileFace);
          return ts.length === 1 ? `the ${ts[0]}` : `${ts.join(" then ")}, drawn in that order`;
        };
        return (
          <Stack key={l.depth} gap={2} pl={10}>
            <Text size="sm">
              {me}'s turn, {n} tile{n === 1 ? "" : "s"} still in the bag. {me} holds {rack(l.rack)} ({them}: {rack(l.oppRack)}; the bag: {rack(l.bag)}). They
              can't see {rack(l.unseen)}:{" "}
              {n === 1 ? "one of those is" : `${n} of those are`} in the bag and the rest are on {them}'s rack, and they can't know which. Over every
              possibility, their best play is <Move label={`later ${l.depth}`} />, {record}. Here the bag holds {holds(l.bag)}, and {verb(actual)}.
            </Text>
            <Text size="xs" c="dimmed" pl={10}>
              If the bag held:
            </Text>
            <Group gap={4} pl={10}>
              {ords.map((o, i) => (
                <Tooltip
                  key={i}
                  label={
                    o.actual
                      ? `What the bag actually holds${n > 1 ? ", in drawing order" : ""}: after ${play}, ${verb(o.result)}`
                      : `If the bag held ${holds(o.bag)}${o.count > 1 ? ` (${o.count} of the ${total} possibilities)` : ""}: after ${play}, ${verb(o.result)}`
                  }
                >
                  <Group gap={1} p={2} style={{ borderRadius: 4, border: `1px ${o.actual ? "solid" : "dashed"} var(--mantine-color-${color(o.result)}-filled)` }}>
                    {splitRack(o.bag).map((t, j) => (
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
        );
      })}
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
  return `#${k + 1} of ${plays.length} · ${p.points}/${n} sure wins (${pct(p, n).toFixed(1)}%)`;
}

export function usePegShown(): PegUpdate | null {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const peg = useApp((s) => s.peg);
  if (!game || !peg || peg.line !== game.line || peg.turn !== turn) return null;
  return peg;
}

