import { Fragment, useEffect, useState } from "react";
import { Badge, Button, Divider, Fieldset, Group, Loader, Modal, NumberInput, ScrollArea, Select, SimpleGrid, Stack, Switch, Table, Text } from "@mantine/core";
import { IconAlertTriangle, IconCircleCheckFilled, IconPlayerStopFilled } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { EndgameSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { EndgameLine, EndgameUpdate, Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { endgameDefaults } from "./endgameSettings";

// The endgame: the engine's search of a position with the bag empty,
// shown as it deepens (the best line at each depth it finishes), then its
// answer: the value of the best first move (the spread it makes from
// here, exact or estimated), the line, and the other first moves asked
// for. Clicking a move of a line shows the line up to it on the board.

export function EndgameSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.endgameSettings);
  const setEndgameSettings = useApp((s) => s.setEndgameSettings);
  const [st, setSt] = useState<EndgameSettings>(saved);
  const [cores, setCores] = useState(0);
  const [tables, setTables] = useState<{ sizes: number[]; default: number }>({ sizes: [], default: 0 });
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
    GameService.Cores().then(setCores);
    GameService.EndgameTableSizes().then((t) => setTables({ sizes: t.sizes ?? [], default: t.default }));
  }, [opened, saved]);
  const size = (mb: number) => (mb >= 1024 ? `${mb / 1024} GB` : `${mb} MB`);
  const set = (p: Partial<EndgameSettings>) => setSt(new EndgameSettings({ ...st, ...p }));
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");
  return (
    <Modal opened={opened} onClose={onClose} title="Endgame settings" size="lg" centered>
      <SimpleGrid cols={2} spacing="md">
        <Fieldset legend="The search">
          <Stack gap="xs">
            <NumberInput
              label="Plies"
              description="The most moves it looks ahead; it stops sooner once its answer is exact"
              min={1}
              max={100}
              value={st.plies}
              onChange={(v) => set({ plies: num(v) })}
            />
            <NumberInput
              label="Best first moves"
              description="Each from a search of its own"
              min={1}
              max={20}
              value={st.top}
              onChange={(v) => set({ top: num(v) || 1 })}
            />
            <Switch
              label="Only look for a win"
              description="Not the best spread: faster where there's a win"
              checked={st.firstWin}
              onChange={(e) => set({ firstWin: e.currentTarget.checked })}
            />
            <Switch
              label="Estimate past the depth"
              description="Value lines that don't end in time by playing them out greedily"
              checked={st.estimate !== false}
              onChange={(e) => set({ estimate: e.currentTarget.checked })}
            />
          </Stack>
        </Fieldset>
        <Fieldset legend="When to stop, and the machine">
          <Stack gap="xs">
            <NumberInput
              label="Time limit"
              description="Seconds: it answers with the best it found"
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
            <Select
              label="Table"
              description="Memory for positions the search has seen: bigger helps a hard endgame, and takes longer to clear before each search"
              data={[
                { value: "0", label: `Default (${size(tables.default || 1024)})` },
                ...tables.sizes.map((mb) => ({ value: String(mb), label: size(mb) })),
              ]}
              value={String(st.tableMB || 0)}
              onChange={(v) => v !== null && set({ tableMB: Number(v) })}
              allowDeselect={false}
            />
          </Stack>
        </Fieldset>
      </SimpleGrid>
      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(endgameDefaults)}>
          Restore defaults
        </Button>
        <Group gap="xs">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setEndgameSettings(st);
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

const signed = (n: number) => (n > 0 ? `+${n}` : `${n}`);

// How the search stands, in a light bar: running (blue: depth, time,
// speed, the best so far), done (green: exact or estimated), stopped, or
// failed.
export function EndgameStatus({ eg }: { eg: EndgameUpdate }) {
  const secs = eg.ms / 1000;
  const nps = eg.ms > 0 ? (eg.nodes * 1000) / eg.ms : 0;
  const speed = nps >= 1e6 ? `${(nps / 1e6).toFixed(1)}M nodes/s` : nps > 0 ? `${Math.round(nps / 1e3).toLocaleString()}k nodes/s` : "";
  const facts = [secs > 0 ? `${secs.toFixed(0)} s` : "", speed].filter(Boolean).join(" · ");
  const best = eg.best;
  let color: string, icon: React.ReactNode, text: string;
  if (eg.error) {
    [color, icon, text] = ["red", <IconAlertTriangle size={14} />, `The search failed: ${eg.error}`];
  } else if (eg.running) {
    [color, icon, text] = [
      "blue",
      <Loader size={12} color="blue" />,
      best
        ? `Solving · depth ${best.depth}: ${best.steps[0]?.move.move.trim()} ${signed(best.spread)}${facts ? ` · ${facts}` : ""}`
        : eg.nodes === 0 && eg.ms > 0
          ? `Preparing the search (its table)… · ${secs.toFixed(0)} s`
          : `Solving…${facts ? ` · ${facts}` : ""}`,
    ];
  } else if (!best) {
    [color, icon, text] = ["gray", <IconPlayerStopFilled size={12} />, "Stopped before it found a move"];
  } else if (best.exact) {
    [color, icon, text] = ["green", <IconCircleCheckFilled size={14} />, `Solved: exact, at depth ${best.depth}${facts ? ` · ${facts}` : ""}`];
  } else {
    // Not proven: stopped short of the plies asked for (its time limit, or
    // Stop), or at them with lines that didn't reach the game's end. Its
    // own line may end the game all the same.
    const estimated = best.steps.some((s) => !s.searched);
    const why =
      best.depth < eg.plies
        ? `Stopped at depth ${best.depth} of ${eg.plies}: the best so far, not proven`
        : `Done at depth ${best.depth}: not proven, as some lines didn't reach the game's end`;
    [color, icon, text] = [
      "yellow",
      <IconCircleCheckFilled size={14} />,
      `${why}${estimated ? "; its line is estimated past the depth" : ""}${facts ? ` · ${facts}` : ""}`,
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

export function EndgameView({ eg }: { eg: EndgameUpdate }) {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const pos = game.positions[turn];
  const me = game.players[pos.onTurn] ?? "You";
  const them = game.players[1 - pos.onTurn] ?? "The opponent";
  return (
    <>
      <EndgameStatus eg={eg} />
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        {eg.best && (
          <Stack gap="sm">
            <Group gap="xs" mt={4}>
              <Badge variant="light" size="lg">
                {eg.best.steps[0]?.move.move.trim()} {signed(eg.best.spread)}
              </Badge>
              <Text size="sm" c="dimmed">
                {me} ends {signed(eg.spread + eg.best.spread)}
                {eg.best.exact ? "" : " (estimated)"}
              </Text>
            </Group>
            <LineTable line={eg.best} me={me} them={them} />
            {eg.others.length > 0 && (
              <div>
                <Text size="xs" fw={700} c="dimmed" mb={2}>
                  Other first moves
                </Text>
                <OtherMoves lines={eg.others} me={me} them={them} />
              </div>
            )}
            <Text size="xs" c="dimmed">
              Click a move to see the line up to it on the board ({me}'s moves in purple, {them}'s in teal), and to submit its first move.
            </Text>
          </Stack>
        )}
      </ScrollArea>
    </>
  );
}

// A line's moves up to one, as shown on the board: the player on turn's,
// and the opponent's.
function upTo(line: EndgameLine, k: number): { mine: Tile[]; theirs: Tile[] } {
  const mine: Tile[] = [];
  const theirs: Tile[] = [];
  line.steps.slice(0, k + 1).forEach((s) => (s.player === 0 ? mine : theirs).push(...(s.move.tiles ?? [])));
  return { mine, theirs };
}

function LineTable({ line, me, them }: { line: EndgameLine; me: string; them: string }) {
  const showLine = useApp((s) => s.showLine);
  const select = useApp((s) => s.select);
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => () => showLine(null), []);
  // Shown up to a move, the line's first move is picked, to submit.
  const toggle = (k: number) => {
    const off = shown === k;
    setShown(off ? null : k);
    select(off ? null : line.steps[0].move);
    showLine(off ? null : upTo(line, k));
  };
  return (
    <Table highlightOnHover verticalSpacing={3} horizontalSpacing={6} fz="sm" style={{ whiteSpace: "nowrap" }}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>#</Table.Th>
          <Table.Th>Whose</Table.Th>
          <Table.Th>Move</Table.Th>
          <Table.Th ta="right">Score</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {line.steps.map((s, k) => (
          <Fragment key={k}>
            {/* The search's depth: the moves below it are its estimate. */}
            {!s.searched && (k === 0 || line.steps[k - 1].searched) && (
              <Table.Tr>
                <Table.Td colSpan={4} py={2}>
                  <Divider
                    variant="dashed"
                    labelPosition="center"
                    label={
                      <Text size="xs" c="dimmed">
                        estimated past the search's depth
                      </Text>
                    }
                  />
                </Table.Td>
              </Table.Tr>
            )}
            <Table.Tr
              onClick={() => toggle(k)}
              bg={shown !== null && k <= shown ? (s.player === 0 ? "var(--mantine-color-violet-light)" : "var(--mantine-color-teal-light)") : undefined}
              style={{ cursor: "pointer", opacity: s.searched ? 1 : 0.6 }}
            >
              <Table.Td c="dimmed">{k + 1}</Table.Td>
              <Table.Td>{s.player === 0 ? me : them}</Table.Td>
              <Table.Td ff="monospace">{s.move.move.trim()}</Table.Td>
              <Table.Td ta="right">{s.move.score}</Table.Td>
            </Table.Tr>
          </Fragment>
        ))}
      </Table.Tbody>
      {line.steps.some((s) => !s.searched) && (
        <Table.Caption>
          <Text size="xs" c="dimmed">
            Below the line, faded: past the search's depth, its estimate of how the game ends.
          </Text>
        </Table.Caption>
      )}
    </Table>
  );
}

function OtherMoves({ lines, me, them }: { lines: EndgameLine[]; me: string; them: string }) {
  const [open, setOpen] = useState<number | null>(null);
  return (
    <Stack gap={2}>
      {lines.map((l, i) => (
        <div key={i}>
          <Group gap="xs" style={{ cursor: "pointer" }} onClick={() => setOpen(open === i ? null : i)}>
            <Text size="sm" ff="monospace">
              {l.steps[0]?.move.move.trim()}
            </Text>
            <Text size="sm">{signed(l.spread)}</Text>
            {!l.exact && (
              <Text size="xs" c="dimmed">
                estimated
              </Text>
            )}
          </Group>
          {open === i && <LineTable line={l} me={me} them={them} />}
        </div>
      ))}
    </Stack>
  );
}
