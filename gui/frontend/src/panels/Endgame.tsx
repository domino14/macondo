import { Fragment, useEffect, useState } from "react";
import { Alert, Badge, Button, Divider, Fieldset, Group, Loader, Modal, NumberInput, ScrollArea, SimpleGrid, Stack, Switch, Table, Text } from "@mantine/core";
import { IconAlertTriangle, IconCircleCheckFilled, IconPlayerStopFilled } from "@tabler/icons-react";
import { EndgameSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { EndgameLine, EndgameUpdate, Tile } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { useGrowing } from "./VirtualRows";
import { MoveCells, MoveHeader } from "./MoveCells";

// The endgame: the engine's search of a position with the bag empty,
// shown as it deepens (the best line at each depth it finishes), then its
// answer: the value of the best first move (the spread it makes from
// here, exact or estimated), the line, and the other first moves asked
// for. Clicking a move of a line shows the line up to it on the board.

export function EndgameSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.endgameSettings);
  const setEndgameSettings = useApp((s) => s.setEndgameSettings);
  const [st, setSt] = useState<EndgameSettings>(saved);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
  }, [opened, saved]);
  const set = (p: Partial<EndgameSettings>) => setSt(new EndgameSettings({ ...st, ...p }));
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");
  return (
    <Modal opened={opened} onClose={onClose} title="Endgame settings" size="lg" centered>
      <SimpleGrid cols={2} spacing="md">
        <Fieldset legend="Solving">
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
              description="Each solved on its own"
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
              label="Iterative deepening"
              description="Solve a ply deeper at a time: each depth orders the moves for the next, it stops once the answer is exact, and a solve stopped early answers with the last depth it finished. Off, it solves the full depth at once"
              checked={!st.noID}
              onChange={(e) => set({ noID: !e.currentTarget.checked })}
            />
            {/* Without deepening a deep search can run long; at 4 plies or
                fewer it's quick either way. */}
            {st.noID && st.plies > 4 && (
              <Alert color="yellow" p="xs" icon={<IconAlertTriangle size={16} />}>
                Without it, the solver goes straight to {st.plies} plies, rather than finding the answer at fewer plies first and stopping once
                it's exact, so it can take far longer. Set a lower endgame depth, or turn iterative deepening back on.
              </Alert>
            )}
            <Switch
              label="Solve the move played here"
              description="When the game has a move made here, solve it too and compare it with the best, as a game's analysis does"
              checked={st.solvePlayed}
              onChange={(e) => set({ solvePlayed: e.currentTarget.checked })}
            />
            <Switch
              label="Estimate past the depth"
              description="Value lines that don't end in time by playing them out greedily"
              checked={st.estimate}
              onChange={(e) => set({ estimate: e.currentTarget.checked })}
            />
          </Stack>
        </Fieldset>
        <Fieldset legend="When to stop">
          <Stack gap="xs">
            <NumberInput
              label="Time limit"
              description="Seconds: it answers with the best it found"
              placeholder="None"
              min={0}
              value={blank(st.maxTime)}
              onChange={(v) => set({ maxTime: num(v) })}
            />
          </Stack>
        </Fieldset>
      </SimpleGrid>
      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(new EndgameSettings(useApp.getState().defaults.endgame ?? {}))}>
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

// A spread, signed: +12, +0 (a tie), -7.
const signed = (n: number) => (n >= 0 ? `+${n}` : `${n}`);

// How a game ends, by its final spread.
const outcome = (final: number) => (final > 0 ? "wins" : final === 0 ? "ties" : "loses");

// How the game ends for the player on turn, in a badge: Win +12, Tie, Loss
// -8; without the number where the search looked only for a win.
function OutcomeBadge({ final, bySpread }: { final: number; bySpread: boolean }) {
  const [color, label] = final > 0 ? ["green", "Win"] : final === 0 ? ["orange", "Tie"] : ["red", "Loss"];
  return (
    <Badge variant="filled" color={color} size="lg">
      {label}
      {bySpread && final !== 0 ? ` ${signed(final)}` : ""}
    </Badge>
  );
}

// A line's value as shown: the spread it makes from here; or, where the
// search looked only for a win, how the game ends on it. Its spread is then
// only a bound (a win proven ends ahead by at least so much, a loss behind
// by at least so much), which would read as a spread it isn't.
const lineValue = (eg: EndgameUpdate, l: EndgameLine) => (eg.firstWin ? outcome(eg.spread + l.spread) : signed(l.spread));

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
    [color, icon, text] = ["red", <IconAlertTriangle size={14} />, `Solving failed: ${eg.error}`];
  } else if (eg.running) {
    [color, icon, text] = [
      "blue",
      <Loader size={12} color="blue" />,
      best
        ? `Solving · depth ${best.depth}: ${best.steps[0]?.move.move.trim()} ${lineValue(eg, best)}${facts ? ` · ${facts}` : ""}`
        : eg.nodes === 0 && eg.ms > 0
          ? `Preparing to solve (its table)… · ${secs.toFixed(0)} s`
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
  // The move made here in the game, solved too (the setting's): the best,
  // or one of the others, shown on its own.
  const played = eg.best?.played ? null : (eg.others.find((l) => l.played) ?? null);
  const others = eg.others.filter((l) => !l.played);
  return (
    <>
      <EndgameStatus eg={eg} />
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        {eg.best && (
          <Stack gap="sm">
            <Group gap="xs" mt={4}>
              {/* Gray: its number is the spread it makes from here, not who wins. */}
              <Badge variant="light" color="gray" size="lg">
                {eg.best.steps[0]?.move.move.trim()}
                {eg.firstWin ? "" : ` ${signed(eg.best.spread)}`}
              </Badge>
              <OutcomeBadge final={eg.spread + eg.best.spread} bySpread={!eg.firstWin} />
              <Text size="sm" c="dimmed">
                for {me}
                {eg.firstWin ? ": the solver looked only for a win, so not by how much" : ""}
                {eg.best.exact ? "" : " (estimated)"}
              </Text>
              {eg.best.played && (
                <Badge variant="light" color="violet" size="sm">
                  played here
                </Badge>
              )}
            </Group>
            <LineTable line={eg.best} me={me} them={them} />
            {played && (
              <div>
                <Text size="xs" fw={700} c="dimmed" mb={2}>
                  The move played here
                </Text>
                <Text size="sm" mb={2}>
                  {versusBest(played, eg.best, eg.spread, eg.firstWin)}
                </Text>
                <OtherMoves lines={[played]} eg={eg} me={me} them={them} />
              </div>
            )}
            {others.length > 0 && (
              <div>
                <Text size="xs" fw={700} c="dimmed" mb={2}>
                  Other first moves
                </Text>
                <OtherMoves lines={others} eg={eg} me={me} them={them} />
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

// How the move played does beside the best line, as a game's analysis
// grades it: the points it gives up, and a win (or tie) it throws away; or,
// where the best line is an estimate, the points it does better. A search
// for a win alone says only how each ends.
function versusBest(played: EndgameLine, best: EndgameLine, spreadNow: number, firstWin: boolean): string {
  if (firstWin) {
    const p = outcome(spreadNow + played.spread);
    const b = outcome(spreadNow + best.spread);
    const est = played.exact && best.exact ? "" : " (estimated)";
    return p === b ? `It ${p} too: by how much wasn't solved${est}.` : `It ${p}, where the best line ${b}${est}.`;
  }
  const lost = best.spread - played.spread;
  const pts = (n: number) => `${n} point${n === 1 ? "" : "s"}`;
  if (lost === 0) return "As good as the best.";
  if (lost < 0) return `${pts(-lost)} better than the best line the solver found, which is an estimate: a deeper solve may find better.`;
  const endBest = spreadNow + best.spread;
  const endPlayed = spreadNow + played.spread;
  const thrown =
    endBest > 0 && endPlayed <= 0
      ? `, turning a win into a ${endPlayed === 0 ? "tie" : "loss"}`
      : endBest === 0 && endPlayed < 0
        ? ", turning a tie into a loss"
        : "";
  return `${pts(lost)} worse than the best${thrown}${played.exact && best.exact ? "" : " (estimated)"}.`;
}

// A line's moves up to one, as shown on the board: the player on turn's,
// and the opponent's.
function upTo(line: EndgameLine, k: number): { mine: Tile[]; theirs: Tile[] } {
  const mine: Tile[] = [];
  const theirs: Tile[] = [];
  line.steps.slice(0, k + 1).forEach((s) => (s.player === 0 ? mine : theirs).push(...(s.move.tiles ?? [])));
  return { mine, theirs };
}

// A line's moves, a row each; clicked, the line up to the move is shown on
// the board, and its first move picked. Also a game analysis's endgame
// turns' (fz "xs", in its report).
export function LineTable({ line, me, them, fz = "sm" }: { line: EndgameLine; me: string; them: string; fz?: "xs" | "sm" }) {
  const showLine = useApp((s) => s.showLine);
  const select = useApp((s) => s.select);
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => () => showLine(null), []);
  // Shown up to a move, the line's first move is picked, to submit.
  const toggle = (k: number) => {
    const off = shown === k;
    setShown(off ? null : k);
    // A move the report couldn't read on the board has nothing to pick.
    if (line.steps[0].move.siu) select(off ? null : line.steps[0].move);
    showLine(off ? null : upTo(line, k));
  };
  return (
    <Table highlightOnHover verticalSpacing={fz === "xs" ? 1 : 3} horizontalSpacing={6} fz={fz} style={{ whiteSpace: "nowrap" }}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>#</Table.Th>
          <Table.Th>Whose</Table.Th>
          <MoveHeader />
          <Table.Th ta="right">Score</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {line.steps.map((s, k) => (
          <Fragment key={k}>
            {/* The search's depth: the moves below it are its estimate. */}
            {!s.searched && (k === 0 || line.steps[k - 1].searched) && (
              <Table.Tr>
                <Table.Td colSpan={5} py={2}>
                  <Divider
                    variant="dashed"
                    labelPosition="center"
                    label={
                      <Text size="xs" c="dimmed">
                        estimated past the depth solved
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
              <MoveCells move={s.move.move} />
              <Table.Td ta="right">{s.move.score}</Table.Td>
            </Table.Tr>
          </Fragment>
        ))}
      </Table.Tbody>
      {line.steps.some((s) => !s.searched) && (
        <Table.Caption>
          <Text size="xs" c="dimmed">
            Below the line, faded: past the depth solved, its estimate of how the game ends.
          </Text>
        </Table.Caption>
      )}
    </Table>
  );
}

function OtherMoves({ lines, eg, me, them }: { lines: EndgameLine[]; eg: EndgameUpdate; me: string; them: string }) {
  const [open, setOpen] = useState<number | null>(null);
  // Drawn a hundred at a time, as they're scrolled to: there can be many.
  const [n, more] = useGrowing<HTMLDivElement>(lines.length, 100);
  return (
    <Stack gap={2}>
      {lines.slice(0, n).map((l, i) => (
        <div key={i}>
          <Group gap="xs" style={{ cursor: "pointer" }} onClick={() => setOpen(open === i ? null : i)}>
            <Text size="sm" ff="monospace">
              {l.steps[0]?.move.move.trim()}
            </Text>
            <Text size="sm">{lineValue(eg, l)}</Text>
            {!l.exact && (
              <Text size="xs" c="dimmed">
                estimated
              </Text>
            )}
          </Group>
          {open === i && <LineTable line={l} me={me} them={them} />}
        </div>
      ))}
      {n < lines.length && <div ref={more} style={{ height: 1 }} />}
    </Stack>
  );
}
