import { ActionIcon, Group, Menu, ScrollArea, Select, Stack, Table, Text, Tooltip } from "@mantine/core";
import { IconCornerDownRight, IconDots } from "@tabler/icons-react";
import { Fragment, useEffect, useMemo, useRef } from "react";
import type { ReactNode } from "react";
import type { GameView } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { mistakeColors } from "./LiveAnalysis";

// The game's turns. Clicking one goes to the position before it: its
// board, the rack it was played from, and the move shown on the board, to
// look at or replace. The last row is the position after the last move.
// Under a move, the moves other lines make there instead (variations, or
// the main line from a variation); clicking one goes to that line.
export function Scorecard() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const setTurn = useApp((s) => s.setTurn);
  const switchLine = useApp((s) => s.switchLine);
  const current = useRef<HTMLTableRowElement>(null);
  // The game's analysis, if it's of this line: each turn's mistake.
  const analysis = useApp((s) => s.analysis);
  const mistakes = useMemo(() => {
    const m = new Map<number, string>();
    if (analysis?.report && analysis.line === game.line) for (const t of analysis.report.turns ?? []) if (t.mistake) m.set(t.turn, t.mistake);
    return m;
  }, [analysis, game.line]);
  const n = game.turns.length;
  const end = game.positions[n];
  // In braces: scrollIntoView may return a promise, which React would take
  // for the effect's cleanup.
  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest" });
  }, [turn]);
  const branches = (i: number) =>
    (game.branches ?? [])
      .filter((b) => b.turn === i)
      .map((b) => (
        <Table.Tr key={`b${i}-${b.line}`} onClick={() => switchLine(b.line, i)} style={{ cursor: "pointer" }}>
          <Table.Td />
          <Table.Td colSpan={2}>
            <Group gap={4} wrap="nowrap">
              <IconCornerDownRight size={14} color="var(--mantine-color-dimmed)" />
              <Text size="xs" c="dimmed" truncate>
                {lineName(b.line)}
              </Text>
            </Group>
          </Table.Td>
          <Table.Td ff="monospace" c="dimmed">
            {b.move}
          </Table.Td>
          <Table.Td ta="right" c="dimmed">
            {b.score}
          </Table.Td>
          <Table.Td />
        </Table.Tr>
      ));
  return (
    <Stack h="100%" gap={4}>
      {(game.lines ?? []).length > 1 && <Lines game={game} turn={turn} />}
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        <Table highlightOnHover verticalSpacing={4} fz="sm">
          <Table.Thead>
            <Table.Tr>
              <Table.Th>#</Table.Th>
              <Table.Th>Player</Table.Th>
              <Table.Th>Rack</Table.Th>
              <Table.Th>Move</Table.Th>
              <Table.Th ta="right">Score</Table.Th>
              <Table.Th ta="right">Total</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {game.turns.map((t, i) => (
              <Fragment key={i}>
                <Row i={i} shown={turn === i} rowRef={current} onClick={() => setTurn(i)}>
                  <Table.Td>
                    <Text size="sm" truncate maw={90}>
                      {game.players[t.player]}
                    </Text>
                  </Table.Td>
                  <Table.Td ff="monospace">{t.rack}</Table.Td>
                  <Table.Td ff="monospace" fw={t.bingo ? 700 : undefined}>
                    <Group gap={4} wrap="nowrap">
                      {t.move}
                      {mistakes.has(i) && (
                        <Tooltip label={`A ${mistakes.get(i)!.toLowerCase()} mistake`}>
                          <span style={{ width: 8, height: 8, borderRadius: 4, flex: "none", background: `var(--mantine-color-${mistakeColors[mistakes.get(i)!]}-6)` }} />
                        </Tooltip>
                      )}
                    </Group>
                  </Table.Td>
                  <Table.Td ta="right">{t.score}</Table.Td>
                  <Table.Td ta="right">{t.cumulative}</Table.Td>
                </Row>
                {branches(i)}
              </Fragment>
            ))}
            <Row i={n} shown={turn === n} rowRef={current} onClick={() => setTurn(n)}>
              {end.playing ? (
                <>
                  <Table.Td>
                    <Text size="sm" truncate maw={90}>
                      {game.players[end.onTurn]}
                    </Text>
                  </Table.Td>
                  <Table.Td ff="monospace">{end.rack}</Table.Td>
                  <Table.Td colSpan={3}>
                    <Text size="sm" c="dimmed" fs="italic">
                      to play
                    </Text>
                  </Table.Td>
                </>
              ) : (
                <Table.Td colSpan={5}>
                  <Text size="sm" c="dimmed" fs="italic">
                    game over
                  </Text>
                </Table.Td>
              )}
            </Row>
            {branches(n)}
          </Table.Tbody>
        </Table>
      </ScrollArea>
    </Stack>
  );
}

const lineName = (id: number) => (id === 0 ? "Main line" : `Variation ${id}`);

// The line shown, to switch to another (at the move where it parts from
// this one), make it the main line, or delete it.
function Lines({ game, turn }: { game: GameView; turn: number }) {
  const { switchLine, promoteLine, deleteLine } = useApp.getState();
  const busy = useApp((s) => s.busy);
  const data = game.lines.map((l) => ({
    value: String(l.id),
    label: l.id === 0 ? "Main line" : `Variation ${l.id}: move ${l.parts + 1}, ${l.move}`,
  }));
  return (
    <Group gap="xs" wrap="nowrap" mt={4}>
      <Select
        size="xs"
        style={{ flex: 1 }}
        aria-label="Line"
        data={data}
        value={String(game.line)}
        allowDeselect={false}
        disabled={!!busy}
        onChange={(v) => {
          if (v === null) return;
          const id = Number(v);
          const b = game.branches.find((b) => b.line === id);
          switchLine(id, b ? b.turn : turn);
        }}
      />
      <Menu position="bottom-end" withinPortal>
        <Menu.Target>
          <ActionIcon variant="default" aria-label="Line actions" disabled={!!busy}>
            <IconDots size={16} />
          </ActionIcon>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item disabled={game.line === 0} onClick={() => promoteLine(game.line)}>
            Make this the main line
          </Menu.Item>
          <Menu.Item color="red" onClick={() => deleteLine(game.line)}>
            Delete this line
          </Menu.Item>
        </Menu.Dropdown>
      </Menu>
    </Group>
  );
}

function Row({
  i,
  shown,
  rowRef,
  onClick,
  children,
}: {
  i: number;
  shown: boolean;
  rowRef: React.RefObject<HTMLTableRowElement | null>;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <Table.Tr ref={shown ? rowRef : undefined} onClick={onClick} bg={shown ? "var(--mantine-color-teal-light)" : undefined} style={{ cursor: "pointer" }}>
      <Table.Td c="dimmed">{i + 1}</Table.Td>
      {children}
    </Table.Tr>
  );
}
