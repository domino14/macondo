import { ScrollArea, Table, Text } from "@mantine/core";
import type { ReactNode } from "react";
import { useEffect, useRef } from "react";
import { useApp } from "../store";

// The game's turns. Clicking one goes to the position before it: its
// board, the rack it was played from, and the move shown on the board, to
// look at or replace. The last row is the position after the last move.
export function Scorecard() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const setTurn = useApp((s) => s.setTurn);
  const current = useRef<HTMLTableRowElement>(null);
  const n = game.turns.length;
  const end = game.positions[n];
  // In braces: scrollIntoView may return a promise, which React would take
  // for the effect's cleanup.
  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest" });
  }, [turn]);
  return (
    <ScrollArea h="100%">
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
            <Row key={i} i={i} shown={turn === i} rowRef={current} onClick={() => setTurn(i)}>
              <Table.Td>
                <Text size="sm" truncate maw={90}>
                  {game.players[t.player]}
                </Text>
              </Table.Td>
              <Table.Td ff="monospace">{t.rack}</Table.Td>
              <Table.Td ff="monospace" fw={t.bingo ? 700 : undefined}>
                {t.move}
              </Table.Td>
              <Table.Td ta="right">{t.score}</Table.Td>
              <Table.Td ta="right">{t.cumulative}</Table.Td>
            </Row>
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
        </Table.Tbody>
      </Table>
    </ScrollArea>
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
