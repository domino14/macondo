import { ScrollArea, Table, Text } from "@mantine/core";
import { useEffect, useRef } from "react";
import { useApp } from "../store";

// The game's turns. Clicking one shows the board after it.
export function Scorecard() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const setTurn = useApp((s) => s.setTurn);
  const current = useRef<HTMLTableRowElement>(null);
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
          {game.turns.map((t, i) => {
            const shown = turn === i + 1;
            return (
              <Table.Tr
                key={i}
                ref={shown ? current : undefined}
                onClick={() => setTurn(i + 1)}
                bg={shown ? "var(--mantine-color-teal-light)" : undefined}
                style={{ cursor: "pointer" }}
              >
                <Table.Td c="dimmed">{i + 1}</Table.Td>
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
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
    </ScrollArea>
  );
}
