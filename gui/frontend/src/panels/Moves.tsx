import { Button, Group, ScrollArea, Stack, Table, Text } from "@mantine/core";
import { useApp } from "../store";

// The engine's moves for the position shown, best first by static equity.
// Clicking one shows it on the board, to submit there (or with Enter);
// double-clicking one plays it.
export function Moves() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const moves = useApp((s) => s.moves);
  const movesTurn = useApp((s) => s.movesTurn);
  const selected = useApp((s) => s.selected);
  const select = useApp((s) => s.select);
  const commitMove = useApp((s) => s.commitMove);
  const gen = useApp((s) => s.genMoves);
  const busy = useApp((s) => s.busy);
  const pos = game.positions[turn];
  if (movesTurn !== turn) {
    return (
      <Stack align="center" mt="sm" gap="xs">
        <Button onClick={gen} loading={busy !== null} disabled={!pos.rack || !pos.playing}>
          Generate moves
        </Button>
        <Text size="sm" c="dimmed">
          {pos.rack ? `For ${game.players[pos.onTurn]}'s ${pos.rack}` : "The record doesn't say this player's rack."}
        </Text>
      </Stack>
    );
  }
  return (
    <ScrollArea h="100%">
      <Table highlightOnHover verticalSpacing={4} fz="sm">
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Move</Table.Th>
            <Table.Th>Leave</Table.Th>
            <Table.Th ta="right">Score</Table.Th>
            <Table.Th ta="right">Equity</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {moves.map((m, i) => (
            <Table.Tr
              key={i}
              onClick={() => select(selected === i ? null : i)}
              onDoubleClick={() => commitMove(i)}
              bg={selected === i ? "var(--mantine-color-teal-light)" : undefined}
              style={{ cursor: "pointer" }}
            >
              <Table.Td ff="monospace" fw={m.bingo ? 700 : undefined}>
                {m.move}
              </Table.Td>
              <Table.Td ff="monospace">{m.leave}</Table.Td>
              <Table.Td ta="right">{m.score}</Table.Td>
              <Table.Td ta="right">{m.equity.toFixed(1)}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      <Group justify="center" my="xs">
        <Text size="xs" c="dimmed">
          {moves.length} best by static equity
        </Text>
      </Group>
    </ScrollArea>
  );
}
