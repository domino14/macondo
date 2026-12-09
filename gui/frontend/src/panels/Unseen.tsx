import { Group, Text } from "@mantine/core";
import { useApp } from "../store";
import { guide } from "../guide/targets";
import { tileFace } from "../tiles";

// The tiles not on the board or the rack on turn: the bag and the
// opponent's rack.
export function Unseen() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const pos = game.positions[turn];
  const total = Object.values(pos.unseen).reduce((a: number, b) => a + (b ?? 0), 0);
  return (
    <div {...guide("unseen")}>
      <Text size="xs" c="dimmed" mb={4}>
        Unseen: {total} ({pos.inBag} in the bag)
      </Text>
      <Group gap={6}>
        {game.alphabet
          .filter((a) => pos.unseen[a.letter])
          .map((a) => (
            <Text key={a.letter} ff="monospace" size="sm">
              {tileFace(a.letter).repeat(pos.unseen[a.letter] ?? 0)}
            </Text>
          ))}
      </Group>
    </div>
  );
}
