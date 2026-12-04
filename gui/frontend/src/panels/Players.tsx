import { Group, Paper, Stack, Text } from "@mantine/core";
import { useApp } from "../store";

export function Players() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const pos = game.positions[turn];
  return (
    <Group grow gap="xs">
      {game.players.map((name, i) => {
        const onTurn = pos.playing && pos.onTurn === i;
        return (
          <Paper key={i} p="xs" withBorder style={{ borderColor: onTurn ? "var(--mantine-color-teal-6)" : undefined }}>
            <Stack gap={0}>
              <Text size="sm" fw={onTurn ? 700 : 400} truncate>
                {name}
              </Text>
              <Text size="xl" fw={700}>
                {pos.scores[i]}
              </Text>
            </Stack>
          </Paper>
        );
      })}
    </Group>
  );
}
