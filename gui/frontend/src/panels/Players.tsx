import { Group, Paper, Stack, Switch, Text, Tooltip } from "@mantine/core";
import { useApp } from "../store";

// The players and their totals here; where a play was written down wrong
// before here, the totals as written down too, and whether the searches
// start from those.
export function Players() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const asWritten = useApp((s) => s.scoresAsWritten);
  const setScoresAsWritten = useApp((s) => s.setScoresAsWritten);
  const pos = game.positions[turn];
  const written = pos.written;
  return (
    <Stack gap={4}>
      <Group grow gap="xs">
        {game.players.map((name, i) => {
          const onTurn = pos.playing && pos.onTurn === i;
          const differs = written && written[i] !== pos.scores[i];
          return (
            <Paper key={i} p="xs" withBorder style={{ borderColor: onTurn ? "var(--mantine-color-teal-6)" : undefined }}>
              <Stack gap={0}>
                <Text size="sm" fw={onTurn ? 700 : 400} truncate>
                  {name}
                </Text>
                <Group gap={6} align="baseline" wrap="nowrap">
                  <Text size="xl" fw={700}>
                    {pos.scores[i]}
                  </Text>
                  {differs && (
                    <Text size="sm" c={asWritten ? "orange" : "dimmed"}>
                      {written![i]} as written
                    </Text>
                  )}
                </Group>
              </Stack>
            </Paper>
          );
        })}
      </Group>
      {(written || asWritten) && (
        <Tooltip
          multiline
          w={300}
          label="Sims, reads, explanations, pre-endgames and endgames start from the totals as the players wrote them down, to judge what they did with the scores they believed. The record keeps the real scores; a game's analysis uses those."
        >
          <Switch
            size="xs"
            label="Search from the totals as written down"
            checked={asWritten}
            onChange={(e) => setScoresAsWritten(e.currentTarget.checked)}
          />
        </Tooltip>
      )}
    </Stack>
  );
}
