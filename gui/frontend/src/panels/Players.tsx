import { useState } from "react";
import { Button, Group, Paper, Popover, Stack, Switch, Text, TextInput, Tooltip } from "@mantine/core";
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
  // The bindings make a missing list an empty one.
  const written = pos.written?.length ? pos.written : null;
  return (
    <Stack gap={4}>
      <Group grow gap="xs">
        {game.players.map((name, i) => {
          const onTurn = (pos.playing || pos.waiting) && pos.onTurn === i;
          const differs = written && written[i] !== pos.scores[i];
          return (
            <Paper key={i} p="xs" withBorder style={{ borderColor: onTurn ? "var(--mantine-color-teal-6)" : undefined }}>
              <Stack gap={0}>
                <Name i={i} onTurn={onTurn} />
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

// A player's name; clicked, it can be changed.
function Name({ i, onTurn }: { i: number; onTurn: boolean }) {
  const game = useApp((s) => s.game)!;
  const setPlayers = useApp((s) => s.setPlayers);
  const busy = useApp((s) => s.busy);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const save = async () => {
    const names = [...game.players];
    names[i] = name;
    await setPlayers(names);
    setOpen(false);
  };
  return (
    <Popover opened={open} onChange={setOpen} position="bottom-start" withArrow>
      <Popover.Target>
        <Tooltip label="Click to rename" openDelay={600}>
          <Text
            size="sm"
            fw={onTurn ? 700 : 400}
            truncate
            style={{ cursor: "pointer" }}
            onClick={() => {
              setName(game.players[i]);
              setOpen((o) => !o);
            }}
          >
            {game.players[i]}
          </Text>
        </Tooltip>
      </Popover.Target>
      <Popover.Dropdown>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (name.trim()) save();
          }}
        >
          <Group gap={6} wrap="nowrap">
            <TextInput size="xs" w={180} autoFocus aria-label="Name" value={name} onChange={(e) => setName(e.currentTarget.value)} onKeyDown={(e) => e.stopPropagation()} />
            <Button size="xs" type="submit" disabled={!!busy || !name.trim() || name.trim() === game.players[i]}>
              Rename
            </Button>
          </Group>
        </form>
      </Popover.Dropdown>
    </Popover>
  );
}
