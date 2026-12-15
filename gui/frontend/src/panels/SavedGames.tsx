import { useEffect, useState } from "react";
import { Alert, Button, Group, Loader, Table, Text } from "@mantine/core";
import { IconTrash } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { SavedGame } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { mod } from "../phone";

// The games saved in this browser (the board's Save: gui/saved.go), the
// last saved first: each to reopen, with all its lines and notes, or to
// delete.

const when = (ms: number) => new Date(ms).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

/** A saved game as a source to load (gui/saved.go's savedPrefix). */
export const savedSource = (g: SavedGame) => `saved:${g.id}`;

/** A saved game's name: its players. */
export const savedLabel = (g: SavedGame) => `${g.players[0] || "?"} vs. ${g.players[1] || "?"}`;

export function SavedGames() {
  const [games, setGames] = useState<SavedGame[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fresh, setFresh] = useState(0);
  useEffect(() => {
    GameService.SavedGames()
      .then((g) => {
        setGames(g ?? []);
        setError(null);
      })
      .catch((e) => setError(String(e?.message ?? e)));
  }, [fresh]);
  const remove = (g: SavedGame) =>
    GameService.DeleteSavedGame(g.id)
      .then(() => setFresh((f) => f + 1))
      .catch((e) => setError(String(e?.message ?? e)));

  if (error) return <Alert color="red">{error}</Alert>;
  if (!games) return <Loader size="sm" />;
  if (!games.length)
    return (
      <Text size="sm" c="dimmed">
        No games saved in this browser yet. Save one (the floppy disk, or {mod}S) and it's here, with all its lines and notes, until you delete it
        or this browser's data is cleared. Download as GCG keeps a copy elsewhere.
      </Text>
    );
  return (
    <Table fz="sm" verticalSpacing={4} highlightOnHover>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Game</Table.Th>
          <Table.Th>Lexicon</Table.Th>
          <Table.Th ta="right">Moves</Table.Th>
          <Table.Th>Saved</Table.Th>
          <Table.Th />
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {games.map((g) => (
          <Table.Tr key={g.id}>
            <Table.Td>
              <Text size="sm">{savedLabel(g)}</Text>
              {g.lines > 1 && (
                <Text size="xs" c="dimmed">
                  {g.lines - 1} other line{g.lines > 2 ? "s" : ""}
                </Text>
              )}
            </Table.Td>
            <Table.Td>{g.lexicon}</Table.Td>
            <Table.Td ta="right">{g.events}</Table.Td>
            <Table.Td style={{ whiteSpace: "nowrap" }}>{when(g.when)}</Table.Td>
            <Table.Td>
              <Group gap={4} wrap="nowrap" justify="flex-end">
                <Button size="compact-xs" variant="default" onClick={() => {
                    useApp.getState().openLibrary(false);
                    useApp.getState().load(savedSource(g));
                  }}>
                  Open
                </Button>
                <Button size="compact-xs" variant="subtle" color="red" onClick={() => remove(g)} aria-label="Delete" leftSection={<IconTrash size={12} />}>
                  Delete
                </Button>
              </Group>
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}
