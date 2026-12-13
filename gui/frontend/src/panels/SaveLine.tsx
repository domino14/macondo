import { useEffect, useState } from "react";
import { Button, Group, Modal, Select, Text } from "@mantine/core";
import type { GameView } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";

// The game's lines, as a Select lists them: the main line, then each
// variation with the move where it parts from the main line.
export function lineOptions(game: GameView) {
  return (game.lines ?? []).map((l) => ({
    value: String(l.id),
    label: l.id === 0 ? "Main line" : `Variation ${l.id}: move ${l.parts + 1}, ${l.move}`,
  }));
}

// LineToSave is the choice of the line a GCG is saved from, in a game with
// variations: a GCG holds one line.
export function LineToSave({ game, value, onChange }: { game: GameView; value: number; onChange: (id: number) => void }) {
  return (
    <>
      <Text size="sm">
        A GCG holds one line of the game, and this game has {game.lines.length}. Pick the line to save; the others won't
        be in the file.
      </Text>
      <Select
        mt="xs"
        size="sm"
        aria-label="Line to save"
        data={lineOptions(game)}
        value={String(value)}
        allowDeselect={false}
        comboboxProps={{ withinPortal: true }}
        onChange={(v) => v !== null && onChange(Number(v))}
      />
    </>
  );
}

// SaveLineModal asks which line to save, where Save as GCG is asked of a
// game with variations. The line saved is then the one shown.
export function SaveLineModal() {
  const game = useApp((s) => s.game);
  const opened = useApp((s) => s.saveLineAsk);
  const [line, setLine] = useState(0);
  useEffect(() => {
    if (opened && game) setLine(game.line);
  }, [opened]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!game) return null;
  const close = () => useApp.setState({ saveLineAsk: false });
  return (
    <Modal opened={opened} onClose={close} centered title="Save which line?">
      <LineToSave game={game} value={line} onChange={setLine} />
      <Group justify="flex-end" gap="xs" mt="md">
        <Button variant="default" onClick={close}>
          Cancel
        </Button>
        <Button
          data-autofocus
          onClick={() => {
            close();
            useApp.getState().exportGCG(line);
          }}
        >
          Save…
        </Button>
      </Group>
    </Modal>
  );
}
