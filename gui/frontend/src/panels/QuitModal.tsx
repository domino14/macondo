import { useEffect, useState } from "react";
import { Button, Group, Modal, Text } from "@mantine/core";
import { Events } from "@wailsio/runtime";
import { ConfirmQuit } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { useApp } from "../store";
import { LineToSave } from "./SaveLine";

// Quitting with changes not saved: the app asks before it closes, to save
// the game as a GCG first, quit without saving it, or stay. A game with
// variations is saved from the line picked (a GCG holds one).
export function QuitModal() {
  const game = useApp((s) => s.game);
  const [opened, setOpened] = useState(false);
  const [line, setLine] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(
    () =>
      Events.On(ConfirmQuit, () => {
        setError(null);
        setLine(useApp.getState().game?.line ?? 0);
        setOpened(true);
      }),
    [],
  );
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      // "" when the save dialog was cancelled (or the line couldn't be
      // shown, said by the app): stay.
      if (await useApp.getState().exportGCG(line)) await GameService.Quit();
      else setError(useApp.getState().error);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal opened={opened} onClose={() => setOpened(false)} centered title="Quit Macondo?">
      <Text size="sm">The game has changes that aren't saved. Save it as a GCG before quitting?</Text>
      {game && (game.lines ?? []).length > 1 && (
        <div style={{ marginTop: 12 }}>
          <LineToSave game={game} value={line} onChange={setLine} />
        </div>
      )}
      {error && (
        <Text size="sm" c="red" mt="xs">
          {error}
        </Text>
      )}
      <Group justify="flex-end" gap="xs" mt="md">
        <Button variant="default" onClick={() => setOpened(false)} disabled={busy}>
          Cancel
        </Button>
        <Button variant="light" color="red" onClick={() => GameService.Quit()} disabled={busy}>
          Quit without saving
        </Button>
        <Button onClick={save} loading={busy} data-autofocus>
          Save…
        </Button>
      </Group>
    </Modal>
  );
}
