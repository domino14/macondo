import { useEffect, useState } from "react";
import { Button, Group, Modal, Text } from "@mantine/core";
import { Events } from "@wailsio/runtime";
import { ConfirmQuit } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";

// Quitting with changes not saved: the app asks before it closes, to save
// the game as a GCG first, quit without saving it, or stay.
export function QuitModal() {
  const [opened, setOpened] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(
    () =>
      Events.On(ConfirmQuit, () => {
        setError(null);
        setOpened(true);
      }),
    [],
  );
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      // "" when the save dialog was cancelled: stay.
      if (await GameService.ExportGCG()) await GameService.Quit();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal opened={opened} onClose={() => setOpened(false)} centered title="Quit Macondo?">
      <Text size="sm">The game has changes that aren't saved. Save it as a GCG before quitting?</Text>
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
