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

// Replacing a game with changes not saved (loading another, a file opened
// with the app, a new game): the app asks first (askReplace), to save it
// as a GCG, drop the changes, or keep it.
export function ReplaceModal() {
  const game = useApp((s) => s.game);
  const replacing = useApp((s) => s.replacing);
  const [line, setLine] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!replacing) return;
    setError(null);
    setLine(useApp.getState().game?.line ?? 0);
  }, [replacing]);
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      // "" when the save dialog was cancelled: ask again.
      if (await useApp.getState().exportGCG(line)) replacing?.answer(true);
      else setError(useApp.getState().error);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal opened={!!replacing} onClose={() => replacing?.answer(false)} centered title={replacing?.what ? "Open another game?" : "Start a new game?"} zIndex={400}>
      <Text size="sm">
        The game has changes that aren't saved. Save it as a GCG before {replacing?.what ? <>opening {sourceLabel(replacing.what)}</> : "starting a new one"}?
      </Text>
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
        <Button variant="default" onClick={() => replacing?.answer(false)} disabled={busy}>
          Cancel
        </Button>
        <Button variant="light" color="red" onClick={() => replacing?.answer(true)} disabled={busy}>
          Don't save
        </Button>
        <Button onClick={save} loading={busy} data-autofocus>
          Save…
        </Button>
      </Group>
    </Modal>
  );
}

// sourceLabel names a game's source for the user: a file by its name, the
// guide's examples as such, anything else (a URL, woog:<id>) as it is.
function sourceLabel(source: string): string {
  if (source.startsWith("example:")) return "the example";
  const name = source.split(/[\\/]/).pop();
  return /\.(gcg|cgp)$/i.test(source) && name ? name : source;
}
