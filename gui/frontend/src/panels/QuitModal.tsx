import { useEffect, useState } from "react";
import { Button, Group, Modal, Text } from "@mantine/core";
import { Events } from "@wailsio/runtime";
import { ConfirmQuit } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { savedAs, useApp } from "../store";
import { LineToSave } from "./SaveLine";
import { fileName, savesInBrowser } from "../phone";

// Quitting with changes not saved: the app asks before it closes, to save
// the game as a GCG first, quit without saving it, or stay. A game with
// variations is saved from the line picked (a GCG holds one); one saved
// as a GCG before, to that file, its line.
export function QuitModal() {
  const game = useApp((s) => s.game);
  // The GCG file it was saved as, and the line saved there ("" if none).
  const savedFile = useApp((s) => savedAs(s)?.file ?? "");
  const savedLine = useApp((s) => savedAs(s)?.line ?? 0);
  const [opened, setOpened] = useState(false);
  const [line, setLine] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(
    () =>
      Events.On(ConfirmQuit, () => {
        // The app quits without asking, keeping the game, if the page
        // doesn't say it's asking (quit.go).
        GameService.QuitAsked();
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
      if (await useApp.getState().saveGame(savedFile ? savedLine : line)) await GameService.Quit();
      else setError(useApp.getState().error);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal opened={opened} onClose={() => setOpened(false)} centered title="Quit Macondo?">
      <Text size="sm">
        The game has changes that aren't saved. Save it {savedFile ? <>to {fileName(savedFile)}</> : "as a GCG"} before quitting?
      </Text>
      {!savedFile && game && (game.lines ?? []).length > 1 && (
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
          {savedFile ? "Save" : "Save…"}
        </Button>
      </Group>
    </Modal>
  );
}

// Replacing a game with changes not saved (loading another, a file opened
// with the app, a new game, a saved game reopened): the app asks first
// (askReplace), to save it (saveGame: a line as a GCG, or in a browser all
// of it), drop the changes, or keep it.
export function ReplaceModal() {
  const game = useApp((s) => s.game);
  // On the desktop, the GCG file it was saved as and its line ("" if none).
  const savedFile = useApp((s) => (savesInBrowser ? "" : (savedAs(s)?.file ?? "")));
  const savedLine = useApp((s) => savedAs(s)?.line ?? 0);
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
      if (await useApp.getState().saveGame(savedFile ? savedLine : line)) replacing?.answer(true);
      else setError(useApp.getState().error);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal opened={!!replacing} onClose={() => replacing?.answer(false)} centered title={replacing?.what ? "Open another game?" : "Start a new game?"} zIndex={400}>
      <Text size="sm">
        The game has changes that aren't saved. Save it{savesInBrowser ? "" : savedFile ? ` to ${fileName(savedFile)}` : " as a GCG"} before{" "}
        {replacing?.what ? <>opening {sourceLabel(replacing.what)}</> : "starting a new one"}?
      </Text>
      {/* A GCG has a line of the game; the browser keeps them all. */}
      {!savesInBrowser && !savedFile && game && (game.lines ?? []).length > 1 && (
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
          {savesInBrowser || savedFile ? "Save" : "Save…"}
        </Button>
      </Group>
    </Modal>
  );
}

// RackCutModal asks before a rack set at a move it doesn't fit (the tiles
// played there, or those drawn and played after) cuts the game there,
// deleting that move and those after it: a typo would lose them.
export function RackCutModal() {
  const cutting = useApp((s) => s.cutting);
  const after = cutting ? cutting.moves - 1 : 0;
  return (
    <Modal opened={!!cutting} onClose={() => cutting?.answer(false)} centered title="Delete the moves from here?" zIndex={400}>
      {cutting && (
        <Text size="sm">
          <b>{cutting.rack}</b> doesn't fit <span style={{ fontFamily: "monospace" }}>{cutting.move}</span>, played here
          {after > 0 ? ", or the moves after it" : ""}. Setting it ends the game here, deleting {cutting.move}
          {after > 0 ? ` and the ${after} move${after > 1 ? "s" : ""} after it` : ""}.
        </Text>
      )}
      <Group justify="flex-end" gap="xs" mt="md">
        <Button variant="default" onClick={() => cutting?.answer(false)} data-autofocus>
          Cancel
        </Button>
        <Button color="red" onClick={() => cutting?.answer(true)}>
          Set it and delete {cutting?.moves === 1 ? "the move" : `${cutting?.moves} moves`}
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
