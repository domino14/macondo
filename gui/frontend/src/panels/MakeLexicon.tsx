import { useEffect, useState } from "react";
import { Alert, Button, Code, Group, Modal, Stack, Text, TextInput } from "@mantine/core";
import { IconFileText } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { LexiconMade } from "../../bindings/github.com/domino14/macondo/gui/models";
import { isWeb } from "../phone";

// Making a lexicon Woogles doesn't publish (an older one, one under its
// own license) from a word list the user has: one word to a line, as
// lexicon files and word study programs write them, a definition after
// the word or marks around it left out. The engine makes its word graph
// on this computer, beside the others (in a browser, kept in the page's
// IndexedDB); nothing is sent anywhere. Opened for a game in a lexicon
// that isn't here (forGame), its name is the game's.

const message = (e: unknown) => String((e as { message?: string })?.message ?? e);

// A word list's file name as a lexicon's name: "TWL2014.txt" is TWL2014.
const nameOf = (path: string) =>
  (path.split(/[\\/]/).pop() ?? "")
    .replace(/\.[^.]*$/, "")
    .toUpperCase()
    .replace(/[^A-Z0-9_-]/g, "")
    .slice(0, 32);

const here = isWeb ? "in this browser" : "on this computer";

export function MakeLexiconModal({
  opened,
  onClose,
  onMade,
  name: asked,
  forGame = false,
}: {
  opened: boolean;
  onClose: () => void;
  onMade: (name: string) => void;
  name?: string;
  forGame?: boolean;
}) {
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [made, setMade] = useState<LexiconMade | null>(null);
  useEffect(() => {
    if (!opened) return;
    setPath("");
    setName(asked ?? "");
    setError(null);
    setMade(null);
  }, [opened, asked]);

  const pick = () =>
    GameService.OpenWordList()
      .then((p) => {
        if (!p) return;
        setPath(p);
        if (!name.trim()) setName(nameOf(p));
      })
      .catch((e) => setError(message(e)));
  const make = () => {
    setBusy(true);
    setError(null);
    setMade(null);
    GameService.MakeLexicon(name, path)
      .then((m) => {
        setMade(m);
        if (m) onMade(m.name);
      })
      .catch((e) => setError(message(e)))
      .finally(() => setBusy(false));
  };

  return (
    <Modal opened={opened} onClose={onClose} title={forGame ? `This game is in ${asked}` : "Make a lexicon from a word list"} size="lg">
      <Stack gap="sm">
        {forGame && (
          <Text size="sm" fw={500}>
            Woogles doesn't publish {asked}, and it isn't {here}. If you have its word list, Macondo can make the lexicon from it, and the game opens.
          </Text>
        )}
        <Text size="sm">
          {forGame ? "Pick" : "For a lexicon Woogles doesn't publish, such as an older one or one you have a license for: pick"} its word list, a text
          file with one word to a line. A definition after a word, and marks like # or + around it, are left out. Macondo makes the lexicon {here}; the
          list isn't sent anywhere.
        </Text>
        <Group gap="xs" wrap="nowrap" align="flex-end">
          <Button variant="default" leftSection={<IconFileText size={16} />} onClick={pick} disabled={busy}>
            Pick the word list…
          </Button>
          <Text size="sm" c={path ? undefined : "dimmed"} truncate style={{ flex: 1, minWidth: 0 }} title={path}>
            {path || "No list picked"}
          </Text>
        </Group>
        <TextInput
          label="The lexicon's name"
          description="What games name it, as in a GCG's #lexicon line: letters, digits, - and _"
          value={name}
          onChange={(e) => setName(e.currentTarget.value.toUpperCase())}
          maxLength={32}
          disabled={busy || forGame}
        />
        <Text size="xs" c="dimmed">
          English letters only, for now. Its plays are valued with the leave values of its family: CSW24's for a CSW or SOWPODS, NWL23's for a TWL,
          NWL, OSPD, OWL or WOW; a lexicon of another name, by score alone.
        </Text>
        {error && (
          <Alert color="red" p="xs">
            {error}
          </Alert>
        )}
        {made && (
          <Alert color={made.words > 0 ? "teal" : "orange"} p="xs" title={`${made.name}: ${made.words.toLocaleString()} words`}>
            <Text size="sm">
              From {made.lines.toLocaleString()} lines of the list
              {made.skipped > 0 ? `; ${made.skipped.toLocaleString()} weren't words in English letters, and were left out` : ""}.
            </Text>
            {made.examples.length > 0 && (
              <Code block mt={4}>
                {made.examples.join("\n")}
              </Code>
            )}
            {made.skipped > made.words && (
              <Text size="sm" mt={4} c="orange">
                Most lines weren't words: is this the list you meant?
              </Text>
            )}
          </Alert>
        )}
        <Group justify="flex-end">
          <Button variant="default" onClick={onClose}>
            {made ? (forGame ? "Open the game" : "Done") : "Cancel"}
          </Button>
          <Button onClick={make} loading={busy} disabled={!path || !name.trim()}>
            {made ? "Make it again" : "Make the lexicon"}
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}
