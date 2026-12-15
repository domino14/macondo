import { Alert, Button, Group, Select, Stack, Text } from "@mantine/core";
import { isPhone, isWeb } from "../phone";
import { MakeLexiconModal } from "./MakeLexicon";
import { useEffect, useState } from "react";
import { useApp } from "../store";

// The last error, over everything (the side panels too) at the top of the
// window, until closed. A GCG that couldn't be loaded for its tiles, not
// naming its lexicon, can be loaded as a lexicon they fit.
export function ErrorNotice() {
  const error = useApp((s) => s.error);
  const fit = useApp((s) => s.lexiconFit);
  const missing = useApp((s) => (!isWeb && s.lexiconMissing && s.lexiconMissing.error === s.error ? s.lexiconMissing : null));
  const [making, setMaking] = useState(false);
  // Made, the game is loaded again once its report is read.
  const [made, setMade] = useState(false);
  const busy = useApp((s) => s.busy);
  const { clearError, loadAs } = useApp.getState();
  const lexica = fit && fit.error === error ? fit.lexica : [];
  // The newest of the family with most of them (CSW24, RD29) first.
  const pick = fit && fit.error === error ? fit.pick || fit.lexica[0] : null;
  const [lexicon, setLexicon] = useState<string | null>(null);
  useEffect(() => setLexicon(pick), [pick, lexica.join(",")]);
  if (!error) return null;
  return (
    <div style={{ position: "fixed", ...(isPhone ? { bottom: 8 } : { top: 64 }), left: "50%", transform: "translateX(-50%)", width: "min(560px, calc(100vw - 32px))", zIndex: 400 }}>
      <Alert color="red" variant="filled" withCloseButton onClose={clearError} title={lexica.length ? "The game couldn't be loaded" : "Error"} styles={{ root: { boxShadow: "var(--mantine-shadow-lg)" } }}>
        <Stack gap="xs">
          <Text size="sm" style={{ wordBreak: "break-word" }}>
            {error}
          </Text>
          {missing && (
            <>
              <Text size="sm">
                Woogles doesn't publish {missing.lexicon}. If you have its word list, Macondo can make the lexicon from it on this computer.
              </Text>
              <Group gap="xs">
                <Button size="xs" color="white" c="red" onClick={() => setMaking(true)}>
                  Make {missing.lexicon} from a word list…
                </Button>
              </Group>
              <MakeLexiconModal
                opened={making}
                onClose={() => {
                  setMaking(false);
                  if (made) {
                    setMade(false);
                    loadAs(missing.source, "");
                  }
                }}
                name={missing.lexicon}
                onMade={(name) => setMade(name === missing.lexicon)}
              />
            </>
          )}
          {lexica.length > 0 && fit && (
            <>
              <Text size="sm">
                The GCG doesn't name its lexicon, and its tiles aren't those of {fit.default || "the default lexicon"}. They fit{" "}
                {lexica.length === 1 ? lexica[0] : lexica.join(", ")}.
              </Text>
              <Group gap="xs">
                {lexica.length > 1 && (
                  <Select size="xs" w={140} data={lexica} value={lexicon} onChange={setLexicon} allowDeselect={false} aria-label="Lexicon" comboboxProps={{ zIndex: 410 }} />
                )}
                <Button size="xs" color="white" c="red" disabled={!lexicon || !!busy} onClick={() => lexicon && loadAs(fit.source, lexicon)}>
                  Load it as {lexicon}
                </Button>
              </Group>
            </>
          )}
        </Stack>
      </Alert>
    </div>
  );
}

// The game loaded was read as the default lexicon, its GCG naming none,
// and its tiles fit others too (a CSW game would read as NWL23): said at
// the top of the window, until closed, to read it as another.
export function LexiconNotice() {
  const note = useApp((s) => s.lexiconNote);
  const error = useApp((s) => s.error);
  const busy = useApp((s) => s.busy);
  const { closeLexiconNote, loadAs } = useApp.getState();
  const others = note ? note.lexica.filter((l) => l !== note.lexicon) : [];
  const first = note ? (note.pick && note.pick !== note.lexicon ? note.pick : others[0]) : null;
  const [lexicon, setLexicon] = useState<string | null>(null);
  useEffect(() => setLexicon(first ?? null), [first, others.join(",")]);
  if (!note || error || !others.length) return null;
  return (
    <div style={{ position: "fixed", ...(isPhone ? { bottom: 8 } : { top: 64 }), left: "50%", transform: "translateX(-50%)", width: "min(560px, calc(100vw - 32px))", zIndex: 400 }}>
      {/* A light alert's tint is translucent, made to lie on the page:
          over the board it's laid on the page's color, to be read. */}
      <Alert
        color="yellow"
        withCloseButton
        onClose={closeLexiconNote}
        title={`Read as ${note.lexicon}`}
        styles={{
          root: {
            boxShadow: "var(--mantine-shadow-lg)",
            backgroundImage: "linear-gradient(var(--alert-bg), var(--alert-bg))",
            backgroundColor: "var(--mantine-color-body)",
          },
        }}
      >
        <Stack gap="xs">
          <Text size="sm">
            The GCG doesn't name its lexicon, so it was read as {note.lexicon}, the default. Its tiles fit {others.join(", ")} too: if it was
            played in another, read it as that one, or its words and the engine's plays are {note.lexicon}'s.
          </Text>
          <Group gap="xs">
            {others.length > 1 && (
              <Select size="xs" w={140} data={others} value={lexicon} onChange={setLexicon} allowDeselect={false} aria-label="Lexicon" comboboxProps={{ zIndex: 410 }} />
            )}
            <Button size="xs" variant="light" disabled={!lexicon || !!busy} onClick={() => lexicon && loadAs(note.source, lexicon)}>
              Read it as {lexicon}
            </Button>
          </Group>
        </Stack>
      </Alert>
    </div>
  );
}
