import { useEffect, useState } from "react";
import { Anchor, Button, Modal, Stack, Text, Title } from "@mantine/core";
import { Browser } from "@wailsio/runtime";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import icon from "../../../build/appicon.svg";
import { AllNotesModal } from "./WhatsNew";
import { isPhone, isWeb } from "../phone";

// The app's About: its name, version, release notes and copyright. macOS
// has its own (the app menu's About, from Info.plist); this one is the
// app's on every system.
export function AboutModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const [version, setVersion] = useState("");
  const [notes, setNotes] = useState(false);
  useEffect(() => {
    if (opened) GameService.EngineInfo().then((i) => setVersion(i.app));
  }, [opened]);
  return (
    // A phone's dialogs fill the screen, with nothing beside them to tap
    // to close one: there it has a close button.
    <Modal opened={opened} onClose={onClose} centered size={isWeb ? "sm" : "xs"} withCloseButton={isPhone}>
      <Stack align="center" gap={4} py="sm">
        <img src={icon} alt="" width={72} height={72} />
        <Title order={3}>Macondo</Title>
        <Text size="sm" c="dimmed">
          Crossword game analysis
        </Text>
        {version && <Text size="sm">Version {version}</Text>}
        {/* In the browser: what Macondo is, and the app it comes from. */}
        {isWeb && (
          <Text size="xs" ta="center" my="xs">
            Macondo analyzes crossword games: it sims plays, solves endgames and pre-endgames, and reads the opponent's rack. This is Macondo in
            your browser. The desktop app is faster and does more (a library of analyzed games, explanations, value nets):{" "}
            <Anchor href="https://macondo.xword.club" target="_blank" rel="noopener">
              download it at macondo.xword.club
            </Anchor>
            .
          </Text>
        )}
        <Button size="compact-xs" variant="subtle" onClick={() => setNotes(true)}>
          Release notes
        </Button>
        <Button size="compact-xs" variant="subtle" onClick={() => Browser.OpenURL("https://github.com/domino14/macondo")}>
          Free software (GPL-3.0): the source
        </Button>
        <Text size="xs" c="dimmed" mt="sm">
          Copyright © 2014–{new Date().getFullYear()} César Del Solar
        </Text>
      </Stack>
      <AllNotesModal opened={notes} onClose={() => setNotes(false)} />
    </Modal>
  );
}
