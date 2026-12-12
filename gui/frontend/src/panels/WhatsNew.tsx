import { useEffect, useMemo, useState } from "react";
import { ActionIcon, Button, Divider, Modal, ScrollArea, Stack, Text, Title, Tooltip } from "@mantine/core";
import { IconSparkles } from "@tabler/icons-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { type Release, compare, isRelease, since } from "../changelog";
import { releases } from "../notes";
import { useApp } from "../store";
import "./whatsnew.css";

// The release running, as the app names itself (EngineInfo's app), ""
// until it's known.
function useRunning(): string {
  const [running, setRunning] = useState("");
  useEffect(() => {
    GameService.EngineInfo()
      .then((i) => setRunning(i.app))
      .catch(() => {});
  }, []);
  return running;
}

// What changed since the release last seen, in the header, once a newer
// release runs: "See what changed in v1.0.3" opens the notes of every
// release since, and once they've been shown (or the button put away)
// it's gone until the next release. A first run (no settings file yet)
// has nothing to catch up on: its release counts as seen.
export function WhatsNewButton({ compact }: { compact: boolean }) {
  const running = useRunning();
  const notesSeen = useApp((s) => s.notesSeen);
  const notesFresh = useApp((s) => s.notesFresh);
  const seeNotes = useApp((s) => s.seeNotes);
  const [open, setOpen] = useState(false);
  const notes = useMemo(() => since(notesSeen, running, releases), [notesSeen, running]);
  const due = isRelease(running) && !notesFresh && (!notesSeen || compare(notesSeen, running) < 0);
  useEffect(() => {
    if (!isRelease(running)) return;
    // A first run, or a release with no notes to show: nothing to offer.
    if (notesFresh || (due && notes.length === 0)) seeNotes(running);
  }, [running, notesFresh, due, notes.length, seeNotes]);
  if (!open && (!due || notes.length === 0)) return null;
  const label = `See what changed in ${running}`;
  const close = () => {
    setOpen(false);
    seeNotes(running);
  };
  return (
    <>
      {compact ? (
        <Tooltip label={label}>
          <ActionIcon variant="filled" color="teal" style={{ flexShrink: 0 }} onClick={() => setOpen(true)} aria-label={label}>
            <IconSparkles size={18} />
          </ActionIcon>
        </Tooltip>
      ) : (
        <Button size="xs" variant="filled" color="teal" style={{ flexShrink: 0 }} leftSection={<IconSparkles size={16} />} onClick={() => setOpen(true)}>
          {label}
        </Button>
      )}
      <NotesModal opened={open} onClose={close} title={`What changed in ${running}`} notes={notes} />
    </>
  );
}

// Release notes in a window, newest first: each release's heading, then
// its notes.
export function NotesModal({ opened, onClose, title, notes }: { opened: boolean; onClose: () => void; title: string; notes: Release[] }) {
  return (
    <Modal opened={opened} onClose={onClose} title={<Title order={4}>{title}</Title>} size="lg" scrollAreaComponent={ScrollArea.Autosize} centered>
      <Stack gap="sm">
        {notes.length === 0 && (
          <Text size="sm" c="dimmed">
            No release notes are in this build.
          </Text>
        )}
        {notes.map((r, i) => (
          <div key={r.version}>
            {i > 0 && <Divider mb="sm" />}
            <Title order={5} mb={6}>
              {r.title}
            </Title>
            <div className="notes-text">
              <Markdown remarkPlugins={[remarkGfm]}>{r.notes}</Markdown>
            </div>
          </div>
        ))}
      </Stack>
    </Modal>
  );
}

// Every release's notes, from About.
export function AllNotesModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  return <NotesModal opened={opened} onClose={onClose} title="Release notes" notes={releases} />;
}
