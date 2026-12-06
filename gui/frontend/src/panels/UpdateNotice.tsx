import { useEffect, useState } from "react";
import { Button, Group, Notification, Progress, Stack, Text } from "@mantine/core";
import { IconDownload, IconRefresh } from "@tabler/icons-react";
import { Events } from "@wailsio/runtime";
import { Update } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { UpdateProgress, UpdateStatus } from "../../bindings/github.com/domino14/macondo/gui/models";

// Macondo installing and updating itself, in a corner: a release that isn't
// installed (run from where it was unpacked, or from the macOS disk image)
// offers to install itself for the user; on start the app looks for a
// newer release and offers it, then shows the download and the install, and
// once it is installed offers to restart into it. Closing the notice puts
// it off until the app starts again. It says Macondo, never which of its
// programs: the update installs them all.
export function UpdateNotice() {
  const [status, setStatus] = useState<UpdateStatus | null>(null);
  const [progress, setProgress] = useState<UpdateProgress | null>(null);
  const [closed, setClosed] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    GameService.UpdateStatus().then((st) => {
      setStatus(st);
      if (!st.release) return;
      // The network after the rest has started.
      setTimeout(() => {
        GameService.CheckUpdate()
          .then(setStatus)
          .catch(() => {});
      }, 3000);
    });
    return Events.On(Update, (e) => {
      setProgress(e.data);
      if (e.data.stage === "failed") setBusy(false);
    });
  }, []);
  if (!status || closed) return null;
  const fail = (e: unknown) => {
    setError(String((e as { message?: string })?.message ?? e));
    setBusy(false);
  };
  const restart = () => {
    setBusy(true);
    GameService.RestartApp().catch(fail);
  };
  const box = (title: string, body: React.ReactNode) => (
    <Notification
      title={title}
      onClose={() => setClosed(true)}
      withCloseButton={!busy}
      style={{ position: "fixed", left: 16, bottom: 16, width: 380, zIndex: 300 }}
      withBorder
    >
      <Stack gap={6}>
        {body}
        {error && (
          <Text size="xs" c="red">
            {error}
          </Text>
        )}
      </Stack>
    </Notification>
  );

  if (progress) {
    const pct = progress.total > 0 ? (100 * progress.done) / progress.total : 0;
    switch (progress.stage) {
      case "download":
        return box(
          `Downloading Macondo ${progress.tag}`,
          <>
            <Progress value={pct} size="sm" animated />
            <Text size="xs" c="dimmed">
              {(progress.done / 2 ** 20).toFixed(0)} of {progress.total > 0 ? (progress.total / 2 ** 20).toFixed(0) : "?"} MB
            </Text>
          </>,
        );
      case "install":
        return box(`Installing Macondo ${progress.tag}`, <Progress value={100} size="sm" animated />);
      case "ready":
        return box(
          `Macondo ${progress.tag} is installed`,
          <>
            <Text size="sm">Restart to use it. Searches running now stop.</Text>
            <Group justify="flex-end">
              <Button size="xs" leftSection={<IconRefresh size={14} />} loading={busy} onClick={restart}>
                Restart now
              </Button>
            </Group>
          </>,
        );
      case "failed":
        return box(`The update to ${progress.tag || "the new release"} failed`, <Text size="sm">{progress.error}</Text>);
    }
  }
  if (status.latest) {
    return box(
      `Macondo ${status.latest} is out`,
      <>
        <Text size="sm">
          You have {status.version}. Updating keeps your games and settings.
        </Text>
        <Group justify="flex-end">
          <Button size="xs" variant="default" onClick={() => setClosed(true)}>
            Later
          </Button>
          <Button
            size="xs"
            leftSection={<IconDownload size={14} />}
            loading={busy}
            onClick={() => {
              setBusy(true);
              GameService.Update().catch(fail);
            }}
          >
            Update
          </Button>
        </Group>
      </>,
    );
  }
  if (status.canInstall) {
    return box(
      status.installed ? `Macondo ${status.installed} is installed` : "Install Macondo?",
      <>
        <Text size="sm">
          {status.installed
            ? `This copy, Macondo ${status.version}, isn't installed. Install it in place of the installed one?`
            : `This copy of Macondo isn't installed. Install it, so that it starts from your apps and keeps itself up to date?`}
        </Text>
        <Text size="xs" c="dimmed" style={{ wordBreak: "break-all" }}>
          {status.installDir}
        </Text>
        <Group justify="flex-end">
          <Button size="xs" variant="default" onClick={() => setClosed(true)}>
            Not now
          </Button>
          <Button
            size="xs"
            loading={busy}
            onClick={() => {
              setBusy(true);
              GameService.InstallHere().catch(fail);
            }}
          >
            Install
          </Button>
        </Group>
      </>,
    );
  }
  return null;
}
