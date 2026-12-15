import { useEffect, useState } from "react";
import { Button, Group, Notification, Progress, Stack, Text } from "@mantine/core";
import { IconDownload, IconRefresh } from "@tabler/icons-react";
import { Events } from "@wailsio/runtime";
import { Update } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { UpdateProgress, UpdateStatus } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";

// The app's status, asked once: whether this copy can install itself.
let statusOnce: Promise<UpdateStatus> | null = null;

// useInstallable is the app's status where this copy can install itself (a
// release run from where it was unpacked), else null: for the menus'
// Install Macondo, which brings the notice back at any time. The notice
// shows once, in a corner, and is easily missed or closed.
export function useInstallable(): UpdateStatus | null {
  const [status, setStatus] = useState<UpdateStatus | null>(null);
  useEffect(() => {
    (statusOnce ??= GameService.UpdateStatus()).then(setStatus).catch(() => {});
  }, []);
  return status?.canInstall ? status : null;
}

// The menus' label for installing: on macOS, adding the app to Applications.
export const installLabel = (status: UpdateStatus) => (status.from ? "Add Macondo to Applications…" : "Install Macondo…");

// Macondo installing and updating itself, in a corner: a release that isn't
// installed offers to install itself for the user (on macOS, only one on
// the disk image or left where it was downloaded, which offers to add
// itself to Applications); on start the app looks for a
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
  // The menu's Install Macondo: the notice again, closed or not.
  const asked = useApp((s) => s.installAsked);
  useEffect(() => {
    if (asked) setClosed(false);
  }, [asked]);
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
      // Update's busy ends here: failed, or installed and ready for
      // "Restart now", which is busy in its turn once clicked.
      if (e.data.stage === "failed" || e.data.stage === "ready") setBusy(false);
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
      style={{ position: "fixed", left: 16, bottom: 16, width: "min(380px, calc(100vw - 32px))", zIndex: 300 }}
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
    const install = () => {
      setBusy(true);
      GameService.InstallHere().catch(fail);
    };
    const buttons = (label: string) => (
      <Group justify="flex-end">
        <Button size="xs" variant="default" onClick={() => setClosed(true)}>
          Not now
        </Button>
        <Button size="xs" loading={busy} onClick={install}>
          {label}
        </Button>
      </Group>
    );
    if (status.from) {
      // macOS: the app is on the disk image, or left where it was
      // downloaded; installing it copies it to Applications.
      const where = status.from === "disk image" ? "the disk image" : "where it was downloaded";
      return box(
        status.installed ? `Macondo ${status.installed} is in Applications` : "Add Macondo to Applications?",
        <>
          <Text size="sm">
            {status.installed
              ? `This copy, Macondo ${status.version}, is running from ${where}. Replace the one in Applications with it?`
              : `Macondo is running from ${where}. Add it to Applications so it stays in Launchpad and keeps itself up to date?`}
          </Text>
          {buttons(status.installed ? "Replace" : "Add to Applications")}
        </>,
      );
    }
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
        {buttons("Install")}
      </>,
    );
  }
  return null;
}
