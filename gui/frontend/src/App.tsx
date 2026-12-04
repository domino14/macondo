import { useEffect, useState } from "react";
import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import {
  ActionIcon,
  Alert,
  AppShell,
  Button,
  Center,
  Group,
  Select,
  SegmentedControl,
  Stack,
  Tabs,
  Text,
  TextInput,
  Title,
  Tooltip,
} from "@mantine/core";
import { useHotkeys } from "@mantine/hooks";
import icon from "../../build/appicon.svg";
import {
  IconChevronLeft,
  IconChevronRight,
  IconChevronsLeft,
  IconChevronsRight,
  IconFolderOpen,
} from "@tabler/icons-react";
import { Board } from "./board/Board";
import { boardColors, tileColors } from "./board/classic";
import { Moves } from "./panels/Moves";
import { Players } from "./panels/Players";
import { Scorecard } from "./panels/Scorecard";
import { Unseen } from "./panels/Unseen";
import { useApp } from "./store";

export default function App() {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const view = useApp((s) => s.view);
  const look = useApp((s) => s.look);
  const moves = useApp((s) => s.moves);
  const selected = useApp((s) => s.selected);
  const busy = useApp((s) => s.busy);
  const error = useApp((s) => s.error);
  const { load, openFile, step, setTurn, toggleView, clearError, setLook } = useApp.getState();
  const [source, setSource] = useState("");
  // The game named on the command line.
  useEffect(() => {
    GameService.Initial().then((s) => {
      if (s) {
        setSource(s);
        load(s);
      }
    });
  }, []);

  const last = () => setTurn(Number.MAX_SAFE_INTEGER);
  useHotkeys([
    ["ArrowLeft", () => step(-1)],
    ["ArrowRight", () => step(1)],
    [",", () => step(-1)],
    [".", () => step(1)],
    ["PageUp", () => step(-1)],
    ["PageDown", () => step(1)],
    ["Home", () => setTurn(0)],
    ["End", last],
    ["v", toggleView],
    ["mod+o", () => openFile()],
  ]);

  const pos = game?.positions[turn];
  const preview = selected !== null && moves[selected] ? moves[selected].tiles : [];

  return (
    <AppShell header={{ height: 56 }} aside={{ width: 460, breakpoint: 0 }} padding={0}>
      <AppShell.Header px="md">
        <Group h="100%" justify="space-between" wrap="nowrap">
          <Group gap="xs" wrap="nowrap">
            <img src={icon} alt="" width={30} height={30} />
            <Title order={4}>Macondo</Title>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (source.trim()) load(source.trim());
              }}
            >
              <TextInput
                w={420}
                size="xs"
                placeholder="A Woogles game URL, woog:<id>, xt:<id>, a GCG's URL or path"
                value={source}
                onChange={(e) => setSource(e.currentTarget.value)}
              />
            </form>
            <Button size="xs" variant="default" onClick={() => source.trim() && load(source.trim())} loading={busy?.startsWith("Loading")}>
              Load
            </Button>
            <Tooltip label="Open a GCG file (Ctrl+O)">
              <ActionIcon variant="default" onClick={openFile}>
                <IconFolderOpen size={18} />
              </ActionIcon>
            </Tooltip>
          </Group>
          <Group gap="xs" wrap="nowrap">
            {game && (
              <Group gap={2}>
                <ActionIcon variant="subtle" onClick={() => setTurn(0)}>
                  <IconChevronsLeft size={18} />
                </ActionIcon>
                <ActionIcon variant="subtle" onClick={() => step(-1)}>
                  <IconChevronLeft size={18} />
                </ActionIcon>
                <Text size="sm" w={90} ta="center">
                  Turn {turn} / {game.turns.length}
                </Text>
                <ActionIcon variant="subtle" onClick={() => step(1)}>
                  <IconChevronRight size={18} />
                </ActionIcon>
                <ActionIcon variant="subtle" onClick={last}>
                  <IconChevronsRight size={18} />
                </ActionIcon>
              </Group>
            )}
            {look.style === "classic" && (
              <>
                <Select
                  size="xs"
                  w={100}
                  aria-label="Tile colour"
                  value={look.tileColor}
                  onChange={(v) => v && setLook({ tileColor: v })}
                  data={Object.keys(tileColors)}
                  allowDeselect={false}
                />
                <Select
                  size="xs"
                  w={100}
                  aria-label="Board colour"
                  value={look.boardColor}
                  onChange={(v) => v && setLook({ boardColor: v })}
                  data={Object.keys(boardColors)}
                  allowDeselect={false}
                />
              </>
            )}
            <SegmentedControl
              size="xs"
              value={look.style}
              onChange={(v) => setLook({ style: v as "minimal" | "classic" })}
              data={[
                { label: "Classic", value: "classic" },
                { label: "Minimal", value: "minimal" },
              ]}
            />
            <SegmentedControl
              size="xs"
              value={view}
              onChange={() => toggleView()}
              data={[
                { label: "Top", value: "top" },
                { label: "3D", value: "3d" },
              ]}
            />
          </Group>
        </Group>
      </AppShell.Header>

      <AppShell.Main style={{ height: "100vh" }}>
        <div style={{ position: "absolute", inset: "56px 460px 0 0" }}>
          {game && pos ? (
            <Board
              bonuses={game.bonuses}
              tiles={pos.tiles}
              last={pos.last as [number, number][]}
              preview={preview}
              rack={pos.rack}
              alphabet={game.alphabet}
              view={view}
              style={look.style}
              tileColor={look.tileColor}
              boardColor={look.boardColor}
            />
          ) : (
            <Center h="100%">
              <Stack align="center" gap="xs">
                <Text c="dimmed">Load a game: paste a Woogles game's URL above, or open a GCG file.</Text>
              </Stack>
            </Center>
          )}
        </div>
      </AppShell.Main>

      <AppShell.Aside p="sm">
        <Stack h="100%" gap="sm">
          {error && (
            <Alert color="red" withCloseButton onClose={clearError} title="Error">
              {error}
            </Alert>
          )}
          {game && (
            <>
              <Players />
              <Tabs defaultValue="scorecard" style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
                <Tabs.List>
                  <Tabs.Tab value="scorecard">Scorecard</Tabs.Tab>
                  <Tabs.Tab value="moves">Moves</Tabs.Tab>
                </Tabs.List>
                <Tabs.Panel value="scorecard" style={{ flex: 1, minHeight: 0 }}>
                  <Scorecard />
                </Tabs.Panel>
                <Tabs.Panel value="moves" style={{ flex: 1, minHeight: 0 }}>
                  <Moves />
                </Tabs.Panel>
              </Tabs>
              <Unseen />
            </>
          )}
        </Stack>
      </AppShell.Aside>
    </AppShell>
  );
}
