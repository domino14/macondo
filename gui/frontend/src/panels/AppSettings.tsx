import { useEffect, useState } from "react";
import { Autocomplete, Button, Fieldset, Group, Modal, NumberInput, Progress, Radio, SegmentedControl, Select, SimpleGrid, Stack, Table, Text, TextInput } from "@mantine/core";
import { IconDownload, IconFilePlus, IconTrash } from "@tabler/icons-react";
import { Events } from "@wailsio/runtime";
import { Lexicon } from "../../bindings/events";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { EngineSettings, NetSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { LexiconInfo, LexiconProgress, NetChoices } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { TableSize } from "./TableSize";
import { MakeLexiconModal } from "./MakeLexicon";
import { TilesSelect, usualTiles } from "./TilesSelect";
import { isWeb } from "../phone";
import { maxEngineThreads, runningEngine, saveEngineMemory, saveEngineThreads, savedEngineMemory, savedEngineThreads } from "../engineMemory";

// The app's settings that every search shares: how the engine runs them
// (its threads, the tables endgame searches keep), the value nets (where
// they run, and each family of lexica's net), and the lexica (downloaded
// from woogles.io, and the default). Saved, they're remembered on this
// computer.
export function AppSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const savedEngine = useApp((s) => s.engineSettings);
  const savedNets = useApp((s) => s.netSettings);
  const { setEngineSettings, setNetSettings } = useApp.getState();
  const [eng, setEng] = useState<EngineSettings>(savedEngine);
  const [nets, setNets] = useState<NetSettings>(new NetSettings());
  const [choices, setChoices] = useState<NetChoices | null>(null);
  // The nets' settings as the window opened: unsaved ones that stay so
  // keep following the configuration.
  const [shown, setShown] = useState("");
  const [cores, setCores] = useState(0);
  const [lexica, setLexica] = useState<LexiconInfo[]>([]);
  const [defLex, setDefLex] = useState("");
  // The tiles picked here for lexica whose names don't tell them.
  const [tiles, setTiles] = useState<Record<string, string>>({});
  const [lexError, setLexError] = useState<string | null>(null);
  const [making, setMaking] = useState(false);
  // The downloads under way, by lexicon.
  const [loading, setLoading] = useState<Record<string, LexiconProgress>>({});
  const listLexica = () =>
    GameService.LexiconList().then((l) => {
      setLexica(l ?? []);
      setDefLex((l ?? []).find((x) => x.default)?.name ?? "");
    });
  useEffect(
    () =>
      Events.On(Lexicon, (e) => {
        const p: LexiconProgress = e.data;
        setLoading((m) => {
          const next = { ...m };
          if (p.stage === "download") next[p.name] = p;
          else delete next[p.name];
          return next;
        });
        if (p.stage === "failed") setLexError(`${p.name}: ${p.error}`);
        if (p.stage !== "download") listLexica();
      }),
    [],
  );
  // The tiles picked, then the default: a new one needs its own known
  // (English unless picked, as shown).
  const saveLexica = async () => {
    for (const l of lexica) {
      const t = tiles[l.name] || (l.name === defLex && !l.default && !l.tiles ? usualTiles : "");
      if (l.askTiles && t && t !== l.tiles) await GameService.SetLexiconTiles(l.name, t);
    }
    const was = lexica.find((l) => l.default);
    if (defLex && (defLex !== was?.name || tiles[defLex])) await GameService.SetDefaultLexicon(defLex);
  };
  const remove = (name: string) => {
    setLexError(null);
    GameService.DeleteLexicon(name)
      .then(listLexica)
      .catch((e) => setLexError(String((e as { message?: string })?.message ?? e)));
  };
  const shownTiles = (l: LexiconInfo) => tiles[l.name] || l.tiles || usualTiles;
  const addLeaves = (l: LexiconInfo) => {
    setLexError(null);
    GameService.OpenLeaves()
      .then((path) => (path ? GameService.AddLeaves(l.name, path, l.askTiles ? shownTiles(l) : "").then(listLexica) : undefined))
      .catch((e) => setLexError(String((e as { message?: string })?.message ?? e)));
  };
  const removeLeaves = (name: string) => {
    setLexError(null);
    GameService.RemoveLeaves(name)
      .then(listLexica)
      .catch((e) => setLexError(String((e as { message?: string })?.message ?? e)));
  };
  const download = (name: string) => {
    setLexError(null);
    setLoading((m) => ({ ...m, [name]: { name, done: 0, total: -1, stage: "download", error: "" } }));
    GameService.DownloadLexicon(name).catch((e) => {
      setLexError(String((e as { message?: string })?.message ?? e));
      setLoading((m) => {
        const next = { ...m };
        delete next[name];
        return next;
      });
    });
  };
  useEffect(() => {
    if (!opened) return;
    listLexica();
    setTiles({});
    setLexError(null);
    setEng(savedEngine);
    GameService.Cores().then(setCores);
    GameService.NetChoices().then((c) => {
      setChoices(c);
      // Unsaved, the nets' settings are the configuration's.
      const n = new NetSettings(savedNets ?? c.config);
      setNets(n);
      setShown(JSON.stringify(n));
    });
  }, [opened, savedEngine, savedNets]);
  const setE = (p: Partial<EngineSettings>) => setEng(new EngineSettings({ ...eng, ...p }));
  const setN = (p: Partial<NetSettings>) => setNets(new NetSettings({ ...nets, ...p }));
  const setModel = (family: string, name: string) => {
    const models = { ...(nets.models ?? {}) };
    if (name.trim()) models[family] = name.trim();
    else delete models[family];
    setN({ models });
  };

  return (
    <Modal opened={opened} onClose={onClose} title="Settings" size="xl" centered>
      <SimpleGrid cols={isWeb ? 1 : 2} spacing="md">
        <Fieldset legend="The engine">
          <Stack gap="xs">
            <Text size="xs" c="dimmed">
              Every search runs this way: sims, reads, endgames, pre-endgames, a game's analysis and the library's batches.
              Volunteering has its own threads.
            </Text>
            {isWeb ? (
              // The searches use all the engine's threads.
              <EngineThreads onChange={() => setE({ threads: 0 })} />
            ) : (
              <NumberInput
                label="Threads"
                description="How many of this computer's cores the searches use"
                placeholder={cores ? `All ${cores}` : "All"}
                min={0}
                max={cores || undefined}
                value={eng.threads > 0 ? eng.threads : ""}
                onChange={(v) => setE({ threads: typeof v === "number" ? Math.max(v, 0) : 0 })}
              />
            )}
            <EngineMemory />
            <TableSize
              label="A sim's endgames"
              sim
              value={eng.simTableMB}
              onChange={(mb) => setE({ simTableMB: mb })}
              description="Memory for the positions the endgames of a sim's rollouts share, kept from sim to sim: bigger is faster, up to about 1 GB"
            />
            <TableSize
              label="The endgame"
              value={eng.endgameTableMB}
              onChange={(mb) => setE({ endgameTableMB: mb })}
              description="Memory for positions the endgame solver has seen: bigger helps a hard endgame, and takes longer to clear before each solve"
            />
            <TableSize
              label="The pre-endgame"
              value={eng.pegTableMB}
              onChange={(mb) => setE({ pegTableMB: mb })}
              description="Memory for the pre-endgame's endgames: bigger helps deep ones, and takes longer to clear before the search"
            />
          </Stack>
        </Fieldset>
        {/* The nets run in the desktop app's engine, not in a browser. */}
        {!isWeb && (
          <Fieldset legend="Value nets">
            <Stack gap="xs">
              <Text size="xs" c="dimmed">
                A value net is a neural network trained on millions of games: it judges a move by the position it leaves, at once, without simming.
                It's experimental: Macondo's searches don't use it, only the moves' "Net values" button. Playing its best move, it beats playing
                the best by static equity 58.5% of the time.
              </Text>
              <SegmentedControl
                fullWidth
                value={nets.triton ? "triton" : "here"}
                onChange={(v) => setN({ triton: v === "triton" })}
                data={[
                  { label: "On this computer", value: "here" },
                  { label: "On a Triton server", value: "triton" },
                ]}
              />
              {nets.triton ? (
                <TextInput
                  label="Triton's address"
                  description="Its HTTP address, host:port"
                  placeholder="localhost:8000"
                  value={nets.tritonURL}
                  onChange={(e) => setN({ tritonURL: e.currentTarget.value })}
                />
              ) : (
                <Text size="xs" c="dimmed">
                  The first time, the net and ONNX Runtime, which runs it, are downloaded.
                </Text>
              )}
              {choices?.families.map((f) =>
                nets.triton ? (
                  <Autocomplete
                    key={f.key}
                    label={f.name}
                    description="A model on the server"
                    placeholder={`Default (${f.default})`}
                    data={f.nets}
                    value={nets.models?.[f.key] ?? ""}
                    onChange={(v) => setModel(f.key, v)}
                  />
                ) : (
                  <Select
                    key={f.key}
                    label={f.name}
                    data={[{ value: "default", label: `Default (${f.default})` }, ...f.nets.map((n) => ({ value: n, label: n }))]}
                    value={nets.models?.[f.key] || "default"}
                    onChange={(v) => setModel(f.key, !v || v === "default" ? "" : v)}
                    allowDeselect={false}
                  />
                ),
              )}
            </Stack>
          </Fieldset>
        )}
      </SimpleGrid>
      {/* The browser gets the lexica from Woogles as games need them; those
          made in it from word lists are kept in it. */}
      {isWeb && (
        <Fieldset legend="Lexica made in this browser" mt="md">
          <Stack gap="xs">
            <Text size="xs" c="dimmed">
              The board gets the lexica Woogles plays as games need them. One Woogles doesn't publish, such as an older one or one you have a license
              for, can be made here from its word list, and is kept in this browser.
            </Text>
            {lexError && (
              <Text size="xs" c="red">
                {lexError}
              </Text>
            )}
            {lexica
              .filter((l) => l.made)
              .map((l) => (
                <Group key={l.name} justify="space-between" wrap="nowrap">
                  <Text size="sm">
                    <Text span ff="monospace" fw={700}>
                      {l.name}
                    </Text>{" "}
                    <Text span size="xs" c="dimmed">
                      from {l.made!.from}, {l.made!.words.toLocaleString()} words
                    </Text>
                  </Text>
                  <Button size="compact-xs" variant="subtle" color="red" leftSection={<IconTrash size={12} />} onClick={() => remove(l.name)}>
                    Delete
                  </Button>
                </Group>
              ))}
            <Group>
              <Button size="xs" variant="default" leftSection={<IconFilePlus size={14} />} onClick={() => setMaking(true)}>
                Make a lexicon from a word list…
              </Button>
            </Group>
            <MakeLexiconModal opened={making} onClose={() => setMaking(false)} onMade={() => listLexica()} />
          </Stack>
        </Fieldset>
      )}
      {!isWeb && (
        <Fieldset legend="Lexica" mt="md">
          <Stack gap="xs">
            <Text size="xs" c="dimmed">
              The lexica come from woogles.io: the word lists Woogles plays, and their leave values. A game in a lexicon that isn't on this computer
              downloads it as it loads; here they can be downloaded ahead. Without its leave values, a lexicon's plays are valued by score alone, or
              with a related lexicon's. The default is the lexicon new games and positions without one use, the
              shell's too.
            </Text>
            {lexError && (
              <Text size="xs" c="red">
                {lexError}
              </Text>
            )}
            <Radio.Group value={defLex} onChange={setDefLex}>
              <Table verticalSpacing={4} horizontalSpacing={8} fz="sm">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>Default</Table.Th>
                    <Table.Th>Lexicon</Table.Th>
                    <Table.Th>On this computer</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {lexica.map((l, i) => {
                    const p = loading[l.name];
                    // Woogles's first, then the others on this computer.
                    const others = !l.published && (i === 0 || lexica[i - 1].published);
                    return [
                      others && (
                        <Table.Tr key="others">
                          <Table.Td colSpan={3}>
                            <Text size="xs" fw={700} c="dimmed" pt={4}>
                              Other lexica on this computer
                            </Text>
                          </Table.Td>
                        </Table.Tr>
                      ),
                      <Table.Tr key={l.name}>
                        <Table.Td w={60}>
                          <Radio value={l.name} disabled={!l.onDisk} aria-label={`${l.name} by default`} />
                        </Table.Td>
                        <Table.Td>
                          <Text span ff="monospace" fw={700} size="sm">
                            {l.name}
                          </Text>
                          {(l.about || l.made) && (
                            <Text span size="xs" c="dimmed">
                              {" "}
                              {l.made ? `made here from ${l.made.from}, ${l.made.words.toLocaleString()} words` : l.about}
                            </Text>
                          )}
                          {l.askTiles && l.onDisk && (
                            <Group gap={6} wrap="nowrap" mt={2}>
                              <Text size="xs" c="dimmed">
                                Tiles
                              </Text>
                              <TilesSelect
                                aria-label={`${l.name}'s tiles`}
                                size="xs"
                                w={130}
                                value={shownTiles(l)}
                                onChange={(t) => setTiles({ ...tiles, [l.name]: t })}
                              />
                            </Group>
                          )}
                        </Table.Td>
                        <Table.Td w={260}>
                          {p ? (
                            <Stack gap={2}>
                              <Progress value={p.total > 0 ? (100 * p.done) / p.total : 0} animated size="sm" />
                              <Text size="xs" c="dimmed">
                                {mb(p.done)}
                                {p.total > 0 ? ` of ${mb(p.total)}` : ""}
                              </Text>
                            </Stack>
                          ) : l.onDisk ? (
                            <Group gap="xs" wrap="nowrap">
                              <Stack gap={0}>
                                <Text size="xs" c="dimmed">
                                  Yes, {mb(l.bytes)}
                                </Text>
                                {!l.published && l.leaves === l.name && (
                                  <Text size="xs" c="dimmed">
                                    {l.addedLeaves ? `With its own leave values, from ${l.addedLeaves}` : "With its own leave values"}
                                  </Text>
                                )}
                                {l.leaves !== l.name && (
                                  <Text size="xs" c={l.published ? "orange" : "dimmed"}>
                                    {l.published ? "Its leave values are missing" : l.leaves ? `With ${l.leaves}'s leave values` : "No leave values"}
                                  </Text>
                                )}
                                {!l.published && (
                                  <Group gap={4} mt={2}>
                                    <Button size="compact-xs" variant="default" onClick={() => addLeaves(l)}>
                                      {l.leaves === l.name ? "Replace leave values…" : "Add leave values…"}
                                    </Button>
                                    {l.addedLeaves && (
                                      <Button size="compact-xs" variant="subtle" color="red" onClick={() => removeLeaves(l.name)}>
                                        Remove
                                      </Button>
                                    )}
                                  </Group>
                                )}
                              </Stack>
                              {l.published && l.leaves !== l.name && (
                                <Button size="compact-xs" variant="default" leftSection={<IconDownload size={12} />} onClick={() => download(l.name)}>
                                  Download
                                </Button>
                              )}
                              {l.made && (
                                <Button size="compact-xs" variant="subtle" color="red" leftSection={<IconTrash size={12} />} onClick={() => remove(l.name)}>
                                  Delete
                                </Button>
                              )}
                            </Group>
                          ) : l.published ? (
                            <Button size="compact-xs" variant="default" leftSection={<IconDownload size={12} />} onClick={() => download(l.name)}>
                              Download
                            </Button>
                          ) : null}
                        </Table.Td>
                      </Table.Tr>,
                    ];
                  })}
                </Table.Tbody>
              </Table>
            </Radio.Group>
            <Group>
              <Button size="xs" variant="default" leftSection={<IconFilePlus size={14} />} onClick={() => setMaking(true)}>
                Make a lexicon from a word list…
              </Button>
            </Group>
            <MakeLexiconModal opened={making} onClose={() => setMaking(false)} onMade={() => listLexica()} />
          </Stack>
        </Fieldset>
      )}
      <Group justify="space-between" mt="lg">
        <Button
          variant="subtle"
          onClick={() => {
            setEng(new EngineSettings());
            if (choices) setNets(new NetSettings(choices.config));
          }}
        >
          Restore defaults
        </Button>
        <Group gap="xs">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setEngineSettings(eng);
              if (savedNets || JSON.stringify(nets) !== shown) setNetSettings(nets);
              saveLexica().catch((e) => useApp.setState({ error: String((e as { message?: string })?.message ?? e) }));
              onClose();
            }}
          >
            Save
          </Button>
        </Group>
      </Group>
    </Modal>
  );
}

// A size in MB.
function mb(bytes: number): string {
  return `${(bytes / 2 ** 20).toFixed(bytes < 10 * 2 ** 20 ? 1 : 0)} MB`;
}

// The engine's memory, in a browser on a computer (a phone's stays its
// device's): kept in this browser, and taken when the page loads again.
// In a browser, the engine's threads: a Web Worker each, started when the
// page loads. The default leaves a core to the page, of the cores the
// browser reports; some browsers report fewer than the computer has, to
// make it harder to tell apart.
function EngineThreads({ onChange }: { onChange: () => void }) {
  const [n, setN] = useState(savedEngineThreads);
  const [changed, setChanged] = useState(false);
  const running = runningEngine();
  if (!running) return null;
  const reported = navigator.hardwareConcurrency || 0;
  const plural = (k: number) => (k === 1 ? "" : "s");
  return (
    <>
      <Select
        label="Threads"
        description={
          reported
            ? `How many threads the searches use, set when the page loads. The browser says this ${running.mobile ? "device" : "computer"} has ${reported} core${plural(reported)}; some browsers say fewer than it has.`
            : "How many threads the searches use, set when the page loads."
        }
        data={[
          { value: "0", label: `Default (${running.defaultThreads})` },
          ...Array.from({ length: maxEngineThreads }, (_, i) => ({ value: String(i + 1), label: String(i + 1) })),
        ]}
        value={String(n)}
        onChange={(v) => {
          if (v === null) return;
          setN(Number(v));
          saveEngineThreads(Number(v));
          setChanged(true);
          onChange();
        }}
        allowDeselect={false}
      />
      {changed && (
        <Group gap="xs">
          <Text size="xs" c="dimmed">
            The engine has {running.threads} thread{plural(running.threads)} until the page loads again.
          </Text>
          <Button size="compact-xs" variant="light" onClick={() => location.reload()}>
            Reload now
          </Button>
        </Group>
      )}
    </>
  );
}

function EngineMemory() {
  const [mb, setMB] = useState(savedEngineMemory);
  const [changed, setChanged] = useState(false);
  const running = runningEngine();
  if (!isWeb || !running || running.mobile) return null;
  const size = (m: number) => (m >= 1024 ? `${+(m / 1024).toFixed(1)} GB` : `${m} MB`);
  return (
    <>
      <Select
        label="Engine memory"
        description="The most memory the engine may take, set aside when the page loads; more allows bigger tables, up to half of it. A computer short of memory may close the tab in a big search."
        data={[
          { value: "0", label: "Default (2 GB; less on a small computer)" },
          { value: "3072", label: "3 GB" },
          { value: "4096", label: "4 GB" },
        ]}
        value={String(mb)}
        onChange={(v) => {
          if (v === null) return;
          setMB(Number(v));
          saveEngineMemory(Number(v));
          setChanged(true);
        }}
        allowDeselect={false}
      />
      {!changed && mb > running.memoryMB && (
        <Text size="xs" c="dimmed">
          The browser gave the engine {size(running.memoryMB)} of the {size(mb)} asked for.
        </Text>
      )}
      {changed && (
        <Group gap="xs">
          <Text size="xs" c="dimmed">
            The engine has {size(running.memoryMB)} until the page loads again.
          </Text>
          <Button size="compact-xs" variant="light" onClick={() => location.reload()}>
            Reload now
          </Button>
        </Group>
      )}
    </>
  );
}
