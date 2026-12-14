import { useState } from "react";
import { ActionIcon, Alert, Button, Collapse, Group, Modal, NumberInput, Popover, Select, SimpleGrid, Stack, Switch, Text, Title } from "@mantine/core";
import { IconChevronDown, IconChevronRight, IconQuestionMark, IconSettings } from "@tabler/icons-react";
import { AnalysisSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { LeafBagInput } from "./LiveAnalysis";
import { pegModelHelp } from "./Peg";

// The searches a game's analysis (Analyze game, and a batch's games) makes,
// and how far each goes: the pre-endgame (with how many tiles in the bag,
// how the opponent plays, its endgames' depth, its time per turn), the
// endgame (its depth and time per turn), and, folded away, the sims.
// Deepened, a pre-endgame or endgame stopped by its time answers with the
// last depth it finished. Volunteering goes by Woogles' settings.

// The most tiles in the bag a pre-endgame is solved with
// (gameanalysis.AnalyzerPEGMaxBag).
const pegMaxBag = 3;

const stops = [
  { value: "90", label: "90%" },
  { value: "95", label: "95%" },
  { value: "98", label: "98%" },
  { value: "99", label: "99%" },
  { value: "999", label: "99.9%" },
];

const int = (v: string | number, lo: number, hi: number) => Math.min(hi, Math.max(lo, typeof v === "number" ? Math.round(v) : lo));

// A time per turn, in minutes, kept in seconds.
function Minutes({ label, seconds, onChange }: { label: string; seconds: number; onChange: (s: number) => void }) {
  return (
    <NumberInput
      size="xs"
      label={label}
      rightSection={<Text size="xs" c="dimmed">min</Text>}
      rightSectionWidth={40}
      min={0.5}
      max={120}
      step={1}
      decimalScale={1}
      value={seconds / 60}
      onChange={(v) => onChange(Math.round((typeof v === "number" ? Math.max(0.5, v) : 0.5) * 60))}
    />
  );
}

// The analysis settings' button, for the analysis's drawer and a new
// batch.
export function AnalysisSettingsButton() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button size="xs" variant="default" leftSection={<IconSettings size={14} />} onClick={() => setOpen(true)}>
        Analysis settings
      </Button>
      <AnalysisSettingsModal opened={open} onClose={() => setOpen(false)} />
    </>
  );
}

export function AnalysisSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const st = useApp((s) => s.analysisSettings);
  const defaults = useApp((s) => s.defaults.analysis);
  const { setAnalysisSettings } = useApp.getState();
  const [advanced, setAdvanced] = useState(false);
  const set = (patch: Partial<AnalysisSettings>) => setAnalysisSettings(new AnalysisSettings({ ...st, ...patch }));
  const practical = st.pegModel === "practical";
  return (
    <Modal opened={opened} onClose={onClose} size="lg" title={<Text fw={600}>Analysis settings</Text>}>
      <Stack gap="md">
        <Text size="sm" c="dimmed">
          How Analyze game and the library's batches search each turn. Volunteering analyzes with Woogles' settings, not these.
        </Text>

        <Stack gap="xs">
          <Title order={6}>The sims: the opponent</Title>
          <Switch
            label="Read their leave"
            description="Each sim first reads what the opponent kept from their last play, and deals their racks from the read rather than at random. A read takes about as long as a short sim, so the analysis takes longer."
            checked={st.read}
            onChange={(e) => set({ read: e.currentTarget.checked })}
          />
          {st.read && (
            <NumberInput
              size="xs"
              w={220}
              label="Mini-sims per read"
              description="More, a surer read and a slower one"
              min={1}
              step={100}
              value={st.readBudget}
              onChange={(v) => set({ readBudget: int(v, 1, 100000) })}
            />
          )}
        </Stack>

        <Stack gap="xs">
          <Title order={6}>Pre-endgame</Title>
          <SimpleGrid cols={2} spacing="sm">
            <Select
              size="xs"
              label="Solve it with up to"
              description="Tiles in the bag; with more, a sim"
              data={Array.from({ length: pegMaxBag }, (_, i) => ({ value: String(i + 1), label: `${i + 1} tile${i ? "s" : ""}` }))}
              value={String(st.pegMaxBag)}
              onChange={(v) => v && set({ pegMaxBag: Number(v) })}
              allowDeselect={false}
              error={st.pegMaxBag > 1 ? true : undefined}
              comboboxProps={{ withinPortal: false }}
            />
            <Select
              size="xs"
              label={
                <Group gap={4} wrap="nowrap" component="span">
                  How the opponent plays
                  <Popover width={320} position="top" withArrow shadow="md">
                    <Popover.Target>
                      <ActionIcon size={14} radius="xl" variant="light" aria-label="What this means">
                        <IconQuestionMark size={10} />
                      </ActionIcon>
                    </Popover.Target>
                    <Popover.Dropdown>
                      <Stack gap={6}>
                        <Text size="xs">{pegModelHelp.pessimistic}.</Text>
                        <Text size="xs">{pegModelHelp.practical}.</Text>
                      </Stack>
                    </Popover.Dropdown>
                  </Popover>
                </Group>
              }
              description={practical ? "They don't know the bag" : "As if they knew the bag: sure wins"}
              data={[
                { value: "pessimistic", label: "Pessimistic: knowing the bag" },
                { value: "practical", label: "Practical: not knowing it" },
              ]}
              value={practical ? "practical" : "pessimistic"}
              onChange={(v) => v && set({ pegModel: v })}
              allowDeselect={false}
              comboboxProps={{ withinPortal: false }}
            />
            <NumberInput
              size="xs"
              label="Each endgame's plies"
              description="Inside the pre-endgame; past them, played out greedily"
              min={1}
              max={25}
              value={st.pegPlies}
              onChange={(v) => set({ pegPlies: int(v, 1, 25) })}
            />
            <Minutes label="Most time per turn" seconds={st.pegMaxTime} onChange={(s) => set({ pegMaxTime: s })} />
          </SimpleGrid>
          {st.pegMaxBag > 1 && (
            <Alert color="red" variant="light" p="xs">
              <Text size="xs">
                With {st.pegMaxBag} tiles in the bag the pre-endgame can be very slow: each tile more multiplies the orders of the bag it
                solves. A turn stopped by its time answers with the last depth it finished, so give it far more time per turn than with
                one tile.
              </Text>
            </Alert>
          )}
        </Stack>

        <Stack gap="xs">
          <Title order={6}>Endgame</Title>
          <SimpleGrid cols={2} spacing="sm">
            <NumberInput size="xs" label="Plies" min={1} max={25} value={st.endgamePlies} onChange={(v) => set({ endgamePlies: int(v, 1, 25) })} />
            <Minutes label="Most time per turn" seconds={st.endgameMaxTime} onChange={(s) => set({ endgameMaxTime: s })} />
          </SimpleGrid>
          <Text size="xs" c="dimmed">
            The pre-endgame and the endgame are deepened, one ply at a time: a turn that runs out of time answers with the last depth it
            finished.
          </Text>
        </Stack>

        <Stack gap="xs">
          <Button
            size="compact-xs"
            variant="subtle"
            w="fit-content"
            leftSection={advanced ? <IconChevronDown size={12} /> : <IconChevronRight size={12} />}
            onClick={() => setAdvanced((a) => !a)}
          >
            Advanced: the sims
          </Button>
          <Collapse in={advanced}>
            <Stack gap="xs">
              {[
                { title: "More than seven tiles in the bag", plays: "simPlaysEarlyMid", plies: "simPliesEarlyMid", stop: "simStopEarlyMid" } as const,
                { title: `From seven tiles down to ${st.pegMaxBag + 1}`, plays: "simPlaysLate", plies: "simPliesLate", stop: "simStopLate" } as const,
              ].map((sim) => (
                <Stack key={sim.title} gap={4}>
                  <Text size="xs" fw={500}>
                    {sim.title}
                  </Text>
                  <SimpleGrid cols={3} spacing="sm">
                    <NumberInput size="xs" label="Plays" min={1} max={1000} value={st[sim.plays]} onChange={(v) => set({ [sim.plays]: int(v, 1, 1000) })} />
                    <NumberInput size="xs" label="Plies" min={1} max={25} value={st[sim.plies]} onChange={(v) => set({ [sim.plies]: int(v, 1, 25) })} />
                    <Select
                      size="xs"
                      label="Stops when sure"
                      data={stops}
                      value={String(st[sim.stop])}
                      onChange={(v) => v && set({ [sim.stop]: Number(v) })}
                      allowDeselect={false}
                      comboboxProps={{ withinPortal: false }}
                    />
                  </SimpleGrid>
                </Stack>
              ))}
              <LeafBagInput size="xs" w={320} value={st.endgameLeavesBag} onChange={(n) => set({ endgameLeavesBag: n })} />
            </Stack>
          </Collapse>
        </Stack>

        <Group justify="space-between">
          <Button size="xs" variant="default" disabled={!defaults} onClick={() => defaults && setAnalysisSettings(new AnalysisSettings({ ...defaults, player: st.player }))}>
            The defaults
          </Button>
          <Button size="xs" onClick={onClose}>
            Done
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}
