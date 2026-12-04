import { useEffect, useState } from "react";
import { Button, Fieldset, Group, Modal, NumberInput, SegmentedControl, SimpleGrid, Slider, Stack, Switch, Text } from "@mantine/core";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { InferSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import { useApp } from "../store";
import { inferDefaults } from "./inferSettings";

// A read's settings, grouped: how much it reads (mini-sims or a time);
// the temperature that turns equity into how likely a play is; the
// mini-sims that measure it; a two-turn read; the machine. Saved, they're
// remembered on this computer.
export function InferSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.inferSettings);
  const setInferSettings = useApp((s) => s.setInferSettings);
  const [st, setSt] = useState<InferSettings>(saved);
  const [cores, setCores] = useState(0);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
    GameService.Cores().then(setCores);
  }, [opened, saved]);
  const set = (p: Partial<InferSettings>) => setSt(new InferSettings({ ...st, ...p }));
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");

  return (
    <Modal opened={opened} onClose={onClose} title="Inference settings" size="xl" centered>
      <SimpleGrid cols={2} spacing="md">
        <Stack gap="md">
          <Fieldset legend="How much to read">
            <Stack gap="xs">
              <SegmentedControl
                fullWidth
                value={st.byTime ? "time" : "budget"}
                onChange={(v) => set({ byTime: v === "time" })}
                data={[
                  { label: "A number of mini-sims", value: "budget" },
                  { label: "For a time", value: "time" },
                ]}
              />
              {st.byTime ? (
                <NumberInput
                  label="Time"
                  description="Seconds: as many mini-sims as fit (a read of the same budget replays; a time doesn't)"
                  placeholder="10"
                  min={0}
                  value={blank(st.maxTime)}
                  onChange={(v) => set({ maxTime: num(v) })}
                />
              ) : (
                <Group grow align="flex-start">
                  <NumberInput
                    label="Mini-sims"
                    description="Each measures how likely their play is with a leave"
                    placeholder="1000"
                    min={0}
                    step={100}
                    value={blank(st.budget)}
                    onChange={(v) => set({ budget: num(v) })}
                  />
                  <NumberInput
                    label="Time limit"
                    description="Seconds"
                    placeholder="None"
                    min={0}
                    value={blank(st.maxTime)}
                    onChange={(v) => set({ maxTime: num(v) })}
                  />
                </Group>
              )}
              <Text size="xs" c="dimmed">
                With few enough leaves, every one is measured; otherwise 40% of the budget measures leaves drawn from the tile counts, the rest are
                imputed from what their tiles did, and refinement rounds measure the likeliest.
              </Text>
              <NumberInput
                label="Refinement rounds"
                description="Rounds that measure leaves drawn from the read so far"
                placeholder="6"
                min={0}
                max={20}
                value={st.rounds ?? ""}
                onChange={(v) => set({ rounds: v === "" ? null : num(v) })}
              />
            </Stack>
          </Fieldset>

          <Fieldset legend="Temperature">
            <Stack gap="xs">
              <Text size="xs" c="dimmed">
                How sharply the read believes they'd pick the best play: lower trusts their play more.
              </Text>
              <Switch
                label="By the tiles in the bag"
                description="The engine's fitted temperature"
                checked={st.tau === 0}
                onChange={(e) => set({ tau: e.currentTarget.checked ? 0 : 0.05 })}
              />
              <Group grow align="flex-start">
                {st.tau !== 0 && (
                  <NumberInput label="Temperature" min={0.001} step={0.01} decimalScale={3} value={st.tau} onChange={(v) => set({ tau: num(v) })} />
                )}
                <NumberInput
                  label="Cap"
                  description="Blank: 0.1; 0: none"
                  placeholder="0.1"
                  min={0}
                  step={0.01}
                  decimalScale={3}
                  value={st.tauCap ?? ""}
                  onChange={(v) => set({ tauCap: v === "" ? null : num(v) })}
                />
              </Group>
            </Stack>
          </Fieldset>
        </Stack>

        <Stack gap="md">
          <Fieldset legend="Mini-sims">
            <Stack gap="xs">
              <Group grow align="flex-start">
                <NumberInput
                  label="Iterations"
                  description="At most, each"
                  placeholder="200"
                  min={0}
                  step={50}
                  value={blank(st.iterations)}
                  onChange={(v) => set({ iterations: num(v) })}
                />
                <NumberInput
                  label="Plays"
                  description="Their best, and the play made"
                  placeholder="10"
                  min={0}
                  max={50}
                  value={blank(st.plays)}
                  onChange={(v) => set({ plays: num(v) })}
                />
                <NumberInput label="Plies" placeholder="2" min={0} max={5} value={blank(st.plies)} onChange={(v) => set({ plies: num(v) })} />
              </Group>
            </Stack>
          </Fieldset>

          <Fieldset legend="Two-turn read">
            <Stack gap="xs">
              <div>
                <Text size="xs" c="dimmed" mb={6}>
                  Weigh the read by the read of their play before: off, or up to taking it at its word. After a pass or a phony taken back, that
                  read is held over.
                </Text>
                <Slider
                  min={0}
                  max={1}
                  step={0.1}
                  value={st.carry}
                  onChange={(v) => set({ carry: v })}
                  marks={[
                    { value: 0, label: "Off" },
                    { value: 0.5, label: "0.5" },
                    { value: 1, label: "1" },
                  ]}
                  mb="md"
                />
              </div>
              {st.carry > 0 && (
                <NumberInput
                  label="Only with this many tiles in the bag"
                  placeholder="Any"
                  min={0}
                  max={100}
                  value={blank(st.carryBag)}
                  onChange={(v) => set({ carryBag: num(v) })}
                />
              )}
            </Stack>
          </Fieldset>

          <Fieldset legend="Machine">
            <NumberInput
              label="Threads"
              placeholder={cores ? `All ${cores}` : "All"}
              min={0}
              max={cores || undefined}
              value={blank(st.threads)}
              onChange={(v) => set({ threads: num(v) })}
            />
          </Fieldset>
        </Stack>
      </SimpleGrid>

      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(inferDefaults)}>
          Restore defaults
        </Button>
        <Group gap="xs">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setInferSettings(st);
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
