import { useEffect, useState } from "react";
import {
  Button,
  Fieldset,
  Group,
  Modal,
  NumberInput,
  SegmentedControl,
  SimpleGrid,
  Slider,
  Stack,
  Switch,
  Text,
  TextInput,
} from "@mantine/core";
import { type InferSettings, SimSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import { LeafBagInput } from "./LiveAnalysis";
import { useApp } from "../store";

// What a read with the Inference panel's settings does, in a line.
function readsAs(r: InferSettings): string {
  const secs = r.maxTime > 0 ? `${r.maxTime} s` : "";
  const amount = r.byTime ? `As many mini-sims as fit in ${secs || "its time limit (none is set)"}` : `${r.budget.toLocaleString()} mini-sims${secs ? `, at most ${secs}` : ""}`;
  const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
  return [
    amount,
    `each ${count(r.iterations, "iteration", "iterations")}, ${count(r.plays, "play", "plays")}, ${count(r.plies, "ply", "plies")}`,
    count(r.rounds, "refinement round", "refinement rounds"),
    `temperature ${r.tau > 0 ? r.tau : "by the bag"}${r.tauCap > 0 ? `, capped at ${r.tauCap}` : ""}`,
    r.carry > 0 ? `two-turn read ${r.carry}` : "",
  ]
    .filter(Boolean)
    .join(" · ") + ". Change them with the gear in the Inference panel.";
}

// The sim's settings, grouped: the plays and the rollouts (plies,
// endgames searched); when it stops; the opponent's rack (a read of their
// leave, tiles known). Saved, they're remembered on this computer.
export function SimSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.simSettings);
  const setSimSettings = useApp((s) => s.setSimSettings);
  const inferSettings = useApp((s) => s.inferSettings);
  const [st, setSt] = useState<SimSettings>(saved);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
  }, [opened, saved]);
  const set = (p: Partial<SimSettings>) => setSt(new SimSettings({ ...st, ...p }));
  // A number input's value: blank is 0, none or no limit.
  const num = (v: string | number) => (typeof v === "number" ? v : Number(v) || 0);
  const blank = (v: number) => (v > 0 ? v : "");
  const bai = st.stop !== "";

  return (
    <Modal opened={opened} onClose={onClose} title="Simulation settings" size="xl" centered>
      <SimpleGrid cols={2} spacing="md">
        <Stack gap="md">
          <Fieldset legend="Plays and rollouts">
            <Stack gap="xs">
              <NumberInput
                label="Plays to sim"
                description="The best by static equity; the move played there is simmed too"
                min={1}
                max={200}
                value={st.candidates}
                onChange={(v) => set({ candidates: num(v) })}
              />
              <NumberInput
                label="Plies"
                description="Moves each rollout plays after the play"
                min={1}
                max={20}
                value={st.plies}
                onChange={(v) => set({ plies: num(v) })}
              />
              <Switch
                label="Match the move played"
                description="Sim the move played there as much as the leader, on the same luck"
                checked={st.matchPlayed}
                onChange={(e) => set({ matchPlayed: e.currentTarget.checked })}
              />
              <LeafBagInput value={st.endgameLeavesBag} onChange={(n) => set({ endgameLeavesBag: n })} />
            </Stack>
          </Fieldset>

          <Fieldset legend="When to stop">
            <Stack gap="xs">
              <SegmentedControl
                fullWidth
                value={bai ? "bai" : "never"}
                onChange={(v) => set({ stop: v === "bai" ? "99" : "" })}
                data={[
                  { label: "Once the best play is clear", value: "bai" },
                  { label: "When I stop it", value: "never" },
                ]}
              />
              {bai && (
                <>
                  <div>
                    <Text size="sm" fw={500}>
                      Confidence
                    </Text>
                    <Text size="xs" c="dimmed" mb={4}>
                      Best-arm identification: rollouts go to the leader and its closest challenger until the leader is told apart
                    </Text>
                    <SegmentedControl
                      fullWidth
                      size="xs"
                      value={st.stop}
                      onChange={(v) => set({ stop: v })}
                      data={["90", "95", "98", "99", "99.9"].map((c) => ({ label: `${c}%`, value: c }))}
                    />
                  </div>
                  <Group grow align="flex-start">
                    <NumberInput
                      label="Rollout cap per play"
                      description="At most, on average"
                      placeholder="No limit"
                      min={0}
                      step={500}
                      value={blank(st.cap)}
                      onChange={(v) => set({ cap: num(v) })}
                    />
                    <NumberInput
                      label="Leader's rollout cap"
                      description="Stop once the leader has this many"
                      placeholder="No limit"
                      min={0}
                      step={1000}
                      value={blank(st.bestCap)}
                      onChange={(v) => set({ bestCap: num(v) })}
                    />
                  </Group>
                </>
              )}
              <NumberInput
                label="Time limit"
                description={st.infer ? "Seconds; reading their leave takes at most half" : "Seconds"}
                placeholder="None"
                min={0}
                value={blank(st.maxTime)}
                onChange={(v) => set({ maxTime: num(v) })}
              />
            </Stack>
          </Fieldset>
        </Stack>

        <Stack gap="md">
          <Fieldset legend="The opponent">
            <Stack gap="xs">
              <Switch
                label="Read their leave"
                description="From their last play, first; their racks are dealt from the read"
                checked={st.infer}
                onChange={(e) => set({ infer: e.currentTarget.checked })}
              />
              {st.infer && (
                <Switch
                  label="Use the inference settings"
                  description={st.useInferSettings ? readsAs(inferSettings) : "Read as Infer does, with the settings saved in its panel"}
                  checked={st.useInferSettings}
                  onChange={(e) => set({ useInferSettings: e.currentTarget.checked })}
                />
              )}
              {st.infer && !st.useInferSettings && (
                <>
                  <Group grow align="flex-start">
                    <NumberInput
                      label="Mini-sims"
                      description="The read's budget; blank, as many as fit in the time"
                      placeholder="No limit"
                      min={0}
                      step={100}
                      value={blank(st.inferBudget)}
                      onChange={(v) => set({ inferBudget: num(v) })}
                    />
                    <NumberInput
                      label="Read's time limit"
                      description="Seconds; alone, as many mini-sims as fit"
                      placeholder="None"
                      min={0}
                      value={blank(st.inferTime)}
                      onChange={(v) => set({ inferTime: num(v) })}
                    />
                  </Group>
                  <div>
                    <Text size="sm" fw={500}>
                      Two-turn read
                    </Text>
                    <Text size="xs" c="dimmed" mb={6}>
                      Weigh the read by the read of their play before: off, or up to taking it at its word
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
                </>
              )}
              <Switch
                label="Compare with no read"
                description="When the sim reads (here, or Sim with this read): sim the same plays first with their racks at random, and show what the read changes. Twice the time; not where there's nothing to read (the opening, after a pass)."
                checked={st.compare}
                onChange={(e) => set({ compare: e.currentTarget.checked })}
              />
              <TextInput
                label="Tiles known on their rack"
                description="For the next sim only"
                placeholder="None"
                value={st.oppRack}
                onChange={(e) => set({ oppRack: e.currentTarget.value.toUpperCase() })}
                styles={{ input: { fontFamily: "monospace", letterSpacing: 2 } }}
              />
            </Stack>
          </Fieldset>
        </Stack>
      </SimpleGrid>

      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(new SimSettings({ ...useApp.getState().defaults.sim, oppRack: st.oppRack, cycle: true }))}>
          Restore defaults
        </Button>
        <Group gap="xs">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setSimSettings(st);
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
