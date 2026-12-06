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
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { SimSettings } from "../../bindings/github.com/domino14/macondo/gui/models";
import { LeafBagInput } from "./LiveAnalysis";
import { TableSize } from "./TableSize";
import { useApp } from "../store";
import { simDefaults } from "./simSettings";

// The sim's settings, grouped: the plays and the rollouts (plies,
// endgames searched); when it stops; the opponent's rack (a read of their
// leave, tiles known); the machine. Saved, they're remembered on this computer.
export function SimSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.simSettings);
  const setSimSettings = useApp((s) => s.setSimSettings);
  const [st, setSt] = useState<SimSettings>(saved);
  const [cores, setCores] = useState(0);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
    GameService.Cores().then(setCores);
  }, [opened, saved]);
  const set = (p: Partial<SimSettings>) => setSt(new SimSettings({ ...st, ...p }));
  // A number input's value: blank is 0, the engine's default or none.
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
                checked={st.matchPlayed !== false}
                onChange={(e) => set({ matchPlayed: e.currentTarget.checked })}
              />
              <Switch
                label="Search endgames"
                description="Score rollouts that reach the endgame by searching it, not playing it out"
                checked={st.endgameLeaves}
                onChange={(e) => set({ endgameLeaves: e.currentTarget.checked })}
              />
              <LeafBagInput value={st.endgameLeavesBag} onChange={(n) => set({ endgameLeavesBag: n })} disabled={!st.endgameLeaves} />
              <TableSize
                value={st.tableMB}
                onChange={(mb) => set({ tableMB: mb })}
                disabled={!st.endgameLeaves}
                sim
                description="Memory for the positions those endgames share, kept from sim to sim: bigger is faster, up to about 1 GB"
              />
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
                description="Seconds"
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
                <>
                  <Group grow align="flex-start">
                    <NumberInput
                      label="Mini-sims"
                      description="The read's budget"
                      placeholder="1000"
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

          <Fieldset legend="Machine">
            <Stack gap="xs">
              <NumberInput
                label="Threads"
                placeholder={cores ? `All ${cores}` : "All"}
                min={0}
                max={cores || undefined}
                value={blank(st.threads)}
                onChange={(v) => set({ threads: num(v) })}
              />
            </Stack>
          </Fieldset>
        </Stack>
      </SimpleGrid>

      <Group justify="space-between" mt="lg">
        <Button variant="subtle" onClick={() => setSt(new SimSettings({ ...simDefaults, oppRack: st.oppRack }))}>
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
