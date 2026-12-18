import { useEffect, useMemo, useState } from "react";
import { drawerSize } from "../phone";
import { useBeside } from "./beside";
import { roundNumbers } from "./rounds";
import {
  Alert,
  Badge,
  Button,
  Code,
  Collapse,
  Drawer,
  Group,
  Loader,
  Modal,
  PasswordInput,
  ScrollArea,
  Select,
  Stack,
  Text,
  TextInput,
  Typography,
} from "@mantine/core";
import { IconChevronDown, IconChevronRight, IconPlayerStopFilled, IconSparkles } from "@tabler/icons-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { ExplainSettings, type ExplainProvider, type ExplainUpdate } from "../../bindings/github.com/domino14/macondo/gui/models";
import type { Model, Price } from "../../bindings/github.com/domino14/macondo/explainer/models";
import { posKey, useApp } from "../store";

// What a typical explanation sends and gets back, in tokens (the prompt,
// sent again with each of the model's calls of its tools, and a few
// hundred words back), for the cost shown beside each model before asking
// it.
const typicalIn = 12000;
const typicalOut = 1200;

// The model select's entry for a model named by hand.
const otherModel = "(other)";

// usd writes a cost: to a tenth of a cent, or finer when it's that small.
export function usd(x: number): string {
  if (x === 0) return "$0";
  if (x < 0.001) return "$" + x.toFixed(5);
  if (x < 0.1) return "$" + x.toFixed(4);
  return "$" + x.toFixed(3);
}

// The price now: an introductory price gives way to its later one.
function priceNow(p: Price): Price {
  if (p.until && p.then && Date.now() >= Date.parse(p.until)) return priceNow(p.then);
  return p;
}

// A price per million tokens.
const per = (x: number) => "$" + (Number.isInteger(x) ? String(x) : x.toFixed(2));

// What a price says, per million tokens, and what a typical explanation
// costs at it.
function priceText(p: Price | null | undefined): string {
  if (!p) return "price not known";
  const now = priceNow(p);
  if (now.in === 0 && now.out === 0) return "free";
  const typical = (typicalIn * now.in + typicalOut * now.out) / 1e6;
  let t = `${per(now.in)} in, ${per(now.out)} out per million tokens · about ${usd(typical)} an explanation`;
  if (p.until && p.then && now === p) {
    t += ` (until ${new Date(p.until).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" })}; then ${per(p.then.in)} in, ${per(p.then.out)} out)`;
  }
  return t;
}

// What a typical explanation costs at a price, "" if it isn't known.
function typicalCost(p: Price | null | undefined): string {
  if (!p) return "";
  const now = priceNow(p);
  if (now.in === 0 && now.out === 0) return "free";
  return `about ${usd((typicalIn * now.in + typicalOut * now.out) / 1e6)}`;
}

// What the best play may be compared with: the move played there (or
// the runner-up, if it's the best), the sim's runner-up, nothing, or a
// play (its notation), as ExplainSettings.vs has them.
const vsPlayed = "";
const vsRunnerUp = "runner-up";
const vsNone = "none";

// The plays an explanation can compare the best with at the position
// shown, and which by default: the user's pinned play, else the move
// played there (the runner-up if it turns out to be the best), else the
// runner-up. A finished sim of the position offers its plays too.
function useCompareChoices(): { data: { group: string; items: { value: string; label: string }[] }[]; first: string } {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const pins = useApp((s) => s.pinned[posKey(s)]) ?? [];
  const sim = useApp((s) => s.sim);
  const played = game?.turns[turn]?.move.trim();
  const pinned = pins.map((p) => ({ value: p.move.siu, label: `${p.move.move.trim()} (pinned)` }));
  const usual = [
    ...(played ? [{ value: vsPlayed, label: `${played}, the move played (or the runner-up, if it's the best)` }] : []),
    { value: vsRunnerUp, label: "The sim's runner-up" },
    { value: vsNone, label: "Nothing" },
  ];
  const simmed = game && sim && !sim.running && sim.line === game.line && sim.turn === turn ? sim : null;
  const taken = new Set(pinned.map((p) => p.value));
  const others = (simmed?.plays ?? []).slice(1).filter((p) => !taken.has(p.move.siu)).map((p) => ({ value: p.move.siu, label: p.move.move.trim() }));
  const data = [
    ...(pinned.length ? [{ group: "Your pinned plays", items: pinned }] : []),
    { group: "Compare with", items: usual },
    ...(others.length ? [{ group: "Another of the sim's plays", items: others }] : []),
  ];
  return { data, first: pinned[0]?.value ?? (played ? vsPlayed : vsRunnerUp) };
}

// A gate before an explanation: ask() shows who it would be sent to and
// about what it costs (a model run on this computer is free), and what
// the best play is compared with (useCompareChoices), and starts it once
// confirmed. The returned element (the dialog) goes in the page.
export function useExplainGate(): [() => void, React.ReactElement] {
  const settings = useApp((s) => s.explainSettings);
  const [providers] = useProviders(true);
  const [open, setOpen] = useState(false);
  const { data, first } = useCompareChoices();
  const [vs, setVs] = useState(first);
  const provider = providers.find((p) => p.name === settings.provider) ?? providers.find((p) => p.configured) ?? null;
  const modelID = settings.model || provider?.default || "";
  const model = provider?.models?.find((m) => m.id === modelID);
  const cost = provider?.local ? "free" : typicalCost(model?.price);
  const ask = () => {
    setVs(first);
    setOpen(true);
  };
  const dialog = (
    <Modal opened={open} onClose={() => setOpen(false)} title="Explain the best play?" size="md" centered>
      <Stack gap="sm">
        <Text size="sm">
          {provider?.local ? "Ask" : "Send this position to"} {provider?.label ?? "the provider set"} ({model?.label ?? modelID})?{" "}
          {cost === "free" ? "It's free." : cost ? `An explanation costs ${cost}.` : "The app doesn't know what it costs."}
        </Text>
        <Select
          label="Compare the best play with"
          description="The explanation says why the best play beats it"
          data={data}
          value={vs}
          onChange={(v) => v !== null && setVs(v)}
          allowDeselect={false}
          searchable
          comboboxProps={{ withinPortal: true }}
        />
        <Group justify="flex-end" gap="xs">
          <Button size="xs" variant="default" onClick={() => setOpen(false)}>
            No
          </Button>
          <Button
            size="xs"
            data-autofocus
            onClick={() => {
              setOpen(false);
              useApp.getState().startExplain(vs);
            }}
          >
            {provider?.local ? "Explain" : "Yes, send it"}
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
  return [ask, dialog];
}

// The providers, as the app offers them (with whether each has a key).
function useProviders(opened: boolean): [ExplainProvider[], () => void] {
  const [providers, setProviders] = useState<ExplainProvider[]>([]);
  const load = () => {
    GameService.ExplainProviders().then(setProviders);
  };
  useEffect(() => {
    if (opened) load();
  }, [opened]);
  return [providers, load];
}

// Who explains: a provider (its API key kept in Macondo's config.yaml) and
// one of its models, the cheapest by default. What the best play is
// compared with is asked each time (useExplainGate).
export function ExplainSettingsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const saved = useApp((s) => s.explainSettings);
  const setExplainSettings = useApp((s) => s.setExplainSettings);
  const [st, setSt] = useState<ExplainSettings>(saved);
  const [providers, reload] = useProviders(opened);
  const [orModels, setOrModels] = useState<Model[] | null>(null);
  const [orError, setOrError] = useState<string | null>(null);
  const [key, setKey] = useState("");
  const [changingKey, setChangingKey] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);
  useEffect(() => {
    if (!opened) return;
    setSt(saved);
    setKey("");
    setChangingKey(false);
    setKeyError(null);
  }, [opened, saved]);
  const set = (p: Partial<ExplainSettings>) => setSt(new ExplainSettings({ ...st, ...p }));
  const configured = providers.find((p) => p.configured);
  const provider = providers.find((p) => p.name === st.provider) ?? configured ?? providers[0];
  const openrouter = provider?.name === "openrouter";
  useEffect(() => {
    if (!opened || !openrouter || orModels) return;
    GameService.OpenRouterModels()
      .then((ms) => setOrModels(ms))
      .catch((e) => setOrError(e instanceof Error ? e.message : String(e)));
  }, [opened, openrouter, orModels]);

  // The models offered: the provider's own picks, then (OpenRouter) every
  // model it serves that can call the explainer's tools.
  const models = useMemo(() => {
    const m = new Map<string, Model>();
    for (const x of provider?.models ?? []) m.set(x.id, x);
    // OpenRouter's own prices, live; the picks keep their labels.
    if (openrouter)
      for (const x of orModels ?? []) {
        const pick = m.get(x.id);
        m.set(x.id, pick ? { ...x, label: pick.label } : x);
      }
    return m;
  }, [provider, openrouter, orModels]);
  // The models to pick from: the provider's picks (cheapest first), then
  // (OpenRouter) the rest it serves, and any other by name.
  const item = (id: string) => ({ value: id, label: models.get(id)?.label ?? id });
  const picks = (provider?.models ?? []).map((x) => x.id);
  const other = { value: otherModel, label: "Another model, by name…" };
  const data =
    openrouter && orModels
      ? [
          { group: "Suggested", items: picks.map(item) },
          { group: "Every model OpenRouter serves that can use tools", items: [...models.keys()].filter((id) => !picks.includes(id)).sort().map(item) },
          { group: "Other", items: [other] },
        ]
      : [...picks.map(item), other];
  const model = st.model || provider?.default || "";
  const chosen = models.get(model);
  const [naming, setNaming] = useState(false);
  useEffect(() => setNaming(!!st.model && !models.has(st.model)), [opened, provider?.name, models.size]);

  const saveKey = async () => {
    if (!provider) return;
    setKeyError(null);
    try {
      await GameService.SetExplainKey(provider.name, key);
      setKey("");
      setChangingKey(false);
      reload();
    } catch (e) {
      setKeyError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <Modal opened={opened} onClose={onClose} title="Explanation settings" size="lg" centered>
      <Stack gap="md">
        <Text size="sm" c="dimmed">
          A language model explains why the sim's best play is best, from what the sim saw. The sim shown is explained if
          it has finished (or you stopped it); otherwise the app sims first, by the simulation settings. When those read the
          opponent's rack, it sims once without the read too, so the explanation can say what the read changed.
        </Text>
        <Select
          label="Provider"
          description={provider?.note ? `Prices: ${provider.note}` : undefined}
          data={providers.map((p) => ({ value: p.name, label: p.label + (p.hasKey ? "" : " (no key yet)") }))}
          value={provider?.name ?? null}
          onChange={(v) => v && set({ provider: v, model: "" })}
          allowDeselect={false}
        />
        {provider && !provider.local && (
          <Stack gap={4}>
            <Text size="sm" fw={500}>
              API key
            </Text>
            {provider.hasKey && !changingKey ? (
              <Group gap="xs">
                <Badge color="green" variant="light">
                  Saved
                </Badge>
                <Text size="xs" c="dimmed">
                  as {provider.keyConfig} in Macondo's config.yaml
                </Text>
                <Button size="compact-xs" variant="subtle" onClick={() => setChangingKey(true)}>
                  Change
                </Button>
              </Group>
            ) : (
              <Group gap="xs" align="flex-start" wrap="nowrap">
                <PasswordInput
                  style={{ flex: 1 }}
                  placeholder={`Your ${provider.label} API key`}
                  description={`Kept as ${provider.keyConfig} in Macondo's config.yaml, on this computer`}
                  // Under the box, so that Save key lines up with it.
                  inputWrapperOrder={["label", "input", "description", "error"]}
                  value={key}
                  onChange={(e) => setKey(e.currentTarget.value)}
                  error={keyError}
                />
                <Button onClick={saveKey} disabled={!key.trim()}>
                  Save key
                </Button>
              </Group>
            )}
          </Stack>
        )}
        {provider?.local && (
          <Text size="xs" c="dimmed">
            Runs on this computer, free: llama-server at the llamacpp-base-url in Macondo's config.yaml.
          </Text>
        )}
        <Select
          label="Model"
          description={chosen && !naming ? priceText(chosen.price) : undefined}
          data={data}
          value={naming ? otherModel : model}
          onChange={(v) => {
            if (v === otherModel) {
              setNaming(true);
              set({ model: "" });
            } else if (v) {
              setNaming(false);
              set({ model: v === provider?.default ? "" : v });
            }
          }}
          allowDeselect={false}
          searchable={openrouter}
          limit={1000}
          maxDropdownHeight={360}
          renderOption={({ option }) => {
            if (option.value === otherModel) return <Text size="sm">{option.label}</Text>;
            const m = models.get(option.value);
            return (
              <Stack gap={0}>
                <Text size="sm">
                  {m?.label ?? option.value}
                  {option.value === provider?.default && (
                    <Text span size="xs" c="dimmed">
                      {"  "}(default)
                    </Text>
                  )}
                </Text>
                <Text size="xs" c="dimmed">
                  {option.value} · {priceText(m?.price)}
                </Text>
              </Stack>
            );
          }}
        />
        {naming && (
          <TextInput
            label="Model name"
            description={
              st.model && models.has(st.model)
                ? priceText(models.get(st.model)!.price)
                : `As ${provider?.label} names it in its API. The app doesn't know its price, so it won't show what an explanation cost.`
            }
            placeholder={provider?.default}
            value={st.model}
            onChange={(e) => set({ model: e.currentTarget.value.trim() })}
          />
        )}
        {openrouter && orError && (
          <Text size="xs" c="red">
            OpenRouter's list of models didn't load: {orError}
          </Text>
        )}
        <Group justify="flex-end">
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              setExplainSettings(st);
              onClose();
            }}
          >
            Save
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}

// What an explanation is doing while it runs.
function stageText(u: ExplainUpdate, label: string): string {
  switch (u.stage) {
    case "sim-baseline":
      return "Simming without a read of the opponent's rack, to see what the read changes";
    case "sim":
      return "Simming the best plays";
    case "asking":
      return `Asking ${u.model} (${label})` + (u.ms >= 1000 ? ` · ${Math.floor(u.ms / 1000)} s` : "");
  }
  return "";
}

// The explanation: what's under way, then the model's explanation, who
// gave it and what it cost; the prompt sent; and the play to compare with
// for another.
export function Explanation() {
  const ex = useApp((s) => s.explain);
  const open = useApp((s) => s.explainOpen);
  const game = useApp((s) => s.game);
  const { openExplain, stopExplain, setTurn } = useApp.getState();
  const [providers] = useProviders(open);
  const [askExplain, explainGate] = useExplainGate();
  const [showPrompt, setShowPrompt] = useState(false);
  useEffect(() => setShowPrompt(false), [ex?.id]);
  const label = providers.find((p) => p.name === ex?.provider)?.label ?? ex?.provider ?? "";

  useBeside("explain", open && !!game, 520);
  return (
    <Drawer
      opened={open && !!game}
      onClose={() => openExplain(false)}
      position="right"
      size={drawerSize(520)}
      withOverlay={false}
      lockScroll={false}
      title={
        <Group gap={6}>
          <IconSparkles size={16} />
          <Text fw={700}>
            Explanation
            {ex?.best && (
              <Text span ff="monospace" fw={700}>
                {" "}
                · {ex.best}
              </Text>
            )}
          </Text>
        </Group>
      }
      styles={{
        inner: { top: 56, height: "calc(100% - 56px)" },
        content: { height: "100%" },
        body: { height: "calc(100% - 60px)", display: "flex", flexDirection: "column" },
      }}
    >
      {!ex ? (
        <Text size="sm" c="dimmed">
          No explanation yet.
        </Text>
      ) : (
        <ScrollArea style={{ flex: 1, minHeight: 0 }}>
          <Stack gap="sm" pr="sm">
            <Text size="xs" c="dimmed">
              <Text span size="xs" c="blue" style={{ cursor: "pointer" }} onClick={() => setTurn(ex.turn)}>
                Round {(game && roundNumbers(game)[ex.turn]) ?? ex.turn + 1}
              </Text>
              {ex.best && (
                <>
                  {" "}
                  · why {ex.best}
                  {ex.playedBest ? ", the move played here," : ""} is the sim's pick
                </>
              )}
              {ex.compared && <> over {ex.compared}</>}
              {ex.read && <> · with a read of the opponent's rack{ex.baseline ? " (and without one, to compare)" : ""}</>}
            </Text>
            {ex.running && (
              <Group gap="xs" wrap="nowrap">
                <Loader size="xs" />
                <Text size="sm" style={{ flex: 1 }}>
                  {stageText(ex, label)}
                </Text>
                <Button size="compact-xs" color="red" leftSection={<IconPlayerStopFilled size={12} />} onClick={stopExplain}>
                  Stop
                </Button>
              </Group>
            )}
            {ex.stage === "stopped" && (
              <Text size="sm" c="dimmed">
                Stopped.
              </Text>
            )}
            {ex.error && (
              <Alert color="red" variant="light" title="No explanation">
                {ex.error}
              </Alert>
            )}
            {ex.stage === "done" && (
              <>
                <Typography style={{ fontSize: "var(--mantine-font-size-sm)" }}>
                  <Markdown remarkPlugins={[remarkGfm]}>{ex.text}</Markdown>
                </Typography>
                <Cost ex={ex} label={label} />
                <Group gap="xs" align="flex-end" wrap="nowrap">
                  <Button size="xs" variant="default" onClick={askExplain}>
                    Explain again
                  </Button>
                  {explainGate}
                </Group>
                <Group gap={4} style={{ cursor: "pointer" }} onClick={() => setShowPrompt(!showPrompt)}>
                  {showPrompt ? <IconChevronDown size={14} /> : <IconChevronRight size={14} />}
                  <Text size="xs" c="dimmed">
                    What was sent to the model
                  </Text>
                </Group>
                <Collapse in={showPrompt}>
                  <Code block style={{ whiteSpace: "pre-wrap", fontSize: 11 }}>
                    {ex.prompt}
                  </Code>
                </Collapse>
              </>
            )}
          </Stack>
        </ScrollArea>
      )}
    </Drawer>
  );
}

// Who explained, the tokens and what it cost.
function Cost({ ex, label }: { ex: ExplainUpdate; label: string }) {
  const n = (x: number) => x.toLocaleString();
  return (
    <Stack gap={2} pt={4} style={{ borderTop: "1px solid var(--mantine-color-default-border)" }}>
      <Text size="xs">
        <Text span fw={600} size="xs">
          {ex.model}
        </Text>{" "}
        ({label})
        {ex.inputTokens > 0 && (
          <>
            {" "}
            · {ex.tokensEstimated ? "about " : ""}
            {n(ex.inputTokens)} tokens in, {n(ex.outputTokens)} out
          </>
        )}
        {" "}· {Math.round(ex.ms / 1000)} s
      </Text>
      <Text size="xs">
        Estimated cost:{" "}
        <Text span fw={600} size="xs">
          {ex.costKnown ? (ex.tokensEstimated ? "at least " : "") + usd(ex.cost) : ex.inputTokens > 0 ? "not known (no price for this model)" : "not known"}
        </Text>
      </Text>
      {ex.costKnown && ex.costNote && (
        <Text size="xs" c="dimmed">
          {ex.costNote.charAt(0).toUpperCase() + ex.costNote.slice(1)}.
        </Text>
      )}
    </Stack>
  );
}
