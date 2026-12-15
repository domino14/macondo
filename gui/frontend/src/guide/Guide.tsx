import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ActionIcon, Badge, Button, CloseButton, Group, Loader, Paper, ScrollArea, Stack, Text, ThemeIcon, Tooltip, UnstyledButton } from "@mantine/core";
import {
  IconArrowLeft,
  IconArrowRight,
  IconBook2,
  IconCheck,
  IconChevronDown,
  IconChevronUp,
  IconCircleDashed,
  IconInfoCircle,
  IconLayoutSidebarLeftCollapse,
  IconLayoutSidebarRightCollapse,
  IconMapPin,
  IconPlayerPlay,
} from "@tabler/icons-react";
import { useApp } from "../store";
import { chapters } from "./chapters";
import type { Chapter, Need, Step } from "./chapters";
import { exampleLabels, openExample, openGuide, useGuide } from "./state";

export { openGuide };
import { targets } from "./targets";
import type { Target } from "./targets";
import "./guide.css";

// The guide: chapters of steps, read beside the app itself. A step says
// what a part of the app does and points at it on screen; its pictures are
// the app's own, so they're never out of date.
//
// A step goes by the app as it is, not by the buttons pressed: it says
// what it needs (an example open, a rack set, a sim finished) and sets up
// what's missing when asked. A step that asks you to do something can be
// shown (Show me), and you go on once it's done, by you or by Show me (or
// skip it). One button at a time is the one to press.
//
// What a step needs is what it takes to start it. Once the step has had
// it, it's under way, and doing it may change what it needed: a play moves
// the board on from the example's position, Infer opens its panel over
// the moves, a comparison closes it. Its needs aren't asked for again
// then; whether it's done says when to go on. (A step visited again starts
// over.) And a step done no longer points at what it asked you to press,
// which doing it may have replaced (Simulate, by Stop) or covered.

// The button at the top of the app that opens the guide.
export function GuideButton({ compact }: { compact: boolean }) {
  return (
    <Tooltip label="Macondo guide (F1)">
      {compact ? (
        <ActionIcon variant="default" style={{ flexShrink: 0 }} onClick={() => openGuide(useGuide.getState().chapter)} aria-label="Macondo guide">
          <IconBook2 size={18} />
        </ActionIcon>
      ) : (
        <Button size="xs" variant="default" style={{ flexShrink: 0 }} leftSection={<IconBook2 size={16} />} onClick={() => openGuide(useGuide.getState().chapter)}>
          Guide
        </Button>
      )}
    </Tooltip>
  );
}

// The guide's panel, over the board, and the ring around the control the
// step points at.
export function Guide({ leftWidth, rightWidth }: { leftWidth: number; rightWidth: number }) {
  const g = useGuide();
  // The app, for whether the step has what it needs (the ring waits).
  const app = useApp();
  // F1 opens and closes it.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "F1") return;
      e.preventDefault();
      const s = useGuide.getState();
      if (s.open) useGuide.setState({ open: false });
      else openGuide(s.chapter);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const inColumn = g.dock === "left" && leftWidth > 0;
  const poolTop = usePoolTop(g.open && inColumn ? leftWidth : 0);
  if (!g.open) return null;
  const chapter = g.chapter === null ? null : chapters[g.chapter];
  const step = chapter?.steps[g.step];
  const ready = !!step && needsOf(step).every((x) => x.ok(app));
  // In the left column, its width, over the scorecard (the pool under it
  // in view); with none, over the board's corner.
  const width = inColumn ? leftWidth - 16 : 400;
  const bottom = inColumn && poolTop !== null ? Math.max(8, window.innerHeight - poolTop + 8) : 16;
  // The room it has, above it the header.
  const room = window.innerHeight - bottom - 56 - 8;
  const side = g.dock === "right" ? { right: rightWidth + 16 } : { left: inColumn ? 8 : 16 };
  return (
    <>
      {step?.target && !g.folded && ready && !step.done?.(app) && <Spotlight target={step.target} />}
      <Paper className="guide-panel" withBorder shadow="xl" style={{ position: "fixed", bottom, width, zIndex: 400, ...side }}>
        <Group justify="space-between" wrap="nowrap" px="sm" py={6} className="guide-title">
          <UnstyledButton onClick={() => useGuide.setState({ chapter: null, step: 0, folded: false })}>
            <Group gap={6} wrap="nowrap">
              <IconBook2 size={16} />
              <Text size="sm" fw={700} truncate>
                {chapter ? chapter.title : "Macondo guide"}
              </Text>
            </Group>
          </UnstyledButton>
          <Group gap={2} wrap="nowrap">
            <Tooltip label={g.dock === "right" ? "Move it to the left" : "Move it to the right"}>
              <ActionIcon size="sm" variant="subtle" onClick={() => useGuide.setState({ dock: g.dock === "right" ? "left" : "right" })} aria-label="Move the guide">
                {g.dock === "right" ? <IconLayoutSidebarLeftCollapse size={16} /> : <IconLayoutSidebarRightCollapse size={16} />}
              </ActionIcon>
            </Tooltip>
            <Tooltip label={g.folded ? "Unfold" : "Fold it out of the way"}>
              <ActionIcon size="sm" variant="subtle" onClick={() => useGuide.setState({ folded: !g.folded })} aria-label={g.folded ? "Unfold the guide" : "Fold the guide"}>
                {g.folded ? <IconChevronUp size={16} /> : <IconChevronDown size={16} />}
              </ActionIcon>
            </Tooltip>
            <CloseButton size="sm" onClick={() => useGuide.setState({ open: false })} aria-label="Close the guide (F1)" />
          </Group>
        </Group>
        {!g.folded && (chapter && step ? <StepView key={`${g.chapter}.${g.step}`} chapter={chapter} step={step} room={room} /> : <Contents room={room} />)}
      </Paper>
    </>
  );
}

// The chapters, to pick one.
function Contents({ room }: { room: number }) {
  return (
    <ScrollArea.Autosize mah={Math.max(120, room - 40)} type="auto">
      <Stack gap={4} p="sm">
        <Text size="sm" c="dimmed" mb={4}>
          Each chapter walks through a part of Macondo on the app itself, on examples built into it: a step points at what it's about,
          sets up what it needs, and <b>Show me</b> does what it asks you to try. The examples replace the game on the board, so save
          yours first (Ctrl+S).
        </Text>
        {chapters.map((c, i) => (
          <UnstyledButton key={c.title} className="guide-chapter" onClick={() => useGuide.setState({ chapter: i, step: 0 })}>
            <Text size="sm" fw={600}>
              {i + 1}. {c.title}
            </Text>
            <Text size="xs" c="dimmed">
              {c.blurb}
            </Text>
          </UnstyledButton>
        ))}
      </Stack>
    </ScrollArea.Autosize>
  );
}

// What a step needs, in order: its example open, then what it asks for.
function needsOf(step: Step): Need[] {
  const ex = step.example;
  const example: Need[] = ex
    ? [{ label: `The example: ${exampleLabels[ex] ?? ex}`, ok: () => useGuide.getState().opened === ex, setup: () => openExample(ex) }]
    : [];
  return [...example, ...(step.needs ?? [])];
}

// Sets up what the step needs that's missing, in order, up to one it has
// to wait for (a search running).
async function setUp(step: Step) {
  for (const n of needsOf(step)) {
    const app = useApp.getState();
    if (n.ok(app)) continue;
    if (n.waiting?.(app)) return;
    await n.setup();
    if (useApp.getState().error) return;
  }
}

// Runs f with the guide busy, an error shown as the app's.
async function busy(f: () => Promise<void> | void) {
  useGuide.setState({ busy: true });
  try {
    await f();
  } catch (e) {
    useApp.setState({ error: e instanceof Error ? e.message : String(e) });
  } finally {
    useGuide.setState({ busy: false });
  }
}

// A step: what it needs, its text, what it points at, and what it shows
// or asks you to do. The button to press is the one filled: set it up,
// then (a step to do) show it or do it, then go on.
function StepView({ chapter, step, room }: { chapter: Chapter; step: Step; room: number }) {
  const g = useGuide();
  const app = useApp();
  const n = chapter.steps.length;
  const needs = needsOf(step);
  const unmet = needs.filter((x) => !x.ok(app));
  const ready = unmet.length === 0;
  // Under way: it has had what it needs since it was opened (its own
  // doing may have changed that since).
  const [begun, setBegun] = useState(ready);
  useEffect(() => {
    if (ready) setBegun(true);
  }, [ready]);
  const underWay = ready || begun;
  const waiting = !underWay && !!unmet[0].waiting?.(app);
  const done = underWay && !!step.done?.(app);
  // Going on waits for what the step needs, and for a step to do, its
  // being done.
  const held = !underWay || (!!step.done && !done);
  const found = useTargetShown(step.target);
  const go = (d: number) => useGuide.setState({ step: Math.max(0, Math.min(n - 1, g.step + d)) });
  const last = g.step === n - 1;
  const show = step.show;
  return (
    <Stack gap={0}>
      <ScrollArea.Autosize mah={Math.max(120, room - 90)} type="auto">
        <Stack gap="xs" p="sm">
          <Group justify="space-between" wrap="nowrap">
            <Text size="xs" c="dimmed" tt="uppercase" fw={700} style={{ letterSpacing: 0.5 }}>
              Step {g.step + 1} of {n}
            </Text>
            <Group gap={3}>
              {chapter.steps.map((_, i) => (
                <UnstyledButton key={i} aria-label={`Step ${i + 1}`} className={i === g.step ? "guide-dot guide-dot-on" : "guide-dot"} onClick={() => useGuide.setState({ step: i })} />
              ))}
            </Group>
          </Group>
          <Text fw={700}>{step.title}</Text>
          {needs.length > 0 && !underWay && (
            <Paper withBorder p={8} className="guide-needs">
              <Text size="xs" fw={700} mb={4}>
                {waiting ? "Waiting for the app:" : "This step needs:"}
              </Text>
              <Stack gap={3}>
                {needs.map((x, i) => {
                  const ok = x.ok(app);
                  const wait = !ok && x === unmet[0] && waiting;
                  return (
                    <Group key={i} gap={6} wrap="nowrap" align="flex-start">
                      <ThemeIcon size={16} variant="light" color={ok ? "teal" : "gray"} style={{ flexShrink: 0, marginTop: 1 }}>
                        {ok ? <IconCheck size={11} /> : wait ? <Loader size={10} /> : <IconCircleDashed size={11} />}
                      </ThemeIcon>
                      <Text size="xs" c={ok ? "dimmed" : undefined}>
                        {x.label}
                      </Text>
                    </Group>
                  );
                })}
              </Stack>
            </Paper>
          )}
          <div className="guide-text">
            <Markdown remarkPlugins={[remarkGfm]} components={{ code: Code }}>
              {keys(step.text)}
            </Markdown>
          </div>
          {step.quote && (
            <Paper withBorder p="xs" className="guide-quote">
              <div className="guide-text">
                <Markdown remarkPlugins={[remarkGfm]}>{step.quote.text}</Markdown>
              </div>
              <Group gap={6} wrap="nowrap" align="flex-start" mt={4}>
                <IconInfoCircle size={14} style={{ marginTop: 2, flexShrink: 0 }} />
                <Text size="xs" c="dimmed">
                  {step.quote.note}
                </Text>
              </Group>
            </Paper>
          )}
          {ready && step.target && !found && !done && (
            <Group gap={6} wrap="nowrap" align="flex-start">
              <IconMapPin size={14} style={{ marginTop: 2, flexShrink: 0 }} />
              <Text size="xs" c="dimmed">
                Not on screen now. {targets[step.target]}.
              </Text>
            </Group>
          )}
          {step.tryIt && underWay && (
            <Paper withBorder p={8} className={done ? "guide-try guide-try-done" : "guide-try"}>
              <Group gap={8} wrap="nowrap" align="flex-start">
                <Badge size="sm" variant={done ? "filled" : "light"} color={done ? "teal" : "blue"} leftSection={done ? <IconCheck size={10} /> : undefined}>
                  {done ? "Done" : "Try it"}
                </Badge>
                <Text size="sm" style={{ flex: 1 }}>
                  {step.tryIt}
                </Text>
              </Group>
            </Paper>
          )}
        </Stack>
      </ScrollArea.Autosize>
      <Group justify="space-between" px="sm" py={8} className="guide-foot" wrap="nowrap">
        <Button size="compact-sm" variant="subtle" leftSection={<IconArrowLeft size={14} />} onClick={() => go(-1)} disabled={g.step === 0}>
          Back
        </Button>
        {!underWay ? (
          <Button size="compact-sm" onClick={() => busy(() => setUp(step))} loading={g.busy || waiting}>
            Set this up
          </Button>
        ) : show ? (
          <Tooltip label={show.note ?? "Does this step in the app"} multiline w={260}>
            <Button
              size="compact-sm"
              variant={held ? "filled" : "default"}
              leftSection={<IconPlayerPlay size={14} />}
              onClick={() => busy(() => show.run(useApp.getState()))}
              loading={g.busy}
            >
              {show.label}
            </Button>
          </Tooltip>
        ) : (
          <span />
        )}
        {held ? (
          <Tooltip label={underWay ? "Go on without doing it" : "Go on without setting it up"}>
            <Button size="compact-sm" variant="subtle" color="gray" onClick={() => (last ? useGuide.setState({ chapter: null, step: 0 }) : go(1))}>
              Skip
            </Button>
          </Tooltip>
        ) : last ? (
          <Button size="compact-sm" onClick={() => useGuide.setState({ chapter: null, step: 0 })}>
            Chapters
          </Button>
        ) : (
          <Button size="compact-sm" rightSection={<IconArrowRight size={14} />} onClick={() => go(1)}>
            Next
          </Button>
        )}
      </Group>
    </Stack>
  );
}

// The text with its keys, <kbd>Ctrl</kbd>, as code marked as a key
// (markdown shows HTML as it's written), which Code draws as keys.
function keys(text: string): string {
  return text.replace(/<kbd>(.*?)<\/kbd>/g, (_, k: string) => "`" + keyMark + k + "`");
}

const keyMark = "\u2063key:";

// Inline code, or a key.
function Code({ children }: { children?: ReactNode }) {
  const t = typeof children === "string" ? children : "";
  return t.startsWith(keyMark) ? <kbd>{t.slice(keyMark.length)}</kbd> : <code>{children}</code>;
}

// The top of the pool of unseen tiles in the left column (column wide;
// 0, not asked for), in the window, followed as it grows and shrinks;
// null when it isn't there.
function usePoolTop(column: number): number | null {
  const [top, setTop] = useState<number | null>(null);
  useEffect(() => {
    if (!column) {
      setTop(null);
      return;
    }
    const check = () => {
      // The pool in the left column (a narrow window has it on the right).
      const pools = [...document.querySelectorAll<HTMLElement>('[data-guide="unseen"]')].map((el) => el.getBoundingClientRect());
      const r = pools.find((r) => r.height > 0 && r.right <= column + 1);
      setTop(r ? Math.round(r.top) : null);
    };
    check();
    const id = window.setInterval(check, 400);
    window.addEventListener("resize", check);
    return () => {
      window.clearInterval(id);
      window.removeEventListener("resize", check);
    };
  }, [column]);
  return top;
}

// The control marked as the target, if it's on screen: the first shown
// (one marked in a closed panel isn't) and not under something else, as
// a drawer or a modal opened over it.
function find(t: Target): HTMLElement | null {
  for (const el of document.querySelectorAll<HTMLElement>(`[data-guide="${t}"]`)) {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && uncovered(el, r)) return el;
  }
  return null;
}

// Whether some of el can be seen: what's at its middle, or near one of its
// corners, is el (or in it, or holds it: a disabled control lets the
// mouse through to what holds it), or is the guide itself, which can lie
// over what it points at.
function uncovered(el: HTMLElement, r: DOMRect): boolean {
  const dx = Math.min(8, r.width / 4);
  const dy = Math.min(8, r.height / 4);
  const points: [number, number][] = [
    [r.left + r.width / 2, r.top + r.height / 2],
    [r.left + dx, r.top + dy],
    [r.right - dx, r.top + dy],
    [r.left + dx, r.bottom - dy],
    [r.right - dx, r.bottom - dy],
  ];
  return points.some(([x, y]) => {
    const hit = document.elementFromPoint(x, y);
    return !!hit && (hit === el || el.contains(hit) || hit.contains(el) || !!hit.closest(".guide-panel"));
  });
}

// Whether the target is on screen, checked as the app changes.
function useTargetShown(t: Target | undefined): boolean {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    if (!t) return;
    const check = () => setShown(!!find(t));
    check();
    const id = window.setInterval(check, 400);
    return () => window.clearInterval(id);
  }, [t]);
  return shown;
}

// A ring around the target, following it as the app moves it; it lets
// clicks through.
function Spotlight({ target }: { target: Target }) {
  const [rect, setRect] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  useEffect(() => {
    let raf = 0;
    let last = "";
    const tick = () => {
      const el = find(target);
      const r = el?.getBoundingClientRect();
      const key = r ? `${r.x},${r.y},${r.width},${r.height}` : "";
      if (key !== last) {
        last = key;
        setRect(r ? { x: r.x, y: r.y, w: r.width, h: r.height } : null);
      }
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, [target]);
  if (!rect) return null;
  const pad = 4;
  return <div className="guide-ring" style={{ left: rect.x - pad, top: rect.y - pad, width: rect.w + 2 * pad, height: rect.h + 2 * pad }} />;
}
