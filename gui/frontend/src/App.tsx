import { useEffect, useMemo, useRef, useState } from "react";
import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import { Analysis, Batch, Endgame, Explain, Infer, Menu as MenuEvent, OpenFile, Peg, PegOrder, Sim, Volunteer } from "../bindings/events";
import type { GameView } from "../bindings/github.com/domino14/macondo/gui/models";
import { Events } from "@wailsio/runtime";
import {
  ActionIcon,
  Alert,
  AppShell,
  Button,
  Center,
  Group,
  Menu,
  Modal,
  Paper,
  Popover,
  Select,
  SegmentedControl,
  Stack,
  Switch,
  Tabs,
  Text,
  TextInput,
  Title,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { useHotkeys, useMediaQuery } from "@mantine/hooks";
import icon from "../../build/appicon.svg";
import {
  IconBook2,
  IconBooks,
  IconReportAnalytics,
  IconDots,
  IconChevronLeft,
  IconChevronRight,
  IconChevronsLeft,
  IconChevronsRight,
  IconArrowLeft,
  IconClipboardCopy,
  IconDeviceFloppy,
  IconDownload,
  IconFolderOpen,
  IconHeartHandshake,
  IconKeyboard,
  IconLock,
  IconLockOpen,
  IconMaximize,
  IconMenu2,
  IconMinimize,
  IconPhotoDown,
  IconPalette,
  IconPlus,
  IconRefresh,
  IconSettings,
} from "@tabler/icons-react";
import { Board, drawn3D } from "./board/Board";
import { boardColors, tileColors } from "./board/studio";
import { Moves } from "./panels/Moves";
import { Players } from "./panels/Players";
import { Scorecard } from "./panels/Scorecard";
import { NewGame } from "./panels/NewGame";
import { BotToolbar } from "./bot/BotToolbar";
import { useBot } from "./bot/bot";
import { fit, useFit } from "./fit";
import { GameOver, PlayPanel } from "./bot/PlayPanel";
import { SimDetails } from "./panels/SimDetails";
import { Inference } from "./panels/Inference";
import { PegExplorer } from "./panels/PegExplorer";
import { Explanation } from "./panels/Explain";
import { VolunteerModal, VolunteerScreen } from "./panels/Volunteer";
import { AnalysisButton, GameAnalysis } from "./panels/Analysis";
import { LibraryButton, LibraryModal } from "./panels/Library";
import { LoadSearch } from "./panels/LoadSearch";
import { FindGamesModal } from "./panels/FindGames";
import { EngineInfo } from "./panels/EngineInfo";
import { AppSettingsModal } from "./panels/AppSettings";
import { AboutModal } from "./panels/About";
import { AllNotesModal } from "./panels/WhatsNew";
import { ShortcutsModal } from "./panels/Shortcuts";
import { ErrorNotice, LexiconNotice } from "./panels/ErrorNotice";
import { QuitModal, RackCutModal, ReplaceModal } from "./panels/QuitModal";
import { SaveLineModal } from "./panels/SaveLine";
import { UpdateNotice, installLabel, useInstallable } from "./panels/UpdateNotice";
import { WhatsNewButton } from "./panels/WhatsNew";
import { LexiconBadge } from "./panels/Challenge";
import { Turn } from "./panels/Turn";
import { PlayCard, usePlacing } from "./panels/PlayCard";
import { type Placed, leave } from "./editor/placement";
import { GAP, placesOf, usedBy, wholeRack } from "./editor/rack";
import { type From, type Held, cancelDrag, press, useDrag } from "./board/drag";
import { blankAs, choicesOf, typedTiles, splitRack, tileFace, tileKeys, typedTile, without } from "./tiles";
import { editLocked, searchAllowed } from "./limits";
import { savePicture } from "./board/picture";
import { Unseen } from "./panels/Unseen";
import { picksOf, posKey, rackToPlay, savedAs, useApp, waitsForComputer } from "./store";
import { useScrollTop } from "./scrollTop";
import { useBesideWidth } from "./panels/beside";
import { fileName, isMac, isPhone, isWeb, mod, saveLabel, savesInBrowser, shiftMod } from "./phone";
import { backLink } from "./web/back";
import { guide } from "./guide/targets";
import { Guide, GuideButton, openGuide } from "./guide/Guide";
import type { BoardStyle, ColorMode } from "./store";
import { followsWoogles } from "./board/look";

// The way back from the analysis board: to the game room it was opened
// from, or on Woogles to Woogles; null in the desktop app, or opened from
// elsewhere. (Read once boot has said whether it's on Woogles.)
const back = isWeb ? backLink(followsWoogles()) : null;

// A header item that keeps its size when the header is short of room.
const noShrink = { flexShrink: 0 };

// The columns beside the board, and the window width from which there are
// two of them (the scorecard's on the left), which leaves the board at
// least 510 pixels.
const leftWidth = 360;
const rightWidth = 500;
const threeColumns = 1370;

// OMGNums' tiles by the keys that type them: digits, and the operators,
// by their own keys or ASCII (- for −, * or x for ×, / for ÷).
const omgKeys: Record<string, string> = { "+": "+", "-": "−", "−": "−", "*": "×", x: "×", X: "×", "×": "×", "/": "÷", "÷": "÷", "=": "=" };

// The tile a key types on the board, or null: a letter, or a key of
// tileKeys (Spanish's 1 for CH; Shift, asking for a blank, doesn't change
// which: Shift+1 is 1). In OMGNums, a digit or an operator (Shift+8 is
// *, which is ×), or [, which starts a tile of 10 to 20.
function typed(e: KeyboardEvent, game: GameView | null): string | null {
  if (game?.variant === "omgnums") {
    if (omgKeys[e.key]) return omgKeys[e.key];
    if (/^[0-9]$/.test(e.key)) return e.key;
    if (/^(Digit|Numpad)[0-9]$/.test(e.code) && !e.shiftKey) return e.code.slice(-1);
    return e.key === "[" || e.code === "BracketLeft" ? "[" : null;
  }
  const key = /^Digit[0-9]$/.test(e.code) ? e.code.slice(5) : e.code === "BracketLeft" ? "[" : e.key;
  if (key.length !== 1) return null;
  const letters = (game?.alphabet ?? []).map((a) => a.letter);
  if (tileKeys(letters).some(([k]) => k === key.toUpperCase())) return typedTile(key, letters);
  return /\p{L}/u.test(key) ? key.toUpperCase() : null;
}

// The play the sim's details are of, while they're open on the position
// shown.
function simDetailsPlay({ game, turn, sim, details }: Pick<ReturnType<typeof useApp.getState>, "game" | "turn" | "sim" | "details">) {
  if (!details || !game || !sim || sim.line !== game.line || sim.turn !== turn) return undefined;
  return sim.plays.find((p) => p.move.siu === details.play) ?? sim.plays[0];
}

// Whether a key typed asks for a blank: Shift with it, or a capital with
// neither Shift nor Caps Lock. An on-screen keyboard (a phone's, driving a
// remote desktop) can send the capital alone.
function asksBlank(e: KeyboardEvent): boolean {
  return e.shiftKey || (/^\p{Lu}$/u.test(e.key) && !e.getModifierState("CapsLock"));
}

export default function App() {
  const volunteering = useApp((s) => !!s.volunteer?.running);
  const [source, setSource] = useState("");
  // The game named on the command line; volunteering, if it is under way
  // (the page reloaded).
  useEffect(() => {
    GameService.Initial().then(async (s) => {
      // None named: the game kept when the app last quit without asking,
      // if there is one (not in a browser, which keeps its own).
      if (!s) {
        if (!isWeb) await useApp.getState().reopen();
        return;
      }
      setSource(s);
      if (!(await useApp.getState().load(s))) return;
      // The page's turn= (the analysis board's), once the game is in.
      const { initialTurn, game, setTurn } = useApp.getState();
      if (initialTurn !== null && game) setTurn(Math.min(initialTurn, game.turns.length));
    });
    GameService.VolunteerState().then((u) => {
      if (u?.running) useApp.getState().onVolunteer(u);
    });
  }, []);

  // A sim's updates, once a second while it runs.
  useEffect(() => Events.On(Sim, (e) => useApp.getState().onSim(e.data)), []);
  // An endgame search's, at its progress reports and each depth it
  // finishes.
  useEffect(() => Events.On(Endgame, (e) => useApp.getState().onEndgame(e.data)), []);
  useEffect(() => Events.On(Infer, (e) => useApp.getState().onInfer(e.data)), []);
  useEffect(() => Events.On(Peg, (e) => useApp.getState().onPeg(e.data)), []);
  useEffect(() => Events.On(PegOrder, (e) => useApp.getState().onPegOrder(e.data)), []);
  useEffect(() => Events.On(Explain, (e) => useApp.getState().onExplain(e.data)), []);
  useEffect(() => Events.On(Volunteer, (e) => useApp.getState().onVolunteer(e.data)), []);
  useEffect(() => Events.On(Analysis, (e) => useApp.getState().onAnalysis(e.data)), []);
  useEffect(() => Events.On(Batch, (e) => useApp.getState().onBatch(e.data)), []);
  useEffect(() => {
    GameService.BatchState().then((u) => u && useApp.getState().onBatch(u));
  }, []);

  // While volunteering, the app is the volunteer's: the rest (and its
  // keys) comes back when it stops.
  return volunteering ? <VolunteerScreen /> : <Workbench source={source} setSource={setSource} />;
}

// The Mac's apps have the menu bar (menu.go); Windows' and Linux's, a
// menu in the toolbar (AppMenu).

// AppMenu is the toolbar's menu on Windows and Linux: what the Mac's menu
// bar has, under its menus' names, the toolbar's buttons' actions among
// them. run takes an action, as menu.go names it.
function AppMenu({ run }: { run: (action: string) => void }) {
  const game = useApp((s) => s.game);
  const installable = useInstallable();
  const item = (action: string, label: string, keys?: string, needsGame = false) => (
    <Menu.Item
      onClick={() => run(action)}
      disabled={needsGame && !game}
      rightSection={
        keys && (
          <Text size="xs" c="dimmed">
            {keys}
          </Text>
        )
      }
    >
      {label}
    </Menu.Item>
  );
  return (
    <Menu position="bottom-end" withinPortal width={240}>
      <Menu.Target>
        <Tooltip label="Menu">
          <ActionIcon variant="default" aria-label="Menu">
            <IconMenu2 size={18} />
          </ActionIcon>
        </Tooltip>
      </Menu.Target>
      <Menu.Dropdown>
        <Menu.Label>File</Menu.Label>
        {item("new-game", "New game…", `${mod}N`)}
        {item("open", "Open…", `${mod}O`)}
        {item("library", "Library", `${mod}L`)}
        {item("find-games", "Find games…")}
        {item("save-gcg", "Save", `${mod}S`, true)}
        {item("save-gcg-as", "Save as GCG…", `${shiftMod}S`, true)}
        {item("copy-cgp", "Copy position as CGP", undefined, true)}
        {item("settings", "Settings…", `${mod},`)}
        {installable && (
          <Menu.Item leftSection={<IconDownload size={16} />} onClick={() => useApp.getState().askInstall()}>
            {installLabel(installable)}
          </Menu.Item>
        )}
        <Menu.Divider />
        <Menu.Label>Game</Menu.Label>
        {item("analysis", "Analyze game", undefined, true)}
        {item("volunteer", "Volunteer…")}
        <Menu.Divider />
        <Menu.Label>View</Menu.Label>
        {item("full-view", "Full screen", undefined, true)}
        <Menu.Divider />
        <Menu.Label>Help</Menu.Label>
        {item("guide", "Macondo guide", "F1")}
        {item("shortcuts", "Keyboard shortcuts", "?")}
        {item("release-notes", "Release notes")}
        {item("about", "About Macondo")}
      </Menu.Dropdown>
    </Menu>
  );
}

// The app: a game on the board, and its analysis.
function Workbench({ source, setSource }: { source: string; setSource: (s: string) => void }) {
  // Browse all games: the library's finder, or in the browser (no library)
  // the finder alone.
  const [browsing, setBrowsing] = useState(false);
  const browse = () => (isWeb ? setBrowsing(true) : useApp.getState().openLibrary(true, "find"));
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  // The GCG file Save saves to again, "" if it asks where.
  const savedFile = useApp((s) => savedAs(s)?.file ?? "");
  const { load, openFile, step, setTurn, toggleView, openVolunteer, exportGCG, saveGame, copyCGP, clearNotice } = useApp.getState();
  // What the header has room for (fit.ts), by all that changes its items.
  const headerRow = useRef<HTMLDivElement>(null);
  const bot = useBot();
  const batch = useApp((s) => s.batch);
  const notesSeen = useApp((s) => s.notesSeen);
  const look = useApp((s) => s.look.style);
  const fitted = useFit(
    headerRow,
    [game?.lexicon, bot.active, bot.thinking, bot.level, bot.error, game?.mode, batch?.running && batch.games.length, busy, notesSeen, look].join(" "),
  );
  const roomy = fitted < fit.icons;
  const brief = fitted >= fit.brief;
  // The browser's board has no menu for what these leave out.
  const inMenu = !isWeb && fitted >= fit.menu;
  const least = !isWeb && fitted >= fit.least;
  // A wide window: three columns, the scorecard and the bag on the left
  // (in view when a panel opens over the right), the board, the turn
  // and the moves on the right. A narrower one: all of them on the right.
  const wide = useMediaQuery(`(min-width: ${threeColumns}px)`, true);
  // The left column, with a game to show in it.
  const left = wide && game ? leftWidth : 0;
  const notice = useApp((s) => s.notice);
  const [starting, setStarting] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [notesOpen, setNotesOpen] = useState(false);
  const fullView = useApp((s) => s.fullView);

  // The menus' actions, the Mac's menu bar's (menu.go) and the toolbar's
  // menu elsewhere (AppMenu): each does what its button does.
  const runMenu = (action: string) => {
    const s = useApp.getState();
    switch (action) {
      case "about":
        return setAboutOpen(true);
      case "settings":
        return setSettingsOpen(true);
      case "open":
        return openFile();
      case "library":
        return s.openLibrary(true);
      case "find-games":
        return s.openLibrary(true, "find");
      case "new-game":
        return setStarting(true);
      case "save-gcg":
        return s.game && lookAllowed(s.game, "record") && saveGame();
      case "save-gcg-as":
        return s.game && lookAllowed(s.game, "record") && exportGCG();
      case "copy-cgp":
        return s.game && lookAllowed(s.game, "position") && copyCGP();
      case "analysis":
        return s.game && lookAllowed(s.game, "analysis") && s.openAnalysis(true);
      case "volunteer":
        return openVolunteer(true);
      case "full-view":
        return s.game && s.setFullView(!s.fullView);
      case "guide":
        return openGuide();
      case "shortcuts":
        return setShortcutsOpen(true);
      case "release-notes":
        return setNotesOpen(true);
    }
  };
  const menuRef = useRef(runMenu);
  menuRef.current = runMenu;
  useEffect(() => Events.On(MenuEvent, (e) => menuRef.current(e.data)), []);
  // A file given to the app while it runs: dropped on its icon, or opened
  // with it from the Finder.
  useEffect(
    () =>
      Events.On(OpenFile, async (e) => {
        if (await load(e.data)) setSource(e.data);
      }),
    [load],
  );

  // While the arrow is out, letters go to the board (before the hotkeys,
  // so that typing V doesn't change the view).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
      const s = useApp.getState();
      // While a tile is dragged, Esc lets it go back and other keys wait.
      if (useDrag.getState().drag) {
        if (e.key === "Escape") cancelDrag();
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      // Tiles are on the board, typed or dragged there.
      const placing = !!s.arrow || s.placed.length > 0;
      // Enter makes the play being placed, or the move picked in a list;
      // so does Ctrl+Enter, as in Quackle. Shift+Enter pins it to the
      // move list instead, as Quackle's Enter adds it to its choices.
      // With a sim's details open, the move is the play they're of, which
      // is the one on the board.
      const picked = simDetailsPlay(s)?.move ?? s.selected;
      if (e.key === "Enter" && !e.altKey && (placing || s.blankFor ? !s.blankFor : picked)) {
        const pin = e.shiftKey && !e.ctrlKey && !e.metaKey;
        // Of several moves picked none is made: they can be pinned.
        const several = picked === s.selected && picksOf(s).length > 1;
        if (placing) (pin ? s.pinPlay : s.commitPlay)();
        else if (several) pin && s.pinPicks();
        else if (picked) (pin ? s.pin : s.commitMove)(picked);
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (!s.arrow && !s.blankFor) {
        // A move picked in the list: Esc puts it back. Space with no
        // arrow out edits the rack, as on liwords.
        if (s.placed.length) {
          if (e.key !== "Escape") return;
          s.cancelPlay();
        } else if (s.selected && e.key === "Escape") s.select(null);
        else if (e.key === " " && !s.editingRack) s.editRack(true);
        else if (e.key === "Escape" && s.fullView) s.setFullView(false);
        else return;
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      if (s.blankFor) {
        // The blank's letter, picked by typing it.
        if (e.key === "Escape") s.placeBlank(null);
        else if (s.game?.variant === "omgnums" && typed(e, s.game) === "[") return;
        else if (typed(e, s.game)) s.placeBlank(typed(e, s.game));
        else return;
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      if (e.key === "Escape") s.cancelPlay();
      else if (e.key === "Backspace") s.backspace();
      else if (e.key === " ") s.space();
      else if (typed(e, s.game) === "[" && s.game?.variant === "omgnums") s.typeNumber();
      else if (typed(e, s.game)) s.type(typed(e, s.game)!, asksBlank(e) && s.game?.variant !== "omgnums");
      else return;
      e.preventDefault();
      e.stopPropagation();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);

  const last = () => setTurn(Number.MAX_SAFE_INTEGER);
  useHotkeys([
    ["ArrowLeft", () => step(-1)],
    ["ArrowRight", () => step(1)],
    // The rack's buttons' keys, as on liwords.
    ["ArrowDown", () => useApp.getState().recallTiles()],
    ["ArrowUp", () => useApp.getState().shuffleRack()],
    [",", () => step(-1)],
    [".", () => step(1)],
    ["PageUp", () => step(-1)],
    ["PageDown", () => step(1)],
    ["Home", () => setTurn(0)],
    ["End", last],
    // Quackle's keys for these (not in a browser, which keeps Ctrl+F for
    // finding in the page).
    ...(isWeb
      ? []
      : ([
          ["mod+b", () => step(-1)],
          ["mod+f", () => step(1)],
        ] as [string, () => void][])),
    ["mod+Home", () => setTurn(0)],
    ["mod+End", last],
    ["v", () => drawn3D(useApp.getState().look.style) && toggleView()],
    ["shift+?", () => setShortcutsOpen(true)],
    ["mod+o", () => openFile()],
    ["mod+s", () => saveGame()],
    // In a browser Save keeps the game there, and Download as GCG is its
    // button's.
    ...(savesInBrowser ? [] : ([["mod+shift+s", () => useApp.getState().game && exportGCG()]] as [string, () => void][])),
    // The menus' (a browser keeps Ctrl+L for its address bar).
    ...(isWeb
      ? []
      : ([
          ["mod+l", () => useApp.getState().openLibrary(true)],
          ["mod+,", () => setSettingsOpen(true)],
        ] as [string, () => void][])),
    // A browser keeps Ctrl+N for a new window.
    ...(isWeb ? [] : ([["mod+n", () => setStarting(true)]] as [string, () => void][])),
  ]);

  // A phone: the board across the screen, the panels in tabs under it.
  const phone = useMediaQuery("(max-width: 767px)", false);
  // The panels open over the right: the board makes room for them.
  const beside = useBesideWidth();
  if (phone)
    return (
      <>
        <PhoneWorkbench source={source} setSource={setSource} onLibrary={() => useApp.getState().openLibrary(true)} onNew={() => setStarting(true)} onSettings={() => setSettingsOpen(true)} onAbout={() => setAboutOpen(true)} />
        <NewGame opened={starting} onClose={() => setStarting(false)} />
        <AppSettingsModal opened={settingsOpen} onClose={() => setSettingsOpen(false)} />
        <AboutModal opened={aboutOpen} onClose={() => setAboutOpen(false)} />
        {/* The desktop app in a narrow window (a tiling desktop's, say)
            has this layout too: it offers to install and to update here
            as it does in the other. */}
        <UpdateNotice />
        <SimDetails />
        <Inference />
        <PegExplorer />
        <Explanation />
        <GameAnalysis />
        <LibraryModal />
        <RackCutModal />
        <ErrorNotice />
        <LexiconNotice />
      </>
    );

  return (
    <AppShell header={{ height: 56 }} navbar={left ? { width: left, breakpoint: 0 } : undefined} aside={{ width: rightWidth, breakpoint: 0 }} padding={0}>
      <AppShell.Header px="md">
        <Group h="100%" justify="space-between" wrap="nowrap">
          {/* The source box gives way when the header is short of room;
              the buttons keep their size. */}
          <Group ref={headerRow} gap="xs" wrap="nowrap" style={{ flex: 1, minWidth: 0 }}>
            {back && (
              <Button component="a" href={back.href} size="xs" variant="subtle" style={noShrink} leftSection={<IconArrowLeft size={16} />}>
                {back.label}
              </Button>
            )}
            <Tooltip label="About Macondo">
              <UnstyledButton onClick={() => setAboutOpen(true)} aria-label="About Macondo" style={noShrink}>
                <Group gap="xs" wrap="nowrap">
                  <img src={icon} alt="" width={30} height={30} />
                  <Title order={4} visibleFrom="lg">
                    Macondo
                  </Title>
                </Group>
              </UnstyledButton>
            </Tooltip>
            <div {...guide("load")} style={{ flex: 1, minWidth: least ? 76 : 120, maxWidth: 420 }}>
              <LoadSearch
                placeholder={
                  isWeb
                    ? "Search for a player, or paste a Woogles or cross-tables game's URL, woog:<id>, xt:<id> or a CGP"
                    : "Search for a player, or paste a Woogles or cross-tables game's URL, woog:<id>, xt:<id>, a GCG's URL or path, or a CGP"
                }
                value={source}
                onChange={setSource}
                onBrowse={browse}
              />
            </div>
            {/* Enter in the box loads too. */}
            {!brief && (
              <Button
                size="xs"
                variant="default"
                style={noShrink}
                onClick={() => source.trim() && load(source.trim())}
                loading={busy?.startsWith("Loading")}
                disabled={!source.trim()}
              >
                Load
              </Button>
            )}
            {!least && (
              <Tooltip label={`Open file (${mod}O)`}>
                <ActionIcon variant="default" style={noShrink} onClick={openFile}>
                  <IconFolderOpen size={18} />
                </ActionIcon>
              </Tooltip>
            )}
            {!least && (
              <Tooltip label={`${savesInBrowser ? "Save in this browser" : savedFile ? `Save to ${fileName(savedFile)}` : saveLabel} (${mod}S)`}>
                <ActionIcon {...guide("save-gcg")} variant="default" style={noShrink} onClick={() => saveGame()} disabled={!game || !searchAllowed(game, "record")} aria-label={saveLabel}>
                  <IconDeviceFloppy size={18} />
                </ActionIcon>
              </Tooltip>
            )}
            {savesInBrowser && (
              <Tooltip label="Download as GCG">
                <ActionIcon {...guide("download-gcg")} variant="default" style={noShrink} onClick={() => exportGCG()} disabled={!game} aria-label="Download as GCG">
                  <IconDownload size={18} />
                </ActionIcon>
              </Tooltip>
            )}
            {!inMenu && (
              <Tooltip label="Copy position as CGP">
                <ActionIcon variant="default" style={noShrink} onClick={copyCGP} disabled={!game || !searchAllowed(game, "position")} aria-label="Copy as CGP">
                  <IconClipboardCopy size={18} />
                </ActionIcon>
              </Tooltip>
            )}
            <Tooltip label={isWeb ? "New game" : `New game (${mod}N)`}>
              <ActionIcon {...guide("new-game")} variant="default" style={noShrink} onClick={() => setStarting(true)} aria-label="New game">
                <IconPlus size={18} />
              </ActionIcon>
            </Tooltip>
            <BotToolbar compact={!roomy} brief={brief} />
            {!isWeb && !inMenu && (
            <Tooltip label="Analyze Woogles players' games on this computer">
              {roomy ? (
                <Button {...guide("volunteer")} size="xs" variant="default" style={noShrink} leftSection={<IconHeartHandshake size={16} />} onClick={() => openVolunteer(true)}>
                  Volunteer
                </Button>
              ) : (
                <ActionIcon {...guide("volunteer")} variant="default" style={noShrink} onClick={() => openVolunteer(true)} aria-label="Volunteer">
                  <IconHeartHandshake size={18} />
                </ActionIcon>
              )}
            </Tooltip>
            )}
            {!least && <LibraryButton compact={!roomy} />}
            {!inMenu && <GuideButton compact={!roomy} />}
            {/* The desktop app's releases; the board updates with the site. */}
            {!isWeb && <WhatsNewButton compact={!roomy} />}
          </Group>
          <Group gap="xs" wrap="nowrap" style={{ flexShrink: 0 }}>
            {game && <LexiconBadge game={game} />}
            {game && (
              <Group gap={2} wrap="nowrap">
                <ActionIcon variant="subtle" onClick={() => setTurn(0)}>
                  <IconChevronsLeft size={18} />
                </ActionIcon>
                <ActionIcon variant="subtle" onClick={() => step(-1)}>
                  <IconChevronLeft size={18} />
                </ActionIcon>
                <Text size="sm" w={110} ta="center">
                  {turn < game.turns.length ? `Move ${turn + 1} of ${game.turns.length}` : game.positions[turn].playing ? "To play" : game.positions[turn].waiting ? "Final pass" : "Game over"}
                </Text>
                <ActionIcon variant="subtle" onClick={() => step(1)}>
                  <IconChevronRight size={18} />
                </ActionIcon>
                <ActionIcon variant="subtle" onClick={last}>
                  <IconChevronsRight size={18} />
                </ActionIcon>
              </Group>
            )}
            <EngineInfo />
            {!inMenu && (
              <Tooltip label="Keyboard shortcuts (?)">
                <ActionIcon variant="default" onClick={() => setShortcutsOpen(true)} aria-label="Keyboard shortcuts">
                  <IconKeyboard size={18} />
                </ActionIcon>
              </Tooltip>
            )}
            <Tooltip label={isWeb ? "Settings" : `Settings (${mod},)`}>
              <ActionIcon {...guide("settings")} variant="default" onClick={() => setSettingsOpen(true)} aria-label="Settings">
                <IconSettings size={18} />
              </ActionIcon>
            </Tooltip>
            <LookMenu withView={least} />
            {!least && <ViewSwitch />}
            {!isWeb && !isMac && <AppMenu run={runMenu} />}
          </Group>
        </Group>
      </AppShell.Header>

      <AppShell.Main style={{ height: "100vh" }}>
        <div {...guide("board")} style={fullView ? { position: "fixed", inset: 0, zIndex: 250, background: "var(--app-board-bg)" } : { position: "absolute", inset: `56px ${Math.max(rightWidth, beside)}px 0 ${left}px` }}>
          {game && game.positions[turn] ? (
            <BoardPane />
          ) : (
            <Center h="100%" px="xl">
              <Stack align="center" gap="xs" maw={560}>
                {/* Your games and those annotated lately are the analysis
                    board's (LoadSearch): it knows who you are on Woogles. */}
                <Text c="dimmed" ta="center">
                  {isWeb
                    ? "Load a game: click the box above for your games and the games annotated lately, search for a player, or paste a game's URL or a CGP; or open a GCG or CGP file."
                    : "Load a game: search for a player in the box above, or paste a game's URL or a CGP; or open a GCG or CGP file."}
                </Text>
                <Group gap="xs">
                  <Button variant="default" leftSection={<IconPlus size={16} />} onClick={() => setStarting(true)}>
                    New game
                  </Button>
                  <Button variant="light" leftSection={<IconBook2 size={16} />} onClick={() => openGuide()}>
                    New to Macondo? The guide
                  </Button>
                </Group>
              </Stack>
            </Center>
          )}
        </div>
      </AppShell.Main>

      {left > 0 && (
        <AppShell.Navbar p="sm">
          <Stack h="100%" gap="sm">
            <Players />
            <ScorecardSection />
            <Unseen />
          </Stack>
        </AppShell.Navbar>
      )}

      <AppShell.Aside p="sm">
        <Stack h="100%" gap="sm">
          {notice && (
            <Alert color="teal" withCloseButton onClose={clearNotice} py={6}>
              <Text size="sm" style={{ wordBreak: "break-all" }}>
                {notice}
              </Text>
            </Alert>
          )}
          <GameOver />
          {game && <GamePanels mode={gameMode(game)} wide={wide} />}
        </Stack>
      </AppShell.Aside>
      <NewGame opened={starting} onClose={() => setStarting(false)} />
      <AppSettingsModal opened={settingsOpen} onClose={() => setSettingsOpen(false)} />
      <AboutModal opened={aboutOpen} onClose={() => setAboutOpen(false)} />
      <ShortcutsModal opened={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
      <AllNotesModal opened={notesOpen} onClose={() => setNotesOpen(false)} />
      <SimDetails />
      <Inference />
      <PegExplorer />
      <Explanation />
      <GameAnalysis />
      <VolunteerModal />
      <LibraryModal />
      <FindGamesModal opened={browsing} onClose={() => setBrowsing(false)} />
      <UpdateNotice />
      <QuitModal />
      <ReplaceModal />
      <RackCutModal />
      <SaveLineModal />
      <ErrorNotice />
      <LexiconNotice />
      <Guide leftWidth={left} rightWidth={rightWidth} />
    </AppShell>
  );
}

// lookAllowed is whether the game's owner allows a look at it (a menu's
// action: its record, position or analysis); if not, the app says why.
function lookAllowed(game: GameView, kind: string): boolean {
  if (searchAllowed(game, kind)) return true;
  useApp.setState({ error: game.limits?.why || "Not while the game is on." });
  return false;
}

// The phone's layout: a short header (the turn, and a menu for the rest),
// the board across the screen, and under it the panels in tabs: the moves
// and their analysis, the turn (its rack, note, pass, exchange,
// challenge), and the game (players, scorecard, unseen tiles).
// The look's menu: light or dark, the board's style, the Studio style's
// tiles and board, and the bonus squares' labels; on a phone, the view too
// (no room for it beside).
function LookMenu({ size, withView = false }: { size?: string; withView?: boolean }) {
  const look = useApp((s) => s.look);
  const { setLook } = useApp.getState();
  return (
    <Popover position="bottom-end" withArrow shadow="md">
      <Popover.Target>
        <Tooltip label="Visual settings">
          <ActionIcon size={size} variant="default" aria-label="Visual settings">
            <IconPalette size={18} />
          </ActionIcon>
        </Tooltip>
      </Popover.Target>
      <Popover.Dropdown>
        <Stack gap="xs">
          {followsWoogles() ? (
            <Text size="xs" c="dimmed">
              Light or dark as Woogles is
            </Text>
          ) : (
            <SegmentedControl
              size="xs"
              value={look.mode}
              onChange={(v) => setLook({ mode: v as ColorMode })}
              data={[
                { label: "Dark", value: "dark" },
                { label: "Light", value: "light" },
                { label: "System", value: "system" },
              ]}
            />
          )}
          <SegmentedControl
            size="xs"
            value={look.style}
            onChange={(v) => setLook({ style: v as BoardStyle })}
            data={[
              { label: "Lagoon", value: "lagoon" },
              { label: "Studio", value: "studio" },
              { label: "Woogles", value: "woogles" },
            ]}
          />
          {look.style === "studio" && (
            <>
              <Select
                size="xs"
                label="Tiles"
                value={look.tileColor}
                onChange={(v) => v && setLook({ tileColor: v })}
                data={Object.keys(tileColors)}
                allowDeselect={false}
                comboboxProps={{ withinPortal: false }}
              />
              <Select
                size="xs"
                label="Board"
                value={look.boardColor}
                onChange={(v) => v && setLook({ boardColor: v })}
                data={Object.keys(boardColors)}
                allowDeselect={false}
                comboboxProps={{ withinPortal: false }}
              />
            </>
          )}
          {/* On Woogles, its board's labels are as Woogles' settings say. */}
          {!(followsWoogles() && look.style === "woogles") && (
            <Switch
              size="xs"
              label="Bonus square labels"
              checked={!look.hideLabels}
              onChange={(e) => setLook({ hideLabels: !e.currentTarget.checked })}
            />
          )}
          {withView && <ViewSwitch />}
        </Stack>
      </Popover.Dropdown>
    </Popover>
  );
}

// The view: from above, or tilted; none for the Woogles style, whose
// board is drawn in the page, from above.
function ViewSwitch() {
  const view = useApp((s) => s.view);
  const style = useApp((s) => s.look.style);
  const { toggleView } = useApp.getState();
  if (!drawn3D(style)) return null;
  return (
    <Tooltip label="Top or 3D view (V)">
      <SegmentedControl
        size="xs"
        value={view}
        onChange={() => toggleView()}
        data={[
          { label: "Top", value: "top" },
          { label: "3D", value: "3d" },
        ]}
      />
    </Tooltip>
  );
}

function PhoneWorkbench({
  source,
  setSource,
  onLibrary,
  onNew,
  onSettings,
  onAbout,
}: {
  source: string;
  setSource: (s: string) => void;
  onLibrary: () => void;
  onNew: () => void;
  onSettings: () => void;
  onAbout: () => void;
}) {
  const game = useApp((s) => s.game);
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  const notice = useApp((s) => s.notice);
  const savedFile = useApp((s) => savedAs(s)?.file ?? "");
  const { load, openFile, step, setTurn, exportGCG, saveGame, copyCGP, clearNotice, openAnalysis } = useApp.getState();
  const [loading, setLoading] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  const [tab, setTab] = useState<string | null>("moves");
  // Playing the computer, the play panel in place of Moves and Turn.
  const playing = !!game && gameMode(game) === "play";
  const shownTab = playing ? (tab === "game" ? "game" : "play") : tab === "play" ? "moves" : tab;
  // This copy can install itself: the menu offers it.
  const installable = useInstallable();
  // The moves tab scrolls as well as its list (the list keeps room for its
  // rows): another position starts at its top.
  const movesPanel = useScrollTop<HTMLDivElement>(useApp(posKey));
  const dim = game?.dim ?? 15;
  return (
    <div style={{ height: "100dvh", display: "flex", flexDirection: "column", overflow: "hidden" }}>
      <Group h={48} px={8} gap={4} wrap="nowrap" justify="space-between" style={{ borderBottom: "1px solid var(--app-line)", flexShrink: 0 }}>
        <UnstyledButton onClick={onAbout} aria-label="About Macondo" style={noShrink}>
          <img src={icon} alt="" width={26} height={26} />
        </UnstyledButton>
        {game ? (
          <Group gap={0} wrap="nowrap">
            <ActionIcon size="lg" variant="subtle" onClick={() => setTurn(0)} aria-label="First move">
              <IconChevronsLeft size={20} />
            </ActionIcon>
            <ActionIcon size="lg" variant="subtle" onClick={() => step(-1)} aria-label="Previous move">
              <IconChevronLeft size={20} />
            </ActionIcon>
            <Text size="xs" w={86} ta="center">
              {turn < game.turns.length ? `Move ${turn + 1}/${game.turns.length}` : game.positions[turn].playing ? "To play" : game.positions[turn].waiting ? "Final pass" : "Game over"}
            </Text>
            <ActionIcon size="lg" variant="subtle" onClick={() => step(1)} aria-label="Next move">
              <IconChevronRight size={20} />
            </ActionIcon>
            <ActionIcon size="lg" variant="subtle" onClick={() => setTurn(Number.MAX_SAFE_INTEGER)} aria-label="Last move">
              <IconChevronsRight size={20} />
            </ActionIcon>
          </Group>
        ) : (
          <Text size="sm" fw={600}>
            Analysis Board
          </Text>
        )}
        <Group gap={4} wrap="nowrap">
          {game && <LexiconBadge game={game} />}
          <BotToolbar compact brief />
          <LookMenu size="lg" withView />
          <Menu position="bottom-end" withinPortal>
            <Menu.Target>
              <ActionIcon size="lg" variant="default" aria-label="Menu">
                <IconDots size={20} />
              </ActionIcon>
            </Menu.Target>
            <Menu.Dropdown>
              {back && (
                <>
                  <Menu.Item component="a" href={back.href} leftSection={<IconArrowLeft size={16} />}>
                    {back.label}
                  </Menu.Item>
                  <Menu.Divider />
                </>
              )}
              <Menu.Item leftSection={<IconRefresh size={16} />} onClick={() => setLoading(true)}>
                Load a game…
              </Menu.Item>
              <Menu.Item leftSection={<IconFolderOpen size={16} />} onClick={() => openFile()}>
                Open a GCG or CGP file
              </Menu.Item>
              <Menu.Item leftSection={<IconPlus size={16} />} onClick={onNew}>
                New game
              </Menu.Item>
              <Menu.Item leftSection={<IconBooks size={16} />} onClick={onLibrary}>
                Library
              </Menu.Item>
              <Menu.Divider />
              <Menu.Item leftSection={<IconReportAnalytics size={16} />} disabled={!game || !searchAllowed(game, "analysis")} onClick={() => openAnalysis(true)}>
                Analyze game
              </Menu.Item>
              <Menu.Item leftSection={<IconDeviceFloppy size={16} />} disabled={!game || !searchAllowed(game, "record")} onClick={() => saveGame()}>
                {savedFile ? `Save to ${fileName(savedFile)}` : saveLabel}
              </Menu.Item>
              {savedFile && (
                <Menu.Item leftSection={<IconDeviceFloppy size={16} />} disabled={!game || !searchAllowed(game, "record")} onClick={() => exportGCG()}>
                  Save as GCG…
                </Menu.Item>
              )}
              {savesInBrowser && (
                <Menu.Item leftSection={<IconDownload size={16} />} disabled={!game || !searchAllowed(game, "record")} onClick={() => exportGCG()}>
                  Download as GCG
                </Menu.Item>
              )}
              <Menu.Item leftSection={<IconClipboardCopy size={16} />} disabled={!game || !searchAllowed(game, "position")} onClick={() => copyCGP()}>
                Copy the position (CGP)
              </Menu.Item>
              <Menu.Divider />
              <Menu.Item leftSection={<IconSettings size={16} />} onClick={onSettings}>
                Settings
              </Menu.Item>
              {/* No Guide: it isn't drawn in this layout (its steps point at the
                  computer layout's panels). */}
              {installable && (
                <Menu.Item leftSection={<IconDownload size={16} />} onClick={() => useApp.getState().askInstall()}>
                  {installLabel(installable)}
                </Menu.Item>
              )}
            </Menu.Dropdown>
          </Menu>
        </Group>
      </Group>
      {/* The board: a square and its rack, as wide as the screen. */}
      <div {...guide("board")} style={{ position: "relative", width: "100%", aspectRatio: `${dim + 1} / ${dim + 2.6}`, maxHeight: "62dvh", flexShrink: 0 }}>
        {game && game.positions[turn] ? (
          <BoardPane />
        ) : (
          <Center h="100%" p="md">
            <Text c="dimmed" size="sm" ta="center">
              {busy ?? "Load a game from the menu: search for a player, or paste a game's URL or a CGP."}
            </Text>
          </Center>
        )}
      </div>
      {notice && (
        <Alert color="teal" withCloseButton onClose={clearNotice} py={4} mx={6}>
          <Text size="xs" style={{ wordBreak: "break-all" }}>
            {notice}
          </Text>
        </Alert>
      )}
      {/* Submit, Pin and Cancel for tiles placed or a move picked: there's
          no Enter on a phone. Nothing when there's neither. */}
      <div style={{ margin: "0 6px", flexShrink: 0 }}>
        <GameOver />
      </div>
      {game && <PlayCard style={{ margin: "0 6px 6px", flexShrink: 0 }} />}
      {game && (
        <Tabs value={shownTab} onChange={setTab} style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
          <Tabs.List grow>
            {playing ? (
              <Tabs.Tab value="play">Play</Tabs.Tab>
            ) : (
              <>
                <Tabs.Tab value="moves">Moves</Tabs.Tab>
                <Tabs.Tab value="turn">Turn</Tabs.Tab>
              </>
            )}
            <Tabs.Tab value="game">Game</Tabs.Tab>
          </Tabs.List>
          {playing && (
            <Tabs.Panel value="play" style={{ flex: 1, minHeight: 0, overflow: "auto" }} p={6}>
              <Stack gap="xs">
                {/* The players, scorecard and unseen tiles are the Game tab's. */}
                <PlayPanel wide />
              </Stack>
            </Tabs.Panel>
          )}
          {/* The panel scrolls on a short screen: the lists keep room
              for their rows under the status lines. */}
          <Tabs.Panel ref={movesPanel} value="moves" style={{ flex: 1, minHeight: 0, overflow: "auto" }} p={6}>
            <div style={{ height: "100%", minHeight: 460 }}>
              <Moves />
            </div>
          </Tabs.Panel>
          <Tabs.Panel value="turn" style={{ flex: 1, minHeight: 0, overflow: "auto" }} p={6}>
            <Turn />
          </Tabs.Panel>
          <Tabs.Panel value="game" style={{ flex: 1, minHeight: 0, overflow: "auto" }} p={6}>
            <Stack gap="xs" h="100%">
              <Players />
              <ScorecardSection flex="1 0 320px" />
              <Unseen />
            </Stack>
          </Tabs.Panel>
        </Tabs>
      )}
      <Modal opened={loading} onClose={() => setLoading(false)} title="Load a game">
        <Stack gap="sm">
          <LoadSearch
            size="sm"
            placeholder="Search for a player, or paste a game's URL, woog:<id>, xt:<id> or a CGP"
            value={source}
            onChange={setSource}
            onBrowse={() => setBrowsing(true)}
            onLoad={() => setLoading(false)}
            dropdownWidth="target"
            autoFocus
          />
          <Button
            disabled={!source.trim()}
            onClick={() => {
              load(source.trim());
              setLoading(false);
            }}
          >
            Load
          </Button>
        </Stack>
      </Modal>
      <FindGamesModal opened={browsing} onClose={() => setBrowsing(false)} />
    </div>
  );
}

// A tile being placed as the board draws it: a blank in lower case, worth
// nothing.
function asPlayed(p: Placed, scores: Map<string, number>) {
  return { row: p.row, col: p.col, letter: p.blank ? blankAs(p.letter) : p.letter, blank: p.blank, score: p.blank ? 0 : (scores.get(p.letter) ?? 0) };
}

// The board, and the play being placed on it. Its own component, so that
// a key typed redraws it alone, not the panels beside it.
function BoardPane() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const view = useApp((s) => s.view);
  const look = useApp((s) => s.look);
  const selected = useApp((s) => s.selected);
  const peek = useApp((s) => s.peek);
  const moves = useApp((s) => s.moves);
  const movesFrom = useApp((s) => s.movesFrom);
  const movesPlayed = useApp((s) => s.movesPlayed);
  const arrow = useApp((s) => s.arrow);
  const placed = useApp((s) => s.placed);
  const clickSquare = useApp((s) => s.clickSquare);
  const editingRack = useApp((s) => s.editingRack);
  const blankFor = useApp((s) => s.blankFor);
  const blankAt = useApp((s) => (s.blankFor ? s.blankAt : null));
  const swap = useApp((s) => s.swap);
  const { editRack, clickRackTile } = useApp.getState();
  const sim = useApp((s) => s.sim);
  // The play the sim's details are of, shown with its heat map.
  const details = useApp((s) => s.details);
  const heat = useApp((s) => s.heat);
  const reply = useApp((s) => s.reply);
  const lineShown = useApp((s) => s.lineShown);
  const freeCamera = useApp((s) => s.freeCamera);
  const cameraReset = useApp((s) => s.cameraReset);
  const detailsPlay = simDetailsPlay({ game, turn, sim, details });
  const pos = game.positions[turn];
  const scores = useMemo(() => new Map(game.alphabet.map((a) => [a.letter, a.score])), [game]);
  // The play being placed, and its score.
  const placing = usePlacing();
  // Shown in the play's color: the tiles being placed, else the play
  // pointed at in the analysis, else the play the sim's details are of,
  // else the move picked in the list. The move the record makes from here
  // isn't: as in a game viewer, the board is as it was before it, with
  // the whole rack it was made from, and the next turn plays it.
  // A tile dropped on the board and asked its letter: there, till then.
  const pending = useMemo<Placed | null>(
    () => (blankFor && blankAt && !placed.some((p) => p.row === blankAt.row && p.col === blankAt.col) ? { ...blankAt, letter: blankFor, blank: blankFor === "?" } : null),
    [blankFor, blankAt, placed],
  );
  const down = useMemo(() => (pending ? [...placed, pending] : placed), [placed, pending]);
  const preview = useMemo(
    () =>
      down.length
        ? down.map((p) => asPlayed(p, scores))
        : lineShown
          ? lineShown.mine
          : peek
          ? (peek.tiles ?? [])
          : detailsPlay
          ? (detailsPlay.move.tiles ?? [])
          : selected
            ? selected.tiles
            : [],
    [down, selected, peek, scores, detailsPlay, lineShown],
  );
  // The rack keeps what the move on the board leaves: the tiles being
  // placed, else a line's, else the play pointed at, the play the sim's
  // details are of or the move picked; else it's whole.
  const shownMove = down.length || lineShown ? null : (peek ?? detailsPlay?.move ?? selected);
  // Shown to a player (game.viewer), at the other's turns: the rack the
  // viewer holds, the other's hidden; it plays no part in the moves made.
  const held = !pos.rack && pos.held ? pos.held : "";
  const rack = useMemo(() => {
    // Playing the computer, on its turn: a play tried for the next.
    if (held) return down.length && waitsForComputer(game, pos) ? leave(held, down) : held;
    if (!pos.rack) return "";
    if (down.length) return leave(pos.rack, down);
    if (lineShown) return leave(pos.rack, lineShown.mine);
    // A move of the known tiles alone keeps those drawn at random too.
    if (shownMove) return movesFrom && (moves.includes(shownMove) || movesPlayed?.move === shownMove) ? shownMove.leave + (pos.drawn ?? "") : shownMove.leave;
    return pos.rack;
  }, [game, pos, held, down, lineShown, shownMove, moves, movesFrom, movesPlayed]);
  // The rack's places, those of the tiles the record knows, then of those
  // drawn at random, faded; in the order the player put them, those of the
  // tiles on the board empty.
  const rackOrder = useApp((s) => (s.rackOrder && s.rackOrder.key === posKey(s) ? s.rackOrder : null));
  const shownRack = useMemo(() => {
    const [full, random] = held ? [held, pos.heldDrawn ?? ""] : [pos.rack ?? "", pos.drawn ?? ""];
    const whole = wholeRack(full, random, rackOrder);
    const tiles = [...whole.known, ...whole.drawn];
    // The tiles being placed know their places.
    const used = rack !== full && down.length ? down.map(usedBy) : splitRack(without(full, rack)).map((letter) => ({ letter }));
    const empty = new Set(placesOf(tiles, used));
    return { rack: tiles.map((t, i) => (empty.has(i) ? GAP : t)).join(""), faded: whole.drawn.length, whole: tiles };
  }, [held, rack, down, pos.rack, pos.drawn, pos.heldDrawn, rackOrder]);
  const fullView = useApp((s) => s.fullView);
  const heatLabel = useApp((s) => s.heatLabel);
  // The score on the board, before the word: of the play being placed,
  // once it's one, or of the move shown.
  const draggingPlaced = useDrag((s) => !!s.drag && "row" in s.drag.from);
  const mark = useMemo(() => {
    const before = (row: number, col: number, isDown: boolean, score: number) => (isDown ? { row: row - 1, col, score } : { row, col: col - 1, score });
    if (placing) return placing.play && placing.score !== null && !draggingPlaced ? before(...placing.play.main[0], placing.play.down, placing.score) : null;
    if (!shownMove || shownMove.kind !== "play" || (detailsPlay && !peek)) return null;
    const across = /^(\d+)([A-Z])$/i.exec(shownMove.coords);
    const downward = /^([A-Z])(\d+)$/i.exec(shownMove.coords);
    const [r, c] = across ? [across[1], across[2]] : downward ? [downward[2], downward[1]] : ["", ""];
    return r ? before(Number(r) - 1, c.toUpperCase().charCodeAt(0) - 65, !across, shownMove.score) : null;
  }, [placing, shownMove, detailsPlay, peek, draggingPlaced]);
  // Dragging tiles, of the player whose rack is shown, along it and to the
  // board: only a rack plays can be placed from goes there.
  const rackTiles = useMemo(() => splitRack(shownRack.rack), [shownRack]);
  const canPlace = !!rackToPlay(game, pos).rack;
  const isFree = (row: number, col: number) => canPlace && !(pos.tiles ?? []).some((t) => t.row === row && t.col === col);
  // A tile stays among the known tiles' places on the rack, or among the
  // random ones': the first and last it can go to from a place.
  const placesFrom = (place: number): [number, number] => {
    const known = rackTiles.length - shownRack.faded;
    return place < known ? [0, known - 1] : [known, rackTiles.length - 1];
  };
  const startDrag = (e: PointerEvent, tile: Held, place: number) =>
    press(e, tile, {
      count: rackTiles.length,
      range: placesFrom(place),
      free: isFree,
      drop: (to) => useApp.getState().dropTile(tile.from, to, tile.letter),
    });
  const grabFromRack = (from: { rack: number }, e: PointerEvent) => {
    const letter = rackTiles[from.rack];
    startDrag(e, { from, letter, blank: letter === "?", score: scores.get(letter) ?? 0 }, from.rack);
  };
  const grabFromBoard = (from: { row: number; col: number }, e: PointerEvent) => {
    const i = placed.findIndex((p) => p.row === from.row && p.col === from.col);
    if (i < 0) return;
    // The place it left on the rack; -1 if the rack never had it (any
    // letter can be typed on a random rack): dropped there, it just goes.
    const place = placesOf(shownRack.whole, placed.map(usedBy))[i];
    const { letter, blank, score } = asPlayed(placed[i], scores);
    startDrag(e, { from, letter, blank, score }, Math.max(0, place));
  };
  const canGrab = pos.playing && !!(pos.rack || held);
  const grab = (from: From, e: PointerEvent) => ("rack" in from ? grabFromRack(from, e) : grabFromBoard(from, e));
  // The position in words, over the board in the full view and its
  // picture: the scores; whose turn, their rack, the move on the board
  // and what it keeps; the heat map's subject.
  const caption = useMemo(() => {
    const who = (i: number) => game.players[i] || `Player ${i + 1}`;
    const lines = [`${who(0)} ${pos.scores[0]} – ${who(1)} ${pos.scores[1]}`];
    const move = placing?.play
      ? `${placing.play.coords} ${placing.play.word} for ${placing.score}`
      : shownMove
        ? `${shownMove.move.trim()} for ${shownMove.score}`
        : "";
    let line = turn < game.turns.length || pos.playing || pos.waiting ? `Move ${turn + 1}, ${who(pos.onTurn)}` : "Game over";
    if (pos.rack) {
      const known = without(pos.rack, pos.drawn ?? "");
      const n = splitRack(pos.drawn ?? "").length;
      line += n ? ` with ${known || "no tiles known"} and ${n} drawn at random` : ` with ${pos.rack}`;
    }
    if (move) line += `: ${move}${pos.rack ? `, keeping ${rack || "nothing"}` : ""}`;
    if (held && game.viewer != null) line += `; ${who(game.viewer)} holds ${held}`;
    lines.push(line);
    if (detailsPlay && !peek && heat && heatLabel) lines.push(heatLabel);
    return lines;
  }, [game, turn, pos, shownMove, placing, rack, held, detailsPlay, peek, heat, heatLabel]);

  return (
    <>
      <Board
        bonuses={game.bonuses}
        tiles={pos.tiles}
        last={pos.last as [number, number][]}
        preview={preview}
        rack={shownRack.rack}
        rackFaded={shownRack.faded}
        alphabet={game.alphabet}
        view={view}
        style={look.style}
        tileColor={look.tileColor}
        boardColor={look.boardColor}
        arrow={arrow}
        onSquare={
          pos.playing
            ? (row: number, col: number) => {
                // A square clicked, the word is typed on the board: out of
                // the rack's box, which has the focus after a move.
                const el = document.activeElement;
                if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) el.blur();
                clickSquare(row, col);
              }
            : undefined
        }
        // On a phone the rack's box is the Turn tab's: a tap on the rack
        // would raise the keyboard by mistake.
        onRack={pos.playing && !arrow && !down.length && !isPhone && !held && !editLocked(game, "rack") ? () => editRack(true) : undefined}
        onRackTile={pos.playing && (arrow || swap !== null) ? clickRackTile : undefined}
        onGrab={canGrab ? grab : undefined}
        grabPlaced={placed.length > 0}
        mark={mark}
        rackButtons={pos.playing && !!(pos.rack || held)}
        heat={detailsPlay && !peek ? heat : null}
        reply={lineShown && !down.length ? lineShown.theirs : detailsPlay && !peek && reply ? reply.tiles : []}
        freeCamera={view === "3d" && freeCamera}
        cameraReset={cameraReset}
        unseen={fullView ? pos.unseen : null}
      />
      <BoardButtons caption={caption} />
      {fullView && (
        <Paper withBorder px="sm" py={6} style={{ position: "absolute", bottom: 12, left: 12, maxWidth: "40%" }}>
          {caption.map((l, i) => (
            <Text key={i} size={i === 0 ? "sm" : "xs"} fw={i === 0 ? 600 : undefined} c={i === 0 ? undefined : "dimmed"}>
              {l}
            </Text>
          ))}
        </Paper>
      )}
      {editingRack && <RackBox />}
      {blankFor && <BlankPicker />}
    </>
  );
}

// The rack of the player on turn, edited in a box over the rack on the
// board: Enter sets it, Esc closes the box. It stays open if the rack
// can't be set, to fix it.
function RackBox() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const busy = useApp((s) => s.busy);
  const { setRack, editRack } = useApp.getState();
  const pos = game.positions[turn];
  // The tiles the record knows, without those drawn at random.
  const [rack, setText] = useState(without(pos.rack ?? "", pos.drawn ?? ""));
  const who = game.players[pos.onTurn] ?? `Player ${pos.onTurn + 1}`;
  // The tiles a rack can hold: those unseen to the player on turn, with
  // their own; less those in the box already.
  const left = new Map<string, number>();
  for (const a of game.alphabet) left.set(a.letter, pos.unseen[a.letter] ?? 0);
  for (const l of splitRack(pos.rack ?? "")) left.set(l, (left.get(l) ?? 0) + 1);
  const inBox = splitRack(rack);
  for (const l of inBox) left.set(l, (left.get(l) ?? 0) - 1);
  return (
    <Paper withBorder shadow="md" p="xs" style={{ position: "absolute", bottom: 110, left: "50%", transform: "translateX(-50%)", zIndex: 2, maxWidth: "calc(100% - 24px)" }}>
      <Text size="xs" c="dimmed" mb={6}>
        Type the rack, or click its tiles one at a time
      </Text>
      <Group gap={4} mb={8} maw={460}>
        {game.alphabet
          .filter((a) => (left.get(a.letter) ?? 0) > 0 || inBox.includes(a.letter))
          .map((a) => (
            <Button
              key={a.letter}
              size="compact-sm"
              variant="default"
              ff="monospace"
              w={34}
              px={0}
              disabled={(left.get(a.letter) ?? 0) <= 0 || inBox.length >= (game.rackSize || 7)}
              onClick={() => setText(rack + a.letter)}
            >
              {tileFace(a.letter)}
            </Button>
          ))}
        <Button size="compact-sm" variant="subtle" onClick={() => setText(inBox.slice(0, -1).join(""))} disabled={!inBox.length}>
          ⌫
        </Button>
      </Group>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          setRack(pos.onTurn, rack);
        }}
      >
        <Group gap="xs" wrap="nowrap">
          <Text size="sm" style={{ whiteSpace: "nowrap" }}>
            {who}'s rack
          </Text>
          <TextInput
            size="xs"
            w={150}
            autoFocus
            aria-label="Edit rack"
            placeholder="Unknown"
            value={rack}
            onChange={(e) => setText(typedTiles(e.currentTarget.value, game.variant === "omgnums"))}
            onKeyDown={(e) => e.key === "Escape" && editRack(false)}
            styles={{ input: { fontFamily: "monospace", letterSpacing: 2 } }}
          />
          <Button size="xs" type="submit" disabled={!!busy}>
            Set
          </Button>
          <Button size="xs" variant="default" onClick={() => editRack(false)}>
            Cancel
          </Button>
        </Group>
      </form>
    </Paper>
  );
}

// The letter a blank clicked on the rack stands for: the alphabet's
// letters to pick from (or type), those a blank can be (not OMGNums'
// choice tiles, ± and [×÷], nor their faces). For a choice tile clicked,
// which of its faces it's played as (± as + or −).
function BlankPicker() {
  const game = useApp((s) => s.game)!;
  const placeBlank = useApp((s) => s.placeBlank);
  const of = useApp((s) => s.blankFor);
  const blank = of === "?";
  const letters = blank
    ? game.alphabet.filter((a) => a.letter !== "?" && !a.rack && !choicesOf(a.letter).length)
    : game.alphabet.filter((a) => a.rack === of);
  return (
    <Paper withBorder shadow="md" p="xs" style={{ position: "absolute", bottom: 64, left: "50%", transform: "translateX(-50%)", zIndex: 3 }}>
      <Text size="xs" c="dimmed" mb={6}>
        {blank ? (game.variant === "omgnums" ? "The blank is which tile?" : "The blank is which letter?") : `Play the ${tileFace(of || "")} as which?`}
        {isPhone ? "" : " (Esc: none)"}
      </Text>
      <Group gap={4} maw={420}>
        {letters.map((a) => (
          <Button key={a.letter} size="compact-sm" variant="default" ff="monospace" miw={34} px={4} onClick={() => placeBlank(a.letter)}>
            {blank ? tileFace(a.letter).toLowerCase() : tileFace(a.letter)}
          </Button>
        ))}
      </Group>
      {isPhone && (
        <Button size="compact-sm" variant="default" mt={6} onClick={() => placeBlank(null)}>
          No letter
        </Button>
      )}
    </Paper>
  );
}

// The scorecard, under its title and the game's analysis button.
// Mode is what the game is shown for (GameView.mode, its owner's say),
// which the panels beside the board follow: analysis, "" in the view; or
// play, a game against the computer while it's on (bot/).
type Mode = "analysis" | "play";
const modes: Mode[] = ["analysis", "play"];

// A mode the app doesn't know shows as analysis.
function gameMode(game: GameView): Mode {
  return modes.includes(game.mode as Mode) ? (game.mode as Mode) : "analysis";
}

// The game's panels on the right, by mode. For analysis: the turn, the
// play card and the moves; a narrower window (wide false, no left column)
// has the players, the scorecard and the unseen tiles here too. For play:
// the play panel, in place of the turn and the moves.
function GamePanels({ mode, wide }: { mode: Mode; wide: boolean }) {
  switch (mode) {
    case "play":
      return <PlayPanel wide={wide} />;
    case "analysis":
      return wide ? (
        <>
          <Turn />
          <PlayCard />
          <div style={{ flex: 1, minHeight: 120 }}>
            <Moves />
          </div>
        </>
      ) : (
        <>
          <Players />
          <Turn />
          <PlayCard />
          {/* The scorecard over the moves, both in view: the scorecard
              takes about 40% of the room, the moves the rest. */}
          <ScorecardSection flex="4 1 0" />
          <div style={{ flex: "6 1 0", minHeight: 120 }}>
            <Moves />
          </div>
          <Unseen />
        </>
      );
  }
}

function ScorecardSection({ flex = "1 1 0" }: { flex?: string }) {
  return (
    <Stack {...guide("scorecard")} gap={2} style={{ flex, minHeight: 120 }}>
      <Group justify="space-between" wrap="nowrap">
        <Section>Scorecard</Section>
        <AnalysisButton />
      </Group>
      <div style={{ flex: 1, minHeight: 0 }}>
        <Scorecard />
      </div>
    </Stack>
  );
}

// A side panel section's title.
function Section({ children }: { children: string }) {
  return (
    <Text size="xs" fw={700} c="dimmed" tt="uppercase" style={{ letterSpacing: 0.5 }}>
      {children}
    </Text>
  );
}


// The board's buttons, at its top left (the details' drawer covers its
// right): save a picture of it (with the
// caption over it), the full view (the board alone, the unseen tiles
// beside it), and in 3D the camera's.
function BoardButtons({ caption }: { caption: string[] }) {
  const view = useApp((s) => s.view);
  const style = useApp((s) => s.look.style);
  const turn = useApp((s) => s.turn);
  const fullView = useApp((s) => s.fullView);
  const setFullView = useApp((s) => s.setFullView);
  // No room for them over a phone's board: they covered its first column.
  if (isPhone) return null;
  const save = () =>
    savePicture(caption, turn)
      .then((path) => path && useApp.setState({ notice: `Saved the picture as ${path}` }))
      .catch((e) => useApp.setState({ error: e instanceof Error ? e.message : String(e) }));
  return (
    <Group gap={4} style={{ position: "absolute", top: 12, left: 12 }}>
      <Tooltip label={drawn3D(style) ? "Save a picture of the board" : "Pictures are of the 3D boards only"}>
        <ActionIcon variant="default" onClick={save} disabled={!drawn3D(style)} aria-label="Save a picture">
          <IconPhotoDown size={16} />
        </ActionIcon>
      </Tooltip>
      <Tooltip label={fullView ? "Exit full screen (Esc)" : "Full screen: the board and the unseen tiles"}>
        <ActionIcon variant={fullView ? "filled" : "default"} onClick={() => setFullView(!fullView)} aria-label={fullView ? "Exit full screen" : "Full screen"}>
          {fullView ? <IconMinimize size={16} /> : <IconMaximize size={16} />}
        </ActionIcon>
      </Tooltip>
      {view === "3d" && drawn3D(style) && <CameraButtons />}
    </Group>
  );
}

// The 3D board's camera: let it loose to look around the board with the
// mouse, and put it back.
function CameraButtons() {
  const free = useApp((s) => s.freeCamera);
  const setFree = useApp((s) => s.setFreeCamera);
  const reset = useApp((s) => s.resetCamera);
  return (
    <Group gap={4}>
      {free && (
        <Tooltip label="Back to the usual view">
          <ActionIcon variant="default" onClick={reset} aria-label="Reset the view">
            <IconRefresh size={16} />
          </ActionIcon>
        </Tooltip>
      )}
      <Tooltip
        label={
          free
            ? "Lock the view"
            : "Look around the board: drag to turn, right-drag or shift-drag to move, scroll to zoom"
        }
        multiline
        w={free ? undefined : 240}
      >
        <ActionIcon variant={free ? "filled" : "default"} onClick={() => setFree(!free)} aria-label={free ? "Lock the view" : "Look around the board"}>
          {free ? <IconLockOpen size={16} /> : <IconLock size={16} />}
        </ActionIcon>
      </Tooltip>
    </Group>
  );
}
