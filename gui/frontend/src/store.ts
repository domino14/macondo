import { create } from "zustand";
import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import type { Found } from "../bindings/github.com/domino14/macondo/gamesource/models";
import { Window } from "@wailsio/runtime";
import { AnalysisSettings, BatchSettings, EndgameSettings, EngineSettings, ExplainSettings, GenMove, InferSettings, NetSettings, NewGameOptions, PlaySettings, PegPlay, PegSettings, Settings, SimExtra, SimSettings, VolunteerSettings } from "../bindings/github.com/domino14/macondo/gui/models";
import type { AnalysisUpdate, BatchUpdate, EndgameUpdate, ExplainUpdate, GameView, InferUpdate, NetValue, PegExplanation, PegOrderProgress, PegOutcome, PegUpdate, PlayedMove, Position, SimHeat, SimUpdate, Tile, VolunteerUpdate } from "../bindings/github.com/domino14/macondo/gui/models";
import { saveSettings } from "./settings";
import { savesInBrowser } from "./phone";
import { type Arrow, type Placed, backspace, grid, leave, place, play, space } from "./editor/placement";
import { type RackOrder, moved, nearestGap, placesOf, usedBy, wholeRack } from "./editor/rack";
import type { From, Over } from "./board/drag";
import { setEquationLabels } from "./board/colors";
import { choicesOf, rackTile, setTileFaces, setTileLetters, splitRack, typedTile } from "./tiles";

export type View = "top" | "3d";

// A play the user pins to a position's sims; matched, it's simmed as much
// as the leader, on the same luck.
export type Pin = { move: GenMove; match: boolean };

// posKey names a position: a line of the game, at a turn.
export function posKey(s: { game: GameView | null; turn: number }): string {
  return `${s.game?.line ?? 0}:${s.turn}`;
}

// picksOf are the moves picked: the one on the board (selected, the last
// clicked) and those picked with it (pickedMoves, which count only while it's
// one of them: whatever else changes selected leaves them behind).
export function picksOf(s: { selected: GenMove | null; pickedMoves: GenMove[] }): GenMove[] {
  if (!s.selected) return [];
  return s.pickedMoves.some((m) => m.siu === s.selected!.siu) ? s.pickedMoves : [s.selected];
}

// rackToPlay is the rack a play is placed from at a position: that of the
// player on turn or, while the computer it's played against thinks, the
// player's own, to try plays from for their next turn.
export function rackToPlay(game: GameView, pos: Position): { rack: string; drawn: string } {
  if (!pos.rack && waitsForComputer(game, pos)) return { rack: pos.held, drawn: pos.heldDrawn };
  return { rack: pos.rack ?? "", drawn: pos.drawn ?? "" };
}

// simToRun are the settings a sim runs with: those kept (and with_ over
// them), with the Inference panel's where it reads as that does.
function simToRun(s: State, with_?: Partial<SimSettings>): SimSettings {
  const st = { ...s.simSettings, ...with_ };
  return new SimSettings({ ...st, read: st.useInferSettings ? s.inferSettings : null });
}

// waitsForComputer: the position is the computer's to move from, in a game
// against it (a play placed there is only tried).
export function waitsForComputer(game: GameView, pos: Position): boolean {
  return game.mode === "play" && pos.playing && !!pos.held;
}

// kept is what the player did on the computer's turn (before) that holds
// after its move: the order of their rack, and the play they were trying
// if its squares are still empty.
function kept(s: State, before: GameView | null, game: GameView): Partial<State> {
  const was = before?.positions[s.turn];
  const end = game.positions.length - 1;
  const now = game.positions[end];
  if (!before || !was || s.turn !== before.positions.length - 1 || !waitsForComputer(before, was)) return {};
  if (game.line !== before.line || game.mode !== "play" || !now?.playing || now.rack !== was.held) return {};
  const order = s.rackOrder?.key === posKey(s) ? { rackOrder: { ...s.rackOrder, key: posKey({ game, turn: end }) } } : {};
  if (!s.arrow && !s.placed.length) return order;
  const taken = (at: { row: number; col: number }) => (now.tiles ?? []).some((t) => t.row === at.row && t.col === at.col);
  if ((s.arrow && taken(s.arrow)) || s.placed.some(taken) || (s.blankFor && s.blankAt && taken(s.blankAt))) return order;
  return { ...order, arrow: s.arrow, placed: s.placed, blankFor: s.blankFor, blankAt: s.blankAt };
}

// The board's styles: Lagoon (flat squares, teal; the default) and Studio
// (macondo render's, lit by a photo studio), drawn in 3D, and Woogles
// (woogles.io's board, drawn in the page: FlatBoard).
export type BoardStyle = "woogles" | "lagoon" | "studio";

// The app's color mode: dark, light, or the computer's.
export type ColorMode = "dark" | "light" | "system";

// The app's look: the board's, and the color mode.
// pool: the unseen tiles' order, alphabetical or the vowels first (as
// Woogles' "Alphabetical" and "Vowels first"). hideLabels: no labels on
// the bonus squares (the Woogles style shows a square's on hover).
export type PoolOrder = "alpha" | "vowels";
type Look = { style: BoardStyle; tileColor: string; boardColor: string; mode: ColorMode; pool: PoolOrder; hideLabels: boolean };

function colorMode(s: string | undefined): ColorMode {
  return s === "light" || s === "system" ? s : "dark";
}

// A saved style by its name now: Lagoon was "minimal", Studio "classic",
// and Woogles' board drawn in the page "flat".
function boardStyle(s: string | undefined): BoardStyle {
  switch (s) {
    case "studio":
    case "classic":
      return "studio";
    case "woogles":
    case "flat":
      return "woogles";
  }
  return "lagoon";
}

export type State = {
  // The defaults of every setting, Go's (DefaultSettings), read first.
  defaults: Settings;
  game: GameView | null;
  // The position shown: how many of the game's turns have been played.
  turn: number;
  moves: GenMove[];
  movesTurn: number | null;
  // The tiles the moves listed are made of, where they're the rack's
  // known tiles alone (the rest drawn at random); "" for the whole rack.
  movesFrom: string;
  // The move played at that turn, and its rank among all its moves.
  movesPlayed: PlayedMove | null;
  // The move picked in the list (the engine's moves, or a sim's plays),
  // shown on the board.
  selected: GenMove | null;
  // The moves picked with it, to pin together, itself among them (picksOf).
  pickedMoves: GenMove[];
  // A play pointed at in the analysis, shown on the board while the
  // pointer is on it; unlike a move picked, nothing is offered to do with
  // it (click it to pick it).
  peek: GenMove | null;
  // The last sim (of the position it says), and the settings sims run
  // with.
  sim: SimUpdate | null;
  simSettings: SimSettings;
  // The last new game's options.
  newGameOptions: NewGameOptions;
  // The last game started against the computer, for the next.
  playSettings: PlaySettings;
  setPlaySettings: (p: PlaySettings) => void;
  // The user's plays to sim at a position (by its key, posKey), each
  // matched to the leader or not.
  pinned: Record<string, Pin[]>;
  // The last endgame search (of the position it says), and the settings
  // searches run with.
  endgame: EndgameUpdate | null;
  endgameSettings: EndgameSettings;
  // The last pre-endgame search (of the position it says), and the
  // settings searches run with; which of a position's sim and pre-endgame
  // is shown when it has both (the one run last).
  peg: PegUpdate | null;
  pegSettings: PegSettings;
  searchShown: "sim" | "peg";
  // An order of the bag being explained for a pre-endgame's play, in a
  // panel beside the board: the explanation once it comes, or why not.
  // direct: explained without the pre-endgame solved (only this order
  // asked for), so the play has no other orders to go to.
  // progress: how the order's solve stands while it runs.
  eventuality: { play: PegPlay; draw: string; x: PegExplanation | null; error: string | null; direct?: boolean; progress?: PegOrderProgress } | null;
  // The pre-endgame's panel beside the board, open on the play it shows
  // (its move in SIU), where an order of the bag is explained.
  exploreOpen: boolean;
  explorePlay: string | null;
  // The last explanation by a language model (of the position it says),
  // whether its panel beside the board is open, and who explains.
  explain: ExplainUpdate | null;
  explainOpen: boolean;
  explainSettings: ExplainSettings;
  // The last read of the opponent's leave (of the position it says), its
  // settings, and whether its panel is open.
  infer: InferUpdate | null;
  inferSettings: InferSettings;
  inferOpen: boolean;
  // Why the last read couldn't start, shown in its panel.
  inferError: string | null;
  // Moves shown on the board over the position: the player on turn's and
  // the opponent's (an endgame's line, up to a move of it).
  lineShown: { mine: Tile[]; theirs: Tile[] } | null;
  // The sim's details, open beside the board: of which play (in the
  // engine's notation), and the heat map shown on the board, if any.
  details: { play: string; tab?: string } | null;
  heat: SimHeat | null;
  // A move that follows the details' play (a reply, a next move of the
  // player's), shown on the board on top of it: as written, and its tiles.
  reply: { play: string; tiles: Tile[] } | null;
  // The game's analysis (running, or its report: of the line it says),
  // whether its panel is open, its settings, and whether the board follows
  // the turn being analyzed.
  analysis: AnalysisUpdate | null;
  analysisOpen: boolean;
  analysisSettings: AnalysisSettings;
  analysisFollow: boolean;
  // Volunteering: how it stands (null before the app has volunteered),
  // the game being analyzed (sent once a job, kept here), its settings,
  // and whether the volunteer page is open.
  volunteer: VolunteerUpdate | null;
  volunteerGame: GameView | null;
  volunteerSettings: VolunteerSettings;
  volunteerOpen: boolean;
  // The library: whether it's open, the last batch (null before one ran)
  // and how batches are analyzed.
  libraryOpen: boolean;
  batch: BatchUpdate | null;
  batchSettings: BatchSettings;
  view: View;
  // The 3D board's camera let loose (moved with the mouse), and a count
  // bumped to put it back where it was.
  freeCamera: boolean;
  cameraReset: number;
  look: Look;
  busy: string | null;
  error: string | null;
  // A GCG that couldn't be loaded, not naming its lexicon: the lexica it
  // can be loaded as instead of the default one (loadAs), while the error
  // is the one its load gave.
  lexiconFit: { source: string; default: string; lexica: string[]; pick: string; error: string } | null;
  // A game that couldn't be loaded for its lexicon, which isn't on this
  // computer and Woogles doesn't publish: it can be made from a word list
  // (MakeLexiconModal), and the game loaded again.
  lexiconMissing: { source: string; lexicon: string; error: string } | null;
  // lexiconNote: the game loaded was read as the default lexicon, its
  // record naming none, and its tiles fit others too (to read it as one).
  lexiconNote: { source: string; lexicon: string; lexica: string[]; pick: string } | null;
  closeLexiconNote: () => void;
  // A play being placed: the arrow typed letters go from, and its tiles.
  arrow: Arrow | null;
  placed: Placed[];
  // The rack of the player on turn being edited, in a box over the rack.
  editingRack: boolean;

  // load and loadAs replace the game with source's (as lexicon, or the one
  // its record names): false if the user kept the game shown, which has
  // changes not saved (askReplace); true otherwise, loaded or not (error).
  load: (source: string) => Promise<boolean>;
  // The turn to show the game the app opens with at first (the analysis
  // board's turn=), null for its last.
  initialTurn: number | null;
  loadAs: (source: string, lexicon: string) => Promise<boolean>;
  // newGame starts a game; it returns why it couldn't, null, or undefined
  // if the user kept the game shown.
  newGame: (o: NewGameOptions) => Promise<string | null | undefined>;
  // adopt shows a game view another part of the app made (a game's
  // owner's, such as the computer's move), at its last turn.
  adopt: (game: GameView) => void;
  // askReplace, before the game is replaced (by what: a source, or "" for
  // a new game), asks the user if it has changes not saved (ReplaceModal):
  // to save it first, drop them, or keep it. Whether to go ahead.
  askReplace: (what: string) => Promise<boolean>;
  replacing: { what: string; answer: (go: boolean) => void } | null;
  // focusRack: a game just started, or a move just made, the rack to type
  // next (the Turn panel focuses its rack's input, then clears it).
  focusRack: boolean;
  rackFocused: () => void;
  // installAsked counts the menu's Install Macondo: each brings back the
  // install notice (UpdateNotice), closed or not shown.
  installAsked: number;
  askInstall: () => void;
  // restore reopens a game a snapshot was made of (the browser's reload),
  // at a turn; false if it couldn't, or a game was opened meanwhile.
  restore: (snapshot: string, turn: number) => Promise<boolean>;
  // The game kept when the app last quit without asking (a Ctrl+C in its
  // terminal, its page gone), reopened at its last turn, with a notice.
  reopen: () => Promise<void>;
  openFile: () => Promise<void>;
  setTurn: (turn: number) => void;
  step: (delta: number) => void;
  genMoves: () => Promise<void>;
  // Auto: each position's moves are listed as it's gone to (the moves
  // panel asks for them, listMoves). listing: they're being listed;
  // starting: the searches being started, which wait for that list, and
  // which the next waits for; movesFailed: they couldn't be listed here.
  autoMoves: boolean;
  setAutoMoves: (on: boolean) => void;
  listMoves: () => Promise<void>;
  listing: boolean;
  starting: number;
  movesFailed: boolean;
  select: (m: GenMove | null) => void;
  // pickAlso adds a move to those picked, or takes it off them.
  pickAlso: (m: GenMove) => void;
  setPeek: (m: GenMove | null) => void;
  // A sim of the position shown, with the sim settings, or those changed
  // by with (not saved).
  startSim: (with_?: Partial<SimSettings>) => Promise<void>;
  stopSim: () => Promise<void>;
  onSim: (u: SimUpdate) => void;
  setSimSettings: (s: SimSettings) => void;
  // How the engine runs every search (threads, tables), and the value
  // nets (null: unsaved, the configuration's).
  engineSettings: EngineSettings;
  netSettings: NetSettings | null;
  setEngineSettings: (s: EngineSettings) => void;
  setNetSettings: (s: NetSettings) => void;
  // The release whose notes were last shown or put away (gui.yaml's
  // notes-seen; see changelog.ts), and notesFresh: the settings came
  // from no file, the app's first run here. seeNotes keeps the release
  // running as seen.
  notesSeen: string;
  notesFresh: boolean;
  seeNotes: (running: string) => void;
  // The value net's verdicts on moves, by position (posKey) and move (in
  // the engine's notation), and the net's name; netBusy while it works.
  netValues: Record<string, { net: string; values: Record<string, NetValue> }>;
  netBusy: boolean;
  evalNet: (sius: string[]) => Promise<void>;
  setNewGameOptions: (o: NewGameOptions) => void;
  startInfer: (with_?: Partial<InferSettings>) => Promise<void>;
  stopInfer: () => Promise<void>;
  onInfer: (u: InferUpdate) => void;
  setInferSettings: (s: InferSettings) => void;
  openInfer: (open: boolean) => void;
  startEndgame: () => Promise<void>;
  stopEndgame: () => Promise<void>;
  onEndgame: (u: EndgameUpdate) => void;
  setEndgameSettings: (s: EndgameSettings) => void;
  // A pre-endgame of the position shown: every play, or (opts) the plays
  // picked (their moves in SIU) or every play with them always solved.
  // startPeg solves the pre-endgame: with opts (the play picker's), the
  // plays picked (and those pinned), every play, or, for one play, only
  // one order of the bag (eventuality); skipPlayed leaves out the move
  // played here.
  startPeg: (opts?: { plays: string[]; all: boolean; eventuality?: string; skipPlayed?: boolean }) => Promise<void>;
  stopPeg: () => Promise<void>;
  onPeg: (u: PegUpdate) => void;
  onPegOrder: (p: PegOrderProgress) => void;
  setPegSettings: (s: PegSettings) => void;
  showSearch: (k: "sim" | "peg") => void;
  explainOrder: (play: PegPlay, o: PegOutcome) => Promise<void>;
  explainOneOrder: (st: PegSettings, plays: string[]) => Promise<void>;
  startExplain: (vs?: string) => Promise<void>;
  stopExplain: () => Promise<void>;
  onExplain: (u: ExplainUpdate) => void;
  openExplain: (open: boolean) => void;
  setExplainSettings: (s: ExplainSettings) => void;
  closeEventuality: () => void;
  openExplore: (play: string | null) => void;
  closeExplore: () => void;
  showLine: (l: { mine: Tile[]; theirs: Tile[] } | null) => void;
  openDetails: (play: string | null, tab?: string) => void;
  setHeat: (h: SimHeat | null, label?: string) => void;
  // What the heat map shows ("Their replies to 8D WINDY"), for its picture.
  heatLabel: string;
  // The full view: the board alone in the window (the screen), with the
  // unseen tiles beside it.
  fullView: boolean;
  setFullView: (on: boolean) => void;
  showReply: (r: { play: string; tiles: Tile[] } | null) => void;
  pin: (m: GenMove) => void;
  // pinPicks pins the moves picked; several are put back then.
  pinPicks: () => void;
  unpin: (siu: string) => void;
  setMatch: (siu: string, match: boolean) => void;
  // pinPlay pins the play being placed, and puts its tiles back.
  pinPlay: () => Promise<void>;
  openAnalysis: (open: boolean) => void;
  startAnalysis: () => Promise<void>;
  stopAnalysis: () => Promise<void>;
  onAnalysis: (u: AnalysisUpdate) => void;
  setAnalysisSettings: (s: AnalysisSettings) => void;
  setAnalysisFollow: (follow: boolean) => void;
  openVolunteer: (open: boolean) => void;
  setVolunteerSettings: (s: VolunteerSettings) => void;
  // startVolunteer starts volunteering; it returns why it couldn't, or
  // null.
  startVolunteer: () => Promise<string | null>;
  // stopVolunteer stops at once (now), or after the game under way.
  stopVolunteer: (now: boolean) => Promise<void>;
  keepVolunteering: () => Promise<void>;
  onVolunteer: (u: VolunteerUpdate) => void;
  // openLibrary opens the library (on one of its tabs, if given) or
  // closes it.
  openLibrary: (open: boolean, tab?: string) => void;
  libraryTab: string | null;
  // openLibraryGame loads a game of the library and shows its analysis,
  // at a turn if one is given.
  openLibraryGame: (name: string, turn?: number) => Promise<void>;
  setBatchSettings: (b: BatchSettings) => void;
  // picks are the games picked in the library's lists of cross-tables'
  // and Woogles' games, by source, kept while the app runs; batchDraft the
  // sources a new batch starts with (taken by its form).
  picks: Record<string, Found>;
  setPicks: (p: Record<string, Found>) => void;
  batchDraft: string[] | null;
  setBatchDraft: (sources: string[] | null) => void;
  // startBatch analyzes a batch of games (both players' moves in those of
  // both, where only one player's are analyzed); it returns why it
  // couldn't, or null.
  // lexicon is the one games whose record names none are read as ("" the
  // default), lexica those chosen for some of them, by source.
  startBatch: (name: string, sources: string[], both: string[], lexicon: string, lexica: Record<string, string>) => Promise<string | null>;
  stopBatch: () => Promise<void>;
  onBatch: (u: BatchUpdate) => void;
  // applySettings takes the settings read from the settings file.
  applySettings: (s: Settings) => void;
  toggleView: () => void;
  setFreeCamera: (on: boolean) => void;
  resetCamera: () => void;
  setLook: (l: Partial<Look>) => void;
  clearError: () => void;

  clickSquare: (row: number, col: number) => void;
  // A tile of the rack clicked while placing a play: placed at the arrow,
  // as if typed; a blank asks which letter it is, and a choice tile (±)
  // which of its faces (blankFor: the tile asked about).
  clickRackTile: (letter: string, place?: number) => void;
  blankFor: string | false;
  // The square a tile asked about was dropped on (null: it goes at the
  // arrow).
  blankAt: { row: number; col: number; place?: number } | null;
  // A tile dragged and let go: from a place on the rack or a square, to
  // another.
  dropTile: (from: From, to: NonNullable<Over>, letter: string) => void;
  // The tiles typed or tapped for an exchange (null: none being made); a
  // rack tile tapped meanwhile adds to them, or takes them away.
  swap: string | null;
  setSwap: (tiles: string | null) => void;
  placeBlank: (letter: string | null) => void;
  editRack: (open: boolean) => void;
  type: (letter: string, blank: boolean) => void;
  // In OMGNums, the digits typed after a [, for a tile of 10 to 20 (null:
  // none being typed).
  numberTyped: string | null;
  typeNumber: () => void;
  backspace: () => void;
  space: () => void;
  cancelPlay: () => void;
  // recallTiles takes back the tiles placed this turn (the arrow back
  // where they started), or a move picked off the board.
  recallTiles: () => void;
  // shuffleRack shuffles the rack shown at the position (rackOrder).
  shuffleRack: () => void;
  // The order the rack of a position (key, as posKey) was shuffled to, its
  // tiles each once.
  rackOrder: ({ key: string } & RackOrder) | null;
  commitPlay: () => Promise<void>;
  // commitMove plays a move from the engine's list.
  commitMove: (m: GenMove) => Promise<void>;
  // commitTop makes the best move by static equity: the first listed, or
  // the first of the list Generate moves would give.
  commitTop: () => Promise<void>;
  pass: () => Promise<void>;
  exchange: (tiles: string) => Promise<void>;
  // challenge challenges the play before the turn shown: the words
  // challenged (all, if none), a 5- or 10-point bonus for each word or
  // once.
  challenge: (words: string[], perWord: boolean) => Promise<void>;
  setChallengeRule: (rule: string) => Promise<void>;
  // fixScores gives the plays the record scores wrong the board's scores;
  // setScoredAs notes a play was written down as another score.
  // challengeBonuses takes a challenge's bonus folded into plays' scores
  // out of them, a bonus after each (turns: the plays'). scoresKept: the
  // scores the record has were kept as they are, and aren't asked about
  // again for this game.
  fixScores: () => Promise<void>;
  challengeBonuses: (turns: number[]) => Promise<void>;
  scoresKept: boolean;
  keepScores: () => void;
  // scoresAsWritten: the searches start from the totals as written down
  // (where a play was written down wrong); set, the searches stop and
  // their results, from the other totals, go.
  scoresAsWritten: boolean;
  setScoresAsWritten: (on: boolean) => Promise<void>;
  // Notes on moves, the players' names, the game saved as a GCG; notice
  // says what was done (a file saved), until closed.
  setNote: (turn: number, text: string) => Promise<void>;
  // noteDraft is a note written at a turn with no move yet, of a line: it
  // goes on the move made there (a play, pass, exchange or challenge).
  noteDraft: { line: number; turn: number; text: string } | null;
  setNoteDraft: (text: string) => void;
  setPlayers: (names: string[]) => Promise<void>;
  // setViewer shows the game to a player, as they saw it (their rack at
  // every turn, the other's never), or to the player on turn (-1).
  setViewer: (player: number) => Promise<void>;
  // exportGCG saves a line as a GCG to a file asked for (the path, "" if
  // not saved): the line shown, or line, which is then shown. Asked of a
  // game with variations with no line, it asks which line first
  // (saveLineAsk). It's Save as GCG: on the desktop, Save (saveGame) then
  // saves the line there again (savedAs).
  exportGCG: (line?: number) => Promise<string>;
  // saveGame saves the game the app's way (savesInBrowser): kept in the
  // browser, every line, or as a GCG of a line: to the file it was
  // opened from or saved as (savedAs), without asking, line that file's
  // line or none; else exportGCG. What it saved (the saved game's ID, the file's path),
  // "" if not.
  saveGame: (line?: number) => Promise<string>;
  // gcgSaved is the GCG file a game was just saved as (exportGCG), until
  // a view of it says so (savedAs).
  gcgSaved: { game: GameView; file: string; line: number } | null;
  saveLineAsk: boolean;
  // toLine shows a line (at the turn where it parts from the one shown):
  // whether it's shown.
  toLine: (id: number) => Promise<boolean>;
  // copyCGP puts the position shown on the clipboard as a CGP.
  copyCGP: () => Promise<void>;
  notice: string | null;
  clearNotice: () => void;
  setScoredAs: (turn: number, points: number) => Promise<void>;
  // setTimePenalty sets the points a player lost on time; the board goes
  // to the game's end.
  setTimePenalty: (player: number, points: number) => Promise<void>;
  setRack: (player: number, rack: string) => Promise<void>;
  // cutting: a rack set at a move it doesn't fit, which would delete the
  // moves from there (RackCutModal): rack, the move played there, how many
  // moves would go, and the answer (whether to set it).
  cutting: { rack: string; move: string; moves: number; answer: (go: boolean) => void } | null;
  // The game's lines: switchLine shows one, at a turn.
  switchLine: (id: number, turn: number) => Promise<void>;
  deleteLine: (id: number) => Promise<void>;
  promoteLine: (id: number) => Promise<void>;
};

// Nothing being placed, no moves listed: as after going to another turn.
// The state of a game just opened (loaded, restored, reopened from the
// browser's saved games), at a turn: nothing of the last one's searches,
// panels or picks.
const opened = (game: GameView | null, turn: number) => ({
  game,
  turn,
  ...fresh,
  scoresKept: false,
  noteDraft: null,
  sim: null,
  endgame: null,
  peg: null,
  infer: null,
  inferOpen: false,
  inferError: null,
  explain: null,
  explainOpen: false,
  analysis: null,
  analysisOpen: false,
  pinned: {},
  netValues: {},
});

const fresh = {
  moves: [],
  movesTurn: null,
  movesFrom: "",
  movesPlayed: null,
  movesFailed: false,
  selected: null,
  peek: null,
  arrow: null,
  placed: [],
  blankFor: false as const,
  editingRack: false,
  details: null,
  heat: null,
  reply: null,
  lineShown: null,
  eventuality: null,
  exploreOpen: false,
};

// The searches whose positions an edit changed (stale): their updates,
// a running one's last among them, are dropped (see staleSearches).
const dropped = new Set<number>();

// The searches held of one position each, and how each is stopped.
const searches = {
  sim: () => GameService.StopSim(),
  infer: () => GameService.StopInfer(),
  endgame: () => GameService.StopEndgame(),
  peg: () => GameService.StopPeg(),
  explain: () => GameService.StopExplain(),
} as const;

// staleSearches is, after an edit made the game after of before, the
// searches held whose positions it changed, as nulls to set: a rack set
// again, a move made again before them, a score written down. Each gone
// is stopped if it's running. Of the line shown, a search's position
// changed if it isn't as it was, or is gone; of another line, if it's at
// or after the first position the edit changed and that line shares it
// (a rack set at a turn the lines share is set in both).
function staleSearches(s: State, before: GameView | null, after: GameView): Partial<State> {
  if (!before || before.line !== after.line) return {};
  const same = (t: number) => t < after.positions.length && t < before.positions.length && JSON.stringify(before.positions[t]) === JSON.stringify(after.positions[t]);
  let first = 0;
  while (first < before.positions.length && same(first)) first++;
  if (first === before.positions.length && before.positions.length === after.positions.length) return {};
  const stale: Partial<State> = {};
  for (const k of Object.keys(searches) as (keyof typeof searches)[]) {
    const r = s[k];
    if (!r) continue;
    const gone =
      r.line === after.line
        ? !same(r.turn)
        : r.turn >= first && after.branches.some((b) => b.line === r.line && b.turn >= first);
    if (!gone) continue;
    dropped.add(r.id);
    if (r.running) searches[k]().catch(() => {});
    Object.assign(stale, { [k]: null });
  }
  return stale;
}

// fresher: whether a search's update u is to replace cur, the one held. A
// search's updates come two ways: as events, and as the first update, the
// start's answer. A search that ends at once (a read with nothing to read)
// sends its last update before the start answers, so the answer, older,
// arrives after it: it mustn't put the search back to running, with
// nothing left to end it. A later search (a higher id) always replaces.
function fresher(cur: { id: number; running: boolean } | null | undefined, u: { id: number; running: boolean }): boolean {
  if (dropped.has(u.id)) return false;
  if (!cur || u.id > cur.id) return true;
  if (u.id < cur.id) return false;
  // The same search: an update of one that has ended is its last.
  return !(u.running && !cur.running);
}

// How many moves a position's list has.
const listed = 40;

// The last list made by itself (listMoves), settled once the engine is
// done with it (listDone).
let lastList: Promise<void> = Promise.resolve();
export const listDone = () => lastList;

// search starts a search of the engine's, f, which does one thing at a
// time: after the list being made by itself, if one is, and with no other
// begun until it has started.
async function search<T>(set: (s: Partial<State>) => void, get: () => State, f: () => Promise<T>): Promise<T> {
  set({ starting: get().starting + 1 });
  try {
    await lastList;
    return await f();
  } finally {
    // Once the caller has said the search is running.
    setTimeout(() => set({ starting: get().starting - 1 }));
  }
}

export const useApp = create<State>((set, get) => ({
  game: null,
  turn: 0,
  moves: [],
  movesTurn: null,
  movesFrom: "",
  movesPlayed: null,
  movesFailed: false,
  autoMoves: false,
  listing: false,
  starting: 0,
  selected: null,
  pickedMoves: [],
  peek: null,
  sim: null,
  defaults: new Settings(),
  simSettings: new SimSettings(),
  engineSettings: new EngineSettings(),
  netSettings: null,
  notesSeen: "",
  notesFresh: false,
  netValues: {},
  netBusy: false,
  blankFor: false,
  blankAt: null,
  numberTyped: null,
  swap: null,
  evalNet: async (sius) => {
    const { game, turn, netBusy } = get();
    if (!game || netBusy) return;
    const key = posKey(get());
    const have = get().netValues[key]?.values ?? {};
    const want = sius.filter((s) => !have[s]);
    if (!want.length) return;
    set({ netBusy: true, error: null });
    try {
      const [vals, net] = await search(set, get, () => GameService.NetValues(turn, want));
      const values = { ...(get().netValues[key]?.values ?? {}) };
      for (const v of vals ?? []) values[v.siu] = v;
      set({ netValues: { ...get().netValues, [key]: { net, values } } });
    } catch (e) {
      set({ error: message(e) });
    } finally {
      set({ netBusy: false });
    }
  },
  newGameOptions: new NewGameOptions(),
  playSettings: new PlaySettings(),
  details: null,
  heat: null,
  reply: null,
  pinned: {},
  rackOrder: null,
  endgame: null,
  endgameSettings: new EndgameSettings(),
  peg: null,
  pegSettings: new PegSettings(),
  searchShown: "sim",
  eventuality: null,
  exploreOpen: false,
  explorePlay: null,
  explain: null,
  explainOpen: false,
  explainSettings: new ExplainSettings(),
  analysis: null,
  analysisOpen: false,
  analysisSettings: new AnalysisSettings(),
  analysisFollow: true,
  volunteer: null,
  volunteerGame: null,
  volunteerSettings: new VolunteerSettings(),
  volunteerOpen: false,
  libraryOpen: false,
  libraryTab: null,
  notice: null,
  scoresAsWritten: false,
  batch: null,
  batchSettings: new BatchSettings(),
  infer: null,
  inferSettings: new InferSettings(),
  inferOpen: false,
  inferError: null,
  lineShown: null,
  view: "top",
  freeCamera: false,
  cameraReset: 0,
  look: { style: "lagoon", tileColor: "", boardColor: "", mode: "dark", pool: "alpha", hideLabels: false },
  busy: null,
  error: null,
  lexiconFit: null,
  lexiconMissing: null,
  lexiconNote: null,
  closeLexiconNote: () => set({ lexiconNote: null }),
  arrow: null,
  placed: [],
  editingRack: false,

  load: (source) => get().loadAs(source, ""),
  initialTurn: null,

  replacing: null,
  cutting: null,
  askReplace: async (what) => {
    if (!get().game) return true;
    let unsaved = false;
    try {
      unsaved = await GameService.Unsaved();
    } catch {
      // Not known: go ahead, as before the app asked.
    }
    if (!unsaved) return true;
    get().replacing?.answer(false); // an earlier ask, overtaken
    return new Promise<boolean>((resolve) =>
      set({
        replacing: {
          what,
          answer: (go) => {
            set({ replacing: null });
            resolve(go);
          },
        },
      }),
    );
  },

  loadAs: async (source, lexicon) => {
    if (!(await get().askReplace(source))) return false;
    set({ busy: "Loading " + source, error: null, lexiconFit: null, lexiconNote: null, lexiconMissing: null });
    try {
      const game = await GameService.LoadAs(source, lexicon);
      // Read as the default lexicon, its record naming none: said, if its
      // tiles fit others too.
      if (game?.lexiconDefault) {
        GameService.LexiconsFor(source)
          .then((fit) => {
            const others = (fit.lexica ?? []).filter((l) => l !== game.lexicon);
            if (others.length && get().game === game) set({ lexiconNote: { source, lexicon: game.lexicon, lexica: fit.lexica ?? [], pick: fit.pick } });
          })
          .catch(() => {});
      }
      set(opened(game, game ? game.positions.length - 1 : 0));
      // Its file gone, the library's copy of it.
      if (game?.copy) set({ notice: game.copy });
      // A CGP's last move put right, or left out.
      if (game?.loadNote) set({ notice: game.loadNote });
      // Its analysis, if one was saved (or Woogles has one of it: a
      // request, which another game may be loaded before it's answered).
      GameService.SavedAnalysis()
        .then((a) => {
          if (a && !get().analysis && get().game?.source === game?.source) set({ analysis: a });
        })
        .catch(() => {});
    } catch (e) {
      const error = message(e);
      // A lexicon that isn't here: one Woogles doesn't publish can be made
      // from a word list (MakeLexiconModal), and the game opens; one it
      // publishes couldn't be downloaded, an error.
      const missing = /could not get lexicon (\S+?): \S+ is not in /.exec(error);
      if (missing) {
        const lexicon = missing[1];
        GameService.LexiconList()
          .then((l) => {
            if ((l ?? []).some((x) => x.name === lexicon && x.published)) set({ error });
            else set({ lexiconMissing: { source, lexicon, error } });
          })
          .catch(() => set({ error }));
        return true;
      }
      set({ error });
      // A GCG that doesn't name its lexicon may be another's.
      if (!lexicon) {
        GameService.LexiconsFor(source)
          .then((fit) => {
            if (fit.lexica?.length && get().error === error) set({ lexiconFit: { source, default: fit.default, lexica: fit.lexica, pick: fit.pick, error } });
          })
          .catch(() => {});
      }
    } finally {
      set({ busy: null });
    }
    return true;
  },

  focusRack: false,
  rackFocused: () => set({ focusRack: false }),
  installAsked: 0,
  askInstall: () => set((s) => ({ installAsked: s.installAsked + 1 })),
  newGame: async (o) => {
    if (!(await get().askReplace(""))) return undefined;
    set({ busy: "Starting a game", error: null });
    try {
      const game = await GameService.New(o);
      if (game) set({ game, turn: 0, focusRack: true, ...fresh, scoresKept: false, noteDraft: null, sim: null, endgame: null, peg: null, infer: null, inferOpen: false, inferError: null, explain: null, explainOpen: false, analysis: null, analysisOpen: false, pinned: {}, netValues: {}, lexiconNote: null, lexiconFit: null });
      return null;
    } catch (e) {
      return message(e);
    } finally {
      set({ busy: null });
    }
  },

  reopen: async () => {
    try {
      const game = await GameService.Reopen();
      if (!game || get().game) return;
      set({ ...opened(game, game.positions.length - 1), notice: game.copy });
    } catch (e) {
      set({ error: message(e) });
    }
  },

  adopt: (game) => {
    const before = get().game;
    set({ game, turn: game.positions.length - 1, ...fresh, netValues: {}, ...staleSearches(get(), before, game), ...kept(get(), before, game) });
  },

  restore: async (snapshot, turn) => {
    try {
      // Go keeps a game opened meanwhile and gives null.
      const game = await GameService.Restore(snapshot);
      if (!game || get().game) return false;
      set(opened(game, Math.max(0, Math.min(turn, game.positions.length - 1))));
      return true;
    } catch (e) {
      console.warn("the saved game can't be reopened", e);
      return false;
    }
  },

  openFile: async () => {
    try {
      const path = await GameService.OpenFile();
      if (path) await get().load(path);
    } catch (e) {
      set({ error: message(e) });
    }
  },

  setTurn: (turn) => {
    const g = get().game;
    if (!g) return;
    const t = Math.max(0, Math.min(turn, g.positions.length - 1));
    if (t !== get().turn) set({ turn: t, ...fresh });
  },

  step: (delta) => get().setTurn(get().turn + delta),

  genMoves: async () => {
    const { game, turn, busy } = get();
    if (!game || busy) return;
    set({ busy: "Generating moves", error: null });
    try {
      const list = await search(set, get, () => GameService.Moves(turn, listed, true));
      if (get().turn === turn) set({ moves: list.moves ?? [], movesFrom: list.from, movesPlayed: list.played, movesTurn: turn, movesFailed: false, selected: null });
    } catch (e) {
      // Auto doesn't ask again here, after the error said.
      set({ error: message(e), movesFailed: true });
    } finally {
      set({ busy: null });
    }
  },

  setAutoMoves: (on) => {
    set({ autoMoves: on, movesFailed: false });
    persist(set, get);
  },

  // Unlike genMoves this isn't busy, which would drop an edit made
  // meanwhile: the list is dropped instead, if the game or the turn shown
  // is another by the time it comes. A move picked stays picked. It says
  // no error: Generate moves is offered there, which does.
  listMoves: async () => {
    const { game, turn } = get();
    if (!game || get().listing) return;
    const here = () => get().game === game && get().turn === turn;
    set({ listing: true });
    const made = GameService.Moves(turn, listed, true);
    lastList = made.then(
      () => {},
      () => {},
    );
    try {
      const list = await made;
      if (here()) set({ moves: list.moves ?? [], movesFrom: list.from, movesPlayed: list.played, movesTurn: turn });
    } catch {
      if (here()) set({ movesFailed: true });
    } finally {
      set({ listing: false });
    }
  },

  select: (m) => set(m ? { selected: m, pickedMoves: [], peek: null, arrow: null, placed: [], blankFor: false } : { selected: null, pickedMoves: [], peek: null, arrow: null, placed: [], blankFor: false, lineShown: null }),
  pickAlso: (m) => {
    const now = picksOf(get());
    const picks = now.some((x) => x.siu === m.siu) ? now.filter((x) => x.siu !== m.siu) : [...now, m];
    get().select(picks[picks.length - 1] ?? null);
    set({ pickedMoves: picks });
  },
  setPeek: (m) => set({ peek: m }),

  // A sim of the position shown; its updates come as "sim" events.
  startSim: async (with_) => {
    const { game, turn } = get();
    const simSettings = simToRun(get(), with_);
    if (!game) return;
    set({ error: null, selected: null, heat: null });
    try {
      const pins = get().pinned[posKey(get())] ?? [];
      const u = await search(set, get, () =>
        GameService.Sim(
          turn,
          simSettings,
          pins.map((p) => new SimExtra({ siu: p.move.siu, match: p.match })),
        ),
      );
      if (u) set(fresher(get().sim, u) ? { sim: u, searchShown: "sim" } : { searchShown: "sim" });
      // Tiles known on the opponent's rack were for this sim.
      if (simSettings.oppRack) set({ simSettings: new SimSettings({ ...get().simSettings, oppRack: "" }) });
    } catch (e) {
      set({ error: message(e) });
    }
  },

  stopSim: async () => {
    try {
      await GameService.StopSim();
    } catch (e) {
      set({ error: message(e) });
    }
  },

  // An update of the sim running, or its last; an older sim's is dropped.
  onSim: (u) => {
    if (!fresher(get().sim, u)) return;
    set({ sim: u });
  },

  setSimSettings: (s) => {
    set({ simSettings: s });
    persist(set, get);
  },
  setEngineSettings: (s) => {
    set({ engineSettings: s });
    persist(set, get);
  },
  setNetSettings: (s) => {
    // The net values shown were another net's, or another server's.
    set({ netSettings: s, netValues: {} });
    persist(set, get);
  },
  seeNotes: (running) => {
    if (get().notesSeen === running) return;
    set({ notesSeen: running, notesFresh: false });
    persist(set, get);
  },

  // The details of a sim's play (null closes them, and the heat map goes).
  openDetails: (play, tab) => set(play ? { details: { play, tab }, reply: null, inferOpen: false, eventuality: null, exploreOpen: false, explainOpen: false, analysisOpen: false } : { details: null, heat: null, reply: null }),
  setHeat: (h, label = "") => set({ heat: h, heatLabel: label }),
  heatLabel: "",
  fullView: false,
  setFullView: (on) => {
    set({ fullView: on });
    (on ? Window.Fullscreen() : Window.UnFullscreen()).catch(() => {});
  },
  showReply: (r) => set({ reply: r }),

  pin: (m) => {
    const k = posKey(get());
    const pins = get().pinned[k] ?? [];
    if (pins.some((p) => p.move.siu === m.siu)) return;
    set({ pinned: { ...get().pinned, [k]: [...pins, { move: m, match: true }] } });
  },
  pinPicks: () => {
    const picks = picksOf(get());
    picks.forEach((m) => get().pin(m));
    if (picks.length > 1) get().select(null);
  },
  unpin: (siu) => {
    const k = posKey(get());
    set({ pinned: { ...get().pinned, [k]: (get().pinned[k] ?? []).filter((p) => p.move.siu !== siu) } });
  },
  setMatch: (siu, match) => {
    const k = posKey(get());
    set({ pinned: { ...get().pinned, [k]: (get().pinned[k] ?? []).map((p) => (p.move.siu === siu ? { ...p, match } : p)) } });
  },
  pinPlay: async () => {
    const { game, turn, arrow, placed, blankFor } = get();
    const pos = game?.positions[turn];
    if (!game || !pos || blankFor || waitsForComputer(game, pos)) return;
    const p = play(grid(pos.tiles ?? [], game.dim), placed, arrow?.down ?? false);
    if (!p) return;
    try {
      const m = await GameService.MoveAt(turn, "play", p.coords, p.word, "");
      if (m) {
        get().pin(m);
        set({ arrow: null, placed: [] });
      }
    } catch (e) {
      set({ error: message(e) });
    }
  },

  // A read of the opponent's leave before the position shown, its panel
  // opened; its updates come as "infer" events.
  // with_: settings for this read only (the panel's "hold over" a two-turn
  // read where there's nothing else to read).
  startInfer: async (with_) => {
    const { game, turn } = get();
    const inferSettings = with_ ? new InferSettings({ ...get().inferSettings, ...with_ }) : get().inferSettings;
    if (!game) return;
    set({ error: null, inferError: null, inferOpen: true, details: null, heat: null, reply: null, eventuality: null, exploreOpen: false, explainOpen: false, analysisOpen: false });
    try {
      const u = await search(set, get, () => GameService.Infer(turn, inferSettings));
      if (u && fresher(get().infer, u)) set({ infer: u });
    } catch (e) {
      // In the panel the read opened, not under it.
      set({ inferError: message(e) });
    }
  },
  stopInfer: async () => {
    try {
      await GameService.StopInfer();
    } catch (e) {
      set({ error: message(e) });
    }
  },
  onInfer: (u) => {
    if (!fresher(get().infer, u)) return;
    set({ infer: u });
  },
  setInferSettings: (s) => {
    set({ inferSettings: s });
    persist(set, get);
  },
  openInfer: (open) => set(open ? { inferOpen: true, details: null, heat: null, reply: null, eventuality: null, exploreOpen: false, explainOpen: false, analysisOpen: false } : { inferOpen: false }),

  // An endgame search of the position shown; its updates come as
  // "endgame" events.
  startEndgame: async () => {
    const { game, turn, endgameSettings } = get();
    if (!game) return;
    set({ error: null, selected: null, lineShown: null });
    try {
      const u = await search(set, get, () => GameService.Endgame(turn, endgameSettings));
      if (u && fresher(get().endgame, u)) set({ endgame: u });
    } catch (e) {
      set({ error: message(e) });
    }
  },
  stopEndgame: async () => {
    try {
      await GameService.StopEndgame();
    } catch (e) {
      set({ error: message(e) });
    }
  },
  // An update of the search running, or its last; an older one's is
  // dropped (sims and searches share their numbering).
  onEndgame: (u) => {
    if (!fresher(get().endgame, u)) return;
    set({ endgame: u });
  },
  setEndgameSettings: (s) => {
    set({ endgameSettings: s });
    persist(set, get);
  },
  showLine: (l) => set({ lineShown: l }),

  // A pre-endgame search of the position shown, the user's plays pinned
  // there always solved; its updates come as "peg" events.
  startPeg: async (opts) => {
    const { game, turn, pegSettings } = get();
    if (!game) return;
    set({ error: null, selected: null, lineShown: null, eventuality: null, exploreOpen: false });
    try {
      const pins = (get().pinned[posKey(get())] ?? []).map((p) => p.move.siu);
      const plays = opts ? [...new Set([...pins, ...opts.plays])] : pins;
      const st = opts
        ? new PegSettings({ ...pegSettings, onlyPinned: !opts.all, eventuality: opts.all ? "" : (opts.eventuality ?? ""), skipPlayed: !!opts.skipPlayed })
        : pegSettings;
      // Tiles known on the opponent's rack, and the one order of the bag,
      // were for this search.
      const once = () => {
        if (pegSettings.oppRack || pegSettings.eventuality) set({ pegSettings: new PegSettings({ ...get().pegSettings, oppRack: "", eventuality: "" }) });
      };
      if (st.eventuality && st.onlyPinned) {
        once();
        return get().explainOneOrder(st, plays);
      }
      const u = await search(set, get, () => GameService.Peg(turn, st, plays));
      if (u) set(fresher(get().peg, u) ? { peg: u, searchShown: "peg" } : { searchShown: "peg" });
      once();
    } catch (e) {
      set({ error: message(e) });
    }
  },
  stopPeg: async () => {
    try {
      await GameService.StopPeg();
    } catch (e) {
      set({ error: message(e) });
    }
  },
  onPeg: (u) => {
    const s = get().peg;
    if (!fresher(s, u)) return;
    // A progress report keeps the plays it has (the same array, so the
    // lists showing them aren't drawn again).
    if (u.same && s && s.id === u.id) {
      set({ peg: { ...u, plays: s.plays, prelim: s.prelim } as PegUpdate });
      return;
    }
    set({ peg: u });
  },
  // How the order being explained stands, until it's explained.
  onPegOrder: (p) => {
    const ev = get().eventuality;
    if (ev && !ev.x && !ev.error && ev.draw === p.draw) set({ eventuality: { ...ev, progress: p } });
  },
  setPegSettings: (s) => {
    set({ pegSettings: s });
    persist(set, get);
  },
  showSearch: (k) => set({ searchShown: k, selected: null, lineShown: null }),
  // Explains how a play of the pre-endgame does for an order of the bag,
  // in a panel beside the board.
  explainOrder: async (play, o) => {
    set({ eventuality: { play, draw: o.draw, x: null, error: null }, inferOpen: false, details: null, heat: null, reply: null, lineShown: null, explainOpen: false, analysisOpen: false });
    const mine = () => get().eventuality?.play.move.siu === play.move.siu && get().eventuality?.draw === o.draw;
    try {
      const x = await search(set, get, () => GameService.PegEventuality(play.move.siu, o.draw));
      if (mine()) set({ eventuality: { play, draw: o.draw, x, error: null } });
    } catch (e) {
      if (mine()) set({ eventuality: { play, draw: o.draw, x: null, error: message(e) } });
    }
  },
  // Explains one order of the bag for the user's one play, without
  // solving the pre-endgame first, in the pre-endgame's panel beside the
  // board.
  explainOneOrder: async (st, plays) => {
    const draw = st.eventuality.toUpperCase();
    const waiting = new PegPlay({ move: new GenMove({ move: "" }) });
    set({
      eventuality: { play: waiting, draw, x: null, error: null, direct: true },
      exploreOpen: true,
      explorePlay: null,
      inferOpen: false,
      details: null,
      heat: null,
      reply: null,
      lineShown: null,
      explainOpen: false,
      analysisOpen: false,
    });
    const mine = () => !!get().eventuality?.direct && get().eventuality?.draw === draw;
    try {
      const x = await search(set, get, () => GameService.PegExplainOne(get().turn, st, plays));
      if (mine() && x) set({ eventuality: { play: new PegPlay({ move: x.play.move }), draw, x, error: null, direct: true } });
    } catch (e) {
      if (mine()) set({ eventuality: { play: waiting, draw, x: null, error: message(e), direct: true } });
    }
  },
  // An explanation of the position shown by a language model, of the sim
  // shown if it's finished (else of a sim first), compared with vs (a play
  // of the sim's) if given; its updates come as "explain" events.
  startExplain: async (vs) => {
    const { game, turn, explainSettings } = get();
    if (!game) return;
    set({ error: null, explainOpen: true, details: null, heat: null, reply: null, inferOpen: false, eventuality: null, exploreOpen: false, searchShown: "sim" });
    try {
      const pins = get().pinned[posKey(get())] ?? [];
      const u = await search(set, get, () =>
        GameService.Explain(
          turn,
          new ExplainSettings({ ...explainSettings, vs: vs ?? "" }),
          simToRun(get()),
          pins.map((p) => new SimExtra({ siu: p.move.siu, match: p.match })),
        ),
      );
      if (u && fresher(get().explain, u)) set({ explain: u });
    } catch (e) {
      set({ error: message(e), explainOpen: !!get().explain });
    }
  },
  stopExplain: async () => {
    try {
      await GameService.StopExplain();
    } catch (e) {
      set({ error: message(e) });
    }
  },
  onExplain: (u) => {
    if (!fresher(get().explain, u)) return;
    set({ explain: u });
  },
  openExplain: (open) =>
    set(open ? { explainOpen: true, details: null, heat: null, reply: null, inferOpen: false, eventuality: null, exploreOpen: false, analysisOpen: false } : { explainOpen: false }),
  setExplainSettings: (s) => {
    set({ explainSettings: new ExplainSettings({ ...s, vs: "" }) });
    persist(set, get);
  },
  closeEventuality: () => {
    const ev = get().eventuality;
    if (ev && !ev.x && !ev.error) GameService.StopPeg();
    // One order explained on its own: its panel goes with it.
    set(ev?.direct ? { eventuality: null, lineShown: null, exploreOpen: false } : { eventuality: null, lineShown: null });
  },
  openExplore: (play) =>
    set({ exploreOpen: true, explorePlay: play, details: null, heat: null, reply: null, inferOpen: false, explainOpen: false, analysisOpen: false }),
  closeExplore: () => {
    get().closeEventuality();
    set({ exploreOpen: false });
  },

  setPlaySettings: (p) => {
    set({ playSettings: p });
    persist(set, get);
  },
  setNewGameOptions: (o) => {
    set({ newGameOptions: o });
    persist(set, get);
  },

  openAnalysis: (open) =>
    set(open ? { analysisOpen: true, details: null, heat: null, reply: null, inferOpen: false, eventuality: null, exploreOpen: false, explainOpen: false } : { analysisOpen: false }),
  startAnalysis: async () => {
    set({ error: null });
    try {
      const u = await search(set, get, () => GameService.AnalyzeGame(get().analysisSettings));
      if (u && fresher(get().analysis, u)) set({ analysis: u });
    } catch (e) {
      set({ error: message(e) });
    }
  },
  stopAnalysis: async () => {
    await GameService.StopAnalysis();
  },
  onAnalysis: (u) => {
    const a = get().analysis;
    if (!fresher(a, u)) return;
    set({ analysis: u });
    // The board follows the turn being analyzed, on the line analyzed.
    const { game, analysisFollow } = get();
    const t = u.progress.turn;
    if (u.running && analysisFollow && game && game.line === u.line && t >= 0 && t !== a?.progress.turn) get().setTurn(t);
  },
  setAnalysisSettings: (a) => {
    set({ analysisSettings: a });
    persist(set, get);
  },
  setAnalysisFollow: (follow) => set({ analysisFollow: follow }),
  openVolunteer: (open) => set({ volunteerOpen: open }),
  setVolunteerSettings: (v) => {
    set({ volunteerSettings: v });
    persist(set, get);
  },
  startVolunteer: async () => {
    try {
      const u = await search(set, get, () => GameService.StartVolunteer(get().volunteerSettings.threads));
      // The panels beside the board close: the app is the volunteer's
      // until it stops.
      set({
        volunteer: u,
        volunteerGame: null,
        volunteerOpen: false,
        explainOpen: false,
        analysisOpen: false,
        inferOpen: false,
        details: null,
        heat: null,
        reply: null,
        eventuality: null,
        exploreOpen: false,
        arrow: null,
        placed: [],
        blankFor: false,
        editingRack: false,
        selected: null,
      });
      return null;
    } catch (e) {
      return message(e);
    }
  },
  stopVolunteer: async (now) => {
    try {
      await GameService.StopVolunteer(now);
    } catch (e) {
      set({ error: message(e) });
    }
  },
  keepVolunteering: async () => {
    await GameService.KeepVolunteering();
  },
  onVolunteer: (u) => {
    const game = u.job?.game;
    if (game) set({ volunteerGame: game });
    else if (!u.job) set({ volunteerGame: null });
    set({ volunteer: u });
    // Stopped: the history has a new game, maybe; the page shows it.
    if (!u.running) set({ volunteerOpen: true });
  },

  openLibrary: (open, tab) => set({ libraryOpen: open, libraryTab: tab ?? null }),
  picks: {},
  setPicks: (picks) => set({ picks }),
  batchDraft: null,
  setBatchDraft: (batchDraft) => set({ batchDraft }),
  openLibraryGame: async (name, turn) => {
    set({ libraryOpen: false });
    if (!(await get().load(name))) return;
    if (get().error || !get().game) return;
    if (turn !== undefined) get().setTurn(turn);
    try {
      const a = await GameService.SavedAnalysis();
      if (a) set({ analysis: a });
    } catch {
      // The analysis drawer offers to analyze it.
    }
    get().openAnalysis(true);
  },
  setBatchSettings: (b) => {
    set({ batchSettings: b });
    persist(set, get);
  },
  startBatch: async (name, sources, both, lexicon, lexica) => {
    try {
      const u = await search(set, get, () => GameService.StartBatch(new BatchSettings({ ...get().batchSettings, name, sources, both, lexicon, lexica, analysis: get().analysisSettings })));
      if (u) set({ batch: u });
      return null;
    } catch (e) {
      return message(e);
    }
  },
  stopBatch: async () => {
    await GameService.StopBatch();
  },
  onBatch: (u) => {
    const b = get().batch;
    if (b && b.id > u.id) return;
    set({ batch: u });
  },

  // The settings read (Go's: the file's over the defaults, every section
  // said but the nets'), each section as it is; what a search is asked
  // for besides (the opponent's tiles, a batch's games) starts empty.
  applySettings: (s) => {
    const d = get().defaults;
    const look = s.look ?? d.look;
    set({
      look: {
        style: boardStyle(look?.style),
        tileColor: look?.tileColor ?? "",
        boardColor: look?.boardColor ?? "",
        mode: colorMode(look?.mode),
        pool: look?.pool === "vowels" ? "vowels" : "alpha",
        hideLabels: !!look?.hideLabels,
      },
      simSettings: new SimSettings({ ...(s.sim ?? d.sim), oppRack: "", cycle: true }),
      endgameSettings: new EndgameSettings(s.endgame ?? d.endgame ?? {}),
      inferSettings: new InferSettings(s.infer ?? d.infer ?? {}),
      pegSettings: new PegSettings({ ...(s.peg ?? d.peg), oppRack: "", eventuality: "", onlyPinned: false }),
      explainSettings: new ExplainSettings({ ...(s.explain ?? d.explain), vs: "" }),
      volunteerSettings: new VolunteerSettings(s.volunteer ?? d.volunteer ?? {}),
      analysisSettings: new AnalysisSettings(s.analysis ?? d.analysis ?? {}),
      batchSettings: new BatchSettings({ ...(s.batch ?? d.batch), name: "", sources: [] }),
      newGameOptions: new NewGameOptions(s.newGame ?? d.newGame ?? {}),
      playSettings: new PlaySettings(s.play ?? d.play ?? {}),
      engineSettings: new EngineSettings(s.engine ?? d.engine ?? {}),
      netSettings: s.nets ? new NetSettings(s.nets) : null,
      autoMoves: s.autoMoves,
      notesSeen: s.notesSeen ?? "",
      notesFresh: !s.saved,
    });
  },
  toggleView: () => set({ view: get().view === "top" ? "3d" : "top", freeCamera: false }),
  setFreeCamera: (on) => set({ freeCamera: on }),
  resetCamera: () => set({ cameraReset: get().cameraReset + 1 }),
  setLook: (l) => {
    set({ look: { ...get().look, ...l } });
    persist(set, get);
  },
  clearError: () => set({ error: null, lexiconFit: null }),

  // A click on an empty square puts the arrow there, across; on the
  // arrow, turns it down; again, takes it away. The tiles placed stay, as
  // on liwords.
  clickSquare: (row, col) => {
    const { game, turn, arrow, placed } = get();
    const pos = game?.positions[turn];
    if (!pos?.playing) return;
    if ((pos.tiles ?? []).some((t) => t.row === row && t.col === col)) return;
    if (arrow && !placed.some((p) => p.row === row && p.col === col) && arrow.row === row && arrow.col === col) {
      set({ arrow: arrow.down ? null : { ...arrow, down: true } });
      return;
    }
    set({ arrow: { row, col, down: false }, blankFor: false, selected: null, editingRack: false, swap: null });
  },

  setSwap: (swap) => set(swap === null ? { swap } : { swap, arrow: null, placed: [], blankFor: false }),
  clickRackTile: (letter, place) => {
    const { swap, game, turn } = get();
    if (swap !== null) {
      const held = splitRack(game?.positions[turn]?.rack ?? "").filter((l) => l === letter).length;
      const taken = splitRack(swap).filter((l) => l === letter).length;
      set({ swap: taken < held ? swap + letter : splitRack(swap).filter((l) => l !== letter).join("") });
      return;
    }
    if (!get().arrow) return;
    if (letter === "?" || choicesOf(letter).length) set({ blankFor: letter, blankAt: null });
    else {
      get().type(letter, false);
      // It leaves its own place empty, not its double's.
      const { placed } = get();
      const last = placed[placed.length - 1];
      if (last?.letter === letter && !last.blank) set({ placed: [...placed.slice(0, -1), { ...last, place }] });
    }
  },
  placeBlank: (letter) => {
    const { blankFor: of, blankAt: at, game, placed } = get();
    set({ blankFor: false, blankAt: null });
    if (!letter) return;
    if (at && game) {
      const put = (l: string, blank: boolean) => set({ placed: [...placed.filter((p) => p.row !== at.row || p.col !== at.col), { ...at, letter: l, blank }] });
      if (of === "?") {
        const l = typedTile(letter, game.alphabet.map((a) => a.letter));
        if (l !== "?" && game.alphabet.some((a) => a.letter === l) && !choicesOf(l).length && rackTile(l) === l) put(l, true);
      } else {
        const face = game.alphabet.find((a) => a.rack === of && (a.letter === letter || a.face === letter));
        if (face) put(face.letter, false);
      }
      return;
    }
    if (of === "?" || of === false) get().type(letter, true);
    else {
      // A choice tile's face, picked or typed (+ for ± is ⊕).
      const face = get().game?.alphabet.find((a) => a.rack === of && (a.letter === letter || a.face === letter));
      if (face) get().type(face.letter, false);
    }
  },

  // The rack box opens on a position being played (a play being placed
  // goes).
  editRack: (open) => {
    const { game, turn } = get();
    if (open && !game?.positions[turn]?.playing) return;
    set(open ? { editingRack: true, arrow: null, placed: [], blankFor: false } : { editingRack: false });
  },

  // A letter typed at the arrow. With the rack known, it must hold the
  // letter, or a blank for it; Shift asks for the blank (not in OMGNums,
  // where Shift types + and *: the blank picker does). In OMGNums a
  // letter comes from the rack's own tile, else a choice tile played as
  // it (± as +), else a blank; [ and two digits type a tile of 10 to 20
  // ([, 1, 3: 13), and a digit after a digit joins it when the rack holds
  // the tile they make and not the second digit.
  type: (letter, blank) => {
    const { game, turn, arrow, placed, numberTyped } = get();
    const pos = game?.positions[turn];
    if (!game || !pos || !arrow) return;
    const omg = game.variant === "omgnums";
    if (omg) {
      if (numberTyped !== null) {
        set({ numberTyped: null });
        if (/^[0-9]$/.test(letter)) {
          if (numberTyped === "") {
            set({ numberTyped: letter });
            return;
          }
          letter = `[${numberTyped}${letter}]`;
        }
      }
    }
    // Q types Catalan's QU (W its L·L, Y its NY).
    letter = typedTile(letter, game.alphabet.map((a) => a.letter));
    if (!game.alphabet.some((a) => a.letter === letter) || letter === "?") return;
    // A rack the record knows whole holds the letter, or a blank for it;
    // one topped up at random doesn't bind what's played, but its tiles
    // are played first (OMGNums' 13, and ± for +). Its blank, only a guess,
    // is played for a letter only once no tile of the letter is left.
    const { rack, drawn } = rackToPlay(game, pos);
    const known = !!rack && !drawn;
    const tiles = rack ? splitRack(leave(rack, placed)) : [];
    // The digit placed last, just before the arrow, and the tile it and
    // this one make (1 and 3: [13]), if the rack holds it.
    const last = placed[placed.length - 1];
    const behind = last && last.row === arrow.row - (arrow.down ? 1 : 0) && last.col === arrow.col - (arrow.down ? 0 : 1);
    const joined = behind && !last.blank && /^[0-9]$/.test(last.letter) ? `[${last.letter}${letter}]` : "";
    const canJoin = joined !== "" && /^[0-9]$/.test(letter) && tiles.includes(joined);
    if (omg && canJoin && !tiles.includes(letter)) {
      set({ placed: [...placed.slice(0, -1), { ...last, letter: joined }] });
      return;
    }
    if (!blank && !tiles.includes(letter)) {
      // A choice tile played as the letter: ± as +.
      const choice = game.alphabet.find((a) => a.rack && tiles.includes(a.rack) && (a.letter === letter || a.face === letter));
      if (choice) letter = choice.letter;
      else if (known) blank = true;
      else if (tiles.includes("?") && !choicesOf(letter).length && rackTile(letter) === letter) {
        // The rack holds none now: those it held are placed already, and
        // any placed past them came from the unseen tiles.
        const held = splitRack(rack).filter((t) => t === letter).length;
        const used = placed.filter((p) => p.letter === letter && !p.blank).length;
        blank = (pos.unseen[letter] ?? 0) <= used - held;
      }
    }
    // A blank isn't a choice tile (±), nor one's face (⊕).
    if (blank && (choicesOf(letter).length || rackTile(letter) !== letter)) return;
    if (known && blank && !tiles.includes("?")) return;
    const next = place(grid(pos.tiles ?? [], game.dim), arrow, placed, letter, blank);
    if (next) set(next);
  },

  typeNumber: () => set({ numberTyped: "" }),

  // Backspace and Space move the arrow back and on, as on liwords;
  // Backspace takes off a tile placed where it moves to.
  backspace: () => {
    const { game, turn, arrow, placed } = get();
    const pos = game?.positions[turn];
    if (!game || !pos || !arrow) return;
    set(backspace(grid(pos.tiles ?? [], game.dim), arrow, placed));
  },

  space: () => {
    const { game, turn, arrow, placed } = get();
    const pos = game?.positions[turn];
    if (!game || !pos || !arrow) return;
    set({ arrow: space(grid(pos.tiles ?? [], game.dim), arrow, placed) });
  },

  cancelPlay: () => set({ arrow: null, placed: [], blankFor: false, numberTyped: null }),
  recallTiles: () => {
    const { placed, arrow } = get();
    if (placed.length) {
      const first = placed[0];
      set({ placed: [], blankFor: false, arrow: arrow && { row: first.row, col: first.col, down: arrow.down } });
    } else if (get().selected) set({ selected: null });
  },
  shuffleRack: () => {
    const { game, turn, placed, blankFor, blankAt, rackOrder } = get();
    // Shown to a player, their own rack at the other's turns.
    const pos = game?.positions[turn];
    if (!pos) return;
    const key = posKey(get());
    const whole = wholeRack(pos.rack || pos.held || "", (pos.rack ? pos.drawn : pos.heldDrawn) ?? "", rackOrder?.key === key ? rackOrder : null);
    const known = whole.known.length;
    const tiles = [...whole.known, ...whole.drawn];
    // The empty places stay where they are, as on liwords.
    const asked = blankFor && blankAt ? [{ letter: blankFor, place: blankAt.place }] : [];
    const places = placesOf(tiles, [...placed.map(usedBy), ...asked]);
    const shuffled = [...tiles];
    for (const part of [tiles.slice(0, known).map((_, i) => i), tiles.slice(known).map((_, i) => known + i)]) {
      const own = part.filter((i) => !places.includes(i));
      // Tiles that aren't all the same come out in another order.
      const same = () => own.every((i) => shuffled[i] === tiles[i]);
      const can = new Set(own.map((i) => tiles[i])).size > 1;
      do
        for (let k = own.length - 1; k > 0; k--) {
          const l = Math.floor(Math.random() * (k + 1));
          [shuffled[own[k]], shuffled[own[l]]] = [shuffled[own[l]], shuffled[own[k]]];
        }
      while (can && same());
    }
    set({
      rackOrder: { key, known: shuffled.slice(0, known), drawn: shuffled.slice(known) },
      placed: placed.map((p, k) => ({ ...p, place: places[k] >= 0 ? places[k] : undefined })),
    });
  },

  // As on liwords: the arrow goes away with a tile dropped on the board or
  // taken off it, a tile dropped on another placed one takes its square
  // (they trade places), and a blank dropped is asked its letter.
  dropTile: (from, to, letter) => {
    const { game, turn, placed, rackOrder } = get();
    const pos = game?.positions[turn];
    if (!game || !pos?.playing) return;
    const key = posKey(get());
    const [rack, drawn] = pos.rack ? [pos.rack, pos.drawn ?? ""] : [pos.held, pos.heldDrawn ?? ""];
    const whole = wholeRack(rack, drawn, rackOrder?.key === key ? rackOrder : null);
    const known = whole.known.length;
    const tiles = [...whole.known, ...whole.drawn];
    // The known tiles' places, or the random ones': a tile stays in its own.
    const part = (i: number): [number, number] => (i < known ? [0, known - 1] : [known, tiles.length - 1]);
    const places = placesOf(tiles, placed.map(usedBy));
    const now: Placed[] = placed.map((p, k) => ({ ...p, place: places[k] >= 0 ? places[k] : undefined }));
    const order = () => ({ rackOrder: { key, known: tiles.slice(0, known), drawn: tiles.slice(known) } });
    // Two places trade their tiles, and the tiles placed their places.
    const trade = (a: number, b: number) => {
      [tiles[a], tiles[b]] = [tiles[b], tiles[a]];
      for (const p of now) p.place = p.place === a ? b : p.place === b ? a : p.place;
    };
    const shift = (a: number, b: number) => {
      const at = moved(tiles.map((_, i) => i), a, b);
      tiles.splice(0, tiles.length, ...moved(tiles, a, b));
      for (const p of now) if (p.place !== undefined) p.place = at.indexOf(p.place);
    };
    const on = (at: { row: number; col: number }) => now.find((p) => p.row === at.row && p.col === at.col);
    const clear = { arrow: null, blankFor: false as const, blankAt: null, selected: null, editingRack: false, swap: null };

    if ("rack" in from && tiles[from.rack] !== letter) return;
    if (to.on === "rack") {
      if ("rack" in from) {
        if (to.slot === from.rack) return;
        shift(from.rack, to.slot);
        set({ placed: now, ...order() });
        return;
      }
      const p = on(from);
      if (!p) return;
      if (p.place !== undefined) {
        const gap = nearestGap(now.flatMap((q) => q.place ?? []), to.slot, part(p.place));
        if (gap !== p.place) trade(gap, p.place);
        shift(gap, to.slot);
      }
      set({ ...clear, placed: now.filter((q) => q !== p), ...order() });
      return;
    }

    const at = { row: to.row, col: to.col };
    if ((pos.tiles ?? []).some((t) => t.row === at.row && t.col === at.col)) return;
    const there = on(at);
    if ("rack" in from) {
      let place = from.rack;
      // The tile there goes where this one was.
      if (there?.place !== undefined && part(there.place)[0] === part(place)[0]) {
        const theirs = there.place;
        trade(place, theirs);
        place = theirs;
      }
      const others = now.filter((q) => q !== there);
      if (letter === "?" || choicesOf(letter).length) set({ ...clear, placed: others, blankFor: letter, blankAt: { ...at, place }, ...order() });
      else set({ ...clear, placed: [...others, { ...at, letter, blank: false, place }], ...order() });
      return;
    }
    const p = on(from);
    if (!p || p === there) return;
    set({
      ...clear,
      placed: [...now.filter((q) => q !== p && q !== there), ...(there ? [{ ...there, row: p.row, col: p.col }] : []), { ...p, ...at }],
      ...order(),
      // A blank moved is asked again; left unanswered, it keeps its letter.
      ...(p.blank ? { blankFor: "?", blankAt: { ...at, place: p.place } } : {}),
    });
  },

  commitPlay: async () => {
    const { game, turn, arrow, placed, blankFor } = get();
    const pos = game?.positions[turn];
    if (!game || !pos || blankFor || waitsForComputer(game, pos)) return;
    const p = play(grid(pos.tiles ?? [], game.dim), placed, arrow?.down ?? false);
    if (!p) {
      set({ error: placed.length ? "Those tiles don't make a play." : "Type a word first." });
      return;
    }
    await move(set, get, () => GameService.Play(turn, "", p.coords, p.word), turn + 1);
  },

  commitTop: async () => {
    const { turn, movesTurn, moves, busy } = get();
    if (busy) return;
    let best = movesTurn === turn ? moves[0] : undefined;
    if (!best) {
      try {
        best = (await search(set, get, () => GameService.Moves(turn, 1, true))).moves?.[0];
      } catch (e) {
        set({ error: message(e) });
        return;
      }
    }
    if (best && get().turn === turn) await get().commitMove(best);
  },

  commitMove: async (m) => {
    const { turn } = get();
    const f =
      m.kind === "play"
        ? () => GameService.Play(turn, "", m.coords, m.word)
        : m.kind === "exchange"
          ? () => GameService.Exchange(turn, "", m.exchanged)
          : () => GameService.Pass(turn, "");
    await move(set, get, f, turn + 1);
  },

  // The final pass ends the game: on to its end, past the rack points.
  pass: () =>
    move(set, get, () => GameService.Pass(get().turn, ""), get().game?.positions[get().turn]?.waiting ? Infinity : get().turn + 1),
  exchange: (tiles) => move(set, get, () => GameService.Exchange(get().turn, "", tiles), get().turn + 1),
  challenge: (words, perWord) => move(set, get, () => GameService.Challenge(get().turn, words, perWord), get().turn + 1),
  setChallengeRule: (rule) => edit(set, get, () => GameService.SetChallengeRule(rule), get().turn),
  fixScores: () => edit(set, get, () => GameService.FixScores(), get().turn),
  // A bonus before the turn shown moves it on one.
  challengeBonuses: (turns) =>
    edit(set, get, () => GameService.ChallengeBonuses(turns), get().turn + turns.filter((t) => t < get().turn).length),
  scoresKept: false,
  keepScores: () => set({ scoresKept: true }),
  setNote: (turn, text) => edit(set, get, () => GameService.SetNote(turn, text), get().turn),
  noteDraft: null,
  setNoteDraft: (text) => {
    const { game, turn } = get();
    if (game) set({ noteDraft: { line: game.line, turn, text } });
  },
  setPlayers: (names) => edit(set, get, () => GameService.SetPlayers(names), get().turn),
  setViewer: (player) => edit(set, get, () => GameService.SetViewer(player), get().turn),
  saveLineAsk: false,
  gcgSaved: null,
  saveGame: async (line) => {
    if (!get().game) return "";
    if (!savesInBrowser) {
      const saved = savedAs(get());
      if (!saved || (line !== undefined && line !== saved.line)) return get().exportGCG(line);
      set({ error: null, notice: null });
      try {
        // "": the line saved there is gone; ask where.
        const path = await GameService.SaveGCG();
        if (!path) return get().exportGCG(line);
        set({ notice: `Saved ${path}` });
        return path;
      } catch (e) {
        set({ error: message(e) });
        return "";
      }
    }
    set({ error: null, notice: null });
    try {
      const id = await GameService.KeepGame();
      set({ notice: "Saved in this browser: it's in the Library" });
      return id;
    } catch (e) {
      set({ error: message(e) });
      return "";
    }
  },
  exportGCG: async (line) => {
    const game = get().game;
    if (!game) return "";
    if (line === undefined && (game.lines ?? []).length > 1) {
      set({ saveLineAsk: true });
      return "";
    }
    if (line !== undefined && !(await get().toLine(line))) return "";
    set({ error: null, notice: null });
    try {
      const path = await GameService.ExportGCG();
      if (path) {
        const game = get().game;
        set({ notice: `Saved as ${path}`, gcgSaved: game && !savesInBrowser ? { game, file: path, line: game.line } : null });
      }
      return path;
    } catch (e) {
      set({ error: message(e) });
      return "";
    }
  },
  toLine: async (id) => {
    const game = get().game;
    if (!game) return false;
    if (game.line !== id) await get().switchLine(id, lineTurn(game, id, get().turn));
    return get().game?.line === id;
  },
  copyCGP: async () => {
    if (!get().game) return;
    set({ error: null, notice: null });
    try {
      await GameService.CopyCGP(get().turn);
      set({ notice: "Copied the position as a CGP" });
    } catch (e) {
      set({ error: message(e) });
    }
  },
  clearNotice: () => set({ notice: null }),
  setScoresAsWritten: async (on) => {
    await Promise.all([GameService.StopSim(), GameService.StopInfer(), GameService.StopEndgame(), GameService.StopPeg(), GameService.StopExplain()]);
    await GameService.SetScoresAsWritten(on);
    set({ scoresAsWritten: on, sim: null, infer: null, endgame: null, peg: null, explain: null, eventuality: null, exploreOpen: false, lineShown: null, details: null, heat: null, reply: null });
  },
  setScoredAs: (turn, points) => edit(set, get, () => GameService.SetScoredAs(turn, points), get().turn),
  setTimePenalty: (player, points) => edit(set, get, () => GameService.SetTimePenalty(player, points), Number.MAX_SAFE_INTEGER),
  // A rack that doesn't fit the move played (or the rest of the game)
  // cuts the line there: asked first (a typo would lose the rest of the
  // game), and said, as its moves from there are gone.
  setRack: async (player, rack) => {
    const { game: before, turn } = get();
    if (!before || get().busy) return;
    if (turn < before.turns.length) {
      let cuts = false;
      try {
        cuts = await GameService.RackCuts(turn, player, rack);
      } catch {
        // Not settable at all: SetRack says why.
      }
      if (cuts) {
        get().cutting?.answer(false); // an earlier ask, overtaken
        const go = await new Promise<boolean>((resolve) =>
          set({
            cutting: {
              rack: rack.trim().toUpperCase(),
              move: before.turns[turn].move.trim().replace(/\s+/g, " "),
              moves: before.turns.length - turn,
              answer: (go) => {
                set({ cutting: null });
                resolve(go);
              },
            },
          }),
        );
        if (!go || get().game !== before || get().turn !== turn) return;
      }
    }
    await edit(set, get, () => GameService.SetRack(turn, player, rack), turn);
    const after = get().game;
    if (before && after && after.line === before.line && turn < before.turns.length && after.turns.length === turn)
      set({
        notice: `The game now ends at move ${turn + 1}: ${rack.trim().toUpperCase()} doesn't fit ${before.turns[turn].move.trim()}, played there, or the moves after it. Load the game again for them (saving now saves it cut).`,
      });
  },
  switchLine: (id, turn) => edit(set, get, () => GameService.SwitchLine(id), turn),
  deleteLine: (id) => edit(set, get, () => GameService.DeleteLine(id), get().turn),
  promoteLine: (id) => edit(set, get, () => GameService.PromoteLine(id), get().turn),
}));

// Runs of tiles are read with the game's alphabet (its bare tiles of
// several letters), whichever way the game came.
useApp.subscribe((s, prev) => {
  if (s.game?.alphabet !== prev.game?.alphabet) {
    setTileLetters((s.game?.alphabet ?? []).map((a) => a.letter));
    setTileFaces(s.game?.alphabet ?? []);
  }
  if (s.game?.variant !== prev.game?.variant) setEquationLabels(s.game?.variant === "omgnums");
});

// lineTurn is the turn to show another line at: where it parts from the
// line shown, or the turn shown.
// savedAs is the GCG file the game shown saves to (saveGame), opened from
// or saved as, and the line kept there; null if none. The view says it,
// but not yet just after the save (gcgSaved).
export function savedAs(s: { game: GameView | null; gcgSaved: State["gcgSaved"] }): { file: string; line: number } | null {
  if (!s.game) return null;
  if (s.game.savedAs) return { file: s.game.savedAs, line: s.game.savedLine };
  return s.gcgSaved?.game === s.game ? { file: s.gcgSaved.file, line: s.gcgSaved.line } : null;
}

export function lineTurn(game: GameView, id: number, turn: number) {
  const b = game.branches.find((b) => b.line === id);
  return b ? b.turn : turn;
}

// persist writes the settings to the settings file.
function persist(set: (s: Partial<State>) => void, get: () => State) {
  const { look, simSettings, newGameOptions, playSettings, endgameSettings, inferSettings, pegSettings, explainSettings, volunteerSettings, analysisSettings, batchSettings, engineSettings, netSettings, autoMoves, notesSeen } = get();
  saveSettings(
    new Settings({
      look,
      sim: simSettings,
      newGame: newGameOptions,
      play: playSettings,
      endgame: endgameSettings,
      infer: inferSettings,
      peg: pegSettings,
      explain: explainSettings,
      volunteer: volunteerSettings,
      analysis: analysisSettings,
      batch: new BatchSettings({ player: batchSettings.player, again: batchSettings.again }),
      engine: engineSettings,
      nets: netSettings,
      autoMoves,
      notesSeen,
    }),
  ).catch((e) =>
    set({ error: "The settings weren't saved: " + message(e) }),
  );
}

// edit makes an edit of the game and goes to the turn after it.
async function edit(
  set: (s: Partial<State>) => void,
  get: () => State,
  f: () => Promise<GameView | null>,
  turn: number,
): Promise<void> {
  if (!get().game || get().busy) return;
  set({ busy: "Saving", error: null });
  try {
    const before = get().game;
    const game = await f();
    if (game) set({ game, turn: Math.min(turn, game.positions.length - 1), ...fresh, netValues: {}, ...staleSearches(get(), before, game) });
  } catch (e) {
    set({ error: message(e) });
  } finally {
    set({ busy: null });
  }
}

// move is edit for a move made at the turn shown: the note drafted there
// (noteDraft) goes on it, in the same edit, and the draft with it. Made,
// the next rack is typed next (focusRack).
async function move(
  set: (s: Partial<State>) => void,
  get: () => State,
  f: () => Promise<GameView | null>,
  turn: number,
): Promise<void> {
  const before = get().game;
  await moveWithNote(set, get, f, turn);
  if (get().game !== before) set({ focusRack: true });
}

async function moveWithNote(
  set: (s: Partial<State>) => void,
  get: () => State,
  f: () => Promise<GameView | null>,
  turn: number,
): Promise<void> {
  const { game, turn: at, noteDraft } = get();
  const draft = game && noteDraft && noteDraft.line === game.line && noteDraft.turn === at ? noteDraft.text.trim() : "";
  if (!draft) return edit(set, get, f, turn);
  let made = false;
  let noteError = "";
  await edit(
    set,
    get,
    async () => {
      const g = await f();
      if (!g) return g;
      made = true;
      try {
        return await GameService.SetNote(at, draft);
      } catch (e) {
        // The move stands, without the note.
        noteError = message(e);
        return g;
      }
    },
    turn,
  );
  if (made) set({ noteDraft: null });
  if (noteError) set({ error: `The move was made, but not its note: ${noteError}` });
}

// A failed call's reason, without the "RuntimeError:" the runtime puts
// before errors from Go.
function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
