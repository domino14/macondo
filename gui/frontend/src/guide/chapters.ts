import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { State } from "../store";
import { posKey, useApp } from "../store";
import type { Target } from "./targets";
import { openExample, useGuide } from "./state";
import quExplanation from "./explanations/sim-qu.md?raw";
import { isMac, isWeb, savesInBrowser } from "../phone";

// The guide's chapters. A step's text is markdown; it can point at a
// control (target), be on one of the examples built into the app
// (gui/examples, loaded as example:<name>), and need the app in a state
// (needs: each says how to get there, and the guide's "Set this up" does
// it). A step to do asks you to try something (tryIt), is done once the
// app is in the state done describes, and can show it (show); you go on
// once it's done, or skip it.
//
// A step goes by the app as it is, never by the buttons pressed: what it
// needs it checks. Needs are what it takes to start a step: once it has
// had them, doing it may change them (a play moves the board on, Infer
// opens its panel) and its done says when it's done (Guide.tsx). What a
// step says the app does is what the app does: change it with the app.
// gui/guide_test.go checks the targets and the examples are there.

// What a step needs: its label, whether the app has it, whether the app
// is on its way to it (a search running), and how to get it.
export type Need = {
  label: string;
  ok: (app: State) => boolean;
  waiting?: (app: State) => boolean;
  setup: () => Promise<void> | void;
};

export type Step = {
  title: string;
  text: string;
  target?: Target;
  example?: string;
  needs?: Need[];
  show?: {
    label: string;
    note?: string;
    run: (app: State) => Promise<void> | void;
  };
  tryIt?: string;
  done?: (app: State) => boolean;
  // Text quoted in a box (markdown), and a note on where it's from.
  quote?: { text: string; note: string };
  // Only in the desktop app (what it's about isn't in the browser's).
  desktopOnly?: boolean;
};

export type Chapter = { title: string; blurb: string; steps: Step[]; desktopOnly?: boolean };

// The position shown.
function pos(app: State) {
  return app.game?.positions[app.turn];
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const sorted = (rack: string) => [...rack].sort().join("");

// A search's update is of the position shown.
function here(
  u: { line: number; turn: number } | null | undefined,
  app: State,
): boolean {
  return !!u && !!app.game && u.line === app.game.line && u.turn === app.turn;
}

// The rack of the player on turn, known whole and this one.
function rackIs(app: State, rack: string): boolean {
  const p = pos(app);
  return !!p?.rack && !p.drawn && sorted(p.rack) === sorted(rack);
}

// Sets the rack of the player on turn, unless the record has it already.
async function setRack(rack: string) {
  const app = useApp.getState();
  const p = pos(app);
  if (!p || rackIs(app, rack)) return;
  await app.setRack(p.onTurn, rack);
}

// Places a play on the board as you would: the arrow, then each letter,
// slowly enough to watch.
async function placePlay(
  row: number,
  col: number,
  down: boolean,
  letters: string,
) {
  const app = useApp.getState();
  app.cancelPlay();
  app.clickSquare(row, col);
  if (down) app.clickSquare(row, col);
  for (const l of letters) {
    await sleep(350);
    useApp.getState().type(l, false);
  }
}

// Pins the play of word at coords ("." for a tile on the board), as the
// Pin button does.
async function pinPlay(coords: string, word: string) {
  const app = useApp.getState();
  const m = await GameService.MoveAt(app.turn, "play", coords, word, "");
  if (m) useApp.getState().pin(m);
  return m;
}

function played(app: State, move: string): boolean {
  return !!app.game?.turns.some(
    (t) => t.move.replace(/\s+/g, " ").trim() === move,
  );
}

// The plays pinned to the position shown.
const pins = (app: State) => app.pinned[posKey(app)] ?? [];

// What steps need.

// The position the example opened at (its line and turn).
const atExample: Need = {
  label: "The board at the example's position",
  ok: (app) => {
    const at = useGuide.getState().at;
    return !!at && app.game?.line === at.line && app.turn === at.turn;
  },
  setup: async () => {
    const at = useGuide.getState().at;
    const app = useApp.getState();
    if (!at || !app.game) return;
    if (app.game.line !== at.line) await app.switchLine(at.line, at.turn);
    else app.setTurn(at.turn);
  },
};

// The rack on turn set (the example's position first).
function rackSet(rack: string): Need {
  return {
    label: `The rack set to ${rack}`,
    ok: (app) => rackIs(app, rack),
    setup: () => setRack(rack),
  };
}

// cesar's rack not set, as the example opens.
const rackUnknown: Need = {
  label: "cesar's rack not known (the example as it opens)",
  ok: (app) => !!pos(app)?.drawn,
  setup: () => openExample("infer-safe"),
};

// cesar has played IF at 13C, from FGIIIOU.
const playedIF: Need = {
  label: "cesar's 13C IF played, from FGIIIOU",
  ok: (app) => played(app, "13C IF"),
  setup: async () => {
    await atExample.setup();
    await setRack("FGIIIOU");
    await placePlay(12, 2, false, "IF");
    await useApp.getState().commitPlay();
  },
};

const simDone: Need = {
  label: "A finished sim of this position",
  ok: (app) => here(app.sim, app) && !app.sim!.running && !app.sim!.error,
  waiting: (app) => here(app.sim, app) && app.sim!.running,
  setup: () => useApp.getState().startSim(),
};

const readDone: Need = {
  label: "A finished read of the opponent's last play",
  ok: (app) => here(app.infer, app) && !app.infer!.running && !!app.infer!.read,
  waiting: (app) => here(app.infer, app) && app.infer!.running,
  setup: () => useApp.getState().startInfer(),
};

// The right panel in view: no panel open over it (the Inference panel,
// a sim's details, the pre-endgame's explorer, an explanation, the
// game's analysis), for a step that points at a control in it.
const rightPanel: Need = {
  label: "No panel open over the moves",
  ok: (app) => !app.inferOpen && !app.details && !app.exploreOpen && !app.explainOpen && !app.analysisOpen,
  setup: () => {
    useApp.setState({ inferOpen: false, details: null, heat: null, reply: null, exploreOpen: false, explainOpen: false, analysisOpen: false });
  },
};

const inferPanel: Need = {
  label: "The Inference panel open",
  ok: (app) => app.inferOpen,
  setup: () => useApp.getState().openInfer(true),
};

// Josh's 2L P(O)ND, pinned and solved.
const pondSolved: Need = {
  label: "A finished pre-endgame of 2L P(O)ND",
  ok: (app) =>
    here(app.peg, app) &&
    !app.peg!.running &&
    (app.peg!.plays?.length ?? 0) > 0,
  waiting: (app) => here(app.peg, app) && app.peg!.running,
  setup: async () => {
    const m = await pinPlay("2L", "P.ND");
    if (m) await useApp.getState().startPeg({ plays: [m.siu], all: false });
  },
};

const endgameDone: Need = {
  label: "A solved endgame",
  ok: (app) => here(app.endgame, app) && !app.endgame!.running,
  waiting: (app) => here(app.endgame, app) && app.endgame!.running,
  setup: () => useApp.getState().startEndgame(),
};

const analysisPanel: Need = {
  label: "The Game analysis panel open",
  ok: (app) => app.analysisOpen,
  setup: () => useApp.getState().openAnalysis(true),
};

const volunteerPanel: Need = {
  label: "The Volunteer window open",
  ok: (app) => app.volunteerOpen,
  setup: () => useApp.getState().openVolunteer(true),
};

const allChapters: Chapter[] = [
  {
    title: "Annotating a game",
    blurb:
      "Racks, faded tiles and what the record keeps; plays, notes and variations.",
    steps: [
      {
        title: "A game on the board",
        example: "infer-safe",
        target: "scorecard",
        text: `This chapter uses an example: a Collins game up to frentz's **SAFE**, with cesar to play.

The scorecard lists each move, with its notes; click a move to go to it, or use <kbd>←</kbd> <kbd>→</kbd> (<kbd>Home</kbd> and <kbd>End</kbd> for the first and last turn).`,
      },
      {
        title: "Faded tiles are tentative",
        example: "infer-safe",
        needs: [atExample, rackUnknown],
        target: "board",
        text: `Look at cesar's rack under the board: its tiles are **faded**. The record doesn't know them. A game record only keeps the tiles someone typed in, the tiles each move was made from, and what a move left behind.

So that the position can be shown and searched, Macondo fills an unknown rack with tiles **drawn at random** from the unseen pool, and fades them. They are only a stand-in:

- they are **never written to the GCG** or the game record;
- they're redrawn when what's known changes (the opponent's rack is filled the same way);
- a search runs on the rack shown, so a sim of a faded rack sims tiles that may not be yours.`,
      },
      {
        title: "Set the rack",
        example: "infer-safe",
        needs: [atExample],
        done: (app) => rackIs(app, "FGIIIOU"),
        target: "rack",
        text: `To make the rack real, **set** it: type it in the rack box here and press **Set rack**. You can also click the rack on the board, or press <kbd>Space</kbd>, and type it there.

Once set, the tiles are solid: the record has them, the GCG gets them, and searches use them. A rack you know only part of can be set too; the rest stays faded.`,
        tryIt: "Set cesar's rack to FGIIIOU, the rack he had.",
        show: { label: "Show me", run: () => setRack("FGIIIOU") },
      },
      {
        title: "Play a move",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU")],
        target: "play-bar",
        text: `Click a square for an arrow pointing across; click it again to point down. Then type the word: tiles already on the board are skipped, <kbd>Shift</kbd> with a letter plays a blank (or click **Blank**, then pick its letter), <kbd>Backspace</kbd> takes a tile back. You can also click your rack's tiles one at a time.

The card over the moves, in the right panel, shows the play and its score (**Not a play yet** until it is one). <kbd>Enter</kbd> or **Submit** plays it, <kbd>Shift</kbd>+<kbd>Enter</kbd> pins it to the move list instead, <kbd>Esc</kbd> cancels. The keyboard button at the top lists every shortcut (or press <kbd>?</kbd>).

With the rack set, you can only type what it holds (a letter it lacks uses the blank, if there is one). A faded rack doesn't limit you.`,
        tryIt: "Play IF at 13C (click C13, type IF, press Enter).",
        done: (app) => played(app, "13C IF"),
        show: {
          label: "Show me",
          note: "Sets the rack, places IF at 13C; Submit is yours",
          run: async () => {
            await setRack("FGIIIOU");
            await placePlay(12, 2, false, "IF");
          },
        },
      },
      {
        title: "What the record keeps",
        example: "infer-safe",
        needs: [playedIF],
        // In a browser Save keeps the game there; Download writes the GCG.
        target: savesInBrowser ? "download-gcg" : "save-gcg",
        text: `${savesInBrowser ? "Download the game as a GCG (the arrow beside Save)" : "Save the game as a GCG (<kbd>Ctrl</kbd>+<kbd>S</kbd>)"} and the move you just made reads

\`>cesar: FGIIIOU 13C IF +39 207\`

Had you played it without setting the rack, it would read \`>cesar: FI 13C IF +39 207\`: just the tiles played (or what a move before left him, plus those). The faded tiles are never written.

One exception: once the bag is empty, both racks follow from what's been played, and an unset rack is taken from them.`,
      },
      {
        title: "Notes, names and scores",
        example: "infer-safe",
        needs: [playedIF, atExample],
        target: "note",
        text: `Each move can have a **note**: write it in the panel on the right while the board shows the turn the move was made from. <kbd>Ctrl</kbd>+<kbd>Enter</kbd> saves it, and the GCG keeps it. At a turn with no move yet, write it before you make the move: it's saved with the move when you submit it (or pass, exchange or challenge). The scorecard shows a note's icon; hover it to read the note.

Also from the scorecard and the players:

- **Rename** a player: click their name.
- **A score written down wrong**: click the play's score and note what was written. Analyses use what the play is worth.
- **The challenge rule** of a GCG, which doesn't record it, is a guess: click the lexicon's badge at the top to set the rule the game was played under. A new game's rule, or a Woogles game's, is the game's own and can't change.`,
      },
      {
        title: "Variations, and the other moves",
        example: "infer-safe",
        target: "other-moves",
        text: `Go back to a turn that already has a move and play something else, and you start a **variation**: the line you were on stays, with the turns after it. Above the scorecard you choose the line shown, and its **…** menu makes a line the main one or deletes it. Save writes the line shown.

**Pass**, **Exchange…** and **Challenge…** are here too. A challenge lists the play's words, says which are good in the lexicon, and takes the play off (or gives the bonus) by the game's rule.`,
      },
    ],
  },
  {
    title: "Simulating",
    blurb:
      "Simulate, best-arm identification, pinning your own plays, and sims that solve endgames.",
    steps: [
      {
        title: "Simulate",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU")],
        tryIt: "Press Simulate.",
        done: (app) => here(app.sim, app),
        show: { label: "Show me", run: (app) => app.startSim() },
        target: "simulate",
        text: `**Simulate** takes the **100 best plays** by static equity (and the move made at this turn, if the record has one) plays each one out a few moves ahead, many times, each time on a random draw of the tiles you can't see. One such play-out is a **rollout**: the play, then 5 more moves (plies) by default, the two sides taking turns. A play's win % and equity come from where its rollouts end: the spread, the value of the tiles kept, and how many tiles are still unseen.

It needs a rack, and it sims the rack shown, so set yours first. The faded tiles would be simmed as if they were yours.`,
      },
      {
        title: "Reading the results",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), simDone],
        target: "moves",
        text: `Plays are ranked by **win %**. Where two plays both win more than 99.5% of the time (or both less than 0.5%), they're ranked by **equity** (points, the leave and the rest) instead. The **±** after a number is its 99% confidence interval. **Rollouts** is how many times each play was played out, each a few plies deep (not necessarily to the end of the game).

The line above the list says how the sim stands, and why it stopped: *the best play is clear at 99%*, a cap, the time, or you.

Click a play to see it on the board, with its win %; <kbd>Enter</kbd> plays it.`,
      },
      {
        title: "When it stops: best-arm identification",
        target: "search-settings",
        text: `By default a sim stops **once the best play is clear**. That's *best-arm identification* (BAI): rather than giving every play the same rollouts, it gives them to the leader and its closest challengers until the leader is told apart from all the others at the confidence set (99%). Plays that are clearly worse stop early, so the sim spends its time where the decision is. Its pick goes first: it counts final spread a little as well as win %, so a play it couldn't tell apart from the pick may show a slightly higher win %.

In **Simulation settings** (this gear): the confidence (90% to 99.9%), **Leader's rollout cap** (10,000), a **Rollout cap per play** (none), a **Time limit**, or **When I stop it** for a sim that runs until you press Stop. A best-arm sim gives the same result on any number of threads.`,
      },
      {
        title: "Pin your own plays",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU")],
        done: (app) =>
          here(app.sim, app) &&
          pins(app).some((p) =>
            app.sim!.plays.some((x) => x.move.siu === p.move.siu),
          ),
        show: {
          label: "Show me",
          note: "Pins 13C IF and sims again",
          run: async () => {
            await pinPlay("13C", "IF");
            await useApp.getState().startSim();
          },
        },
        target: "pinned",
        text: `A play you want simmed that isn't among the 100, or one to compare fairly with the leader: **pin** it. Place it on the board (or pick it in the list) and press **Pin** on the card over the moves. To pin several, <kbd>${isMac ? "⌘" : "Ctrl"}</kbd>-click them in the list first. It's simmed in every sim of this position, and the pre-endgame always solves it.

A pinned play is **matched to the leader** by default: when the sim ends, it gets as many rollouts as the leading play, on the same draws, so the two are compared on the same luck. (It isn't topped up if you stop the sim.) Untick **Match the leader** to sim it as any other.

Pin before you simulate, or **Simulate** again to include it.`,
        tryIt: "Pin 13C IF (the move cesar made) and Simulate again.",
      },
      {
        title: "What the sim saw",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), simDone],
        target: "details",
        text: `**Details** opens what the sim saw of a play: its rollouts ply by ply (scores, bingos), all the plays side by side, the opponent's likeliest and best-scoring replies, a **heat map** of where they played, the score spread, the lanes the play opens, and the tiles the opponent was dealt. **Submit**, or <kbd>Enter</kbd>, makes the play the details are of.

Most of these come once the sim stops.`,
      },
      {
        title: "Near the end: sims that solve endgames",
        example: "sim-endgames",
        needs: [atExample],
        tryIt: "Press Simulate.",
        done: (app) => here(app.sim, app),
        target: "simulate",
        text: `You hold **CKLNNRS**, 12 points up, with **7 in the bag**: the last turn an exchange is allowed. Whatever you do, the bag empties within a turn or two, and the game is decided in the endgame. Played out by plain rules, an endgame is often valued wrong, and here that's most of the game.

With **Solve endgames from 7 in the bag** (the default, in Simulation settings), a sim of a position with 7 tiles in the bag or fewer **solves the endgames** its rollouts reach, rather than playing them out. That's right about 99 times in 100 against exact solves. And plays that empty the bag, close to the leader, are scored over **every** endgame they can lead to (up to 1,000), and show **exact**.

It's slower, about 17 times from 7; 0 turns it off. With 1 to 6 tiles in the bag, the **Pre-endgame** is there too, and solves them all.`,
        show: { label: "Show me", run: (app) => app.startSim() },
      },
      {
        title: "The other settings",
        target: "settings",
        text: `In **Simulation settings**: **Plays to sim** (100, up to 200), **Plies** (5), and **Match the move played** (the record's move here, matched to the leader).

**Threads**, how many of the computer's cores searches use, are in the app's **Settings** (this gear), for every search: all of them unless you say otherwise.`,
      },
    ],
  },
  {
    title: "Reading tiles: inference",
    blurb:
      "What the opponent kept, read from their last play, and sims dealt from that read.",
    steps: [
      {
        title: "What did they keep?",
        example: "infer-safe",
        needs: [atExample],
        done: (app) => rackIs(app, "FGIIIOU"),
        target: "rack",
        text: `frentz just played **SAFE**. What did he keep? **Infer** reads it from the play: a leave that makes SAFE a good play is likelier than one that makes it a mistake.

First, **set your rack**. A read is of the position as it stands, and setting a rack afterwards makes it out of date (the tiles you can't see change).`,
        tryIt: "Set the rack to FGIIIOU.",
        show: { label: "Show me", run: () => setRack("FGIIIOU") },
      },
      {
        title: "Infer",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU")],
        done: (app) => here(app.infer, app),
        show: { label: "Show me", run: (app) => app.startInfer() },
        target: "infer",
        text: `**Infer** reads what the opponent kept from their last play.

For each leave frentz could have kept, a **mini-sim** of the position before his move plays his ten best plays and SAFE (rollouts 2 plies deep, up to 200 for each). That measures how likely he'd be to play SAFE holding that leave. The engine assumes a strong player picks better plays more often, not that they always find the best one.

That likelihood, times the chance of having drawn the leave at all, gives the read. When there are too many leaves to measure, some are measured, the rest are estimated from how their parts did, and rounds of measurement refine the likeliest.`,
        tryIt: "Press Infer.",
      },
      {
        title: "Reading the read",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), readDone, inferPanel],
        text: `The **Inference** panel shows:

- **Tiles**: the chance he kept at least one of each tile, against a random rack's (the tick).
- **Leaves**: the likeliest leaves, measured or estimated, with a filter for leaves holding a tile.
- **Together**: the chance he kept each pair of tiles.
- **Look up**: any leave's chance, or why it's ruled out.

The **bits** badge says how far the read moved from the tile counts alone. A read of a play that says little (an exchange is read from leave values alone) moves less.`,
      },
      {
        title: "Sim with this read",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), readDone, inferPanel],
        done: (app) =>
          here(app.sim, app) &&
          here(app.infer, app) &&
          app.sim!.id > app.infer!.id,
        target: "sim-read",
        text: `**Sim with this read** sims the position with the opponent's racks **dealt from the read**, rather than at random: the sim plays against what they likely hold.

One read deals one sim; read again to sim again.`,
        tryIt: "Press Sim with this read.",
        show: {
          label: "Show me",
          run: (app) => app.startSim({ lastRead: true }),
        },
      },
      {
        title: "A cheap play: a setup?",
        example: "infer-aceta",
        needs: [atExample, rightPanel],
        done: (app) => here(app.infer, app) && !app.infer!.running && !!app.infer!.read,
        target: "infer",
        text: `A game from the 2019 Nationals. Josh Sokol has just played **AC(E)TA** for only 7 points. A cheap play that opens the board is often a setup: he may have kept a tile that scores big there.

Will Anderson, on turn, has AEFNOOU. Before simming, read what Josh kept.`,
        tryIt: "Press Infer, then wait for the read to finish.",
        show: { label: "Show me", run: (app) => app.startInfer() },
      },
      {
        title: "With and without the read",
        example: "infer-aceta",
        needs: [atExample, readDone, inferPanel],
        done: (app) => here(app.sim, app) && !!app.sim!.baseline && !app.sim!.running,
        target: "sim-compare",
        text: `The read says Josh almost surely kept the **Z**. Does that change Will's best play?

**Compare with no read** sims the same plays twice: first with Josh's tiles drawn at random, then dealt from the read.

Then the table shows each play's **Win %** with the read and without it (**No read**), and the difference, **Δ**:

- green: the read makes the play better;
- red: worse;
- **≈**: no real difference.

Here the best play changes. Without the read it's **FOU**, the play Will made. With it, it's **UN(R)OOF**, which blocks the spot for the Z. The lines above the table say why: after FOU, Josh's reply scores about 18 points more once he holds the Z.`,
        tryIt: "Press Compare with no read in the Inference panel.",
        show: {
          label: "Show me",
          run: (app) => {
            app.openInfer(false);
            app.startSim({ lastRead: true, compare: true });
          },
        },
      },
      {
        title: "A read in every sim",
        target: "search-settings",
        text: `To read every time you sim: **Simulation settings → The opponent → Read their leave**. Each sim then reads first, by its mini-sims or its time, and deals the opponent's racks from that.

**Compare with no read**, under the same heading, makes every sim that reads compare as well.

**Two-turn read** weighs the read by the read of their play before. After a pass, or a phony taken back, the earlier read is held over.

**Inference settings** (the gear in the Inference panel) set a read's budget (1,000 mini-sims, or a time), its refinement rounds, and its **temperature**: how surely it assumes the opponent finds their best play, fitted to the tiles in the bag by default. Each read draws afresh, so two reads of a position differ a little; more mini-sims, less.`,
      },
    ],
  },
  {
    title: "Explaining the best play",
    desktopOnly: true,
    blurb:
      "A language model says why the sim's best play is best, from what the sim saw.",
    steps: [
      {
        title: "Explain",
        example: "sim-qu",
        needs: [atExample],
        target: "explain",
        text: `A sim says *which* play is best; **Explain** asks a language model *why*.

Macondo hands the model what the sim saw, and the facts it has checked against the board:

- each play's win %, equity and leave;
- the opponent's likeliest replies, and where on the board they come;
- your follow-up chances: a play the leave sets up, how often it comes up, for how much;
- what separates the best play from the one it's compared with.

The model writes it up as a player would. It's told to say only what that data supports.

If the position has a finished sim, that's what's explained; otherwise the app sims first. **Show me** runs the sim here: you hold the Q, with 9 in the bag.`,
        show: {
          label: "Show me",
          note: "Runs the sim (no language model is asked)",
          run: (app) => app.startSim(),
        },
      },
      {
        title: "An explanation",
        example: "sim-qu",
        text: `For this position, the sim picks **12K QU(ID)**: 34.1% to win, against 31.0% for **4B QU(A)D**. Asked why, a model answered:`,
        quote: {
          text: quExplanation,
          note: "This explanation was written in advance, by DeepSeek V4 Pro (December 2026), for a sim of this position, and is shown here as it came; asking costs nothing in the guide. Your own sim can differ a little, and a model can explain it differently. For one of your own, set up a provider (next step).",
        },
      },
      {
        title: "Your own explanations",
        target: "search-settings",
        text: `**Explain** sends the position to the provider you choose in **Explanation settings** (in this gear): DeepSeek, Google Gemini, OpenAI, Anthropic, OpenRouter, or a model on this computer with llama.cpp. Paste your API key there; it's kept in Macondo's \`config.yaml\`, on this computer.

Nothing is sent until you confirm. The app says which provider and model it would ask, and what the explanation will cost (usually well under a cent with the default models).

To try it for free, make an account on **OpenRouter** (openrouter.ai) and use one of its free models, like **Nemotron 3 Ultra**, the default there. Or run a model on your own computer with llama.cpp.

After an explanation you can **Explain again**, compare the best play with the move made, the runner-up or your pinned plays, and see exactly **what was sent to the model**.`,
      },
    ],
  },
  {
    title: "The pre-endgame",
    blurb:
      "Every order the bag could be drawn in, an endgame solved for each: sure wins, and how to find them.",
    steps: [
      {
        title: "Solving the bag",
        example: "peg-temp",
        target: "peg",
        text: `Josh holds DEFNNPT, 29 points up, with **4 tiles in the bag**. With 1 to 6 in the bag, **Pre-endgame** solves the end of the game exactly. For each play it tries every way the unseen tiles could be split between the bag and the opponent's rack, in every order they could be drawn. For each, it solves the endgame that follows, against every reply.

That's how many orders of the bag a play is **sure to win**. With 1 or 2 tiles in the bag it's the main button; with more, it's beside Simulate.`,
      },
      {
        title: "Exhaustive, and pessimistic",
        text: `Like the endgame, the pre-endgame is **exhaustive**: every order of the bag, every reply, every endgame. Nothing is sampled or estimated (but past the endgame depth you set).

By default it is also **pessimistic**. It counts **sure wins**: it assumes you play your best at every turn **without knowing the order of the bag**, and that your opponent replies **as if they knew it**.

- A **sure win** is a win against any reply, so it's a win you can count on.
- **Can lose** means the opponent has *a* reply that beats you even if you play your best. They'd have to find it, without knowing the bag, so it doesn't mean you must lose.
- A sure draw counts half.

In the settings, **How the opponent plays** has another way, **practical**: your opponent doesn't know the bag either. At each turn, both of you solve the pre-endgame from what you can see and make the play that wins the most; if several are equally good, each is as likely. It tells you how often a play wins, not how often it's sure to.`,
      },
      {
        title: "Pick the plays to solve",
        tryIt: "Pin 2L P(O)ND and solve it alone (or press Show me).",
        example: "peg-temp",
        needs: [atExample],
        done: (app) => here(app.peg, app),
        target: "peg",
        text: `With 3 or more in the bag, solving every play takes a very long time, so you pick the plays. **Pre-endgame** lists the move made here, the plays you've pinned, and the best plays by sim or equity.

To solve a play that isn't listed, **pin** it: place it on the board and press **Pin**.

Josh is wondering whether **P(O)ND** at 2L can lose. **Show me** pins it and solves it alone.`,
        show: {
          label: "Show me",
          note: "Pins 2L P(O)ND and solves it",
          run: async () => {
            const m = await pinPlay("2L", "P.ND");
            if (m)
              await useApp.getState().startPeg({ plays: [m.siu], all: false });
          },
        },
      },
      {
        title: "Its settings",
        target: "search-settings",
        text: `In **Pre-endgame settings**:

- **How the opponent plays** (pessimistic): as if they knew the bag, or from what they can see (practical).
- **Endgame depth** (3): how deep each endgame is solved; past it, the game is played out greedily.
- **Plays that leave tiles in the bag** (1): when solving every play, those leaving at most this many in the bag.
- **Later turns with tiles in the bag** (1): after a play that leaves tiles, how many more of your turns with tiles still in the bag are solved as pre-endgames of their own.
- **Iterative deepening** (on): solves at 1 ply, then 2, up to the depth. Each pass ranks the plays for the next, and a solve stopped early answers with the last pass it finished.
- **Stop plays that can't be best** (on): much faster with several plays. Those it stops show *cut off*.
- **Spread tiebreak**, **Stop a play at the first order it can lose**, the opponent's known tiles, and a time limit.`,
      },
      {
        title: "Why a play can lose: Explore",
        example: "peg-temp",
        needs: [atExample, pondSolved],
        target: "explore",
        text: `**Explore** opens a pre-endgame's results in a bigger panel: each play's orders of the bag, grouped by what you draw or what stays in the bag. The tiles the play draws are boxed.

Click an order to see how it plays out: your play and draw, **the reply that beats you** (the first found), your later turn if the bag isn't empty yet, and the endgame, down to the final score.`,
      },
      {
        title: "One order of the bag at a time",
        tryIt:
          "Pin 13M P(AH), and solve only the order GRL (or press Show me).",
        example: "peg-paha",
        needs: [atExample],
        done: (app) => app.eventuality?.draw === "GRL",
        target: "peg",
        text: `Matthew holds ?ANNOPY with **3 in the bag**, and played **P(AH)** at 13M. Solving it over every order of the bag takes hours. Most of that is Jim's replies that leave a tile in the bag, each followed by a pre-endgame of Matthew's own.

To see one order, pin the play and fill in **Only this order of the bag** in the picker. Solving **GRL** (G drawn first, then R, then L) takes seconds:

- Jim replies, and draws the R.
- In his own 1-in-the-bag pre-endgame, Matthew's best play wins with every tile but one, and that one is the L left in the bag.
- So for GRL, P(AH) **can lose**.`,
        show: {
          label: "Show me",
          note: "Pins 13M P(AH) and solves the bag GRL alone",
          run: async () => {
            const m = await pinPlay("13M", "P..");
            if (m)
              await useApp
                .getState()
                .startPeg({ plays: [m.siu], all: false, eventuality: "GRL" });
          },
        },
      },
    ],
  },
  {
    title: "The endgame",
    blurb:
      "With the bag empty: an exhaustive solve, proven to the end of the game.",
    steps: [
      {
        title: "Solve endgame",
        example: "endgame-kawas",
        needs: [atExample],
        done: (app) => here(app.endgame, app),
        target: "endgame",
        text: `The bag is empty, so both racks are known: Jim holds AEEINRS, Matthew ?AGNNO and leads by 17. **Solve endgame** solves it.`,
        tryIt: "Press Solve endgame.",
        show: { label: "Show me", run: (app) => app.startEndgame() },
      },
      {
        title: "Exhaustive, and proven",
        example: "endgame-kawas",
        needs: [atExample, endgameDone],
        target: "moves",
        text: `The endgame solver tries **every move** for both sides, each side playing its best against the other's best. When every line it weighed reaches the end of the game, the answer is **exact**: *Solved: exact*. No deeper solve can change it, and it is the best result there is.

Here it's a tie. Jim plays **(KAW)AS** for 35, Matthew goes out with **GOaNNA**, and the 10 points left on Jim's rack even the score.

The line shown is the best play for each side to the end.`,
      },
      {
        title: "Keep iterative deepening on",
        target: "search-settings",
        text: `**Iterative deepening** (on by default) solves 1 move ahead, then 2, then 3. That sounds slower but is much faster:

- each depth **orders the moves for the next**, so the deeper solves cut off far more;
- it **stops as soon as the answer is exact**, usually long before the 25 plies allowed;
- stopped early, it answers with the last depth it finished.

Turned off, it goes straight to 25 plies, which can take far longer.`,
      },
      {
        title: "Past the depth",
        text: `With fewer plies than the game needs, lines that don't reach the end are **estimated**: each side plays its best-scoring move until the game ends, and going out counts the points on the other rack. The result then says *not proven*, and the line fades past the search's depth.

An estimate can be wrong. Solved 4 plies deep, this very endgame was once valued a 1-point win for Matthew; solved to the end, it's a tie. Leave the plies at 25 and the solver goes as deep as it needs.

In **Endgame settings**: **Only look for a win** (faster, not the spread), **Best first moves** (more than one, each solved on its own), and **Solve the move played here**, to see what the move made cost.`,
      },
    ],
  },
  {
    title: "Analyzing a game",
    blurb:
      "Every move compared with the engine's best: mistakes, chances, and the library.",
    steps: [
      {
        title: "Analyze game",
        example: "analyze-frentz",
        tryIt: "Open the game's analysis.",
        done: (app) => app.analysisOpen,
        target: "analyze",
        text: `**Analyze game** compares every move with the best the engine finds:

- a sim while there are more than 7 tiles in the bag, and a longer one down to 2;
- the pre-endgame with 1;
- the endgame with none.

A game takes a few minutes, and nothing else can be searched meanwhile.

Choose **Whose moves** (both players', or one's), and how soon its sims **solve endgames** (from 7 in the bag), then **Analyze**. The board follows the turn being analyzed, unless you turn that off.

The analysis settings (the gear) can have each sim **read the opponent's leave** from their last play first and deal their racks from the read, as **Read their leave** does for a sim of your own; the analysis then takes longer. The report says of each turn whether its sim read.`,
        show: { label: "Show me", run: (app) => app.openAnalysis(true) },
      },
      {
        title: "The report",
        needs: [analysisPanel],
        text: `For each player:

- the **mistake index** (0.2 for each small mistake, 0.5 for a medium one, 1 for a large one: lower is better), and the rating it suggests;
- how often they found the best move, and how much they lost on average;
- how often a bingo was the best play, and how many of those they missed: made a worse play that wasn't a bingo. (A bingo played when something else was best isn't counted.)

A graph shows the chances to win after each move, its dots colored by mistake; click one to go to the turn. In the table of turns, a row opens the best plays at that turn, each with its leave, score, chances and equity, and what was played. Point at a play to see it on the board; click it to keep it there, to submit (as a variation) or pin.`,
      },
      {
        title: "The library",
        target: "library",
        text: `A game loaded from Woogles, cross-tables, a web address or a GCG file, unedited, keeps its analysis, and shows it whenever it's loaded again${isWeb ? " (in this browser: clearing the site's data clears them)" : ""}. (The guide's examples don't: analyzing one here leaves your library as it was.) The **Library** lists them all: search by player or file, open a game with its analysis, and see each player's mistake index across their games.

**Batches** analyze many games at once: GCG files${isWeb ? "" : ", folders,"} or Woogles and cross-tables games, one per line, for both players or one.

The **Report** shows many games' turns on one page, one game after another, with each player's totals over them (best moves, mistakes by size, average mistake index, bingos missed when one was best). It reports on the games the library's filters find: a batch, a player, a search. Show only one player's turns, or only the mistakes; click a turn to open its game there.`,
      },
    ],
  },
  {
    title: "Volunteering",
    desktopOnly: true,
    blurb:
      "Lend your computer to Woogles: it analyzes players' games for them.",
    steps: [
      {
        title: "What volunteering is",
        tryIt: "Open the Volunteer window.",
        done: (app) => app.volunteerOpen,
        target: "volunteer",
        text: `**Volunteer** lends your computer to Woogles. It analyzes players' games for them, one after another, and sends each analysis back to Woogles, where the players see it.

The analyses are kept on Woogles. The app keeps only a history of which games you analyzed and how long each took.`,
        show: { label: "Show me", run: (app) => app.openVolunteer(true) },
      },
      {
        title: "Setting up",
        needs: [volunteerPanel],
        target: "volunteer",
        text: `Once:

1. Paste your **Woogles API key** (on Woogles, under Settings, API) and save it.
2. Choose the **threads**: fewer leave the computer freer, and each game takes longer.
3. **Test this computer's speed**: a five-second sim on those threads. It needs about 75,000 moves a second.

Then **Start volunteering**.`,
      },
      {
        title: "While it volunteers",
        text: `The app shows the game being analyzed, turn by turn, and how many games you've done. Nothing else can be done in it until you stop.

**Stop volunteering** offers:

- **After this game**: it's analyzed and sent first;
- **Now**: the game goes back to Woogles for another volunteer.

Thank you!`,
      },
    ],
  },
];

// The chapters and steps of this app: in the browser, those about what it
// has (no explanations, volunteering or library there).
export const chapters: Chapter[] = isWeb
  ? allChapters.filter((c) => !c.desktopOnly).map((c) => ({ ...c, steps: c.steps.filter((s) => !s.desktopOnly) }))
  : allChapters;
