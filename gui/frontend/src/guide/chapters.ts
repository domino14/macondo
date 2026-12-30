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
      "Racks, plays, notes and variations.",
    steps: [
      {
        title: "A game on the board",
        example: "infer-safe",
        target: "scorecard",
        text: `This example is a Collins game up to frentz's **SAFE**. cesar is to play.

Click a move in the scorecard to go to it, or use <kbd>←</kbd> <kbd>→</kbd> (<kbd>Home</kbd> and <kbd>End</kbd> for the first and last turn). Notes on moves show there too.`,
      },
      {
        title: "Faded tiles are tentative",
        example: "infer-safe",
        needs: [atExample, rackUnknown],
        target: "board",
        text: `cesar's rack, under the board, is **faded**: the record doesn't have it. A record has only the tiles someone typed in, and those a move used or left behind.

Macondo fills an unknown rack, yours or the opponent's, with **random** unseen tiles. Faded tiles:

- are **never saved** to the GCG or the game record;
- are redrawn when what's known changes;
- are what a search uses, so set your rack before you sim.`,
      },
      {
        title: "Set the rack",
        example: "infer-safe",
        needs: [atExample],
        done: (app) => rackIs(app, "FGIIIOU"),
        target: "rack",
        text: `Type the rack in the box here and press **Set rack**. Or click the rack on the board (or press <kbd>Space</kbd>) and type it there.

Set tiles are solid. They're saved in the GCG, and searches use them. You can set part of a rack; the rest stays faded.`,
        tryIt: "Set cesar's rack to FGIIIOU, the rack he had.",
        show: { label: "Show me", run: () => setRack("FGIIIOU") },
      },
      {
        title: "Play a move",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU")],
        target: "play-bar",
        text: `Click a square for an arrow across; click again for down. Then type the word, skipping tiles already on the board, or click tiles on your rack. You can also drag tiles, to the board or along the rack.

- <kbd>Shift</kbd> with a letter plays a blank (or click **Blank**, then its letter).
- <kbd>Backspace</kbd> takes a tile back; <kbd>Esc</kbd> cancels.
- <kbd>Enter</kbd> or **Submit** plays it.
- <kbd>Shift</kbd>+<kbd>Enter</kbd> pins it to the move list instead.

The score shows on the board, beside the word, once the tiles make a play. Once the rack is set, you can only type letters it holds; a letter it lacks uses the blank. On a faded rack, a letter is an ordinary tile unless you ask for a blank or none of that letter is left.

<kbd>?</kbd>, or the keyboard button at the top, lists every shortcut.`,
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
        text: `${savesInBrowser ? "Download the game as a GCG (the arrow beside Save)" : "Save the game as a GCG (<kbd>Ctrl</kbd>+<kbd>S</kbd>)"} and your move reads

\`>cesar: FGIIIOU 13C IF +39 207\`

Without the rack set, it would read \`>cesar: FI 13C IF +39 207\`: only the tiles played, plus any an earlier move left.

Once the bag is empty, both racks can be worked out, so an unset rack is saved too.`,
      },
      {
        title: "Notes, names and scores",
        example: "infer-safe",
        needs: [playedIF, atExample],
        target: "note",
        text: `To write a **note** on a move, go to the turn it was made from and type in the panel on the right. <kbd>Ctrl</kbd>+<kbd>Enter</kbd> saves it, and it goes in the GCG. If there's no move yet, the note is saved with the move you make. Hover the note icon in the scorecard to read it.

- **Rename a player**: click their name.
- **Score written down wrong**: click the play's score and enter what was written. Analyses use the correct score.
- **Challenge rule**: a GCG doesn't record it, so Macondo guesses. Click the lexicon's badge at the top to change it. It's fixed for new games and Woogles games.`,
      },
      {
        title: "Variations, and the other moves",
        example: "infer-safe",
        target: "other-moves",
        text: `Play a different move at an earlier turn and you start a **variation**. The original line stays. Choose which line to show above the scorecard; its **…** menu makes a line the main one or deletes it. Save writes the line shown.

**Pass**, **Exchange…** and **Challenge…** are here too. **Challenge…** lists the play's words, says which are good, and takes the play off or gives the bonus, by the game's rule.`,
      },
    ],
  },
  {
    title: "Simulating",
    blurb:
      "Running a sim, reading it, and pinning your own plays.",
    steps: [
      {
        title: "Simulate",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU")],
        tryIt: "Press Simulate.",
        done: (app) => here(app.sim, app),
        show: { label: "Show me", run: (app) => app.startSim() },
        target: "simulate",
        text: `**Simulate** plays out the **100 best plays** by static equity, plus the move made at this turn if there is one.

Each play-out is a **rollout**: the play, then 5 more moves (plies) by default, with random draws for the tiles you can't see. Win % and equity come from where the rollouts end: the spread, the tiles kept, and how many tiles are unseen.

Set your rack first. Otherwise it sims the faded tiles.`,
      },
      {
        title: "Reading the results",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), simDone],
        target: "moves",
        text: `Plays are ranked by **win %**. If two plays both win more than 99.5% or less than 0.5%, **equity** (points plus the value of the leave) decides.

- **±** is the 99% confidence interval.
- **Rollouts** is how many times the play was played out.

The line above the list says why the sim stopped: *the best play is clear at 99%*, a cap, the time, or you.

Click a play to see it on the board; <kbd>Enter</kbd> plays it.`,
      },
      {
        title: "When it stops: best-arm identification",
        target: "search-settings",
        text: `A sim stops **once the best play is clear**, at 99% confidence by default. It gives most of its rollouts to the leader and the plays closest to it, and few to plays that are clearly worse. This is *best-arm identification* (BAI). The result is the same on any number of threads.

The top play counts spread a little as well as win %, so a play too close to call may show a slightly higher win %.

In **Simulation settings** (this gear):

- the confidence, 90% to 99.9%;
- **Leader's rollout cap** (10,000) and **Rollout cap per play** (none);
- **Time limit**;
- **When I stop it**, to run until you press Stop.`,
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
        text: `**Pin** a play to include it in every sim of this position, even if it isn't in the top 100. The pre-endgame always solves it too.

Place it on the board, or pick it in the list, and press **Pin** on the card over the moves. <kbd>${isMac ? "⌘" : "Ctrl"}</kbd>-click plays in the list to pin several. Then **Simulate** again.

When the sim ends, a pinned play is **matched to the leader**: it gets as many rollouts, on the same draws, for a fair comparison. This doesn't happen if you stop the sim. Untick **Match the leader** to turn it off.`,
        tryIt: "Pin 13C IF (the move cesar made) and Simulate again.",
      },
      {
        title: "What the sim saw",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), simDone],
        target: "details",
        text: `**Details** shows, for each play:

- scores and bingos, ply by ply, and all the plays side by side (or only those close to the best win %);
- the opponent's likeliest and best-scoring replies, and a **heat map** of where they played;
- the score spread, and the lanes the play opens;
- the tiles the opponent was dealt.

Most of it appears once the sim stops. **Submit** or <kbd>Enter</kbd> makes the play shown.`,
      },
      {
        title: "Near the end: sims that solve endgames",
        example: "sim-endgames",
        needs: [atExample],
        tryIt: "Press Simulate.",
        done: (app) => here(app.sim, app),
        target: "simulate",
        text: `You hold **CKLNNRS**, 12 points up, with **7 in the bag**: the last turn you can exchange. The bag will be empty in a turn or two, so the endgame decides this one.

With 7 or fewer in the bag, a sim **solves the endgames** its rollouts reach instead of playing them out by simple rules, which often gets them wrong. This agrees with exact solves about 99 times in 100. Close plays that empty the bag are scored over **every** endgame they can lead to (up to 1,000), and show **exact**.

From 7 in the bag it's about 17 times slower. **Solve endgames from** in Simulation settings changes the 7; 0 turns it off. With 1 to 6 in the bag, you can also use **Pre-endgame**, which solves every one.`,
        show: { label: "Show me", run: (app) => app.startSim() },
      },
      {
        title: "The other settings",
        target: "settings",
        text: `**Simulation settings** also has **Plays to sim** (100, up to 200), **Plies** (5), and **Match the move played**, which matches the move made here to the leader.

**Threads** are in the app's **Settings** (this gear), for every search. The default is every core.`,
      },
    ],
  },
  {
    title: "Reading tiles: inference",
    blurb:
      "What the opponent's last play says about their rack.",
    steps: [
      {
        title: "What did they keep?",
        example: "infer-safe",
        needs: [atExample],
        done: (app) => rackIs(app, "FGIIIOU"),
        target: "rack",
        text: `frentz just played **SAFE**. **Infer** works out what they likely kept: a leave that makes SAFE a good play is likelier than one that makes it a mistake.

**Set your rack** first. If you change it later, the read is out of date.`,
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
        text: `For each leave frentz could have kept, Infer runs a **mini-sim** from before SAFE: their ten best plays and SAFE, 2 plies deep, up to 200 rollouts each. That says how likely they'd be to play SAFE with that leave. It assumes a strong player, not a perfect one.

It multiplies that by the chance of drawing the leave. If there are too many leaves to measure, it estimates the rest from similar ones, then measures more of the likeliest.`,
        tryIt: "Press Infer.",
      },
      {
        title: "Reading the read",
        example: "infer-safe",
        needs: [atExample, rackSet("FGIIIOU"), readDone, inferPanel],
        text: `- **Tiles**: the chance they kept at least one of each tile. The tick is the chance for a random rack.
- **Leaves**: the likeliest leaves, measured or estimated. You can filter by tile.
- **Together**: the chance they kept each pair of tiles.
- **Look up**: any leave's chance, or why it's ruled out.

**Bits** is how much the read learned beyond the tile counts. Some plays say little: an exchange is read from leave values alone.`,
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
        text: `**Sim with this read** deals the opponent's racks **from the read** instead of at random.

A read is good for one sim. Infer again to sim again.`,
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
        text: `From the 2019 Nationals. Josh Sokol just played **AC(E)TA** for only 7 points. A cheap play that opens the board is often a setup for a big tile.

Will Anderson is on turn with AEFNOOU. Read what Josh kept before you sim.`,
        tryIt: "Press Infer, then wait for the read to finish.",
        show: { label: "Show me", run: (app) => app.startInfer() },
      },
      {
        title: "With and without the read",
        example: "infer-aceta",
        needs: [atExample, readDone, inferPanel],
        done: (app) => here(app.sim, app) && !!app.sim!.baseline && !app.sim!.running,
        target: "sim-compare",
        text: `The read says Josh almost surely kept the **Z**. **Compare with no read** sims the same plays twice, with Josh's tiles at random and then from the read.

The table shows **Win %** with the read, without it (**No read**), and the difference, **Δ**: green if the read makes the play better, red if worse, **≈** if there's no real difference.

Here the best play changes. Without the read it's **FOU**, the play Will made. With it, it's **UN(R)OOF**, which blocks the spot for the Z. The lines above the table say why: after FOU, Josh's reply scores about 18 points more when he holds the Z.`,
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
        text: `To read before every sim, turn on **Simulation settings → The opponent → Read their leave**. Under the same heading:

- **Use the inference settings** reads as **Infer** does, with the settings below, so you needn't run it first.
- **Compare with no read** compares every time.
- **Two-turn read** also uses the read of their play before. After a pass, or a phony taken back, that earlier read is used.

**Inference settings** (the gear in the Inference panel) has the budget (1,000 mini-sims, or a time), the refinement rounds, and the **temperature**: how surely it assumes they find their best play. By default that depends on the tiles in the bag.

Two reads of a position differ a little. More mini-sims make them closer.`,
      },
    ],
  },
  {
    title: "Explaining the best play",
    desktopOnly: true,
    blurb:
      "Ask a language model why a play is best.",
    steps: [
      {
        title: "Explain",
        example: "sim-qu",
        needs: [atExample],
        target: "explain",
        text: `**Explain** asks a language model why the sim's best play is best. It's given what the sim found, checked against the board:

- each play's win %, equity and leave;
- the opponent's likeliest replies, and where they play;
- your follow-ups: what the leave sets up, how often, and for how much;
- what separates the best play from the one it's compared with.

It's told to say only what that data supports.

Explain uses this position's sim, or runs one first. You hold the Q, with 9 in the bag: **Show me** runs the sim.`,
        show: {
          label: "Show me",
          note: "Runs the sim (no language model is asked)",
          run: (app) => app.startSim(),
        },
      },
      {
        title: "An explanation",
        example: "sim-qu",
        text: `The sim picks **12K QU(ID)**, with 34.1% to win against 31.0% for **4B QU(A)D**. A model explained it:`,
        quote: {
          text: quExplanation,
          note: "Written in advance by DeepSeek V4 Pro (December 2026), unedited. Yours will differ. To get your own, set up a provider (next step).",
        },
      },
      {
        title: "Your own explanations",
        target: "search-settings",
        text: `Choose a provider in **Explanation settings** (in this gear): DeepSeek, Google Gemini, OpenAI, Anthropic, OpenRouter, or a model on this computer with llama.cpp. Paste your API key there. It's kept on this computer, in Macondo's \`config.yaml\`.

Before anything is sent, the app shows the provider, the model and the cost (usually well under a cent with the default models), and asks you to confirm.

To try it for free, make an account on **OpenRouter** (openrouter.ai) and use a free model, like **Nemotron 3 Ultra**, the default there. Or use llama.cpp.

Afterward you can **Explain again**, compare the best play with the move made, the runner-up or your pinned plays, and see **what was sent to the model**.`,
      },
    ],
  },
  {
    title: "The pre-endgame",
    blurb:
      "Solving positions with 1 to 6 tiles in the bag.",
    steps: [
      {
        title: "Solving the bag",
        example: "peg-temp",
        target: "peg",
        text: `Josh holds DEFNNPT, 29 points up, with **4 tiles in the bag**. With 1 to 6 in the bag, **Pre-endgame** tries each play against every way the unseen tiles could be split between the bag and the opponent's rack, and every order they could be drawn. It solves the endgame each time.

The result is how many orders of the bag the play is **sure to win**.

With 1 or 2 in the bag it's the main button; with more, it's beside Simulate.`,
      },
      {
        title: "Exhaustive, and pessimistic",
        text: `Nothing is sampled: the pre-endgame solves every order of the bag and every reply. It only estimates past the endgame depth you set.

By default it's **pessimistic**. You play your best **without knowing the order of the bag**; your opponent replies **as if they knew it**.

- **Sure win**: you win whatever they reply.
- **Can lose**: some reply beats you. They'd have to find it without knowing the bag, so you may still win.
- A sure draw counts half.

The other choice, under **How the opponent plays** in the settings, is **practical**: your opponent doesn't know the bag either. At each turn, both of you make the play that wins most often from what you can see, choosing evenly between equal plays. It tells you how often a play wins, not how often it's sure to.`,
      },
      {
        title: "Pick the plays to solve",
        tryIt: "Pin 2L P(O)ND and solve it alone (or press Show me).",
        example: "peg-temp",
        needs: [atExample],
        done: (app) => here(app.peg, app),
        target: "peg",
        text: `With 3 or more in the bag, solving every play takes very long, so you pick which. **Pre-endgame** lists the move made here, your pinned plays, and the best plays by sim or equity. To add another, place it on the board and **pin** it.

Can **P(O)ND** at 2L lose? **Show me** pins it and solves it alone.`,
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
- **Endgame depth** (3): past it, the game is played out greedily.
- **Plays that leave tiles in the bag** (1): when solving every play, the most tiles one can leave.
- **Later turns with tiles in the bag** (1): how many more of your turns are solved as pre-endgames of their own.
- **Iterative deepening** (on): solves at 1 ply, then 2, up to the depth. Each pass ranks the plays for the next, and if you stop early you get the last one finished.
- **Stop plays that can't be best** (on): much faster with several plays. Those stopped show *cut off*.
- **Spread tiebreak**, **Stop a play at the first order it can lose**, the opponent's known tiles, and a time limit.`,
      },
      {
        title: "Why a play can lose: Explore",
        example: "peg-temp",
        needs: [atExample, pondSolved],
        target: "explore",
        text: `**Explore** lists each play's orders of the bag, grouped by what you draw or what stays in the bag. The tiles the play draws are boxed.

Click an order to see it played out: your play and draw, **the reply that beats you** (the first found), your later turn if the bag isn't empty, and the endgame with the final score.`,
      },
      {
        title: "One order of the bag at a time",
        tryIt:
          "Pin 13M P(AH), and solve only the order GRL (or press Show me).",
        example: "peg-paha",
        needs: [atExample],
        done: (app) => app.eventuality?.draw === "GRL",
        target: "peg",
        text: `Matthew holds ?ANNOPY with **3 in the bag**, and played **P(AH)** at 13M. Solving every order takes hours, mostly for Jim's replies that leave a tile in the bag: each leads to another pre-endgame for Matthew.

To solve one order, pin the play and fill in **Only this order of the bag**. **GRL** (G drawn first, then R, then L) takes seconds:

- Jim replies, and draws the R.
- With 1 in the bag, Matthew's best play wins unless that tile is the L. It is.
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
      "Solving positions with the bag empty.",
    steps: [
      {
        title: "Solve endgame",
        example: "endgame-kawas",
        needs: [atExample],
        done: (app) => here(app.endgame, app),
        target: "endgame",
        text: `The bag is empty, so both racks are known. Jim holds AEEINRS. Matthew holds ?AGNNO and leads by 17.`,
        tryIt: "Press Solve endgame.",
        show: { label: "Show me", run: (app) => app.startEndgame() },
      },
      {
        title: "Exhaustive, and proven",
        example: "endgame-kawas",
        needs: [atExample, endgameDone],
        target: "moves",
        text: `The solver tries **every move** for both sides. When every line reaches the end of the game, it says *Solved: exact*, and a deeper solve can't change the answer.

Here it's a tie. Jim plays **(KAW)AS** for 35, Matthew goes out with **GOaNNA**, and the 10 points left on Jim's rack even the score.

The line shown is the best play for each side to the end.`,
      },
      {
        title: "Keep iterative deepening on",
        target: "search-settings",
        text: `**Iterative deepening** (on by default) solves 1 move ahead, then 2, then 3. It's much faster than going straight to 25 plies:

- each depth **orders the moves for the next**, so the deeper solves skip far more;
- it **stops once the answer is exact**, usually long before 25;
- if you stop it early, you get the last depth it finished.`,
      },
      {
        title: "Past the depth",
        text: `If the plies run out before the game does, the rest is **estimated**: each side plays its best-scoring move to the end. The result says *not proven*, and those moves are faded.

Estimates can be wrong. At 4 plies, this endgame once came out as a 1-point win for Matthew; it's a tie. Leave the plies at 25 and the solver goes as deep as it needs.

**Endgame settings** also has **Only look for a win** (faster, but no spread), **Best first moves** (solve more than one), and **Solve the move played here**, to see what it cost.`,
      },
    ],
  },
  {
    title: "Analyzing a game",
    blurb:
      "Mistakes and win chances for every move, and the library.",
    steps: [
      {
        title: "Analyze game",
        example: "analyze-frentz",
        tryIt: "Open the game's analysis.",
        done: (app) => app.analysisOpen,
        target: "analyze",
        text: `**Analyze game** compares every move with the engine's best:

- sims with more than 7 tiles in the bag, and longer sims from 7 down to 2;
- the pre-endgame with 1;
- the endgame with none.

It takes a few minutes, and you can't run other searches meanwhile. The board follows the analysis, unless you turn that off.

Choose **Whose moves** and when sims **solve endgames** (from 7 in the bag), then **Analyze**. In the analysis settings (the gear), sims can also **read the opponent's leave** first, which takes longer. The report says which turns had a read.`,
        show: { label: "Show me", run: (app) => app.openAnalysis(true) },
      },
      {
        title: "The report",
        needs: [analysisPanel],
        text: `For each player:

- the **mistake index** (0.2 for a small mistake, 0.5 medium, 1 large; lower is better), and the rating it suggests;
- how often they found the best move, and their average loss;
- how often a bingo was best, and how many they missed by making a worse play that wasn't a bingo.

The graph shows the chances to win after each move, with dots colored by mistake. Click one to go to the turn.

Click a row in the table for the best plays at that turn and what was played. Point at a play to see it on the board; click it to keep it there, submit it as a variation, or pin it.`,
      },
      {
        title: "The library",
        target: "library",
        text: `The **Library** keeps the analysis of any game loaded from Woogles, cross-tables, a web address or a GCG file and not edited, and shows it when you load the game again${isWeb ? " (in this browser: clearing the site's data clears them)" : ""}. The guide's examples aren't kept. Search by player or file, and see each player's mistake index across their games.

**Batches** analyze many games at once: GCG files${isWeb ? "" : ", folders,"} or Woogles and cross-tables games, one per line, for both players or one.

The **Report** puts many games on one page, with each player's totals: best moves, mistakes by size, average mistake index, and bingos missed. Filter the library first to choose the games. You can show one player's turns, or only mistakes; click a turn to open its game there.`,
      },
    ],
  },
  {
    title: "Volunteering",
    desktopOnly: true,
    blurb:
      "Analyze Woogles players' games on your computer.",
    steps: [
      {
        title: "What volunteering is",
        tryIt: "Open the Volunteer window.",
        done: (app) => app.volunteerOpen,
        target: "volunteer",
        text: `**Volunteer** has your computer analyze Woogles players' games, one after another. The analyses go to Woogles, where the players see them.

The app keeps only which games you analyzed and how long each took.`,
        show: { label: "Show me", run: (app) => app.openVolunteer(true) },
      },
      {
        title: "Setting up",
        needs: [volunteerPanel],
        target: "volunteer",
        text: `1. Paste your **Woogles API key** (on Woogles, under Settings, API) and save it.
2. Choose the **threads**. Fewer leave the computer freer, but games take longer.
3. **Test this computer's speed**, a five-second sim. It needs about 75,000 moves a second.

Then **Start volunteering**.`,
      },
      {
        title: "While it volunteers",
        text: `The app shows the game being analyzed and how many you've done. You can't do anything else in it until you stop.

**Stop volunteering** offers:

- **After this game**: finish it and send it first;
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
