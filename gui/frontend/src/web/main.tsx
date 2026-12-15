// The analysis board's entry (web.html): boot the engine and the app's Go
// side, then the app's own entry.
import { boot, hasInitialGame, initialTurn } from "./boot";

const step = document.getElementById("boot-step")!;
boot((what) => (step.textContent = what + "…"))
  .then(async () => {
    // The game left open at the last visit comes back, unless the address
    // names one, before the app shows (its lexicon may take a while); what
    // is open from now on is kept.
    const { restoreBoard, keepBoard, warnBeforeLeaving } = await import("./board");
    if (!hasInitialGame()) {
      step.textContent = "Reopening the last game…";
      await restoreBoard();
    }
    keepBoard();
    warnBeforeLeaving();
    document.getElementById("boot")!.remove();
    // turn=: the app shows that turn of the game it opens with, once it
    // is in (App).
    const { useApp } = await import("../store");
    useApp.setState({ initialTurn: initialTurn() });
    await import("../main");
  })
  .catch((e) => {
    console.error(e);
    step.className = "err";
    step.textContent = e instanceof Error ? e.message : String(e);
  });
