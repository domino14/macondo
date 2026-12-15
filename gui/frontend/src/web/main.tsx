// The analysis board's entry (web.html): boot the engine and the app's Go
// side, then the app's own entry.
import { boot, initialTurn } from "./boot";

const step = document.getElementById("boot-step")!;
boot((what) => (step.textContent = what + "…"))
  .then(async () => {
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
