// The analysis board's entry (web.html): boot the engine and the app's Go
// side, then the app's own entry.
import { boot, initialTurn } from "./boot";

const step = document.getElementById("boot-step")!;
boot((what) => (step.textContent = what + "…"))
  .then(async () => {
    document.getElementById("boot")!.remove();
    await import("../main");
    // turn=: once the game is in, show that turn.
    const turn = initialTurn();
    if (turn !== null) {
      const { useApp } = await import("../store");
      const unsub = useApp.subscribe((s) => {
        if (!s.game) return;
        unsub();
        s.setTurn(Math.min(turn, s.game.turns.length));
      });
    }
  })
  .catch((e) => {
    console.error(e);
    step.className = "err";
    step.textContent = e instanceof Error ? e.message : String(e);
  });
