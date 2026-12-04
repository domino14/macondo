import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import { Look, NewGameOptions, Settings, SimSettings } from "../bindings/github.com/domino14/macondo/gui/models";

// The app's settings are kept in gui.yaml, beside Macondo's config.yaml
// (GameService.Settings). The app's earlier ones, in the web view's own
// storage, move there on the first run that has none.

const oldKeys = { look: "macondo.board.look", newGame: "macondo.newgame", sim: "macondo.sim.settings" };

function oldSetting<T>(key: string): T | null {
  try {
    const v = localStorage.getItem(key);
    return v ? (JSON.parse(v) as T) : null;
  } catch {
    return null;
  }
}

// loadSettings reads the settings: the file's, or the web view's moved to
// the file.
export async function loadSettings(): Promise<Settings> {
  const s = await GameService.Settings();
  if (!s || s.saved) return s ?? new Settings();
  const look = oldSetting<Look>(oldKeys.look);
  const newGame = oldSetting<NewGameOptions>(oldKeys.newGame);
  const sim = oldSetting<SimSettings>(oldKeys.sim);
  if (!look && !newGame && !sim) return s;
  const moved = new Settings({
    look: look ? new Look(look) : null,
    newGame: newGame ? new NewGameOptions(newGame) : null,
    sim: sim ? new SimSettings(sim) : null,
  });
  try {
    await GameService.SaveSettings(moved);
    for (const k of Object.values(oldKeys)) localStorage.removeItem(k);
  } catch {
    // Kept where they were, to move next time.
  }
  return moved;
}

// saveSettings writes the settings to the file.
export function saveSettings(s: Settings): Promise<void> {
  return GameService.SaveSettings(s);
}
