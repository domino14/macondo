import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import type { Settings } from "../bindings/github.com/domino14/macondo/gui/models";

// The app's settings are kept in gui.yaml, beside Macondo's config.yaml
// (GameService.Settings): the file's over the defaults, which the app
// reads from Go (GameService.DefaultSettings) rather than keeping its own.

// loadSettings reads the settings: the file's, over the defaults.
export async function loadSettings(): Promise<Settings> {
  const s = await GameService.Settings();
  if (!s) throw new Error("no settings");
  return s;
}

// loadDefaults reads the defaults of every setting.
export async function loadDefaults(): Promise<Settings> {
  return GameService.DefaultSettings();
}

// saveSettings writes the settings to the file.
export function saveSettings(s: Settings): Promise<void> {
  return GameService.SaveSettings(s);
}
