import { ExplainSettings } from "../../bindings/github.com/domino14/macondo/gui/models";

// Who explains: the provider in Macondo's config (genai-provider) and its
// default model (a cheap one), comparing the best play with the move
// played there.
export const explainDefaults: ExplainSettings = new ExplainSettings({
  provider: "",
  model: "",
  compare: true,
  vs: "",
});

// withExplainDefaults is saved settings with the defaults where they say
// nothing (or null).
export function withExplainDefaults(s?: ExplainSettings | null): ExplainSettings {
  const given = Object.fromEntries(Object.entries(s ?? {}).filter(([, v]) => v !== null && v !== undefined));
  return new ExplainSettings({ ...explainDefaults, ...given, vs: "" });
}
