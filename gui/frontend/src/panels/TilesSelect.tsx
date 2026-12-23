import { useEffect, useState } from "react";
import { Select, type SelectProps } from "@mantine/core";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";

// Which tiles a lexicon plays with, for one whose name doesn't tell
// (LexiconInfo's askTiles): a letter distribution, English to begin with.
export const usualTiles = "english";

export function TilesSelect({ value, onChange, ...rest }: { value: string; onChange: (v: string) => void } & Omit<SelectProps, "value" | "onChange" | "data">) {
  const [sets, setSets] = useState<string[]>([]);
  useEffect(() => {
    GameService.TileSets()
      .then((l) => setSets(l ?? []))
      .catch(() => {});
  }, []);
  const all = sets.includes(value) ? sets : [value, ...sets];
  return (
    <Select
      data={all.map((t) => ({ value: t, label: t[0].toUpperCase() + t.slice(1) }))}
      value={value}
      onChange={(v) => v && onChange(v)}
      allowDeselect={false}
      comboboxProps={{ floatingStrategy: "fixed" }}
      {...rest}
    />
  );
}
