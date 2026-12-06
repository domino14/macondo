import { useEffect, useState } from "react";
import { Select } from "@mantine/core";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";

// The size of the table endgame searches keep positions in (the endgame's,
// the pre-endgame's, and a sim's endgames): 0 is the app's default.
export function TableSize({
  value,
  onChange,
  description,
  disabled,
}: {
  value: number;
  onChange: (mb: number) => void;
  description: string;
  disabled?: boolean;
}) {
  const [tables, setTables] = useState<{ sizes: number[]; default: number }>({ sizes: [], default: 0 });
  useEffect(() => {
    GameService.EndgameTableSizes().then((t) => setTables({ sizes: t.sizes ?? [], default: t.default }));
  }, []);
  const size = (mb: number) => (mb >= 1024 ? `${mb / 1024} GB` : `${mb} MB`);
  return (
    <Select
      label="Table"
      description={description}
      data={[{ value: "0", label: `Default (${size(tables.default || 1024)})` }, ...tables.sizes.map((mb) => ({ value: String(mb), label: size(mb) }))]}
      value={String(value || 0)}
      onChange={(v) => v !== null && onChange(Number(v))}
      allowDeselect={false}
      disabled={disabled}
    />
  );
}
