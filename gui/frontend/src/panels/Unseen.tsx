import { Group, Menu, Stack, Text, UnstyledButton } from "@mantine/core";
import { IconChevronDown } from "@tabler/icons-react";
import { type PoolOrder, useApp } from "../store";
import { guide } from "../guide/targets";
import { tileFace } from "../tiles";
import type { Letter } from "../../bindings/github.com/domino14/macondo/gui/models";

const orders: { value: PoolOrder; label: string }[] = [
  { value: "alpha", label: "Alphabetical" },
  { value: "vowels", label: "Vowels first" },
];

// The tiles not on the board or the rack on turn: the bag and the
// opponent's rack. In alphabetical order, or the vowels on a line of
// their own, as Woogles has them; with how many vowels and consonants
// (the blanks are neither).
export function Unseen() {
  const game = useApp((s) => s.game)!;
  const turn = useApp((s) => s.turn);
  const order = useApp((s) => s.look.pool);
  const setLook = useApp((s) => s.setLook);
  const pos = game.positions[turn];
  const count = (a: Letter) => pos.unseen[a.letter] ?? 0;
  const left = game.alphabet.filter((a) => count(a) > 0);
  const total = left.reduce((n, a) => n + count(a), 0);
  const vowels = left.filter((a) => a.vowel).reduce((n, a) => n + count(a), 0);
  const blanks = left.filter((a) => a.letter === "?").reduce((n, a) => n + count(a), 0);
  const consonants = total - vowels - blanks;
  // OMGNums' tiles are numbers and symbols, not vowels and consonants.
  const omg = game.variant === "omgnums";
  const numbers = left.filter((a) => /^\[?\d+\]?$/.test(a.letter)).reduce((n, a) => n + count(a), 0);
  const symbols = total - numbers - blanks;
  const lines = order === "vowels" ? [left.filter((a) => a.vowel), left.filter((a) => !a.vowel)] : [left];
  const label = orders.find((o) => o.value === order)?.label;
  return (
    <div {...guide("unseen")}>
      <Group justify="space-between" wrap="nowrap" mb={4}>
        <Text size="xs" fw={700} c="dimmed" tt="uppercase" style={{ letterSpacing: 0.5 }}>
          Unseen: {total}
          <Text span size="xs" fw={400} tt="none">
            {" "}
            ({pos.inBag} in the bag)
          </Text>
        </Text>
        <Menu position="bottom-end" withinPortal>
          <Menu.Target>
            <UnstyledButton aria-label="The unseen tiles' order">
              <Group gap={2} wrap="nowrap">
                <Text size="xs" c="dimmed">
                  {label}
                </Text>
                <IconChevronDown size={12} color="var(--mantine-color-dimmed)" />
              </Group>
            </UnstyledButton>
          </Menu.Target>
          <Menu.Dropdown>
            {orders.map((o) => (
              <Menu.Item key={o.value} onClick={() => setLook({ pool: o.value })} fw={o.value === order ? 700 : undefined}>
                {o.label}
              </Menu.Item>
            ))}
          </Menu.Dropdown>
        </Menu>
      </Group>
      <Stack gap={2}>
        {lines
          .filter((l) => l.length > 0)
          .map((l, i) => (
            <Group key={i} gap={8} style={{ rowGap: 0 }}>
              {l.map((a) => (
                <Text key={a.letter} ff="monospace" size="lg" fw={600} style={{ letterSpacing: 1 }}>
                  {/* Tiles of two letters or digits apart: 12 12, not 1212. */}
                  {Array<string>(count(a)).fill(tileFace(a.letter)).join(tileFace(a.letter).length > 1 ? "\u2009" : "")}
                </Text>
              ))}
            </Group>
          ))}
      </Stack>
      {total > 0 && (
        <Text size="xs" c="dimmed" mt={4}>
          {omg
            ? `${numbers} ${numbers === 1 ? "number" : "numbers"} · ${symbols} ${symbols === 1 ? "symbol" : "symbols"}`
            : `${vowels} ${vowels === 1 ? "vowel" : "vowels"} · ${consonants} ${consonants === 1 ? "consonant" : "consonants"}`}
          {blanks > 0 && ` · ${blanks} ${blanks === 1 ? "blank" : "blanks"}`}
        </Text>
      )}
    </div>
  );
}
