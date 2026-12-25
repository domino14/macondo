import { Kbd, Modal, ScrollArea, Stack, Table, Text, Title } from "@mantine/core";
import { Fragment } from "react";
import { isWeb } from "../phone";

// The keyboard's shortcuts, listed: opened from the header's keyboard
// button or with ?. Ctrl is ⌘ on a Mac, but in Ctrl+M (⌘M minimizes a
// window there), which is the Control key.

const mac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform);

// "mod" is Ctrl (⌘ on a Mac), "ctrl" the Control key everywhere.
type Keys = string[][];
type Row = { keys: Keys; what: string };

const sections: { title: string; rows: Row[] }[] = [
  {
    title: "Going through the game",
    rows: [
      { keys: [["←"], [","], ["PageUp"], ...(isWeb ? [] : [["mod", "B"]])], what: "The turn before" },
      { keys: [["→"], ["."], ["PageDown"], ...(isWeb ? [] : [["mod", "F"]])], what: "The turn after" },
      { keys: [["Home"], ["mod", "Home"]], what: "The first turn" },
      { keys: [["End"], ["mod", "End"]], what: "The last turn" },
    ],
  },
  {
    title: "Placing a play (click a square first, or drag tiles from the rack)",
    rows: [
      { keys: [["A–Z"]], what: "Place a tile; with Shift, a blank" },
      { keys: [["Space"], ["Backspace"]], what: "Move the arrow on, or back (taking off the tile there)" },
      { keys: [["Enter"], ["mod", "Enter"]], what: "Submit the play" },
      { keys: [["Shift", "Enter"]], what: "Pin the play to the move list, without making it" },
      { keys: [["Esc"]], what: "Take the play off the board" },
    ],
  },
  {
    title: "The rack",
    rows: [
      { keys: [["Space"]], what: "Type the rack (with no arrow out)" },
      { keys: [["↑"]], what: "Shuffle the rack" },
      { keys: [["↓"]], what: "Put the tiles placed back on the rack" },
    ],
  },
  {
    title: "Moves",
    rows: [
      { keys: [["mod", "G"]], what: "Generate moves" },
      { keys: [["mod", "T"]], what: "Make the best move by static equity" },
      { keys: [["ctrl", "M"]], what: "Simulate (with the bag empty, solve the endgame); stop the search running" },
      { keys: [["Enter"], ["mod", "Enter"]], what: "Make the move picked in a list" },
      { keys: [["Shift", "Enter"]], what: "Pin the move picked, or the several" },
      { keys: [["mod", "click"]], what: "Pick several moves in a list, to pin together" },
      { keys: [["Esc"]], what: "Put the move picked back" },
    ],
  },
  {
    title: "Notes",
    rows: [
      { keys: [["mod", "Enter"]], what: "Save the note" },
      { keys: [["Esc"]], what: "Undo the changes to a note" },
    ],
  },
  {
    title: "The game and the app",
    rows: [
      ...(isWeb ? [] : [{ keys: [["mod", "N"]], what: "New game" }]),
      { keys: [["mod", "O"]], what: "Open a GCG or CGP file" },
      { keys: [["mod", "S"]], what: isWeb ? "Save the game in this browser" : "Save the game to its GCG file (a new game asks where the first time)" },
      ...(isWeb ? [] : [{ keys: [["mod", "Shift", "S"]], what: "Save the game as a new GCG file" }]),
      { keys: [["V"]], what: "The board from above, or in 3D" },
      { keys: [["Esc"]], what: "Exit full screen" },
      { keys: [["?"]], what: "This list" },
    ],
  },
];

function keyName(k: string): string {
  if (k === "mod") return mac ? "⌘" : "Ctrl";
  if (k === "ctrl") return mac ? "⌃" : "Ctrl";
  if (k === "Shift" && mac) return "⇧";
  return k;
}

function Combo({ keys }: { keys: string[] }) {
  return (
    <span style={{ whiteSpace: "nowrap" }}>
      {keys.map((k, i) => (
        <Fragment key={i}>
          {i > 0 && " + "}
          <Kbd size="xs">{keyName(k)}</Kbd>
        </Fragment>
      ))}
    </span>
  );
}

export function ShortcutsModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  return (
    <Modal opened={opened} onClose={onClose} title="Keyboard shortcuts" size="lg" scrollAreaComponent={ScrollArea.Autosize}>
      <Stack gap="md">
        {sections.map((s) => (
          <Stack key={s.title} gap={4}>
            <Title order={6}>{s.title}</Title>
            <Table verticalSpacing={3} fz="sm">
              <Table.Tbody>
                {s.rows.map((r) => (
                  <Table.Tr key={r.what}>
                    <Table.Td w="40%">
                      {r.keys.map((c, i) => (
                        <Fragment key={i}>
                          {i > 0 && <Text span c="dimmed"> or </Text>}
                          <Combo keys={c} />
                        </Fragment>
                      ))}
                    </Table.Td>
                    <Table.Td>{r.what}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Stack>
        ))}
      </Stack>
    </Modal>
  );
}
