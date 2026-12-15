import { useState } from "react";
import { ActionIcon, Badge, Code, Group, Popover, Stack, Table, Text, Tooltip } from "@mantine/core";
import { IconCpu } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import type { EngineInfo as Info } from "../../bindings/github.com/domino14/macondo/gui/models";
import { isWeb } from "../phone";
import { runningEngine } from "../engineMemory";

// How long ago a time in Unix milliseconds was, roughly.
function ago(ms: number): string {
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return `${(s / 3600).toFixed(1)} h ago`;
}

// The engine the app runs, as it names itself, read when the menu opens:
// nothing of it while none is running (one starts with the first search).
export function EngineInfo() {
  const [info, setInfo] = useState<Info | null>(null);
  const size = (mb: number) => (mb >= 1024 ? `${mb / 1024} GB` : `${mb} MB`);
  return (
    <Popover position="bottom-end" withArrow shadow="md" width={360} onOpen={() => GameService.EngineInfo().then(setInfo)}>
      <Popover.Target>
        <Tooltip label="Engine details">
          <ActionIcon variant="default" aria-label="Engine details">
            <IconCpu size={18} />
          </ActionIcon>
        </Tooltip>
      </Popover.Target>
      <Popover.Dropdown>
        {info && !info.running && (
          <Text size="sm" c="dimmed">
            No engine running: it starts with the first search.
          </Text>
        )}
        {info?.running && (
          <Stack gap={6}>
            {/* In the browser, the same engine built for WebAssembly, in the
                page: no process, no program file. */}
            <Text fw={600}>{isWeb ? `${info.name} (WASM)` : info.name}</Text>
            <Table withRowBorders={false} verticalSpacing={2} horizontalSpacing={6} fz="xs">
              <Table.Tbody>
                <Table.Tr>
                  <Table.Td c="dimmed" style={{ whiteSpace: "nowrap" }}>Protocol</Table.Td>
                  <Table.Td>{info.protocol.toUpperCase()}</Table.Td>
                </Table.Tr>
                <Table.Tr>
                  <Table.Td c="dimmed" style={{ whiteSpace: "nowrap" }}>Threads</Table.Td>
                  <Table.Td>{info.threads}</Table.Td>
                </Table.Tr>
                <Table.Tr>
                  <Table.Td c="dimmed" style={{ whiteSpace: "nowrap" }}>Endgame table</Table.Td>
                  <Table.Td>{size(info.tableMB)}</Table.Td>
                </Table.Tr>
                {/* In the browser, the memory set aside for it when the page
                    loaded: its tables and word maps come out of it. */}
                {isWeb && runningEngine() && (
                  <Table.Tr>
                    <Table.Td c="dimmed" style={{ whiteSpace: "nowrap" }}>Memory</Table.Td>
                    <Table.Td>{size(runningEngine()!.memoryMB)}</Table.Td>
                  </Table.Tr>
                )}
                {(info.wordMapsOff || (info.wordMaps?.length ?? 0) > 0) && (
                  <Table.Tr>
                    <Table.Td c="dimmed" style={{ verticalAlign: "top", whiteSpace: "nowrap" }}>
                      <Tooltip label="A word map makes finding moves, and so sims, several times faster" multiline w={220}>
                        <span>Word map</span>
                      </Tooltip>
                    </Table.Td>
                    <Table.Td>
                      {info.wordMapsOff ? (
                        "Off: this device has too little memory"
                      ) : (
                        <Stack gap={2}>
                          {info.wordMaps.map((w) => (
                            <Text key={w.lexicon} size="xs">
                              {w.lexicon}: {w.on ? "on" : "off"}{" "}
                              <Text span size="xs" c="dimmed">
                                ({w.detail})
                              </Text>
                            </Text>
                          ))}
                        </Stack>
                      )}
                    </Table.Td>
                  </Table.Tr>
                )}
                <Table.Tr>
                  <Table.Td c="dimmed" style={{ whiteSpace: "nowrap" }}>Started</Table.Td>
                  <Table.Td>
                    {ago(info.started)}
                    {!isWeb && ` (process ${info.pid})`}
                  </Table.Td>
                </Table.Tr>
                {!isWeb && (
                  <Table.Tr>
                    <Table.Td c="dimmed" style={{ verticalAlign: "top", whiteSpace: "nowrap" }}>
                      Program
                    </Table.Td>
                    <Table.Td>
                      <Code style={{ wordBreak: "break-all" }}>{info.path}</Code>
                    </Table.Td>
                  </Table.Tr>
                )}
              </Table.Tbody>
            </Table>
            {(info.capabilities?.length ?? 0) > 0 && (
              <Group gap={4}>
                {info.capabilities.map((c) => (
                  <Badge key={c} size="xs" variant="light" color="gray">
                    {c}
                  </Badge>
                ))}
              </Group>
            )}
            {info.busy && (
              <Text size="xs" c="orange">
                {info.busy}
              </Text>
            )}
            <Text size="xs" c="dimmed">
              {info.author}
            </Text>
          </Stack>
        )}
        {info && (
          <Text size="xs" c="dimmed" mt={6}>
            Macondo {info.app}
          </Text>
        )}
      </Popover.Dropdown>
    </Popover>
  );
}
