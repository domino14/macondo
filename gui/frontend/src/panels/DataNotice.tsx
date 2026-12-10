import { useEffect, useState } from "react";
import { Notification, Text } from "@mantine/core";
import { IconAlertTriangle } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";

// What keeps the app from working with its data, said when it starts:
// most often that it was started from inside its zip, which Windows
// allows without copying out the data folder.
export function DataNotice() {
  const [problem, setProblem] = useState("");
  const [closed, setClosed] = useState(false);
  useEffect(() => {
    GameService.DataProblem()
      .then(setProblem)
      .catch(() => {});
  }, []);
  if (!problem || closed) return null;
  return (
    <Notification
      title="Macondo can't find its data"
      color="red"
      icon={<IconAlertTriangle size={18} />}
      onClose={() => setClosed(true)}
      style={{ position: "fixed", top: 16, left: "50%", transform: "translateX(-50%)", width: 460, zIndex: 400 }}
      withBorder
    >
      <Text size="sm">{problem}</Text>
    </Notification>
  );
}
