import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { captureBoard } from "./Board";

// A picture of the board as it's shown (its heat map too), under a caption
// of the position: saved as a PNG where the user picks.

// In the page's color mode, as the board is.
function palette() {
  const light = document.documentElement.getAttribute("data-mantine-color-scheme") === "light";
  return light ? { bg: "#ffffff", ink: "#212529", dim: "#868e96" } : { bg: "#1a1b1e", ink: "#e9ecef", dim: "#a6a7ab" };
}

// savePicture saves the board under caption's lines (the first in bold),
// suggested as the game's name and the turn; the file's path, "" if the
// user cancelled or no board is shown.
export async function savePicture(caption: string[], turn: number): Promise<string> {
  const board = captureBoard();
  if (!board) return "";
  const { bg, ink, dim } = palette();
  const scale = Math.max(1, board.width / 1200);
  const line = Math.round(26 * scale);
  const pad = Math.round(14 * scale);
  const top = caption.length ? pad * 2 + line * caption.length : 0;
  const out = document.createElement("canvas");
  out.width = board.width;
  out.height = board.height + top;
  const g = out.getContext("2d")!;
  g.fillStyle = bg;
  g.fillRect(0, 0, out.width, out.height);
  // The board's frame, copied as soon as it's drawn (the canvas keeps
  // none).
  g.drawImage(board, 0, top);
  g.textBaseline = "middle";
  caption.forEach((text, i) => {
    g.font = `${i === 0 ? 600 : 400} ${Math.round((i === 0 ? 19 : 16) * scale)}px system-ui, sans-serif`;
    g.fillStyle = i === 0 ? ink : dim;
    g.fillText(text, pad, pad + line * i + line / 2);
  });
  const name = await GameService.ImageName(turn);
  return GameService.SaveImage(out.toDataURL("image/png"), name);
}
