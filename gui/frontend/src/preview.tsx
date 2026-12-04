// The board alone, from a game view in a JSON file, for looking at styles
// in a browser: preview.html?turn=20&style=classic&tile=black&board=jade&view=3d&env=room
import ReactDOM from "react-dom/client";
import { Board } from "./board/Board";
import fixture from "../fixture.json";
import { previewTile } from "./board/classic";
import { colors } from "./board/colors";

const q = new URLSearchParams(location.search);
if (q.get("pc")) {
  previewTile.hex = parseInt(q.get("pc")!, 16);
  colors.preview = "#" + q.get("pc");
}
const v: any = fixture;
const turn = Number(q.get("turn") ?? v.positions.length - 1);
const p = v.positions[turn];
// pv=row,col,a|d,WORD (0-based): a play shown as a preview.
const pv = (q.get("pv") ?? "").split(",");
const preview =
  pv.length === 4
    ? [...pv[3]].map((l, i) => ({
        row: Number(pv[0]) + (pv[2] === "d" ? i : 0),
        col: Number(pv[1]) + (pv[2] === "a" ? i : 0),
        letter: l,
        blank: l === l.toLowerCase(),
        score: v.alphabet.find((a: any) => a.letter === l.toUpperCase())?.score ?? 0,
      }))
    : [];
ReactDOM.createRoot(document.getElementById("root")!).render(
  <div style={{ width: "100vw", height: "100vh" }}>
    <Board
      bonuses={v.bonuses}
      tiles={p.tiles ?? []}
      last={p.last ?? []}
      preview={preview}
      rack={p.rack ?? ""}
      alphabet={v.alphabet}
      view={(q.get("view") as any) ?? "3d"}
      style={(q.get("style") as any) ?? "classic"}
      tileColor={q.get("tile") ?? "orange"}
      boardColor={q.get("board") ?? "jade"}
    />
  </div>,
);
