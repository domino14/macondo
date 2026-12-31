// The analysis overlay's entry (obs.html): the board's engine with no
// board, for an OBS browser source: the analysis of an annotated game's
// current position, followed live. OBS's browser runs the engine itself.
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { deviceLimits } from "../../../../../zigcore/web/engine.js";
import { GameService } from "../../../bindings/github.com/domino14/macondo/gui";
import { boot } from "../boot";
import { follow, type Shown } from "./follow";
import { readOptions, type Options } from "./options";
import { WinBar } from "./WinBar";
import "./obs.css";

// The stream's encoder needs the computer too: few threads, unless the
// address says.
const defaultThreads = 4;

function Overlay({ o }: { o: Options }) {
  const [s, setS] = useState<Shown>({ note: "Loading…", player: "", rack: "", results: null, win: null });
  useEffect(() => {
    const say = (note: string) => setS({ note, player: "", rack: "", results: null, win: null });
    boot((what) => console.log(what), Math.min(defaultThreads, deviceLimits().threads))
      .then(async ({ put }) => follow(o, put, await GameService.DefaultSettings(), setS))
      .catch((e) => {
        console.error(e);
        say(e instanceof Error ? e.message : String(e));
      });
  }, [o]);
  const r = s.results;
  const bar = o.win && s.win && <WinBar win={s.win} vertical={o.vertical} colors={o.colors} />;
  if (!o.plays) return bar || <div className="note">{s.note || "Analyzing…"}</div>;
  return (
    <>
      {bar}
      {s.player && (
        <div className="head">
          <span className="who">
            {s.player}
            {o.rack && <span className="rack"> {s.rack}</span>}
          </span>
          <span className="status">{s.note || (r ? r.status : "Analyzing…")}</span>
        </div>
      )}
      {!s.player && <div className="note">{s.note}</div>}
      {r && r.rows.length > 0 && (
        <table className={s.note ? "before" : undefined}>
          <thead>
            <tr>
              <th colSpan={3} />
              <th className="r">Score</th>
              {r.columns.map((c) => (
                <th className="r" key={c}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.rows.map((p) => (
              <tr key={p.key} className={(p.played ? "played" : "") + (p.dim ? " dim" : "")}>
                <td className="r rank">{p.rank}</td>
                <td>{p.coords}</td>
                <td className="word">
                  {p.word}
                  {p.played && <span className="mark">played</span>}
                </td>
                <td className="r">{p.score}</td>
                {p.values.map((v, i) => (
                  <td className="r" key={i}>
                    {v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {r?.summary && <div className="summary">{r.summary}</div>}
    </>
  );
}

const root = document.getElementById("root")!;
try {
  const o = readOptions(location.search);
  Object.assign(document.body.style, {
    background: o.bg,
    color: o.color,
    fontFamily: o.font,
    fontSize: `${o.size}px`,
    fontWeight: o.bold ? "bold" : "normal",
    padding: `${o.padding}px`,
  });
  if (o.vertical) document.documentElement.classList.add("upright");
  createRoot(root).render(<Overlay o={o} />);
} catch (e) {
  root.textContent = e instanceof Error ? e.message : String(e);
}
