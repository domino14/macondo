import { winTexts, type Win } from "./win";

// Who's favored, as a tug of war: the first player's color from the left (or
// the top), the second's from the other end, meeting where the chances are.
export function WinBar({ win, vertical, colors }: { win: Win; vertical: boolean; colors: string[] }) {
  const texts = winTexts(win);
  const ahead = win.first === 50 ? -1 : win.first > 50 ? 0 : 1;
  const side = (i: number) => (
    <div className={"side" + (ahead === 1 - i ? " behind" : "")}>
      <span className="name">{win.names[i]}</span>
      <span className="pct">{texts[i]}</span>
    </div>
  );
  return (
    <div className={`win ${vertical ? "vertical" : "horizontal"}${win.old ? " before" : ""}`}>
      {side(0)}
      <div className="bar" style={{ background: colors[1] }}>
        <div className="fill" style={{ background: colors[0], [vertical ? "height" : "width"]: `${win.first}%` }} />
        <div className="even" />
      </div>
      {side(1)}
    </div>
  );
}
