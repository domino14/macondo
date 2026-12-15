import { type ReactElement, type RefObject, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Badge, Combobox, Group, Loader, Text, TextInput, useCombobox } from "@mantine/core";
import { IconArrowLeft, IconListSearch, IconSearch, IconUser } from "@tabler/icons-react";
import { GameService } from "../../bindings/github.com/domino14/macondo/gui";
import { FindQuery } from "../../bindings/github.com/domino14/macondo/gui/models";
import { Found } from "../../bindings/github.com/domino14/macondo/gamesource/models";
import { useApp } from "../store";
import { isPhone, isWeb, savesInBrowser } from "../phone";
import { savedSource } from "./SavedGames";

// The load box: paste a game's address or a CGP and press Enter, as ever,
// or search. Empty, it offers games to open: yours (on Woogles' analysis
// board, where it knows who you are), the loaded game's players' others,
// and on the analysis board the games annotated on Woogles lately. A name finds Woogles players
// (pick one for their games and the games they annotated); cross-tables'
// annotated games with a player of that name only when asked (a small
// site, not ours, asked for nothing it isn't asked for). Browse all opens
// the full finder.

// Whether text is something to load as it is, not a name to search for:
// woog:, xt:, saved:, a web address, a file's path, a CGP (its rows of the board).
export function isSource(text: string): boolean {
  const t = text.trim();
  return (
    /^(woog:|xt:|saved:|https?:\/\/|\/|~|[A-Za-z]:\\)/i.test(t) ||
    /(woogles\.io|cross-tables\.com)\//i.test(t) ||
    /\.gcg$/i.test(t) ||
    /^\S*\/\S*\/\S*\s/.test(t)
  );
}

// Lists are asked for once a while: a box opened again shows them at once,
// and cross-tables, a small site, is asked as little as can be.
const kept = new Map<string, { at: number; games: Promise<Found[]> }>();
const keepFor = 2 * 60 * 1000;
function find(q: Partial<FindQuery>, n: number): Promise<Found[]> {
  const query = new FindQuery({ page: 1, ...q });
  const key = JSON.stringify(query);
  const k = kept.get(key);
  if (k && Date.now() - k.at < keepFor) return k.games.then((g) => g.slice(0, n));
  const games = GameService.FindGames(query)
    .then((p) => p?.games ?? [])
    .catch(() => [] as Found[]);
  kept.set(key, { at: Date.now(), games });
  return games.then((g) => g.slice(0, n));
}

let me: Promise<string> | null = null;
function whoAmI(): Promise<string> {
  me ??= GameService.WooglesMe().catch(() => "");
  return me;
}

type List = { key: string; title: string; games: Found[] | null };

const noPlayers: string[] = [];

const date = (ms: number) => (ms ? new Date(ms).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "");

function GameOption({ g }: { g: Found }) {
  const site = g.source.startsWith("xt:") ? "cross-tables" : g.source.startsWith("saved:") ? "saved here" : "Woogles";
  const facts = [g.lexicon, date(g.when), g.by && `annotated by ${g.by}`, g.note].filter(Boolean).join(" · ");
  return (
    <Combobox.Option value={"load:" + g.source}>
      <Group gap={6} wrap="nowrap" justify="space-between">
        <div style={{ minWidth: 0 }}>
          <Text size="sm" truncate>
            {g.players[0] || "?"} vs. {g.players[1] || "?"}
          </Text>
          {facts && (
            <Text size="xs" c="dimmed" truncate>
              {facts}
            </Text>
          )}
        </div>
        <Badge size="xs" variant="light" color={site === "Woogles" ? "teal" : "gray"} style={{ flexShrink: 0 }}>
          {site}
        </Badge>
      </Group>
    </Combobox.Option>
  );
}

// The lists for an empty box: yours, the game's players' (on Woogles; a
// cross-tables game's players are entries to search cross-tables for),
// annotated lately.
function useStarters(open: boolean): List[] {
  const game = useApp((s) => s.game);
  const [lists, setLists] = useState<List[]>([]);
  useEffect(() => {
    if (!open) return;
    let live = true;
    const out: List[] = [];
    const put = (l: List) => {
      out.push(l);
      setLists([...out]);
    };
    const show = (l: List, games: Promise<Found[]>) => {
      put(l);
      games.then((g) => {
        if (!live) return;
        l.games = g;
        setLists(out.filter((x) => x.games === null || x.games.length > 0));
      });
    };
    // The games saved in this browser (the board's Save), the last first.
    if (savesInBrowser)
      show(
        { key: "saved", title: "Saved in this browser", games: null },
        GameService.SavedGames().then((gs) =>
          (gs ?? []).slice(0, 6).map((g) => new Found({ source: savedSource(g), players: [g.players[0], g.players[1]], lexicon: g.lexicon, when: g.when })),
        ),
      );
    whoAmI().then((u) => {
      if (!live) return;
      if (u) show({ key: "mine", title: "Your games", games: null }, find({ site: "woogles", kind: "played", user: u }, 6));
      // The loaded game's players: their other games on Woogles, or (a
      // cross-tables game's) on cross-tables.
      if (game?.usernames?.length) {
        for (const p of new Set(game.usernames.filter((p) => p && p !== u)))
          show({ key: "w:" + p, title: `${p}'s games`, games: null }, find({ site: "woogles", kind: "played", user: p }, 5));
      }
      // Woogles' latest annotated games: on its analysis board only (the
      // browser's build), not in the desktop app.
      if (isWeb) show({ key: "recent", title: "Annotated lately on Woogles", games: null }, find({ site: "woogles", kind: "recent" }, 6));
    });
    return () => {
      live = false;
    };
  }, [open, game]);
  return lists;
}

// What a name finds: Woogles players; and cross-tables' annotated games,
// once asked for (xt, the name they're asked for).
function useSearch(text: string, user: string | null, xt: string | null): { users: string[] | null; lists: List[] } {
  const [users, setUsers] = useState<string[] | null>(null);
  const [lists, setLists] = useState<List[]>([]);
  const t = text.trim();
  useEffect(() => {
    let live = true;
    setLists([]);
    if (user) {
      // A player picked: their games, and those they annotated.
      const ls: List[] = [
        { key: "played", title: `${user}'s games`, games: null },
        { key: "annotated", title: `Annotated by ${user}`, games: null },
      ];
      setLists(ls);
      find({ site: "woogles", kind: "played", user }, 8).then((g) => live && setLists((l) => l.map((x) => (x.key === "played" ? { ...x, games: g } : x))));
      find({ site: "woogles", kind: "annotator", user }, 8).then((g) => live && setLists((l) => l.map((x) => (x.key === "annotated" ? { ...x, games: g } : x))));
      return () => {
        live = false;
      };
    }
    if (t.length < 2 || isSource(t)) {
      setUsers(null);
      return;
    }
    setUsers(null);
    const a = setTimeout(() => {
      GameService.WooglesUsers(t)
        .then((u) => live && setUsers((u ?? []).slice(0, 6)))
        .catch(() => live && setUsers([]));
    }, 250);
    if (xt === t) {
      const l: List = { key: "xt", title: "On cross-tables", games: null };
      setLists([l]);
      find({ site: "xt", player: t }, 8).then((g) => live && setLists([{ ...l, games: g }]));
    }
    return () => {
      live = false;
      clearTimeout(a);
    };
  }, [t, user, xt]);
  return { users, lists };
}

export function LoadSearch({
  value,
  onChange,
  onBrowse,
  placeholder,
  size = "xs",
  autoFocus,
  onLoad,
  dropdownWidth = 460,
}: {
  value: string;
  onChange: (v: string) => void;
  onBrowse: () => void;
  placeholder: string;
  size?: string;
  autoFocus?: boolean;
  // After a game is asked for (a dialog the box is in closes).
  onLoad?: () => void;
  // The list's width: wider than a narrow box, or the box's ("target").
  dropdownWidth?: number | "target";
}) {
  const combobox = useCombobox({ onDropdownClose: () => setUser(null) });
  const { load } = useApp.getState();
  // A Woogles player picked from the names found: their games shown.
  const [user, setUser] = useState<string | null>(null);
  // The box holds the loaded game's own address until it's edited: that's
  // no search, and the lists for an empty box are shown.
  const loaded = useApp((s) => s.game?.source ?? "");
  const players = useApp((s) => s.game?.players ?? noPlayers);
  const loadedFromXt = loaded.startsWith("xt:") || /cross-tables\.com/.test(loaded);
  const typed = value.trim();
  const text = typed === loaded ? "" : typed;
  const starters = useStarters(combobox.dropdownOpened && !text && !user);
  // The name cross-tables was asked about (its entry picked), if any.
  const [xt, setXt] = useState<string | null>(null);
  const { users, lists } = useSearch(text, user, xt);
  const shownLists = !text && !user ? starters : lists;

  // The box gives up the cursor as a game is asked for: the dialog that
  // opens over it (the library's finder) would give it back as it closes,
  // which opens the list again.
  const input = useRef<HTMLInputElement>(null);
  // On a phone, the list ends above the keyboard, to scroll there.
  const room = useRoomBelow(input, isPhone && combobox.dropdownOpened);
  const leave = () => {
    combobox.closeDropdown();
    input.current?.blur();
  };
  // A game loaded from elsewhere (the finder, the library, a file): a name
  // being searched for gives way to it, as an address typed would.
  const seen = useRef(loaded);
  useEffect(() => {
    if (loaded === seen.current) return;
    seen.current = loaded;
    if (!isSource(value)) onChange(loaded);
    setUser(null);
    setXt(null);
  }, [loaded, value, onChange]);

  const go = (source: string) => {
    leave();
    setUser(null);
    onChange(source);
    load(source);
    onLoad?.();
  };
  const pick = (v: string) => {
    if (v.startsWith("load:")) go(v.slice(5));
    else if (v.startsWith("user:")) {
      setUser(v.slice(5));
      combobox.resetSelectedOption();
    } else if (v === "back") setUser(null);
    else if (v === "xt") {
      setXt(text);
      combobox.resetSelectedOption();
    } else if (v.startsWith("xtname:")) {
      // A cross-tables game's player: searched for as if typed.
      onChange(v.slice(7));
      setXt(v.slice(7));
      combobox.resetSelectedOption();
    }
    else if (v === "browse") {
      leave();
      onBrowse();
      onLoad?.();
    } else if (v === "as-is" && text) go(text);
  };

  const options = useMemo(() => {
    const out: ReactElement[] = [];
    if (user)
      out.push(
        <Combobox.Option key="back" value="back">
          <Group gap={6}>
            <IconArrowLeft size={14} />
            <Text size="sm">Back to “{text}”</Text>
          </Group>
        </Combobox.Option>,
      );
    if (text && !user && isSource(text))
      out.push(
        <Combobox.Option key="as-is" value="as-is">
          <Text size="sm" truncate>
            Load {text}
          </Text>
        </Combobox.Option>,
      );
    if (text && !user && users && users.length > 0)
      out.push(
        <Combobox.Group key="users" label="Woogles players">
          {users.map((u) => (
            <Combobox.Option key={u} value={"user:" + u}>
              <Group gap={6}>
                <IconUser size={14} />
                <Text size="sm">{u}</Text>
                <Text size="xs" c="dimmed">
                  their games
                </Text>
              </Group>
            </Combobox.Option>
          ))}
        </Combobox.Group>,
      );
    if (!text && !user && loadedFromXt)
      for (const p of new Set(players.filter(Boolean)))
        out.push(
          <Combobox.Option key={"xtname:" + p} value={"xtname:" + p}>
            <Group gap={6} wrap="nowrap">
              <IconSearch size={14} />
              <Text size="sm" truncate>
                {p} on cross-tables
              </Text>
            </Group>
          </Combobox.Option>,
        );
    if (text && !user && !isSource(text) && text.length >= 2 && xt !== text)
      out.push(
        <Combobox.Option key="xt" value="xt">
          <Group gap={6} wrap="nowrap">
            <IconSearch size={14} />
            <Text size="sm" truncate>
              Search cross-tables' annotated games for “{text}”
            </Text>
          </Group>
        </Combobox.Option>,
      );
    for (const l of shownLists)
      out.push(
        <Combobox.Group
          key={l.key}
          label={
            <Group gap={6}>
              {l.title}
              {l.games === null && <Loader size={10} />}
            </Group>
          }
        >
          {l.games?.map((g) => <GameOption key={g.source} g={g} />)}
          {l.games?.length === 0 && (
            <Text size="xs" c="dimmed" px="sm" py={4}>
              None found
            </Text>
          )}
        </Combobox.Group>,
      );
    out.push(
      <Combobox.Option key="browse" value="browse">
        <Group gap={6}>
          <IconListSearch size={14} />
          <Text size="sm">Browse all games…</Text>
        </Group>
      </Combobox.Option>,
    );
    return out;
  }, [user, text, users, shownLists, xt, loadedFromXt, players]);

  return (
    <Combobox store={combobox} onOptionSubmit={pick} withinPortal position="bottom-start" width={dropdownWidth}>
      <Combobox.Target>
        <TextInput
          ref={input}
          // A name or an address: nothing for the system to correct (on
          // macOS it corrects as the box loses the cursor, to a click on
          // a player found, which then reads as a new search).
          autoComplete="off"
          autoCorrect="off"
          autoCapitalize="off"
          spellCheck={false}
          size={size}
          placeholder={placeholder}
          value={value}
          autoFocus={autoFocus}
          data-autofocus={autoFocus || undefined}
          onChange={(e) => {
            onChange(e.currentTarget.value);
            setUser(null);
            combobox.openDropdown();
            combobox.resetSelectedOption();
          }}
          onFocus={() => combobox.openDropdown()}
          onClick={() => combobox.openDropdown()}
          onBlur={() => combobox.closeDropdown()}
          onKeyDown={(e) => {
            // Enter with nothing picked loads what's typed, as the box
            // always did.
            if (e.key === "Enter" && combobox.getSelectedOptionIndex() < 0 && typed) {
              e.preventDefault();
              go(typed);
            }
          }}
        />
      </Combobox.Target>
      <Combobox.Dropdown>
        <Combobox.Options mah={isPhone ? Math.min(420, room) : 420} style={{ overflowY: "auto" }}>
          {options}
        </Combobox.Options>
      </Combobox.Dropdown>
    </Combobox>
  );
}

// useRoomBelow is the height on the screen below el while on: a phone's
// keyboard takes the bottom of the screen from the visual viewport (not
// from the page's), and a list running under it can't be scrolled to.
// Measured at each render and as the visible part changes, and again once
// a dialog opening has slid into place (the box moves with it).
function useRoomBelow(el: RefObject<HTMLElement | null>, on: boolean): number {
  const [room, setRoom] = useState(420);
  const measure = () => {
    const r = el.current?.getBoundingClientRect();
    if (!r) return;
    const vv = window.visualViewport;
    const bottom = vv ? vv.offsetTop + vv.height : window.innerHeight;
    // Room for the dropdown's padding; never less than a few rows.
    setRoom(Math.max(120, Math.floor(bottom - r.bottom - 16)));
  };
  useLayoutEffect(() => {
    if (on) measure();
  });
  useEffect(() => {
    if (!on) return;
    const vv = window.visualViewport;
    const settled = setTimeout(measure, 400);
    vv?.addEventListener("resize", measure);
    vv?.addEventListener("scroll", measure);
    return () => {
      clearTimeout(settled);
      vv?.removeEventListener("resize", measure);
      vv?.removeEventListener("scroll", measure);
    };
  }, [el, on]);
  return room;
}
