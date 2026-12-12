#!/usr/bin/env python3
"""Checks a play's pre-endgame against the pre-endgames it is made of.

    peg_check.py [options] <cgp file> <play>

`go peg` says how a play does for each ordering of the bag. This makes the
play, and solves the position it leads to as a pre-endgame (or endgame) of
its own, in an engine that has solved nothing before:

- practical: for each rack the opponent can hold, their pre-endgame. They
  make each of their best plays as often, so an ordering should come to one
  less the average of those plays' results for it.
- pessimistic (-m pessimistic): for each ordering (a sample of them: -n),
  every reply of the opponent's, and after it our endgame or our own
  pre-endgame. An ordering is a win only if none of them keeps us from it.

Prints each rack or ordering, what it should come to, and what the play's
own solve said; exits 1 if any differ. Moves as SIU writes them: 6N.E(T).
"""

import argparse
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict


class Engine:
    def __init__(self, path, data, threads, table):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.ask("siu", "siuok")
        for name, v in (("DataPath", data), ("Threads", threads), ("EndgameHash", table), ("WordMaps", "false")):
            self.send(f"setoption name {name} value {v}")

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def ask(self, line, last):
        self.send(line)
        out = []
        for l in self.p.stdout:
            l = l.rstrip("\n")
            if l.startswith("info string error"):
                sys.exit(f"{line}: {l}")
            out.append(l)
            if l.startswith(last):
                return out
        sys.exit(f"the engine ended at: {line}")

    def close(self):
        self.send("quit")
        self.p.wait()


def field(words, key):
    return words[words.index(key) + 1]


def chances(words):
    """An `info outcome` line's chances of a win, a draw and a loss."""
    o = field(words, "outcome")
    if o == "mixed":
        return tuple(float(field(words, k)) for k in ("win", "draw", "loss"))
    return {"win": (1, 0, 0), "draw": (0, 1, 0), "loss": (0, 0, 1)}[o]


def peg(e, cgp, args):
    """A pre-endgame's plays, best first: (move, points, {bag: (count, chances)})."""
    e.send(f"position cgp {cgp}")
    plays, by = [], {}
    for l in e.ask(f"go peg outcomes notiebreak {args}", "bestmove"):
        w = l.split()
        if l.startswith("info peg move") and "cut" not in w:
            by[w[3]] = {}
            if sum(float(field(w, k)) for k in ("win", "draw", "loss")) > 0:
                plays.append((w[3], float(field(w, "points")), by[w[3]]))
        elif l.startswith("info outcome"):
            w = w[2:]
            by[field(w, "move")][field(w, "bag")] = (int(field(w, "count")), chances(w))
    return plays


def best(plays):
    return [p for p in plays if p[1] > plays[0][1] - 1e-3]


def after(e, cgp, rest, moves):
    """The position after moves: its board, the rack left to the mover, the
    scores (player on turn first) and scoreless turns."""
    e.send(f"position cgp {cgp} moves {' '.join(moves)}")
    board, racks, scores, zeros = e.ask("cgp", "cgp")[-1].split()[1:5]
    return board, racks.split("/"), scores, zeros


def minus(tiles, take):
    c = Counter(tiles)
    c.subtract(take)
    if min(c.values(), default=0) < 0:
        return None
    return "".join(sorted(c.elements()))


def drawn(move):
    """How many tiles a move places."""
    if move == "pass":
        return 0
    word, n, inside = move.split(".", 1)[1], 0, False
    for ch in word:
        if ch in "()":
            inside = ch == "("
        elif not inside:
            n += 1
    return n


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cgp")
    ap.add_argument("play")
    ap.add_argument("-e", "--engine", default=os.path.join(here, "../zig-out/bin/macondo-zig"))
    ap.add_argument("-d", "--data", default=os.path.join(here, "../../data"))
    ap.add_argument("-m", "--model", default="practical", choices=["practical", "pessimistic"])
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--table", type=int, default=1024, help="the endgames' table, in MB")
    ap.add_argument("--skipdeeppass", action="store_true")
    ap.add_argument("-n", type=int, default=0, help="check this many racks (or orderings), at random (0: all)")
    ap.add_argument("--only", nargs="*", default=[], help="check these racks (or orderings)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    cgp = " ".join(open(a.cgp).read().split())
    f = cgp.split(" ", 4)
    rest = f[4]
    args = f"model {a.model} depth {a.depth}" + (" skipdeeppass" if a.skipdeeppass else "")
    e = Engine(a.engine, a.data, a.threads, a.table)
    whole = peg(e, cgp, f"{args} only {a.play}")
    if len(whole) != 1:
        sys.exit(f"{a.play} wasn't solved")
    _, points, orders = whole[0]
    total = sum(c for c, _ in orders.values())
    print(f"{a.play}, {a.model}: {points:g} of {total} ({100 * points / total:.2f}%)\n")
    board, (_, leave), scores, zeros = after(e, cgp, rest, [a.play])
    e.close()
    k = min(drawn(a.play), len(next(iter(orders))))
    e = Engine(a.engine, a.data, a.threads, a.table)
    unseen = unseen_tiles(orders)
    check = practical if a.model == "practical" else pessimistic
    bad = check(a, e, args, orders, board, leave, scores, zeros, rest, k, unseen)
    e.close()
    sys.exit(1 if bad else 0)


def unseen_tiles(orders):
    """The tiles that are neither on the board nor on our rack, from the
    bag's orderings, which are drawn from them."""
    tiles = Counter()
    for bag, (count, _) in orders.items():
        for t, n in Counter(bag).items():
            tiles[t] = max(tiles[t], n)
            if n == len(bag):
                # All the bag's tiles are t: there may be more of them, as
                # many as make its count.
                while product(tiles[t], n) < count:
                    tiles[t] += 1
    return "".join(sorted(tiles.elements()))


def product(n, k):
    out = 1
    for i in range(k):
        out *= n - i
    return out


def fmt(c):
    return "/".join(f"{x:.3f}".rstrip("0").rstrip(".") for x in c)


def practical(a, e, args, orders, board, leave, scores, zeros, rest, k, unseen):
    groups = defaultdict(list)
    for bag in orders:
        groups["".join(sorted(bag))].append(bag)
    racks = {minus(unseen, g): bags for g, bags in groups.items()}
    pick = [r for r in racks if not a.only or r in a.only]
    if a.n and a.n < len(pick):
        pick = random.Random(a.seed).sample(pick, a.n)
    bad, said, ours_sum, n_all = 0, 0.0, 0.0, 0
    print(f"{'They hold':<10}{'orders':>7}  {'their best':<42}{'for them':>12}{'ours':>9}{'said':>9}")
    for rack in pick:
        bags = racks[rack]
        got = said_here = 0.0
        n = 0
        if len(bags[0]) > k:
            plays = best(peg(e, f"{board} {rack}/ {scores} {zeros} {rest}", f"{args} cutoff maxtilesleft -1"))
            of = sum(c for c, _ in plays[0][2].values())
            label = " ".join(p[0] for p in plays[:3]) + (f" +{len(plays) - 3}" if len(plays) > 3 else "")
            theirs = f"{plays[0][1]:g}/{of}"
        else:
            plays, label, theirs = [], "(the bag is empty)", ""
        for bag in bags:
            count, want = orders[bag]
            if plays:
                left = bag[k:]
                cs = [p[2][left][1] for p in plays]
                have = tuple(sum(c[i] for c in cs) / len(cs) for i in (2, 1, 0))
            else:
                drew = "".join(sorted(leave + bag))
                have = endgame(e, a, f"{board} {rack}/{drew} {scores} {zeros} {rest}", True)
            if max(abs(x - y) for x, y in zip(have, want)) > 2e-3:
                bad += 1
                print(f"  {bag}: {fmt(have)}, and the play's solve said {fmt(want)}")
            got += count * (have[0] + have[1] / 2)
            said_here += count * (want[0] + want[1] / 2)
            n += count
        ours_sum += got
        said += said_here
        n_all += n
        print(f"{rack:<10}{n:>7}  {label:<42}{theirs:>12}{got:>9.2f}{said_here:>9.2f}", flush=True)
    print(f"\nOver {n_all} orderings: {ours_sum:.2f} from their pre-endgames, {said:.2f} from the play's; {bad} orderings differ")
    return bad


def endgame(e, a, cgp, flip):
    """Who wins an endgame, for the player on turn (flip: the other)."""
    e.send(f"position cgp {cgp}")
    mine, theirs = (int(x) for x in cgp.split()[2].split("/"))
    spread = None
    for l in e.ask(f"go endgame depth {a.depth} firstwin", "bestmove"):
        w = l.split()
        if l.startswith("info endgame") and "spread" in w:
            spread = int(field(w, "spread"))
    v = mine - theirs + spread
    if flip:
        v = -v
    return (float(v > 0), float(v == 0), float(v < 0))


def pessimistic(a, e, args, orders, board, leave, scores, zeros, rest, k, unseen):
    pick = [b for b in orders if not a.only or b in a.only]
    if a.n and a.n < len(pick):
        pick = random.Random(a.seed).sample(pick, a.n)
    bad = 0
    print(f"{'The bag':<10}{'replies':>8}  {'what decides it':<42}{'it is':>7}{'said':>7}")
    for bag in pick:
        rack, drew, left = minus(unseen, bag), "".join(sorted(leave + bag[:k])), bag[k:]
        at = f"{board} {rack}/{drew} {scores} {zeros} {rest}"
        e.send(f"position cgp {at}")
        replies = [l.split()[1] for l in e.ask("gen", "genok") if l.startswith("move ")]
        worst, why = 2, "every reply"
        for r in replies:
            b2, racks2, s2, z2 = after(e, at, rest, [r])
            n = min(drawn(r), len(left))
            theirs = "".join(sorted(racks2[1] + left[:n]))
            if left[n:]:
                plays = best(peg(e, f"{b2} {drew}/ {s2} {z2} {rest}", f"{args} cutoff maxtilesleft -1"))
                v = min(p[2][left[n:]][1][0] * 2 + p[2][left[n:]][1][1] for p in plays)
            else:
                c = endgame(e, a, f"{b2} {drew}/{theirs} {s2} {z2} {rest}", False)
                v = c[0] * 2 + c[1]
            if v < worst:
                worst, why = v, r
                if v == 0:
                    break
        name = {2: "win", 1: "draw", 0: "loss"}[int(worst)]
        want = {0: "win", 1: "draw", 2: "loss"}[orders[bag][1].index(1)]
        bad += name != want
        print(f"{bag:<10}{len(replies):>8}  {why:<42}{name:>7}{want:>7}", flush=True)
    print(f"\n{len(pick)} orderings, {bad} differ")
    return bad


if __name__ == "__main__":
    main()
