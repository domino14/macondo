#!/usr/bin/env python3
"""Fits a pre-endgame table to the engine's `autoplay ... pegfit` lines.

Each line is a position: `pegfit <game> <turn> <bag> <spread> <rollouts>`
then `<class>:<equity>:<spread change sum>:<win sum>` per class (see
game/pegfit.zig). A class's value in a position is its mean spread change
less its static equity (without the table the bots played with); the fit is
the least squares one of value = position term + class term, the base class
(the last) fixed at 0, as MAGPIE's pegfit (jvc56/MAGPIE#930). The class
terms are the table.

--weight win weights each position by p(1 - p), p its classes' mean win
rate: the points that change who wins count, a decided game's hardly
(dp/dx of a logistic is proportional to p(1 - p)). --weight none is
MAGPIE's fit, every position alike.

Standard errors resample games (--boot times). The table goes to --json as
the engine reads one: index 0 (never reached) first.

usage: pegfit.py <lines>... [--values 13] [--weight win|none] [--boot 30]
                 [--json <file>] [--seed 1]
"""

import argparse
import json
import sys

import numpy as np


def read(paths, values):
    games, bags, rows, masks = [], [], [], []
    wins = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.startswith("pegfit "):
                    continue
                parts = line.split()
                game, bag, rollouts = int(parts[1]), int(parts[3]), int(parts[5])
                v = np.zeros(values + 1)
                m = np.zeros(values + 1, bool)
                w = []
                for c in parts[6:]:
                    k, eq, change, win = c.split(":")
                    k = int(k)
                    v[k] = int(change) / rollouts - float(eq)
                    m[k] = True
                    w.append(float(win) / rollouts)
                games.append(game)
                bags.append(bag)
                rows.append(v)
                masks.append(m)
                wins.append(np.mean(w))
    return (np.array(games), np.array(bags), np.array(rows), np.array(masks),
            np.array(wins))


def fit(v, m, w, values, iters=2000, tol=1e-9):
    """Weighted alternating least squares: class terms, base class 0."""
    n, c = v.shape
    terms = np.zeros(c)
    mw = m * w[:, None]
    count = m.sum(1)
    class_w = mw.sum(0)
    for _ in range(iters):
        pos = np.where(m, v - terms, 0).sum(1) / count
        new = np.where(m, v - pos[:, None], 0)
        new = (new * mw).sum(0) / np.where(class_w > 0, class_w, 1)
        new[values] = 0
        new[class_w == 0] = 0
        change = np.abs(new - terms).max()
        terms = new
        if change < tol:
            break
    return terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines", nargs="+")
    ap.add_argument("--values", type=int, default=13)
    ap.add_argument("--weight", choices=["win", "none"], default="none")
    ap.add_argument("--boot", type=int, default=30)
    ap.add_argument("--json")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    games, bags, v, m, wins = read(a.lines, a.values)
    w = wins * (1 - wins) if a.weight == "win" else np.ones(len(v))
    terms = fit(v, m, w, a.values)
    rng = np.random.default_rng(a.seed)
    ids = np.unique(games)
    by_game = {g: np.flatnonzero(games == g) for g in ids}
    boot = []
    for _ in range(a.boot):
        pick = np.concatenate([by_game[g] for g in rng.choice(ids, len(ids))])
        boot.append(fit(v[pick], m[pick], w[pick], a.values))
    se = np.std(boot, axis=0) if boot else np.zeros_like(terms)
    print(f"{len(ids)} games, {len(v)} positions, weight {a.weight}")
    print("index    term     SE  positions")
    for k in range(1, a.values + 1):
        name = " base" if k == a.values else f"{k:5d}"
        print(f"{name}  {terms[k]:6.2f}  {se[k]:5.2f}  {int(m[:, k].sum()):9d}")
    if a.json:
        table = [0.0] + [round(float(t), 2) for t in terms[1:a.values]]
        with open(a.json, "w") as f:
            json.dump(table, f)
        print(f"wrote {a.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
