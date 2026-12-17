"""Draws the board of an OMGNums game record (zigcore/src/omgnums/autoplay.zig,
Game.write) as SVG: python3 omgnums/tools/board_svg.py GAME.txt OUT.svg"""
import sys

LAYOUT = [
    "R..O...R...O..R", ".Y...B...B...Y.", "..Y...O.O...Y..", "O..Y...O...Y..O",
    "....B.....B....", ".B...B...B...B.", "..O...O.O...O..", "R..O...*...O..R",
    "..O...O.O...O..", ".B...B...B...B.", "....B.....B....", "O..Y...O...Y..O",
    "..Y...O.O...Y..", ".Y...B...B...Y.", "R..O...R...O..R",
]
NUM_VALUES = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 4, 3, 6, 4, 4, 4, 6, 4, 7, 5]
PREMIUM = {  # fill, big label, small label, text colour
    "R": ("#e0403a", "3X", "EQUATION", "#fff"),
    "Y": ("#f2c935", "2X", "EQUATION", "#5a4500"),
    "B": ("#3d86d6", "3X", "PIECE", "#fff"),
    "O": ("#f08a2c", "2X", "PIECE", "#fff"),
}
SYMBOL = {"+": "+", "-": "−", "*": "×", "/": "÷", "=": "="}


def parse(path):
    lines = open(path).read().splitlines()
    head = next(i for i, l in enumerate(lines) if l.strip().startswith("A   B"))
    rows = []
    for l in lines[head + 1: head + 16]:
        cells = [l[4 + 4 * c: 8 + 4 * c].strip() for c in range(15)]
        rows.append(cells)
    title = next((l for l in lines if l.startswith("Final:")), "")
    return rows, title


def tile(cell, center):
    """(face text, value, blank?, choice?) or None. `*` is the empty star
    on the centre square, and the times sign anywhere else."""
    if cell in ".rybo" or (cell == "*" and center):
        return None
    blank = cell.startswith("?")
    choice = cell.startswith("~")
    t = cell.lstrip("?~")
    if t.startswith("["):
        n = int(t[1:-1])
        face, value = str(n), NUM_VALUES[n]
    elif t.isdigit():
        face, value = t, NUM_VALUES[int(t)]
    else:
        face, value = SYMBOL[t], (1 if t == "=" else 2)
    if blank:
        value = 0
    if choice:
        value = 1
        face = {"+": "+", "−": "−", "×": "×", "÷": "÷"}[face]
    return face, value, blank, choice


def svg(rows, title, subtitle):
    S, M, TOP = 48, 36, 88  # square, margin, title band
    W = M * 2 + S * 15
    H = TOP + M + S * 15 + 24
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif">']
    o.append(f'<rect width="{W}" height="{H}" fill="#1f2a37"/>')
    o.append(f'<text x="{W/2}" y="38" text-anchor="middle" font-size="26" font-weight="700" fill="#fff">{title}</text>')
    o.append(f'<text x="{W/2}" y="66" text-anchor="middle" font-size="15" fill="#b8c4d2">{subtitle}</text>')
    bx, by = M, TOP + M - 12
    o.append(f'<rect x="{bx-6}" y="{by-6}" width="{S*15+12}" height="{S*15+12}" rx="6" fill="#4aa3df"/>')
    for c in range(15):
        o.append(f'<text x="{bx + c*S + S/2}" y="{by - 12}" text-anchor="middle" font-size="13" fill="#b8c4d2">{chr(65+c)}</text>')
    for r in range(15):
        o.append(f'<text x="{bx - 16}" y="{by + r*S + S/2 + 5}" text-anchor="middle" font-size="13" fill="#b8c4d2">{r+1}</text>')
        for c in range(15):
            x, y = bx + c * S, by + r * S
            p = LAYOUT[r][c]
            fill = PREMIUM[p][0] if p in PREMIUM else ("#3d86d6" if p == "*" else "#2f9a4a")
            o.append(f'<rect x="{x+1}" y="{y+1}" width="{S-2}" height="{S-2}" fill="{fill}" stroke="#e8f1e8" stroke-width="1"/>')
            t = tile(rows[r][c], r == 7 and c == 7)
            if t is None:
                if p in PREMIUM:
                    _, big, small, ink = PREMIUM[p]
                    o.append(f'<text x="{x+S/2}" y="{y+S/2+3}" text-anchor="middle" font-size="16" font-weight="700" fill="{ink}">{big}</text>')
                    o.append(f'<text x="{x+S/2}" y="{y+S-7}" text-anchor="middle" font-size="7" fill="{ink}">{small}</text>')
                elif p == "*":
                    o.append(f'<text x="{x+S/2}" y="{y+S/2+9}" text-anchor="middle" font-size="26" fill="#fff">★</text>')
                continue
            face, value, blank, choice = t
            o.append(f'<rect x="{x+3}" y="{y+3}" width="{S-6}" height="{S-6}" rx="5" fill="#fbf3dc" stroke="#c9b98a" stroke-width="1.2"/>')
            ink = "#c0392b" if blank else ("#1a5fa8" if choice else "#222")
            fs = 22 if len(face) == 1 else 19
            o.append(f'<text x="{x+S/2-2}" y="{y+S/2+8}" text-anchor="middle" font-size="{fs}" font-weight="700" fill="{ink}">{face}</text>')
            o.append(f'<text x="{x+S-8}" y="{y+S-7}" text-anchor="end" font-size="9" fill="#555">{value}</text>')
            if choice:
                o.append(f'<text x="{x+7}" y="{y+13}" font-size="8" fill="#1a5fa8">{"±" if face in "+−" else "×÷"}</text>')
    ly = by + 15 * S + 22
    o.append(f'<text x="{bx}" y="{ly}" font-size="12" fill="#b8c4d2">'
             '<tspan fill="#ff8a80" font-weight="700">red</tspan>: blank (scores 0)   '
             '<tspan fill="#8cc4ff" font-weight="700">blue</tspan>: +/− or ×/÷ tile (scores 1)   '
             'small number: points</text>')
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    rows, final = parse(sys.argv[1])
    scores = final.replace("Final:", "").strip()
    title = sys.argv[3] if len(sys.argv) > 3 else "OMGNums self-play"
    open(sys.argv[2], "w").write(svg(rows, title, scores))
