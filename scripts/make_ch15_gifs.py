#!/usr/bin/env python3
"""make_ch15_gifs.py -- animations for Chapter 15 (ch15-moe-permute, ch15-grouped-tiles).

  python3 scripts/make_ch15_gifs.py [--out-dir DIR]
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *


def fmt(n):
    return "{:,}".format(n)


# ------------------------------------------------------------------ ch15
T, K, E, TILE = 512, 2, 8, 128
M = [310, 0, 45, 128, 19, 512, 3, 7]
R = T * K
PAD = [-(-m // TILE) * TILE for m in M]
OFFS = [sum(M[:e]) for e in range(E)]
OFFP = [sum(PAD[:e]) for e in range(E)]
MPOST = sum(PAD)
MALLOC = R + E * (TILE - 1)

assert sum(M) == R == 1024 and OFFS == [0, 310, 310, 355, 483, 502, 1014, 1017]
assert PAD == [384, 0, 128, 128, 128, 512, 128, 128] and OFFP == [0, 384, 384, 512, 640, 768, 1280, 1408]
assert MPOST == 1536 and MALLOC == 2040 and MPOST // TILE == 12 and round(100 * (MPOST - R) / R, 1) == 50.0


def moe_permute():
    TT = "MoE permutation: T = 512, K = 2, E = 8, tile_M = 128"
    X0, CW = 112, 64
    rows = [("m_e", M), ("offs[e]", OFFS), ("align_up", PAD), ("offs_padded", OFFP)]
    cols = [BLUE, GREEN, AMBER, ROSE]

    def table(p, n, compact=False):
        y0 = 56 if compact else 82
        dy = 31 if compact else 44
        ch = 26 if compact else 36
        p.text(14, y0 - 16, "expert e", 13, fill=MUTED)
        for e in range(E):
            p.text(X0 + e * CW + (CW - 4) / 2, y0 - 10, str(e), 13, bold=True, anchor="mm")
        for r in range(n):
            y = y0 + r * dy
            name, vals = rows[r]
            p.text(14, y + ch / 2, name, 13, bold=True, anchor="lm")
            for e in range(E):
                on = r == n - 1
                p.box(X0 + e * CW, y, CW - 4, ch, fmt(vals[e]), fill=tint(cols[r], 0.18) if on else CELL,
                      outline=cols[r] if on else MUTED, bold=on)

    def bar(p, y, scale_to, show_alloc=False, bh=34):
        W = 584.0
        sc = W / scale_to
        x = 28.0
        for e in range(E):
            w = PAD[e] * sc
            if PAD[e] == 0:
                continue
            wr = M[e] * sc
            if wr > 0.4:
                p.rect(x, y, wr, bh, fill=tint(BLUE, 0.35))
            if w - wr > 0.4:
                p.rect(x + wr, y, w - wr, bh, fill=tint(ROSE, 0.22))
            p.rect(x, y, w, bh, outline=MUTED, width=1.0)
            p.text(x + w / 2, y - 9, "e%d" % e, 13, bold=True, anchor="mm")
            x += w
        if show_alloc:
            x2 = 28 + MALLOC * sc
            ay = y + bh + 12
            p.rect(28, ay, MALLOC * sc, 24, fill=tint(ROSE, 0.10), outline=ROSE, width=1.0)
            p.rect(28, ay, MPOST * sc, 24, fill=tint(BLUE, 0.14), outline=BLUE, width=1.0)
            p.text(28 + MPOST * sc / 2, ay + 12, "M_post_pad = %s (12 tiles)" % fmt(MPOST), 13, bold=True, fill=BLUE, anchor="mm")
            p.text((28 + MPOST * sc + x2) / 2, ay + 12, "M_alloc = %s" % fmt(MALLOC), 13, bold=True, fill=ROSE, anchor="mm")

    fr = []
    p = Panel(TT, ["Pass 1: count how many of the R = T·K = 1,024 assignments go to each", "expert. m_e = expert_counts[e]."])
    table(p, 1)
    fr.append((p, 2400))
    p = Panel(TT, ["Pass 2a: the exclusive prefix sum gives each expert's first row, offs[e].", "The last expert ends at row 1,024 = R."])
    table(p, 2)
    fr.append((p, 2400))
    p = Panel(TT, ["Pass 2b: round each count up to a multiple of tile_M = 128. Expert 1 (0 rows)", "launches no tile; expert 6 (3 rows) grows to 128."])
    table(p, 3)
    fr.append((p, 2800))
    p = Panel(TT, ["The exclusive prefix sum of the padded counts is offs_padded.", "M_post_pad = 1,536 rows = 12 tiles of 128 (+50.0% over R)."])
    table(p, 4)
    fr.append((p, 2600))
    p = Panel(TT, ["Pass 3: scatter writes valid tokens (blue) and fills 512 pad slots (rose)", "with sentinel R = 1,024 across the 12 active tiles."])
    table(p, 4, compact=True)
    bar(p, 206, MPOST, show_alloc=False, bh=34)
    p.text(28, 256, "sorted_token_ids: %s slots = %s real (blue) + %s sentinel R (rose)" % (fmt(MPOST), fmt(R), fmt(MPOST - R)), 13, fill=MUTED)
    fr.append((p, 3000))
    p = Panel(TT, ["CUDA Graph static sizing: M_alloc = T·K + E·(tile_M − 1) = 1,024 + 8 × 127 = 2,040.", "Slots [0..1,536) hold active tiles; [1,536..2,040) stay sentinel R (tile -1)."])
    table(p, 4, compact=True)
    bar(p, 204, MALLOC, show_alloc=True, bh=30)
    fr.append((p, 3600))
    return fr


def grouped_tiles():
    TT = "Grouped GEMM: the tile list of the same 8 experts"
    ntile = [p // TILE for p in PAD]
    tiles = []
    for e in range(E):
        for j in range(ntile[e]):
            tiles.append((e, min(TILE, M[e] - TILE * j)))
    assert ntile == [3, 0, 1, 1, 1, 4, 1, 1] and len(tiles) == 12
    assert sum(t[1] for t in tiles) == R
    X0, W, P = 28, 46, 48
    Y0, H = 120, 110

    def draw(p, filled=False, hi=None, show_all_counts=False):
        p.text(14, 58, "expert_ids[τ], one tile of 128 rows per entry  (expert e1: m_1 = 0 -> 0 tiles)", 13, fill=MUTED)
        for t, (e, real) in enumerate(tiles):
            x = X0 + t * P
            on = hi is None or e == hi
            p.rect(x, Y0, W, H, fill=WHITE, outline=MUTED if on else GRID, width=1.2)
            if filled:
                h = H * real / TILE
                if h > 0.4:
                    p.rect(x, Y0 + H - h, W, h, fill=tint(BLUE, 0.35) if on else tint(BLUE, 0.1))
                if H - h > 0.4:
                    p.rect(x, Y0, W, H - h, fill=tint(ROSE, 0.22) if on else CELL)
                p.rect(x, Y0, W, H, outline=MUTED if on else GRID, width=1.2)
            p.text(x + W / 2, Y0 - 12, "e%d" % e, 13, bold=on, fill=TEXT if on else MUTED, anchor="mm")
            p.text(x + W / 2, Y0 + H + 14, str(t), 13, fill=MUTED, anchor="mm")
            if filled and ((on and hi is not None) or show_all_counts):
                p.text(x + W / 2, Y0 + H / 2, str(real), 13, bold=True, anchor="mm")
        p.text(14, Y0 + H + 36, "tile index τ   (blue = valid rows, rose = sentinel R pad rows)", 13, fill=MUTED)

    fr = []
    p = Panel(TT, ["After padding, expert e owns ceil(m_e/128) tiles: 3, 0, 1, 1, 1, 4, 1, 1.", "expert_ids[τ] names the expert of tile τ; 12 tiles in all."])
    draw(p)
    fr.append((p, 2600))
    p = Panel(TT, ["Blue = real rows of the tile, rose = sentinel R rows. Only the last tile of", "an expert can be partly empty."])
    draw(p, filled=True, show_all_counts=True)
    fr.append((p, 2600))
    p = Panel(TT, ["Expert 0 (m = 310): tiles 0 and 1 are full, tile 2 holds the last 54 rows."])
    draw(p, True, 0)
    fr.append((p, 2600))
    p = Panel(TT, ["Expert 6 (m = 3): one tile that carries 3 real rows and 125 sentinel R rows."])
    draw(p, True, 6)
    fr.append((p, 2600))
    p = Panel(TT, ["Expert 1 (m = 0) has no tile at all: no work is launched for it."])
    draw(p, True, 1)
    fr.append((p, 2400))
    p = Panel(TT, ["12 tiles × 128 = 1,536 rows (1,024 real blue + 512 sentinel R rose, +50.0%).", "Persistent grouped GEMM walks expert_ids[0..11]; tiles 12..14 hold -1 and exit."])
    draw(p, True, show_all_counts=True)
    fr.append((p, 3400))
    return fr


if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    save_all(out, "ch15-moe-permute", moe_permute(), [5])
    save_all(out, "ch15-grouped-tiles", grouped_tiles(), [5])
