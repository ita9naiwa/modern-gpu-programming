#!/usr/bin/env python3
"""make_ch05_layout_gifs.py -- New Ch 02 (old ch05) layout step-through GIFs & lab stand-in.

  python3 scripts/make_ch05_layout_gifs.py [--out-dir DIR] [--frames-dir DIR]

Writes deterministically:
  - web/ch05-fig02.gif        + figures/ch05-fig02.{png,pdf} (2-panel static: (4,2):(2,8) holes + ((2,2),3):((1,6),2) i=7->9)
  - web/ch05-composition.gif  + figures/ch05-composition.{png,pdf}
  - web/ch05-logical-divide.gif + figures/ch05-logical-divide.{png,pdf}
  - figures/ch05-fig07.{svg,png,pdf} (static stand-in of CuTe Layout Playground)
"""
import argparse
from gif_common import *


# ---- a minimal CuTe layout: shape and stride are nested tuples of ints
def size(s):
    return s if isinstance(s, int) else __import__("math").prod(size(x) for x in s)


def idx2crd(i, s):
    """colex unpacking of the 1-D index i on shape s (hierarchical: top level first, then inside)"""
    if isinstance(s, int):
        return i
    out, rest = [], i
    for k, m in enumerate(s):
        n = size(m)
        c = rest if k == len(s) - 1 else rest % n
        rest = rest // n if k < len(s) - 1 else rest
        out.append(idx2crd(c, m))
    return tuple(out)


def dot(c, d):
    if isinstance(c, int):
        return c * d
    return sum(dot(a, b) for a, b in zip(c, d))


def L(i, shape, stride):
    if isinstance(i, int):
        i = idx2crd(i, shape)
    return dot(i, stride)


# ======================================================================= composition
A_SH, A_ST = (6, 2), (8, 2)
B_SH, B_ST = (4, 3), (3, 1)
R_SH, R_ST = ((2, 2), 3), ((24, 2), 8)
A_OFF = [L(j, A_SH, A_ST) for j in range(12)]
B_VAL = [L(i, B_SH, B_ST) for i in range(12)]
R_VAL = [A_OFF[b] for b in B_VAL]
# the two rows of the chapter's table
assert A_OFF == [0, 8, 16, 24, 32, 40, 2, 10, 18, 26, 34, 42]
assert B_VAL == [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
assert R_VAL == [0, 24, 2, 26, 8, 32, 10, 34, 16, 40, 18, 42]
assert [L(i, R_SH, R_ST) for i in range(12)] == R_VAL      # ((2,2),3):((24,2),8) is A o B


def comp_frame(i):
    """i = 0..11 evaluates one coordinate; i = 12 shows the finished layout"""
    p = Panel()
    p.text(14, 8, "Composition: (6,2):(8,2) ∘ (4,3):(3,1)", 19, bold=True)
    cw = 40
    ax, ay = 30, 86
    bx, by = 400, 74
    p.text(ax, ay - 8, "A = (6,2):(8,2)", 15, fill=BLUE, bold=True, anchor="lb")
    p.text(bx, by - 8, "B = (4,3):(3,1)", 15, fill=AMBER, bold=True, anchor="lb")
    cur = i if i < 12 else None
    j = B_VAL[cur] if cur is not None else None
    for jj in range(12):                      # A, colex: j = a + 6 b, drawn 6 wide
        a, b = jj % 6, jj // 6
        on = jj == j
        p.rect(ax + a * cw, ay + b * cw, cw, cw, fill=tint(BLUE, 0.4) if on else CELL, outline=ROSE if on else MUTED,
               width=2.2 if on else 0.8)
        p.text(ax + a * cw + cw / 2, ay + b * cw + cw / 2, str(A_OFF[jj]), 15, bold=on, fill=TEXT, anchor="mm")
    p.text(ax + 3 * cw, ay + 2 * cw + 5, "offset A(j), cell j = a + 6b", 14, fill=MUTED, anchor="ma")
    for ii in range(12):                      # B, colex: i = m + 4 n, drawn 4 wide
        m, n = ii % 4, ii // 4
        on = ii == cur
        p.rect(bx + m * cw, by + n * cw, cw, cw, fill=tint(AMBER, 0.4) if on else CELL, outline=ROSE if on else MUTED,
               width=2.2 if on else 0.8)
        p.text(bx + m * cw + cw / 2, by + n * cw + cw / 2, str(B_VAL[ii]), 15, bold=on, anchor="mm")
    p.text(bx + 2 * cw, by + 3 * cw + 5, "j = B(i), cell i = m + 4n", 14, fill=MUTED, anchor="ma")
    if cur is not None:
        m, n = cur % 4, cur // 4
        a, b = j % 6, j // 6
        p.arrow(bx - 4, by + n * cw + cw / 2, ax + 6 * cw + 6, ay + b * cw + cw / 2, ROSE, 1.6)
    # result strip
    sx, sy, sw = 20, 232, 50
    p.text(sx, sy - 8, "R(i) = A(B(i))", 15, bold=True, anchor="lb")
    for ii in range(12):
        shown = cur is not None and ii <= cur or cur is None
        on = ii == cur
        p.rect(sx + ii * sw, sy, sw, 34, fill=tint(ROSE, 0.3) if on else (CELL if shown else WHITE),
               outline=ROSE if on else MUTED, width=2.0 if on else 0.8)
        p.text(sx + ii * sw + sw / 2, sy + 17, str(R_VAL[ii]) if shown else "", 15, bold=on, anchor="mm")
        p.text(sx + ii * sw + sw / 2, sy + 44, str(ii), 14, fill=MUTED, anchor="ma")
    if cur is not None:
        m, n = cur % 4, cur // 4
        cap = ["i = %d  →  coordinate (%d,%d), B = 3·%d + %d = %d,  A(%d) = %d" % (cur, m, n, m, n, j, j, R_VAL[cur]),
               "B picks the cell; A turns it into an offset."]
        if cur == 11:
            cap[1] = "All 12 values: next, one layout that gives all of them."
    else:
        cap = ["A ∘ B = ((2,2),3):((24,2),8): the 12 values above as one layout,",
               "e.g. i = 3 → ((1,1),0) → 24 + 2 = 26 = A(B(3)).  B sets the shape, A the offsets."]
        assert L(3, R_SH, R_ST) == 26 == 1 * 24 + 1 * 2 + 0 * 8
    p.text(14, 316, cap[0], 14)
    p.text(14, 336, cap[1], 14, fill=MUTED)
    return p


# ======================================================================= logical_divide
D_SH, D_ST = (4, 8), (1, 4)
T_SH, T_ST = ((2, 2), (4, 2)), ((1, 2), (4, 16))      # logical_divide(A, (2:1, 4:1)), as printed in the chapter


def tile_cells(c, d):
    """offsets of tile (c, d): all coordinates ((a,c),(b,d)) of the divided layout"""
    return sorted(L(((a, c), (b, d)), T_SH, T_ST) for a in range(2) for b in range(4))


assert tile_cells(0, 0) == [0, 1, 4, 5, 8, 9, 12, 13]
assert tile_cells(0, 1) == [16, 17, 20, 21, 24, 25, 28, 29]
assert tile_cells(1, 0) == [2, 3, 6, 7, 10, 11, 14, 15]
assert tile_cells(1, 1) == [18, 19, 22, 23, 26, 27, 30, 31]
assert all(2 * c + 16 * d == min(tile_cells(c, d)) for c in range(2) for d in range(2))
assert sorted(sum((tile_cells(c, d) for c in range(2) for d in range(2)), [])) == list(range(32))   # covers 0..31 once
TILE_ORDER = [(0, 0), (0, 1), (1, 0), (1, 1)]            # the order of the chapter's table


def div_frame(step):
    p = Panel()
    p.text(14, 8, "logical_divide: (4,8):(1,4) by the tiler (2:1, 4:1)", 19, bold=True)
    cw, ch = 52, 46
    ox, oy = 112, 52
    cellpos = lambda off: (ox + (off // 4) * cw, oy + (off % 4) * ch)    # offset = r + 4 c
    tile_of = {}
    for c in range(2):
        for d in range(2):
            for off in tile_cells(c, d):
                tile_of[off] = (c, d)
    for off in range(32):
        x, y = cellpos(off)
        fill, ol, w = CELL, MUTED, 0.8
        if step == 1:                                   # mode 0: row pairs
            c = (off % 4) // 2
            fill = tint(BLUE, 0.28) if c == 0 else tint(AMBER, 0.28)
        elif step == 2:                                 # mode 1: column groups
            d = (off // 4) // 4
            fill = tint(BLUE, 0.28) if d == 0 else tint(AMBER, 0.28)
        elif 3 <= step <= 6:
            if tile_of[off] == TILE_ORDER[step - 3]:
                fill, ol, w = tint(BLUE, 0.4), ROSE, 2.0
        elif step == 7:
            c, d = tile_of[off]
            fill = tint(BLUE, 0.28) if (c + d) % 2 == 0 else tint(AMBER, 0.28)
        p.rect(x, y, cw, ch, fill=fill, outline=ol, width=w)
        p.text(x + cw / 2, y + ch / 2, str(off), 15, anchor="mm")
    p.text(ox - 8, oy + 2 * ch, "row r", 14, fill=MUTED, anchor="rm")
    p.text(ox + 4 * cw, oy + 4 * ch + 4, "column c  (offset = r + 4c)", 14, fill=MUTED, anchor="ma")
    if step == 7:       # tile borders
        for c in range(2):
            for d in range(2):
                p.rect(ox + 4 * d * cw, oy + 2 * c * ch, 4 * cw, 2 * ch, outline=TEXT, width=1.8)
    if 3 <= step <= 6:
        c, d = TILE_ORDER[step - 3]
        offs = tile_cells(c, d)
        cap = ["rest (c,d) = (%d,%d): tile start 2c + 16d = %d, its 8 offsets" % (c, d, 2 * c + 16 * d),
               ", ".join(map(str, offs))]
    elif step == 0:
        cap = ["A = (4,8):(1,4): a 4×8 column-major matrix, offset r + 4c covers 0..31 once.",
               "Tile it into 2×4 tiles."]
    elif step == 1:
        cap = ["Rows: 4:1 divided by 2:1 uses complement(2:1, 4) = 2:2,  giving (2,2):(1,2):",
               "2 rows inside a tile, rest c picks the row pair (rows 2c, 2c+1)."]
    elif step == 2:
        cap = ["Columns: 8:4 divided by 4:1 uses complement(4:1, 8) = 2:4,  giving (4,2):(4,16):",
               "4 columns inside a tile, rest d picks the column group (columns 4d..4d+3)."]
    else:
        cap = ["((2,2),(4,2)):((1,2),(4,16)): four tiles of 8 cells, starts 0, 2, 16, 18.",
               "Divide moves no data; it only renames the coordinates."]
    p.text(14, 316, cap[0], 14)
    p.text(14, 336, cap[1], 14, fill=MUTED if step in (0, 1, 2, 7) else TEXT)
    return p



# ======================================================================= ch05-fig02: flat holes vs hierarchical
FA_SH, FA_ST = (4, 2), (2, 8)
FB_SH, FB_ST = ((2, 2), 3), ((1, 6), 2)
FA_OFF = [L(i, FA_SH, FA_ST) for i in range(8)]
FB_OFF = [L(i, FB_SH, FB_ST) for i in range(12)]
assert FA_OFF == [0, 2, 4, 6, 8, 10, 12, 14]
assert FB_OFF == [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
assert idx2crd(7, FB_SH) == ((1, 1), 1) and FB_OFF[7] == 9


def fig02_panel_a(cur):
    """(a) Flat layout with holes: A = (4, 2):(2, 8), size = 8, cosize = 15 (7 odd holes)."""
    p = Panel()
    p.text(14, 8, "(a) Flat layout with holes: A = (4, 2):(2, 8)  [size 8, cosize 15]", 17, bold=True)
    gx, gy, cw, ch = 66, 58, 72, 36
    p.text(gx + cw / 2, gy - 16, "n=0", 14, fill=MUTED, mono=True, anchor="ma")
    p.text(gx + 1.5 * cw, gy - 16, "n=1", 14, fill=MUTED, mono=True, anchor="ma")
    for ii in range(8):
        m, n = ii % 4, ii // 4
        on = ii == cur
        x, y = gx + n * cw, gy + m * ch
        if n == 0:
            p.text(gx - 8, y + ch / 2, f"m={m}", 14, fill=MUTED, mono=True, anchor="rm")
        p.rect(x, y, cw, ch, fill=tint(BLUE, 0.35) if on else CELL, outline=ROSE if on else MUTED, width=2.0 if on else 0.8)
        p.text(x + 5, y + 3, f"i={ii}", 14, fill=MUTED, mono=True)
        p.text(x + cw - 8, y + ch / 2 + 2, str(FA_OFF[ii]), 16, bold=True, fill=ROSE if on else TEXT, mono=True, anchor="rm")

    # Formula callout box on right
    m, n = cur % 4, cur // 4
    off = FA_OFF[cur]
    rx = 236
    p.rect(rx, 58, 388, 132, fill=CELL, outline=GRID, width=1.0)
    p.text(rx + 12, 68, f"1. Input index:      i = {cur}", 14, bold=True, mono=True)
    p.text(rx + 12, 94, f"2. Colex idx2crd:    ({cur}%4, {cur}//4) = ({m}, {n})", 14, fill=BLUE, bold=True, mono=True)
    p.text(rx + 12, 120, f"3. Inner product:    {m}·2 + {n}·8 = {off}", 14, fill=AMBER, bold=True, mono=True)
    p.text(rx + 12, 152, "cosize = 1 + 3·2 + 1·8 = 15  (7 odd holes)", 14, fill=MUTED)

    # 1D memory strip [0..14]
    sx, sy, sw = 20, 232, 40
    p.text(sx, sy - 20, "1-D physical memory [0..14]  (rose dashed = 7 odd holes unhit by A)", 14, fill=MUTED)
    inv_a = {FA_OFF[k]: k for k in range(8)}
    for o in range(15):
        hit = o in inv_a
        on = o == off
        fill = tint(ROSE, 0.28) if on else (tint(BLUE, 0.16) if hit else WHITE)
        ol = ROSE if (on or not hit) else MUTED
        p.rect(sx + o * sw, sy, sw - 2, 42, fill=fill, outline=ol, width=2.0 if on else 0.9)
        p.text(sx + o * sw + (sw - 2) / 2, sy + 12, str(o), 14, bold=hit, fill=TEXT if hit else ROSE, mono=True, anchor="mm")
        sub = f"i{inv_a[o]}" if hit else "hole"
        p.text(sx + o * sw + (sw - 2) / 2, sy + 30, sub, 14, fill=MUTED if hit else ROSE, mono=True, anchor="mm")
    p.text(14, 304, f"A = (4,2):(2,8) at i = {cur} → ({m},{n}) → offset {off}  (even 0..14 hit; odd 1..13 holes).", 13)
    p.text(14, 326, "size(A) = 8 < cosize(A) = 15: injective, not compact.", 13, fill=MUTED)
    return p


def fig02_panel_b(cur):
    """(b) Hierarchical layout: B = ((2,2), 3):((1,6), 2), size = 12, cosize = 12."""
    p = Panel()
    p.text(14, 8, "(b) Hierarchical layout: B = ((2,2), 3):((1,6), 2)  [size 12, cosize 12]", 15.2, bold=True)
    gx, gy, cw, ch = 78, 56, 74, 34
    for col_n in range(3):
        p.text(gx + (col_n + 0.5) * cw, gy - 16, f"n={col_n}", 14, fill=MUTED, mono=True, anchor="ma")
    for ii in range(12):
        r_top, c_top = ii % 4, ii // 4
        c0, c1 = r_top % 2, r_top // 2
        on = ii == cur
        x, y = gx + c_top * cw, gy + r_top * ch
        if c_top == 0:
            p.text(gx - 8, y + ch / 2, f"({c0},{c1})", 14, fill=MUTED, mono=True, anchor="rm")
        p.rect(x, y, cw, ch, fill=tint(GREEN, 0.32) if on else CELL, outline=ROSE if on else MUTED, width=2.0 if on else 0.8)
        p.text(x + 5, y + 3, f"i={ii}", 14, fill=MUTED, mono=True)
        p.text(x + cw - 7, y + ch / 2 + 2, str(FB_OFF[ii]), 16, bold=True, fill=ROSE if on else TEXT, mono=True, anchor="rm")

    crd = idx2crd(cur, FB_SH)
    (c0, c1), c2 = crd
    off = FB_OFF[cur]
    rx = 314
    p.rect(rx, 56, 312, 136, fill=CELL, outline=GRID, width=1.0)
    p.text(rx + 10, 66, f"1. Top split (size 4): {cur} → ({cur%4}, {cur//4})", 14, bold=True, mono=True)
    p.text(rx + 10, 92, f"2. Inner (2,2):       {cur%4} → ({c0}, {c1})", 14, fill=BLUE, bold=True, mono=True)
    p.text(rx + 10, 118, f"3. Nested coord:      (({c0},{c1}), {c2})", 14, fill=GREEN, bold=True, mono=True)
    p.text(rx + 10, 146, f"4. Offset: {c0}·1 + {c1}·6 + {c2}·2 = {off}", 14, fill=AMBER, bold=True, mono=True)

    sx, sy, sw = 20, 232, 50
    p.text(sx, sy - 20, "1-D physical memory [0..11]  (every offset hit once: compact bijection)", 14, fill=MUTED)
    inv_b = {FB_OFF[k]: k for k in range(12)}
    for o in range(12):
        on = o == off
        p.rect(sx + o * sw, sy, sw - 2, 42, fill=tint(ROSE, 0.28) if on else tint(GREEN, 0.16), outline=ROSE if on else MUTED, width=2.0 if on else 0.9)
        p.text(sx + o * sw + (sw - 2) / 2, sy + 12, str(o), 14, bold=True, mono=True, anchor="mm")
        p.text(sx + o * sw + (sw - 2) / 2, sy + 30, f"i{inv_b[o]}", 14, fill=MUTED, mono=True, anchor="mm")
    p.text(14, 304, f"B = ((2,2),3):((1,6),2) at i = {cur} → (({c0},{c1}),{c2}) → 1·{c0} + 6·{c1} + 2·{c2} = {off}.", 14)
    p.text(14, 326, "size(B) = cosize(B) = 12 (0 holes): hierarchical strides permute 0..11 cleanly.", 14, fill=MUTED)
    return p


def write_fig07_static(out_dir):
    """Static stand-in SVG + PNG + PDF for web/ch05-fig07.html (CuTe Layout Playground)."""
    p = Panel()
    p.text(14, 8, "CuTe Layout Playground — zipped_divide((8,24):(1,8), (4:1, 8:1))", 16.2, bold=True)
    p.text(14, 32, "Result R = ((4,8),(2,3)):((1,8),(4,64)) · size 192 · cosize 192 · 0 holes", 12.6, fill=BLUE, bold=True, mono=True)
    # Draw 8x24 matrix split into 2x3 = 6 tiles of 4x8
    ox, oy, cw, ch = 16, 60, 25.4, 22
    tile_cols = [BLUE, AMBER, GREEN, ROSE, BLUE, AMBER]
    for r in range(8):
        for c in range(24):
            off = r + 8 * c
            tm, tn = r // 4, c // 8
            t_id = tm + 2 * tn
            col = tile_cols[t_id]
            is_hi = (r == 7 and c == 23)
            p.rect(
                ox + c * cw,
                oy + r * ch,
                cw,
                ch,
                fill=tint(ROSE, 0.40) if is_hi else tint(col, 0.18 if (tm + tn) % 2 == 0 else 0.30),
                outline=ROSE if is_hi else MUTED,
                width=2.0 if is_hi else 0.6,
            )
            p.text(ox + c * cw + cw / 2, oy + r * ch + ch / 2, str(off), 9.6, bold=is_hi, fill=TEXT, mono=True, anchor="mm")
    for tm in range(2):
        for tn in range(3):
            p.rect(ox + tn * 8 * cw, oy + tm * 4 * ch, 8 * cw, 4 * ch, outline=TEXT, width=1.6)

    p.rect(18, 246, 600, 62, fill=CELL, outline=GRID, width=1.0)
    p.text(28, 254, "Selected index i = 191  →  tile_elem = (3, 7), tile_coord = (1, 2)", 14, bold=True, mono=True)
    p.text(28, 280, "Offset = 3·1 + 7·8 + 1·4 + 2·64 = 3 + 56 + 4 + 128 = 191  (= A(7, 23))", 14, fill=GREEN, bold=True, mono=True)
    p.text(14, 326, "Browser lab evaluates colex, coalesce, composition, complement, divide & TV-Layouts.", 12.8, fill=MUTED)

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    im_png = p.im.resize((1280, 728), Image.LANCZOS)
    im_png.save(os.path.join(fig_dir, "ch05-fig07.png"), optimize=True)
    im_png.save(
        os.path.join(fig_dir, "ch05-fig07.pdf"),
        "PDF",
        resolution=1280 / 5.75,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )
    # Clean vector SVG summary matching figures/manifest.json ('figures/ch05-fig07.svg')
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 280" role="img" aria-label="CuTe Layout Playground default zipped_divide state" style="background:#ffffff;color:#111827;font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',sans-serif;">',
        '  <rect x="8" y="8" width="744" height="264" rx="8" fill="#f8fafc" stroke="#dfe1e6"/>',
        '  <text x="22" y="32" font-size="14" font-weight="700">CuTe Layout Playground — zipped_divide((8,24):(1,8), (4:1, 8:1)) = ((4,8),(2,3)):((1,8),(4,64))</text>',
        '  <text x="22" y="54" font-size="12" fill="#2563eb" font-family="monospace">size = 192 · cosize = 192 · 0 holes · injective · selected i = 191 → ((3,7),(1,2)) → offset 191</text>',
    ]
    tcols = ["#dbeafe", "#d1fae5", "#fef3c7", "#ede9fe", "#dbeafe", "#d1fae5"]
    for r in range(8):
        for c in range(24):
            off = r + 8 * c
            tid = (r // 4) + 2 * (c // 8)
            fill = "#fecdd3" if off == 191 else tcols[tid]
            x, y = 22 + c * 29, 68 + r * 20
            svg_lines.append(f'  <rect x="{x}" y="{y}" width="28" height="19" fill="{fill}" stroke="#cbd5e1" stroke-width="0.6"/>')
            svg_lines.append(f'  <text x="{x+14}" y="{y+13}" text-anchor="middle" font-size="9.5" font-family="monospace">{off}</text>')
    for tm in range(2):
        for tn in range(3):
            svg_lines.append(f'  <rect x="{22+tn*232}" y="{68+tm*80}" width="232" height="80" fill="none" stroke="#111827" stroke-width="1.5"/>')
    svg_lines.append('  <text x="22" y="252" font-size="11.5" fill="#475569" font-family="monospace">Tiles (0,0)->0, (1,0)->4, (0,1)->64, (1,1)->68, (0,2)->128, (1,2)->132  |  Z((3,7),(1,2)) = 191 = A(7,23)</text>')
    svg_lines.append('</svg>\n')
    with open(os.path.join(fig_dir, "ch05-fig07.svg"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg_lines))
    print("ch05-fig07 static stand-in: wrote figures/ch05-fig07.{svg,png,pdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    f02 = [fig02_panel_a(i) for i in (0, 1, 4, 5, 7)] + [fig02_panel_b(i) for i in (0, 2, 5, 7, 11)]
    # keys = [3, 8] stacks (a) Layout A at i=5->10 (with 7 holes) and (b) Layout B at i=7->((1,1),1)->9!
    write_all("ch05-fig02", f02, [3, 8], a.out_dir, hold_ms=1100, last_ms=3000, frames_dir=a.frames_dir)
    comp = [comp_frame(i) for i in range(13)]
    write_all("ch05-composition", comp, [3, 12], a.out_dir, hold_ms=1000, last_ms=3000, frames_dir=a.frames_dir)
    div = [div_frame(s) for s in range(8)]
    write_all("ch05-logical-divide", div, [3, 7], a.out_dir, hold_ms=1300, last_ms=3000, frames_dir=a.frames_dir)
    write_fig07_static(a.out_dir)


if __name__ == "__main__":
    main()
