#!/usr/bin/env python3
"""make_ch06_bank_gifs.py -- ch06 bank-conflict step-throughs.

  python3 scripts/make_ch06_bank_gifs.py [--out-dir DIR] [--frames-dir DIR]

Writes web/ch06-{bank-toy,ldmatrix-phases,fig04}.gif and figures/ch06-{bank-toy,ldmatrix-phases,fig04}.{png,pdf}.
  bank-toy         chapters/ch06.tex section "Row vs column access": 4 banks, 4x4 float tile, pitch 4 and pitch 5
                   (word = pitch*r + c, bank = word mod 4), then the 32x32 table for column c = 5.
  ldmatrix-phases  section "ldmatrix / stmatrix": lane row offsets (k0 = 0, row pitch 64 half = 128 B),
                   bank = (byte address / 4) mod 32, make_swizzle(3, 3, 3) = off ^ ((off & 0b111000000) >> 3).
  fig04            section 7: 8x8 16 B chunk physical bank layout without swizzle (k0 -> 8-way in banks 0..3)
                   vs with make_swizzle(3, 3, 3) (k0 -> main diagonal chunks 0..7 across all 32 banks, 1 wavefront).
All numbers are computed from those formulas and asserted against the values in the chapter. Deterministic.
"""
import argparse
from gif_common import *

# ======================================================================= bank toy
NB = 4


def toy_frame(step):
    p = Panel()
    pitch = 5 if step >= 4 else 4
    titles = {0: "4 banks, a 4×4 float tile, pitch 4", 1: "Row read: lanes take c = 0..3 of row r = 1",
              2: "Column read: lanes take r = 0..3 of column c = 2", 3: "Column read: 4 lanes serialize at bank 2",
              4: "Pad each row by one cell: pitch 5", 5: "Column c = 2 again, pitch 5", 6: "The same at 32×32, column c = 5"}
    p.text(14, 8, titles[step], 19, bold=True)
    wx, wy, bw, bh = 70, 78, 64, 40
    nrows = 5 if pitch == 5 else 4
    if step == 6:
        return table_frame(p)
    for b in range(NB):
        p.text(wx + b * bw + bw / 2, wy - 8, "bank %d" % b, 14, bold=True, anchor="mb")
    words = {}          # word -> (r, c) for data cells
    for r in range(4):
        for c in range(4):
            words[pitch * r + c] = (r, c)
    sel = set()
    if step == 1:
        sel = {pitch * 1 + c for c in range(4)}
    elif step in (2, 3):
        sel = {pitch * r + 2 for r in range(4)}
    elif step == 5:
        sel = {pitch * r + 2 for r in range(4)}
    for w in range(nrows * NB):
        x, y = wx + (w % NB) * bw, wy + (w // NB) * bh
        data = w in words
        on = w in sel
        p.rect(x, y, bw, bh, fill=tint(ROSE, 0.3) if on else (tint(BLUE, 0.12) if data else CELL),
               outline=ROSE if on else MUTED, width=2.0 if on else 0.8)
        p.text(x + bw / 2, y + bh / 2, str(w) if data else "pad", 15, bold=on, fill=TEXT if data else MUTED, anchor="mm")
    p.text(wx - 6, wy + nrows * bh / 2, "word w", 14, fill=MUTED, anchor="rm")
    # right side: what the lanes read and how many wavefronts it takes
    rx = 350
    if step == 0:
        cap = ["Word number w = 4r + c, bank = w mod 4 = c.",
               "Each bank serves one 4 B word per wavefront (16 B across 4 banks)."]
    elif step == 1:
        banks = [w % NB for w in sorted(sel)]
        assert banks == [0, 1, 2, 3]
        p.text(rx, 90, "words 4, 5, 6, 7", 15, bold=True)
        p.text(rx, 112, "banks 0, 1, 2, 3", 15)
        p.text(rx, 140, "four different banks:", 14, fill=MUTED)
        p.text(rx, 160, "1 wavefront", 17, bold=True, fill=BLUE)
        cap = ["Reading one row (r fixed) gives c = 0, 1, 2, 3: four different banks.", ""]
    elif step in (2, 3):
        ws = sorted(sel)
        assert ws == [2, 6, 10, 14] and {w % NB for w in ws} == {2}
        p.text(rx, 90, "words 2, 6, 10, 14", 15, bold=True)
        p.text(rx, 112, "all in bank 2", 15, fill=ROSE, bold=True)
        if step == 3:
            for k in range(4):
                p.rect(rx + k * 68, 150, 62, 28, fill=tint(ROSE, 0.3), outline=ROSE, width=1.2)
                p.text(rx + k * 68 + 31, 164, "lane %d" % k, 14, anchor="mm")
                p.text(rx + k * 68 + 31, 188, "wf %d" % (k + 1), 14, fill=MUTED, anchor="ma")
            p.text(rx, 222, "4 wavefronts", 17, bold=True, fill=ROSE)
        cap = ["Reading one column (c = 2 fixed) gives words 2, 6, 10 and 14.",
               "All four words map to bank 2, serializing into 4 wavefronts." if step == 3 else ""]
    elif step == 4:
        p.text(rx, 90, "word = 5r + c", 15, bold=True)
        p.text(rx, 112, "bank = (5r + c) mod 4", 15)
        p.text(rx, 134, "       = (r + c) mod 4", 15)
        cap = ["Row pitch is now 5 words: one empty cell at the end of each row.",
               "The empty cell pushes each row one step over."]
    else:
        ws = sorted(sel)
        banks = [w % NB for w in [pitch * r + 2 for r in range(4)]]
        assert ws == [2, 7, 12, 17] and banks == [2, 3, 0, 1]
        p.text(rx, 90, "words 2, 7, 12, 17", 15, bold=True)
        p.text(rx, 112, "banks 2, 3, 0, 1", 15, bold=True)
        p.text(rx, 140, "four different banks:", 14, fill=MUTED)
        p.text(rx, 160, "1 wavefront", 17, bold=True, fill=BLUE)
        cap = ["For c = 2, rows 0 to 3 now give banks 2, 3, 0 and 1.",
               "The same column now hits 4 distinct banks in 1 wavefront."]
    p.text(14, 316, cap[0], 14)
    p.text(14, 336, cap[1], 14, fill=MUTED)
    return p


# the table of the chapter: bank of row r for column c = 5, 32 lanes
def bank32(r, c=5):
    return (32 * r + c) % 32


def bank33(r, c=5):
    return (33 * r + c) % 32


def swz(r, c=5):
    return c ^ r            # make_swizzle(5, 0, 5) on the 32x32 tile: bank = c xor r


assert [bank32(r) for r in range(8)] == [5] * 8 and bank32(31) == 5
assert [bank33(r) for r in range(8)] == [5, 6, 7, 8, 9, 10, 11, 12] and bank33(31) == 4
assert [swz(r) for r in range(8)] == [5, 4, 7, 6, 1, 0, 3, 2] and swz(31) == 26
assert len({bank32(r) for r in range(32)}) == 1 and len({bank33(r) for r in range(32)}) == 32 and len({swz(r) for r in range(32)}) == 32


def table_frame(p):
    cols = [("Pitch 32", bank32, ROSE, "32-way"), ("Pitch 33 (padding)", bank33, BLUE, "1-way"),
            ("make_swizzle(5, 0, 5)", swz, GREEN, "1-way")]
    p.text(14, 40, "Bank of row r (= lane r), column c = 5, 32 lanes", 15, fill=MUTED)
    x0, y0 = 40, 70
    p.text(x0, y0, "row r", 14, bold=True)
    rows = list(range(8)) + [31]
    for k, (nm, f, col, deg) in enumerate(cols):
        x = x0 + [90, 230, 410][k]
        p.text(x, y0, nm, 14, bold=True, fill=col)
        for n, r in enumerate(rows):
            y = y0 + 24 + n * 20
            if k == 0:
                p.text(x0, y, str(r) if r < 8 else "31", 14)
            p.text(x, y, str(f(r)), 14)
        p.text(x, y0 + 24 + 9 * 20 + 2, "conflict: " + deg, 14, bold=True, fill=col)
    p.text(14, 336, "Same data, same bytes: only the layout of the 32 lanes changes the cost by 32 times.", 14, fill=MUTED)
    return p


# ======================================================================= ldmatrix
def row_addr_off(lane, k0=0):
    j, i = lane >> 3, lane & 7
    r = (j & 1) * 8 + i
    c = k0 + (j >> 1) * 8
    return r * 64 + c, j, i, r, c


def swz333(off):
    return off ^ ((off & 0b111000000) >> 3)


def bank_range(off_half):
    b = off_half * 2 // 4 % 32
    return b, b + 3


assert row_addr_off(13)[0] == 832 and 832 * 2 == 1664 and bank_range(832)[0] == 0
assert swz333(832) == 872 and 872 * 2 == 1744 and bank_range(872) == (20, 23)
for j in range(4):      # without the swizzle all 8 rows of one phase hit the same four banks; with it, 8 different chunks
    offs = [row_addr_off(8 * j + i)[0] for i in range(8)]
    assert len({bank_range(o)[0] for o in offs}) == 1
    assert len({bank_range(swz333(o))[0] for o in offs}) == 8


def ld_frame(step):
    """0 intro, 1..4 matrix 0..3, 5 lane 13 trace, 6 lane 13 swizzled, 7 totals"""
    p = Panel()
    titles = {0: "ldmatrix.x4: 32 lanes, 4 matrices of 8 row addresses", 5: "Follow lane 13 (k0 = 0)",
              6: "Lane 13 with make_swizzle(3, 3, 3)", 7: "One .x4 instruction: 32 wavefronts, ideal 4"}
    p.text(14, 8, titles.get(step, "Matrix %d: lanes %d to %d" % (step - 1, 8 * (step - 1), 8 * (step - 1) + 7)), 19, bold=True)
    cw, ch = 70, 15
    ox, oy = 70, 50
    p.text(ox + cw * 0.5, oy - 4, "cols 0–7", 14, fill=MUTED, anchor="mb")
    p.text(ox + cw * 1.5, oy - 4, "8–15", 14, fill=MUTED, anchor="mb")
    rx0 = 250
    sel = {}
    if 1 <= step <= 4:
        j = step - 1
        for i in range(8):
            _, jj, ii, r, c = row_addr_off(8 * j + i)
            sel[(r, c // 8)] = 8 * j + i
    elif step in (5, 6):
        _, j, i, r, c = row_addr_off(13)
        sel[(r, c // 8)] = 13
    for r in range(16):
        for q in range(2):
            on = (r, q) in sel
            p.rect(ox + q * cw, oy + r * ch, cw, ch, fill=tint(ROSE, 0.35) if on else CELL, outline=ROSE if on else MUTED,
                   width=1.6 if on else 0.6)
    for r in (0, 7, 8, 15):
        p.text(ox - 6, oy + r * ch + ch / 2, "r%d" % r, 14, fill=MUTED, anchor="rm")
    p.text(rx0, 262, "16×16 fp16 tile,", 14, fill=MUTED)
    p.text(rx0, 280, "row pitch 128 B", 14, fill=MUTED)
    rx = 250
    if step == 0:
        cap = ["Lane l gives one row address: matrix j = l >> 3, row i = l & 7,",
               "r = (j & 1)·8 + i, c = k0 + (j >> 1)·8, element offset r·64 + c."]
        p.text(rx, 70, "lanes 0–7   → matrix 0", 15)
        p.text(rx, 94, "lanes 8–15  → matrix 1", 15)
        p.text(rx, 118, "lanes 16–23 → matrix 2", 15)
        p.text(rx, 142, "lanes 24–31 → matrix 3", 15)
        p.text(rx, 176, "each row read = 16 B", 15, fill=MUTED)
    elif 1 <= step <= 4:
        j = step - 1
        offs = [row_addr_off(8 * j + i)[0] for i in range(8)]
        lo, hi = bank_range(offs[0])
        rows = [row_addr_off(8 * j + i)[3] for i in range(8)]
        p.text(rx, 66, "rows %d to %d, cols %d–%d" % (rows[0], rows[-1], 8 * (j >> 1), 8 * (j >> 1) + 7), 15, bold=True)
        p.text(rx, 90, "offsets %d, %d, … %d" % (offs[0], offs[1], offs[-1]), 15)
        p.text(rx, 114, "all start in banks %d to %d" % (lo, hi), 15, fill=ROSE, bold=True)
        p.text(rx, 140, "8-way conflict: 8 wavefronts", 15, bold=True, fill=ROSE)
        p.text(rx, 170, "wavefronts so far: %d" % (8 * (j + 1)), 15, fill=MUTED)
        cap = ["The eight addresses are 128 B apart, so all of them start in the same four banks.", ""]
    elif step == 5:
        off, j, i, r, c = row_addr_off(13)
        p.text(rx, 66, "j = 13 >> 3 = %d,  i = 13 & 7 = %d" % (j, i), 15)
        p.text(rx, 90, "r = (1 & 1)·8 + 5 = %d,  c = 0" % r, 15)
        p.text(rx, 114, "offset = 13·64 + 0 = %d" % off, 15, bold=True)
        p.text(rx, 138, "= 1,664 B", 15)
        p.text(rx, 162, "bank = 416 mod 32 = 0", 15, bold=True, fill=ROSE)
        cap = ["Rows 0 to 7 and rows 8 to 15 all start at bank 0:", "the 8-way conflict is visible."]
    elif step == 6:
        p.text(rx, 66, "832 = 11 0100 0000b", 15)
        p.text(rx, 90, "bits 8–6 hold 101", 15)
        p.text(rx, 114, "832 ^ 40 = %d" % swz333(832), 15, bold=True)
        p.text(rx, 138, "= 1,744 B", 15)
        p.text(rx, 162, "banks 20 to 23 (chunk 5)", 15, bold=True, fill=BLUE)
        cap = ["The key in bits 8–6 moves down into bits 5–3:", "row 13 lands in chunk 5, not chunk 0."]
    else:
        p.text(rx, 70, "no fix:   8 wavefronts × 4 matrices", 15, fill=ROSE, bold=True)
        p.text(rx, 94, "          = 32 wavefronts", 15, fill=ROSE)
        p.text(rx, 130, "ideal:    1 wavefront × 4 matrices", 15, fill=BLUE, bold=True)
        p.text(rx, 154, "          = 4 wavefronts", 15, fill=BLUE)
        p.text(rx, 190, "8 rows must give 8 different", 15, fill=MUTED)
        p.text(rx, 210, "chunk numbers (addr/16) mod 8.", 15, fill=MUTED)
        cap = ["Padding (pitch 144 B) and the swizzle both meet that rule;", "without a fix the operand feed runs 8 times slower."]
    p.text(14, 316, cap[0], 14)
    p.text(14, 336, cap[1], 14, fill=MUTED)
    return p


# ======================================================================= fig04 (8x8 Latin square: unswizzled vs make_swizzle(3,3,3))
def fig04_frame(step):
    """White-paper swizzle_atom_128b visual for ch06-fig04:
       step 0: (a) Without swizzle — logical chunk k0 of rows r=0..7 all hit physical chunk 0 (banks 0..3 -> 8-way)
       step 1: (b) With make_swizzle(3, 3, 3) — phys_chunk = k ^ r places k0 along main diagonal r=0..7 (1 wavefront)
       step 2: Check logical chunk k2 — phys_chunk = 2 ^ r permutes all 8 bank groups {2,3,0,1,6,7,4,5} (1 wavefront)
       step 3: Check logical chunk k5 — phys_chunk = 5 ^ r permutes all 8 bank groups {5,4,7,6,1,0,3,2} (1 wavefront)
    """
    p = Panel()
    swizzled = step >= 1
    k_sel = 0 if step in (0, 1) else (2 if step == 2 else 5)
    if step == 0:
        title = "(a) Without swizzle · logical chunk k0 hits banks 0–3 (8-way)"
        cap = ["Row pitch = 64 FP16 = 128 B: chunk k0 of every row r = 0..7 lands in physical chunk 0.",
               "One ldmatrix phase reads 8 rows of k0 -> 8 requests collide in banks 0–3 (8 wavefronts)."]
    elif step == 1:
        title = "(b) With make_swizzle(3, 3, 3) · k0 on main diagonal (1-way)"
        cap = ["phys_chunk = k ^ r: for k = 0, row r lands at physical chunk 0 ^ r = r (main diagonal).",
               "Rows 0..7 hit chunks 0..7 (banks 0–3, 4–7, …, 28–31) -> 8 distinct groups, 1 wavefront."]
    else:
        title = "make_swizzle(3, 3, 3) · logical chunk k%d permutes 0..7 (1-way)" % k_sel
        cap = ["For k = %d, physical chunks are %d ^ r = %s." % (k_sel, k_sel, [k_sel ^ r for r in range(8)]),
               "Every logical column k0..k7 forms a permutation of all 8 four-bank groups (Latin square)."]

    p.text(14, 10, title, 16, bold=True)
    gx, gy, cw, ch = 62, 68, 44, 28
    p.text(gx - 8, gy - 4, "banks:", 11, fill=MUTED, anchor="rb")
    for p_chk in range(8):
        p.text(gx + p_chk * cw + cw / 2, gy - 18, "p%d" % p_chk, 13, bold=True, fill=TEXT, anchor="mb")
        p.text(gx + p_chk * cw + cw / 2, gy - 4, "%d–%d" % (4 * p_chk, 4 * p_chk + 3), 11, fill=MUTED, anchor="mb")
    for r in range(8):
        p.text(gx - 8, gy + r * ch + ch / 2, "r%d" % r, 14, bold=True, fill=MUTED, anchor="rm")
        for p_chk in range(8):
            # Which logical chunk k sits at physical chunk p_chk in row r?
            log_k = (p_chk ^ r) if swizzled else p_chk
            on = (log_k == k_sel)
            hi_col = GREEN if swizzled else ROSE
            fill = tint(hi_col, 0.30) if on else CELL
            outline = hi_col if on else GRID
            p.rect(gx + p_chk * cw, gy + r * ch, cw, ch, fill=fill, outline=outline, width=1.8 if on else 0.8)
            p.text(gx + p_chk * cw + cw / 2, gy + r * ch + ch / 2, "k%d" % log_k, 14,
                   bold=on, fill=hi_col if on else TEXT, anchor="mm")

    # Right-side wavefront / bank-group readout card
    rx = 424
    p.rect(rx, gy, 202, 8 * ch, fill=tint(GREEN if swizzled else ROSE, 0.08),
           outline=GREEN if swizzled else ROSE, width=1.4)
    p.text(rx + 12, gy + 12, "Phase read: chunk k%d" % k_sel, 14, bold=True)
    phys_list = [(k_sel ^ r) if swizzled else k_sel for r in range(8)]
    assert (len(set(phys_list)) == 8) if swizzled else (set(phys_list) == {0})
    p.text(rx + 12, gy + 38, "Rows r = 0..7 hit:", 14, fill=MUTED)
    if not swizzled:
        p.text(rx + 12, gy + 62, "p0, p0, p0, p0,", 14, mono=True, fill=ROSE, bold=True)
        p.text(rx + 12, gy + 82, "p0, p0, p0, p0", 14, mono=True, fill=ROSE, bold=True)
        p.text(rx + 12, gy + 116, "Banks 0–3 × 8 lanes", 14, fill=ROSE)
        p.text(rx + 12, gy + 146, "8-way conflict", 16, bold=True, fill=ROSE)
        p.text(rx + 12, gy + 172, "8 wavefronts / matrix", 14, bold=True, fill=ROSE)
        p.text(rx + 12, gy + 196, "(32 wf per ldmatrix.x4)", 14, fill=MUTED)
    else:
        p.text(rx + 12, gy + 62, ", ".join("p%d" % v for v in phys_list[:4]) + ",", 14, mono=True, fill=GREEN, bold=True)
        p.text(rx + 12, gy + 82, ", ".join("p%d" % v for v in phys_list[4:]), 14, mono=True, fill=GREEN, bold=True)
        p.text(rx + 12, gy + 116, "All 32 banks active", 14, fill=GREEN)
        p.text(rx + 12, gy + 146, "Conflict-free (1-way)", 14, bold=True, fill=GREEN)
        p.text(rx + 12, gy + 172, "1 wavefront / matrix", 14, bold=True, fill=GREEN)
        p.text(rx + 12, gy + 196, "(4 wf per ldmatrix.x4)", 14, fill=MUTED)

    p.text(14, 312, cap[0], 14, fill=TEXT)
    p.text(14, 334, cap[1], 14, fill=MUTED)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    toy = [toy_frame(s) for s in range(7)]
    write_all("ch06-bank-toy", toy, [3, 5], a.out_dir, hold_ms=1500, last_ms=3500, frames_dir=a.frames_dir)
    ld = [ld_frame(s) for s in range(8)]
    write_all("ch06-ldmatrix-phases", ld, [1, 6], a.out_dir, hold_ms=1500, last_ms=3500, frames_dir=a.frames_dir)
    f04 = [fig04_frame(s) for s in range(4)]
    write_all("ch06-fig04", f04, [0, 1], a.out_dir, hold_ms=1800, last_ms=3200, frames_dir=a.frames_dir)


if __name__ == "__main__":
    main()
