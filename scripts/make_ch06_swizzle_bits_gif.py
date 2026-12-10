#!/usr/bin/env python3
"""make_ch06_swizzle_bits_gif.py -- ch06 section 7 (id ch06-swizzle-bits): make_swizzle(3, 3, 3) on offset 338 -> 378.

  python3 scripts/make_ch06_swizzle_bits_gif.py [--out-dir DIR]

Every row is computed from cute.make_swizzle(3, 3, 3): offset ^ ((offset & yyy_msk) >> 3), with B = M = S = 3 on a 9-bit offset.
Names and bit order as in the table of ch06.tex section 7: YYY = bits 8-6, ZZZ = bits 5-3, the low 3 bits (M = 3) untouched.
The last frame is the 4-step summary; it is also the static figure.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *

B, M, S = 3, 3, 3
OFF = 338
YYY_MSK = ((1 << B) - 1) << (M + S)           # bits 8-6
ZZZ_MSK = ((1 << B) - 1) << M                  # bits 5-3
A = OFF & YYY_MSK
SH = A >> S
RES = OFF ^ SH
assert (YYY_MSK, ZZZ_MSK, A, SH, RES) == (448, 56, 320, 40, 378) and RES == 378
assert (OFF >> 6, (OFF >> 3) & 7, OFF & 7) == (5, 2, 2) and (RES >> 6, (RES >> 3) & 7, RES & 7) == (5, 7, 2)
assert (2 ^ 5) == 7 and (RES ^ SH) == OFF           # involution

b9 = lambda v: format(v, "09b")
X0, CW, GAP = 178, 31, 9
T = "make_swizzle(3, 3, 3) on offset 338"


def cx(i, extra=0):
    """x of bit cell i (0 = bit 8 ... 8 = bit 0), with a gap between the 3 groups"""
    return X0 + i * CW + (i // 3) * GAP + extra


def grp_col(i):
    return (BLUE, AMBER, MUTED)[i // 3]


def bits_row(p, y, label, v, dec, on=("Y", "Z", "L"), faded=False, ring=None, note=None, colors=None):
    """one row of 9 bit cells; groups in `on` are drawn in colour, the others plain"""
    p.text(14, y + 16, label, 13, bold=not faded, fill=MUTED if faded else TEXT, anchor="lm")
    s = b9(v)
    for i, ch in enumerate(s):
        g = "YZL"[i // 3]
        col = (colors or {}).get(g, grp_col(i))
        hot = g in on
        p.box(cx(i), y, CW - 3, 32, ch, fill=tint(col, 0.2) if hot else WHITE, outline=col if hot else GRID,
              color=TEXT if hot else MUTED, bold=hot and not faded, size=15)
    p.text(cx(9) - GAP * 2 + 14, y + 16, "= %d" % dec, 13, fill=MUTED, anchor="lm")
    if ring:
        for g in ring:
            k = "YZL".index(g)
            p.rect(cx(3 * k) - 2, y - 2, 3 * CW - 3 + 4, 36, outline=ROSE if False else TEXT, width=1.4)


def head(p, y=54):
    """bit-number ruler with group names"""
    names = ["YYY 8–6", "ZZZ 5–3", "low 2–0"]
    for k in range(3):
        p.text(cx(3 * k) + (3 * CW - 3) / 2, y, names[k], 13, bold=True, fill=grp_col(3 * k), anchor="mm")


def frames():
    fr = []
    # 1 offset
    p = Panel(T, ["Offset = 64·5 + 18 = 338 (row 5, column 18) as 9 bits b8 … b0.", "The 9 bits split into YYY = 101, ZZZ = 010 and the low 3 bits = 010."])
    head(p); bits_row(p, 84, "offset", OFF, OFF)
    fr.append((p, 2200))
    # 2 mask
    p = Panel(T, ["yyy_msk = 448 = 111000000 selects bits 8–6, the lowest 3 bits of the row", "number. Only YYY is read."])
    head(p); bits_row(p, 84, "offset", OFF, OFF, faded=True)
    bits_row(p, 130, "yyy_msk", YYY_MSK, YYY_MSK, on=("Y",))
    fr.append((p, 2200))
    # 3 and
    p = Panel(T, ["offset & yyy_msk = 101000000 = 320: ZZZ and the low bits are zeroed,", "YYY = 101 is kept."])
    head(p); bits_row(p, 84, "offset", OFF, OFF, faded=True)
    bits_row(p, 130, "yyy_msk", YYY_MSK, YYY_MSK, on=("Y",), faded=True)
    bits_row(p, 176, "offset & yyy_msk", A, A, on=("Y",))
    fr.append((p, 2200))
    # 4 shift
    p = Panel(T, ["(offset & yyy_msk) >> 3 = 000101000 = 40: YYY shifts right by 3 bits", "and now lines up under ZZZ (bits 5–3)."])
    head(p); bits_row(p, 84, "offset", OFF, OFF, faded=True)
    bits_row(p, 130, "offset & yyy_msk", A, A, on=("Y",), faded=True)
    bits_row(p, 176, "(… & yyy_msk) >> 3", SH, SH, on=("Z",), colors={"Z": BLUE})
    for i in range(3):
        p.arrow(cx(i) + CW / 2 - 1, 164, cx(i + 3) + CW / 2 - 1, 176, BLUE, 1.4)
    fr.append((p, 2400))
    # 5 target
    p = Panel(T, ["The shifted value (blue) now lines up with ZZZ = 010 of the offset", "(zzz_msk = 56 = 000111000, the 16 B chunk number)."])
    head(p); bits_row(p, 84, "offset", OFF, OFF, on=("Z",))
    bits_row(p, 130, "(… & yyy_msk) >> 3", SH, SH, on=("Z",), colors={"Z": BLUE})
    bits_row(p, 176, "zzz_msk", ZZZ_MSK, ZZZ_MSK, on=("Z",), faded=True)
    fr.append((p, 2200))
    # 6 xor
    p = Panel(T, ["ZZZ ^= YYY: 010 xor 101 = 111. Bit by bit: 0^1 = 1, 1^0 = 1, 0^1 = 1,", "i.e. chunk 2 xor row 5 = 7."])
    head(p); bits_row(p, 84, "offset", OFF, OFF, on=("Z",))
    bits_row(p, 130, "(… & yyy_msk) >> 3", SH, SH, on=("Z",), colors={"Z": BLUE})
    p.text(150, 172, "xor", 15, bold=True, anchor="lm")
    for i in range(3, 6):
        p.arrow(cx(i) + CW / 2 - 1, 164, cx(i) + CW / 2 - 1, 182, AMBER, 1.4)
    bits_row(p, 184, "result", RES, RES, on=("Z",))
    fr.append((p, 2600))
    # 7 result
    p = Panel(T, ["Result: 101 | 111 | 010 = 378 (row 5, column 58, chunk 7).", "YYY (blue) and the low 3 bits (grey) are exactly as before; only ZZZ changed."])
    head(p); bits_row(p, 84, "offset", OFF, OFF, faded=True)
    bits_row(p, 130, "result", RES, RES)
    p.text(cx(1) + CW * 1.5 - 2, 176, "YYY unchanged: 101", 13, fill=BLUE, anchor="mm")
    p.text(cx(4) + CW * 1.5 - 2, 196, "ZZZ: 010 → 111", 13, fill=AMBER, bold=True, anchor="mm")
    p.text(cx(7) + CW * 1.5 - 2, 176, "low: 010", 13, fill=MUTED, anchor="mm")
    fr.append((p, 2800))
    # 8 summary: the 4 steps
    p = Panel("make_swizzle(3, 3, 3): 338 → 378", ["offset ^ ((offset & yyy_msk) >> 3). YYY and the low 3 bits stay;", "ZZZ becomes 010 xor 101 = 111."])
    head(p, 48)
    rows = [("offset", OFF, ("Y", "Z", "L")), ("offset & yyy_msk", A, ("Y",)), ("(… & yyy_msk) >> 3", SH, ("Z",)), ("swizzled offset", RES, ("Y", "Z", "L"))]
    for k, (lab, v, on) in enumerate(rows):
        bits_row(p, 66 + k * 48, lab, v, v, on=on, colors={"Z": BLUE} if k == 2 else None)
    p.text(cx(8) + CW + 10, 66 + 2 * 48 + 50, "ZZZ: 010 → 111", 13, bold=True, fill=AMBER, anchor="rm") if False else None
    p.text(14, 262, "338 = 101 010 010   →   378 = 101 111 010", 15, bold=True, mono=True)
    p.text(14, 288, "YYY = 101 and low bits = 010 unchanged; chunk 2 → 2 xor 5 = 7", 13, fill=MUTED)
    fr.append((p, 3600))
    return fr


if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    f = frames()
    save_all(out, "ch06-swizzle-bits", f, [len(f) - 1])
