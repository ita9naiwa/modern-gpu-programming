#!/usr/bin/env python3
"""make_ch13_gifs.py -- three ch13 animations (ids ch13-2cta, ch13-k4-pipeline, ch13-swizzle).

  python3 scripts/make_ch13_gifs.py [--out-dir DIR]

Numbers come from chapters/ch13.tex (K2b section, K4 section, swizzle section 4.4 / 4.4a) and are asserted:
  2cta:     A stage 128x64 FP16 = 16,384 B, B half 64x64 FP16 = 8,192 B, 24,576 B per CTA, expect_tx 2 x 24,576 = 49,152 B,
            1-CTA stage 32,768 B; 6 -> 8 stages; 128 TMEM columns per CTA; K2b 1,458.2 vs K2a 1,191.4 TFLOP/s.
  k4:       warps 0-3 epilogue, 4 MMA, 5 TMA, 32 x 6 = 192 threads; 7 SMEM stages of 32,768 B; 2 TMEM accumulator stages.
  swizzle:  w' = 32 r + (c xor r) (make_swizzle(5, 0, 5) / S<5,0,5>) and w' = 4 r + (c xor r) (make_swizzle(2, 0, 2) / S<2,0,2>); bank = w' mod nbanks.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *


def save_crisp(out_dir, name, frames, keys, hold_last=2600, hold=1100):
    """Save web/<name>.gif with 192-color FASTOCTREE palette (no green/rose collapse) and figures/<name>.png/.pdf."""
    ims = [p.im.resize((960, 546), Image.LANCZOS) for p, _ in frames]
    dur = [(ms if ms else hold) for _, ms in frames]
    dur[-1] = max(dur[-1], hold_last)
    sheet = Image.new("RGB", (960, 546 * len(ims)))
    for i, f in enumerate(ims):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in ims]
    gif = os.path.join(out_dir, "web", name + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True, disposal=1)
    kims = [frames[k][0].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kims) * 728 + 6 * (len(kims) - 1)), (203, 213, 225))
    for i, kf in enumerate(kims):
        strip.paste(kf, (0, i * (728 + 6)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, name + ".png"), optimize=True)
    strip.save(os.path.join(fig, name + ".pdf"), "PDF", resolution=1280 / 5.75,
               creationDate=time.gmtime(0), modDate=time.gmtime(0))
    print("%s: %d frames, %d bytes" % (gif, len(frames), os.path.getsize(gif)))


# ------------------------------------------------------------------ 2-CTA
A_B = 128 * 64 * 2
B_HALF = 64 * 64 * 2
B_FULL = 128 * 64 * 2
assert (A_B, B_HALF, A_B + B_HALF, 2 * (A_B + B_HALF), A_B + B_FULL) == (16384, 8192, 24576, 49152, 32768)
assert 197632 // 32768 == 6 and 197632 // 24576 == 8
assert round(1458.2 / 1191.4, 2) == 1.22


def cta(p, k, state):
    x0 = 22 + k * 314
    y0 = 58
    p.rect(x0, y0, 292, 160, fill=WHITE, outline=MUTED, width=1.4)
    p.text(x0 + 146, y0 + 6, "CTA %d%s · SM %d" % (k, " (leader)" if k == 0 else "", k), 14, bold=True, anchor="ma")
    p.text(x0 + 12, y0 + 30, "SMEM, one stage", 13, fill=MUTED)
    show = state >= 2
    ay, by = y0 + 50, y0 + 50 + 50 + 6
    r0, r1 = 128 * k, 128 * k + 127
    p.rect(x0 + 12, ay, 140, 50, fill=tint(BLUE, 0.22) if show else WHITE, outline=BLUE if show else GRID)
    p.rect(x0 + 12, by, 140, 44, fill=tint(AMBER, 0.22) if show else WHITE, outline=AMBER if show else GRID)
    ink = TEXT if show else MUTED
    p.text(x0 + 82, ay + 15, "A rows %d–%d" % (r0, r1), 13, anchor="mm", fill=ink)
    p.text(x0 + 82, ay + 35, "128×64 · 16,384 B" if show else "", 13, anchor="mm", fill=ink)
    p.text(x0 + 82, by + 14, "B half 64×64" if show else "B half", 13, anchor="mm", fill=ink)
    p.text(x0 + 82, by + 32, "8,192 B" if show else "", 13, anchor="mm", fill=ink)
    p.text(x0 + 164, y0 + 30, "TMEM", 13, fill=MUTED)
    full = state >= 5
    p.rect(x0 + 164, ay, 116, 100, fill=tint(GREEN, 0.22) if full else WHITE, outline=GREEN if full else GRID)
    if full:
        p.text(x0 + 222, ay + 20, "C rows %d–%d" % (r0, r1), 13, anchor="mm")
        p.text(x0 + 222, ay + 50, "128×128 FP32", 13, anchor="mm")
        p.text(x0 + 222, ay + 80, "128 columns", 13, anchor="mm")
    else:
        p.text(x0 + 222, ay + 35, "128 lanes", 13, anchor="mm", fill=MUTED)
        p.text(x0 + 222, ay + 65, "128 columns", 13, anchor="mm", fill=MUTED)
    return x0, ay, by


def two_cta():
    T = "K2b: a CTA pair under cta_group::2 (cluster 2,1)"
    fr = []

    def base(state, cap):
        p = Panel(T, cap)
        pos = [cta(p, k, state) for k in (0, 1)]
        return p, pos

    p, pos = base(1, ["MMA tile 256×128 is split in M: CTA 0 owns rows 0–127, CTA 1 rows 128–255.", "Each CTA runs on its own SM and keeps its half of the accumulator in its own TMEM."])
    fr.append((p, 2400))
    p, pos = base(2, ["Each CTA stages A for its 128 rows (128×64 FP16 = 16,384 B) and only half of B", "(64 rows, 8,192 B): 24,576 B per stage, against 32,768 B for one CTA."])
    fr.append((p, 2600))
    p, pos = base(3, ["The leader's barrier counts the bytes of both CTAs:", "expect_tx = 2 × 24,576 = 49,152 B (PTX line 257)."])
    p.box(150, 256, 340, 36, "leader mbarrier · expect_tx 49,152 B", fill=WHITE, outline=ROSE, color=ROSE, bold=True)
    for k in (0, 1):
        p.arrow(22 + k * 314 + 146, 220, 250 + k * 140, 254, ROSE, 1.4)
    fr.append((p, 2600))
    p, pos = base(4, ["One thread of the leader issues tcgen05.mma.cta_group::2 for the pair.", "It reads A and B from the SMEM of both CTAs (PTX line 468)."])
    p.box(150, 256, 340, 36, "tcgen05.mma.cta_group::2 · 256×128", fill=WHITE, outline=ROSE, color=ROSE, bold=True)
    for k in (0, 1):
        p.arrow(22 + k * 314 + 82, 220, 250 + k * 140, 254, ROSE, 1.4)
    fr.append((p, 2600))
    p, pos = base(5, ["Each CTA allocated 128 TMEM columns (tcgen05.alloc.cta_group::2, PTX line 188)", "and holds its 128×128 half of the 256×128 accumulator."])
    p.box(150, 256, 340, 36, "256×128 accumulator = 2 × (128×128)", fill=WHITE, outline=GREEN, color=GREEN, bold=True)
    for k in (0, 1):
        p.arrow(250 + k * 140, 254, 22 + k * 314 + 222, 220, GREEN, 1.4)
    fr.append((p, 2600))
    # last frame: why it pays
    p = Panel(T, ["The smaller stage fits more stages: 197,632 B ÷ 24,576 B = 8 (1-CTA: ÷ 32,768 B = 6).", "4096³: K2b 1,458.2 TFLOP/s vs K2a 1,191.4 TFLOP/s, 1.22× (B300 measured)."])
    for i, (lab, val, st, col, tf) in enumerate((("K2a, 1 CTA", 32768, 6, BLUE, "1,191.4"), ("K2b, 2 CTA", 24576, 8, AMBER, "1,458.2"))):
        y = 62 + i * 128
        p.text(14, y + 14, lab, 15, bold=True)
        p.rect(150, y, 300 * val / 32768, 28, fill=tint(col, 0.25), outline=col)
        p.text(156, y + 14, "stage {:,} B".format(val), 13, anchor="lm")
        for s_ in range(st):
            p.rect(150 + s_ * 38, y + 36, 33, 18, fill=tint(col, 0.25), outline=col)
        p.text(150, y + 60, "%d stages · %s TFLOP/s" % (st, tf), 14, anchor="la", bold=True)
    fr.append((p, 3400))
    return fr


# ------------------------------------------------------------------ K4 pipeline
assert 32 * len((4, 5, 0, 1, 2, 3)) == 192 and 232448 - 2 * 1024 == 230400 and 230400 // 32768 == 7


def k4():
    T = "K4: TMA, MMA and epilogue warps in one CTA"
    X0, CW = 128, 98
    rows = [("TMA warp", "warp 5", 70, BLUE), ("MMA warp", "warp 4", 136, AMBER), ("epilogue", "warps 0–3", 202, GREEN)]
    plan = {0: [(0, 0, "load i", None)], 1: [(0, 1, "load i+1", None), (1, 1, "MMA i", 0)], 2: [(0, 2, "load i+2", None), (1, 2, "MMA i+1", 1), (2, 2, "drain i", 0)],
            3: [(1, 3, "MMA i+2", 0), (2, 3, "drain i+1", 1)], 4: [(2, 4, "drain i+2", 0)]}

    def draw(upto, cap, show_over=False):
        p = Panel(T, cap)
        for name, w, y, col in rows:
            p.text(14, y + 12, name, 14, bold=True)
            p.text(14, y + 30, w, 13, fill=MUTED)
        for t in range(5):
            p.text(X0 + t * CW + CW / 2 - 3, 52, "slot %d" % (t + 1), 13, anchor="mb", fill=MUTED)
        for t in range(5):
            for r in range(3):
                p.rect(X0 + t * CW, rows[r][2], CW - 6, 44, fill=WHITE, outline=GRID, width=0.8)
        for t in range(upto + 1):
            for (r, col, lab, acc) in plan[t]:
                c = rows[r][3]
                p.rect(X0 + col * CW, rows[r][2], CW - 6, 44, fill=tint(c, 0.22), outline=c, width=1.3)
                p.text(X0 + col * CW + (CW - 6) / 2, rows[r][2] + (16 if acc is not None else 22), lab, 14, anchor="mm", bold=True)
                if acc is not None:
                    p.text(X0 + col * CW + (CW - 6) / 2, rows[r][2] + 33, "TMEM acc %d" % acc, 13, anchor="mm", fill=MUTED)
        if show_over:
            x = X0 + 2 * CW - 3
            p.rect(x, 130, CW, 122, outline=ROSE, width=2.0)
            p.text(x + CW / 2, 262, "overlap", 14, fill=ROSE, bold=True, anchor="mt")
        return p

    fr = []
    p = Panel(T, ["One CTA per SM, 6 warps = 32 × 6 = 192 threads: warp 5 loads (TMA), warp 4 issues", "the MMA, warps 0–3 run the epilogue. 7 SMEM stages of 32,768 B, 2 TMEM accumulator stages."])
    for name, w, y, col in rows:
        p.rect(14, y - 4, 186, 56, fill=tint(col, 0.15), outline=col, width=1.3)
        p.text(24, y + 8, name, 14, bold=True)
        p.text(24, y + 28, w, 13, fill=MUTED)
    p.box(236, 70, 170, 44, "SMEM ring · 7 stages", fill=WHITE, outline=BLUE, size=13)
    p.box(236, 202, 170, 44, "TMEM · 2 acc stages", fill=WHITE, outline=GREEN, size=13)
    p.box(236, 136, 170, 44, "tcgen05.mma", fill=WHITE, outline=AMBER, size=13)
    p.arrow(120 + 80, 92, 236, 92, BLUE, 1.6)
    p.arrow(321, 114, 321, 136, BLUE, 1.6)
    p.arrow(321, 180, 321, 202, AMBER, 1.6)
    p.arrow(406, 224, 460, 224, GREEN, 1.6)
    p.text(466, 224, "global memory", 14, anchor="lm", fill=GREEN)
    fr.append((p, 2800))
    fr.append((draw(0, ["The TMA warp starts loading the stages of tile i into the SMEM ring.", "Nothing else can start yet: the MMA waits for a full stage."]), 2200))
    fr.append((draw(1, ["TMA loads fill SMEM stages; an mbarrier marks each stage full.", "The MMA warp starts tile i as soon as its stages are full."]), 2400))
    fr.append((draw(2, ["Tile i is done: its accumulator (TMEM stage 0) is full, so the epilogue drains it", "while the MMA warp already accumulates tile i+1 in TMEM stage 1."], True), 3000))
    fr.append((draw(3, ["MMA warp starts tile i+2 in TMEM stage 0, which the epilogue has released;", "the epilogue now drains stage 1."]), 2600))
    fr.append((draw(4, ["With 2 accumulator stages the epilogue writes tile i while the MMA warp", "accumulates tile i+1: the Tensor Cores do not wait for the store."]), 3400))
    return fr


# ------------------------------------------------------------------ swizzle
def sw(r, c, B):
    return (c ^ r) if B else c


def bank4(r, c, swz):
    w = 4 * r + ((c ^ r) if swz else c)
    return w % 4


assert [bank4(r, 0, False) for r in range(4)] == [0, 0, 0, 0] and [bank4(r, 0, True) for r in range(4)] == [0, 1, 2, 3]
assert [bank4(1, c, True) for c in range(4)] == [1, 0, 3, 2]
assert [(32 * r + (1 ^ r)) % 32 for r in range(8)] == [1, 0, 3, 2, 5, 4, 7, 6]
assert all(len({(32 * r + (c ^ r)) % 32 for r in range(32)}) == 32 for c in range(32))
assert all(len({(32 * r + c) % 32 for r in range(32)}) == 1 for c in range(32))
assert 8 * 32 == 256 and 256 - 32 == 224


def grid4(p, swz, hi, col=ROSE):
    x0, y0, cw = 150, 86, 74
    for b in range(4):
        p.text(x0 + b * cw + cw / 2 - 3, y0 - 6, "bank %d" % b, 14, anchor="mb", fill=MUTED)
    for r in range(4):
        p.text(x0 - 10, y0 + r * 48 + 22, "row %d" % r, 14, anchor="rm", fill=MUTED)
        for b in range(4):
            c = (b ^ r) if swz else b            # element (r, c) sits in bank c xor r; the inverse is the same xor
            on = hi(r, c)
            p.box(x0 + b * cw, y0 + r * 48, cw - 6, 42, "%d,%d" % (r, c), fill=tint(col, 0.22) if on else CELL,
                  outline=col if on else MUTED, color=TEXT if on else MUTED, bold=on, width=1.4 if on else 1.0)
    p.text(x0 + 4 * cw / 2 - 3, y0 + 4 * 48 + 8, "cell label: element (r, c)", 13, anchor="mt", fill=MUTED)


def lanes(p, f, lab, col=ROSE):
    xs = lambda i: 58 + i * 17.5
    p.text(8, 92, "lane", 14, fill=MUTED, anchor="lm")
    p.text(8, 200, "bank", 14, fill=MUTED, anchor="lm")
    for i in range(32):
        p.rect(xs(i), 84, 15, 16, fill=tint(BLUE, 0.25), outline=BLUE, width=0.8)
        hit = col == GREEN or (col == ROSE and i == 0)
        p.rect(xs(i), 190, 15, 20, fill=tint(col, 0.25) if hit else CELL, outline=col if hit else MUTED, width=0.9)
        if i % 8 == 0 or i == 31:
            p.text(xs(i) + 7, 78, str(i), 13, anchor="mb", fill=MUTED)
            p.text(xs(i) + 7, 216, str(i), 13, anchor="mt", fill=MUTED)
    for i in range(32):
        p.line(xs(i) + 7, 100, xs(f(i)) + 7, 190, col, 1.1)
    p.text(320, 262, lab, 17, bold=True, anchor="mm", fill=col)


def swizzle():
    T = "Swizzle: XOR the row into the column"
    fr = []
    p = Panel(T, ["4×4 tile of 32-bit words, 4 banks: bank = w mod 4 with w = 4r + c.", "Thread r reads column 0: words 0, 4, 8, 12 all sit in bank 0 (4-way conflict)."])
    grid4(p, False, lambda r, c: c == 0, ROSE)
    fr.append((p, 2400))
    p = Panel(T, ["make_swizzle(2, 0, 2) (S<2,0,2>): w' = 4r + (c ⊕ r). Element (r, c) moves to bank c ⊕ r.", "Column 0 now sits in banks 0, 1, 2, 3: conflict-free."])
    grid4(p, True, lambda r, c: c == 0, GREEN)
    fr.append((p, 2600))
    p = Panel(T, ["Row 1, read along the row: c = 0, 1, 2, 3 land in banks 1, 0, 3, 2.", "A permutation, so the row read is still conflict-free."])
    grid4(p, True, lambda r, c: r == 1, GREEN)
    fr.append((p, 2400))
    p = Panel(T, ["K7: 32×32 tile, 32 banks, word = 32r + c, lane r reads column c = 0.", "Every lane sits in bank (32r) mod 32 = 0: 32-way conflict, 32 wavefronts."])
    lanes(p, lambda i: 0, "no swizzle: 32 lanes → bank 0 (32-way conflict)", ROSE)
    fr.append((p, 2600))
    p = Panel(T, ["make_swizzle(5, 0, 5) (S<5,0,5>): w' = 32r + (c ⊕ r). For c = 0, lane r goes to bank r:", "32 distinct banks, one wavefront."])
    lanes(p, lambda i: i, "make_swizzle(5, 0, 5): lane i → bank i (conflict-free)", GREEN)
    fr.append((p, 2600))
    p = Panel(T, ["For c = 1, lanes 0 … 7 map to banks 1, 0, 3, 2, 5, 4, 7, 6: bank = c ⊕ lane,", "still 32 different banks over the 32 lanes."])
    lanes(p, lambda i: 1 ^ i, "c = 1: lane i → bank 1 ⊕ i (conflict-free)", GREEN)
    fr.append((p, 2600))
    p = Panel(T, ["ncu on B300, column read, 1 CTA, 1 launch (ncu/k7_layout_swizzle_*.txt):", "shared-load bank conflicts 224 → 0, wavefronts 256 → 32."])
    for i, (lab, conf, wf, col) in enumerate((("no swizzle", 224, 256, ROSE), ("make_swizzle(5, 0, 5)", 0, 32, GREEN))):
        y = 80 + i * 100
        p.text(14, y + 6, lab, 15, bold=True)
        p.rect(214, y, 396 * wf / 256, 30, fill=tint(col, 0.28), outline=col, width=1.4)
        p.text(222 + 396 * wf / 256 if wf < 100 else 222, y + 15, "%d wavefronts" % wf, 14, anchor="lm", bold=True)
        p.text(214, y + 44, "%d bank conflicts" % conf, 14, fill=col, bold=True)
    fr.append((p, 3400))
    return fr


if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    f = two_cta();  save_crisp(out, "ch13-2cta", f, [2, 4, 5])
    f = k4();       save_crisp(out, "ch13-k4-pipeline", f, [0, 3, 5])
    f = swizzle();  save_crisp(out, "ch13-swizzle", f, [1, 4, 6])
