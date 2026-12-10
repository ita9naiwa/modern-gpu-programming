#!/usr/bin/env python3
"""make_ch01_gifs.py -- white-paper animated GIFs and static keyframes for Chapter 01.

  python3 scripts/make_ch01_gifs.py [--out-dir DIR] [--only ID ...] [--frames-dir DIR]

Generates deterministically (Pillow + DejaVu only, 0 external files):
  - ch01-divergence     : CuTe Python divergence_bad (exp/sqrt lane split, 30 cyc, 50%)
                          vs divergence_good (warp-uniform branch, 20 / 10 cyc, 100%)
  - ch01-latency-hiding : Little's law warp-scheduler slots (c = 8, L = 600, 1 vs 16 vs 76 warps)
  - ch01-fig03          : B300 log-log Roofline map (vendor 8 TB/s & 2,250 TFLOP/s vs measured
                          6.72 TB/s & 1,770.6 TFLOP/s, plotting Ch 01's 7 B300 workloads)
"""
import argparse
import math
import os
import time
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 3
LW, LH = 640, 364
MINPT = 11
BLUE, AMBER, GREEN, ROSE = (37, 99, 235), (217, 119, 6), (5, 150, 105), (220, 38, 38)
VIOLET = (124, 58, 237)
TEXT, MUTED, GRID, CELL, WHITE = (17, 24, 39), (71, 85, 105), (223, 225, 230), (248, 250, 252), (255, 255, 255)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_fonts = {}
HOLD, HOLD_LAST = 1100, 2800


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(max(size, MINPT) * S)))
    return _fonts[k]


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


def width(s, size=14, bold=False, mono=False):
    return font(size, bold, mono).getlength(s) / float(S)


def wrap(text, maxpx, size=14, bold=False, mono=False):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if width(t, size, bold, mono) <= maxpx:
            cur = t
        else:
            if cur:
                out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


class Panel:
    def __init__(self):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill=None, outline=None, width_px=1.0):
        self.d.rectangle(
            [x * S, y * S, (x + w) * S - 1, (y + h) * S - 1],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width_px * S))) if outline else 0,
        )

    def line(self, x1, y1, x2, y2, fill=MUTED, width_px=1.0):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(width_px * S))))

    def dashed_line(self, x1, y1, x2, y2, fill=MUTED, width_px=1.2, dash=6, gap=4):
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + dash, dist)
            self.line(x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end, fill=fill, width_px=width_px)
            pos += dash + gap

    def circle(self, cx, cy, r, fill=BLUE, outline=WHITE, width_px=1.2):
        self.d.ellipse(
            [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width_px * S))) if outline else 0,
        )

    def text(self, x, y, s, size=14, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), str(s), font=font(size, bold, mono), fill=fill, anchor=anchor)

    def box(self, x, y, w, h, fill=None, outline=None, width_px=1.0, label=None, size=14, color=TEXT, bold=False, mono=False):
        self.rect(x, y, w, h, fill=fill, outline=outline, width_px=width_px)
        if label is not None:
            self.text(x + w / 2, y + h / 2, label, size=size, fill=color, bold=bold, mono=mono, anchor="mm")


def base(title, caption):
    p = Panel()
    p.text(16, 10, title, 17, bold=True)
    raw = " ".join(caption) if isinstance(caption, list) else caption
    lines = wrap(raw, 608, size=13)
    for i, ln in enumerate(lines[:2]):
        p.text(16, 324 + i * 18, ln, 13, fill=MUTED)
    return p


# =================================================================== 1. ch01-divergence
def ch01_divergence():
    EXP_CYC, SQRT_CYC = 20, 10
    assert (EXP_CYC + SQRT_CYC, 16 * EXP_CYC + 16 * SQRT_CYC, 32 * 30) == (30, 480, 960)
    LX0, LCW = 20, 12.2  # 32 * 12.2 = 390.4 px
    RX = LX0 + 32 * LCW + 10
    Y0, PX = 80, 3.8
    frames = []

    def lanes_row(p, y, h, active_fn, color):
        for l in range(32):
            on = active_fn(l)
            p.box(LX0 + l * LCW, y, LCW, h, fill=color if on else CELL, outline=WHITE if on else GRID, width_px=0.9)

    def hdr(p):
        p.text(LX0, 56, "lane 0", 13, fill=MUTED, mono=True)
        p.text(LX0 + 32 * LCW, 56, "lane 31", 13, fill=MUTED, mono=True, anchor="ra")

    p = base(
        "divergence_bad: if i % 2 == 0: cute.math.exp else: sqrt",
        "A 32-lane warp shares one program counter; branching on i % 2 splits even and odd lanes.",
    )
    hdr(p)
    lanes_row(p, Y0, 32, lambda l: False, BLUE)
    frames.append((p, HOLD))

    p = base(
        "Predicate mask splits even vs odd lanes",
        "Even lanes (0, 2, ..., 30) select cute.math.exp(val); odd lanes (1, 3, ..., 31) select cute.math.sqrt(val).",
    )
    hdr(p)
    for l in range(32):
        p.box(LX0 + l * LCW, Y0, LCW, 32, fill=tint(BLUE if l % 2 == 0 else AMBER, 0.35), outline=WHITE)
    p.text(LX0, Y0 + 44, "blue: even lanes (cute.math.exp)     amber: odd lanes (cute.math.sqrt)", 13, fill=MUTED)
    frames.append((p, HOLD))

    p = base(
        "Pass 1: even lanes execute cute.math.exp (20 cycles)",
        "Odd lanes are predicated off (idle grey slots) while the warp executes the exp path.",
    )
    hdr(p)
    lanes_row(p, Y0, EXP_CYC * PX, lambda l: l % 2 == 0, BLUE)
    p.text(RX, Y0 + EXP_CYC * PX / 2, "exp: 20 cyc", 13, fill=BLUE, bold=True, mono=True, anchor="lm")
    frames.append((p, HOLD))

    p = base(
        "Pass 2: odd lanes execute cute.math.sqrt (10 cycles)",
        "Now even lanes sit masked off while odd lanes run sqrt sequentially after exp.",
    )
    hdr(p)
    lanes_row(p, Y0, EXP_CYC * PX, lambda l: l % 2 == 0, BLUE)
    p.text(RX, Y0 + EXP_CYC * PX / 2, "exp: 20 cyc", 13, fill=BLUE, bold=True, mono=True, anchor="lm")
    lanes_row(p, Y0 + EXP_CYC * PX, SQRT_CYC * PX, lambda l: l % 2 == 1, AMBER)
    p.text(RX, Y0 + EXP_CYC * PX + SQRT_CYC * PX / 2, "sqrt: 10 cyc", 13, fill=AMBER, bold=True, mono=True, anchor="lm")
    frames.append((p, HOLD))

    p_bad = base(
        "(a) divergence_bad: 20 + 10 = 30 cycles (50% SIMT efficiency)",
        "Useful work: 16*20 + 16*10 = 480 lane-cycles out of 32*30 = 960 total lane-cycles (50%).",
    )
    hdr(p_bad)
    lanes_row(p_bad, Y0, EXP_CYC * PX, lambda l: l % 2 == 0, BLUE)
    p_bad.text(RX, Y0 + EXP_CYC * PX / 2, "exp: 20 cyc", 13, fill=BLUE, bold=True, mono=True, anchor="lm")
    lanes_row(p_bad, Y0 + EXP_CYC * PX, SQRT_CYC * PX, lambda l: l % 2 == 1, AMBER)
    p_bad.text(RX, Y0 + EXP_CYC * PX + SQRT_CYC * PX / 2, "sqrt: 10 cyc", 13, fill=AMBER, bold=True, mono=True, anchor="lm")
    p_bad.rect(RX + 112, Y0, 3, (EXP_CYC + SQRT_CYC) * PX, fill=ROSE)
    p_bad.text(RX + 120, Y0 + (EXP_CYC + SQRT_CYC) * PX / 2, "30 cyc", 13.5, fill=ROSE, bold=True, anchor="lm")
    frames.append((p_bad, HOLD * 2))

    p_good = base(
        "(b) divergence_good: warp = i // 32 (100% SIMT efficiency)",
        "All 32 lanes of each warp take one path (warp 0: 20 cyc, warp 1: 10 cyc). B300 CuTe Python: 1.05x–1.06x.",
    )
    p_good.text(LX0, 56, "warp 0 (lanes 0..31): warp % 2 == 0", 13, fill=BLUE, bold=True, mono=True)
    lanes_row(p_good, 76, EXP_CYC * PX, lambda l: True, BLUE)
    p_good.text(RX, 76 + EXP_CYC * PX / 2, "exp: 20 cyc (100%)", 13, fill=BLUE, bold=True, mono=True, anchor="lm")
    y_w1 = 76 + EXP_CYC * PX + 32
    p_good.text(LX0, y_w1 - 20, "warp 1 (lanes 0..31): warp % 2 == 1", 13, fill=AMBER, bold=True, mono=True)
    lanes_row(p_good, y_w1, SQRT_CYC * PX, lambda l: True, AMBER)
    p_good.text(RX, y_w1 + SQRT_CYC * PX / 2, "sqrt: 10 cyc (100%)", 13, fill=AMBER, bold=True, mono=True, anchor="lm")
    p_good.text(
        LX0,
        272,
        "B300 measured (N=16.78M): 0.0633 vs 0.0595 ms (1.06x); compute-isolated P=2: 1.70x.",
        12,
        fill=GREEN,
        bold=True,
    )
    frames.append((p_good, HOLD_LAST))
    return frames, [4, 5]


# =================================================================== 2. ch01-latency-hiding
def ch01_latency_hiding():
    c, L = 8, 600
    period = c + L
    need = 1 + L // c
    per_sched = 64 // 4
    assert (period, need, per_sched) == (608, 76, 16)
    X0, X1 = 36, 604
    sx = (X1 - X0) / float(period)

    def draw_single(n, title, caption):
        p = base(title, caption)
        p.text(X0, 44, "Issue slots of one SM sub-partition scheduler across c + L = 608 cycles", 13, fill=MUTED)
        y = 66
        p.box(X0, y, X1 - X0, 24, fill=CELL, outline=GRID)
        for w in range(n):
            p.box(X0 + w * c * sx, y, c * sx, 24, fill=BLUE if w % 2 == 0 else tint(BLUE, 0.55))
        pct = (n * c) / float(period) * 100.0
        p.text(X0, y + 30, f"{n * c} / {period} slots active ({pct:.1f}%)", 11.5, fill=BLUE, bold=True)
        p.text(X1, y + 30, "blue: issuing (c = 8)   amber: waiting on HBM (L = 600)", 11.5, fill=MUTED, anchor="ra")
        y0 = 124
        rh = min(12.0, 165.0 / n)
        for w in range(n):
            yy = y0 + w * (rh + (1.0 if rh > 4 else 0.25))
            xs = X0 + w * c * sx
            if (w + 1) * c < period:
                p.rect(xs + c * sx, yy, (period - (w + 1) * c) * sx, rh, fill=tint(AMBER, 0.35))
            p.rect(xs, yy, max(c * sx, 1.5), rh, fill=BLUE if w % 2 == 0 else tint(BLUE, 0.6))
        return p

    # Final summary frame stacks all 3 regimes (1 warp, 16 warps on B300, 76 warps) cleanly on one canvas!
    p_sum = Panel()
    p_sum.text(16, 10, "Scheduler latency hiding (c = 8 instr, L = 600 cyc → period 608)", 15.5, bold=True)
    for i, ln in enumerate(wrap("B300 holds at most 64 / 4 = 16 warps/scheduler (21.1% at c=8); raising per-thread ILP (larger c) closes the gap.", 608, size=12.5)[:2]):
        p_sum.text(16, 324 + i * 17, ln, 12.5, fill=MUTED)
    rows = [
        (1, "1 warp / scheduler", "8 / 608 = 1.3% busy (600 cyc stalled)", ROSE),
        (16, "16 warps / sched (B300 max 64/4)", "128 / 608 = 21.1% busy (needs ILP > 1)", AMBER),
        (76, "76 warps (W_sched = 1 + 600/8)", "608 / 608 = 100% busy (or 16 warps @ c=40)", GREEN),
    ]
    for idx, (nw, lbl, stat, col) in enumerate(rows):
        ry = 54 + idx * 88
        p_sum.text(X0, ry, lbl, 12.2, fill=TEXT, bold=True)
        p_sum.text(X1, ry, stat, 11.8, fill=col, bold=True, anchor="ra")
        bar_y = ry + 22
        p_sum.box(X0, bar_y, X1 - X0, 34, fill=tint(AMBER, 0.20), outline=GRID)
        for w in range(nw):
            p_sum.rect(X0 + w * c * sx, bar_y, max(c * sx, 1.5), 34, fill=BLUE if w % 2 == 0 else tint(BLUE, 0.60))
        if nw * c < period:
            p_sum.text(
                X0 + nw * c * sx + (period - nw * c) * sx / 2,
                bar_y + 17,
                f"stall gap ({period - nw * c} cyc)",
                13,
                fill=MUTED,
                anchor="mm",
            )

    frames = [
        (draw_single(1, "1 warp: c = 8 instructions, then L = 600 HBM stall cycles", "One period is 608 cycles; a lone warp leaves the scheduler idle 98.7% of the time."), int(HOLD * 1.2)),
        (draw_single(4, "4 warps swap in round-robin", "While warp 0 waits on HBM, warps 1..3 issue their 8 instructions (32 / 608 slots)."), HOLD),
        (draw_single(16, "16 warps/sched (B300 limit: 64 warps / 4 schedulers)", "16 * 8 = 128 / 608 slots (21.1%): warps alone cannot hide a 600-cycle stall at c = 8."), int(HOLD * 1.8)),
        (draw_single(76, "76 warps (1 + 600 / 8 = 76) fill every cycle", "On B300 (16 warps/scheduler), raising ILP to c >= 40 (640 / 640) achieves 100% cover."), int(HOLD * 1.8)),
        (p_sum, HOLD_LAST),
    ]
    return frames, [4]


# =================================================================== 3. ch01-fig03 (B300 Roofline)
def ch01_fig03():
    """White-paper B300 log-log Roofline plotting Ch 01's actual measured B300 workloads."""
    # Plot box inside 640x364
    PX0, PY0, PX1, PY1 = 68, 56, 616, 294
    AMIN, AMAX = 0.05, 4096.0
    TMIN, TMAX = 0.2, 3500.0

    def x_of(ai):
        return PX0 + (math.log10(ai) - math.log10(AMIN)) / (math.log10(AMAX) - math.log10(AMIN)) * (PX1 - PX0)

    def y_of(tf):
        return PY1 - (math.log10(tf) - math.log10(TMIN)) / (math.log10(TMAX) - math.log10(TMIN)) * (PY1 - PY0)

    # Logged B300 workloads from chapters/ch01.tex §10.1 (ch01_roofline_bench.py)
    PTS = [
        ("BF16 VecAdd", 0.17, 1.12, BLUE, (8, 6)),
        ("GEMV / RMSNorm (M=1)", 1.00, 5.43, BLUE, (8, 8)),
        ("M=16", 15.94, 97.77, BLUE, (8, -5)),
        ("M=128", 124.12, 646.95, AMBER, (8, 7)),
        ("M=256", 240.94, 1107.95, ROSE, (7, 4)),
        ("Prefill M=2048", 1365.33, 1663.15, GREEN, (0, 17)),
        ("8192³ GEMM", 2730.67, 1765.54, GREEN, (0, -15)),
    ]

    def draw_roof(upto, title, cap):
        p = base(title, cap)
        p.rect(PX0, PY0, PX1 - PX0, PY1 - PY0, fill=CELL, outline=GRID, width_px=1.0)
        # Grid lines
        for ai_tick, lbl in [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100"), (281.25, "281"), (1000, "1k")]:
            xx = x_of(ai_tick)
            p.line(xx, PY0, xx, PY1, fill=tint(VIOLET, 0.45) if ai_tick == 281.25 else GRID, width_px=1.0)
            p.text(xx, PY1 + 4, lbl, 11.5, fill=VIOLET if ai_tick == 281.25 else MUTED, anchor="ma", mono=True)
        for tf_tick, lbl in [(1, "1"), (10, "10"), (100, "100"), (1000, "1k"), (2250, "2.25k")]:
            yy = y_of(tf_tick)
            p.line(PX0, yy, PX1, yy, fill=GRID, width_px=1.0)
            p.text(PX0 - 6, yy, lbl, 11.5, fill=MUTED, anchor="rm", mono=True)

        p.text((PX0 + PX1) / 2, PY1 + 18, "Arithmetic Intensity (FLOP / B)", 12.5, fill=TEXT, bold=True, anchor="ma")
        p.text(14, 38, "TFLOP/s", 11.5, fill=TEXT, bold=True)

        # Vendor BF16 roof: 8.0 TB/s slope -> 2,250 TFLOP/s ceiling (ridge 281.25)
        x_r_vend = x_of(281.25)
        y_bf16_vend = y_of(2250.0)
        p.line(x_of(AMIN), y_of(AMIN * 8.0), x_r_vend, y_bf16_vend, fill=BLUE, width_px=2.0)
        p.line(x_r_vend, y_bf16_vend, PX1, y_bf16_vend, fill=BLUE, width_px=2.0)
        p.text(x_r_vend - 8, y_bf16_vend - 4, "B300 BF16 spec: 2,250 TFLOP/s · 8 TB/s", 11.5, fill=BLUE, bold=True, anchor="rb")

        # Measured BF16 roof: 6.72 TB/s STREAM -> 1,770.6 TFLOP/s (ridge 263.5)
        x_r_meas = x_of(263.5)
        y_bf16_meas = y_of(1770.6)
        p.dashed_line(x_of(AMIN), y_of(AMIN * 6.7207), x_r_meas, y_bf16_meas, fill=GREEN, width_px=1.6)
        p.dashed_line(x_r_meas, y_bf16_meas, PX1, y_bf16_meas, fill=GREEN, width_px=1.6)
        p.text(x_of(2.6), y_of(2.6 * 6.72) + 8, "measured 6.72 TB/s", 11.5, fill=GREEN, bold=True, anchor="la")

        # FP32 CUDA-core roof: 75 TFLOP/s (ridge 9.375)
        x_r_fp32 = x_of(9.375)
        y_fp32 = y_of(75.0)
        p.dashed_line(x_r_fp32, y_fp32, PX1, y_fp32, fill=AMBER, width_px=1.5)
        p.text(PX1 - 6, y_fp32 - 3, "FP32 SIMT roof: 75 TFLOP/s", 11.5, fill=AMBER, bold=True, anchor="rb")

        # Plot workloads up to `upto`
        for idx in range(upto):
            name, ai, tf, col, (dx, dy) = PTS[idx]
            cx, cy = x_of(ai), y_of(tf)
            p.circle(cx, cy, 4.5, fill=col, outline=WHITE, width_px=1.2)
            if dx == 0:
                anc = "mb" if dy < 0 else "ma"
            else:
                anc = "lm" if dx > 0 else "rm"
            p.text(cx + dx, cy + dy, name, 11.2, fill=col, bold=(idx == upto - 1 or upto == len(PTS)), anchor=anc)
        return p

    frames = [
        (draw_roof(0, "B300 Roofline: vendor spec vs measured STREAM / GEMM roofs",
                   "Sloped HBM ceiling (8.0 TB/s spec, 6.72 TB/s STREAM) meets BF16 peak (2,250 spec, 1,771 measured) at ~264–281 FLOP/B."), int(HOLD * 1.3)),
        (draw_roof(2, "Low-AI streaming & LLM decode: memory-bound",
                   "STREAM Add (AI = 0.17) and M=1 Decode GEMV / RMSNorm (AI = 1.0) hug the 6.72 TB/s HBM line at <0.3% of BF16 FLOP/s."), int(HOLD * 1.3)),
        (draw_roof(5, "Climbing the batch-size slope (M = 16 -> 128 -> 256)",
                   "Weight reuse grows linearly with batch M; near the 263.5 FLOP/B ridge (M = 256), pipeline/tile overhead leaves 68.6% of roof."), int(HOLD * 1.5)),
        (draw_roof(7, "B300 Roofline map: memory-bound slope to Tensor Core plateau",
                   "Prefill (M=2048, 1,663 TFLOP/s) and 8192³ GEMM (1,766–1,771 TFLOP/s) saturate B300's 1,100 W power-capped BF16 roof."), HOLD_LAST),
    ]
    return frames, [3]


GIFS = {
    "ch01-divergence": ch01_divergence,
    "ch01-latency-hiding": ch01_latency_hiding,
    "ch01-fig03": ch01_fig03,
}


def write(fid, frames, keys, out_dir, frames_dir):
    ims = [p.im.resize((960, 546), Image.LANCZOS) for p, _ in frames]
    durs = [d for _, d in frames]
    sheet = Image.new("RGB", (960, 546 * len(ims)))
    for i, f in enumerate(ims):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in ims]
    gif = os.path.join(out_dir, "web", fid + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)

    if isinstance(keys, int):
        keys = [keys]
    kf = [frames[k][0].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kf) * 728 + 8 * (len(kf) - 1)), (203, 213, 225))
    for i, f in enumerate(kf):
        strip.paste(f, (0, i * (728 + 8)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, fid + ".png"), optimize=True)
    strip.save(os.path.join(fig, fid + ".pdf"), "PDF", resolution=1280 / 5.75, creationDate=time.gmtime(0), modDate=time.gmtime(0))
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
        for i, f in enumerate(ims):
            f.save(os.path.join(frames_dir, "%s-%02d.png" % (fid, i)))
    print("%-24s %2d frames  %7d bytes  keys=%s" % (fid, len(ims), os.path.getsize(gif), keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    for fid, fn in GIFS.items():
        if a.only and fid not in a.only:
            continue
        frames, keys = fn()
        write(fid, frames, keys, a.out_dir, a.frames_dir)


if __name__ == "__main__":
    main()
