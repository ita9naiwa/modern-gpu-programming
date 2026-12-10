#!/usr/bin/env python3
"""ch01_make_figures.py -- repo-self-contained static stand-in generator for ch01-fig04.

  python3 figures/src/ch01_make_figures.py [REPO_DIR]

Generates figures/ch01-fig04.{png,pdf} in the book's white-paper sans-serif style with ZERO
external source dependencies, matching web/ch01-fig04.html's exact default B300 state:
  (a) Log-log Roofline across B300 (2,250 TFLOP/s · 8 TB/s), H100 (989 · 3.35), and A100 (312 · 2.04),
      highlighting default GEMV (BF16, n=4096, AI = 1.00 FLOP/B -> 8.0 TFLOP/s, memory-bound)
      alongside FP32 VecAdd (AI = 0.083) and BF16 GEMM (n=4096, AI = 1,365 -> 2,250 TFLOP/s)
  (b) B300 Occupancy resource bars (128 threads/CTA, 64 regs/thread, 0 KiB SMEM -> 8 CTAs/SM = 50.0%)
  (c) Little's Law & Scheduler summary (L = 600 cycles -> 15.6 KiB/SM needed; 1,024 resident threads *
      1 load * 16 B (128-bit, 4×Float32) = 16.0 KiB in flight -> 100% HBM bandwidth cover)
"""
import math
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
FIG = REPO / "figures"

S = 3
LW, LH = 820, 396
WHITE = (255, 255, 255)
CELL = (248, 250, 252)
GRID = (223, 225, 230)
TEXT = (17, 24, 39)
MUTED = (71, 85, 105)
BLUE = (37, 99, 235)
AMBER = (217, 119, 6)
GREEN = (5, 150, 105)
ROSE = (220, 38, 38)
VIOLET = (124, 58, 237)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_fonts = {}


def font(sz, bold=False, mono=False):
    k = (sz, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(sz * S)))
    return _fonts[k]


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


def build_lab_standin() -> Image.Image:
    im = Image.new("RGB", (LW * S, LH * S), WHITE)
    d = ImageDraw.Draw(im)

    def rect(x, y, w, h, fill=None, outline=None, wpx=1.0):
        d.rectangle(
            [x * S, y * S, (x + w) * S - 1, (y + h) * S - 1],
            fill=fill,
            outline=outline,
            width=max(1, int(round(wpx * S))) if outline else 0,
        )

    def line(x1, y1, x2, y2, fill=MUTED, wpx=1.0):
        d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(wpx * S))))

    def dashed(x1, y1, x2, y2, fill=MUTED, wpx=1.2, dash=6, gap=4):
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + dash, dist)
            line(x1 + ux * pos, y1 + uy * end, x1 + ux * end, y1 + uy * end, fill=fill, wpx=wpx) if False else line(
                x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end, fill=fill, wpx=wpx
            )
            pos += dash + gap

    def txt(x, y, s, sz=11.5, fill=TEXT, bold=False, mono=False, anchor="la"):
        d.text((x * S, y * S), str(s), font=font(sz, bold, mono), fill=fill, anchor=anchor)

    # Outer card header
    rect(8, 8, LW - 16, LH - 16, fill=WHITE, outline=GRID, wpx=1.2)
    txt(20, 18, "Interactive Lab Default State — Roofline · Occupancy · Little's Law (B300, BF16 GEMV n=4096)", 13.5, bold=True)
    line(20, 42, LW - 20, 42, fill=GRID, wpx=1.0)

    # ---------------- Left Panel (a): Multi-GPU Roofline ----------------
    PX0, PY0, PX1, PY1 = 58, 68, 434, 336
    txt(20, 49, "(a) Roofline (B300 vs H100 vs A100)", 12, bold=True)
    rect(PX0, PY0, PX1 - PX0, PY1 - PY0, fill=CELL, outline=GRID, wpx=1.0)
    AMIN, AMAX = 0.0625, 8192.0
    TMIN, TMAX = 0.1, 4500.0

    def x_of(ai):
        return PX0 + (math.log2(ai) - math.log2(AMIN)) / (math.log2(AMAX) - math.log2(AMIN)) * (PX1 - PX0)

    def y_of(tf):
        return PY1 - (math.log10(tf) - math.log10(TMIN)) / (math.log10(TMAX) - math.log10(TMIN)) * (PY1 - PY0)

    for ai_t, lb in [(0.25, "1/4"), (1, "1"), (4, "4"), (16, "16"), (64, "64"), (256, "256"), (1024, "1k"), (4096, "4k")]:
        xx = x_of(ai_t)
        line(xx, PY0, xx, PY1, fill=GRID, wpx=0.8)
        txt(xx, PY1 + 4, lb, 10, fill=MUTED, mono=True, anchor="ma")
    for tf_t, lb in [(1, "1"), (10, "10"), (100, "100"), (1000, "1k")]:
        yy = y_of(tf_t)
        line(PX0, yy, PX1, yy, fill=GRID, wpx=0.8)
        txt(PX0 - 5, yy, lb, 10, fill=MUTED, mono=True, anchor="rm")

    txt((PX0 + PX1) / 2, PY1 + 20, "Arithmetic Intensity (FLOP / B)", 11, fill=TEXT, bold=True, anchor="ma")
    txt(18, 68, "TFLOP/s", 10.5, fill=MUTED, bold=True)

    # A100: 312 TFLOP/s, 2.04 TB/s (ridge 152.9)
    xr_a = x_of(312.0 / 2.039)
    ya = y_of(312.0)
    dashed(x_of(AMIN), y_of(AMIN * 2.039), xr_a, ya, fill=MUTED, wpx=1.2)
    dashed(xr_a, ya, PX1, ya, fill=MUTED, wpx=1.2)
    rect(PX1 - 172, ya + 3, 168, 13, fill=CELL)
    txt(PX1 - 6, ya + 4, "A100: 312 TFLOP/s · 2.04 TB/s", 9.6, fill=MUTED, anchor="ra")

    # H100: 989 TFLOP/s, 3.35 TB/s (ridge 295.2)
    xr_h = x_of(989.0 / 3.35)
    yh = y_of(989.0)
    dashed(x_of(AMIN), y_of(AMIN * 3.35), xr_h, yh, fill=AMBER, wpx=1.4)
    dashed(xr_h, yh, PX1, yh, fill=AMBER, wpx=1.4)
    rect(PX1 - 176, yh + 3, 172, 13, fill=CELL)
    txt(PX1 - 6, yh + 4, "H100: 989 TFLOP/s · 3.35 TB/s", 9.6, fill=AMBER, bold=True, anchor="ra")

    # B300: 2,250 TFLOP/s, 8.0 TB/s (ridge 281.25)
    xr_b = x_of(281.25)
    yb = y_of(2250.0)
    line(x_of(AMIN), y_of(AMIN * 8.0), xr_b, yb, fill=BLUE, wpx=2.0)
    line(xr_b, yb, PX1, yb, fill=BLUE, wpx=2.0)
    dashed(xr_b, PY0, xr_b, PY1, fill=tint(VIOLET, 0.65), wpx=1.0)
    txt(xr_b - 5, PY1 - 14, "ridge 281 FLOP/B", 9.8, fill=VIOLET, bold=True, anchor="ra")
    txt(PX1 - 6, yb - 6, "B300: 2,250 TFLOP/s · 8 TB/s", 10, fill=BLUE, bold=True, anchor="rb")

    # Reference preset dots: VecAdd (AI=0.083, 0.67) and GEMM 4096^3 (AI=1365, 2250)
    for ai_p, tf_p, lb, dx, dy in [
        (1.0 / 12.0, 8.0 / 12.0, "VecAdd (0.083)", 7, 8),
        (1365.33, 2250.0, "GEMM 4096³", -8, 12),
    ]:
        px, py = x_of(ai_p), y_of(tf_p)
        d.ellipse([(px - 3.8) * S, (py - 3.8) * S, (px + 3.8) * S, (py + 3.8) * S], fill=WHITE, outline=TEXT, width=max(1, int(1.3 * S)))
        txt(px + dx, py + dy, lb, 9.6, fill=TEXT, anchor="lm" if dx > 0 else "rm")

    # Default dot: GEMV (BF16, n=4096): AI = 1.00 FLOP/B, 8.0 TFLOP/s (memory-bound, 0.36% of BF16 roof)
    cx, cy = x_of(1.0), y_of(8.0)
    d.ellipse([(cx - 4.8) * S, (cy - 4.8) * S, (cx + 4.8) * S, (cy + 4.8) * S], fill=GREEN, outline=WHITE, width=S)
    rect(134, 214, 206, 40, fill=WHITE, outline=GREEN, wpx=1.1)
    line(cx + 4, cy + 2, 134, 232, fill=GREEN, wpx=1.1)
    txt(142, 220, "Default: BF16 GEMV (n=4096)", 10.2, fill=GREEN, bold=True)
    txt(142, 236, "AI = 1.0 FLOP/B → 8.0 TFLOP/s", 9.8, fill=TEXT)

    # ---------------- Right Top Panel (b): B300 Occupancy ----------------
    RX0, RX1 = 452, 804
    txt(RX0, 49, "(b) B300 Occupancy (128 thr, 64 regs, 0 KiB)", 12, bold=True)
    rect(RX0, 68, RX1 - RX0, 134, fill=CELL, outline=GRID, wpx=1.0)
    bars = [
        ("Thread slots", 16, 16, BLUE, "16 CTAs/SM"),
        ("Registers (64/thr)", 8, 16, ROSE, "8 CTAs/SM (limit)"),
        ("Shared mem (0 KiB)", 32, 16, BLUE, "no limit (32 CTAs)"),
        ("CTA slot ceiling", 32, 16, BLUE, "32 CTAs/SM"),
    ]
    for idx, (lbl, val, cap, col, tag) in enumerate(bars):
        by = 78 + idx * 24
        txt(RX0 + 10, by + 6, lbl, 10.2, fill=MUTED, anchor="lm")
        bx, bw = RX0 + 122, 96
        rect(bx, by, bw, 13, fill=WHITE, outline=GRID, wpx=0.8)
        rect(bx, by, bw * min(val / float(cap), 1.0), 13, fill=tint(col, 0.78))
        txt(bx + bw + 6, by + 6, tag, 9.6, fill=col if col == ROSE else TEXT, bold=(col == ROSE), mono=True, anchor="lm")
    txt(RX0 + 10, 180, "Result: 8 CTAs × 4 warps = 32 / 64 warps = 50.0% occ", 10.0, fill=TEXT, bold=True)

    # ---------------- Right Bottom Panel (c): Little's Law ----------------
    txt(RX0, 214, "(c) Little's Law & 128-Bit Load Coverage", 12, bold=True)
    rect(RX0, 234, RX1 - RX0, 138, fill=CELL, outline=GRID, wpx=1.0)
    cards = [
        ("Load width", "16 B (128-bit, 4×Float32)", BLUE),
        ("In flight / thread", "1 load (16 B/thread)", TEXT),
        ("Need (L = 600 cyc)", "15.6 KiB/SM (8 TB/s @ 2.032 GHz)", AMBER),
        ("Have (1,024 thr/SM)", "16.0 KiB/SM → 100% HBM BW cover", GREEN),
        ("Scheduler (c = 8)", "8 warps × 8 = 64 / 608 (10.5%)", MUTED),
    ]
    for idx, (k, v, col) in enumerate(cards):
        cy_row = 246 + idx * 24
        txt(RX0 + 10, cy_row, k + ":", 9.6, fill=MUTED)
        txt(RX1 - 10, cy_row, v, 9.6, fill=col, bold=(col in (BLUE, GREEN)), anchor="ra")

    return im


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    im = build_lab_standin()
    out_png = im.resize((1640, 792), Image.LANCZOS)
    out_png.save(FIG / "ch01-fig04.png", optimize=True)
    out_png.save(
        FIG / "ch01-fig04.pdf",
        "PDF",
        resolution=1640 / 5.75,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )
    print(f"ch01_make_figures: wrote {FIG / 'ch01-fig04.png'} and .pdf")


if __name__ == "__main__":
    main()
