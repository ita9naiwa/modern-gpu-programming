#!/usr/bin/env python3
"""make_ch04_dbuf_gif.py -- ch04 animated figures:
  1. ch04-fig01: NVIDIA B300 (SM103) GEMM Optimization Journey Roofline (log-log, white-paper)
  2. ch04-dbuf-pipeline: Step 8 serial vs 2-stage (cp.async double-buffered) timeline

  python3 scripts/make_ch04_dbuf_gif.py [--out-dir DIR] [--frames-dir DIR]

Data: chapters/ch04.tex, "Step 8": 4 tiles, t_load = 1 us, t_comp = 2 us.
  serial     [load i][compute i] ...                     T = N (t_load + t_comp)                 = 12 us
  2-stage    [load 0][compute 0 + load 1] ...            T = t_load + t_comp + (N-1) max(...)    =  9 us
Both schedules are computed from those two numbers; the totals are asserted against the text (12 and 9).
Also renders ch04-fig01 across logged B300 4096^3 rungs (ch04_gemm_ladder_dsl_b300.log + ch04_tensor_core_ladder_b300.log).
Writes web/ch04-{fig01,dbuf-pipeline}.gif and figures/ch04-{fig01,dbuf-pipeline}.{png,pdf}. Deterministic.
"""
import argparse
import math
import os
import sys
import time
from PIL import Image, ImageDraw, ImageFont

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, "-B"] + sys.argv)

from gif_common import *

N, TL, TC = 4, 1, 2


def schedules():
    ser = []            # (kind, tile, start, end)
    t = 0
    for i in range(N):
        ser.append(("L", i, t, t + TL)); t += TL
        ser.append(("C", i, t, t + TC)); t += TC
    pipe = [("L", 0, 0, TL)]
    t = TL
    for i in range(N):
        pipe.append(("C", i, t, t + TC))
        if i + 1 < N:
            pipe.append(("L", i + 1, t, t + TL))
        t += TC if TC >= TL else TL
    return ser, pipe


SER, PIPE = schedules()
T_SER = max(e for *_, e in SER)
T_PIPE = max(e for *_, e in PIPE)
assert T_SER == N * (TL + TC) == 12
assert T_PIPE == TL + TC + (N - 1) * max(TL, TC) == 9

X0, U = 120, 40          # time axis origin and px per us
ROWS = {"ser": 84, "load": 170, "comp": 204}
BH = 28


def doing(sched, t):
    """what runs during the us interval (t-1, t]"""
    return [(k, i) for k, i, s, e in sched if s < t <= e]


def label(items):
    if not items:
        return "done"
    return " + ".join(("load %d" if k == "L" else "compute %d") % i for k, i in sorted(items, key=lambda a: a[0] != "C"))


def draw(t):
    p = Panel()
    p.text(14, 8, "Step 8 · Double buffering: overlap load and compute", 19, bold=True)
    p.text(14, 34, "4 tiles, load 1 µs, compute 2 µs", 14, fill=MUTED)
    for u in range(0, 13):
        x = X0 + u * U
        p.line(x, 66, x, 238, GRID, 0.7)
        p.text(x, 246, str(u), 14, fill=MUTED, anchor="ma")
    p.text(X0 + 12 * U + 2, 262, "µs", 14, fill=MUTED, anchor="ra")
    p.text(10, ROWS["ser"] + BH / 2, "single", 14, bold=True, anchor="lm")
    p.text(10, ROWS["ser"] + BH / 2 + 16, "buffer", 14, bold=True, anchor="lm")
    p.text(10, ROWS["load"] + BH / 2 - 8, "2-stage", 14, bold=True, anchor="lm")
    p.text(10, ROWS["load"] + BH / 2 + 8, "load", 14, fill=AMBER, anchor="lm")
    p.text(10, ROWS["comp"] + BH / 2, "compute", 14, fill=BLUE, anchor="lm")
    for sched, rows in ((SER, ("ser", "ser")), (PIPE, ("load", "comp"))):
        for k, i, s, e in sched:
            if s >= t:
                continue
            ee = min(e, t)
            col = AMBER if k == "L" else BLUE
            y = ROWS[rows[0] if k == "L" else rows[1]]
            full = e <= t
            p.rect(X0 + s * U, y, (ee - s) * U, BH, fill=tint(col, 0.75 if full else 0.35), outline=col, width=1.2)
            if full:
                p.text(X0 + (s + ee) / 2 * U, y + BH / 2, ("L%d" if k == "L" else "C%d") % i, 14, bold=True, anchor="mm", fill=col)
    # time cursor
    p.line(X0 + t * U, 62, X0 + t * U, 240, ROSE, 1.8)
    if t >= T_PIPE:
        p.line(X0 + T_PIPE * U, 160, X0 + T_PIPE * U, 236, ROSE, 1.2)
        p.text(X0 + T_PIPE * U - 8, 150, "2-stage: %d µs" % T_PIPE, 14, bold=True, fill=ROSE, anchor="rb")
    if t >= T_SER:
        p.text(X0 + T_SER * U - 8, ROWS["ser"] - 6, "single buffer: %d µs" % T_SER, 14, bold=True, fill=ROSE, anchor="rb")
    # caption: what runs in the last us
    p.text(14, 292, "t = %d µs   single: %s" % (t, label(doing(SER, t))), 14, fill=TEXT)
    p.text(14, 311, "              2-stage: %s" % label(doing(PIPE, t)), 14, fill=TEXT)
    if t >= T_SER:
        p.text(14, 337, "Every load after tile 0 hides behind compute: 9 µs instead of 12 µs.", 14, fill=MUTED)
    else:
        p.text(14, 337, "While tile i is computed from one stage, tile i+1 loads into the other (cp.async).", 14, fill=MUTED)
    return p


# ===================================================================== ch04-fig01: B300 Roofline Journey
RL_S = 3
RL_W, RL_H = 968, 528
RL_MINPT = 12

INK = (17, 24, 39)          # #111827
SLATE = (100, 116, 139)     # #64748b
HAIR = (203, 213, 225)      # #cbd5e1
HAIR_SUB = (223, 225, 230)  # #dfe1e6
PANEL_BG = (248, 250, 252)  # #f8fafc
P_BLUE = (37, 99, 235)      # #2563eb (HBM3e / memory-bound)
P_AMBER = (217, 119, 6)     # #d97706 (FP32 SIMT)
P_TEAL = (5, 150, 105)      # #059669 (BF16 Tensor Core)

_rl_fonts = {}


def rl_font(size, bold=False, mono=False):
    sz = max(size, RL_MINPT)
    k = (sz, bold, mono)
    if k not in _rl_fonts:
        _rl_fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(sz * RL_S)))
    return _rl_fonts[k]


def rl_twidth(s, size=12, bold=False, mono=False):
    return rl_font(size, bold, mono).getlength(s) / float(RL_S)


class RoofCanvas:
    def __init__(self):
        self.im = Image.new("RGB", (RL_W * RL_S, RL_H * RL_S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill=None, outline=None, width=1.0):
        self.d.rectangle(
            [x * RL_S, y * RL_S, (x + w) * RL_S - 1, (y + h) * RL_S - 1],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * RL_S))) if outline else 0,
        )

    def rrect(self, x, y, w, h, r=5, fill=None, outline=None, width=1.0):
        self.d.rounded_rectangle(
            [x * RL_S, y * RL_S, (x + w) * RL_S - 1, (y + h) * RL_S - 1],
            radius=int(round(r * RL_S)),
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * RL_S))) if outline else 0,
        )

    def line(self, x1, y1, x2, y2, fill=HAIR, width=1.2):
        self.d.line([x1 * RL_S, y1 * RL_S, x2 * RL_S, y2 * RL_S], fill=fill, width=max(1, int(round(width * RL_S))))

    def dashed(self, x1, y1, x2, y2, fill=HAIR, width=1.2, dash=6.0, gap=4.0):
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist <= 0:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + dash, dist)
            self.line(x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end, fill=fill, width=width)
            pos += dash + gap

    def arrow(self, x1, y1, x2, y2, fill=INK, width=1.6, head=5.5):
        self.line(x1, y1, x2, y2, fill=fill, width=width)
        a = math.atan2(y2 - y1, x2 - x1)
        pts = [
            (x2, y2),
            (x2 - head * math.cos(a - 0.48), y2 - head * math.sin(a - 0.48)),
            (x2 - head * math.cos(a + 0.48), y2 - head * math.sin(a + 0.48)),
        ]
        self.d.polygon([(px * RL_S, py * RL_S) for px, py in pts], fill=fill)

    def circle(self, cx, cy, r, fill=WHITE, outline=INK, width=1.6):
        self.d.ellipse(
            [(cx - r) * RL_S, (cy - r) * RL_S, (cx + r) * RL_S, (cy + r) * RL_S],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * RL_S))),
        )

    def diamond(self, cx, cy, r, fill=WHITE, outline=INK, width=1.5):
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        self.d.polygon([(px * RL_S, py * RL_S) for px, py in pts], fill=fill)
        for i in range(4):
            p1, p2 = pts[i], pts[(i + 1) % 4]
            self.line(p1[0], p1[1], p2[0], p2[1], fill=outline, width=width)

    def text(self, x, y, s, size=12, fill=INK, bold=False, mono=False, anchor="la"):
        self.d.text((x * RL_S, y * RL_S), s, font=rl_font(size, bold, mono), fill=fill, anchor=anchor)


PX0, PY0, PW, PH = 82, 62, 862, 372
PX1, PY1 = PX0 + PW, PY0 + PH
AI_MIN, AI_MAX = 0.1, 2000.0
TF_MIN, TF_MAX = 0.2, 3000.0


def rl_x(ai):
    return PX0 + PW * (math.log10(ai) - math.log10(AI_MIN)) / (math.log10(AI_MAX) - math.log10(AI_MIN))


def rl_y(tf):
    return PY1 - PH * (math.log10(tf) - math.log10(TF_MIN)) / (math.log10(TF_MAX) - math.log10(TF_MIN))


# Logged B300 4096^3 rungs (ch04_gemm_ladder_dsl_b300.log + ch04_tensor_core_ladder_b300.log)
RUNGS = [
    {
        "tag": "1 Naive",
        "ai": 0.15,
        "tf": 0.57,
        "col": P_BLUE,
        "lbl": "1 Naive · 0.57 TFLOP/s (~0.15 FLOP/B)",
        "box": (138, 384),
        "foot": "Step 1 (Naive): tx -> row causes 32-sector strided mA loads (0.57 TFLOP/s, ~0.15 FLOP/B).",
    },
    {
        "tag": "2 Coalesced",
        "ai": 1.0,
        "tf": 7.16,
        "col": P_BLUE,
        "lbl": "2 Coalesced · 7.16 TFLOP/s (~1.0 FLOP/B)",
        "box": (96, 196),
        "foot": "Step 2 (Coalesced): tx -> col coalesces mB/mC accesses for a 12.5x jump to 7.16 TFLOP/s.",
    },
    {
        "tag": "3 SMEM 32×32",
        "ai": 8.0,
        "tf": 10.17,
        "col": P_BLUE,
        "lbl": "3 SMEM 32×32 · 10.17 TFLOP/s (8.0 FLOP/B)",
        "box": (286, 316),
        "foot": "Step 3 (SMEM 32×32): staging sA, sB tiles lifts tile AI 8x rightward to 8.0 FLOP/B (10.17 TFLOP/s).",
    },
    {
        "tag": "4 1D Reg",
        "ai": 16.0,
        "tf": 12.53,
        "col": P_AMBER,
        "lbl": "4 1D Reg · 12.53 TFLOP/s (16.0 FLOP/B)",
        "box": (486, 352),
        "foot": "Step 4 (1D Reg): 8-element per-thread register column crosses the 9.38 FLOP/B FP32 ridge (12.53 TFLOP/s).",
    },
    {
        "tag": "5 2D Reg",
        "ai": 32.0,
        "tf": 27.17,
        "col": P_AMBER,
        "lbl": "5 2D Reg · 27.17 TFLOP/s (32.0 FLOP/B)",
        "box": (598, 274),
        "foot": "Step 5 (2D Reg): 8×8 rmem outer product cuts SMEM traffic per FMA, reaching 27.17 TFLOP/s at 32.0 FLOP/B.",
    },
    {
        "tag": "6 128-bit TiledCopy",
        "ai": 32.0,
        "tf": 38.71,
        "col": P_AMBER,
        "lbl": "6 128-bit TiledCopy · 38.71 TFLOP/s (32.0 FLOP/B)",
        "box": (596, 240),
        "foot": "Step 6 (128-bit TiledCopy): wide loads + transposed sA hit 38.71 TFLOP/s (cuBLAS FP32 = 65.43 TFLOP/s).",
    },
    {
        "tag": "9 Warp MMA BF16",
        "ai": 64.0,
        "tf": 207.2,
        "col": P_TEAL,
        "lbl": "9 Warp MMA BF16 · 207.2 TFLOP/s (64.0 FLOP/B)",
        "box": (678, 149),
        "foot": "Step 9 (Warp MMA BF16): ldmatrix + make_swizzle(3, 3, 3) + m16n8k16 breaks above FP32 to 207.2 TFLOP/s.",
    },
    {
        "tag": "10 tcgen05 + TMA + TMEM BF16",
        "ai": 480.0,
        "tf": 1520.8,
        "col": P_TEAL,
        "lbl": "10 tcgen05 + TMA + TMEM BF16 · 1,520.8 TFLOP/s (4096³)",
        "box": (728, 102),
        "foot": "B300 (SM103) logged 4096³ ladder: 0.57 -> 38.71 TFLOP/s FP32 -> 1,520.8 TFLOP/s CuTe tcgen05 (2,243.1 burst at 8192³).",
    },
]


def draw_roofline(upto):
    """upto in 0..len(RUNGS)-1: renders rungs 0..upto with settled labels; final frame has all rungs."""
    c = RoofCanvas()
    c.text(18, 10, "NVIDIA B300 (SM103) GEMM Optimization Journey Roofline", size=16, bold=True, fill=INK)
    badge = "Complete B300 Trajectory (4096³)" if upto == len(RUNGS) - 1 else f"Rung {upto + 1} of {len(RUNGS)} · {RUNGS[upto]['tag']}"
    c.text(RL_W - 18, 12, badge, size=12, bold=True, fill=RUNGS[upto]["col"], anchor="ra")
    c.line(18, 34, RL_W - 18, 34, fill=HAIR, width=1.0)

    # Plot panel background & log-log grid
    c.rect(PX0, PY0, PW, PH, fill=PANEL_BG, outline=HAIR, width=1.2)

    for ai_tick, ai_lbl in ((0.1, "0.1"), (1.0, "1"), (10.0, "10"), (100.0, "100"), (1000.0, "1,000"), (2000.0, "2,000")):
        xg = rl_x(ai_tick)
        if AI_MIN < ai_tick < AI_MAX:
            c.line(xg, PY0, xg, PY1, fill=HAIR_SUB, width=0.9)
        c.line(xg, PY1, xg, PY1 + 4, fill=SLATE, width=1.0)
        c.text(xg, PY1 + 7, ai_lbl, size=12, fill=SLATE, anchor="ma")

    for tf_tick, tf_lbl in ((0.2, "0.2"), (1.0, "1"), (10.0, "10"), (100.0, "100"), (1000.0, "1,000"), (3000.0, "3,000")):
        yg = rl_y(tf_tick)
        if TF_MIN < tf_tick < TF_MAX:
            c.line(PX0, yg, PX1, yg, fill=HAIR_SUB, width=0.9)
        c.line(PX0 - 4, yg, PX0, yg, fill=SLATE, width=1.0)
        c.text(PX0 - 8, yg, tf_lbl, size=12, fill=SLATE, anchor="rm")

    # Axis titles
    c.text((PX0 + PX1) / 2, PY1 + 26, "Operational Intensity (FLOP/B)", size=13, bold=True, fill=INK, anchor="ma")
    c.text(18, 42, "Throughput (TFLOP/s)", size=12, bold=True, fill=INK, anchor="la")

    # Ridge guides: FP32 (9.375 FLOP/B) and BF16 (281.25 FLOP/B)
    x_r_fp32, y_fp32 = rl_x(75.0 / 8.0), rl_y(75.0)
    x_r_bf16, y_bf16 = rl_x(2250.0 / 8.0), rl_y(2250.0)
    c.dashed(x_r_fp32, y_fp32, x_r_fp32, PY1, fill=tint(P_AMBER, 0.55), width=1.0, dash=4, gap=4)
    c.dashed(x_r_bf16, y_bf16, x_r_bf16, PY1, fill=tint(P_TEAL, 0.55), width=1.0, dash=4, gap=4)

    # Ridge callout pills inside top/bottom clear zones
    c.rrect(x_r_fp32 - 46, PY1 - 22, 92, 18, r=3, fill=WHITE, outline=tint(P_AMBER, 0.55), width=0.9)
    c.text(x_r_fp32, PY1 - 13, "ridge 9.38", size=12, bold=True, fill=P_AMBER, anchor="mm")
    c.rrect(x_r_bf16 - 54, PY1 - 22, 108, 18, r=3, fill=WHITE, outline=tint(P_TEAL, 0.55), width=0.9)
    c.text(x_r_bf16, PY1 - 13, "ridge 281.25", size=12, bold=True, fill=P_TEAL, anchor="mm")

    # Ceilings:
    # 1) STREAM 6.72 TB/s dashed line (0.1 -> 2250/6.72 = 334.82 FLOP/B)
    ai_stream_top = 2250.0 / 6.72
    c.dashed(rl_x(AI_MIN), rl_y(6.72 * AI_MIN), rl_x(ai_stream_top), rl_y(2250.0), fill=tint(P_BLUE, 0.72), width=1.4, dash=6, gap=4)
    # 2) Spec 8.0 TB/s solid HBM3e line (0.1 -> 281.25 FLOP/B)
    c.line(rl_x(AI_MIN), rl_y(8.0 * AI_MIN), x_r_bf16, y_bf16, fill=P_BLUE, width=2.2)
    # 3) Horizontal 75 TFLOP/s FP32 SIMT ceiling
    c.dashed(x_r_fp32, y_fp32, PX1, y_fp32, fill=P_AMBER, width=2.0, dash=7, gap=4)
    # 4) Horizontal 2,250 TFLOP/s BF16 Tensor Core ceiling
    c.line(x_r_bf16, y_bf16, PX1, y_bf16, fill=P_TEAL, width=2.4)

    # Ceiling labels in clear open zones (zero line collisions)
    w_tc = rl_twidth("BF16 Tensor Core ceiling: 2,250 TFLOP/s", 12, True) + 16
    c.dashed(96 + w_tc, y_bf16, x_r_bf16, y_bf16, fill=tint(P_TEAL, 0.45), width=1.0, dash=3, gap=4)
    c.rrect(96, 68, w_tc, 22, r=4, fill=WHITE, outline=tint(P_TEAL, 0.5), width=1.0)
    c.text(104, 79, "BF16 Tensor Core ceiling: 2,250 TFLOP/s", size=12, bold=True, fill=P_TEAL, anchor="lm")

    w_bw = rl_twidth("HBM3e: 8.0 TB/s (6.72 TB/s STREAM)", 12, True) + 16
    c.rrect(96, 98, w_bw, 22, r=4, fill=WHITE, outline=tint(P_BLUE, 0.5), width=1.0)
    c.text(104, 109, "HBM3e: 8.0 TB/s (6.72 TB/s STREAM)", size=12, bold=True, fill=P_BLUE, anchor="lm")
    c.line(96 + w_bw / 2, 120, rl_x(4.0), rl_y(32.0) - 3, fill=tint(P_BLUE, 0.55), width=1.0)

    w_fp = rl_twidth("FP32 SIMT ceiling: 75 TFLOP/s", 12, True) + 16
    c.rrect(PX1 - w_fp - 8, y_fp32 - 21, w_fp, 18, r=3, fill=WHITE, outline=tint(P_AMBER, 0.5), width=0.9)
    c.text(PX1 - 16, y_fp32 - 12.0, "FP32 SIMT ceiling: 75 TFLOP/s", size=12, bold=True, fill=P_AMBER, anchor="rm")

    # Trajectory segments up to `upto`
    pts_xy = [(rl_x(r["ai"]), rl_y(r["tf"])) for r in RUNGS]
    for i in range(upto):
        x1, y1 = pts_xy[i]
        x2, y2 = pts_xy[i + 1]
        dx, dy = x2 - x1, y2 - y1
        d = math.hypot(dx, dy)
        if d > 14:
            sh = 6.5
            c.arrow(x1 + dx / d * 5.5, y1 + dy / d * 5.5, x2 - dx / d * sh, y2 - dy / d * sh,
                    fill=RUNGS[i + 1]["col"], width=1.7, head=5.2)
        else:
            c.line(x1, y1, x2, y2, fill=RUNGS[i + 1]["col"], width=1.7)

    # Reference markers when Step 6 / Step 10 are visible
    if upto >= 5:
        cx_fp, cy_fp = rl_x(46.0), rl_y(65.43)
        c.diamond(cx_fp, cy_fp, 4.8, fill=WHITE, outline=P_AMBER, width=1.6)
        lbl_fp = "cuBLAS FP32: 65.43 TFLOP/s (4096³)"
        wf = rl_twidth(lbl_fp, 12, True) + 16
        bx_fp, by_fp = cx_fp + 14, cy_fp + 3
        c.line(cx_fp + 5, cy_fp + 1, bx_fp, by_fp + 9.5, fill=tint(P_AMBER, 0.6), width=1.0)
        c.rrect(bx_fp, by_fp, wf, 19, r=3, fill=WHITE, outline=tint(P_AMBER, 0.5), width=0.9)
        c.text(bx_fp + 8, by_fp + 9.5, lbl_fp, size=12, fill=P_AMBER, bold=True, anchor="lm")

    if upto >= 7:
        # cuBLASLt 4096^3 (1,953.4 TFLOP/s @ 700.9 FLOP/B) & 8192^3 burst (2,243.1 TFLOP/s @ 1,365 FLOP/B)
        cx_lt, cy_lt = rl_x(700.9), rl_y(1953.4)
        cx_pk, cy_pk = rl_x(1365.3), rl_y(2243.1)
        c.dashed(pts_xy[7][0] + 5, pts_xy[7][1] - 1, cx_lt - 5, cy_lt + 1, fill=tint(P_TEAL, 0.7), width=1.3, dash=4, gap=3)
        c.dashed(cx_lt + 5, cy_lt, cx_pk - 5, cy_pk, fill=tint(P_TEAL, 0.7), width=1.3, dash=4, gap=3)
        c.diamond(cx_lt, cy_lt, 4.8, fill=WHITE, outline=P_TEAL, width=1.6)
        c.diamond(cx_pk, cy_pk, 4.8, fill=tint(P_TEAL, 0.25), outline=P_TEAL, width=1.6)

    # Rung callout pills + leader lines, then dots on top
    for i in range(upto + 1):
        r = RUNGS[i]
        px, py = pts_xy[i]
        bx, by = r["box"]
        is_hot = (i == upto) and (upto < len(RUNGS) - 1)
        if i == 7:
            l1 = "10 tcgen05 + TMA + TMEM"
            l2 = "BF16: 1,520.8 TFLOP/s (4096³)"
            l3 = "1,953.4 cuBLASLt · 2,243.1 (8192³)"
            bw = max(rl_twidth(l1, 12, True), rl_twidth(l2, 12, True), rl_twidth(l3, 12, False)) + 16
            bh = 46
            bx = PX1 - bw - 8
            by = 97
            c.line(px, py + 5, max(px, bx + 12), by, fill=tint(r["col"], 0.65), width=1.2)
            c.line(rl_x(700.9), rl_y(1953.4) + 5, rl_x(700.9), by, fill=tint(r["col"], 0.45), width=1.0)
            c.line(rl_x(1365.3), rl_y(2243.1) + 5, min(rl_x(1365.3), bx + bw - 10), by, fill=tint(r["col"], 0.45), width=1.0)
            c.rrect(bx, by, bw, bh, r=4, fill=tint(r["col"], 0.10) if is_hot else WHITE,
                    outline=r["col"] if (is_hot or upto == len(RUNGS) - 1) else tint(r["col"], 0.55),
                    width=1.6 if is_hot else 1.1)
            c.text(bx + 8, by + 10, l1, size=12, bold=True, fill=INK, anchor="lm")
            c.text(bx + 8, by + 23, l2, size=12, bold=True, fill=r["col"], anchor="lm")
            c.text(bx + 8, by + 36, l3, size=12, bold=False, fill=SLATE, anchor="lm")
        elif i == 6:
            l1 = "9 Warp MMA BF16"
            l2 = "207.2 TFLOP/s (64.0 FLOP/B)"
            bw = max(rl_twidth(l1, 12, True), rl_twidth(l2, 12, False)) + 16
            bh = 33
            c.line(px + 5, py, bx, by + bh / 2, fill=tint(r["col"], 0.65), width=1.1)
            c.rrect(bx, by, bw, bh, r=4, fill=tint(r["col"], 0.12) if is_hot else WHITE,
                    outline=r["col"] if is_hot else tint(r["col"], 0.55),
                    width=1.6 if is_hot else 1.0)
            c.text(bx + 8, by + 9.5, l1, size=12, bold=True, fill=INK, anchor="lm")
            c.text(bx + 8, by + 23.5, l2, size=12, bold=False, fill=r["col"], anchor="lm")
        else:
            bw = rl_twidth(r["lbl"], 12, True) + 14
            bh = 20
            bx = min(max(bx, PX0 + 6), PX1 - bw - 6)
            # Connect nearest point on pill box to (px, py)
            tx_cl = min(max(px, bx + 8), bx + bw - 8)
            ty_cl = by if py < by else (by + bh if py > by + bh else by + bh / 2)
            if ty_cl == by + bh / 2:
                tx_cl = bx if px < bx else bx + bw
            c.line(px, py, tx_cl, ty_cl, fill=tint(r["col"], 0.65), width=1.1)
            c.rrect(bx, by, bw, bh, r=4, fill=tint(r["col"], 0.12) if is_hot else WHITE,
                    outline=r["col"] if is_hot else tint(r["col"], 0.55),
                    width=1.6 if is_hot else 1.0)
            c.text(bx + 7, by + bh / 2, r["lbl"], size=12, bold=True, fill=INK, anchor="lm")

    for i in range(upto + 1):
        px, py = pts_xy[i]
        col = RUNGS[i]["col"]
        if i == upto and upto < len(RUNGS) - 1:
            c.circle(px, py, 7.2, fill=tint(col, 0.25), outline=col, width=1.4)
        c.circle(px, py, 4.6, fill=col, outline=WHITE, width=1.4)

    # Bottom summary strip (concise, zero defensive disclaimers)
    c.rrect(18, RL_H - 38, RL_W - 36, 26, r=4, fill=PANEL_BG, outline=HAIR, width=1.0)
    c.text(28, RL_H - 25, RUNGS[upto]["foot"], size=12, fill=INK, anchor="lm")
    return c.im


def write_roofline(out_dir, frames_dir=None):
    raw_hi = [draw_roofline(i) for i in range(len(RUNGS))]
    fig_dir = os.path.join(out_dir, "figures")
    web_dir = os.path.join(out_dir, "web")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(web_dir, exist_ok=True)

    # Static PNG & PDF from settled final frame (all rungs labeled cleanly)
    out_w = 1440
    out_h = int(round(RL_H * out_w / RL_W))
    final_im = raw_hi[-1].resize((out_w, out_h), Image.LANCZOS)
    png_path = os.path.join(fig_dir, "ch04-fig01.png")
    pdf_path = os.path.join(fig_dir, "ch04-fig01.pdf")
    final_im.save(png_path, optimize=True)
    final_im.save(
        pdf_path,
        "PDF",
        resolution=out_w / 5.75,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )

    # Animated GIF across the 8 trajectory steps
    gw = 960
    gh = int(round(RL_H * gw / RL_W))
    frames = [im.resize((gw, gh), Image.LANCZOS) for im in raw_hi]
    durations = [1150] * (len(frames) - 1) + [3200]
    sheet = Image.new("RGB", (gw, gh * len(frames)))
    for i, f in enumerate(frames):
        sheet.paste(f, (0, gh * i))
    pal = sheet.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    gif_path = os.path.join(web_dir, "ch04-fig01.gif")
    q[0].save(gif_path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(os.path.join(frames_dir, "ch04-fig01-%02d.png" % i))
    print(f"{gif_path}: {len(frames)} frames, {os.path.getsize(gif_path)} bytes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    write_roofline(a.out_dir, frames_dir=a.frames_dir)
    panels = [draw(t) for t in range(1, T_SER + 1)]
    write_all("ch04-dbuf-pipeline", panels, [4, len(panels) - 1], a.out_dir, hold_ms=900, last_ms=3000,
              frames_dir=a.frames_dir)


if __name__ == "__main__":
    main()
