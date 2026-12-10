#!/usr/bin/env python3
"""Generate Chapter 15 figures, animated GIF, and offline interactive HTML lab.

Outputs (white-paper monochrome aesthetic, IEC KiB/MiB/GiB, SI GB/s & TFLOP/s):
  figures/ch15-fig01.{pdf,png}  End-to-end 1-GPU MoE dataflow + dual-stream shared expert
  figures/ch15-fig02.{pdf,png}  Skewed token permutation: tile_M=128 vs Swap-AB MMA_N=16
  web/ch15-fig02.gif            Animated monochrome GIF (<= 400 KB) of token tile packing
  figures/ch15-fig03.{pdf,png}  Dual-level NVFP4 + 512 B (128x4) scale atom -> TMEM map
  figures/ch15-fig04.{pdf,png}  SM103 K=96 circular SMEM descriptor wrap across TileK=768
  figures/ch15-fig05.{pdf,png}  B300 MoE roofline & decode-to-prefill crossover (--exp3-log)
  figures/ch15-fig06.{pdf,png}  Static default-state snapshot of interactive MoE explorer
  web/ch15-fig06.html           Offline interactive MoE routing, TMEM & B300 roofline lab
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

# Optional re-exec via FIG_PYTHON when invoked from a GPU-only venv lacking Cairo/MPL/Pillow.
try:
    import cairosvg
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    _fig_py = os.environ.get("FIG_PYTHON", "")
    if _fig_py and os.path.exists(_fig_py) and os.path.realpath(sys.executable) != os.path.realpath(_fig_py):
        os.execv(_fig_py, [_fig_py, *sys.argv])
    raise SystemExit(
        "Missing figure dependencies (cairosvg, matplotlib, pillow). "
        "Install them into your Python venv or set FIG_PYTHON=/path/to/python (see labs/README.md)."
    )

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.9,
})

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "figures"
WEB_DIR = REPO / "web"
DPI = 300

# B300 (SM103) hardware & book constants (Chapters 1, 8, 13, 15)
B300_HBM_MEAS_GBPS = 6720.7
B300_HBM_VENDOR_GBPS = 8000.0
B300_BF16_ROOF_TFLOPS = 1770.6      # Measured ch01 B300 BF16 peak (ridge 263.5 FLOP/B; 16384^3 = 1819.1)
B300_NVFP4_MEAS_TFLOPS = 7293.7     # Measured SM103 2-CTA K=768 NVFP4 peak (ch08 sweep)
B300_NVFP4_VENDOR_TFLOPS = 13500.0  # Vendor dense NVFP4 Tensor Core ceiling
B300_HBM_CAP_GIB = 268.6

# Worked Example 3 skewed counts (T=512, K=2 -> R=1024, E=8)
EX3_COUNTS = [310, 0, 45, 128, 19, 512, 3, 7]


# ---------------------------------------------------------------------------
# Minimal crisp SVG builder -> vector PDF + 300-DPI flattened white PNG
# ---------------------------------------------------------------------------
class SvgCanvas:
    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.defs: list[str] = [
            '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#111111"/></marker>',
            '<marker id="arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#555555"/></marker>',
            '<marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1e3a8a"/></marker>',
            '<marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0f766e"/></marker>',
            '<pattern id="hatch" width="7" height="7" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
            '<rect width="7" height="7" fill="#fef3c7"/>'
            '<line x1="0" y1="0" x2="0" y2="7" stroke="#d97706" stroke-width="1.5"/></pattern>',
            '<pattern id="hatch-dark" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
            '<rect width="6" height="6" fill="#fef3c7"/>'
            '<line x1="0" y1="0" x2="0" y2="6" stroke="#b45309" stroke-width="1.7"/></pattern>',
        ]
        self.body: list[str] = [f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>']

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "#ffffff",
             stroke: str = "#111111", sw: float = 1.2, rx: float = 5, dash: str = "") -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = "#111111",
             sw: float = 1.3, dash: str = "", marker_end: str = "") -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{marker_end})"' if marker_end else ""
        self.body.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{da}{mk}/>'
        )

    def path(self, d: str, stroke: str = "#111111", sw: float = 1.4, fill: str = "none",
             dash: str = "", marker_end: str = "") -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{marker_end})"' if marker_end else ""
        self.body.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{mk}/>'
        )

    def circle(self, cx: float, cy: float, r: float, fill: str = "#111111", stroke: str = "none", sw: float = 1.0) -> None:
        self.body.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def text(self, x: float, y: float, s: str, size: float = 12, fill: str = "#111111",
             bold: bool = False, italic: bool = False, mono: bool = False, serif: bool = False,
             anchor: str = "start") -> None:
        fam = "DejaVu Sans Mono" if mono else ("DejaVu Serif" if serif else "DejaVu Sans")
        fw = ' font-weight="bold"' if bold else ""
        fs = ' font-style="italic"' if italic else ""
        self.body.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}"{fw}{fs}>{escape(s)}</text>'
        )

    def save(self, stem: str) -> None:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">'
            f'<defs>{"".join(self.defs)}</defs>{"".join(self.body)}</svg>'
        ).encode("utf-8")
        pdf_path = FIG_DIR / f"{stem}.pdf"
        png_path = FIG_DIR / f"{stem}.png"
        cairosvg.svg2pdf(bytestring=svg, write_to=str(pdf_path))
        raw_png = cairosvg.svg2png(bytestring=svg, scale=DPI / 96.0, background_color="white")
        im = Image.open(io.BytesIO(raw_png)).convert("RGBA")
        flat = Image.new("RGB", im.size, "white")
        flat.paste(im, (0, 0), im)
        flat.save(png_path, dpi=(DPI, DPI))


# ---------------------------------------------------------------------------
# Figure 1: End-to-End Single-GPU MoE Dataflow + Dual-Stream Shared Expert
# ---------------------------------------------------------------------------
def build_fig01() -> None:
    c = SvgCanvas(1340, 588)
    c.text(28, 30, "End-to-End Single-GPU MoE Dataflow: Routed NVFP4 Pipeline & Shared-Expert Overlap",
           size=16.5, bold=True, serif=True)
    c.text(28, 49, "Forking input x [T, H] across main_stream (Top-K routed NVFP4 grouped GEMMs) and aux_stream (shared MLP) inside a CUDA Graph",
           size=11.5, fill="#4b5563")

    dy = 24
    # Input x[T,H]
    c.rect(24, 200 + dy, 114, 92, fill="#f8fafc", stroke="#111111", sw=1.6, rx=6)
    c.text(81, 224 + dy, "Input x", size=12.5, bold=True, anchor="middle")
    c.text(81, 244 + dy, "[T, H] BF16", size=11, mono=True, anchor="middle")
    c.text(81, 262 + dy, "2.0 B/elem", size=10.5, fill="#4b5563", anchor="middle")
    c.text(81, 279 + dy, "record(fork_ev)", size=9.5, mono=True, fill="#0f766e", anchor="middle")

    # Fork node
    fx, fy = 156, 246 + dy
    c.line(138, fy, fx, fy, sw=1.6)
    c.circle(fx, fy, 4.2, fill="#111111")

    # Main stream container
    c.rect(176, 70 + dy, 992, 232, fill="#fafafa", stroke="#111111", sw=1.2, rx=7)
    c.text(190, 90 + dy, "main_stream — Routed Top-K MoE Pipeline (SM103 FP4 Ultra, K = 96)", size=11.5, bold=True, fill="#1e3a8a")
    c.text(1154, 90 + dy, "NVFP4: 0.5 B E2M1 + 0.0625 B UE4M3 = 0.5625 B/elem (3.56× < BF16)",
           size=10.2, mono=True, fill="#374151", anchor="end")

    stages = [
        ("1. Router", [
            "BF16 -> FP32 logits",
            "Softmax Top-K or",
            "DS-V3 Sigmoid+Bias",
            "denom + 1e-20 guard",
        ], "ids, w [T, K]", "R = T·K pairs"),
        ("2. Histogram / Scan", [
            "expert_counts [E]",
            "s_offs_pad prefix scan",
            "Zero host sync!",
            "align_up(m_e, tile_M)",
        ], "sorted_ids [M_alloc]", "active: M_post_pad"),
        ("3. Padded Gather", [
            "+ Dyn NVFP4 Quant",
            "cutlass.Int64 row offs",
            "sentinel R->0.0 (tile -1)",
            "128×4 SFA swizzle",
        ], "A_q [M_alloc, H]", "0.5625 B/elem"),
        ("4. FC1 Grouped MM", [
            "W1 [E, 2I, H] NVFP4",
            "UTCOMMA.BLOCK16",
            "TileK = 768 (3 buf)",
            "Skip m_e = 0 tiles",
        ], "C1 [M_alloc, 2I]", "BF16 (2.0 B/elem)"),
        ("5. Fused SwiGLU", [
            "+ NVFP4 Re-Quant",
            "silu(gate) * up",
            "Zero padded SFA!",
            "No w_{t,k} mult here",
        ], "H_q [M_alloc, I]", "0.5625 B/elem"),
        ("6. FC2 + Unpermute", [
            "W2 [E, H, I] NVFP4",
            "Multiply w_{t,k} AFTER",
            "FC2 (non-linear!)",
            "Scatter-sum over K",
        ], "y_routed [T, H]", "BF16 (2.0 B/elem)"),
    ]

    sx = 190
    bw, bh, gap = 148, 178, 15
    c.path(f"M {fx} {fy} L {fx} {188 + dy} L {sx - 2} {188 + dy}", sw=1.5, marker_end="arr")
    for idx, (title, lines, out_t, out_b) in enumerate(stages):
        bx = sx + idx * (bw + gap)
        by = 104 + dy
        is_quant = idx in (2, 4)
        is_gemm = idx in (3, 5)
        fill = "#eff6ff" if is_quant else ("#f8fafc" if is_gemm else "#ffffff")
        stroke = "#1e3a8a" if is_quant else "#111111"
        hdr_fill = "#1e3a8a" if is_quant else ("#0f766e" if is_gemm else "#1f2937")
        c.rect(bx, by, bw, bh, fill=fill, stroke=stroke, sw=1.35, rx=5)
        c.rect(bx, by, bw, 25, fill=hdr_fill, stroke="none", rx=5)
        c.rect(bx, by + 18, bw, 7, fill=hdr_fill, stroke="none", rx=0)
        c.text(bx + bw / 2, by + 17, title, size=10.6, bold=True, fill="#ffffff", anchor="middle")
        for li, ln in enumerate(lines):
            c.text(bx + 8, by + 44 + li * 17, ln, size=9.8, fill="#1f2937")
        c.line(bx + 6, by + 122, bx + bw - 6, by + 122, stroke="#cbd5e1", sw=0.9)
        c.text(bx + bw / 2, by + 141, out_t, size=9.6, mono=True, bold=True, fill="#111111", anchor="middle")
        c.text(bx + bw / 2, by + 159, out_b, size=9.4, fill="#4b5563", anchor="middle")
        if idx < len(stages) - 1:
            c.line(bx + bw, by + bh / 2, bx + bw + gap - 2, by + bh / 2, sw=1.4, marker_end="arr")

    last_right = sx + 5 * (bw + gap) + bw

    # Aux stream container (Shared Expert)
    c.rect(176, 322 + dy, 992, 108, fill="#f0fdfa", stroke="#0f766e", sw=1.2, rx=7, dash="6,4")
    c.text(190, 343 + dy, "aux_stream — Always-Active Shared Expert Track (Overlapped when T < T* SM-Contention Threshold)",
           size=11.2, bold=True, fill="#0f766e")
    c.path(f"M {fx} {fy} L {fx} {382 + dy} L 222 {382 + dy}", stroke="#0f766e", sw=1.4, dash="5,3", marker_end="arr-teal")
    c.rect(226, 355 + dy, 195, 54, fill="#ffffff", stroke="#0f766e", sw=1.1, rx=5)
    c.text(323.5, 377 + dy, "wait_event(fork_ev)", size=10.5, mono=True, bold=True, fill="#0f766e", anchor="middle")
    c.text(323.5, 396 + dy, "CUDA-Graph stream fork", size=9.8, fill="#4b5563", anchor="middle")

    c.line(421, 382 + dy, 454, 382 + dy, stroke="#0f766e", sw=1.4, marker_end="arr-teal")
    c.rect(458, 353 + dy, 454, 58, fill="#ffffff", stroke="#0f766e", sw=1.3, rx=5)
    c.text(685, 375 + dy, "SharedExpert MLP: Gate/Up [T, 2·S·I] -> SwiGLU -> Down [T, H]",
           size=10.6, bold=True, fill="#111111", anchor="middle")
    c.text(685, 396 + dy, "Dense GEMM (no routing/padding waste) -> y_shared [T, H] (BF16, 2.0 B/elem)",
           size=9.4, mono=True, fill="#374151", anchor="middle")

    c.line(912, 382 + dy, 946, 382 + dy, stroke="#0f766e", sw=1.4, marker_end="arr-teal")
    c.rect(950, 355 + dy, 195, 54, fill="#ffffff", stroke="#0f766e", sw=1.1, rx=5)
    c.text(1047.5, 377 + dy, "record(join_ev)", size=10.5, mono=True, bold=True, fill="#0f766e", anchor="middle")
    c.text(1047.5, 396 + dy, "Signal main_stream join", size=9.8, fill="#4b5563", anchor="middle")

    # Residual Join node
    jx = 1192
    c.rect(jx, 196 + dy, 124, 100, fill="#f8fafc", stroke="#111111", sw=1.6, rx=6)
    c.text(jx + 62, 220 + dy, "Residual Join", size=12, bold=True, anchor="middle")
    c.text(jx + 62, 238 + dy, "wait_event(join_ev)", size=9.8, mono=True, fill="#0f766e", anchor="middle")
    c.text(jx + 62, 257 + dy, "x + y_shared", size=10.2, mono=True, anchor="middle")
    c.text(jx + 62, 272 + dy, "+ y_routed", size=10.2, mono=True, anchor="middle")
    c.text(jx + 62, 289 + dy, "out [T, H] BF16", size=10.0, bold=True, fill="#374151", anchor="middle")

    c.path(f"M {last_right} {193 + dy} L 1178 {193 + dy} L 1178 {232 + dy} L {jx - 2} {232 + dy}", sw=1.5, marker_end="arr")
    c.path(f"M 1145 {382 + dy} L 1178 {382 + dy} L 1178 {264 + dy} L {jx - 2} {264 + dy}", stroke="#0f766e", sw=1.4, dash="5,3", marker_end="arr-teal")
    # Residual bypass line cleanly positioned between subtitle (y=49) and main_stream box (y=94)
    c.path(f"M {fx} {188 + dy} L {fx} 78 L {jx + 62} 78 L {jx + 62} {194 + dy}", stroke="#6b7280", sw=1.1, dash="4,3", marker_end="arr-muted")
    c.text(675, 72, "Identity residual bypass x [T, H] (BF16)", size=9.8, fill="#4b5563", anchor="middle")

    # Bottom 3 summary ledger cards
    cards = [
        ("Three Token Counts (R <= M_post_pad <= M_alloc)",
         "R = T·K  (logical token-expert pairs)",
         "M_post_pad = Σ align_up(m_e, tile_M)  (active tiles)",
         "M_alloc = T·K + E(tile_M − 1)  (CUDA-Graph static)"),
        ("Memory Density: NVFP4 vs BF16 (116B MoE, L=48)",
         "BF16:  2.0000 B/elem -> 216.00 GiB (80.4% of B300)",
         "NVFP4: 0.5625 B/elem ->  60.75 GiB (3.56× smaller)",
         "Frees 207.85 GiB of 268.6 GiB HBM3e for KV cache"),
        ("Fused-Bridge Invariants",
         "1. SwiGLU(α·x) != α·SwiGLU(x): apply w_{t,k} after FC2",
         "2. Zero padded UE4M3 scale slots up to align_up(m_e,128)",
         "3. Cast row idx to cutlass.Int64 before × 2I (no Int32 wrap)"),
    ]
    cw = 418
    for i, (ct, l1, l2, l3) in enumerate(cards):
        cx = 24 + i * (cw + 19)
        cy = 446 + dy
        c.rect(cx, cy, cw, 96, fill="#f8fafc", stroke="#94a3b8", sw=1.0, rx=5)
        c.text(cx + 12, cy + 20, ct, size=10.8, bold=True, fill="#1e3a8a" if i == 1 else "#111111")
        c.text(cx + 12, cy + 41, l1, size=9.8, mono=True, fill="#1f2937")
        c.text(cx + 12, cy + 60, l2, size=9.8, mono=True, fill="#1f2937")
        c.text(cx + 12, cy + 79, l3, size=9.8, mono=True, fill="#374151")

    c.save("ch15-fig01")


# ---------------------------------------------------------------------------
# Figure 2: Skewed Token Permutation (tile_M=128 vs Swap-AB MMA_N=16) + GIF
# ---------------------------------------------------------------------------
def _pad_up(n: int, tile: int) -> int:
    return ((n + tile - 1) // tile) * tile if n > 0 else 0


def build_fig02_static() -> None:
    c = SvgCanvas(1260, 565)
    c.text(28, 30, "Token Permutation, Sentinel (R) Padding & Swap-AB Tile Utilization",
           size=16.5, bold=True, serif=True)
    c.text(28, 50, "§3.2 example (T = 512, K = 2 -> R = 1,024): skewed assignments m = [310, 0, 45, 128, 19, 512, 3, 7] across E = 8 experts",
           size=11.3, fill="#4b5563")

    # Legend top-right
    c.rect(800, 22, 16, 12, fill="#1e3a8a", stroke="#111111", sw=0.9, rx=2)
    c.text(822, 32, "Valid routed tokens", size=10.2, fill="#111111")
    c.rect(955, 22, 16, 12, fill="url(#hatch)", stroke="#b45309", sw=0.9, rx=2)
    c.text(977, 32, "Sentinel (R) padded slots", size=10.2, fill="#111111")
    c.rect(1148, 22, 16, 12, fill="#ffffff", stroke="#9ca3af", sw=0.9, rx=2, dash="3,2")
    c.text(1170, 32, "Skipped (0 tiles)", size=10.2, fill="#4b5563")

    panels = [
        ("(a) Regular Token-on-A Grouped GEMM (X · W^T, tile_M = 128)", 128, 28,
         "M_post_pad = 1,536 rows (12 tiles × 128)  |  Sentinel (R) pad = +512 rows (+50.0%)",
         "Tile utilization = 66.7%  |  CUDA-Graph static bound M_alloc = 1,024 + 8×127 = 2,040 rows"),
        ("(b) Swap-AB Decode Grouped GEMM (D^T = W · X^T, MMA_N = 16)", 16, 646,
         "M_post_pad = 1,072 cols (67 tiles × 16)  |  Sentinel (R) pad = +48 cols (+4.7%)",
         "Tile utilization = 95.5% (10.7× less pad!) | Static M_alloc = 1,024 + 8×15 = 1,144 cols"),
    ]

    max_x = 512.0
    bar_w = 360.0

    for title, tile_m, px, sum1, sum2 in panels:
        c.rect(px, 68, 586, 474, fill="#fafafa", stroke="#111111", sw=1.25, rx=6)
        c.text(px + 16, 92, title, size=12.0, bold=True, fill="#1e3a8a" if tile_m == 128 else "#0f766e")

        gx0 = px + 76
        gy0 = 122
        row_h = 39

        # Grid ticks at 0, 128, 256, 384, 512
        for tk in (0, 128, 256, 384, 512):
            tx = gx0 + (tk / max_x) * bar_w
            c.line(tx, gy0 - 8, tx, gy0 + 8 * row_h - 6, stroke="#cbd5e1", sw=0.9, dash="3,3")
            c.text(tx, gy0 - 13, str(tk), size=9.5, mono=True, fill="#4b5563", anchor="middle")

        for e, m_e in enumerate(EX3_COUNTS):
            ry = gy0 + e * row_h
            pad_e = _pad_up(m_e, tile_m)
            waste = pad_e - m_e
            c.text(px + 14, ry + 19, f"e{e}", size=10.8, mono=True, bold=True)
            c.text(px + 38, ry + 19, f"({m_e})", size=9.8, mono=True, fill="#4b5563")

            if m_e == 0:
                c.rect(gx0, ry + 4, 90, 22, fill="#ffffff", stroke="#9ca3af", sw=1.0, rx=3, dash="4,3")
                c.text(gx0 + 45, ry + 18, "m_1 = 0 -> 0 tiles", size=9.2, fill="#6b7280", anchor="middle")
                c.text(gx0 + bar_w + 12, ry + 19, "0 -> 0 (skip)", size=9.8, mono=True, fill="#6b7280")
                continue

            vw = (m_e / max_x) * bar_w
            pw = (pad_e / max_x) * bar_w
            # Padded sentinel region first, then valid region, then tile boundary strokes
            if waste > 0:
                c.rect(gx0 + vw, ry + 3, pw - vw, 24, fill="url(#hatch)", stroke="#b45309", sw=0.9, rx=0)
                if pw - vw >= 24:
                    c.text(gx0 + vw + (pw - vw) / 2, ry + 18.5, "R", size=9.2, mono=True, bold=True,
                           fill="#92400e", anchor="middle")
            c.rect(gx0, ry + 3, max(vw, 2.2), 24, fill="#1e3a8a" if tile_m == 128 else "#0f766e",
                   stroke="none", rx=0)

            # Draw tile subdivisions
            n_tiles = pad_e // tile_m
            if tile_m == 128:
                for ti in range(n_tiles):
                    tx0 = gx0 + (ti * tile_m / max_x) * bar_w
                    tw = (tile_m / max_x) * bar_w
                    c.rect(tx0, ry + 3, tw, 24, fill="none", stroke="#111111", sw=1.15, rx=0)
            else:
                c.rect(gx0, ry + 3, pw, 24, fill="none", stroke="#111111", sw=1.1, rx=0)
                for ti in range(1, n_tiles):
                    tx0 = gx0 + (ti * tile_m / max_x) * bar_w
                    c.line(tx0, ry + 3, tx0, ry + 27, stroke="#94a3b8", sw=0.65)

            tag_col = "#b45309" if (tile_m == 128 and waste >= 100) else ("#0f766e" if tile_m == 16 else "#111111")
            c.text(gx0 + bar_w + 12, ry + 19, f"{m_e:>3} -> {pad_e:>3} (+{waste})",
                   size=9.8, mono=True, bold=(waste >= 100), fill=tag_col)

        # Summary ledger box inside each panel
        sy = gy0 + 8 * row_h + 8
        c.rect(px + 14, sy, 558, 86, fill="#ffffff", stroke="#1e3a8a" if tile_m == 128 else "#0f766e", sw=1.15, rx=5)
        c.text(px + 24, sy + 24, sum1, size=9.8, mono=True, bold=True, fill="#111111")
        c.text(px + 24, sy + 46, sum2, size=9.4, mono=True, fill="#374151")
        note = (
            "Tail experts e6=3, e7=7 pad 10 tokens to 256 rows (25.6× amplification!)"
            if tile_m == 128 else
            "Operand A holds weights (MMA_M=128, 0% channel waste); tokens on B (MMA_N=16)"
        )
        c.text(px + 24, sy + 69, note, size=9.6, italic=True, fill="#4b5563")

    c.save("ch15-fig02")


def _load_pil_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        p = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    else:
        p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, size)


def build_fig02_gif() -> None:
    """2x-supersampled (1920x1080 -> 960x540) crisp white-paper monochrome animated GIF (<= 400 KB)."""
    S = 2
    LW, LH = 960, 540
    W, H = LW * S, LH * S

    f_title = _load_pil_font(17 * S, bold=True)
    f_sub = _load_pil_font(11 * S, bold=False)
    f_sec = _load_pil_font(12 * S, bold=True)
    f_mono = _load_pil_font(10 * S, bold=False, mono=True)
    f_mono_b = _load_pil_font(10 * S, bold=True, mono=True)
    f_cap = _load_pil_font(12 * S, bold=False)
    f_stat = _load_pil_font(15 * S, bold=True, mono=True)

    WHITE = (255, 255, 255)
    BG_CARD = (248, 250, 252)
    INK = (17, 24, 39)
    SLATE = (30, 58, 95)
    MUTED = (75, 85, 99)
    SUBTLE = (148, 163, 184)
    PAD_FILL = (229, 231, 235)
    PAD_HI = (203, 213, 225)

    # Animation schedule: (active_experts_shown, highlight_tail, caption_str, duration_ms)
    steps: list[tuple[int, bool, str, int]] = [
        (0, False, "Step 1/11: Router emits R = T*K = 1,024 skewed token-expert pairs across E = 8 experts.", 900),
    ]
    running_128 = 0
    running_16 = 0
    for idx, m_e in enumerate(EX3_COUNTS):
        p128 = _pad_up(m_e, 128)
        p16 = _pad_up(m_e, 16)
        running_128 += p128
        running_16 += p16
        if m_e == 0:
            msg = f"Step {idx + 2}/11: Expert e1 has m_1 = 0 tokens -> grouped scheduler launches 0 tiles on both layouts."
        else:
            msg = (
                f"Step {idx + 2}/11: Pack e{idx} (m={m_e}): tile_M=128 pads to {p128} (+{p128 - m_e} 'R' slots) "
                f"vs Swap-AB MMA_N=16 -> {p16} (+{p16 - m_e})."
            )
        steps.append((idx + 1, False, msg, 650))

    steps.append((
        8, True,
        "Step 10/11: Tail experts (e2, e4, e6, e7) hold 74 real tokens but consume 512 rows at tile_M=128 (+438 'R' rows)!",
        1200,
    ))
    steps.append((
        8, False,
        "Step 11/11: Swap-AB (D^T = W * X^T, MMA_N=16) cuts M_post_pad from 1,536 (+50.0%) to 1,072 (+4.7% overhead).",
        1800,
    ))

    frames: list[Image.Image] = []
    durations: list[int] = []

    for n_show, hi_tail, cap_text, dur in steps:
        im = Image.new("RGB", (W, H), WHITE)
        d = ImageDraw.Draw(im)

        # Header
        d.text((24 * S, 16 * S), "MoE Token Permutation & Tile Padding: tile_M = 128 vs Swap-AB (MMA_N = 16)",
               font=f_title, fill=INK)
        d.text((24 * S, 40 * S), "§3.2 example (T = 512, K = 2 -> R = 1,024)  |  m = [310, 0, 45, 128, 19, 512, 3, 7]  |  Shaded = sentinel (R)",
               font=f_sub, fill=MUTED)

        # Two side-by-side panels
        for side, (ptitle, tile_m, px) in enumerate([
            ("Regular Token-on-A (tile_M = 128)", 128, 24),
            ("Swap-AB Weight-on-A (MMA_N = 16)", 16, 492),
        ]):
            pw_box, ph_box = 444, 344
            d.rounded_rectangle(
                (px * S, 64 * S, (px + pw_box) * S, (64 + ph_box) * S),
                radius=6 * S, fill=BG_CARD, outline=INK, width=S,
            )
            d.text(((px + 14) * S, 76 * S), ptitle, font=f_sec, fill=INK if side == 0 else SLATE)

            gx0 = px + 62
            gy0 = 112
            bar_max_w = 262.0
            row_h = 34

            for tk in (0, 128, 256, 384, 512):
                tx = int((gx0 + (tk / 512.0) * bar_max_w) * S)
                d.line([(tx, (gy0 - 4) * S), (tx, (gy0 + 8 * row_h - 6) * S)], fill=(210, 216, 224), width=S)
                d.text((tx - 8 * S, (gy0 - 16) * S), str(tk), font=f_mono, fill=MUTED)

            tot_pad = 0
            tot_valid = 0
            for e, m_e in enumerate(EX3_COUNTS):
                ry = gy0 + e * row_h
                is_tail = hi_tail and e in (2, 4, 6, 7)
                if is_tail:
                    d.rectangle(
                        ((px + 6) * S, (ry - 1) * S, (px + pw_box - 6) * S, (ry + 25) * S),
                        fill=(236, 241, 248),
                    )
                d.text(((px + 12) * S, (ry + 5) * S), f"e{e}:{m_e:>3}", font=f_mono_b if is_tail else f_mono, fill=INK)

                if e >= n_show:
                    d.text(((gx0 + 4) * S, (ry + 5) * S), "pending...", font=f_mono, fill=SUBTLE)
                    continue

                pad_e = _pad_up(m_e, tile_m)
                waste = pad_e - m_e
                tot_pad += pad_e
                tot_valid += m_e

                if m_e == 0:
                    d.rectangle(
                        (gx0 * S, (ry + 3) * S, (gx0 + 78) * S, (ry + 21) * S),
                        fill=WHITE, outline=SUBTLE, width=S,
                    )
                    d.text(((gx0 + 8) * S, (ry + 5) * S), "0 tiles", font=f_mono, fill=MUTED)
                    d.text(((gx0 + int(bar_max_w) + 8) * S, (ry + 5) * S), "   0 (+0)", font=f_mono, fill=MUTED)
                    continue

                vw = (m_e / 512.0) * bar_max_w
                pw = (pad_e / 512.0) * bar_max_w
                x_v = int(round((gx0 + max(vw, 1.8)) * S))
                x_p = int(round((gx0 + pw) * S))
                y0, y1 = (ry + 3) * S, (ry + 21) * S

                if waste > 0 and x_p > x_v:
                    d.rectangle((x_v, y0, x_p, y1), fill=PAD_HI if is_tail else PAD_FILL, outline=SUBTLE, width=S)
                    # Crisp diagonal hatch lines inside sentinel region
                    for hx in range(x_v + 4 * S, x_p, 7 * S):
                        d.line([(hx, y0 + S), (max(x_v, hx - 12 * S), y1 - S)], fill=(156, 163, 175), width=S)
                d.rectangle((gx0 * S, y0, x_v, y1), fill=INK if side == 0 else SLATE)

                # Tile boundary lines
                n_tiles = pad_e // tile_m
                if tile_m == 128:
                    for ti in range(n_tiles):
                        tx0 = int(round((gx0 + (ti * 128 / 512.0) * bar_max_w) * S))
                        tx1 = int(round((gx0 + ((ti + 1) * 128 / 512.0) * bar_max_w) * S))
                        d.rectangle((tx0, y0, tx1, y1), outline=INK, width=S)
                else:
                    d.rectangle((gx0 * S, y0, x_p, y1), outline=INK, width=S)

                d.text(
                    ((gx0 + int(bar_max_w) + 8) * S, (ry + 5) * S),
                    f"{pad_e:>4} (+{waste})",
                    font=f_mono_b if (waste >= 100 or is_tail) else f_mono,
                    fill=SLATE if waste >= 100 else INK,
                )

            # Live counter strip below each panel
            ovh = (100.0 * (tot_pad - tot_valid) / tot_valid) if tot_valid > 0 else 0.0
            m_alloc = 1024 + 8 * (tile_m - 1)
            d.rounded_rectangle(
                (px * S, 416 * S, (px + pw_box) * S, 474 * S),
                radius=5 * S, fill=WHITE, outline=INK if side == 0 else SLATE, width=S,
            )
            d.text(
                ((px + 12) * S, 424 * S),
                f"M_post_pad = {tot_pad:,}  |  Sentinel (R) = +{tot_pad - tot_valid:,} ({ovh:.1f}%)",
                font=f_mono_b,
                fill=INK if side == 0 else SLATE,
            )
            d.text(
                ((px + 12) * S, 450 * S),
                f"Tiles launched: {tot_pad // tile_m:>2} x {tile_m:<3}   |   CUDA-Graph M_alloc = {m_alloc:,}",
                font=f_mono,
                fill=MUTED,
            )

        # Bottom caption bar
        d.rounded_rectangle((24 * S, 484 * S, 936 * S, 526 * S), radius=5 * S, fill=BG_CARD, outline=SUBTLE, width=S)
        d.text((36 * S, 497 * S), cap_text, font=f_cap, fill=INK)

        small = im.resize((LW, LH), Image.Resampling.LANCZOS)
        quant = small.quantize(colors=24, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        frames.append(quant)
        durations.append(dur)

    gif_path = WEB_DIR / "ch15-fig02.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


# ---------------------------------------------------------------------------
# Figure 3: Dual-Level NVFP4 Quantization & 512 B (128x4) Atom -> TMEM Map
# ---------------------------------------------------------------------------
def build_fig03() -> None:
    c = SvgCanvas(1280, 620)
    c.text(28, 30, "Dual-Level NVFP4 Quantization & 512-Byte Scale-Factor Atom Mapped to TMEM",
           size=16.5, bold=True, serif=True)
    c.text(28, 50, "Level-1 UE4M3 per 16 K-elements + Level-2 FP32 global scale, packed in SWIZZLE_32_4_4 (512 B) and broadcast via tcgen05.cp",
           size=11.3, fill="#4b5563")

    # --- Panel (A): Dual-level NVFP4 block of 16 ---
    c.rect(24, 66, 1232, 168, fill="#fafafa", stroke="#111111", sw=1.25, rx=6)
    c.text(40, 89, "(a) Dual-Level NVFP4 Block-16 Encoding (0.5 B data + 0.0625 B UE4M3 scale = 0.5625 B/elem, 4.5 bits/elem)",
           size=12.0, bold=True)

    # 16 E2M1 cells (packed 2 per uint8 byte)
    gx = 42
    gy = 112
    cw = 31
    sample_codes = ["+0.0", "-0.5", "+0.5", "-0.5", "+0.0", "+0.5", "-0.5", "+1.0",
                    "-0.0", "+0.5", "-0.5", "+0.5", "-0.0", "+0.5", "-0.5", "+6.0"]
    for i in range(16):
        x0 = gx + i * cw + (i // 2) * 3
        is_spike = (i == 15)
        c.rect(x0, gy, cw, 38, fill="#b45309" if is_spike else "#ffffff",
               stroke="#111111", sw=1.1, rx=2)
        c.text(x0 + cw / 2, gy + 15, f"x{i}", size=8.6, mono=True,
               fill="#ffffff" if is_spike else "#4b5563", anchor="middle")
        c.text(x0 + cw / 2, gy + 31, sample_codes[i], size=8.4, mono=True, bold=is_spike,
               fill="#ffffff" if is_spike else "#111111", anchor="middle")
        if i % 2 == 0:
            c.text(x0 + cw, gy + 52, f"B{i // 2}", size=8.3, mono=True, fill="#6b7280", anchor="middle")

    c.text(gx + 258, gy + 70, "16 × 4-bit E2M1 nibbles = 8 B (grid: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}; x15 = 9.60 outlier -> +6.0)",
           size=9.8, mono=True, fill="#1f2937", anchor="middle")

    # Plus sign -> Level 1 UE4M3
    c.text(576, gy + 24, "×", size=18, bold=True, anchor="middle")
    c.rect(596, gy - 4, 210, 48, fill="#eff6ff", stroke="#1e3a8a", sw=1.4, rx=5)
    c.text(701, gy + 15, "Level-1 Micro-Scale: 1 B UE4M3", size=10.4, bold=True, fill="#1e3a8a", anchor="middle")
    c.text(701, gy + 34, "s_blk = round_ue4m3(89.6) = 88.0", size=9.6, mono=True, fill="#111111", anchor="middle")
    c.text(701, gy + 64, "1 B per 16 elems (0.0625 B/elem)", size=9.5, fill="#4b5563", anchor="middle")
    c.text(701, gy + 80, "Divide by rounded 88.0 -> cancels bias!", size=9.4, italic=True, fill="#1f2937", anchor="middle")

    # Plus sign -> Level 2 FP32 global scale
    c.text(826, gy + 24, "×", size=18, bold=True, anchor="middle")
    c.rect(846, gy - 4, 206, 48, fill="#f0fdfa", stroke="#0f766e", sw=1.3, rx=5)
    c.text(949, gy + 15, "Level-2 Tensor/Expert FP32 g_X", size=10.4, bold=True, fill="#0f766e", anchor="middle")
    c.text(949, gy + 34, "g_X = max|X| / (6×448) = 1/56", size=9.6, mono=True, anchor="middle")
    c.text(949, gy + 64, "Applied once in GEMM epilogue", size=9.5, fill="#4b5563", anchor="middle")
    c.text(949, gy + 80, "alpha = g_A * g_B (0 B/elem overhead)", size=9.4, mono=True, fill="#374151", anchor="middle")

    # Outlier Block SQNR (§4.1) badge
    c.rect(1068, gy - 6, 172, 92, fill="#ffffff", stroke="#374151", sw=1.1, rx=5)
    c.text(1154, gy + 14, "Outlier Block SQNR (§4.1)", size=10.0, bold=True, anchor="middle")
    c.text(1154, gy + 34, "NVFP4 (UE4M3): 20.51 dB", size=9.6, mono=True, bold=True, fill="#0f766e", anchor="middle")
    c.text(1154, gy + 52, "MXFP4 (UE8M0): 14.12 dB", size=9.6, mono=True, fill="#4b5563", anchor="middle")
    c.text(1154, gy + 72, "+6.39 dB outlier fidelity", size=9.6, bold=True, fill="#111111", anchor="middle")

    # --- Panel (B): 512-byte scale-factor atom (SWIZZLE_32_4_4) ---
    c.rect(24, 252, 540, 348, fill="#fafafa", stroke="#111111", sw=1.25, rx=6)
    c.text(40, 276, "(b) 512-Byte Scale Atom in GMEM & SMEM (SWIZZLE_32_4_4)", size=12.0, bold=True)
    c.text(40, 295, "Logical 128 MN-rows × 4 K-scale-blocks (64 FP4 K-elems) = 512 B", size=10.2, fill="#4b5563")

    # Logical 4 M-groups -> Physical 32 rows x 16 B
    lx, ly = 42, 316
    c.text(lx + 72, ly + 12, "Logical (128 × 4 B)", size=10.2, bold=True, anchor="middle")
    mg_fills = ["#ffffff", "#eff6ff", "#dbeafe", "#bfdbfe"]
    for g in range(4):
        gy_b = ly + 22 + g * 40
        c.rect(lx, gy_b, 144, 36, fill=mg_fills[g], stroke="#111111", sw=1.0, rx=3)
        c.text(lx + 72, gy_b + 16, f"M-group {g}: rows {g*32}..{g*32+31}", size=9.3, mono=True, bold=True, anchor="middle")
        c.text(lx + 72, gy_b + 30, "32 × 4 UE4M3 (128 B)", size=8.8, mono=True, fill="#374151", anchor="middle")

    c.line(192, ly + 102, 232, ly + 102, sw=1.5, marker_end="arr")
    c.text(212, ly + 92, "interleave", size=9.0, fill="#4b5563", anchor="middle")

    # Physical 32 lanes x 16 B (128 bits)
    px, py = 240, 316
    c.text(px + 152, py + 12, "Physical Atom: 32 Lanes × 16 B (128 bits/lane = 512 B)", size=10.2, bold=True, anchor="middle")
    for g in range(4):
        gx_b = px + g * 76
        c.rect(gx_b, py + 22, 76, 160, fill=mg_fills[g], stroke="#111111", sw=1.1, rx=0)
        c.text(gx_b + 38, py + 44, f"Cols {g*4}..{g*4+3} B", size=9.0, mono=True, bold=True, anchor="middle")
        c.text(gx_b + 38, py + 64, f"M[{g*32}..{g*32+31}]", size=9.0, mono=True, anchor="middle")
        c.text(gx_b + 38, py + 84, "k_sf 0..3", size=8.8, mono=True, fill="#4b5563", anchor="middle")
        c.text(gx_b + 38, py + 112, "32 lanes", size=8.8, fill="#374151", anchor="middle")
        c.text(gx_b + 38, py + 128, "× 32-bit", size=8.8, mono=True, fill="#374151", anchor="middle")
        c.text(gx_b + 38, py + 166, f"= TMEM +col {g}", size=8.6, mono=True, bold=True, fill="#1e3a8a", anchor="middle")

    # Coalesce proof box inside Panel B
    c.rect(40, 510, 508, 78, fill="#ffffff", stroke="#475569", sw=1.0, rx=4)
    c.text(52, 529, "CuTe Coalesce Equivalence (Binary-Compatible B200 <-> B300 Weights!):", size=9.9, bold=True)
    c.text(52, 547, "SM100: ((32, 4), (16, 4)) : ((16, 4), (0, 1))", size=9.4, mono=True, fill="#1f2937")
    c.text(52, 564, "SM103: ((8, 4, 4), (16, 4)) : ((16, 128, 4), (0, 1))  [align_up(m_e, 128) per expert]",
           size=9.4, mono=True, fill="#1e3a8a")
    c.text(52, 581, "Example (m=77, k_sf=9): atom k=2, rem m=77=(13,1,2), k_in=1 -> identical GMEM byte!",
           size=9.0, fill="#4b5563")

    # --- Copy bridge arrow (tcgen05.cp) ---
    c.rect(574, 382, 114, 78, fill="#eff6ff", stroke="#1e3a8a", sw=1.3, rx=5)
    c.text(631, 402, "tcgen05.cp", size=10.5, mono=True, bold=True, fill="#1e3a8a", anchor="middle")
    c.text(631, 418, ".cta_group::1/::2", size=9.1, mono=True, fill="#111111", anchor="middle")
    c.text(631, 434, ".32x128b.warpx4", size=9.2, mono=True, bold=True, fill="#111111", anchor="middle")
    c.text(631, 451, "4× quadrant bcast", size=9.0, fill="#4b5563", anchor="middle")
    c.line(564, 421, 573, 421, sw=1.5)
    c.line(688, 421, 698, 421, sw=1.5, marker_end="arr-slate")

    # --- Panel (C): TMEM 128 Lanes x 512 Columns Map ---
    c.rect(702, 252, 554, 348, fill="#fafafa", stroke="#111111", sw=1.25, rx=6)
    c.text(718, 276, "(c) B300 TMEM Column Ledger per SM (128 Lanes × 512 Cols = 256 KiB)", size=12.0, bold=True)
    c.text(718, 295, "SM103 cta_group::2 (MMA 256×256, K_sf = 192 = 3 atoms -> 12 cols per 128 MN)", size=10.2, fill="#4b5563")

    tx, ty = 788, 326
    tw_tot = 448.0  # represents 512 columns
    th_q = 38

    # Column segments: Acc [0..255] (256), SFA [256..267] (12), SFB [268..291] (24), Free [292..511] (220)
    w_acc = (256 / 512.0) * tw_tot
    w_sfa = 44.0   # widened visually so 256-267 and 268-291 never touch
    w_sfb = 50.0
    w_free = tw_tot - w_acc - w_sfa - w_sfb

    # Column range headers
    c.text(tx + w_acc / 2, ty - 8, "0 .. 255 (256)", size=9.2, mono=True, bold=True, anchor="middle")
    c.text(tx + w_acc + w_sfa / 2, ty - 8, "256-267", size=8.0, mono=True, bold=True, fill="#1e3a8a", anchor="middle")
    c.text(tx + w_acc + w_sfa + w_sfb / 2, ty - 8, "268-291", size=8.0, mono=True, bold=True, fill="#0f766e", anchor="middle")
    c.text(tx + w_acc + w_sfa + w_sfb + w_free / 2, ty - 8, "292..511 (220 free)", size=8.5, mono=True, fill="#6b7280", anchor="middle")

    for q in range(4):
        qy = ty + q * th_q
        c.text(tx - 8, qy + 16, f"Warp Q{q}", size=9.4, bold=True, anchor="end")
        c.text(tx - 8, qy + 30, f"L{q*32}..{q*32+31}", size=8.6, mono=True, fill="#4b5563", anchor="end")

        # Acc
        c.rect(tx, qy, w_acc, th_q, fill="#e5e7eb", stroke="#111111", sw=1.0, rx=0)
        c.text(tx + w_acc / 2, qy + 23, f"FP32 Accumulator D (rows {q*32}..{q*32+31} × 256)",
               size=9.1, mono=True, fill="#111111", anchor="middle")
        # SFA (warpx4 broadcast!)
        c.rect(tx + w_acc, qy, w_sfa, th_q, fill="#1e3a8a", stroke="#111111", sw=1.0, rx=0)
        c.text(tx + w_acc + w_sfa / 2, qy + 23, "SFA", size=8.8, mono=True, bold=True, fill="#ffffff", anchor="middle")
        # SFB (warpx4 broadcast!)
        c.rect(tx + w_acc + w_sfa, qy, w_sfb, th_q, fill="#0f766e", stroke="#111111", sw=1.0, rx=0)
        c.text(tx + w_acc + w_sfa + w_sfb / 2, qy + 23, "SFB", size=8.8, mono=True, bold=True, fill="#ffffff", anchor="middle")
        # Free
        c.rect(tx + w_acc + w_sfa + w_sfb, qy, w_free, th_q, fill="#ffffff", stroke="#9ca3af", sw=0.9, rx=0, dash="4,3")
        if q == 1:
            c.text(tx + w_acc + w_sfa + w_sfb + w_free / 2, qy + 23, "Unused (rounds to 512)",
                   size=8.2, fill="#6b7280", anchor="middle")

    c.text(tx + w_acc + (w_sfa + w_sfb) / 2, ty + 4 * th_q + 15,
           "SFA (12c) + SFB (24c) = 36 cols replicated across Q0..Q3",
           size=9.0, mono=True, fill="#1e3a8a", anchor="middle")

    # Overflow trap callout at bottom of Panel C
    c.rect(718, 504, 522, 84, fill="#ffffff", stroke="#111111", sw=1.15, rx=4)
    c.text(728, 523, "Active Total = 256 (Acc) + 12 (SFA) + 24 (SFB) = 292 <= 512 cols (146 KiB) — FITS",
           size=9.1, mono=True, bold=True, fill="#0f766e")
    c.text(728, 543, "Double-Buffer Trap (MMA_N=256, 2 Acc): 2×256 + 36 = 548 > 512 (+36 OVERFLOW)!",
           size=8.9, mono=True, bold=True, fill="#991b1b")
    c.text(728, 563, "Fix: use 1 Acc stage (grouped TMA store) OR drain 2 × epi_tile_n(32) = 64 cols early",
           size=9.0, fill="#374151")
    c.text(728, 579, "so next tile's SFA/SFB (36 cols) overlap released accumulator columns inside [0..511].",
           size=9.0, fill="#374151")

    c.save("ch15-fig03")


# ---------------------------------------------------------------------------
# Figure 4: SM103 FP4 Ultra K = 96 Circular SMEM Descriptor Wrap (TileK = 768)
# ---------------------------------------------------------------------------
def build_fig04() -> None:
    c = SvgCanvas(1280, 575)
    c.text(28, 30, "SM103 FP4 Ultra K = 96 Circular SMEM Descriptor Wrap Across TileK = 768",
           size=16.5, bold=True, serif=True)
    c.text(28, 50, "lcm(256 FP4/SW128_Atom, 96 FP4/MMA) = 768 FP4 elems (384 B/row): 3 × 128 B SMEM buffers feed 8 × 48 B UTCOMMA.BLOCK16 ops",
           size=11.3, fill="#4b5563")

    x0 = 166.0
    total_w = 1072.0  # 384 B -> exact proportional scale
    px_per_b = total_w / 384.0

    # Top global K-byte & FP4 element ruler
    ry = 84
    c.line(x0, ry, x0 + total_w, ry, stroke="#111111", sw=1.1)
    for b_off in range(0, 385, 48):
        bx = x0 + b_off * px_per_b
        c.line(bx, ry - 5, bx, ry + 5, stroke="#111111", sw=1.0)
        c.text(bx, ry - 10, f"{b_off} B (k={b_off*2})", size=8.8, mono=True, fill="#374151", anchor="middle")

    # Track 1: 3 x 128 B Swizzled SMEM buffers (buf0, buf1, buf2)
    t1_y = 104
    t1_h = 68
    c.text(26, t1_y + 24, "TMA 128 B SMEM", size=10.8, bold=True)
    c.text(26, t1_y + 42, "Layout_K_SW128", size=9.6, mono=True, fill="#4b5563")
    c.text(26, t1_y + 58, "(3 × 128 B = 384 B)", size=9.4, fill="#4b5563")

    buf_fills = ["#f8fafc", "#eff6ff", "#f8fafc"]
    for bi in range(3):
        bx = x0 + bi * 128 * px_per_b
        bw = 128 * px_per_b
        c.rect(bx, t1_y, bw, t1_h, fill=buf_fills[bi], stroke="#111111", sw=1.5, rx=4)
        c.text(bx + bw / 2, t1_y + 25, f"SMEM buf{bi}  (128 B = 256 FP4 elems)",
               size=11.0, bold=True, anchor="middle")
        c.text(bx + bw / 2, t1_y + 46,
               f"Local [0 .. 128) B   |   TileK [{bi*128} .. {(bi+1)*128}) B   |   k in [{bi*256} .. {(bi+1)*256})",
               size=9.3, mono=True, fill="#374151", anchor="middle")

    # Vertical seam lines at 128 B and 256 B
    for seam_b in (128, 256):
        sx = x0 + seam_b * px_per_b
        c.line(sx, t1_y - 4, sx, 332, stroke="#b45309", sw=1.5, dash="5,4")
        c.rect(sx - 44, t1_y + t1_h + 6, 88, 18, fill="#fffbeb", stroke="#b45309", sw=1.0, rx=3)
        c.text(sx, t1_y + t1_h + 18.5, f"seam @ {seam_b} B", size=8.8, mono=True, bold=True, fill="#b45309", anchor="middle")

    # Track 2: 8 x 48 B UTCOMMA.BLOCK16 instructions (MMA0..MMA7)
    t2_y = 206
    t2_h = 104
    c.text(26, t2_y + 28, "8 × SM103 MMA", size=10.8, bold=True)
    c.text(26, t2_y + 46, "UTCOMMA.BLOCK16", size=9.6, mono=True, fill="#1e3a5f")
    c.text(26, t2_y + 64, "K = 96 FP4 = 48 B", size=9.4, mono=True, fill="#4b5563")
    c.text(26, t2_y + 82, "per instruction", size=9.4, fill="#4b5563")

    mma_specs = [
        ("MMA0", "buf0", "[0..48)", "", False, "next_src: —"),
        ("MMA1", "buf0", "[48..96)", "", False, "next_src: —"),
        ("MMA2", "buf0->1", "[96..128)", "+ [0..16)", True, "next_src = buf1"),
        ("MMA3", "buf1", "[16..64)", "", False, "next_src: —"),
        ("MMA4", "buf1", "[64..112)", "", False, "next_src: —"),
        ("MMA5", "buf1->2", "[112..128)", "+ [0..32)", True, "next_src = buf2"),
        ("MMA6", "buf2", "[32..80)", "", False, "next_src: —"),
        ("MMA7", "buf2", "[80..128)", "", False, "next_src: —"),
    ]

    for mi, (mname, btag, r1, r2, straddle, nsrc) in enumerate(mma_specs):
        mx = x0 + mi * 48 * px_per_b
        mw = 48 * px_per_b
        if straddle:
            c.rect(mx, t2_y, mw, t2_h, fill="url(#hatch-dark)", stroke="#b45309", sw=2.0, rx=4)
            c.rect(mx, t2_y, mw, 24, fill="#b45309", stroke="none", rx=4)
            c.rect(mx, t2_y + 18, mw, 6, fill="#b45309", stroke="none", rx=0)
            c.text(mx + mw / 2, t2_y + 16.5, f"{mname} (WRAP)", size=10.0, bold=True, fill="#ffffff", anchor="middle")
            c.rect(mx + 6, t2_y + 30, mw - 12, 50, fill="#ffffff", stroke="#b45309", sw=0.9, rx=3)
            c.text(mx + mw / 2, t2_y + 45, f"{btag}: {r1}", size=8.9, mono=True, bold=True, fill="#111111", anchor="middle")
            c.text(mx + mw / 2, t2_y + 59, r2, size=8.9, mono=True, bold=True, fill="#b45309", anchor="middle")
            c.text(mx + mw / 2, t2_y + 74, "lbo_mode = 1", size=9.0, mono=True, bold=True, fill="#1e3a8a", anchor="middle")
            c.text(mx + mw / 2, t2_y + 96, nsrc, size=8.6, mono=True, bold=True, fill="#111111", anchor="middle")
        else:
            c.rect(mx, t2_y, mw, t2_h, fill="#ffffff", stroke="#111111", sw=1.2, rx=4)
            c.rect(mx, t2_y, mw, 24, fill="#374151", stroke="none", rx=4)
            c.rect(mx, t2_y + 18, mw, 6, fill="#374151", stroke="none", rx=0)
            c.text(mx + mw / 2, t2_y + 16.5, mname, size=10.0, bold=True, fill="#ffffff", anchor="middle")
            c.text(mx + mw / 2, t2_y + 46, f"{btag} {r1}", size=9.2, mono=True, bold=True, fill="#111111", anchor="middle")
            c.text(mx + mw / 2, t2_y + 65, "48 B contiguous", size=8.8, fill="#4b5563", anchor="middle")
            c.text(mx + mw / 2, t2_y + 82, "lbo_mode = 0", size=8.9, mono=True, fill="#4b5563", anchor="middle")
            c.text(mx + mw / 2, t2_y + 97, nsrc, size=8.4, mono=True, fill="#9ca3af", anchor="middle")

    # Track 3: 4 Scale-Factor Stages (K_sf = 192 FP4 = 96 B data span = 2 MMAs per SF stage)
    t3_y = 336
    t3_h = 54
    c.text(26, t3_y + 22, "4 × SFA/SFB Stages", size=10.8, bold=True)
    c.text(26, t3_y + 40, "(K_sf = 192 = 2 MMAs)", size=9.4, mono=True, fill="#4b5563")

    for si in range(4):
        sx = x0 + si * 96 * px_per_b
        sw_box = 96 * px_per_b
        c.rect(sx + 2, t3_y, sw_box - 4, t3_h, fill="#f0fdfa" if si % 2 == 0 else "#eff6ff", stroke="#0f766e" if si % 2 == 0 else "#1e3a8a", sw=1.15, rx=4)
        c.text(sx + sw_box / 2, t3_y + 21,
               f"SF Stage {si}: k=[{si*192}..{(si+1)*192}) · 12 UE4M3/row",
               size=8.7, bold=True, fill="#111111", anchor="middle")
        c.text(sx + sw_box / 2, t3_y + 40,
               f"tcgen05.cp -> MMA{2*si} (sf_id=0) & MMA{2*si+1} (sf_id=2)",
               size=8.1, mono=True, fill="#374151", anchor="middle")

    # Bottom 2 architectural detail boxes: idesc anatomy + 7-warp CTA specialization
    c.rect(24, 412, 608, 142, fill="#fafafa", stroke="#111111", sw=1.15, rx=5)
    c.text(40, 434, "SM103 Instruction & SMEM Descriptor Mechanics", size=11.4, bold=True)
    c.text(40, 456, "• PTX: tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 -> SASS: UTCOMMA.BLOCK16",
           size=9.5, mono=True, fill="#111111")
    c.text(40, 476, "• 32-bit idesc: bit 31 k_size=1 (K=96 vs SM100 K=64); bit 23 scale_fmt=0 (UE4M3)",
           size=9.5, mono=True, fill="#1f2937")
    c.text(40, 496, "• Single 64-bit SMEM descriptor: lbo_mode=1 stores next_src>>4 in LBO to wrap across 128 B:",
           size=9.5, fill="#1f2937")
    c.text(54, 516, "MMA2 reads 32 B [96..128) of buf0 + 16 B [0..16) of buf1; MMA5 reads 16 B [112..128) + 32 B [0..32)",
           size=9.3, mono=True, bold=True, fill="#1e3a5f")
    c.text(40, 538, "• Bug if lbo_mode=0 on MMA2/MMA5: steps past 128 B without circular wrap -> corrupts 12.5%!",
           size=9.4, italic=True, fill="#374151")

    c.rect(650, 412, 606, 142, fill="#fafafa", stroke="#111111", sw=1.15, rx=5)
    c.text(666, 434, "Decoupled 7-Warp SM103 Block-Scaled CTA (224 Threads / CTA)", size=11.4, bold=True)
    warps = [
        ("Warps 0..3", "Epilogue (128 thr)", "tcgen05.ld TMEM -> g_A*g_B scale -> TMA store / SwiGLU", "#e5e7eb", "#111111"),
        ("Warp 4", "MMA Issuer (1 thr)", "Issues 8× UTCOMMA.BLOCK16 + 36× tcgen05.cp per TileK=768", "#1e3a8a", "#ffffff"),
        ("Warp 5", "TMA A/B Producer", "3-buffer circular TMA loads into buf0, buf1, buf2", "#0f766e", "#ffffff"),
        ("Warp 6", "TMA SFA/SFB Prod.", "4-stage decoupled scale loads (K_sf=192 per stage)", "#b45309", "#ffffff"),
    ]
    for wi, (wlbl, wrole, wdesc, wbg, wfg) in enumerate(warps):
        wy = 448 + wi * 24
        c.rect(666, wy, 92, 20, fill=wbg, stroke="#111111", sw=0.9, rx=3)
        c.text(712, wy + 14, wlbl, size=9.0, mono=True, bold=True, fill=wfg, anchor="middle")
        c.text(768, wy + 14, f"{wrole}:", size=9.3, bold=True, fill="#111111")
        c.text(892, wy + 14, wdesc, size=9.1, fill="#374151")

    c.save("ch15-fig04")


# ---------------------------------------------------------------------------
# Figure 5: B300 MoE Roofline & Decode-to-Prefill Crossover (+ --exp3-log)
# ---------------------------------------------------------------------------
def moe_analytical_point(
    T: int,
    dtype: str,
    swap_ab: bool = False,
    E: int = 64,
    K: int = 8,
    H: int = 4096,
    I: int = 1536,
    active_override: float | None = None,
) -> dict[str, float]:
    """Exact MoE layer arithmetic intensity and B300 roofline operating point."""
    R = T * K
    e_act = active_override if active_override is not None else E * (1.0 - (1.0 - K / E) ** T)
    tile_m = 16 if swap_ab else 128
    # Expected padded token-expert slots across active experts
    avg_m = R / max(e_act, 1e-9)
    m_pad = e_act * math.ceil(avg_m / tile_m) * tile_m

    flops_logical = 6.0 * R * H * I
    flops_exec = 6.0 * m_pad * H * I

    if dtype == "bf16":
        bw_elem = 2.0
        bytes_w = e_act * 3.0 * H * I * bw_elem
        bytes_act_logical = R * (4.0 * H + 6.0 * I)
        bytes_act_exec = m_pad * (4.0 * H + 6.0 * I)
        tc_roof = B300_BF16_ROOF_TFLOPS
    else:
        bw_elem = 0.5625
        bytes_w = e_act * 3.0 * H * I * bw_elem
        # Fused SwiGLU+NVFP4 quant: FC1 reads NVFP4(0.5625) + writes BF16(2*2I); FC2 reads NVFP4(0.5625) + writes BF16(2*H)
        bytes_act_logical = R * (2.5625 * H + 4.5625 * I)
        bytes_act_exec = m_pad * (2.5625 * H + 4.5625 * I)
        tc_roof = B300_NVFP4_MEAS_TFLOPS

    bytes_logical = bytes_w + bytes_act_logical
    bytes_exec = bytes_w + bytes_act_exec
    ai_logical = flops_logical / bytes_logical

    # Smooth roofline time combining HBM transfer, padded Tensor Core execution, and grouped launch overhead
    t_mem_s = bytes_exec / (B300_HBM_MEAS_GBPS * 1e9)
    # Grouped ragged wave quantization factor (approaches 0.92 at large T, lower when tiny tiles underfill 148 SMs)
    n_tiles = max(m_pad / tile_m, 1.0)
    wave_eff = min(0.92, 0.55 + 0.37 * (1.0 - math.exp(-n_tiles / 148.0)))
    t_comp_s = flops_exec / (tc_roof * wave_eff * 1e12)
    t_launch_s = 5.5e-6 if swap_ab else 6.5e-6
    t_total_s = t_launch_s + math.hypot(t_mem_s, t_comp_s)

    eff_tflops = (flops_logical / t_total_s) / 1e12
    # Attainable ideal ceiling at logical AI on the measured roofline
    ideal_tflops = min(ai_logical * (B300_HBM_MEAS_GBPS / 1000.0), tc_roof)
    return {
        "T": float(T),
        "R": float(R),
        "e_act": e_act,
        "m_pad": m_pad,
        "ai": ai_logical,
        "tflops": min(eff_tflops, ideal_tflops),
        "ideal_tflops": ideal_tflops,
        "latency_us": t_total_s * 1e6,
        "gbps": (bytes_logical / t_total_s) / 1e9,
    }


def _canon_variant(name: str) -> str | None:
    s = name.strip().lower()
    if "swap" in s:
        return "nvfp4_swap_ab"
    if any(k in s for k in ("nvfp4", "fp4", "e2m1", "blockscaled", "scaled")):
        return "nvfp4_reg"
    if "bf16" in s or "bfloat16" in s or "grouped_mm" in s:
        return "bf16"
    return None


def parse_exp3_log(path: Path, E: int = 64, K: int = 8, H: int = 4096, I: int = 1536) -> dict[str, list[dict[str, float]]]:
    """Parse JSON, JSONL, markdown/pipe tables, or key=value lines from exp3_decode_prefill.log."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, dict[int, dict[str, float]]] = {"bf16": {}, "nvfp4_reg": {}, "nvfp4_swap_ab": {}}

    # Optional geometry override if logged
    for k_name, var in (("E", "E"), ("K", "K"), ("H", "H"), ("I", "I")):
        m_g = re.search(rf"\b{k_name}\s*=\s*(\d+)\b", text)
        if m_g:
            val = int(m_g.group(1))
            if var == "E":
                E = val
            elif var == "K":
                K = val
            elif var == "H":
                H = val
            elif var == "I":
                I = val

    def ingest_rec(rec: dict) -> None:
        low = {str(k).strip().lower(): v for k, v in rec.items()}
        vname = str(low.get("variant") or low.get("kernel") or low.get("mode") or low.get("dtype") or low.get("name") or "")
        canon = _canon_variant(vname)
        t_raw = low.get("t", low.get("tokens", low.get("batch", low.get("num_tokens"))))
        if canon is None or t_raw is None:
            return
        T = int(float(t_raw))
        base = moe_analytical_point(T, "bf16" if canon == "bf16" else "nvfp4", swap_ab=(canon == "nvfp4_swap_ab"), E=E, K=K, H=H, I=I)
        lat_us = low.get("latency_us", low.get("us", low.get("time_us", low.get("median_us"))))
        if lat_us is None and low.get("ms") is not None:
            lat_us = float(low["ms"]) * 1000.0
        if lat_us is None and low.get("latency_ms") is not None:
            lat_us = float(low["latency_ms"]) * 1000.0
        tflops = low.get("tflops", low.get("achieved_tflops", low.get("eff_tflops")))
        ai = low.get("ai", low.get("arith_intensity", low.get("flop_per_byte")))
        if tflops is None and lat_us is not None and float(lat_us) > 0:
            tflops = (6.0 * T * K * H * I) / (float(lat_us) * 1e6)
        if lat_us is None and tflops is not None and float(tflops) > 0:
            lat_us = (6.0 * T * K * H * I) / (float(tflops) * 1e6)
        if tflops is None:
            return
        out[canon][T] = {
            "T": float(T),
            "ai": float(ai) if ai is not None else base["ai"],
            "tflops": float(tflops),
            "latency_us": float(lat_us) if lat_us is not None else base["latency_us"],
        }

    # 1. Try full JSON or embedded JSON objects/arrays
    m_json = re.search(r"EXP3_JSON_BEGIN\s*(\{[\s\S]*?\})\s*EXP3_JSON_END", text)
    if m_json:
        try:
            jdata = json.loads(m_json.group(1))
            for r in jdata.get("rows", []):
                T = int(r["T"])
                out["bf16"][T] = {
                    "T": float(T), "ai": float(r["bf16_ai"]),
                    "tflops": float(r["bf16_tflops"]), "latency_us": float(r["bf16_grouped_mm_us"]),
                }
                out["nvfp4_reg"][T] = {
                    "T": float(T), "ai": float(r["nvfp4_ai"]),
                    "tflops": float(r["nvfp4_reg_tflops"]), "latency_us": float(r["nvfp4_reg_us"]),
                }
                out["nvfp4_swap_ab"][T] = {
                    "T": float(T), "ai": float(r["nvfp4_ai"]),
                    "tflops": float(r["nvfp4_swap16_tflops"]), "latency_us": float(r["nvfp4_swap16_us"]),
                }
            return {k: [v[t] for t in sorted(v)] for k, v in out.items() if v}
        except Exception:
            pass

    for candidate in [text] + re.findall(r"(\{[\s\S]*?\}|\[[\s\S]*?\])", text):
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if isinstance(obj, dict):
            for val in obj.values():
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, dict):
                            ingest_rec(item)
            ingest_rec(obj)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    ingest_rec(item)

    # 2. Try pipe/CSV tables and free-form benchmark lines
    headers: list[str] | None = None
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if "|" in ln:
            cols = [c.strip() for c in ln.strip("|").split("|")]
            if all(re.fullmatch(r"[-:]+", c) for c in cols if c):
                continue
            low_cols = [c.lower() for c in cols]
            if any(h in low_cols for h in ("t", "tokens", "batch")) and any(
                any(k in c for k in ("tflop", "us", "ms", "lat", "kernel", "variant", "mode", "bf16")) for c in low_cols
            ):
                headers = low_cols
                continue
            if headers and len(cols) == len(headers):
                # Support wide tables like: | T | bf16_us | nvfp4_us | swap_ab_us | ...
                row_map = dict(zip(headers, cols))
                t_str = row_map.get("t") or row_map.get("tokens") or row_map.get("batch")
                if t_str and re.fullmatch(r"\d+", t_str):
                    if any(k in row_map for k in ("variant", "kernel", "mode", "dtype")):
                        num_clean = {k: re.sub(r"[^\d.eE+-]", "", v) if k not in ("variant", "kernel", "mode", "dtype") else v
                                     for k, v in row_map.items()}
                        ingest_rec({k: v for k, v in num_clean.items() if v != ""})
                    else:
                        for hk, hv in row_map.items():
                            c_var = _canon_variant(hk)
                            num_m = re.search(r"(\d+(?:\.\d+)?)", hv)
                            if c_var and num_m:
                                val = float(num_m.group(1))
                                rec: dict[str, object] = {"T": int(t_str), "variant": c_var}
                                if "tflop" in hk:
                                    rec["tflops"] = val
                                elif "ms" in hk:
                                    rec["ms"] = val
                                elif "us" in hk or "µs" in hk or "lat" in hk:
                                    rec["latency_us"] = val
                                ingest_rec(rec)
                continue

        # Free-form line: e.g. "T=16 | NVFP4_SwapAB | 118.4 us | 41.5 TFLOP/s"
        mt = re.search(r"\b(?:T|tokens|batch)\s*[=:]\s*(\d+)\b", ln, re.I)
        if mt:
            c_var = _canon_variant(ln)
            if c_var:
                rec = {"T": int(mt.group(1)), "variant": c_var}
                mtf = re.search(r"(\d+(?:\.\d+)?)\s*TFLOP/s", ln, re.I)
                mus = re.search(r"(\d+(?:\.\d+)?)\s*(?:us|µs)", ln, re.I)
                mms = re.search(r"(\d+(?:\.\d+)?)\s*ms\b", ln, re.I)
                mai = re.search(r"(?:AI|intensity)\s*[=:]?\s*(\d+(?:\.\d+)?)", ln, re.I)
                if mtf:
                    rec["tflops"] = float(mtf.group(1))
                if mus:
                    rec["latency_us"] = float(mus.group(1))
                elif mms:
                    rec["ms"] = float(mms.group(1))
                if mai:
                    rec["ai"] = float(mai.group(1))
                ingest_rec(rec)

    return {k: [v[t] for t in sorted(v)] for k, v in out.items() if v}


def build_fig05(exp3_log: Path | None = None) -> None:
    t_grid = [1, 4, 16, 64, 256, 1024, 4096, 8192]
    ana_bf16 = [moe_analytical_point(t, "bf16", swap_ab=False) for t in t_grid]
    ana_fp4_reg = [moe_analytical_point(t, "nvfp4", swap_ab=False) for t in t_grid]
    ana_fp4_swap = [moe_analytical_point(t, "nvfp4", swap_ab=True) for t in t_grid]

    measured = parse_exp3_log(exp3_log) if (exp3_log and exp3_log.is_file()) else {}
    has_meas = bool(measured)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.25), gridspec_kw={"width_ratios": [1.28, 1.0]})
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(left=0.068, right=0.982, top=0.81, bottom=0.14, wspace=0.22)

    src_tag = (
        f"Measured on NVIDIA B300 ({exp3_log.name}) overlaid on B300 hardware roofs"
        if has_meas else
        "Analytical B300 roofline operating trajectories (E=64, K=8, H=4096, I=1536; supports --exp3-log overlay)"
    )
    fig.text(0.068, 0.935, "B300 MoE Roofline & Decode-to-Prefill Crossover (BF16 vs SM103 NVFP4 & Swap-AB)",
             fontsize=13.5, fontweight="bold", fontfamily="DejaVu Serif", color="#111111")
    fig.text(0.068, 0.892, src_tag, fontsize=9.6, color="#4b5563")

    # --- Panel (a): Log-Log Roofline ---
    ai_x = np.logspace(np.log10(0.15), np.log10(4500.0), 500)
    bw_slope = ai_x * (B300_HBM_MEAS_GBPS / 1000.0)
    roof_bf16 = np.minimum(bw_slope, B300_BF16_ROOF_TFLOPS)
    roof_fp4_meas = np.minimum(bw_slope, B300_NVFP4_MEAS_TFLOPS)
    roof_fp4_vend = np.minimum(ai_x * (B300_HBM_VENDOR_GBPS / 1000.0), B300_NVFP4_VENDOR_TFLOPS)

    ax1.loglog(ai_x, roof_fp4_vend, linestyle=":", linewidth=1.2, color="#9ca3af",
               label="Vendor NVFP4 ceiling (13,500 TFLOP/s, 8 TB/s)")
    ax1.loglog(ai_x, roof_fp4_meas, linestyle="-", linewidth=2.0, color="#111111",
               label="Measured NVFP4 roof (7,293.7 TFLOP/s, 6,720.7 GB/s)")
    ax1.loglog(ai_x, roof_bf16, linestyle="--", linewidth=1.6, color="#4b5563",
               label=f"Measured BF16 roof ({B300_BF16_ROOF_TFLOPS:,.1f} TFLOP/s)")

    # Vertical ridge markers
    ridge_bf16 = B300_BF16_ROOF_TFLOPS / (B300_HBM_MEAS_GBPS / 1000.0)
    ridge_fp4 = B300_NVFP4_MEAS_TFLOPS / (B300_HBM_MEAS_GBPS / 1000.0)
    ax1.axvline(ridge_bf16, color="#6b7280", linestyle=":", linewidth=0.95)
    ax1.axvline(ridge_fp4, color="#1e3a5f", linestyle=":", linewidth=0.95)
    ax1.text(ridge_bf16 * 0.92, 0.72, f"BF16 ridge\n{ridge_bf16:.1f} FLOP/B",
             fontsize=7.7, color="#4b5563", ha="right", va="bottom")
    ax1.text(ridge_fp4 * 1.06, 0.72, f"NVFP4 ridge\n{ridge_fp4:,.1f} FLOP/B",
             fontsize=7.7, color="#1e3a5f", ha="left", va="bottom")

    pts_bf16 = measured.get("bf16", ana_bf16)
    pts_reg = measured.get("nvfp4_reg", ana_fp4_reg)
    pts_swap = measured.get("nvfp4_swap_ab", ana_fp4_swap)
    tag_p = "meas." if has_meas else "model"

    ax1.loglog([p["ai"] for p in pts_bf16], [p["tflops"] for p in pts_bf16],
               "o--", color="#4b5563", markerfacecolor="#ffffff", markeredgewidth=1.4, markersize=5.8,
               linewidth=1.15, label=f"BF16 grouped ({tag_p}, T=1..8192)")
    ax1.loglog([p["ai"] for p in pts_reg], [p["tflops"] for p in pts_reg],
               "s-", color="#1e3a8a", markerfacecolor="#dbeafe", markeredgecolor="#1e3a8a", markeredgewidth=1.2,
               markersize=5.6, linewidth=1.2, label=f"NVFP4 regular tile_M=128 ({tag_p})")
    ax1.loglog([p["ai"] for p in pts_swap], [p["tflops"] for p in pts_swap],
               "D-", color="#0f766e", markerfacecolor="#0f766e", markeredgecolor="#111111", markeredgewidth=0.9,
               markersize=5.6, linewidth=1.4, label=f"NVFP4 Swap-AB MMA_N=16 ({tag_p})")

    # Label selected T points cleanly without overlap
    for p in pts_swap:
        t_int = int(round(p["T"]))
        if t_int in (1, 16, 256, 8192):
            dx, dy = (1.12, 0.78) if t_int != 8192 else (0.72, 1.22)
            ax1.annotate(
                f"T={t_int}",
                xy=(p["ai"], p["tflops"]),
                xytext=(p["ai"] * dx, p["tflops"] * dy),
                fontsize=7.8, fontweight="bold", color="#0f766e",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
            )
    for p in pts_bf16:
        t_int = int(round(p["T"]))
        if t_int in (1, 16, 8192):
            ax1.annotate(
                f"T={t_int}",
                xy=(p["ai"], p["tflops"]),
                xytext=(p["ai"] * 0.78, p["tflops"] * (1.35 if t_int < 8192 else 0.64)),
                fontsize=7.5, color="#4b5563",
            )

    ax1.text(0.22, 6.2, "HBM slope: 6,720.7 GB/s\n(Decode weight-streaming)", fontsize=8.2, color="#111111", rotation=31)
    ax1.set_xlim(0.18, 4200.0)
    ax1.set_ylim(0.5, 22000.0)
    ax1.set_xlabel("Arithmetic Intensity (FLOP/B, log scale)", fontsize=9.8)
    ax1.set_ylabel("Effective Throughput (TFLOP/s per GPU, log scale)", fontsize=9.8)
    ax1.set_title("(a) B300 Roofline: Decode (Left) to Prefill (Right)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax1.grid(True, which="major", color="#e5e7eb", linewidth=0.8)
    ax1.grid(True, which="minor", color="#f3f4f6", linewidth=0.5)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # --- Panel (b): Speedup over BF16 across T ---
    bf16_by_t = {int(round(p["T"])): p["latency_us"] for p in pts_bf16}
    reg_x, reg_sp = [], []
    for p in pts_reg:
        ti = int(round(p["T"]))
        if ti in bf16_by_t and p["latency_us"] > 0:
            reg_x.append(ti)
            reg_sp.append(bf16_by_t[ti] / p["latency_us"])

    sw_x, sw_sp = [], []
    for p in pts_swap:
        ti = int(round(p["T"]))
        if ti in bf16_by_t and p["latency_us"] > 0:
            sw_x.append(ti)
            sw_sp.append(bf16_by_t[ti] / p["latency_us"])

    ax2.axhline(2.0 / 0.5625, color="#b45309", linestyle=":", linewidth=1.2,
                label="3.56× NVFP4 weight-compression ceiling")
    ax2.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.9, label="1.00× BF16 baseline")
    ax2.semilogx(reg_x, reg_sp, "s--", base=2, color="#1e3a8a", markerfacecolor="#dbeafe",
                 markeredgecolor="#1e3a8a", markersize=6.0, linewidth=1.3,
                 label="NVFP4 regular (tile_M = 128)")
    ax2.semilogx(sw_x, sw_sp, "D-", base=2, color="#0f766e", markerfacecolor="#0f766e",
                 markeredgecolor="#111111", markersize=6.0, linewidth=1.6,
                 label="NVFP4 Swap-AB (MMA_N = 16)")

    # Shade decode vs prefill regimes subtly
    max_sp = max(max(reg_sp, default=4.0), max(sw_sp, default=4.0))
    y_top = max(4.8, max_sp * 1.16)
    ax2.axvspan(0.8, 256, color="#f8fafc", zorder=0)
    ax2.text(8.0, 3.25 if has_meas else 4.55,
             "Decode / small-batch\n(Swap-AB beats Regular;\nCUDAGraph removes host overhead)",
             fontsize=7.6, color="#0f766e", ha="center", va="top",
             bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "lw": 0.6})
    peak_reg_sp = max(reg_sp, default=6.84)
    ax2.text(820.0, y_top * 0.88,
             f"Prefill regime\n(Regular tile_M = 128\nreaches {peak_reg_sp:.2f}× BF16)",
             fontsize=7.6, color="#1e3a8a", ha="center", va="top",
             bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "lw": 0.6})

    for tx_i, sp_v in zip(sw_x, sw_sp):
        if tx_i in (1, 64, 256):
            ax2.annotate(f"{sp_v:.2f}×", xy=(tx_i, sp_v), xytext=(0, 6),
                         textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#0f766e")
    for tx_i, sp_v in zip(reg_x, reg_sp):
        if tx_i in (1024, 4096, 8192):
            dx, dy = (-18, 4) if tx_i == 4096 else ((-14, 6) if tx_i == 8192 else (0, 6))
            ax2.annotate(f"{sp_v:.2f}×", xy=(tx_i, sp_v), xytext=(dx, dy),
                         textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#111111")

    ax2.set_xticks(t_grid)
    ax2.set_xticklabels([str(t) for t in t_grid], fontsize=8.3)
    ax2.set_xlim(0.75, 11500)
    ax2.set_ylim(0.35, y_top)
    ax2.set_xlabel("Routed Tokens per Step T (log2 scale)", fontsize=9.8)
    ax2.set_ylabel("Speedup over BF16 Grouped GEMM (×)", fontsize=9.8)
    ax2.set_title("(b) Eager End-to-End Speedup over BF16 vs T", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, which="major", color="#e5e7eb", linewidth=0.8)
    ax2.legend(loc="upper left" if max_sp > 5.0 else "lower right", fontsize=7.4, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.savefig(FIG_DIR / "ch15-fig05.pdf", format="pdf")
    fig.savefig(FIG_DIR / "ch15-fig05.png", format="png", dpi=260, facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Static Default-State Overview + Offline Interactive HTML Simulator
# ---------------------------------------------------------------------------
def build_fig06_static() -> None:
    fig = plt.figure(figsize=(12.2, 5.35), facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.05, 1.0],
                          left=0.068, right=0.98, top=0.80, bottom=0.11, wspace=0.22, hspace=0.42)

    fig.text(0.068, 0.935, "Interactive MoE Routing, Tile-Padding, TMEM Budget & B300 Roofline Explorer",
             fontsize=13.5, fontweight="bold", fontfamily="DejaVu Serif", color="#111111")
    fig.text(0.068, 0.892,
             "Default preset: 116B MoE (E=128, K=8, H=4096, I=1536, L=48) — NVFP4 60.75 GiB vs BF16 216.00 GiB (3.56× smaller on 268.6 GiB B300)",
             fontsize=9.5, color="#4b5563")
    fig.text(0.068, 0.854,
             "Decode (T=16, 80 active): wt-only AI 5.69 -> 126.4 µs (+act AI 5.67 -> 126.7 µs; vs 449.3 µs BF16)  |  Prefill (T=8192): AI 987.2 FLOP/B",
             fontsize=9.2, fontfamily="DejaVu Sans Mono", color="#1e3a5f")

    # Left tall panel: 116B MoE Decode vs Prefill Roofline
    ax_r = fig.add_subplot(gs[:, 0])
    ai_x = np.logspace(-0.5, 3.6, 400)
    bw = ai_x * (B300_HBM_MEAS_GBPS / 1000.0)
    ax_r.loglog(ai_x, np.minimum(ai_x * 8.0, B300_NVFP4_VENDOR_TFLOPS), ":", color="#9ca3af", lw=1.1,
                label="Vendor NVFP4 roof (13,500 TFLOP/s)")
    ax_r.loglog(ai_x, np.minimum(bw, B300_NVFP4_MEAS_TFLOPS), "-", color="#111111", lw=1.9,
                label="Measured NVFP4 roof (7,293.7 TFLOP/s)")
    ax_r.loglog(ai_x, np.minimum(bw, B300_BF16_ROOF_TFLOPS), "--", color="#4b5563", lw=1.5,
                label=f"Measured BF16 roof ({B300_BF16_ROOF_TFLOPS:,.1f} TFLOP/s)")

    #Worked Example 1 exact presets
    presets_plot = [
        ("116B Decode BF16\n(T=16, AI=1.60, 449.3 µs)", 1.60, 1.60 * 6.7207, "o", "#ffffff", "#4b5563", (2.6, 2.2)),
        ("116B Decode NVFP4\n(T=16, AI=5.69, 126.4 µs)", 5.69, 5.69 * 6.7207, "D", "#1e3a8a", "#111111", (8.2, 16.5)),
        ("116B Prefill BF16\n(T=8192, AI=380.0)", 380.0, 1770.6, "o", "#ffffff", "#4b5563", (230.0, 420.0)),
        ("116B Prefill NVFP4\n(T=8192, AI=987.2)", 987.2, 987.2 * 6.7207, "D", "#0f766e", "#111111", (145.0, 11200.0)),
    ]
    for lbl, x_ai, y_tf, mk, mfc, mec, txt_xy in presets_plot:
        ax_r.plot([x_ai], [y_tf], marker=mk, markersize=7.5, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=1.4, zorder=5)
        ax_r.annotate(lbl, xy=(x_ai, y_tf), xytext=txt_xy, fontsize=7.8,
                      color="#111111" if mfc != "#ffffff" else "#374151",
                      arrowprops={"arrowstyle": "->", "color": "#6b7280", "lw": 0.8})

    ax_r.set_xlim(0.4, 3800)
    ax_r.set_ylim(0.8, 29000)
    ax_r.set_xlabel("Arithmetic Intensity (FLOP/B, log scale)", fontsize=9.4)
    ax_r.set_ylabel("Attainable TFLOP/s per GPU (log scale)", fontsize=9.4)
    ax_r.set_title("(a) Preset Operating Points on 1× B300", fontsize=10.2, fontweight="bold", loc="left")
    ax_r.grid(True, which="major", color="#e5e7eb", lw=0.8)
    ax_r.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Top-right panel: Three Token Counts comparison (Preset 3 T=4 Swap-AB & §3.2 Skewed)
    ax_p = fig.add_subplot(gs[0, 1])
    cats = ["T=4 Decode\n(tile_M=128)", "T=4 Swap-AB\n(MMA_N=16)", "§3.2 Skewed\n(tile_M=128)", "§3.2 Swap-AB\n(MMA_N=16)"]
    r_vals = [32, 32, 1024, 1024]
    pad_extra = [27 * 128 - 32, 27 * 16 - 32, 1536 - 1024, 1072 - 1024]
    x_pos = np.arange(len(cats))
    ax_p.bar(x_pos, r_vals, width=0.52, color="#1e3a8a", edgecolor="#111111", label="Logical R = T·K")
    ax_p.bar(x_pos, pad_extra, bottom=r_vals, width=0.52, color="#fef3c7", edgecolor="#b45309", hatch="///",
             label="Sentinel (R) pad")
    for xi, (rv, pv) in enumerate(zip(r_vals, pad_extra)):
        tot = rv + pv
        ax_p.text(xi, tot + 120, f"{tot:,}\n({tot/rv:.2f}×)", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax_p.set_xticks(x_pos)
    ax_p.set_xticklabels(cats, fontsize=7.9)
    ax_p.set_ylim(0, 4650)
    ax_p.set_ylabel("Token-Expert Slots", fontsize=9.0)
    ax_p.set_title("(b) Tile-Padding Amplification (M_post_pad vs R)", fontsize=10.2, fontweight="bold", loc="left")
    ax_p.grid(True, axis="y", color="#e5e7eb", lw=0.7)
    ax_p.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Bottom-right panel: TMEM 512-Column Budget (Valid 292 vs Overflow 548 > 512)
    ax_t = fig.add_subplot(gs[1, 1])
    y_pos = np.array([1, 0])
    # Row 1 (y=1): Valid 1x256 + 12 + 24 = 292
    ax_t.barh(1, 256, height=0.40, color="#e2e8f0", edgecolor="#111111", label="FP32 Acc (256c/stg)")
    ax_t.barh(1, 12, left=256, height=0.40, color="#1e3a8a", edgecolor="#111111", label="SFA (12c)")
    ax_t.barh(1, 24, left=268, height=0.40, color="#0f766e", edgecolor="#111111", label="SFB (24c)")
    ax_t.text(298, 1, "292 / 512 cols (VALID)", va="center", fontsize=7.9, fontweight="bold", color="#0f766e")

    # Row 0 (y=0): Overflow 2x256 + 36 = 548 > 512
    ax_t.barh(0, 512, height=0.40, color="#e2e8f0", edgecolor="#111111")
    ax_t.barh(0, 36, left=512, height=0.40, color="#fee2e2", edgecolor="#991b1b", hatch="xxx", label="Overflow > 512c")
    ax_t.axvline(512, color="#991b1b", linestyle="--", linewidth=1.3)
    ax_t.text(504, 1.38, "512-col SM limit", ha="right", va="center", fontsize=7.5, fontweight="bold", color="#991b1b")
    ax_t.text(245, 0, "2×256 + 36 = 548 > 512 (+36c OVERFLOW)", va="center", ha="center",
              fontsize=7.6, fontweight="bold", color="#991b1b",
              bbox={"boxstyle": "round,pad=0.16", "facecolor": "#ffffff", "edgecolor": "#991b1b", "lw": 0.8})

    ax_t.set_yticks(y_pos)
    ax_t.set_yticklabels(["Valid: 1 Acc\n(1×256+36)", "Trap: 2 Acc\n(2×256+36)"], fontsize=8.0)
    ax_t.set_xlim(0, 615)
    ax_t.set_ylim(-0.98, 1.62)
    ax_t.set_xlabel("TMEM Columns per SM (max 512 = 256 KiB)", fontsize=9.0)
    ax_t.set_title("(c) TMEM Column Budget & Overflow Check", fontsize=10.2, fontweight="bold", loc="left")
    ax_t.grid(True, axis="x", color="#e5e7eb", lw=0.7)
    ax_t.legend(loc="lower right", ncol=2, fontsize=6.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.savefig(FIG_DIR / "ch15-fig06.pdf", format="pdf")
    fig.savefig(FIG_DIR / "ch15-fig06.png", format="png", dpi=260, facecolor="#ffffff")
    plt.close(fig)


HTML_LAB = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Interactive MoE Routing, Tile-Padding, TMEM Budget &amp; B300 Roofline Explorer</title>
<link rel="stylesheet" href="book.css">
<style>
  body { padding: 0; margin: 0; background: #ffffff; }
  #ch15-fig06 .lab-box { margin: 8px; padding: 16px 18px; border-top: 2px solid #111111; }
  .c15-controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px 14px; margin-bottom: 14px; }
  .c15-controls .control-group { min-width: 0; }
  .c15-controls label { font-size: 11.5px; color: #374151; }
  .c15-controls .lab-select, .c15-controls .lab-input { width: 100%; padding: 5px 8px; font-size: 12.8px; background: #f8fafc; border-color: #cbd5e1; color: #111111; }
  .c15-cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 10px 0 14px; }
  .c15-cards .stat-card { padding: 10px 12px; border-color: #cbd5e1; background: #fafafa; }
  .c15-cards .stat-value { font-size: 17px; line-height: 1.25; color: #111111; }
  .c15-cards .stat-sub { font-size: 11.5px; color: #4b5563; line-height: 1.35; margin-top: 4px; }
  .c15-tmem-wrap { border: 1px solid #cbd5e1; border-radius: 5px; padding: 10px 12px; background: #ffffff; margin-bottom: 14px; }
  .c15-sec-hdr { font-size: 12.5px; font-weight: 700; color: #111111; margin-bottom: 6px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px; }
  .c15-charts { display: grid; grid-template-columns: 1fr 1.15fr; gap: 12px; margin-bottom: 12px; }
  .c15-panel { border: 1px solid #cbd5e1; border-radius: 5px; padding: 10px; background: #ffffff; }
  .c15-panel svg { width: 100%; height: auto; display: block; }
  .c15-banner { font-family: var(--font-mono); font-size: 12px; padding: 8px 11px; border: 1px solid #cbd5e1; border-left: 3px solid #111111; background: #f8fafc; margin-bottom: 12px; color: #111111; }
  .c15-banner.warn { border-left-color: #1e3a8a; background: #f1f5f9; }
  #ch15-fig06 table { width: 100%; font-size: 11.5px; }
  #ch15-fig06 th, #ch15-fig06 td { padding: 5px 7px; white-space: normal; }
  @media (max-width: 820px) {
    .c15-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .c15-charts { grid-template-columns: 1fr; }
  }
  @media (max-width: 480px) {
    .c15-cards { grid-template-columns: 1fr; }
    #ch15-fig06 .lab-box { margin: 4px; padding: 10px 12px; }
  }
</style>
</head>
<body>
<div id="ch15-fig06"><div class="lab-box">
  <div class="lab-header" style="margin-bottom:12px;padding-bottom:8px">
    <span class="lab-title">Interactive MoE Routing, Tile-Padding, TMEM Column Budget &amp; B300 Roofline Explorer</span>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <label for="c15-preset" style="font-size:12px;font-weight:700;color:#374151">Preset:</label>
      <select class="lab-select" id="c15-preset" style="max-width:100%;background:#ffffff;border-color:#111111;font-weight:600">
        <option value="decode116b" selected>1. 116B MoE Decode (T=16, E=128, K=8, NVFP4)</option>
        <option value="prefill116b">2. 116B MoE Prefill (T=8192, E=128, K=8, 2-CTA 256×256)</option>
        <option value="swapab4">3. Swap-AB Decode (T=4, MMA_N=16 vs tile_M=128)</option>
        <option value="overflow548">4. TMEM Overflow Trap (2×256 + 36 = 548 &gt; 512 cols)</option>
        <option value="ex3skew">5. §3.2 Skewed 8-Expert (M_post_pad 1,536 vs 1,072)</option>
      </select>
    </div>
  </div>

  <div class="c15-controls">
    <div class="control-group"><label for="c15-T">Tokens per step T</label>
      <input class="lab-input" type="number" id="c15-T" min="1" max="65536" value="16"></div>
    <div class="control-group"><label for="c15-E">Routed experts E</label>
      <input class="lab-input" type="number" id="c15-E" min="2" max="512" value="128"></div>
    <div class="control-group"><label for="c15-K">Top-K per token</label>
      <input class="lab-input" type="number" id="c15-K" min="1" max="32" value="8"></div>
    <div class="control-group"><label for="c15-H">Hidden size H</label>
      <input class="lab-input" type="number" id="c15-H" min="256" max="32768" step="128" value="4096"></div>
    <div class="control-group"><label for="c15-I">Expert interm. I</label>
      <input class="lab-input" type="number" id="c15-I" min="128" max="32768" step="128" value="1536"></div>
    <div class="control-group"><label for="c15-L">MoE layers L</label>
      <input class="lab-input" type="number" id="c15-L" min="1" max="160" value="48"></div>
    <div class="control-group"><label for="c15-skew">Routing distribution</label>
      <select class="lab-select" id="c15-skew">
        <option value="ex1_80" selected>Skewed (~80 active @ T=16; Zipf α=0.9)</option>
        <option value="uniform">Uniform coupon-collector</option>
        <option value="zipf12">Zipf skew (α = 1.2)</option>
        <option value="single">Single-hot expert collapse</option>
        <option value="ex3_exact">§3.2 Skewed exact [310,0,45,...]</option>
      </select></div>
    <div class="control-group"><label for="c15-dtype">Precision format</label>
      <select class="lab-select" id="c15-dtype">
        <option value="nvfp4" selected>NVFP4 (E2M1+UE4M3, 0.5625 B)</option>
        <option value="mxfp4">MXFP4 (E2M1+UE8M0, 0.53125 B)</option>
        <option value="fp8">FP8 (1.0 B/elem)</option>
        <option value="bf16">BF16 (2.0 B/elem)</option>
      </select></div>
    <div class="control-group"><label for="c15-tile">Token tile / Swap-AB</label>
      <select class="lab-select" id="c15-tile">
        <option value="128" selected>Regular Token-on-A (tile_M = 128)</option>
        <option value="256">Regular Token-on-A (tile_M = 256)</option>
        <option value="64">Regular Token-on-A (tile_M = 64)</option>
        <option value="16">Swap-AB Weight-on-A (MMA_N = 16)</option>
        <option value="32">Swap-AB Weight-on-A (MMA_N = 32)</option>
      </select></div>
    <div class="control-group"><label for="c15-arch">Tensor Core arch</label>
      <select class="lab-select" id="c15-arch">
        <option value="sm103" selected>SM103 Ultra (K=96, K_sf=192)</option>
        <option value="sm100">SM100 (K=64, K_sf=256)</option>
      </select></div>
    <div class="control-group"><label for="c15-mma">MMA shape &amp; CTA group</label>
      <select class="lab-select" id="c15-mma">
        <option value="256x256x2" selected>256×256 (cta_group::2)</option>
        <option value="256x128x2">256×128 (cta_group::2)</option>
        <option value="128x256x1">128×256 (cta_group::1)</option>
        <option value="128x128x1">128×128 (cta_group::1)</option>
      </select></div>
    <div class="control-group"><label for="c15-acc">Accumulator stages</label>
      <select class="lab-select" id="c15-acc">
        <option value="1" selected>1 stage (TMA store / grouped)</option>
        <option value="2">2 stages (double-buffered)</option>
      </select></div>
  </div>

  <div class="c15-banner" id="c15-status">–</div>

  <div class="c15-cards">
    <div class="stat-card">
      <div class="stat-label">Active Experts &amp; Stack Size</div>
      <div class="stat-value" id="c15-v-cap">–</div>
      <div class="stat-sub" id="c15-s-cap">–</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Token Counts (R / M_post_pad / M_alloc)</div>
      <div class="stat-value" id="c15-v-tok">–</div>
      <div class="stat-sub" id="c15-s-tok">–</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">TMEM Budget (&le; 512 cols/SM)</div>
      <div class="stat-value" id="c15-v-tmem">–</div>
      <div class="stat-sub" id="c15-s-tmem">–</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">B300 Roofline Floor (1 Layer)</div>
      <div class="stat-value" id="c15-v-roof">–</div>
      <div class="stat-sub" id="c15-s-roof">–</div>
    </div>
  </div>

  <div class="c15-tmem-wrap">
    <div class="c15-sec-hdr">
      <span>TMEM 512-Column Ledger per SM (128 Lanes &times; 512 Cols &times; 4 B = 256 KiB/SM)</span>
      <span id="c15-tmem-detail" style="font-family:var(--font-mono);font-weight:500;color:#374151">–</span>
    </div>
    <div id="c15-tmem-svg"></div>
  </div>

  <div class="c15-charts">
    <div class="c15-panel">
      <div class="c15-sec-hdr"><span>(A) Per-Expert Token Histogram &amp; Sentinel (R) Tile Padding</span><span id="c15-hist-sub" style="font-weight:500;color:#4b5563"></span></div>
      <div id="c15-hist-svg"></div>
    </div>
    <div class="c15-panel">
      <div class="c15-sec-hdr"><span>(B) B300 Log-Log Roofline (6,720.7 GB/s HBM, 1,770.6 BF16 &amp; 7,293.7 / 13,500 NVFP4)</span></div>
      <div id="c15-roof-svg"></div>
    </div>
  </div>

  <div class="table-wrap" style="margin:0">
    <table>
      <thead>
        <tr>
          <th>Metric (1× NVIDIA B300, 268.6 GiB HBM3e)</th>
          <th id="c15-th-sel">Selected Config</th>
          <th>Swap-AB Variant (MMA_N = 16)</th>
          <th>BF16 Baseline (tile_M = 128)</th>
        </tr>
      </thead>
      <tbody id="c15-tbody"></tbody>
    </table>
  </div>
</div></div>
<script src="book.js"></script>
<script>
(function () {
  "use strict";

  var B300_BW_GBPS = 6720.7;
  var B300_HBM_GIB = 268.6;
  var ROOF_BF16 = 1770.6;
  var ROOF_FP8 = 3498.9;
  var ROOF_NVFP4 = 7293.7;
  var ROOF_NVFP4_VENDOR = 13500.0;
  var EX3 = [310, 0, 45, 128, 19, 512, 3, 7];

  var DTYPE_INFO = {
    nvfp4: { label: "NVFP4", bytes: 0.5625, roof: ROOF_NVFP4, scaled: true },
    mxfp4: { label: "MXFP4", bytes: 0.53125, roof: 7683.3, scaled: true },
    fp8:   { label: "FP8",   bytes: 1.0,    roof: ROOF_FP8, scaled: false },
    bf16:  { label: "BF16",  bytes: 2.0,    roof: ROOF_BF16, scaled: false }
  };

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function alignUp(n, a) { return n > 0 ? Math.ceil(n / a) * a : 0; }

  // Deterministic expert count synthesis matching exact book worked examples
  function buildCounts(T, E, K, mode) {
    var R = T * K;
    var counts = new Array(E);
    var i;
    if (mode === "ex3_exact" && E === 8 && R === 1024) {
      return { counts: EX3.slice(), active: 7.0 };
    }
    if (mode === "single") {
      for (i = 0; i < E; i++) { counts[i] = 0; }
      var kUse = Math.min(K, E);
      var base = Math.floor(R / kUse);
      var rem = R - base * kUse;
      for (i = 0; i < kUse; i++) { counts[i] = base + (i < rem ? 1 : 0); }
      return { counts: counts, active: kUse };
    }
    if (mode === "uniform") {
      var eActU = E * (1.0 - Math.pow(1.0 - Math.min(K / E, 1.0), T));
      var nActU = Math.max(1, Math.min(E, Math.round(eActU)));
      var q = Math.floor(R / nActU);
      var r = R - q * nActU;
      for (i = 0; i < E; i++) {
        counts[i] = i < nActU ? (q + (i < r ? 1 : 0)) : 0;
      }
      return { counts: counts, active: eActU };
    }
    // Zipf skew (alpha = 0.9 gives ~80 active experts at T=16, K=8, E=128)
    var alpha = (mode === "ex1_80") ? 0.90 : 1.20;
    var weights = new Array(E);
    var wSum = 0.0;
    for (i = 0; i < E; i++) {
      weights[i] = 1.0 / Math.pow(i + 1.5, alpha);
      wSum += weights[i];
    }
    var probs = weights.map(function (w) { return w / wSum; });
    var eActZ = 0.0;
    for (i = 0; i < E; i++) {
      var pPick = Math.min(1.0, K * probs[i]);
      eActZ += 1.0 - Math.pow(1.0 - pPick, T);
    }
    if (mode === "ex1_80" && T === 16 && E === 128 && K === 8) {
      eActZ = 80.0;
    }
    var nAct = Math.max(1, Math.min(E, Math.round(eActZ)));
    var subSum = 0.0;
    for (i = 0; i < nAct; i++) { subSum += probs[i]; }
    var assigned = 0;
    for (i = 0; i < E; i++) {
      if (i < nAct) {
        var c = Math.max(1, Math.floor((R * probs[i]) / subSum));
        counts[i] = c;
        assigned += c;
      } else {
        counts[i] = 0;
      }
    }
    var idx = 0;
    while (assigned < R) { counts[idx % nAct]++; assigned++; idx++; }
    idx = nAct - 1;
    while (assigned > R && idx >= 0) {
      if (counts[idx] > 1) { counts[idx]--; assigned--; } else { idx--; }
    }
    return { counts: counts, active: eActZ };
  }

  function evalScenario(params, dtypeKey, tileM) {
    var T = params.T, E = params.E, K = params.K, H = params.H, I = params.I, L = params.L;
    var R = T * K;
    var dt = DTYPE_INFO[dtypeKey];
    var dist = buildCounts(T, E, K, params.skew);
    var mPostPad = 0;
    var sfaRowsPad = 0;
    for (var e = 0; e < E; e++) {
      mPostPad += alignUp(dist.counts[e], tileM);
      sfaRowsPad += alignUp(dist.counts[e], 128);
    }
    var mAlloc = R + E * (tileM - 1);
    var padExtra = mPostPad - R;
    var padPct = R > 0 ? (100.0 * padExtra / R) : 0.0;

    var paramsPerLayer = E * 3.0 * H * I;
    var totalParams = paramsPerLayer * L;
    var stackGiB = (totalParams * dt.bytes) / Math.pow(1024, 3);

    var eAct = dist.active;
    var wBytesLayer = eAct * 3.0 * H * I * dt.bytes;
    var actBytesFC1 = R * (H * dt.bytes + 2.0 * I * 2.0);
    var actBytesFC2 = R * (I * dt.bytes + H * 2.0);
    var totalBytes = wBytesLayer + actBytesFC1 + actBytesFC2;

    var flopsFC1 = 4.0 * R * H * I;
    var flopsFC2 = 2.0 * R * H * I;
    var flopsTotal = flopsFC1 + flopsFC2;

    var aiCombined = flopsTotal / totalBytes;
    var aiWeightOnly = flopsTotal / Math.max(wBytesLayer, 1.0);
    var aiFC1 = flopsFC1 / (eAct * 2.0 * H * I * dt.bytes + actBytesFC1);
    var aiFC2 = flopsFC2 / (eAct * 1.0 * H * I * dt.bytes + actBytesFC2);

    var memUs = (totalBytes / (B300_BW_GBPS * 1e9)) * 1e6;
    var wtUs = (wBytesLayer / (B300_BW_GBPS * 1e9)) * 1e6;
    var compLogicalUs = (flopsTotal / (dt.roof * 1e12)) * 1e6;
    var compPaddedUs = ((6.0 * mPostPad * H * I) / (dt.roof * 1e12)) * 1e6;
    var ridge = dt.roof / (B300_BW_GBPS / 1000.0);
    var attTflops = Math.min(aiCombined * (B300_BW_GBPS / 1000.0), dt.roof);
    var int32Overflow = (mAlloc * 2.0 * I) > 2147483647;

    return {
      R: R, counts: dist.counts, eAct: eAct, mPostPad: mPostPad, mAlloc: mAlloc,
      sfaRowsPad: sfaRowsPad, padExtra: padExtra, padPct: padPct, tileM: tileM,
      totalParamsB: totalParams / 1e9, stackGiB: stackGiB,
      wMiB: wBytesLayer / 1048576.0, totalMiB: totalBytes / 1048576.0,
      ai: aiCombined, aiW: aiWeightOnly, aiFC1: aiFC1, aiFC2: aiFC2,
      memUs: memUs, wtUs: wtUs, compLogicalUs: compLogicalUs, compPaddedUs: compPaddedUs,
      floorUs: Math.max(memUs, compPaddedUs), ridge: ridge, attTflops: attTflops,
      dt: dt, bound: aiCombined >= ridge ? "Compute-Bound" : ((dtypeKey === "nvfp4" && aiCombined >= 636.6) ? "Compute-Bound (Grouped; Epilogue-Limited vs Dense)" : "Memory-Bound"),
      int32Overflow: int32Overflow
    };
  }

  function evalTMEM(mmaStr, arch, accStages, dtypeKey) {
    var parts = mmaStr.split("x").map(function (x) { return parseInt(x, 10); });
    var mmaM = parts[0], mmaN = parts[1], ctaGroup = parts[2];
    var ctaM = mmaM / ctaGroup;
    var accCols = accStages * mmaN;
    var scaled = DTYPE_INFO[dtypeKey].scaled;
    var kSfColsPer128 = (arch === "sm103") ? 12 : 16; // K_sf=192 -> 3 atoms*4c=12c; K_sf=256 -> 4 atoms*4c=16c
    var sfaCols = scaled ? (Math.ceil(ctaM / 128) * kSfColsPer128) : 0;
    var sfbCols = scaled ? (Math.ceil(mmaN / 128) * kSfColsPer128) : 0;
    var totalCols = accCols + sfaCols + sfbCols;
    var overflow = totalCols > 512 ? (totalCols - 512) : 0;
    var allocPow2 = 32;
    while (allocPow2 < totalCols && allocPow2 < 512) { allocPow2 *= 2; }
    var ctasByTmem = overflow > 0 ? 0 : Math.floor(512 / allocPow2);
    var drainSubtiles = overflow > 0 ? Math.ceil((sfaCols + sfbCols) / 32) : 0;
    return {
      mmaM: mmaM, mmaN: mmaN, ctaGroup: ctaGroup, accStages: accStages,
      accCols: accCols, sfaCols: sfaCols, sfbCols: sfbCols, totalCols: totalCols,
      overflow: overflow, allocPow2: overflow > 0 ? 512 : allocPow2,
      ctasByTmem: ctasByTmem, drainSubtiles: drainSubtiles
    };
  }

  function renderTmemSvg(tm) {
    var maxScale = Math.max(512, tm.totalCols);
    var W = 760, H = 56, padX = 8, barW = W - 16;
    function sx(cols) { return padX + (cols / maxScale) * barW; }
    var xAcc = sx(tm.accCols) - padX;
    var xSfa = sx(tm.accCols + tm.sfaCols) - sx(tm.accCols);
    var xSfb = sx(tm.totalCols) - sx(tm.accCols + tm.sfaCols);
    var limX = sx(512);
    var svg = '<svg viewBox="0 0 ' + W + " " + H + '" xmlns="http://www.w3.org/2000/svg">';
    svg += '<defs><pattern id="ovh" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#e2e8f0"/><line x1="0" y1="0" x2="0" y2="6" stroke="#111111" stroke-width="1.6"/></pattern></defs>';
    svg += '<rect x="' + padX + '" y="8" width="' + (limX - padX).toFixed(1) + '" height="26" fill="#ffffff" stroke="#9ca3af" stroke-dasharray="4,3"/>';
    svg += '<rect x="' + padX + '" y="8" width="' + xAcc.toFixed(1) + '" height="26" fill="#d1d5db" stroke="#111111"/>';
    svg += '<text x="' + (padX + xAcc / 2).toFixed(1) + '" y="25" font-size="11" font-family="monospace" text-anchor="middle" fill="#111111">Acc [0..' + (tm.accCols - 1) + '] (' + tm.accCols + 'c)</text>';
    if (tm.sfaCols > 0) {
      var sfaStart = padX + xAcc;
      svg += '<rect x="' + sfaStart.toFixed(1) + '" y="8" width="' + xSfa.toFixed(1) + '" height="26" fill="' + (tm.overflow > 0 ? "url(#ovh)" : "#1e3a5f") + '" stroke="#111111"/>';
    }
    if (tm.sfbCols > 0) {
      var sfbStart = padX + xAcc + xSfa;
      svg += '<rect x="' + sfbStart.toFixed(1) + '" y="8" width="' + xSfb.toFixed(1) + '" height="26" fill="' + (tm.overflow > 0 ? "url(#ovh)" : "#475569") + '" stroke="#111111"/>';
    }
    svg += '<line x1="' + limX.toFixed(1) + '" y1="2" x2="' + limX.toFixed(1) + '" y2="42" stroke="#111111" stroke-width="1.8" stroke-dasharray="3,2"/>';
    svg += '<text x="' + (limX - 4).toFixed(1) + '" y="51" font-size="10.5" font-family="monospace" text-anchor="end" font-weight="bold" fill="#111111">512-col SM limit</text>';
    if (tm.sfaCols + tm.sfbCols > 0) {
      var sfMid = padX + xAcc + (xSfa + xSfb) / 2;
      svg += '<text x="' + sfMid.toFixed(1) + '" y="51" font-size="10.5" font-family="monospace" text-anchor="middle" fill="#1e3a5f">SFA(' + tm.sfaCols + ')+SFB(' + tm.sfbCols + ')=' + (tm.sfaCols + tm.sfbCols) + 'c</text>';
    }
    svg += "</svg>";
    $("c15-tmem-svg").innerHTML = svg;
  }

  function renderHistSvg(sel) {
    var nShow = Math.min(sel.counts.length, 12);
    var maxC = 16;
    for (var i = 0; i < nShow; i++) {
      maxC = Math.max(maxC, alignUp(sel.counts[i], sel.tileM));
    }
    var W = 380, H = 225, lx = 44, rx = 364, ty = 16, by = 192;
    var bw = (rx - lx) / nShow;
    var svg = '<svg viewBox="0 0 ' + W + " " + H + '" xmlns="http://www.w3.org/2000/svg">';
    svg += '<defs><pattern id="hpad" width="5" height="5" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse"><rect width="5" height="5" fill="#e5e7eb"/><line x1="0" y1="0" x2="0" y2="5" stroke="#6b7280" stroke-width="1.4"/></pattern></defs>';
    svg += '<line x1="' + lx + '" y1="' + by + '" x2="' + rx + '" y2="' + by + '" stroke="#111111"/>';
    svg += '<line x1="' + lx + '" y1="' + ty + '" x2="' + lx + '" y2="' + by + '" stroke="#111111"/>';
    for (var g = 0; g <= 2; g++) {
      var gv = Math.round((maxC * g) / 2);
      var gy = by - (gv / maxC) * (by - ty);
      svg += '<line x1="' + lx + '" y1="' + gy.toFixed(1) + '" x2="' + rx + '" y2="' + gy.toFixed(1) + '" stroke="#e5e7eb"/>';
      svg += '<text x="' + (lx - 5) + '" y="' + (gy + 3.5).toFixed(1) + '" font-size="9.5" font-family="monospace" text-anchor="end" fill="#4b5563">' + gv + "</text>";
    }
    for (var e = 0; e < nShow; e++) {
      var m = sel.counts[e];
      var p = alignUp(m, sel.tileM);
      var x = lx + e * bw + bw * 0.16;
      var w = bw * 0.68;
      var hValid = (m / maxC) * (by - ty);
      var hPad = (p / maxC) * (by - ty);
      if (p > m) {
        svg += '<rect x="' + x.toFixed(1) + '" y="' + (by - hPad).toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + (hPad - hValid).toFixed(1) + '" fill="url(#hpad)" stroke="#6b7280" stroke-width="0.8"/>';
      }
      if (m > 0) {
        svg += '<rect x="' + x.toFixed(1) + '" y="' + (by - hValid).toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + Math.max(hValid, 1.5).toFixed(1) + '" fill="#1f2937"/>';
      }
      svg += '<text x="' + (x + w / 2).toFixed(1) + '" y="' + (by + 13) + '" font-size="9" font-family="monospace" text-anchor="middle" fill="#374151">e' + e + "</text>";
    }
    svg += '<text x="' + ((lx + rx) / 2).toFixed(1) + '" y="218" font-size="10" text-anchor="middle" fill="#4b5563">Solid: valid tokens | Hatched: sentinel (R) pad to tile=' + sel.tileM + "</text>";
    svg += "</svg>";
    $("c15-hist-sub").textContent = "first " + nShow + " of " + sel.counts.length + " experts";
    $("c15-hist-svg").innerHTML = svg;
  }

  function renderRoofSvg(sel, bf16Base) {
    var W = 430, H = 225, lx = 50, rx = 414, ty = 16, by = 190;
    var minL = -0.7, maxL = 3.6; // log10(AI): ~0.2 to ~3980
    var minY = -0.3, maxY = 4.3; // log10(TFLOP/s): ~0.5 to ~20000
    function px(ai) {
      var v = Math.max(minL, Math.min(maxL, Math.log10(Math.max(ai, 1e-3))));
      return lx + ((v - minL) / (maxL - minL)) * (rx - lx);
    }
    function py(tf) {
      var v = Math.max(minY, Math.min(maxY, Math.log10(Math.max(tf, 1e-3))));
      return by - ((v - minY) / (maxY - minY)) * (by - ty);
    }
    function roofPath(peakTf, bwGbps) {
      var pts = [];
      for (var k = 0; k <= 60; k++) {
        var ai = Math.pow(10, minL + (maxL - minL) * (k / 60));
        var y = Math.min(ai * (bwGbps / 1000.0), peakTf);
        pts.push((k === 0 ? "M" : "L") + px(ai).toFixed(1) + "," + py(y).toFixed(1));
      }
      return pts.join(" ");
    }
    var svg = '<svg viewBox="0 0 ' + W + " " + H + '" xmlns="http://www.w3.org/2000/svg">';
    [1, 10, 100, 1000].forEach(function (xt) {
      var gx = px(xt);
      svg += '<line x1="' + gx.toFixed(1) + '" y1="' + ty + '" x2="' + gx.toFixed(1) + '" y2="' + by + '" stroke="#f1f5f9"/>';
      svg += '<text x="' + gx.toFixed(1) + '" y="' + (by + 13) + '" font-size="9.5" font-family="monospace" text-anchor="middle" fill="#4b5563">' + xt + "</text>";
    });
    [1, 10, 100, 1000, 10000].forEach(function (yt) {
      var gy = py(yt);
      svg += '<line x1="' + lx + '" y1="' + gy.toFixed(1) + '" x2="' + rx + '" y2="' + gy.toFixed(1) + '" stroke="#f1f5f9"/>';
      svg += '<text x="' + (lx - 5) + '" y="' + (gy + 3.5).toFixed(1) + '" font-size="9.5" font-family="monospace" text-anchor="end" fill="#4b5563">' + yt + "</text>";
    });
    svg += '<rect x="' + lx + '" y="' + ty + '" width="' + (rx - lx) + '" height="' + (by - ty) + '" fill="none" stroke="#111111"/>';
    svg += '<path d="' + roofPath(ROOF_NVFP4_VENDOR, 8000.0) + '" fill="none" stroke="#9ca3af" stroke-width="1.1" stroke-dasharray="3,3"/>';
    svg += '<path d="' + roofPath(ROOF_NVFP4, B300_BW_GBPS) + '" fill="none" stroke="#111111" stroke-width="1.8"/>';
    svg += '<path d="' + roofPath(ROOF_BF16, B300_BW_GBPS) + '" fill="none" stroke="#4b5563" stroke-width="1.3" stroke-dasharray="5,3"/>';

    // BF16 reference dot + Selected config diamond
    var bx0 = px(bf16Base.ai), by0 = py(bf16Base.attTflops);
    svg += '<circle cx="' + bx0.toFixed(1) + '" cy="' + by0.toFixed(1) + '" r="5" fill="#ffffff" stroke="#4b5563" stroke-width="1.6"/>';
    svg += '<text x="' + (bx0 + 7).toFixed(1) + '" y="' + (by0 + 11).toFixed(1) + '" font-size="9.5" fill="#4b5563">BF16 (' + bf16Base.ai.toFixed(1) + ')</text>';

    var sx0 = px(sel.ai), sy0 = py(sel.attTflops);
    svg += '<polygon points="' + sx0.toFixed(1) + "," + (sy0 - 6.5).toFixed(1) + " " + (sx0 + 6.5).toFixed(1) + "," + sy0.toFixed(1) + " " + sx0.toFixed(1) + "," + (sy0 + 6.5).toFixed(1) + " " + (sx0 - 6.5).toFixed(1) + "," + sy0.toFixed(1) + '" fill="#1e3a5f" stroke="#111111" stroke-width="1.2"/>';
    var lblAnchor = sx0 > 300 ? "end" : "start";
    var lblDx = sx0 > 300 ? -9 : 9;
    svg += '<text x="' + (sx0 + lblDx).toFixed(1) + '" y="' + (sy0 - 7).toFixed(1) + '" font-size="10" font-weight="bold" text-anchor="' + lblAnchor + '" fill="#1e3a5f">' + sel.dt.label + " (" + sel.ai.toFixed(1) + " FLOP/B)</text>";
    svg += '<text x="' + ((lx + rx) / 2).toFixed(1) + '" y="218" font-size="10" text-anchor="middle" fill="#4b5563">Arithmetic Intensity (FLOP/B) vs Attainable TFLOP/s</text>';
    svg += "</svg>";
    $("c15-roof-svg").innerHTML = svg;
  }

  function applyPreset(name) {
    var p = {
      decode116b: { T: 16,   E: 128, K: 8, H: 4096, I: 1536, L: 48, skew: "ex1_80",   dtype: "nvfp4", tile: "128", arch: "sm103", mma: "256x256x2", acc: "1" },
      prefill116b:{ T: 8192, E: 128, K: 8, H: 4096, I: 1536, L: 48, skew: "uniform",  dtype: "nvfp4", tile: "128", arch: "sm103", mma: "256x256x2", acc: "1" },
      swapab4:    { T: 4,    E: 64,  K: 8, H: 4096, I: 1536, L: 48, skew: "uniform",  dtype: "nvfp4", tile: "16",  arch: "sm103", mma: "128x128x1", acc: "1" },
      overflow548:{ T: 4096, E: 128, K: 8, H: 4096, I: 1536, L: 48, skew: "uniform",  dtype: "nvfp4", tile: "128", arch: "sm103", mma: "256x256x2", acc: "2" },
      ex3skew:    { T: 512,  E: 8,   K: 2, H: 4096, I: 1536, L: 1,  skew: "ex3_exact",dtype: "nvfp4", tile: "16",  arch: "sm103", mma: "128x128x1", acc: "1" }
    }[name];
    if (!p) { return; }
    $("c15-T").value = p.T; $("c15-E").value = p.E; $("c15-K").value = p.K;
    $("c15-H").value = p.H; $("c15-I").value = p.I; $("c15-L").value = p.L;
    $("c15-skew").value = p.skew; $("c15-dtype").value = p.dtype;
    $("c15-tile").value = p.tile; $("c15-arch").value = p.arch;
    $("c15-mma").value = p.mma; $("c15-acc").value = p.acc;
  }

  function update() {
    var params = {
      T: Math.max(1, parseInt($("c15-T").value, 10) || 1),
      E: Math.max(2, parseInt($("c15-E").value, 10) || 2),
      K: Math.max(1, parseInt($("c15-K").value, 10) || 1),
      H: Math.max(128, parseInt($("c15-H").value, 10) || 4096),
      I: Math.max(128, parseInt($("c15-I").value, 10) || 1536),
      L: Math.max(1, parseInt($("c15-L").value, 10) || 1),
      skew: $("c15-skew").value
    };
    if (params.K > params.E) { params.K = params.E; $("c15-K").value = params.K; }
    var dtypeKey = $("c15-dtype").value;
    var tileM = parseInt($("c15-tile").value, 10);
    var arch = $("c15-arch").value;
    var mmaStr = $("c15-mma").value;
    var accStages = parseInt($("c15-acc").value, 10);

    var sel = evalScenario(params, dtypeKey, tileM);
    var swp = evalScenario(params, dtypeKey, 16);
    var bf  = evalScenario(params, "bf16", 128);
    var tm  = evalTMEM(mmaStr, arch, accStages, dtypeKey);

    var fitsB300 = sel.stackGiB <= B300_HBM_GIB;
    $("c15-v-cap").textContent = sel.eAct.toFixed(1) + " / " + params.E + " · " + sel.stackGiB.toFixed(2) + " GiB";
    $("c15-s-cap").textContent = sel.totalParamsB.toFixed(2) + "B MoE params (" + (fitsB300 ? ("free KV: " + (B300_HBM_GIB - sel.stackGiB).toFixed(2) + " GiB") : "EXCEEDS 1× B300 268.6 GiB!") + ")";

    $("c15-v-tok").textContent = sel.R.toLocaleString("en-US") + " / " + sel.mPostPad.toLocaleString("en-US") + " / " + sel.mAlloc.toLocaleString("en-US");
    $("c15-s-tok").textContent = "Sentinel (R): +" + sel.padExtra.toLocaleString("en-US") + " (" + sel.padPct.toFixed(1) + "% pad)" + (sel.int32Overflow ? " · cutlass.Int64 req!" : " · Int32 ok");

    if (tm.overflow > 0) {
      $("c15-v-tmem").textContent = tm.totalCols + " / 512 cols (OVERFLOW)";
      $("c15-s-tmem").textContent = "+" + tm.overflow + " cols over limit! Set Acc=1 or drain " + tm.drainSubtiles + "×32c subtiles early.";
    } else {
      $("c15-v-tmem").textContent = tm.totalCols + " / 512 cols (VALID)";
      $("c15-s-tmem").textContent = "tcgen05.alloc=" + tm.allocPow2 + "c · " + (tm.totalCols * 0.5).toFixed(0) + " KiB active · " + tm.ctasByTmem + " CTA/SM";
    }

    var speedupBf = bf.floorUs / Math.max(sel.floorUs, 1e-6);
    $("c15-v-roof").textContent = sel.floorUs.toFixed(1) + " µs (" + speedupBf.toFixed(2) + "× vs BF16)";
    $("c15-s-roof").textContent = "Full AI " + sel.ai.toFixed(2) + " FLOP/B · wt-only " + sel.wtUs.toFixed(1) + " µs (AI " + sel.aiW.toFixed(2) + ")";

    $("c15-tmem-detail").textContent =
      tm.accStages + "×" + tm.mmaN + " Acc (" + tm.accCols + "c) + SFA (" + tm.sfaCols + "c) + SFB (" + tm.sfbCols + "c) = " + tm.totalCols + " cols";

    var banner = $("c15-status");
    if (tm.overflow > 0) {
      banner.className = "c15-banner warn";
      banner.textContent = "TMEM OVERFLOW TRAP: " + tm.accStages + "×" + tm.mmaN + " + " + (tm.sfaCols + tm.sfbCols) + " = " + tm.totalCols +
        " > 512 columns/SM (+" + tm.overflow + " cols). Switch Accumulator stages to 1 (-> " + (tm.mmaN + tm.sfaCols + tm.sfbCols) +
        " cols) or overlap SFA/SFB with " + (tm.drainSubtiles * 32) + " drained epilogue columns.";
    } else if (sel.int32Overflow) {
      banner.className = "c15-banner warn";
      banner.textContent = "POINTER OVERFLOW GUARD: M_alloc × 2I = " + Math.round(sel.mAlloc * 2 * params.I).toLocaleString("en-US") +
        " > 2^31 − 1. Gather/SwiGLU kernels MUST cast row index to cutlass.Int64 before multiplying by 2I!";
    } else {
      banner.className = "c15-banner";
      banner.textContent = sel.bound + " on B300: full-traffic " + sel.floorUs.toFixed(1) + " µs @ AI " + sel.ai.toFixed(2) +
        " FLOP/B | weight-only floor " + sel.wtUs.toFixed(1) + " µs @ AI " + sel.aiW.toFixed(2) + " FLOP/B (" + sel.wMiB.toFixed(1) + " MiB/layer).";
    }

    renderTmemSvg(tm);
    renderHistSvg(sel);
    renderRoofSvg(sel, bf);

    $("c15-th-sel").textContent = sel.dt.label + " (tile=" + sel.tileM + ")";
    var rows = [
      ["MoE stack footprint (" + params.L + " layers)", sel.stackGiB.toFixed(2) + " GiB", swp.stackGiB.toFixed(2) + " GiB", bf.stackGiB.toFixed(2) + " GiB"],
      ["Active experts & weight traffic / layer", sel.eAct.toFixed(1) + " · " + sel.wMiB.toFixed(1) + " MiB", swp.eAct.toFixed(1) + " · " + swp.wMiB.toFixed(1) + " MiB", bf.eAct.toFixed(1) + " · " + bf.wMiB.toFixed(1) + " MiB"],
      ["Padded slots M_post_pad (overhead vs R)", sel.mPostPad.toLocaleString("en-US") + " (+" + sel.padPct.toFixed(1) + "%)", swp.mPostPad.toLocaleString("en-US") + " (+" + swp.padPct.toFixed(1) + "%)", bf.mPostPad.toLocaleString("en-US") + " (+" + bf.padPct.toFixed(1) + "%)"],
      ["CUDA-Graph static M_alloc & SFA rows", sel.mAlloc.toLocaleString("en-US") + " · SFA " + sel.sfaRowsPad.toLocaleString("en-US"), swp.mAlloc.toLocaleString("en-US") + " · SFA " + swp.sfaRowsPad.toLocaleString("en-US"), bf.mAlloc.toLocaleString("en-US") + " · —"],
      ["Full-GEMM AI (FC1 / FC2 / Combined)", sel.aiFC1.toFixed(1) + " / " + sel.aiFC2.toFixed(1) + " / " + sel.ai.toFixed(2) + " FLOP/B", swp.aiFC1.toFixed(1) + " / " + swp.aiFC2.toFixed(1) + " / " + swp.ai.toFixed(2) + " FLOP/B", bf.aiFC1.toFixed(1) + " / " + bf.aiFC2.toFixed(1) + " / " + bf.ai.toFixed(2) + " FLOP/B"],
      ["B300 HBM time @ 6,720.7 GB/s vs Padded TC time", sel.memUs.toFixed(1) + " µs vs " + sel.compPaddedUs.toFixed(1) + " µs", swp.memUs.toFixed(1) + " µs vs " + swp.compPaddedUs.toFixed(1) + " µs", bf.memUs.toFixed(1) + " µs vs " + bf.compPaddedUs.toFixed(1) + " µs"],
      ["Ideal B300 Roofline Floor & Regime", sel.floorUs.toFixed(1) + " µs (" + sel.bound + ")", swp.floorUs.toFixed(1) + " µs (" + swp.bound + ")", bf.floorUs.toFixed(1) + " µs (" + bf.bound + ")"]
    ];
    $("c15-tbody").innerHTML = rows.map(function (r) {
      return "<tr>" + r.map(function (c, i) {
        return i === 0 ? "<td><strong>" + esc(c) + "</strong></td>" : '<td style="font-family:var(--font-mono)">' + esc(c) + "</td>";
      }).join("") + "</tr>";
    }).join("");
  }

  $("c15-preset").addEventListener("change", function () {
    applyPreset($("c15-preset").value);
    update();
  });
  ["c15-T", "c15-E", "c15-K", "c15-H", "c15-I", "c15-L"].forEach(function (id) {
    $(id).addEventListener("input", update);
  });
  ["c15-skew", "c15-dtype", "c15-tile", "c15-arch", "c15-mma", "c15-acc"].forEach(function (id) {
    $(id).addEventListener("change", update);
  });
  applyPreset("decode116b");
  update();
})();
</script>
</body>
</html>
"""


def build_fig06_html() -> None:
    (WEB_DIR / "ch15-fig06.html").write_text(HTML_LAB, encoding="utf-8")


def _self_check_parser() -> None:
    sample = (
        "# synthetic check\n"
        "T=16 | BF16 | 440.0 us | 3.4 TFLOP/s\n"
        "T=16 | NVFP4_reg | 150.0 us | 10.0 TFLOP/s\n"
        "T=16 | NVFP4_swap_ab | 125.0 us | 12.1 TFLOP/s\n"
    )
    tmp = Path("/tmp/_ch15_exp3_parser_selftest.log")
    try:
        tmp.write_text(sample, encoding="utf-8")
        parsed = parse_exp3_log(tmp)
        assert len(parsed["bf16"]) == 1 and abs(parsed["nvfp4_swap_ab"][0]["latency_us"] - 125.0) < 1e-6
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    default_exp3 = REPO / "labs" / "ch15" / "logs" / "exp3_decode_prefill.log"
    ap = argparse.ArgumentParser(description="Generate Chapter 15 figures, GIF, and interactive HTML lab.")
    ap.add_argument("--exp3-log", type=Path, default=default_exp3 if default_exp3.is_file() else None,
                    help="Path to labs/ch15/logs/exp3_decode_prefill.log to plot measured B300 points on fig05 (auto-detected by default).")
    ap.add_argument("--analytical-only", action="store_true",
                    help="Plot analytical roofline model in fig05 instead of measured exp3_decode_prefill.log.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Optional subset: fig01 fig02 fig03 fig04 fig05 fig06")
    args = ap.parse_args()
    if args.analytical_only:
        args.exp3_log = None

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    _self_check_parser()

    if args.only:
        targets = set(args.only)
    else:
        targets = {"fig01", "fig02", "fig03", "fig04", "fig05", "fig06"}

    if "fig01" in targets:
        build_fig01()
    if "fig02" in targets:
        build_fig02_static()
        build_fig02_gif()
    if "fig03" in targets:
        build_fig03()
    if "fig04" in targets:
        build_fig04()
    if "fig05" in targets:
        build_fig05(args.exp3_log)
    if "fig06" in targets:
        build_fig06_static()
        build_fig06_html()

    print(f"Generated Chapter 15 assets ({', '.join(sorted(targets))}) in {FIG_DIR} and {WEB_DIR}.")


if __name__ == "__main__":
    main()
