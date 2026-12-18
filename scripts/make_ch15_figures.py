#!/usr/bin/env python3
"""Generate the Chapter 15 diagrams and animated token packing example.

Outputs (white-paper monochrome aesthetic, IEC KiB/MiB/GiB, SI GB/s & TFLOP/s):
  figures/ch15-fig01.{pdf,png}  End-to-end 1-GPU MoE dataflow + dual-stream shared expert
  figures/ch15-fig02.{pdf,png}  Skewed token permutation: tile_M=128 vs Swap-AB MMA_N=16
  web/ch15-fig02.gif            Animated monochrome GIF (<= 400 KB) of token tile packing
  figures/ch15-fig03.{pdf,png}  Dual-level NVFP4 + 512 B (128x4) scale atom -> TMEM map
  figures/ch15-fig04.{pdf,png}  SM103 K=96 circular SMEM descriptor wrap across TileK=768
  figures/ch15-fig06.{pdf,png}  Static default-state snapshot of interactive MoE explorer
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.9,
})

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "figures"
WEB_DIR = REPO / "web"
DPI = 300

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
        import cairosvg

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
    c.text(1154, 90 + dy, "NVFP4: 0.5 B E2M1 + 0.0625 B UE4M3 = 0.5625 B/elem (28% of BF16)",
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
            "Zero padded SFA",
            "Weights applied later",
        ], "H_q [M_alloc, I]", "0.5625 B/elem"),
        ("6. FC2 + Unpermute", [
            "W2 [E, H, I] NVFP4",
            "Apply linear FC2",
            "Weight each result",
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
    c.text(190, 343 + dy, "aux_stream — Shared experts can start as soon as the input is ready",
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
         "Saves 155.25 GiB, leaving 207.85 GiB for other uses"),
        ("Checks before FC2",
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
    family = "DejaVuSansMono" if mono else "DejaVuSans"
    name = family + ("-Bold.ttf" if bold else ".ttf")
    return ImageFont.truetype(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name, size)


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


def build_fig06_static() -> None:
    # Illustrative roofs shared with the default settings of web/ch15-fig06.html.
    bw_tbs = 6.4
    nvfp4_tflops, bf16_tflops = 6400, 1800
    fig = plt.figure(figsize=(12.2, 5.35), facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.05, 1.0],
                          left=0.068, right=0.98, top=0.80, bottom=0.11, wspace=0.22, hspace=0.42)

    fig.text(0.068, 0.935, "Interactive MoE Routing, Tile-Padding, TMEM Budget & B300 Roofline Explorer",
             fontsize=13.5, fontweight="bold", fontfamily="DejaVu Serif", color="#111111")
    fig.text(0.068, 0.892,
             "Default preset: 116B MoE (E=128, K=8, H=4096, I=1536, L=48) — NVFP4 60.75 GiB vs BF16 216.00 GiB (3.56× smaller on 268.6 GiB B300)",
             fontsize=9.5, color="#4b5563")
    fig.text(0.068, 0.854,
             "Decode with 80 active experts at 6.4 TB/s. Prefill uses all 128 experts. The markers include activation traffic.",
             fontsize=9.2, fontfamily="DejaVu Sans Mono", color="#1e3a5f")

    # Left tall panel: 116B MoE Decode vs Prefill Roofline
    ax_r = fig.add_subplot(gs[:, 0])
    ai_x = np.logspace(-0.5, 3.6, 400)
    bw = ai_x * bw_tbs
    ax_r.loglog(ai_x, np.minimum(bw, nvfp4_tflops), "-", color="#111111", lw=1.9,
                label=f"NVFP4 model ({nvfp4_tflops:,} TFLOP/s)")
    ax_r.loglog(ai_x, np.minimum(bw, bf16_tflops), "--", color="#4b5563", lw=1.5,
                label=f"BF16 model ({bf16_tflops:,} TFLOP/s)")

    presets = [
        (16, "BF16", "o", "#ffffff", "#4b5563", (2.6, 2.2)),
        (16, "NVFP4", "D", "#1e3a8a", "#111111", (8.2, 16.5)),
        (8192, "BF16", "o", "#ffffff", "#4b5563", (230.0, 420.0)),
        (8192, "NVFP4", "D", "#0f766e", "#111111", (145.0, 11200.0)),
    ]
    for tokens, dtype, mk, mfc, mec, txt_xy in presets:
        h, i, routes = 4096, 1536, tokens * 8
        active = 80 if tokens == 16 else 128
        bpe, peak = (2, bf16_tflops) if dtype == "BF16" else (0.5625, nvfp4_tflops)
        weights = active * 3 * h * i * bpe
        activations = routes * ((h + i) * bpe + (2 * i + h) * 2)
        x_ai = 6 * routes * h * i / (weights + activations)
        y_tf = min(x_ai * bw_tbs, peak)
        lbl = f"{dtype}  T={tokens}\n{x_ai:,.2f} FLOP/B"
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

    ax_t.set_yticks([1, 0])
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

def main() -> None:
    builders = {
        "fig01": (build_fig01,),
        "fig02": (build_fig02_static, build_fig02_gif,),
        "fig03": (build_fig03,),
        "fig04": (build_fig04,),
        "fig06": (build_fig06_static,),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=builders, default=builders)
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        for build in builders[name]:
            build()


if __name__ == "__main__":
    main()
