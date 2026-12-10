#!/usr/bin/env python3
"""Generate Chapter 17 static figures (ch17-fig01..06.{png,pdf}) and animated GIF (web/ch17-fig02.gif).

All numbers are verified against kept B300 logs in `labs/ch17/logs/`:
  - exp1_three_stacks.log  (ptxas 13.4.92, tileiras 13.4.92, CuTe DSL REG=39 / 1,190.5 TFLOP/s vs Triton REG=170 / 1,133.8 TFLOP/s)
  - exp2_convert_layout_tiers.log (Tiers 0..3: 234.22, 234.33, 423.66, 1021.07 us)
  - exp5_spills_scoreboards.log   (.maxnreg {255,128,80,64,48,32,24} latency/occupancy/spills + 128-bit SM103 SASS word1[63:41])
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG_DIR = os.path.join(ROOT, "figures")
WEB_DIR = os.path.join(ROOT, "web")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(WEB_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#111827",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "pdf.fonttype": 42,
})

INK = "#111827"
SLATE = "#475569"
MID = "#94a3b8"
LIGHT = "#e2e8f0"
PALE = "#f8fafc"
BLUE = "#1e40af"
BLUE_PALE = "#dbeafe"
GREEN = "#15803d"
GREEN_PALE = "#dcfce7"
AMBER = "#b45309"
AMBER_PALE = "#fef3c7"
ROSE = "#be123c"
ROSE_PALE = "#fee2e2"


def save_dual(fig: plt.Figure, stem: str) -> None:
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png_path} and {pdf_path}")


# ---------------------------------------------------------------------------
# Figure 1: Three B300 (SM103) GPU Compiler Stacks (CuTe DSL, Triton, cuTile)
# ---------------------------------------------------------------------------
def make_fig01() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    ax.text(50, 57.6, "Three B300 (SM103) GPU Compiler Stacks: Python AST to 128-Bit SASS",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)

    cols = [
        ("CuTe DSL 4.9.0\n(Layout Preservation · Primary)", GREEN, GREEN_PALE, [
            "Python AST / PyIR (@cute.kernel)",
            "lir -> cute / cute_nvgpu MLIR",
            "cute-fold-static\n(Shape:Stride, make_swizzle)",
            "convert-cute-to-pre-llvm\n-> NVVM / LLVM IR",
            "PTX 9.5 (sm_103a)\n-> ptxas 13.4.92",
        ]),
        ("Triton 3.7.1\n(Layout Inference)", BLUE, BLUE_PALE, [
            "Python AST (@triton.jit)",
            "TTIR (layout-free,\ntt.divisibility)",
            "TTGIR (GF(2) layouts,\ntcgen05, TMEM)",
            "LLVM IR (addrspace 1/3/6,\ninline PTX)",
            "PTX 9.5 (sm_103a)\n-> ptxas 13.4.92",
        ]),
        ("cuTile 1.7.0\n(Closed Tile Assembly)", AMBER, AMBER_PALE, [
            "Python AST (@ct.kernel,\noccupancy=N)",
            "HIR + add_divby_pass",
            "CuTile IR\n(token_order_pass, tko)",
            ".tileirbc bytecode (no PTX stage)",
            "tileiras 13.4.92\n--gpu-name sm_103",
        ]),
    ]

    xs = [2.5, 35.0, 67.5]
    bw, bh = 30.0, 6.2
    ys = [43.0, 34.6, 26.2, 17.8, 9.4]

    for (hdr, stroke, tint_fc, stages), x0 in zip(cols, xs):
        ax.text(x0 + bw / 2, 52.4, hdr, ha="center", va="center", fontsize=9.2, fontweight="bold", color=stroke)
        for s_idx, (st_txt, y0) in enumerate(zip(stages, ys)):
            fc = tint_fc if s_idx == 2 else PALE
            ec = stroke if s_idx == 2 else SLATE
            ax.add_patch(FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.35", facecolor=fc, edgecolor=ec, lw=1.0))
            ax.text(x0 + bw / 2, y0 + bh / 2, st_txt, ha="center", va="center", fontsize=7.6, linespacing=1.18,
                    fontweight="bold" if s_idx == 2 else "normal", color=INK)
            if s_idx < len(ys) - 1:
                ax.annotate("", xy=(x0 + bw / 2, ys[s_idx + 1] + bh + 0.35),
                            xytext=(x0 + bw / 2, y0 - 0.35),
                            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9))
        ax.annotate("", xy=(x0 + bw / 2, 6.9), xytext=(x0 + bw / 2, ys[-1] - 0.35),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=9))

    # Shared SM103 SASS target bar (white-paper navy tint, crisp dark ink)
    ax.add_patch(FancyBboxPatch((2.5, 0.8), 95.0, 5.6, boxstyle="round,pad=0.35",
                                facecolor=BLUE_PALE, edgecolor=BLUE, lw=1.3))
    ax.text(50, 4.4, "NVIDIA B300 (SM103) 128-Bit SASS CUBIN", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=BLUE)
    ax.text(50, 2.1, "R0..R254  |  UR0..UR62  |  UTCHMMA  |  LDTM  |  UTMALDG / UTMASTG  |  SB0..SB5 Scoreboards",
            ha="center", va="center", fontsize=8.1, family="monospace", color=INK)
    save_dual(fig, "ch17-fig01")


# ---------------------------------------------------------------------------
# Figure 2: GF(2) Change-of-Basis C = L_dst^-1 L_src & 4-Tier Cost (GIF + 4-Tier Static)
# ---------------------------------------------------------------------------
TIER_MATS = [
    ("Tier 0: Identity (C = I₆)", np.eye(6, dtype=int), 234.2, "0 insts\n0 B SMEM", GREEN, GREEN_PALE),
    ("Tier 1: Reg Rename", np.array([
        [0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ]), 234.3, "0 insts\n0 B SMEM", BLUE, BLUE_PALE),
    ("Tier 2: SHFL.BFLY", np.array([
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ]), 423.7, "64 SHFL\n0 B SMEM", AMBER, AMBER_PALE),
    ("Tier 3: SMEM + BAR", np.array([
        [1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
    ]), 1021.1, "16 STS/LDSM\n16 KiB SMEM", ROSE, ROSE_PALE),
]
BASIS_LBLS = ["r0", "r1", "l0", "l1", "w0", "w1"]


def _draw_gf2_matrix(ax: plt.Axes, mat: np.ndarray, title: str, accent: str, pale: str, compact: bool = False) -> None:
    ax.set_xlim(-0.8, 6.2)
    ax.set_ylim(-0.6, 7.35)
    ax.axis("off")
    fs_t = 8.3 if compact else 9.5
    fs_c = 8.0 if compact else 10.0
    fs_l = 7.2 if compact else 8.5
    ax.text(3.0, 6.95, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=accent)
    for j, lb in enumerate(BASIS_LBLS):
        ax.text(j + 0.5, 6.24, lb, ha="center", va="center", fontsize=fs_l, family="monospace", color=SLATE)
    for i in range(6):
        y = 5 - i
        ax.text(-0.18, y + 0.5, BASIS_LBLS[i], ha="right", va="center", fontsize=fs_l, family="monospace", color=SLATE)
        for j in range(6):
            v = int(mat[i, j])
            off_warp = v == 1 and ((i < 4 and j >= 4) or (i >= 4 and j < 4))
            off_lane = v == 1 and ((i < 2 and 2 <= j < 4) or (2 <= i < 4 and j < 2))
            if v == 1:
                fc = ROSE_PALE if off_warp else (AMBER_PALE if off_lane else pale)
                ec = ROSE if off_warp else (AMBER if off_lane else accent)
                tc = ec
            else:
                fc, ec, tc = "#ffffff", LIGHT, MID
            ax.add_patch(Rectangle((j, y), 1.0, 1.0, facecolor=fc, edgecolor=ec, lw=0.9))
            ax.text(j + 0.5, y + 0.5, str(v), ha="center", va="center", fontsize=fs_c,
                    fontweight="bold" if v else "normal", family="monospace", color=tc)
    # 2x2 block dividers (reg | lane | warp)
    for k in (0, 2, 4, 6):
        lw = 1.4 if k in (2, 4) else 1.2
        ax.plot([0, 6], [k, k], color=INK, lw=lw)
        ax.plot([k, k], [0, 6], color=INK, lw=lw)


def _draw_gf2_gif_frame(active_tier: int) -> Image.Image:
    fig = plt.figure(figsize=(9.2, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.26)
    ax_m = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    t_title, mat, _, _, accent, pale = TIER_MATS[active_tier]
    _draw_gf2_matrix(ax_m, mat, t_title, accent, pale, compact=False)
    ax_m.text(3.0, -0.35, "Blocks: reg [r0,r1] | lane [l0,l1] | warp [w0,w1]",
              ha="center", va="center", fontsize=7.8, color=SLATE)

    xs = np.arange(4)
    lats = [t[2] for t in TIER_MATS]
    fcs = [t[5] if i == active_tier else PALE for i, t in enumerate(TIER_MATS)]
    ecs = [t[4] if i == active_tier else SLATE for i, t in enumerate(TIER_MATS)]
    lws = [1.8 if i == active_tier else 0.9 for i in range(4)]
    for i in range(4):
        ax_b.bar(i, lats[i], width=0.58, facecolor=fcs[i], edgecolor=ecs[i], lw=lws[i])
        ax_b.text(i, lats[i] + 28, f"{lats[i]:.1f} µs\n{TIER_MATS[i][3]}", ha="center", va="bottom",
                  fontsize=7.8, fontweight="bold" if i == active_tier else "normal",
                  color=ecs[i] if i == active_tier else INK)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(["Tier 0\nIdentity", "Tier 1\nReg Rename", "Tier 2\nSHFL.BFLY", "Tier 3\nSMEM+BAR"], fontsize=8.4)
    ax_b.set_ylim(0, 1240)
    ax_b.set_ylabel("Measured B300 Latency (µs)")
    ax_b.set_title("Measured B300 Latency (128×256 BF16, 64 iters, Exp 2)", fontsize=9.6)
    ax_b.grid(True, axis="y", ls=":", color=LIGHT)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    fig.suptitle("GF(2) Layout Conversion C = L_dst⁻¹ L_src (mod 2) & B300 4-Tier Cost", fontsize=10.8, fontweight="bold", y=0.99)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    img = Image.fromarray(buf).convert("RGB")
    plt.close(fig)
    return img


def make_fig02() -> None:
    frames = [_draw_gf2_gif_frame(i) for i in range(4)]
    gif_path = os.path.join(WEB_DIR, "ch17-fig02.gif")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=1600, loop=0, optimize=True)
    print(f"wrote {gif_path}")

    # Static figure: 2x2 grid of ALL FOUR 6x6 GF(2) matrices (Tiers 0..3) on the left + B300 bar chart on the right
    fig = plt.figure(figsize=(10.5, 5.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.04], wspace=0.22)
    left_gs = outer[0].subgridspec(2, 2, wspace=0.18, hspace=0.28)
    for idx, (t_title, mat, _, _, accent, pale) in enumerate(TIER_MATS):
        ax_sub = fig.add_subplot(left_gs[idx // 2, idx % 2])
        _draw_gf2_matrix(ax_sub, mat, t_title, accent, pale, compact=True)

    ax_b = fig.add_subplot(outer[1])
    lats = [t[2] for t in TIER_MATS]
    for i, (_, _, lat, note, accent, pale) in enumerate(TIER_MATS):
        ax_b.bar(i, lat, width=0.58, facecolor=pale, edgecolor=accent, lw=1.3)
        ax_b.text(i, lat + 26, f"{lat:.1f} µs\n{note}", ha="center", va="bottom",
                  fontsize=7.8, fontweight="bold", color=INK)
    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels(["Tier 0\nIdentity", "Tier 1\nReg Rename", "Tier 2\nSHFL.BFLY", "Tier 3\nSMEM+BAR"], fontsize=8.4)
    ax_b.set_ylim(0, 1250)
    ax_b.set_ylabel("Measured B300 Latency (µs)")
    ax_b.set_title("Measured B300 Latency (128×256 BF16, 64 iters, Exp 2)", fontsize=9.5)
    ax_b.grid(True, axis="y", ls=":", color=LIGHT)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    fig.suptitle("GF(2) Change-of-Basis Matrices C = L_dst⁻¹ L_src (Tiers 0–3) & Measured B300 Cost",
                 fontsize=10.8, fontweight="bold", y=0.99)
    save_dual(fig, "ch17-fig02")


# ---------------------------------------------------------------------------
# Figure 3: Live-Register Profiles (Exp 1): CuTe DSL REG=39 vs Triton REG=170
# ---------------------------------------------------------------------------
def make_fig03() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True)
    plt.subplots_adjust(wspace=0.20)

    x_cute = np.array([0, 15, 45, 75, 92, 100])
    y_cute = np.array([18, 34, 35, 36, 37, 12])
    ax1.fill_between(x_cute, 0, y_cute, facecolor=GREEN_PALE, edgecolor=GREEN, lw=1.3)
    ax1.axhline(39, color=GREEN, ls="--", lw=1.3)
    ax1.text(50, 52, "ptxas REG = 39 (peak live = 37)\nChunked LDTM.x32 × 4 + UTMASTG",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=GREEN, lw=0.8))
    ax1.set_title("CuTe DSL 1-CTA GEMM\n(1,190.5 TFLOP/s · REG = 39)", fontsize=9.2, pad=8, color=INK)
    ax1.set_xlabel("Normalized Kernel PC (0% → 100%)")
    ax1.set_ylabel("Live Physical Registers per Thread")

    x_tri = np.array([0, 16, 48, 63, 69, 73, 93, 100])
    y_tri = np.array([20, 48, 62, 68, 15, 141, 138, 18])
    ax2.fill_between(x_tri, 0, y_tri, facecolor=ROSE_PALE, edgecolor=ROSE, lw=1.3)
    ax2.axhline(170, color=ROSE, ls="--", lw=1.3)
    # Placed cleanly ABOVE y = 170 so the dashed threshold line never crosses the text!
    ax2.text(50, 176, "ptxas REG = 170 (peak live = 141)\nMonolithic LDTM.x128 + Tier-3 convert_layout",
             ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=ROSE,
             bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=ROSE, lw=0.8))
    ax2.set_title("Triton Pointer-Epilogue GEMM\n(1,133.8 TFLOP/s · REG = 170)", fontsize=9.2, pad=8, color=INK)
    ax2.set_xlabel("Normalized Kernel PC (0% → 100%)")

    for ax in (ax1, ax2):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 206)
        ax.set_yticks([0, 40, 80, 120, 160, 200])
        ax.grid(True, axis="y", ls=":", color=LIGHT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Live-Register Profiles (Exp 1): Chunked LDTM.x32 + TMA vs Monolithic LDTM.x128",
                 fontsize=10.6, fontweight="bold", y=1.05)
    save_dual(fig, "ch17-fig03")


# ---------------------------------------------------------------------------
# Figure 4: 128-Bit SM103 SASS Control Word (word1[63:41]) & Scoreboard Trace
# ---------------------------------------------------------------------------
def make_fig04() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    ax.text(50, 49.5, "128-Bit SM103 SASS Control Word (word1[63:41]) & Measured Scoreboard Trace",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)

    fields = [
        (2.0,  7.0,  "63:62\nRsv", PALE, SLATE),
        (9.0,  14.0, "61:58\nreuse[3:0]\n(src0..3)", BLUE_PALE, BLUE),
        (23.0, 17.5, "57:52\nwatdb[5:0]\n(wait SB0..5)", AMBER_PALE, AMBER),
        (40.5, 12.0, "51:49\nreadb[2:0]\n(rd SB)", GREEN_PALE, GREEN),
        (52.5, 12.0, "48:46\nwrtdb[2:0]\n(wr SB)", GREEN_PALE, GREEN),
        (64.5, 8.0,  "45\n!yield", PALE, SLATE),
        (72.5, 12.5, "44:41\nstall[3:0]\n(0..15 cyc)", PALE, INK),
        (85.0, 13.0, "40:0\nOpcode /\nModifiers", "#ffffff", SLATE),
    ]
    for x, w, lbl, fc, ec in fields:
        ax.add_patch(Rectangle((x, 35.5), w, 10.5, facecolor=fc, edgecolor=INK, lw=1.1))
        ax.text(x + w / 2, 40.75, lbl, ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)

    ax.text(50, 31.6, "Measured Producer → Consumer Scoreboard Trace (Exp 5: gemm_mr255.cubin)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=INK)

    trace = [
        ("0x0010", "S2R R0, SR_TID.X",                        "0x000e6e0000002100", "stall=7  !yield=1 wrt=SB1 wait=-"),
        ("0x0050", "ISETP.GE.U32.AND P1, PT, R0, 0x20, PT",   "0x002fda0003f26070", "stall=13 !yield=0 wrt=-   wait=SB1 (stalls on 0x0010)"),
        ("0x0210", "S2R R11, SR_CTAID.X",                     "0x000ea20000002500", "stall=1  !yield=1 wrt=SB2 wait=-"),
        ("0x0bf0", "LDGSTS.E.BYPASS.128 [R9+0x18000], ...",   "0x004fe20009981812", "stall=1  !yield=1 wrt=-   wait=SB2 (stalls on 0x0210)"),
        ("0x1150", "UTCHMMA gdesc[UR6], gdesc[UR4], tmem[UR9]","0x0203e2000f800009", "stall=1  !yield=1 rd=SB1  wait=SB5"),
    ]
    for idx, (pc, inst, w1, dec) in enumerate(trace):
        y = 24.2 - idx * 5.6
        fc = AMBER_PALE if "stalls on" in dec else PALE
        ec = AMBER if "stalls on" in dec else MID
        ax.add_patch(Rectangle((2.0, y), 96.0, 4.6, facecolor=fc, edgecolor=ec, lw=0.8))
        ax.text(2.8,  y + 2.3, pc,   va="center", fontsize=7.4, fontweight="bold", family="monospace", color=INK)
        ax.text(8.6,  y + 2.3, inst, va="center", fontsize=7.2, family="monospace", color=INK)
        ax.text(41.2, y + 2.3, w1,   va="center", fontsize=7.2, family="monospace", color=BLUE)
        ax.text(58.0, y + 2.3, dec,  va="center", fontsize=7.2, family="monospace", color=INK)

    save_dual(fig, "ch17-fig04")


# ---------------------------------------------------------------------------
# Figure 5: Measured B300 .maxnreg Sweep with Honest Dual Y-Axis (us + Occ %)
# ---------------------------------------------------------------------------
def make_fig05() -> None:
    caps = ["255", "128", "80", "64", "48", "32", "24"]
    lat_us = [22.83, 22.80, 22.84, 26.86, 31.54, 55.52, 73.63]
    occ_pct = [37.5, 37.5, 37.5, 50.0, 62.5, 100.0, 100.0]
    stack_b = [0, 0, 0, 24, 120, 304, 416]
    spill_insts = [0, 0, 0, 5 + 5, 30 + 31, 71 + 81, 93 + 113]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    plt.subplots_adjust(wspace=0.38)
    x = np.arange(len(caps))

    # Left panel: Dual Y-Axis (Latency in us on left, Theoretical Occupancy in % on right!)
    ax1_occ = ax1.twinx()
    l1 = ax1.plot(x, lat_us, "o-", color=INK, lw=2.2, ms=5.5, label="Median Latency (µs)")
    l2 = ax1_occ.plot(x, occ_pct, "s--", color=BLUE, lw=1.8, ms=5.0, markerfacecolor="#ffffff",
                      markeredgewidth=1.5, label="Theoretical Occupancy (%)")
    for xi, (lv, ov) in enumerate(zip(lat_us, occ_pct)):
        if xi == 6:
            ax1.text(xi + 0.08, lv - 6.0, f"{lv:.1f} µs", ha="center", va="top",
                     fontsize=7.4, fontweight="bold", color=INK)
        elif xi == 5:
            ax1.text(xi + 0.22, lv - 2.5, f"{lv:.1f} µs", ha="left", va="top",
                     fontsize=7.4, fontweight="bold", color=INK)
        else:
            ax1.text(xi, lv - 4.4, f"{lv:.1f} µs", ha="center", va="top",
                     fontsize=7.4, fontweight="bold", color=INK)
        if xi in (0, 3, 4, 5):
            ax1_occ.text(xi, ov + 3.5, f"{ov:.1f}%", ha="center", va="bottom",
                         fontsize=7.4, fontweight="bold", color=BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(caps)
    ax1.set_xlim(-0.55, 6.68)
    ax1.set_ylim(0, 86)
    ax1_occ.set_ylim(0, 115)
    ax1.set_xlabel(".maxnreg Cap (registers / thread)")
    ax1.set_ylabel("Median Kernel Latency (µs)", color=INK)
    ax1_occ.set_ylabel("Theoretical Occupancy (%)", color=BLUE)
    ax1_occ.tick_params(axis="y", colors=BLUE)
    ax1_occ.spines["right"].set_color(BLUE)
    ax1.spines["top"].set_visible(False)
    ax1_occ.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", ls=":", color=LIGHT)
    ax1.set_title("Latency (µs) vs Theoretical Occupancy (%)", fontsize=9.6)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.6, frameon=True, edgecolor=MID)

    # Right panel: Local-Memory Spill Cliff (Dual Y-Axis: Stack Frame B/thread on left, STL+LDL insts on right)
    w = 0.36
    ax2_inst = ax2.twinx()
    b1 = ax2.bar(x - w / 2, stack_b, width=w, facecolor=ROSE_PALE, edgecolor=ROSE, lw=1.1, label="Stack Frame (B/thread)")
    b2 = ax2_inst.bar(x + w / 2, spill_insts, width=w, facecolor=PALE, edgecolor=SLATE, lw=1.1, label="STL + LDL Instructions")
    for xi, (sb, si) in enumerate(zip(stack_b, spill_insts)):
        if sb > 0:
            ax2.text(xi - w / 2, sb + 7, f"{sb}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ROSE)
            ax2_inst.text(xi + w / 2, si + 4, f"{si}", ha="center", va="bottom", fontsize=7.5, color=SLATE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(caps)
    ax2.set_xlim(-0.55, 6.55)
    ax2.set_ylim(0, 465)
    ax2_inst.set_ylim(0, 255)
    ax2.set_xlabel(".maxnreg Cap (registers / thread)")
    ax2.set_ylabel("Stack Frame (B / thread)", color=ROSE)
    ax2.tick_params(axis="y", colors=ROSE)
    ax2.spines["left"].set_color(ROSE)
    ax2_inst.set_ylabel("Spill Instructions (STL + LDL)", color=SLATE)
    ax2_inst.tick_params(axis="y", colors=SLATE)
    ax2_inst.spines["right"].set_color(SLATE)
    ax2.set_title("Local-Memory Spill Cliff (.local Stack & STL+LDL)", fontsize=9.6)
    ax2.grid(True, axis="y", ls=":", color=LIGHT)
    ax2.legend([b1, b2], [b1.get_label(), b2.get_label()], loc="upper left", fontsize=7.6, frameon=True, edgecolor=MID)
    ax2.spines["top"].set_visible(False)
    ax2_inst.spines["top"].set_visible(False)

    fig.suptitle("Measured B300 .maxnreg Sweep (4096×4096 BF16 Fused Add + RMSNorm, Exp 5)",
                 fontsize=10.6, fontweight="bold", y=1.02)
    save_dual(fig, "ch17-fig05")


# ---------------------------------------------------------------------------
# Figure 6: Static Default-State Keyframe for Interactive IR & Scoreboard Lab
# ---------------------------------------------------------------------------
def make_fig06() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((1.5, 1.2), 97.0, 59.5, boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor=MID, lw=1.1))
    ax.text(50.0, 57.9, "Python → MLIR → LLVM → PTX → SM103 SASS & Scoreboard Explorer (Default: CuTe Python @cute.kernel)",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK)

    col_titles = [
        (3.0,  30.0, "1. CuTe Python (@cute.kernel)", GREEN, GREEN_PALE),
        (34.5, 31.0, "2. CuTe MLIR (lir / cute / NVVM)", BLUE, BLUE_PALE),
        (67.0, 30.0, "3. PTX 9.5 & SM103 SASS", AMBER, AMBER_PALE),
    ]
    rows = [
        ("tid, _, _ = arch.thread_idx()", "nvvm.read.ptx.sreg.tid.x : i32",       "0x0010 S2R R0, SR_TID.X [wrt=SB1]"),
        ("cute.copy(tc_128b, tXgX, rX)",  "!cute.memref<bf16, gmem, align 16>",   "ld.global.v4 -> LDG.E.128 R4, [R2]"),
        ("hq = BF16(F32(rX) + F32(rR))",  "arith.addf + arith.truncf (0 spills)", "FADD / HADD2.BF16_V2"),
        ("warp_reduction_sum(local_sq)",  "nvvm.shfl.sync.bfly + sWarp + bar0",   "SHFL.BFLY + STS + BAR.SYNC + LDS"),
        ("rstd = math.rsqrt(ms + eps)",   "llvm.nvvm.rsqrt.approx.f(float)",      "MUFU.RSQ R18, R17 [wrt=SB2]"),
        ("cute.copy(tc_128b, rY, tYgY)",  "store <4 x i32> addrspace(1) align 16","st.global.v4 -> STG.E.128 [R6], R20"),
    ]

    for x0, w, hdr, stroke, pale in col_titles:
        ax.add_patch(Rectangle((x0, 21.5), w, 33.8, facecolor="#ffffff", edgecolor=SLATE, lw=0.9))
        ax.add_patch(Rectangle((x0, 51.3), w, 4.0, facecolor=pale, edgecolor=SLATE, lw=0.9))
        ax.text(x0 + 1.2, 53.3, hdr, va="center", fontsize=8.2, fontweight="bold", color=stroke)

    for r_idx, r_tuple in enumerate(rows):
        y = 46.2 - r_idx * 4.8
        hi = (r_idx == 1)
        for c_idx, (x0, w, _, stroke, pale) in enumerate(col_titles):
            if hi:
                ax.add_patch(Rectangle((x0 + 0.3, y), w - 0.6, 4.4, facecolor=pale, edgecolor=stroke, lw=1.0))
            ax.text(x0 + 0.9, y + 2.2, r_tuple[c_idx], va="center", fontsize=7.0,
                    fontweight="bold" if hi else "normal", family="monospace", color=INK)

    # Bottom Left: 128-bit SM103 word1 Scoreboard Decoder
    ax.add_patch(FancyBboxPatch((3.0, 3.0), 46.2, 16.2, boxstyle="round,pad=0.35", facecolor=PALE, edgecolor=SLATE, lw=0.9))
    ax.text(4.2, 16.8, "SM103 Control Word: word1 = 0x002fda0003f26070", fontsize=7.8, fontweight="bold", color=INK)
    ax.text(4.2, 13.0, "stall[44:41] = 13 cyc  |  !yield[45] = 0 (YIELD)", fontsize=7.2, family="monospace", color=INK)
    ax.text(4.2, 9.4,  "wrtdb[48:46] = none(7) |  readb[51:49] = none(7)", fontsize=7.2, family="monospace", color=SLATE)
    ax.text(4.2, 5.8,  "watdb[57:52] = 0x02 (SB1) | reuse[61:58] = 0x0", fontsize=7.2, family="monospace", color=AMBER)

    # Bottom Right: B300 Occupancy & Register Readout (CuTe Python REG=64 -> 50.0%, 22.86 us, 5,871.5 GB/s)
    ax.add_patch(FancyBboxPatch((50.8, 3.0), 46.2, 16.2, boxstyle="round,pad=0.35", facecolor=GREEN_PALE, edgecolor=GREEN, lw=0.9))
    ax.text(52.0, 16.8, "B300 Occupancy: CuTe DSL 128b RMSNorm (Exp 1)", fontsize=7.8, fontweight="bold", color=GREEN)
    ax.text(52.0, 13.0, "ptxas REG = 64/thread · 128 threads · SMEM = 16 B", fontsize=7.2, family="monospace", color=INK)
    ax.text(52.0, 9.4,  "Allocated: 8,192 regs/CTA -> 8 CTAs/SM (32 warps)", fontsize=7.2, family="monospace", color=INK)
    ax.text(52.0, 5.8,  "Occupancy = 50.0% | 22.86 µs | 5,871.5 GB/s (0 spill)", fontsize=7.2, fontweight="bold", family="monospace", color=GREEN)

    save_dual(fig, "ch17-fig06")


if __name__ == "__main__":
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
