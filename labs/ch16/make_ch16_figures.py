#!/usr/bin/env python3
"""Generate Chapter 16 static figures (PDF + PNG) and animated GIF (ch16-fig02.gif).

White-paper / black-ink monochrome aesthetic with restrained navy (#1e3a8a) accent.
Every plotted measurement in ch16-fig05 is parsed directly from `labs/ch16/logs/exp4_layer_megakernel.log`.
"""
from __future__ import annotations

import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG_DIR = os.path.join(ROOT, "figures")
WEB_DIR = os.path.join(ROOT, "web")
LOG_DIR = os.path.join(ROOT, "labs", "ch16", "logs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(WEB_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "pdf.fonttype": 42,
})

INK = "#111111"
SLATE = "#475569"
MID = "#94a3b8"
LIGHT = "#e2e8f0"
PALE = "#f8fafc"
NAVY = "#1e3a8a"
NAVY_PALE = "#dbeafe"


def save_dual(fig: plt.Figure, stem: str) -> None:
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png_path} and {pdf_path}")


def make_fig01() -> None:
    """Timeline comparison across 148 B300 SMs: Eager, CUDA Graph + PDL, Persistent Megakernel."""
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 5.2), sharex=True)
    plt.subplots_adjust(hspace=0.40)

    stages = ["RMS1", "QKV", "GQA", "O-Proj", "RMS2", "SwiGLU", "Down"]

    # Row 0: Eager launches
    ax = axes[0]
    ax.set_title("A. Eager PyTorch Launches (CPU dispatch gaps + bulk-synchronous straggler drains)", loc="left", fontsize=9.8)
    t = 0.0
    widths = [7.4, 12.0, 9.2, 10.2, 7.4, 13.2, 10.6]
    for st, w in zip(stages, widths):
        # launch gap
        ax.add_patch(Rectangle((t, 0.15), 4.6, 0.7, facecolor=LIGHT, edgecolor=MID, hatch="///", lw=0.7))
        t += 4.6
        # kernel body + straggler tail
        ax.add_patch(Rectangle((t, 0.15), w * 0.82, 0.7, facecolor=SLATE, edgecolor=INK, lw=0.8))
        ax.add_patch(Rectangle((t + w * 0.82, 0.15), w * 0.18, 0.7, facecolor=MID, edgecolor=INK, lw=0.7))
        ax.text(t + w * 0.41, 0.5, st, ha="center", va="center", color="#ffffff", fontsize=7.6, fontweight="bold")
        t += w
    ax.text(t + 1.5, 0.5, "SMEM wiped at\nevery boundary", va="center", fontsize=8, color=SLATE)

    # Row 1: CUDA Graph + PDL
    ax = axes[1]
    ax.set_title("B. CUDA Graph + Programmatic Dependent Launch (PDL hides weight prefetch; bulk sync remains)", loc="left", fontsize=9.8)
    t = 0.0
    for idx, (st, w) in enumerate(zip(stages, widths)):
        if idx > 0:
            ax.add_patch(Rectangle((t, 0.15), 1.4, 0.7, facecolor=LIGHT, edgecolor=MID, hatch="///", lw=0.6))
            t += 1.4
        ax.add_patch(Rectangle((t, 0.15), w * 0.85, 0.7, facecolor=NAVY, edgecolor=INK, lw=0.8))
        ax.add_patch(Rectangle((t + w * 0.85, 0.15), w * 0.15, 0.7, facecolor=NAVY_PALE, edgecolor=NAVY, lw=0.7))
        ax.text(t + w * 0.425, 0.5, st, ha="center", va="center", color="#ffffff", fontsize=7.6, fontweight="bold")
        t += w
    ax.text(t + 1.6, 0.5, "1.2–1.4 µs node gap\n+ straggler drain", va="center", fontsize=8.2, color=NAVY, fontweight="bold")

    # Row 2: Persistent Megakernel
    ax = axes[2]
    ax.set_title("C. Persistent 148-CTA Megakernel (1 launch, chunk-pipelined L2 release/acquire handoff)", loc="left", fontsize=9.8)
    # 4 overlapped chunk rows
    chunk_w = [5.2, 9.5, 7.5, 8.2, 5.2, 10.8, 8.8]
    for lane in range(4):
        y0 = 0.06 + lane * 0.19
        t = lane * 2.2
        for st, w in zip(stages, chunk_w):
            col = INK if lane % 2 == 0 else NAVY
            ax.add_patch(Rectangle((t, y0), w * 0.94, 0.155, facecolor=col, edgecolor="#ffffff", lw=0.5))
            if lane == 3:
                ax.text(t + w * 0.47, 0.87, st, ha="center", va="center", color=INK, fontsize=7.4, fontweight="bold")
            t += w * 0.96
    ax.text(67.5, 0.44, "Zero launch gaps;\nchunk k+1 starts as\nsoon as chunk k signals", va="center", fontsize=8.2, color=INK, fontweight="bold")

    for ax in axes:
        ax.set_xlim(0, 122)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel("Relative execution timeline across 148 B300 SMs (hatched = launch/node gap; light tail = straggler drain)")
    save_dual(fig, "ch16-fig01")


def _draw_clc_frame(step: int) -> Image.Image:
    """Render one frame of the Blackwell 2-CTA CLC work-stealing & preemption animation."""
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    titles = [
        "Step 1/4: Launch full logical grid — 2 active 2-CTA clusters run initial cute.arch.block_idx()",
        "Step 2/4: Both CTAs arm expect_tx(16); CTA 0 issues multicast try_cancel -> steals cluster C2",
        "Step 3/4: High-priority stream claims SM 2–3 — CLC returns is_canceled=0 so Cluster 1 exits cleanly",
        "Step 4/4: Cluster 0 steals final cluster C3; fence_view_async_shared guards clc_mbar reuse",
    ]
    ax.text(2, 55.0, "Blackwell 2-CTA Cluster Launch Control (CLC) Work-Stealing & Preemption (SM103)", fontsize=10.2, fontweight="bold", color=INK)
    ax.text(2, 51.3, titles[step], fontsize=8.6, color=NAVY, fontweight="bold")

    # Hardware Launch Queue box
    ax.add_patch(FancyBboxPatch((2, 35.5), 96, 12.5, boxstyle="round,pad=0.5", facecolor=PALE, edgecolor=INK, lw=1.0))
    ax.text(4, 45.4, "Hardware Grid Launch Queue (2-CTA Clusters C0 .. C5)", fontsize=8.5, fontweight="bold", color=INK)
    q_states = [
        ["C0 (run)",  "C1 (run)",     "C2 (pend)", "C3 (pend)", "C4 (pend)", "C5 (pend)"],
        ["C0 (done)", "C1 (run)",     "C2 STOLEN", "C3 (pend)", "C4 (pend)", "C5 (pend)"],
        ["C0 (done)", "HP PREEMPT",   "C2 (run)",  "C3 (pend)", "C4 (pend)", "C5 (pend)"],
        ["C0 (done)", "HP STREAM",    "C2 (done)", "C3 STOLEN", "C4..C5 -> 0", "QUEUE EMPTY"],
    ][step]
    for i, lbl in enumerate(q_states):
        x = 4 + i * 15.5
        fc = NAVY if "STOLEN" in lbl else (LIGHT if "done" in lbl or "EMPTY" in lbl else (NAVY_PALE if "HP" in lbl else "#ffffff"))
        tc = "#ffffff" if "STOLEN" in lbl else INK
        ax.add_patch(Rectangle((x, 37.3), 14.2, 6.0, facecolor=fc, edgecolor=INK, lw=0.8))
        ax.text(x + 7.1, 40.3, lbl, ha="center", va="center", fontsize=7.6, color=tc, fontweight="bold" if "STOLEN" in lbl else "normal")

    # Two 2-CTA Cluster Enclosures (Cluster Slot A: SM 0 + SM 1; Cluster Slot B: SM 2 + SM 3)
    ax.add_patch(FancyBboxPatch((2.2, 11.5), 46.6, 21.0, boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor=NAVY, lw=1.0, ls="--"))
    ax.text(25.5, 30.8, "2-CTA Cluster Slot 0 (SM 0 + SM 1)", ha="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.add_patch(FancyBboxPatch((51.2, 11.5), 46.6, 21.0, boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor=SLATE, lw=1.0, ls="--"))
    ax.text(74.5, 30.8, "2-CTA Cluster Slot 1 (SM 2 + SM 3)", ha="center", fontsize=8.0, fontweight="bold", color=SLATE)

    sm_states = [
        [("SM 0 · CTA 0", "Initial C0\nblock_idx()"), ("SM 1 · CTA 1", "Initial C0\npeer slice"),
         ("SM 2 · CTA 0", "Initial C1\nblock_idx()"), ("SM 3 · CTA 1", "Initial C1\npeer slice")],
        [("SM 0 · CTA 0", "expect_tx(16)\ntry_cancel -> C2"), ("SM 1 · CTA 1", "expect_tx(16)\n16 B mcast -> C2"),
         ("SM 2 · CTA 0", "Finishing C1"), ("SM 3 · CTA 1", "Finishing C1")],
        [("SM 0 · CTA 0", "Running C2"), ("SM 1 · CTA 1", "Running C2"),
         ("SM 2 (EXIT)", "is_canceled=0\nyields to HP"), ("SM 3 (EXIT)", "is_canceled=0\nyields to HP")],
        [("SM 0 · CTA 0", "Steals C3,\nthen sees 0"), ("SM 1 · CTA 1", "Runs C3,\nthen exits"),
         ("SM 2 (HP)", "High-Priority\nStream"), ("SM 3 (HP)", "High-Priority\nStream")],
    ][step]
    xs = [3.6, 26.2, 52.6, 75.2]
    for i, (hdr, body) in enumerate(sm_states):
        x = xs[i]
        is_hp = "HP" in hdr or "EXIT" in hdr
        fc = NAVY_PALE if is_hp else PALE
        ec = NAVY if is_hp else INK
        ax.add_patch(FancyBboxPatch((x, 12.8), 21.0, 15.6, boxstyle="round,pad=0.4", facecolor=fc, edgecolor=ec, lw=1.0))
        ax.text(x + 10.5, 25.8, hdr, ha="center", va="center", fontsize=8.2, fontweight="bold", color=ec)
        ax.text(x + 10.5, 18.2, body, ha="center", va="center", fontsize=7.7, color=INK)

    # Bottom SASS strip
    sass_note = [
        "Wave 0: bx, by, bz = cute.arch.block_idx() — zero scheduler latency on initial wave",
        "SASS: UGETNEXTWORKID.BROADCAST [UR4], [UR5] -> 16 B mcast complete_tx -> clc_response",
        "Preemption: is_canceled == 0 -> PTX UB Rule 1: skip get_first_ctaid & exit loop cleanly",
        "Reuse guard: cute.arch.fence_view_async_shared() (FENCE.VIEW.ASYNC.S) before next query",
    ][step]
    ax.add_patch(Rectangle((2, 1.8), 96, 7.2, facecolor=PALE, edgecolor=SLATE, lw=0.8))
    ax.text(4, 5.4, sass_note, va="center", fontsize=7.8, family="monospace", color=INK)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    img = Image.fromarray(buf).convert("RGB")
    plt.close(fig)
    return img


def make_fig02() -> None:
    frames = [_draw_clc_frame(s) for s in range(4)]
    gif_path = os.path.join(WEB_DIR, "ch16-fig02.gif")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=1700, loop=0, optimize=True)
    print(f"wrote {gif_path}")

    # Multi-panel static keyframe: stack Step 2/4 (multicast steal) + Step 3/4 (preemption exit)
    w, h = frames[1].size
    sep = 8
    stacked = Image.new("RGB", (w, 2 * h + sep), (203, 213, 225))
    stacked.paste(frames[1], (0, 0))
    stacked.paste(frames[2], (0, h + sep))
    png_path = os.path.join(FIG_DIR, "ch16-fig02.png")
    pdf_path = os.path.join(FIG_DIR, "ch16-fig02.pdf")
    stacked.save(png_path, optimize=True)
    stacked.save(pdf_path, "PDF", resolution=220.0)
    print(f"wrote {png_path} and {pdf_path}")


def make_fig03() -> None:
    """Orthogonal load balancing on 148 SMs: Whole-tile CLC vs Two-Phase Stream-K at T=160, K=128."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    sms = np.arange(148)

    # Whole-tile CLC: 12 SMs run 256 K-iters, 136 SMs run 128 K-iters
    clc_k = np.where(sms < 12, 256, 128)
    ax1.bar(sms, clc_k, width=1.0, color=np.where(sms < 12, NAVY, SLATE), edgecolor="none")
    ax1.axhline(256, color=INK, ls="--", lw=0.9)
    ax1.set_title("Whole-Tile CLC (T=160, K=128)\n2 waves · 136 idle SMs in Wave 2 · 54.05% SM util", fontsize=9.2)
    ax1.set_xlabel("B300 SM index (0 .. 147)")
    ax1.set_ylabel("Assigned K-iterations per SM")
    ax1.annotate("12 SMs run Wave 2\n(256 K-iters)", xy=(6, 256), xytext=(28, 232),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=8.2, color=NAVY, fontweight="bold")
    ax1.annotate("136 SMs sit idle\nin Wave 2 (128 K-iters)", xy=(80, 128), xytext=(52, 175),
                 arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0), fontsize=8.2, color=SLATE)

    # Two-phase Stream-K: 148 DP tiles (128 K-iters) + 1536 rem K-iters across 148 SMs (10 or 11 each)
    sk_rem = np.array([(1536 * (i + 1)) // 148 - (1536 * i) // 148 for i in range(148)])
    sk_k = 128 + sk_rem
    ax2.bar(sms, np.full(148, 128), width=1.0, color=SLATE, edgecolor="none", label="Phase 1: Data-Parallel (128 K-iters)")
    ax2.bar(sms, sk_rem, bottom=128, width=1.0, color=NAVY, edgecolor="none", label="Phase 2: Stream-K slice (10–11 K-iters)")
    ax2.axhline(139, color=INK, ls="--", lw=0.9)
    ax2.set_title("Two-Phase Stream-K (T=160, K=128)\n138–139 K-iters/SM · 99.55% SM util · 1.84× ceiling", fontsize=9.2)
    ax2.set_xlabel("B300 SM index (0 .. 147)")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor=MID)
    ax2.set_ylim(0, 285)
    for ax in (ax1, ax2):
        ax.set_xlim(-2, 150)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    save_dual(fig, "ch16-fig03")


def make_fig04() -> None:
    """Inside a 640-thread warp-specialized Transformer Megakernel CTA on B300."""
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    ax.text(2, 55.2, "Inside a 640-Thread Warp-Specialized Transformer Megakernel CTA on B300 (SM103)", fontsize=10.5, fontweight="bold", color=INK)

    # Outer SM box
    ax.add_patch(FancyBboxPatch((2, 16), 96, 36.5, boxstyle="round,pad=0.6", facecolor=PALE, edgecolor=INK, lw=1.2))
    ax.text(4, 50.2, "Single B300 SM (1 of 148 persistent CTAs) · 65,536 Regs/SM · 227 KiB Opt-In SMEM · 256 KiB TMEM", fontsize=8.4, fontweight="bold", color=SLATE)

    # Consumer warps
    ax.add_patch(FancyBboxPatch((4, 34), 44, 14, boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor=INK, lw=1.0))
    ax.text(26, 45.4, "16 Consumer Warps (512 threads)", ha="center", fontsize=8.8, fontweight="bold", color=INK)
    ax.text(26, 41.2, "setmaxregister_increase(104) [setmaxnreg.inc]\n512 × 104 = 53,248 regs (0 B spill)", ha="center", fontsize=7.9, color=NAVY)
    ax.text(26, 36.2, "RMSNorm · RoPE · GQA Softmax · SwiGLU · Epilogue", ha="center", fontsize=7.6, color=SLATE)

    # System warps
    ax.add_patch(FancyBboxPatch((51, 34), 45, 14, boxstyle="round,pad=0.4", facecolor=NAVY_PALE, edgecolor=NAVY, lw=1.0))
    ax.text(73.5, 45.4, "4 System Warps (128 threads)", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(73.5, 41.2, "setmaxregister_decrease(64) [setmaxnreg.dec]\n128 × 64 = 8,192 regs  (Total: 61,440 ≤ 65,536)", ha="center", fontsize=7.9, color=INK)
    ax.text(73.5, 36.2, "controller | loader (TMA) | storer (TMA) | launcher (MMA)", ha="center", fontsize=7.6, color=NAVY)

    # Paged SMEM
    ax.add_patch(FancyBboxPatch((4, 18.5), 58, 13, boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor=INK, lw=1.0))
    ax.text(6, 29.0, "227 KiB Opt-In SMEM (232,448 B): 13 × 16 KiB Pages + 19 KiB Static", fontsize=8.3, fontweight="bold", color=INK)
    for p in range(13):
        px = 5.4 + p * 3.6
        fc = NAVY if p < 4 else (SLATE if p < 8 else LIGHT)
        tc = "#ffffff" if p < 8 else INK
        ax.add_patch(Rectangle((px, 20.5), 3.2, 6.5, facecolor=fc, edgecolor=INK, lw=0.6))
        ax.text(px + 1.6, 23.75, f"P{p}", ha="center", va="center", fontsize=6.5, color=tc, fontweight="bold")
    ax.add_patch(Rectangle((52.6, 20.5), 8.2, 6.5, facecolor=PALE, edgecolor=INK, lw=0.8))
    ax.text(56.7, 23.75, "19 KiB\nstatic", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)

    # TMEM
    ax.add_patch(FancyBboxPatch((65, 18.5), 31, 13, boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor=NAVY, lw=1.0))
    ax.text(80.5, 28.5, "256 KiB TMEM / SM", ha="center", fontsize=8.6, fontweight="bold", color=NAVY)
    ax.text(80.5, 24.0, "512 cols × 128 lanes × 4 B\nFP32 tcgen05 accumulators", ha="center", fontsize=7.8, color=INK)
    ax.text(80.5, 20.0, "Zero accumulator RF pressure", ha="center", fontsize=7.5, color=SLATE)

    # L2 Cache Fabric
    ax.add_patch(FancyBboxPatch((2, 1.5), 96, 12.2, boxstyle="round,pad=0.6", facecolor="#ffffff", edgecolor=INK, lw=1.2))
    ax.text(4, 11.2, "B300 126 MiB Shared L2 Fabric (Cross-SM Dataflow & Persisting Window)", fontsize=8.8, fontweight="bold", color=INK)
    ax.add_patch(Rectangle((4, 3.0), 41, 6.8, facecolor=NAVY_PALE, edgecolor=NAVY, lw=1.0))
    ax.text(24.5, 6.4, "Persisting Window (104 KiB)\n56 KiB Activations + 48 KiB Barriers", ha="center", va="center", fontsize=7.4, color=INK, fontweight="bold")
    ax.add_patch(Rectangle((47, 3.0), 49, 6.8, facecolor=PALE, edgecolor=INK, lw=0.9))
    ax.text(71.5, 6.4, "TMA EVICT_FIRST Weight Streaming\n1B (116 MiB) fits L2 · 8B (416 MiB) streams HBM", ha="center", va="center", fontsize=7.4, color=INK)

    save_dual(fig, "ch16-fig04")


def make_fig05() -> None:
    """Plot measured B300 Exp 4 decoder-layer latency directly from labs/ch16/logs/exp4_layer_megakernel.log."""
    log_path = os.path.join(LOG_DIR, "exp4_layer_megakernel.log")
    if not os.path.exists(log_path):
        print(f"skip ch16-fig05: {log_path} not found yet")
        return
    txt = open(log_path).read()

    def parse_section(model_tag: str, skv: int):
        pat = rf"=== {re.escape(model_tag)}.*?--- Context S_kv = {skv}.*?\n(.*?)(?:\n\n|\Z)"
        m = re.search(pat, txt, re.S)
        rows = []
        if not m:
            return rows
        for line in m.group(1).splitlines():
            mm = re.match(r"\s*B=(\d+)\s*\|\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\|", line)
            if mm:
                rows.append((int(mm.group(1)), float(mm.group(2)), float(mm.group(3)), float(mm.group(4)), float(mm.group(5))))
        return rows

    r1b = parse_section("Llama-3.2-1B", 512)
    r8b = parse_section("Llama-3.1-8B", 512)
    if not r1b or not r8b:
        print(f"skip ch16-fig05: incomplete Exp 4 log ({len(r1b)} 1B rows, {len(r8b)} 8B rows)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for ax, rows, title in [
        (ax1, r1b, "Llama-3.2-1B (116.0 MiB BF16, S_kv=512)"),
        (ax2, r8b, "Llama-3.1-8B (416.0 MiB BF16, S_kv=512)"),
    ]:
        bs = [r[0] for r in rows]
        eager = [r[1] for r in rows]
        ind = [r[2] for r in rows]
        cg = [r[3] for r in rows]
        mk = [r[4] for r in rows]
        ax.plot(bs, eager, "o--", color=MID, lw=1.6, ms=4.5, label="PyTorch Eager")
        ax.plot(bs, cg, "s-", color=SLATE, lw=1.8, ms=4.5, label="Explicit CUDA Graph")
        ax.plot(bs, ind, "^-", color=NAVY, lw=2.0, ms=5.0, label="Inductor + CUDA Graph")
        ax.plot(bs, mk, "D-", color=INK, lw=2.1, ms=4.8, label="Persistent Megakernel (SIMT)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([str(b) for b in bs])
        ax.set_xlabel("Decode Batch Size B")
        ax.set_ylabel("Median Layer Latency (us, log scale)")
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, which="major", ls=":", color=LIGHT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, edgecolor=MID)
    bbox_kw = dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="none", alpha=0.92)
    ax1.annotate("SIMT MK beats Eager\nat B ≤ 4 (L2-resident)", xy=(1, r1b[0][4]), xytext=(2.3, 152),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), fontsize=7.5, fontweight="bold", color=INK, bbox=bbox_kw)
    ax2.annotate("416 MiB streams HBM:\nSIMT loses even at B = 1", xy=(1, r8b[0][4]), xytext=(1.35, 1350),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), fontsize=7.5, fontweight="bold", color=INK, bbox=bbox_kw)
    save_dual(fig, "ch16-fig05")


def make_fig06() -> None:
    """Static default-state keyframe for the Interactive CLC, Stream-K & Megakernel Schedule Explorer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    plt.subplots_adjust(wspace=0.28)

    # Left: Default Preset 1 (Wave Quantization: T=160, K=128, 0 busy SMs on 148 B300 SMs)
    labels = ["Static\nPersistent", "Whole-Tile\nCLC", "Stream-K\n(2-Phase)", "CLC +\nStream-K", "Ideal\nBound"]
    sk_tiles = (128 + int(np.ceil(12 * 128 / 148))) / 128.0  # 139 / 128 = 1.0859x
    ideal_tiles = 160.0 / 148.0                              # 1.0811x
    vals = [2.0, 2.0, sk_tiles, sk_tiles, ideal_tiles]
    cols = [MID, SLATE, NAVY, INK, LIGHT]
    y = np.arange(len(labels))
    ax1.barh(y, vals, color=cols, edgecolor=INK, lw=0.7, height=0.58)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.05, yi, f"{v:.2f}×", va="center", fontsize=8.4, fontweight="bold", color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2.48)
    ax1.set_xlabel("Makespan (multiples of single-tile time)")
    ax1.set_title("Default Preset 1: Wave Quantization (T=160, K=128)", fontsize=9.1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Analytical Megakernel vs CUDA Graph crossover for 8B BF16 (Practice 10 exact constants -> B* = 374)
    bs = np.array([1, 4, 16, 64, 128, 256, 374, 512, 1024], dtype=float)
    hbm_floor = (416.0 * 1024 * 1024) / (0.85 * 6720.7 * 1e3)  # 76.36 us at 85% of 6,720.7 GB/s
    flops_tok = 2 * 218103808
    peak_tflops = 1770.6
    lat_cg = np.maximum(hbm_floor, (bs * flops_tok) / (0.95 * peak_tflops * 1e6)) + 9 * 1.4
    lat_mk = np.maximum(hbm_floor, (bs * flops_tok) / (0.85 * peak_tflops * 1e6)) + 8 * 0.15
    ax2.plot(bs, lat_cg, "--", color=SLATE, lw=2.0, label="CUDA Graph (9 × 1.4 = 12.6 µs, 95% TC)")
    ax2.plot(bs, lat_mk, "-", color=INK, lw=2.2, label="Tensor-Core Megakernel (1.2 µs, 85% TC)")
    ax2.axvline(374, color=NAVY, ls=":", lw=1.2)
    ax2.annotate("Crossover\nB* = 374", xy=(374, 109.6), xytext=(64, 210),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.set_xscale("log", base=2)
    xticks = [1, 4, 16, 64, 256, 1024]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([str(b) for b in xticks])
    ax2.set_xlabel("Decode Batch Size B (tokens)")
    ax2.set_ylabel("Analytical Layer Latency (µs)")
    ax2.set_title("Llama-3.1-8B BF16 Crossover on B300 (B* = 374)", fontsize=9.1)
    ax2.grid(True, ls=":", color=LIGHT)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, edgecolor=MID)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("CLC, Stream-K & Transformer Megakernel Schedule Explorer (Default B300 State)", fontsize=10.2, fontweight="bold", y=1.03)
    save_dual(fig, "ch16-fig06")


if __name__ == "__main__":
    only_fig5 = "--fig5" in sys.argv
    if only_fig5:
        make_fig05()
    else:
        make_fig01()
        make_fig02()
        make_fig03()
        make_fig04()
        make_fig05()
        make_fig06()
