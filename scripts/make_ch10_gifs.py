#!/usr/bin/env python3
"""make_ch10_gifs.py -- three animated figures for chapters/ch10.tex (deterministic, Pillow only).

  python3 scripts/make_ch10_gifs.py [--out-dir DIR] [--sheet-dir DIR]

  ch10-fig02            Kernel fusion HBM traffic & B300 speedup across Add+RMSNorm, RoPE, SwiGLU, AdaLN,
                        3-op Norm+Res+SiLU, and the three §1.4 divergence regimes (launch, register spill, GEMM)
  ch10-triton-row       one Triton program per row: X + row*D + cols for D = 8, row = 2 (elements 16..23), and the mask
                        cols < D for D = 5, BLOCK = 8 (the two worked cases of the callout "Read the kernel one line at a time")
  ch10-compile-guards   torch.compile guards: (8, 4096) compile, (8, 4096) hit, (8, 2048) miss + recompile,
                        (8, 1024) symbolic hit; then recompile_limit and shape bucketing
"""
from anim_common import *


# ------------------------------------------------------------------ 0. Fusion HBM traffic & speedup (ch10-fig02)
def fusion_hbm_panels():
    M, D, F = 8192, 8192, 28672
    MD_B = M * D * 2                                          # 134,217,728 B = 128 MiB per BF16 tensor
    MF_B = M * F * 2                                          # 469,762,048 B = 448 MiB per BF16 FFN tensor
    BW = 6.4e12                                               # 0.8 * 8 TB/s B300 model bandwidth
    assert MD_B == 134217728 and MD_B // (1024 * 1024) == 128
    assert round(8 * MD_B / BW * 1e6, 1) == 167.8 and round(4 * MD_B / BW * 1e6, 1) == 83.9
    assert 7 * MD_B == 939524096 and 3 * MD_B == 402653184
    assert round(7 * MD_B / BW * 1e6, 1) == 146.8 and round(3 * MD_B / BW * 1e6, 1) == 62.9

    out = []

    # Frame 0: Unfused Add + RMSNorm (4 kernels, 8MD)
    p = Panel("Unfused Add + RMSNorm: 4 kernels, 8MD HBM traffic",
              ["M = D = 8192, BF16 (1 MD = 128 MiB). Temporaries h and n round-trip to HBM.",
               "8MD = 1024 MiB (1.074 GB) → 167.8 µs at 6.4 TB/s effective on B300."])
    steps = [("(1) h = x + r", "read x, r · write h", "3MD"),
             ("(2) mean(h²)→ms", "re-read h · write", "1MD"),
             ("(3) h·rsqrt→n", "re-read h · write n", "2MD"),
             ("(4) y = n · w", "read n, w · write y", "2MD")]
    for i, (op, desc, cost) in enumerate(steps):
        x = 16 + i * 154
        p.rect(x, 52, 146, 74, fill=CELL, outline=MUTED, width=1.2)
        p.text(x + 73, 72, op, 15, bold=True, mono=True, anchor="mm")
        p.text(x + 73, 95, desc, 15, fill=MUTED, anchor="mm")
        p.text(x + 73, 114, cost, 15, bold=True, fill=ROSE, anchor="mm")
        p.arrow(x + 50, 166, x + 50, 128, BLUE, 1.5)
        if i != 1:
            p.arrow(x + 98, 128, x + 98, 166, ROSE, 1.5)
    p.rect(16, 168, 608, 34, fill=tint(BLUE, 0.14), outline=BLUE, width=1.3)
    p.text(320, 185, "B300 HBM3e: 5MD reads (blue) + 3MD writes (red) = 8MD (1024 MiB)", 15, bold=True, anchor="mm")
    p.rect(16, 224, 560, 32, fill=tint(ROSE, 0.22), outline=ROSE, width=1.3)
    p.text(296, 240, "Unfused: 1024 MiB → 167.8 µs", 16, bold=True, fill=ROSE, anchor="mm")
    out.append(p)

    # Frame 1: Fused CuTe Python Add + RMSNorm (1 CTA/row, 4MD)
    p = Panel("Kernel fusion in CuTe Python: 1 CTA = 1 row, 4MD traffic",
              ["Single-pass @cute.kernel keeps rH_cache, rstd, and n in SM registers.",
               "Only external inputs (x, r, w) and outputs (y, h) cross HBM: 2.00× speedup."])
    p.rect(36, 54, 568, 76, fill=tint(GREEN, 0.16), outline=GREEN, width=1.6)
    p.text(320, 78, "1 CTA / row: TiledCopy x, r → rH_cache → warp_reduction_sum → y", 15, bold=True, anchor="mm")
    p.text(320, 106, "0 intermediate HBM bytes · 4MD = 512 MiB (0.537 GB)", 15, fill=GREEN, bold=True, anchor="mm")
    p.arrow(190, 166, 190, 132, BLUE, 1.6)
    p.arrow(250, 166, 250, 132, BLUE, 1.6)
    p.arrow(390, 132, 390, 166, ROSE, 1.6)
    p.arrow(450, 132, 450, 166, ROSE, 1.6)
    p.rect(60, 168, 520, 32, fill=tint(BLUE, 0.14), outline=BLUE, width=1.3)
    p.text(320, 184, "B300 HBM3e: read x, r (2MD) · write y, h (2MD)", 15, bold=True, anchor="mm")
    p.rect(24, 218, 420, 26, fill=tint(ROSE, 0.2), outline=ROSE, width=1.1)
    p.text(34, 231, "Unfused (8MD): 1024 MiB → 167.8 µs", 15, fill=ROSE, bold=True, anchor="lm")
    p.rect(24, 254, 210, 26, fill=tint(GREEN, 0.25), outline=GREEN, width=1.4)
    p.text(244, 267, "Fused (4MD): 512 MiB → 83.9 µs (2.00×)", 15, fill=GREEN, bold=True, anchor="lm")
    out.append(p)

    # Frame 2: All Transformer memory-bound chains on B300 (Static Keyframe Top)
    p = Panel("Kernel fusion: cut HBM round trips (B300, 6.4 TB/s)",
              ["M = D = 8192 (SwiGLU F = 28672), BF16. Bars: unfused (red) vs fused (green).",
               "When memory-bound with negligible launch cost, speedup equals the byte ratio."])
    chains = [
        ("Add + RMSNorm",      8,  4,  "1024 → 512 MiB",  "167.8 → 83.9 µs",  "2.00×"),
        ("RoPE (expanded)",   11,  4,  "1408 → 512 MiB",  "230.7 → 83.9 µs",  "2.75×"),
        ("SwiGLU (F=28672)",   8,  3,  "3584 → 1344 MiB", "587.2 → 220.2 µs", "2.67×"),
        ("AdaLN",              5,  2,  "640 → 256 MiB",   "104.9 → 41.9 µs",  "2.50×"),
        ("Norm→+res→SiLU",     7,  3,  "896 → 384 MiB",   "146.8 → 62.9 µs",  "2.33×"),
    ]
    for idx, (nm, u_sw, f_sw, mib_s, t_s, ratio_s) in enumerate(chains):
        y = 50 + idx * 52
        p.text(14, y + 8, nm, 15, bold=True)
        p.text(14, y + 27, mib_s, 15, fill=MUTED)
        uw = u_sw / 11.0 * 210
        fw = f_sw / 11.0 * 210
        p.rect(198, y + 3, uw, 16, fill=tint(ROSE, 0.45), outline=ROSE, width=1.0)
        p.rect(198, y + 23, fw, 16, fill=tint(GREEN, 0.55), outline=GREEN, width=1.0)
        p.text(420, y + 19, t_s, 15, mono=True, anchor="lm")
        p.text(582, y + 19, ratio_s, 16, bold=True, fill=GREEN, anchor="lm")
    out.append(p)

    # Frame 3: Three regimes where speedup diverges from the byte ratio (Static Keyframe Bottom)
    p = Panel("Three regimes where speedup diverges from byte ratio",
              ["Always check launch count, per-CTA register capacity, and arithmetic intensity",
               "before predicting speedup from HBM tensor sweeps alone."])
    regimes = [
        ("(a) Launch-bound decode (M = 1, D = 4096)",
         "0.012 µs transfer vs 5 µs launch: 4 kernels (20.0 µs) → 1 kernel (5.0 µs).",
         "Speedup ≈ 4.0× (kernel-count ratio; cure: fusion + CUDAGraph)", BLUE),
        ("(b) Row exceeds register budget (D = 32768, 128 KiB > 64 KiB/CTA)",
         "2-pass store_h writes & re-reads h: 8MD → 5MD (671.1 → 419.4 µs).",
         "Speedup = 1.60× (avoids local-memory register spills)", AMBER),
        ("(c) Compute-bound GEMM + bias epilogue (8192³, 2731 FLOP/B)",
         "GEMM takes 610.8 µs on Tensor Cores; fusing bias-add saves 41.9 µs.",
         "Speedup = 1.07× (6.4% wall-time saving)", GREEN),
    ]
    for idx, (hdr, line1, line2, col) in enumerate(regimes):
        y = 46 + idx * 90
        p.rect(14, y, 612, 80, fill=tint(col, 0.11), outline=col, width=1.3)
        p.text(26, y + 12, hdr, 15, bold=True, fill=col)
        p.text(26, y + 34, line1, 15, fill=TEXT)
        p.text(26, y + 55, line2, 15, bold=True, fill=TEXT)
    out.append(p)
    return out


# ------------------------------------------------------------------ 1. Triton row program
D8, ROWS = 8, 4


def row_cells(p, row_hi=None, ptr=False, x0=118, y0=64, cs=36):
    for r in range(ROWS):
        y = y0 + r * (cs + 6)
        hi = (r == row_hi)
        p.text(x0 - 10, y + cs / 2, "row %d" % r, 15, fill=BLUE if hi else MUTED, bold=hi, anchor="rm")
        for j in range(D8):
            v = r * D8 + j                                        # element index = row * D + j (row-major, contiguous)
            if row_hi is None:
                fill = None
            else:
                fill = tint(BLUE, 0.55) if hi else None
            p.rect(x0 + j * cs, y, cs, cs, fill=fill, outline=MUTED if not hi else BLUE, width=1.0 if not hi else 1.6)
            p.text(x0 + j * cs + cs / 2, y + cs / 2, str(v), 15, fill=TEXT if (hi or row_hi is None) else MUTED, anchor="mm")


def lanes(p, D, BLOCK, masked=False, zero=False, y=96, var_name="h"):
    x0, w = 24, 74
    p.text(x0 - 2, y - 56, "lane", 15, fill=MUTED)
    for l in range(BLOCK):
        on = l < D
        fill = tint(GREEN, 0.55) if on else tint(MUTED, 0.18)
        p.rect(x0 + l * w, y, w - 4, 44, fill=fill, outline=GREEN if on else MUTED, width=1.2)
        p.text(x0 + l * w + (w - 4) / 2, y - 14, str(l), 15, fill=MUTED, anchor="mm")
        if masked:
            p.text(x0 + l * w + (w - 4) / 2, y + 22, "True" if on else "False", 15, bold=on, anchor="mm", fill=TEXT if on else MUTED)
        if zero:
            p.text(x0 + l * w + (w - 4) / 2, y + 22, "%s%d" % (var_name, l) if on else "0.0", 15, bold=on, anchor="mm", fill=TEXT if on else ROSE)
    return x0, w


def triton_panels():
    D, BLOCK, row = 8, 8, 2
    assert row * D == 16 and list(range(row * D, row * D + D)) == list(range(16, 24))            # callout: elements 16..23
    cols5 = list(range(8)); m5 = [c < 5 for c in cols5]
    assert m5 == [True] * 5 + [False] * 3                                                         # callout: mask for D = 5
    out = []
    p = Panel("One program per row (D = 8)", ["kernel[grid](…) runs one program instance per grid coordinate;",
                                               "row = tl.program_id(0) is the row this program owns."])
    row_cells(p)
    p.text(430, 70, "tensor X, D = 8", 15, bold=True)
    p.text(430, 94, "element (row, j) is at", 15, fill=MUTED)
    p.text(430, 114, "row * D + j", 17, mono=True)
    out.append(p)
    p = Panel("Program 2 owns row 2", ["program_id(0) = 2: the third row, zero-indexed.",
                                       "cols = tl.arange(0, 8) is one vector of 8 offsets."])
    row_cells(p, 2)
    p.text(430, 70, "row = 2", 17, mono=True, fill=BLUE)
    p.text(430, 96, "cols =", 17, mono=True)
    p.text(410, 118, "[0, 1, 2, 3, 4, 5, 6, 7]", 14, mono=True)
    out.append(p)
    p = Panel("Pointers: X + row * D + cols", ["Offsets are in elements, not bytes: row * D = 2 * 8 = 16,",
                                               "so the program touches elements 16, 17, …, 23."])
    row_cells(p, 2)
    p.text(430, 70, "row * D = 16", 17, mono=True, fill=BLUE)
    p.text(430, 96, "X + 16 + cols", 17, mono=True)
    p.text(430, 118, "→ elements 16 … 23", 15, mono=True)
    p.text(430, 148, "one tl.load of 8 lanes", 15, fill=BLUE)
    out.append(p)
    p = Panel("D = 5, BLOCK = 8: the mask", ["BLOCK is the next power of two ≥ D, so 3 lanes are past the end of the row.",
                                             "m = cols < D keeps the first 5 lanes."])
    lanes(p, 5, 8, masked=True)
    p.text(24, 170, "m = cols < 5", 17, mono=True)
    out.append(p)
    p = Panel("Masked lanes load nothing", ["tl.load(ptrs, mask=m, other=0.0): False lanes issue no memory read",
                                           "and give 0.0, the identity of the sum."])
    lanes(p, 5, 8, zero=True, var_name="x")
    p.text(24, 170, "x = tl.load(X + row * D + cols, mask=m, other=0.0)", 15, mono=True)
    out.append(p)
    p = Panel("The reduction divides by D, not BLOCK", ["tl.sum(h * h, axis=0) adds all 8 lanes; the 3 zeros add nothing.",
                                                       "Divide by D = 5: mean = sum / D, then rstd = 1 / sqrt(mean + eps)."])
    lanes(p, 5, 8, zero=True, var_name="h")
    p.text(24, 170, "ms = tl.sum(h * h, axis=0) / D", 17, mono=True)
    p.text(24, 204, "/ D (= 5)", 17, mono=True, fill=GREEN, bold=True)
    p.text(250, 204, "not / BLOCK (= 8)", 17, mono=True, fill=ROSE)
    out.append(p)
    return out


# ------------------------------------------------------------------ 2. torch.compile guards
class Cache:
    def __init__(self):
        self.entries = []           # (name, matcher, label)

    def lookup(self, shape):
        for n, f, lab in self.entries:
            if f(shape):
                return n
        return None


def run_calls():
    """the four calls of the chapter, simulated with the chapter's rules (dynamic = None)"""
    c = Cache()
    log = []
    for i, shape in enumerate([(8, 4096), (8, 4096), (8, 2048), (8, 1024)], 1):
        hit = c.lookup(shape)
        if hit:
            log.append((i, shape, "hit", hit))
        else:
            if not c.entries:
                c.entries.append(("A", lambda s: s == (8, 4096), "A  shape = (8, 4096)"))
                log.append((i, shape, "compile", "A"))
            else:   # dynamic = None: Dynamo sees the dimension vary and generalizes it
                c.entries.append(("B", lambda s: s[0] == 8, "B  shape = (8, s), s symbolic"))
                log.append((i, shape, "recompile", "B"))
    return log


def guard_panel(title, cap, upto, extra=None):
    log = run_calls()
    assert [x[2] for x in log] == ["compile", "hit", "recompile", "hit"]
    p = Panel(title, cap)
    for i in range(4):
        x = 14 + i * 156
        cur = (i + 1 == upto)
        shown = (i + 1 <= upto)
        shape = log[i][1]
        p.rect(x, 48, 148, 50, fill=tint(BLUE, 0.1) if cur else None, outline=BLUE if cur else (MUTED if shown else GRID), width=2.0 if cur else 1.0)
        p.text(x + 74, 62, "call %d" % (i + 1), 15, bold=cur, fill=TEXT if shown else MUTED, anchor="mm")
        p.text(x + 74, 84, "(8, %d)" % shape[1], 15, fill=TEXT if shown else MUTED, anchor="mm")
    p.text(14, 118, "guard cache (dtype = bf16, device = cuda in every guard)", 15, fill=MUTED)
    entries = []
    if upto >= 1:
        entries.append(("A", "shape = (8, 4096)", GREEN if upto == 1 else MUTED))
    if upto >= 3:
        entries.append(("B", "shape = (8, s), s symbolic", GREEN if upto == 3 else MUTED))
    for k, (n, lab, col) in enumerate(entries):
        hi = (log[upto - 1][3] == n)
        p.rect(14 + k * 300, 140, 290, 40, fill=tint(GREEN, 0.15) if hi else None, outline=GREEN if hi else MUTED, width=2.0 if hi else 1.0)
        p.text(14 + k * 300 + 145, 160, "%s   %s" % (n, lab), 15, bold=hi, anchor="mm")
    kind = log[upto - 1][2]
    msg = {"compile": ("no entry: compile (seconds to tens of seconds)", ROSE),
           "hit": ("all guards pass: run the cached kernel", GREEN),
           "recompile": ("shape guard of A fails: recompile", ROSE)}[kind]
    if upto == 4:
        msg = ("matches entry B: hit, no recompile", GREEN)
    p.text(14, 214, msg[0], 20, bold=True, fill=msg[1])
    if extra:
        for i, ln in enumerate(extra):
            p.text(14, 250 + i * 22, ln, 15, fill=MUTED)
    return p


def guard_panels():
    out = [guard_panel("Call 1: compile and record guards", ["First call at (8, 4096): Dynamo captures the graph and records",
                                                             "dtype = bf16, shape = (8, 4096), device = cuda."], 1),
           guard_panel("Call 2: cache hit", ["Same shape: the guards pass on every call,", "and the cached kernel runs."], 2),
           guard_panel("Call 3: shape miss, recompile", ["(8, 2048) fails the static shape guard.",
                                                         "dynamic = None: the varying dimension becomes symbolic."], 3),
           guard_panel("Call 4: symbolic hit", ["(8, 1024) matches the symbolic entry.",
                                                "Unless shape-dependent branches block symbolic tracing."], 4)]
    p = Panel("Serving: many lengths, many guard misses", ["Each new length that misses a guard recompiles, until",
                                                           "torch._dynamo.config.recompile_limit (default 8) is reached: then eager."])
    for i, (lab, col) in enumerate((("recompile", ROSE), ("recompile", ROSE), ("recompile", ROSE), ("…", MUTED), ("limit 8", ROSE), ("eager", ROSE))):
        x = 14 + i * 104
        p.rect(x, 70, 98, 44, fill=tint(col, 0.15) if col != MUTED else None, outline=col, width=1.4)
        p.text(x + 49, 92, lab, 15, anchor="mm", fill=col, bold=True)
    p.text(14, 150, "TORCH_LOGS=recompiles shows each miss.", 17, mono=False)
    out.append(p)
    p = Panel("Fix: shape bucketing", ["Pad sequence lengths to a small set of fixed sizes: few guards,",
                                       "few recompiles. Prefer it over forcing dynamic=True."])
    for i, lab in enumerate(("bucket 1", "bucket 2", "bucket 3", "bucket 4")):
        p.rect(14 + i * 156, 70, 148, 44, fill=tint(GREEN, 0.15), outline=GREEN, width=1.4)
        p.text(14 + i * 156 + 74, 92, lab, 15, anchor="mm", bold=True, fill=GREEN)
    p.text(14, 150, "each request is padded up to its bucket → cache hit", 17, fill=TEXT)
    out.append(p)
    return out


def main():
    a = cli()
    emit(a.out_dir, "ch10-fig02", fusion_hbm_panels(), [2, 3], a.sheet_dir)
    emit(a.out_dir, "ch10-triton-row", triton_panels(), [2, 5], a.sheet_dir)
    emit(a.out_dir, "ch10-compile-guards", guard_panels(), [2, 3], a.sheet_dir)


if __name__ == "__main__":
    main()
