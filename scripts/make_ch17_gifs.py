#!/usr/bin/env python3
"""make_ch17_gifs.py -- animations for Chapter 17 (ch17-triton-stages, ch17-cli-lowering).

  python3 scripts/make_ch17_gifs.py [--out-dir DIR]
"""
import math
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fmt(n):
    return "{:,}".format(n)



# ------------------------------------------------------------------ ch17
def triton_stages():
    TT = "Six-stage IR & SASS dump hooks: CuTe Python & Triton"
    cute_names = ["Python AST", "lir MLIR", "cute MLIR", "LLVM IR", "PTX 9.5", "SASS"]
    cute_keys = ["@cute.kernel", "ir-debug", "KEEP=ir", "nvvm/llvm", "KEEP=ptx", "KEEP=sass"]
    tri_names = ["Python AST", "TTIR", "TTGIR", "LLIR", "PTX 9.5", "SASS"]
    tri_keys = ["@triton.jit", 'asm["ttir"]', 'asm["ttgir"]', 'asm["llir"]', 'asm["ptx"]', 'asm["cubin"]']
    what = [
        ["Stage 0 (Python): @cute.kernel traces explicit layouts; @triton.jit traces", "block-level tile ops."],
        ["Stage 1 (Front-end MLIR): CuTe emits lir (CUTE_DSL_KEEP=ir-debug); Triton", "emits layout-free TTIR (cc.asm['ttir'])."],
        ["Stage 2 (GPU MLIR): cute-fold-static folds Shape:Stride & make_swizzle;", "TTGIR infers GF(2) layouts & TMEM pipelines."],
        ["Stage 3 (LLVM IR): convert-cute-to-pre-llvm / ttgir-to-llir emit NVVM IR", "with addrspace(1/3/6) and inline PTX."],
        ["Stage 4 (PTX 9.5): NVPTX emits sm_103a virtual ISA (CUTE_DSL_KEEP=ptx", "or cc.asm['ptx'])."],
        ["Stage 5 (SM103 SASS): ptxas 13.4.92 allocates R0..R254 / UR0..UR62 and", "encodes 128-bit SASS scoreboards."],
    ]
    X0, BWD, P = 14, 86, 103

    def draw(p, n):
        p.text(X0, 56, "CuTe Python (CUTE_DSL_KEEP=...)", 13, bold=True, fill=GREEN, anchor="la")
        p.text(X0, 166, "Triton (cc.asm[...] dump keys)", 13, bold=True, fill=BLUE, anchor="la")
        for i in range(6):
            x = X0 + i * P
            on = i == n
            seen = i < n
            # Row 1: CuTe Python
            c_col = GREEN if on else (MUTED if seen else GRID)
            p.box(x, 76, BWD, 44, cute_names[i], fill=tint(GREEN, 0.22) if on else (CELL if seen else WHITE),
                  outline=c_col, color=TEXT if (on or seen) else MUTED, bold=on)
            p.text(x + BWD / 2, 126, cute_keys[i], 12, mono=True, fill=GREEN if on else MUTED, anchor="mt", bold=False)
            if i < 5:
                p.arrow(x + BWD, 98, x + P, 98, GREEN if i < n else GRID, 1.5)
            # Row 2: Triton
            col = BLUE if on else (MUTED if seen else GRID)
            p.box(x, 186, BWD, 44, tri_names[i], fill=tint(BLUE, 0.22) if on else (CELL if seen else WHITE),
                  outline=col, color=TEXT if (on or seen) else MUTED, bold=on)
            p.text(x + BWD / 2, 236, tri_keys[i], 12, mono=True, fill=BLUE if on else MUTED, anchor="mt", bold=False)
            if i < 5:
                p.arrow(x + BWD, 208, x + P, 208, BLUE if i < n else GRID, 1.5)

    fr = []
    for n in range(6):
        p = Panel(TT, what[n])
        draw(p, n)
        fr.append((p, 2600 if n < 5 else 3400))
    return fr


def parse_exp3():
    txt = open(os.path.join(ROOT, "labs/ch17/logs/exp3_cli_pipeline.log"), encoding="utf-8").read()
    g = lambda pat: [int(x) for x in re.search(pat, txt).groups()]
    s0, = g(r"Stage 0 \(upstream MLIR\):\s+(\d+) lines")
    s1, = g(r"Stage 1 \(mlir-opt LLVM dialect\):\s+(\d+) lines")
    s2, = g(r"Stage 2 \(mlir-translate \.ll\):\s+(\d+) lines")
    o0 = g(r"opt -O0:\s+(\d+) lines \| llc sm_103a:\s+(\d+) lines \| SASS insts:\s+(\d+) \| REG=(\d+)")
    o3 = g(r"opt -O3:\s+(\d+) lines \| llc sm_103a:\s+(\d+) lines \| SASS insts:\s+(\d+) \| REG=(\d+)")
    return s0, s1, s2, o0, o3


def cli_lowering():
    s0, s1, s2, o0, o3 = parse_exp3()
    assert (s0, s1, s2, o3, o0) == (29, 35, 58, [57, 56, 40, 18], [58, 63, 144, 30])
    TT = "Lowering one scale-bias kernel by hand (Experiment 3)"
    stages = [("upstream MLIR", "", "%d lines" % s0, s0),
              ("mlir-opt", "→ LLVM dialect", "%d lines" % s1, s1),
              ("mlir-translate", "→ LLVM IR", "%d lines" % s2, s2),
              ("opt -O3", "", "%d lines" % o3[0], o3[0]),
              ("llc sm_103a", "→ PTX", "%d lines" % o3[1], o3[1]),
              ("ptxas", "→ SASS", "%d instructions, %d registers" % (o3[2], o3[3]), o3[2])]
    X0, SC = 190, 3.0

    def draw(p, n, o0row=False):
        for i in range(n):
            nm, sub, val, v = stages[i]
            y = 54 + i * 40
            p.text(14, y + 14, nm, 13, bold=True, anchor="lm")
            if sub:
                p.text(14, y + 30, sub, 13, fill=MUTED, anchor="lm")
            last = i == n - 1
            p.rect(X0, y + 4, v * SC, 26, fill=tint(BLUE, 0.3 if last else 0.14), outline=BLUE if last else MUTED, width=1.0)
            p.text(X0 + v * SC + 8, y + 17, val, 13, bold=last, anchor="lm")
            if i:
                p.arrow(X0 - 14, y - 6, X0 - 14, y + 8, MUTED, 1.2)
        if o0row:
            p.text(14, 54 + 6 * 40 + 14, "same chain at -O0", 13, fill=ROSE, bold=True, anchor="lm")
            p.text(X0, 54 + 6 * 40 + 14, "%d lines, %d lines, %d instructions, %d registers" % (o0[0], o0[1], o0[2], o0[3]),
                   13, fill=ROSE, anchor="lm")

    caps = [["A 29-line upstream MLIR kernel (gpu, memref, arith ops)."],
            ["mlir-opt lowers it to the llvm dialect: 35 lines."],
            ["mlir-translate --mlir-to-llvmir emits plain LLVM IR: 58 lines."],
            ["opt -O3 cleans the IR up: 57 lines."],
            ["llc -march=nvptx64 -mcpu=sm_103a writes the PTX: 56 lines."],
            ["ptxas: 40 SM103 SASS instructions with 18 registers."],
            ["At -O0 the same chain ends in 144 instructions and 30 registers."]]
    fr = []
    for n in range(1, 7):
        p = Panel(TT, caps[n - 1])
        draw(p, n)
        fr.append((p, 2200))
    p = Panel(TT, caps[6])
    draw(p, 6, True)
    fr.append((p, 3600))
    return fr




if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    save_all(out, "ch17-triton-stages", triton_stages(), [5])
    save_all(out, "ch17-cli-lowering", cli_lowering(), [6])
