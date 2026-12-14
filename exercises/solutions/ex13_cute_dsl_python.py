# -*- coding: utf-8 -*-
"""ex13: CuTe DSL (Python): hand-calculated layouts, swizzle banks, SMEM and TMEM budgets, Roofline, and ncu triage (solution module, pure Python).

Problem file: `exercises/problems/ex13_cute_dsl_python.md`. It covers only the numeric rules, on the CPU (no GPU is used).
The expected values come from Chapter 12 (`chapters/ch12.tex`, `ch13` semantic ID) and its B300 measurement logs (`labs/ch13_evidence/`).
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------------------------------
# Constants (sources: the Chapter 8 table, section 3 of Chapter 9, the B300 ncu report, the Chapter 1 B300 measurements, and official NVIDIA pages)
# ---------------------------------------------------------------------------------------
SMEM_BLOCK_MAX = 232_448   # B per block (227 KiB)
SMEM_SM = 233_472          # B per SM (228 KiB). ncu reports "Shared Memory Configuration Size 233.47 Kbyte"
DRIVER_RESERVE = 1_024     # B per CTA. ncu reports "Driver Shared Memory Per Block 1.02 Kbyte"
MBAR_HELPERS = 1_024       # B. From the official dense_gemm.py example
TMEM_COLS = 512            # columns per SM
NUM_SMS = 148              # number of SMs on B300 (ncu reports "# SMs 148")
REGS_PER_SM = 65_536       # 32-bit registers per SM (Chapter 1)
MAX_WARPS_PER_SM = 64
BW_MEAS = 6720.7e9         # B/s (6720.7 GB/s), measured on B300 (Chapter 1)
BF16_MEAS = 1770.6e12      # FLOP/s (1770.6 TFLOP/s), measured on B300 (Chapter 1)
BF16_SPEC = 2250e12        # FLOP/s (2250 TFLOP/s), HGX B300 dense FP16/BF16 (spec)
NVFP4_SPEC = 13500e12      # FLOP/s (13500 TFLOP/s), dense FP4 Tensor Core peak from the HGX spec page. The blog's 15000 is also reported.
MIB = 1024 * 1024


# ---------------------------------------------------------------------------------------
# Problem 1. Layout function (colex)
# ---------------------------------------------------------------------------------------
def size(shape) -> int:
    if isinstance(shape, int):
        return shape
    return math.prod(size(s) for s in shape)


def idx2off(idx: int, shape, stride) -> int:
    """1-D index → colex coordinates → dot product with the stride.

    Solution: (4,8):(8,1), idx 13 → (13 mod 4, 13 // 4) = (1, 3) → 1·8 + 3·1 = 11.
          ((2,2),8):((1,16),2), idx 5 → in the first mode (size 4), 5 mod 4 = 1 → (1,0) → 1·1 = 1.
          In the second mode, 5 // 4 = 1 → 1·2 = 2. The total is 3.
    """
    if isinstance(shape, int):
        return idx * stride
    off = 0
    for s, d in zip(shape, stride):
        n = size(s)
        off += idx2off(idx % n, s, d)
        idx //= n
    return off


def compact_colex_stride(shape):
    """Default stride of make_layout when the stride is left out. (4,8) → (1,4)."""
    cur = 1

    def go(x):
        nonlocal cur
        if isinstance(x, int):
            d = cur
            cur *= x
            return d
        return tuple(go(y) for y in x)

    return go(shape)


# ---------------------------------------------------------------------------------------
# Problem 2. Swizzle and banks
# ---------------------------------------------------------------------------------------
def swizzle(b: int, m: int, s: int, x: int) -> int:
    """cute.make_swizzle(b, m, s) (MLIR S<b,m,s>): x XOR ((x & mask) >> s), where mask = ((1 << b) − 1) << (m + s).

    Solution: S<5,0,5>, x = 167 (= 32 · 5 + 7). mask = 31 << 5 = 992, and 167 & 992 = 160.
    160 >> 5 = 5, so 167 XOR 5 = 162.
    """
    mask = ((1 << b) - 1) << (m + s)
    return x ^ ((x & mask) >> s)


def column_read_ways(b: int, m: int, s: int, col: int = 0, rows: int = 32, row_words: int = 32) -> int:
    """Largest number of different words that land in one bank when 32 threads read column col (thread r reads row r).

    Solution: no swizzle (b = 0). All words land in bank 0, so the read is 32-way.
    S<5,0,5> gives bank = r, so the read is 1-way.
    S<5,0,6> XORs bits 6 to 10 into bits 0 to 4, so bank = (r >> 1). Two words share each bank, so the read is 2-way.
    """
    per_bank: dict[int, set] = {}
    for r in range(rows):
        w = swizzle(b, m, s, row_words * r + col) if b else row_words * r + col
        per_bank.setdefault(w % 32, set()).add(w)
    return max(len(v) for v in per_bank.values())


# ---------------------------------------------------------------------------------------
# Problem 3. local_tile, zipped_divide, composition
# ---------------------------------------------------------------------------------------
def local_tile_2d(shape, stride, tile, coord):
    """Return (tile layout, start offset, zipped_divide layout).

    Solution: (32,32):(32,1), tile (16,16), coordinate (1,0). Start = 16 · 32 + 0 · 1 = 512.
    zipped_divide = ((16,16),(2,2)):((32,1),(16·32, 16·1)) = ((16,16),(2,2)):((32,1),(512,16)).
    """
    (m, n), (d0, d1), (tm, tn), (cm, cn) = shape, stride, tile, coord
    start = cm * tm * d0 + cn * tn * d1
    return ((tm, tn), (d0, d1)), start, (((tm, tn), (m // tm, n // tn)), ((d0, d1), (tm * d0, tn * d1)))


def compose_offsets(a_shape, a_stride, b_shape, b_stride) -> list:
    """Offset list of R(c) = A(B(c)).

    Solution: A = (32,32):(32,1), B = (8,4):(4,1). B(i,j) = 4i + j < 32, so A(k) = 32k.
    R(i,j) = 32(4i + j) = 128i + 32j, which gives (8,4):(128,32).
    """
    return [idx2off(idx2off(i, b_shape, b_stride), a_shape, a_stride) for i in range(size(b_shape))]


def layout_offsets(shape, stride) -> list:
    return [idx2off(i, shape, stride) for i in range(size(shape))]


# ---------------------------------------------------------------------------------------
# Problems 4 and 5. GEMM SMEM budget, expect_tx, and TMEM allocation
# ---------------------------------------------------------------------------------------
def tmem_alloc_columns(cols: int) -> int:
    """Smallest power of 2 that is at least cols, between 32 and 512. Raise ValueError if cols > 512."""
    if cols > TMEM_COLS:
        raise ValueError(f"{cols} columns exceed the 512 TMEM columns")
    p = 32
    while p < cols:
        p *= 2
    return p


def stage_bytes(M: int, N: int, K: int, eb: float = 2, cg: int = 1) -> dict:
    """Bytes per stage for one CTA.

    Solution, K2a: A = 128 · 64 · 2 = 16,384 B. B = 16,384 B. Sum = 32,768 B.
    K2b (cg = 2, M = 256): A = 128 · 64 · 2 = 16,384 B. B = 64 · 64 · 2 = 8,192 B. Sum = 24,576 B.
    expect_tx = 2 × 24,576 = 49,152 B.
    """
    a = int(M // cg * K * eb)
    b = int(N // cg * K * eb)
    return {"a": a, "b": b, "ab": a + b, "expect_tx": (a + b) * cg}


def persistent_stages(ab_bytes: int, c_bytes: int, cap: int = SMEM_BLOCK_MAX, occupancy: int = 1) -> int:
    """K4 divides capacity across CTAs before reserving helper and initial output space."""
    return (cap // occupancy - MBAR_HELPERS - c_bytes) // ab_bytes


def auto_stages(ab_bytes: int, c_bytes: int, cap: int = SMEM_BLOCK_MAX, occupancy: int = 1) -> int:
    """Stage formula of the official example: (cap − (occ + 1) · (1,024 + c_bytes)) // ab_bytes.

    Solution, K2a: (232,448 − 2 · 17,408) // 32,768 = 197,632 // 32,768 = 6.
    """
    return (cap - (occupancy + 1) * (MBAR_HELPERS + c_bytes)) // ab_bytes


def stage_cap_range(target: int, ab_bytes: int, c_bytes: int, occupancy: int = 1) -> tuple:
    """Range [lo, hi) of cap for which auto_stages gives target. Solution: 6 gives [231,424, 264,192)."""
    base = (occupancy + 1) * (MBAR_HELPERS + c_bytes)
    return base + target * ab_bytes, base + (target + 1) * ab_bytes


def smem_total(barrier: int, c_bytes: int, stages: int, ab_bytes: int) -> int:
    """Solution:
    K2a: 128 + 16,384 + 6 · 32,768 = 213,120 B.
    K2b: 256 + 16,384 + 8 · 24,576 = 213,248 B.
    K4: 256 + 0 + 7 · 32,768 = 229,632 B.
    """
    return barrier + c_bytes + stages * ab_bytes


def ctas_per_sm_smem(total: int) -> int:
    """Solution: 233,472 // (213,120 + 1,024) = 1 CTA per SM."""
    return SMEM_SM // (total + DRIVER_RESERVE)


def smem_flop_per_byte(M_cta: int, N: int, K: int, ab_bytes: int) -> float:
    """FLOP of one K tile ÷ SMEM bytes loaded.
    Solution: 2 · 128 · 128 · 64 / 32,768 = 64 FLOP/B. With 24,576 B, the value is 85.33 FLOP/B.
    """
    return 2 * M_cta * N * K / ab_bytes


# ---------------------------------------------------------------------------------------
# Problem 6. Roofline
# ---------------------------------------------------------------------------------------
def roofline_point(flop: float, bytes_: float, seconds: float) -> dict:
    """AI (arithmetic intensity), achieved FLOP/s, achieved B/s, and the bound under the memory roof (measured bandwidth)."""
    ai = flop / bytes_
    return {"ai": ai, "flops": flop / seconds, "bw": bytes_ / seconds,
            "mem_roof_flops": BW_MEAS * ai, "t_min_mem": bytes_ / BW_MEAS}


def kernel_table() -> dict:
    """Numbers from the Roofline table in Chapter 12, section 8.5. The steps for each row are in the comment on that row."""
    gemm_flop = 2 * 4096 ** 3                       # 1.374e11
    gemm_bytes = 3 * 32 * MIB                        # A, B, and C are each 4096 × 4096 × 2 B = 32 MiB
    fmha_flop = 4 * 4 * 8 * 1024 ** 2 * 64           # 4·B·H·S²·D
    return {
        "K1": roofline_point(4096 * 4096, 3 * 64 * MIB, 37.20e-6),
        "K2a": roofline_point(gemm_flop, gemm_bytes, 115.36e-6),
        "K2b": roofline_point(gemm_flop, gemm_bytes, 94.25e-6),
        "K4": roofline_point(gemm_flop, gemm_bytes, 207.81e-6),
        "K5b": roofline_point(gemm_flop, (8 + 8 + 32 + 2) * MIB, 32.80e-6),
        "K6": roofline_point(fmha_flop, 16 * MIB, 67.38e-6),
    }


def pct(x: float, roof: float) -> float:
    return round(100 * x / roof, 1)


# ---------------------------------------------------------------------------------------
# Problem 7. Static layout bug (model)
# ---------------------------------------------------------------------------------------
def compile_static_add_one(n_compiled: int):
    """Model of a function "compiled" for a static shape n. It adds 1 only to the first n items of the input list.
    The shape is fixed in the code.
    """
    def run(xs: list) -> list:
        out = list(xs)
        for i in range(n_compiled):
            out[i] = xs[i] + 1
        return out
    return run


def compile_dynamic_add_one():
    """Dynamic layout model: uses the run-time length."""
    def run(xs: list) -> list:
        return [x + 1 for x in xs]
    return run


def dlpack_overhead_pct(n_tensors: int, us_per_call: float, kernel_us: float) -> float:
    """Solution: 3 × 2 µs / 37.20 µs = 16.1%, and 3 × 3 µs / 37.20 µs = 24.2%."""
    return round(100 * n_tensors * us_per_call / kernel_us, 1)


# ---------------------------------------------------------------------------------------
# Problem 8. ncu triage (simplified model of the four steps in Chapter 5)
# ---------------------------------------------------------------------------------------
def triage(r: dict) -> str:
    """r: duration_us, sm_pct, mem_pct, dram_pct, l1_pct, grid, and num_sms (optional).

    1. duration < 5 µs → "launch".
    2. grid < number of SMs, and SM and memory are both below 40% → "underfilled".
    3. If the memory SOL is more than 5 points above the SM SOL: "dram" when DRAM is at least as high as L1, otherwise "l1tex".
    4. Anything else → "compute".
    Solution:
      K2a (SM 71.07%, memory 71.82%). The difference is 0.75 percentage points, which is ≤ 5, so "compute".
      This matches the Tensor pipe at 67.6%.
      K4 (SM 34.40%, memory 85.17%, DRAM 2.93%, L1 89.13%). It is on the memory side, and DRAM < L1, so "l1tex".
      K6 (SM 29.34%, memory 9.92%, grid 128 < 148) → "underfilled".
    """
    if r["duration_us"] < 5:
        return "launch"
    if r["grid"] < r.get("num_sms", NUM_SMS) and r["sm_pct"] < 40 and r["mem_pct"] < 40:
        return "underfilled"
    if r["mem_pct"] - r["sm_pct"] > 5:
        return "dram" if r["dram_pct"] >= r["l1_pct"] else "l1tex"
    return "compute"


NCU_K2A = {"duration_us": 160.99, "sm_pct": 71.07, "mem_pct": 71.82, "dram_pct": 6.98, "l1_pct": 78.55, "grid": 1024}
NCU_K4 = {"duration_us": 371.46, "sm_pct": 34.40, "mem_pct": 85.17, "dram_pct": 2.93, "l1_pct": 89.13, "grid": 148}
NCU_K6 = {"duration_us": 26.78, "sm_pct": 29.34, "mem_pct": 9.92, "dram_pct": 6.16, "l1_pct": 27.54, "grid": 128}
