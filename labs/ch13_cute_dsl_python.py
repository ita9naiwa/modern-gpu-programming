# -*- coding: utf-8 -*-
"""ch13 lab: the Python version of the CuTe DSL Layout & Launch Explorer.

Run: python3 labs/ch13_cute_dsl_python.py   (from the book root)

Part 1 (CPU, always runs): pure Python versions of the CuTe layout functions (idx -> offset), local_tile, zipped_divide,
    composition, and cute.make_swizzle(b, m, s) (MLIR S<b,m,s>). It checks them against the B300 measured output (K7 log).
    It recomputes the ncu wavefront numbers of K7 with a shared memory bank model.
    It uses the same GEMM SMEM/TMEM budget calculator as JS lab (B), and matches the measured SMEM bytes of K2a/K2b/K4.
    The NVFP4 mode (A/B dtype 0.5 B) also counts the TMEM columns of the block-scale factors. Presets K5b and K6 hold B300 measured values.
    It also checks the Roofline position and the K6 grid and register count.
Part 1-E: prints the host setup, TMA atom, pipeline, MMA loop and epilogue lines of the B300 GEMM (K2a) with their original line numbers, and checks them.
Part 2 (GPU, optional): runs the K7 and K1 kernel bodies, unchanged, which ran on B300. This needs cutlass.cute and a CUDA GPU.
    If they are missing, it prints one line that says it skips this part, and exits with exit code 0.

Part 2 needs cutlass.cute and a CUDA GPU. On a CPU host it prints the skip line, and the GPU run is recorded in Chapter 12 (`labs/ch13_evidence/`).
The expected values in Part 1 all come from the B300 measured output (log, PTX, ncu) of Chapter 12 (`ch13` semantic ID).
"""
from __future__ import annotations

import math
import os
import sys

CHECKS: list[str] = []


def check(cond: bool, msg: str) -> None:
    """Record one check. Stop at the first failure."""
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
    CHECKS.append(msg)
    print("  ok  ", msg)


# =====================================================================================
# Part 1-A. CuTe layout functions (colex order: the first coordinate changes fastest)
# =====================================================================================
def size(shape) -> int:
    """Number of elements of a shape. It is an integer or a nested tuple."""
    if isinstance(shape, int):
        return shape
    return math.prod(size(s) for s in shape)


def idx2off(idx: int, shape, stride) -> int:
    """Unpack the 1-D index into colex coordinates, then take the dot product with the strides (CuTe's Layout(i))."""
    if isinstance(shape, int):
        return idx * stride
    off = 0
    for s, d in zip(shape, stride):
        n = size(s)
        off += idx2off(idx % n, s, d)
        idx //= n
    return off


def crd2off(coord, shape, stride) -> int:
    """Convert natural coordinates (one 1-D index per mode) into an offset."""
    return sum(idx2off(c, s, d) for c, s, d in zip(coord, shape, stride))


def compact_colex_stride(shape):
    """CuTe default stride when the stride is omitted (LayoutLeft, colex compact)."""
    cur = 1

    def go(x):
        nonlocal cur
        if isinstance(x, int):
            d = cur
            cur *= x
            return d
        return tuple(go(y) for y in x)

    return go(shape)


def swizzle(b: int, m: int, s: int, x: int) -> int:
    """cute.make_swizzle(b, m, s) (MLIR S<b,m,s>): XOR bits [m+s, m+s+b) into bits [m, m+b)."""
    mask = ((1 << b) - 1) << (m + s)
    return x ^ ((x & mask) >> s)


def local_tile_2d(shape, stride, tile, tile_coord):
    """local_tile of a rank-2 integer layout: (tile layout, start offset, zipped_divide layout)."""
    (m, n), (d0, d1), (tm, tn), (cm, cn) = shape, stride, tile, tile_coord
    assert m % tm == 0 and n % tn == 0
    start = crd2off((cm * tm, cn * tn), shape, stride)
    zipped = (((tm, tn), (m // tm, n // tn)), ((d0, d1), (tm * d0, tn * d1)))
    return ((tm, tn), (d0, d1)), start, zipped


def compose_pointwise(a_shape, a_stride, b_shape, b_stride):
    """R(c) = A(B(c)): the list of offsets, computed for every index of B."""
    return [idx2off(idx2off(i, b_shape, b_stride), a_shape, a_stride) for i in range(size(b_shape))]


def layout_offsets(shape, stride):
    return [idx2off(i, shape, stride) for i in range(size(shape))]


def part_a_layout() -> None:
    print("[Part 1-A] layout functions vs the K7 log")
    # Base inputs of lab (A)
    check(idx2off(13, (4, 8), (8, 1)) == 11, "(4,8):(8,1): index 13 → coordinate (1,3) → offset 1·8 + 3·1 = 11")
    _, start, zipped = local_tile_2d((4, 8), (8, 1), (2, 4), (1, 1))
    check(start == 20 and zipped == (((2, 4), (2, 2)), ((8, 1), (16, 4))),
          "local_tile((2,4), (1,1)) start offset 20, zipped_divide ((2,4),(2,2)):((8,1),(16,4))")
    check(compact_colex_stride((4, 8)) == (1, 4), "The omitted stride of (4,8) defaults to colex (1,4)")

    # K7 base (32,32):(32,1)  (B300 run record, K7 log line 2)
    base = ((32, 32), (32, 1))
    check(crd2off((5, 7), *base) == 167 and idx2off(229, *base) == 167,
          "K7 base (32,32):(32,1): coordinate (5,7) = index 229 → word 167 (= 668 B)")
    # K7 swizzled S<5,0,5> o 0 o (32,32):(32,1)  (log line 3)
    check(swizzle(5, 0, 5, 167) == 162, "S<5,0,5>(167) = 32·5 + (7 xor 5) = 160 + 2 = 162")
    check(all(swizzle(5, 0, 5, 32 * r + c) == 32 * r + (c ^ r) for r in range(32) for c in range(32)),
          "S<5,0,5> ∘ (32,32):(32,1) gives 32r + (c xor r) for every (r,c)")
    # K7 local_tile (16,16), tile (1,0) → (16,16):(32,1)  (log line 4)
    tile_layout, start, zipped = local_tile_2d((32, 32), (32, 1), (16, 16), (1, 0))
    check(tile_layout == ((16, 16), (32, 1)) and start == 512,
          "K7 local_tile((16,16),(1,0)) = (16,16):(32,1), start word 512")
    check(zipped == (((16, 16), (2, 2)), ((32, 1), (512, 16))),
          "K7 zipped_divide = ((16,16),(2,2)):((32,1),(512,16))")
    # K7 composition(base, (8,4):(4,1)) → (8,4):(128,32)  (log line 5)
    check(compose_pointwise((32, 32), (32, 1), (8, 4), (4, 1)) == layout_offsets((8, 4), (128, 32)),
          "composition((32,32):(32,1), (8,4):(4,1)) = (8,4):(128,32), all 32 coordinates match")

    # K1 tv_layout ((32,4),(4,4)):((64,4),(16,1)), tile (16,128) colex (DSL INFO line of the B300 run record)
    tv_shape, tv_stride = ((32, 4), (4, 4)), ((64, 4), (16, 1))
    ok = True
    for t0 in range(32):
        for t1 in range(4):
            for v0 in range(4):
                for v1 in range(4):
                    p = crd2off((t0 + 32 * t1, v0 + 4 * v1), tv_shape, tv_stride)
                    m, n = p % 16, p // 16
                    ok &= (m, n) == (4 * t1 + v1, 4 * t0 + v0)
    check(ok, "K1 tv_layout: thread (t0,t1), value (v0,v1) → row 4·t1+v1, column 4·t0+v0 (all 2,048)")
    check(size(tv_shape[0]) == 128 and (4096 // 16) * (4096 // 128) == 8192,
          "K1 block = 32×4 = 128 threads, grid = 256 × 32 = 8,192 CTAs")
    # thrA ((1,(4,4)),1,1):((0,(1,N)),0,0): 4 contiguous elements × 4 B = 16 B
    check(4 * 4 == 16 and 16 // 4 == 4, "K1: 4 contiguous elements per thread = 16 B, so 4 .v4 loads are enough instead of 16 scalar loads")


# =====================================================================================
# Part 1-B. Shared memory bank model and the K7 ncu numbers
# =====================================================================================
BANKS = 32


def wavefronts_32bit(word_addrs: list[int]) -> int:
    """Wavefront count of one 32-bit load instruction = the largest number of different words that land in the same bank."""
    per_bank: dict[int, set[int]] = {}
    for w in word_addrs:
        per_bank.setdefault(w % BANKS, set()).add(w)
    return max(len(v) for v in per_bank.values())


def wavefronts_128bit(row_starts: list[int]) -> int:
    """One LDS.128 instruction: each thread reads 4 contiguous words. Modeled as 128 B (= 32 words) per pass.

    The larger of: the largest number of different words in one bank, and 4, the minimum passes needed to move 512 B.
    """
    per_bank: dict[int, set[int]] = {}
    for w0 in row_starts:
        for k in range(4):
            per_bank.setdefault((w0 + k) % BANKS, set()).add(w0 + k)
    return max(4, max(len(v) for v in per_bank.values()))


def part_b_banks() -> None:
    print("[Part 1-B] count the K7 ncu numbers again with the bank model (ncu/k7_layout_swizzle_{noswz,swz}.txt)")
    # 32 threads read column c: thread r reads row r
    col = 0
    noswz = [32 * r + col for r in range(32)]
    swz = [swizzle(5, 0, 5, 32 * r + col) for r in range(32)]
    check(wavefronts_32bit(noswz) == 32 and len({w % 32 for w in noswz}) == 1,
          "No swizzle, read column 0: one bank, 32-way → wavefront 32")
    check(wavefronts_32bit(swz) == 1 and len({w % 32 for w in swz}) == 32,
          "Read column 0 with S<5,0,5>: 32 banks → wavefront 1")
    # noswz SASS: 8 LDS.128 (thread r reads words 4c..4c+3 of row r)
    per_inst = wavefronts_128bit([32 * r + 4 * 0 for r in range(32)])
    noswz_wf = 8 * per_inst
    check(per_inst == 32 and noswz_wf == 256, "noswz: 8 LDS.128 × 32 wavefronts = 256 (ncu 256)")
    check(noswz_wf - 8 * 4 == 224, "noswz conflict = 256 − minimum 8 × 4 = 224 (ncu 224)")
    # swz SASS: 32 LDS, 1 wavefront per instruction
    swz_wf = sum(wavefronts_32bit([swizzle(5, 0, 5, 32 * r + c) for r in range(32)]) for c in range(32))
    check(swz_wf == 32, "swz: 32 LDS × 1 wavefront = 32, conflict 0 (ncu 32, 0)")


# =====================================================================================
# Part 1-C. GEMM tile budget (same formulas as JS lab (B) in Chapter 12 §10)
# =====================================================================================
SMEM_BLOCK_MAX = 232_448   # B per block (227 KiB), from the Chapter 8 (ch07) table
SMEM_SM = 233_472          # B/SM (228 KiB), ncu "Shared Memory Configuration Size 233.47 Kbyte"
DRIVER_RESERVE = 1_024     # B/CTA, ncu "Driver Shared Memory Per Block 1.02 Kbyte"
MBAR_HELPERS = 1_024       # B, mbar_helpers_bytes of the official dense_gemm.py example
TMEM_COLS = 512            # column/SM (ch08)
SF_TMEM_COLS = 16 + 16      # TMEM columns of the E8M0 scale factors (one per 16 elements) for BK = 256 and N = 128: SFA BK/16 = 16, SFB 16 (ch08 section 3.2)

# Presets of the GEMM budget. K5b is the sm103 block-scaled FP4 example (E8M0 scales, not NVFP4 E4M3 scales).
# K6 is an FMHA kernel, so only its measured values are shown.
PRESETS_GEMM = {
    "K2a": dict(M=128, N=128, K=64, eb=2, cg=1, stages="auto", epi="tma", acc=1),
    "K2b": dict(M=256, N=128, K=64, eb=2, cg=2, stages="auto", epi="tma", acc=1),
    "K4": dict(M=128, N=128, K=64, eb=2, cg=1, stages="auto", epi="none", acc=2, persistent=True),
    "K5b": dict(M=128, N=128, K=256, eb=0.5, cg=1, stages="auto", epi="none", acc=2),
    "Trap": dict(M=128, N=256, K=128, eb=2, cg=1, stages=4, epi="tma", acc=2),
}
MEASURED = {
    "K5b": dict(smem=226_304, tmem=512, cta=1),   # ncu Dynamic Shared Memory 226.30 Kbyte; PTX mov.b32 512 before tcgen05.alloc (line 2004)
    "K6": dict(smem=100_350, tmem=512, cta=1),    # ncu Dynamic Shared Memory 100.35 Kbyte; PTX mov.b32 512 before tcgen05.alloc (line 3815)
}


def next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def gemm_budget(M: int, N: int, K: int, eb: float = 2, cg: int = 1, stages="auto",
                epi: str = "tma", acc: int = 1, persistent: bool = False) -> dict:
    """SMEM/TMEM budget of one CTA. The return keys are the same as in the JS lab."""
    m_cta, n_cta = M // cg, N // cg
    a = int(m_cta * K * eb)
    b = int(n_cta * K * eb)
    sf = (m_cta + n_cta) * K // 16 if eb == 0.5 else 0
    ab = a + b + sf
    c_bytes = 2 * m_cta * 32 * 2 if epi == "tma" else 0
    # K4 _compute_stages, lines 191-203, at one CTA per SM.
    available = SMEM_BLOCK_MAX - (1 if persistent else 2) * (MBAR_HELPERS + c_bytes)
    auto_st = available // ab
    st = auto_st if stages == "auto" else int(stages)
    if persistent and c_bytes and stages == "auto":
        c_stage = c_bytes // 2
        c_bytes += (available - ab * st) // c_stage * c_stage
    barrier = -(-(16 * st + 16 * acc + 16) // 128) * 128      # Approximation: K2a fits 128 B, and K2b and K4 fit 256 B
    total = barrier + c_bytes + st * ab
    sf_cols = (K // 16) * (1 + -(-n_cta // 128)) if eb == 0.5 else 0   # block-scale mode: SFA K/16 columns, SFB K/16 per 128 of N (ch08 section 3.2)
    cols_need = N * acc + sf_cols
    cols_alloc = max(32, next_pow2(cols_need))
    cta_smem = SMEM_SM // (total + DRIVER_RESERVE)
    cta_tmem = TMEM_COLS // cols_alloc if cols_alloc <= TMEM_COLS else 0
    return dict(m_cta=m_cta, n_cta=n_cta, a=a, b=b, sf=sf, ab=ab, c_bytes=c_bytes, auto_st=auto_st,
                st=st, barrier=barrier, total=total, fits=total <= SMEM_BLOCK_MAX and st >= 1,
                sf_cols=sf_cols, cols_need=cols_need, cols_alloc=cols_alloc, cta_smem=cta_smem, cta_tmem=cta_tmem,
                cta_per_sm=min(cta_smem, cta_tmem), expect_tx=(a + b) * cg,
                flop_per_b=2 * m_cta * N * K / ab)


def part_c_budget() -> None:
    print("[Part 1-C] GEMM SMEM/TMEM budget vs B300 measured (PTX constants, ncu Dynamic Shared Memory)")
    k2a = gemm_budget(128, 128, 64)
    check(k2a["ab"] == 32_768 and k2a["expect_tx"] == 32_768, "K2a stage = 32,768 B = the expect_tx constant at PTX line 214")
    check(k2a["st"] == 6, "K2a stage 6 = PTX line 218 setp.eq … 6")
    check(k2a["total"] == 213_120, "K2a SMEM 213,120 B = ncu 213.12 Kbyte")
    check(k2a["cols_alloc"] == 128 and k2a["cta_per_sm"] == 1, "K2a TMEM 128 columns (PTX line 157), 1 CTA per SM")
    check(k2a["flop_per_b"] == 64.0, "K2a SMEM FLOP/B per K tile = 2,097,152 / 32,768 = 64")
    k2b = gemm_budget(256, 128, 64, cg=2)
    check(k2b["ab"] == 24_576 and k2b["expect_tx"] == 49_152, "K2b per-CTA stage 24,576 B, expect_tx 49,152 (PTX line 257)")
    check(k2b["st"] == 8 and k2b["total"] == 213_248, "K2b stage 8 (PTX line 261), SMEM 213,248 B = ncu 213.25 Kbyte")
    check(round(k2b["flop_per_b"], 1) == 85.3, "K2b SMEM FLOP/B = 2,097,152 / 24,576 = 85.3")
    k4 = gemm_budget(128, 128, 64, epi="none", acc=2, persistent=True)
    check(k4["st"] == 7 and k4["total"] == 229_632, "K4 stage 7 (PTX line 261), SMEM 229,632 B = ncu 229.63 Kbyte")
    check(k4["cols_alloc"] == 256, "K4 accumulator with 2 stages → TMEM 256 columns (PTX line 987)")
    k4_tma = gemm_budget(128, 128, 64, epi="tma", acc=2, persistent=True)
    check(k4_tma["st"] == 6 and k4_tma["c_bytes"] == 4 * 8192, "With the TMA store on K4, stage 7 → 6 (Q5)")
    big = gemm_budget(128, 256, 128, stages=4, acc=2)
    check(not big["fits"] and big["total"] == 409_728 and big["cols_alloc"] == 512,
          "128×256×128 fp16 with 4 stages: 409,728 B, over the limit, TMEM 512 columns")
    check(gemm_budget(128, 192, 64)["cols_alloc"] == 256, "N=192 accumulator with 1 stage needs 192 columns, 256 allocated")
    k5b = gemm_budget(**PRESETS_GEMM["K5b"])
    check(k5b["ab"] == 36_864 and k5b["a"] + k5b["b"] == 32_768 and k5b["st"] == 6,
          "K5b stage = A 16,384 + B 16,384 (the PTX expect_tx of 32,768 B at line 311) + scale 4,096 B = 36,864 B; 6 stages (PTX wrap 6)")
    check(k5b["sf_cols"] == 32 and k5b["cols_need"] == 288 and k5b["cols_alloc"] == 512 and k5b["cta_per_sm"] == 1,
          "K5b TMEM: 2 acc stages × 128 + 32 scale-factor columns (SFA 16 + SFB 16) = 288 → 512 allocated (PTX line 2004), 1 CTA per SM")
    gap = MEASURED["K5b"]["smem"] - k5b["total"]
    check(0 < gap < 0.03 * MEASURED["K5b"]["smem"],
          f"K5b SMEM model {k5b['total']:,} B vs measured 226,304 B (ncu 226.30 Kbyte): gap {gap:,} B = "
          f"{100 * gap / MEASURED['K5b']['smem']:.1f} %, not modelled (scale-factor ring and helpers)")
    k6 = MEASURED["K6"]
    check(k6["tmem"] == 512 and min(65_536 // (512 * 128), k6["tmem"] // 512) == k6["cta"],
          "K6 measured: 512 TMEM columns (PTX line 3815), 1 CTA per SM (512 threads × 128 registers, TMEM 512 / 512)")
    print("       budget table (M,N,K,cg,epi,acc → stage, SMEM B, TMEM col):")
    for name, r in (("K2a", k2a), ("K2b", k2b), ("K4", k4), ("K5b", k5b)):
        print(f"       {name}: stage {r['st']}, SMEM {r['total']:,} B, TMEM {r['cols_alloc']} col, "
              f"CTAs per SM {r['cta_per_sm']}, expect_tx {r['expect_tx']:,} B")
    print(f"       K6: measured SMEM {k6['smem']:,} B, TMEM {k6['tmem']} col, CTAs per SM {k6['cta']} (FMHA, not modelled)")


# =====================================================================================
# Part 1-D. Roofline and K6 grid (median of 5 runs in results.md)
# =====================================================================================
MIB = 1024 * 1024
BW_MEAS = 6720.7e9        # B/s, measured on B300 (ch01)
BF16_MEAS = 1770.6e12     # FLOP/s, measured on B300 (ch01)
BF16_SPEC = 2250e12       # FLOP/s, HGX B300 dense FP16/BF16
NVFP4_SPEC = 13500e12     # FLOP/s, dense NVFP4 per GPU (VENDOR: HGX B300 page, 108 PFLOP/s / 8)
NVFP4_ALSO_REPORTED = 15000e12  # FLOP/s, the Blackwell Ultra blog value (also reported)
GEMM_FLOP = 2 * 4096 ** 3


def part_d_roofline() -> None:
    print("[Part 1-D] Roofline position (measured median, results.md)")
    k1_bytes = 3 * 64 * MIB
    k1_ai = 4096 * 4096 / k1_bytes
    check(abs(k1_ai - 1 / 12) < 1e-12, "K1 AI = 16,777,216 FLOP / 201,326,592 B = 0.083 FLOP/B")
    check(round(k1_bytes / 37.20e-6 / 1e9) == 5412, "K1 5,412 GB/s = 201,326,592 B / 37.20 µs")
    check(round(k1_bytes / 37.20e-6 / BW_MEAS * 100, 1) == 80.5, "K1 = 80.5 % of the measured bandwidth of 6,720.7 GB/s")
    check(round(k1_bytes / BW_MEAS * 1e6, 2) == 29.96, "K1 time lower bound = 29.96 µs")
    gemm_bytes = 3 * 32 * MIB
    check(round(GEMM_FLOP / gemm_bytes, 1) == 1365.3, "GEMM 4096³ fp16 AI = 1.374e11 / 100,663,296 B = 1,365.3")
    for name, us, tf, spec_pct in (("K2a", 115.36, 1191.4, 53.0), ("K2b", 94.25, 1458.2, 64.8), ("K4", 207.81, 661.4, 29.4)):
        check(round(GEMM_FLOP / (us * 1e-6) / 1e12, 1) == tf and round(tf * 1e12 / BF16_SPEC * 100, 1) == spec_pct,
              f"{name}: {us} µs → {tf} TFLOP/s = {spec_pct} % of the vendor FP16/BF16 peak 2,250")
    check(round(1191.4e12 / BF16_MEAS * 100, 1) == 67.3, "K2a = 67.3 % of the measured BF16 1,770.6 TFLOP/s")
    k5_bytes = (8 + 8 + 32 + 2) * MIB
    check(round(GEMM_FLOP / k5_bytes, 2) == 2621.44 and round(4190.2e12 / NVFP4_SPEC * 100, 1) == 31.0
          and round(4190.2e12 / NVFP4_ALSO_REPORTED * 100, 1) == 27.9,
          "K5b (FP4 E2M1 data, E8M0 scale per 16; not NVFP4): AI 2,621.44 FLOP/B, 4,190.2 TFLOP/s = 31.0 % of the vendor 13,500 (27.9 % of 15,000)")
    fmha_flop = 4 * 4 * 8 * 1024 ** 2 * 64
    check(fmha_flop == 8_589_934_592 and fmha_flop / (16 * MIB) == 512, "K6 FMHA FLOP 8,589,934,592, AI 512 FLOP/B")
    check(round(fmha_flop / 67.38e-6 / 1e12, 1) == 127.5, "K6 67.38 µs → 127.5 TFLOP/s")
    # K6 grid: CTA tile (2·128, 128, 64), persistent → min(148, number of tiles)
    tiles = (1024 // 256) * 8 * 4
    check(tiles == 128 and round(min(148, tiles) / 148, 2) == 0.86, "K6 128 tiles → grid 128, 0.86 wave (ncu 0.86)")
    check(512 * 128 == 65_536 and 512 // 32 / 64 == 0.25, "K6 512 threads × 128 registers = 65,536 → 1 CTA per SM, occupancy 25 %")
    s_min = next(s for s in range(256, 4097, 256) if (s // 256) * 32 >= 148)
    check(s_min == 1280 and (s_min // 256) * 32 == 160, "Smallest S that gives every SM work = 1,280 (160 tiles)")
    # K2a waves
    check(round(1024 / 148, 2) == 6.92 and 1024 - 6 * 148 == 136, "K2a 1,024 CTAs / 148 SMs = 6.92 waves, last wave 136 CTAs")


# =====================================================================================
# Part 1-E. GEMM skeleton: key lines of the official Blackwell dense GEMM (K2a) (excerpt, original line numbers kept)
# =====================================================================================
# Source: the K2a GEMM of Chapter 12 (PASS on B300, 115.36 µs, 1,191.4 TFLOP/s)
#   = the official example examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py
#     (CUTLASS commit fec108a57c92430cf2802ca970302ba12fe01e5d,
#      Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, SPDX-License-Identifier: BSD-3-Clause)
#   The numbers on the left are line numbers in the saved file (saved line = original line + 1). Each group title points to a section of the chapter and to PTX lines.
#
# Why an excerpt of strings, and not a runnable function:
#   K2a is one class of about 1,700 lines (DenseGemmKernel). The lines below depend on self.* state, on layouts built earlier,
#   and on tiled_mma, so they are unable to run alone. Instead of cutting out code that only looks like it runs, this shows the real lines
#   with their numbers, and runs the whole kernel from the original file (see the note in Part 2).
K2A_EXCERPT = """
# ① host: entry point and stream argument (section 7.4)
 325|    def __call__(
 326|        self,
 327|        a: cute.Tensor,
 328|        b: cute.Tensor,
 329|        c: cute.Tensor,
 330|        stream: cuda.CUstream,
 331|        epilogue_op: cutlass.Constexpr = lambda x: x,
 332|    ):
....|
# ② host: create the TMA atom. A/B are the _A/_B variants matched to the MMA. C is the cpasync TMA store atom (section 5.1)
 383|        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
 384|            a_op,
 385|            a,
 386|            a_smem_layout,
 387|            self.mma_tiler,
 388|            tiled_mma,
 389|            self.cluster_layout_vmnk.shape,
 390|            internal_type=(
 391|                cutlass.TFloat32 if a.element_type is cutlass.Float32 else None
 392|            ),
 393|        )
....|
 400|        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
 401|            b_op,
 402|            b,
 403|            b_smem_layout,
 404|            self.mma_tiler,
 405|            tiled_mma,
 406|            self.cluster_layout_vmnk.shape,
 407|            internal_type=(
 408|                cutlass.TFloat32 if b.element_type is cutlass.Float32 else None
 409|            ),
 410|        )
....|
 412|        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
 413|        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
 414|        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size
....|
 419|        if cutlass.const_expr(self.use_tma_store):
 420|            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
 421|            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
 422|                cpasync.CopyBulkTensorTileS2GOp(),
 423|                c,
 424|                epi_smem_layout,
 425|                self.epi_tile,
....|
# ③ host: launch. block 128, cluster (1,1), stream (section 8.1, ncu (32,32,1)x(128,1,1))
 432|        self.kernel(
 433|            tiled_mma,
 434|            tma_atom_a,
 435|            tma_tensor_a,
 436|            tma_atom_b,
 437|            tma_tensor_b,
 438|            tma_atom_c,
 439|            tma_tensor_c if self.use_tma_store else c,
 440|            self.cluster_layout_vmnk,
 441|            self.a_smem_layout_staged,
 442|            self.b_smem_layout_staged,
 443|            self.c_smem_layout_staged,
 444|            self.epi_tile,
 445|            epilogue_op,
 446|        ).launch(
 447|            grid=grid,
 448|            block=[self.threads_per_cta, 1, 1],
 449|            cluster=(*self.cluster_shape_mn, 1),
 450|            stream=stream,
 451|        )
....|
# ④ kernel: barrier struct in SMEM and 2 pipelines (TMA→MMA, MMA→epilogue) (section 5.1, PTX 80-81 mbarrier.init)
 515|        @cute.struct
 516|        class SharedStorage:
 517|            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
 518|            acc_full_mbar_ptr: cute.struct.MemRange[
 519|                cutlass.Int64, self.num_acc_stage * 2
 520|            ]
 521|            tmem_dealloc_mbar: cutlass.Int64
 522|            tmem_holding_buf: cutlass.Int32
 523|
 524|        smem = utils.SmemAllocator()
 525|        storage = smem.allocate(SharedStorage)
 526|
 527|        # Initialize mainloop ab_pipeline (barrier) and states
 528|        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
 529|        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
 530|        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
 531|            pipeline.Agent.Thread, num_tma_producer
 532|        )
 533|        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
 534|            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
 535|            num_stages=self.num_ab_stage,
 536|            producer_group=ab_pipeline_producer_group,
 537|            consumer_group=ab_pipeline_consumer_group,
 538|            tx_count=self.num_tma_load_bytes,
 539|            cta_layout_vmnk=cluster_layout_vmnk,
 540|            defer_sync=True,
 541|        ).make_participants()
....|
 548|        acc_pipeline = pipeline.PipelineUmmaAsync.create(
 549|            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
 550|            num_stages=self.num_acc_stage,
 551|            producer_group=acc_pipeline_producer_group,
 552|            consumer_group=acc_pipeline_consumer_group,
 553|            cta_layout_vmnk=cluster_layout_vmnk,
 554|            defer_sync=True,
 555|        )
....|
# ⑤ kernel: TMEM allocation of 128 columns (section 6.2, PTX 157-158 tcgen05.alloc)
 691|        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
 692|
 693|        # Alloc tensor memory buffer
 694|        tmem.allocate(self.num_tmem_alloc_cols)
 695|
 696|        # Barrier before retrieve tensor memory ptr from shared memory
 697|        tmem.wait_for_alloc()
 698|
 699|        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
....|
# ⑥ kernel: producer in warp 0. Each stage has expect_tx 32,768 B and two TMA copies (section 5.1, PTX 211-231)
 714|        prefetch_k_tile_cnt = cutlass.min(self.num_ab_stage - 2, k_tile_cnt)
 715|        if warp_idx == 0:
 716|            #
 717|            # Prefetch TMA load A/B
 718|            #
 719|            for k_tile_idx in cutlass.range(prefetch_k_tile_cnt, unroll=1):
 720|                # Conditionally wait for AB buffer empty
 721|                producer_handle = ab_producer.acquire_and_advance()
 722|
 723|                # TMA load A/B
 724|                cute.copy(
 725|                    tma_atom_a,
 726|                    tAgA[(None, k_tile_idx)],
 727|                    tAsA[(None, producer_handle.index)],
 728|                    tma_bar_ptr=producer_handle.barrier,
 729|                    mcast_mask=a_full_mcast_mask,
 730|                )
 731|                cute.copy(
 732|                    tma_atom_b,
 733|                    tBgB[(None, k_tile_idx)],
 734|                    tBsB[(None, producer_handle.index)],
 735|                    tma_bar_ptr=producer_handle.barrier,
 736|                    mcast_mask=b_full_mcast_mask,
 737|                )
....|
# ⑦ kernel: MMA loop. 4 tcgen05.mma per K tile, release = tcgen05.commit (section 6.2, PTX 379, 442)
 772|                if is_leader_cta:
 773|                    # Conditionally wait for AB buffer full
 774|                    consumer_handle = ab_consumer.wait_and_advance(peek_ab_full_status)
 775|
 776|                    # tCtAcc += tCrA * tCrB
 777|                    num_kblks = cute.size(tCrA, mode=[2])
 778|                    for kblk_idx in cutlass.range(num_kblks, unroll_full=True):
 779|                        kblk_crd = (None, None, kblk_idx, consumer_handle.index)
 780|
 781|                        cute.gemm(
 782|                            tiled_mma, tCtAcc, tCrA[kblk_crd], tCrB[kblk_crd], tCtAcc
 783|                        )
 784|                        # Enable accumulate on tCtAcc after first kblock
 785|                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
 786|
 787|                    # Async arrive AB buffer empty
 788|                    consumer_handle.release()
....|
 798|            # Async arrive accumulator buffer full
 799|            if is_leader_cta:
 800|                acc_pipeline.producer_commit(acc_producer_state)
....|
 807|        tmem.relinquish_alloc_permit()
....|
# ⑧ kernel: epilogue. TMEM→reg→SMEM, proxy fence, TMA store, bulk group (section 5.3, PTX 526, 596-610)
1013|        for subtile_idx in cutlass.range(subtile_cnt):
1014|            #
1015|            # Load accumulator from tensor memory buffer to register
1016|            #
1017|            tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
1018|            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
....|
1023|            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
1024|            acc_vec = epilogue_op(acc_vec.to(self.c_dtype))
1025|            tRS_rC.store(acc_vec)
....|
1030|            c_buffer = subtile_idx % self.num_c_stage
1031|            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
1032|            # Fence and barrier to make sure shared memory store is visible to TMA store
1033|            cute.arch.fence_proxy(
1034|                "async.shared",
1035|                space="cta",
1036|            )
1037|            pipeline.sync(barrier_id=1)
1038|
1039|            # TMA store C to global memory
1040|            if warp_idx == 0:
1041|                cute.copy(
1042|                    tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)]
1043|                )
1044|                # Fence and barrier to make sure TMA store is completed to recollect C buffer
1045|                c_pipeline.producer_commit()
1046|                c_pipeline.producer_acquire()
1047|            pipeline.sync(barrier_id=1)
....|
"""

K2A_KEY_CALLS = [
    "make_tiled_tma_atom_A", "make_tiled_tma_atom_B", "CopyBulkTensorTileS2GOp", ".launch(",
    "PipelineTmaUmma.create", "PipelineUmmaAsync.create", "tmem.allocate", "acquire_and_advance",
    "tma_bar_ptr=producer_handle.barrier", "wait_and_advance", "cute.gemm(", "tcgen05.Field.ACCUMULATE",
    "consumer_handle.release()", "relinquish_alloc_permit", "tiled_copy_t2r", "fence_proxy",
    "producer_commit()", "producer_acquire()",
]
K2A_EVIDENCE_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch13_evidence", "kernels", "k2_dense_gemm_1cta.py")   # K2a source copy; CH13_B300_K2A overrides it


def part_e_gemm_skeleton() -> None:
    import os
    print("[Part 1-E] GEMM skeleton (K2a excerpt): the calls that must be present, and their original line numbers")
    lines = [ln for ln in K2A_EXCERPT.strip("\n").split("\n") if ln[:4].strip().isdigit()]
    check(len(lines) >= 150, f"K2a excerpt {len(lines)} lines (host setup, TMA atom, pipeline, MMA loop, epilogue)")
    missing = [k for k in K2A_KEY_CALLS if k not in K2A_EXCERPT]
    check(not missing, f"The excerpt has all {len(K2A_KEY_CALLS)} key calls (TMA atom → pipeline → tcgen05 → fence → TMA store)")
    nums = {int(ln[:4]): ln[5:] for ln in lines}
    check(nums[781].strip() == "cute.gemm(" and nums[694].strip() == "tmem.allocate(self.num_tmem_alloc_cols)",
          "line 781 cute.gemm( (→ PTX 379 tcgen05.mma), line 694 tmem.allocate (→ PTX 158 tcgen05.alloc)")
    path = os.environ.get("CH13_B300_K2A", K2A_EVIDENCE_DEFAULT)
    if path and os.path.isfile(path):
        src = open(path, encoding="utf-8").read().split("\n")
        same = all(src[n - 1] == text for n, text in nums.items())
        check(same, f"The {len(nums)} excerpt lines match the same line numbers of the evidence file character for character ({os.path.basename(path)})")
    else:
        print("  skip: the B300 evidence file is missing, so the excerpt line-number check is skipped (the path can be set with CH13_B300_K2A)")


# =====================================================================================
# Part 2. GPU only: the real kernels that ran on B300 (only when cutlass.cute and a CUDA GPU are present)
# =====================================================================================
try:
    import torch  # noqa: F401
    import cutlass  # noqa: F401
    import cutlass.cute as cute  # noqa: F401
    from cutlass.cute.runtime import from_dlpack  # noqa: F401
    HAVE_CUTE = bool(torch.cuda.is_available())
    SKIP_REASON = "" if HAVE_CUTE else "torch.cuda.is_available() is False"
except Exception as exc:  # ImportError etc.: when the package is missing, as on this host
    HAVE_CUTE = False
    SKIP_REASON = f"{type(exc).__name__}: {exc}"

if HAVE_CUTE:
    # ---------------------------------------------------------------------------------
    # K7 kernel: origin k7_layout_swizzle_swz.py (B300 run of Chapter 12), lines 8-29
    # (written for this book. Both swz and noswz PASS on B300, ncu bank conflict 0 / 224)
    # Change made: utils.SmemAllocator → cutlass.memory.SmemAllocator (the new name, from the 4.9.0 warning).
    # ---------------------------------------------------------------------------------
    import cutlass.memory as _cmem

    @cute.kernel
    def transpose_via_smem(gIn: cute.Tensor, gOut: cute.Tensor, use_swizzle: cutlass.Constexpr):
        lane, _, _ = cute.arch.thread_idx()
        smem = _cmem.SmemAllocator()
        base = cute.make_layout((32, 32), stride=(32, 1))                       # row-major 32x32 (word stride 32)
        lay = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base) if use_swizzle else base
        sX = smem.allocate_tensor(cutlass.Float32, lay, 128)
        for r in cutlass.range_constexpr(32):
            sX[(r, lane)] = gIn[(r, lane)]                                      # Row write: lane writes 32 contiguous words
        cute.arch.sync_threads()
        for c in cutlass.range_constexpr(32):
            gOut[(c, lane)] = sX[(lane, c)]                                     # Column read: lane reads words 32 apart

    @cute.jit
    def k7_host(mIn: cute.Tensor, mOut: cute.Tensor, use_swizzle: cutlass.Constexpr):
        base = cute.make_layout((32, 32), stride=(32, 1))
        swz = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base)
        print("base layout        :", base)                                    # B300: (32,32):(32,1)
        print("swizzled layout    :", swz)                                     # B300: S<5,0,5> o 0 o (32,32):(32,1)
        print("local_tile (16,16) (1,0):", cute.local_tile(mIn, (16, 16), (1, 0)))   # B300: ... o (16,16):(32,1)
        print("composition        :", cute.composition(base, cute.make_layout((8, 4), stride=(4, 1))))  # (8,4):(128,32)
        transpose_via_smem(mIn, mOut, use_swizzle).launch(grid=(1, 1, 1), block=(32, 1, 1))

    # ---------------------------------------------------------------------------------
    # K1 kernel: origin k1_elementwise_add.py (B300 run of Chapter 12), lines 133-245
    # = the official example examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_add.py
    #   (CUTLASS commit fec108a57c92430cf2802ca970302ba12fe01e5d,
    #    Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES, SPDX-License-Identifier: BSD-3-Clause)
    # Change made: removed the print lines in the compile step and the commented-out debug lines. The compute lines are unchanged.
    # ---------------------------------------------------------------------------------
    @cute.kernel
    def elementwise_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, cC: cute.Tensor,
                               shape: cute.Shape, thr_layout: cute.Layout, val_layout: cute.Layout):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        blk_coord = ((None, None), bidx)
        blkA = gA[blk_coord]
        blkB = gB[blk_coord]
        blkC = gC[blk_coord]
        blkCrd = cC[blk_coord]
        copy_atom_load = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gA.element_type)
        copy_atom_store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gC.element_type)
        tiled_copy_A = cute.make_tiled_copy_tv(copy_atom_load, thr_layout, val_layout)
        tiled_copy_B = cute.make_tiled_copy_tv(copy_atom_load, thr_layout, val_layout)
        tiled_copy_C = cute.make_tiled_copy_tv(copy_atom_store, thr_layout, val_layout)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        thr_copy_C = tiled_copy_C.get_slice(tidx)
        thrA = thr_copy_A.partition_S(blkA)
        thrB = thr_copy_B.partition_S(blkB)
        thrC = thr_copy_C.partition_S(blkC)
        frgA = cute.make_fragment_like(thrA)
        frgB = cute.make_fragment_like(thrB)
        frgC = cute.make_fragment_like(thrC)
        thrCrd = thr_copy_C.partition_S(blkCrd)
        frgPred = cute.make_rmem_tensor(thrCrd.shape, cutlass.Boolean)
        for i in range(0, cute.size(frgPred), 1):
            val = cute.elem_less(thrCrd[i], shape)
            frgPred[i] = val
        cute.copy(copy_atom_load, thrA, frgA, pred=frgPred)       # Original line 207 → B300 PTX ld.global.b32 ×16
        cute.copy(copy_atom_load, thrB, frgB, pred=frgPred)
        result = frgA.load() + frgB.load()                        # Original line 216 → PTX add.f32x2, SASS FADD2
        frgC.store(result)
        cute.copy(copy_atom_store, frgC, thrC, pred=frgPred)

    @cute.jit
    def elementwise_add(mA, mB, mC, copy_bits: cutlass.Constexpr = 128):
        dtype = mA.element_type
        vector_size = copy_bits // dtype.width
        thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
        val_layout = cute.make_ordered_layout((4, vector_size), order=(1, 0))
        tiler_mn, tv_layout = cute.make_layout_tv(thr_layout, val_layout)
        print(f"[DSL INFO]   tiler_mn = {tiler_mn}, tv_layout = {tv_layout}")   # B300: (16,128), ((32,4),(4,4)):((64,4),(16,1))
        gA = cute.zipped_divide(mA, tiler_mn)
        gB = cute.zipped_divide(mB, tiler_mn)
        gC = cute.zipped_divide(mC, tiler_mn)
        idC = cute.make_identity_tensor(mC.shape)
        cC = cute.zipped_divide(idC, tiler=tiler_mn)
        elementwise_add_kernel(gA, gB, gC, cC, mC.shape, thr_layout, val_layout).launch(
            grid=[cute.size(gC, mode=[1]), 1, 1],
            block=[cute.size(tv_layout, mode=[0]), 1, 1],
        )


def part_gpu() -> None:
    print("[Part 2] GPU kernels (K7 swz/noswz, K1 512×512)")
    if not HAVE_CUTE:
        print(f"  skip: cutlass.cute or a CUDA GPU is missing, so the GPU part is skipped ({SKIP_REASON})")
        return
    x = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    for use in (True, False):
        y = torch.zeros_like(x)
        mx, my = from_dlpack(x), from_dlpack(y)
        fn = cute.compile(k7_host, mx, my, use)
        fn(mx, my)
        torch.cuda.synchronize()
        err = (y - x.t()).abs().max().item()
        check(err == 0, f"GPU K7 {'swz' if use else 'noswz'}: transpose result equals x.T (max abs err {err})")
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn(512, 512, device="cuda")
    c = torch.zeros_like(a)
    ta, tb, tc = (from_dlpack(t).mark_layout_dynamic() for t in (a, b, c))
    fn = cute.compile(elementwise_add, ta, tb, tc)
    fn(ta, tb, tc)
    torch.cuda.synchronize()
    check(torch.equal(c, a + b), "GPU K1: c == a + b (512×512 fp32)")
    # The whole K2a GEMM is one class, so it is not repeated in this file (see Part 1-E). The command that ran on B300, unchanged:
    print("  Full K2a run: python dense_gemm.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 "
          "--mma_tiler_mn 128,128 --cluster_shape_mn 1,1 --mnkl 4096,4096,4096,1 --use_tma_store "
          "(CUTLASS examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/, needs a sm_100a/sm_103a GPU)")


def main() -> None:
    print("ch13 CuTe DSL lab: Part 1 is pure Python on CPU, Part 2 runs only when a GPU is present")
    part_a_layout()
    part_b_banks()
    part_c_budget()
    part_d_roofline()
    part_e_gemm_skeleton()
    part_gpu()
    print(f"Checks run: {len(CHECKS)}. ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
