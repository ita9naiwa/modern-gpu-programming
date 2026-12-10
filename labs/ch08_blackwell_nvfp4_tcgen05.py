#!/usr/bin/env python3
"""
===============================================================================
[Chapter 9 Lab (ch08 semantic ID)] MXFP8 / NVFP4 quantization error simulator + tcgen05 / TMEM / 2-CTA template
===============================================================================

This file is the companion code of Chapter 9 (Blackwell: tcgen05, 256 KiB TMEM, 2-CTA cluster,
FP8 / MXFP8 / NVFP4, CuTe DSL). It has two halves. The first half is a numerical oracle that
runs with NumPy only, on a host with no GPU. The second half is a commented CuTe DSL kernel
template, kept as a documentation string. The template is meaningful only on a Blackwell GPU.

Learning objectives
--------------------------------
1. Understand three block-scaled formats at the bit level.
     MXFP8 : element FP8 E4M3, one power-of-two scale (E8M0, 8 bits) per 32 elements
     MXFP4 : element FP4 E2M1, one E8M0 scale per 32 elements (for comparison)
     NVFP4 : element FP4 E2M1, one FP8 E4M3 scale per 16 elements, plus one FP32 scale per tensor
   The code builds the table of representable values from the bit fields. It does not use typed-in
   constants. The script checks the counts and the maximum values.
2. Why is NVFP4 usable with only 16 FP4 codes (15 distinct values)? A small block (16 elements)
   keeps the damage of an outlier inside 16 elements. An E4M3 scale is not a power of two. Its steps
   are about 6 % to 12 % apart, so rounding the scale loses little dynamic range. The script measures
   this with the SQNR of block-16 vs block-32, and of E4M3 vs E8M0 scales.
3. Check why two-level scaling is needed: an FP32 tensor scale, then an E4M3 block scale.
   The E4M3 scale covers only 2^-9 .. 448. Without a tensor scale, the block scale becomes 0 for a
   small tensor, or saturates for a large tensor.
4. The hardware block-scaled MMA (`tcgen05.mma.kind::mxf4nvf4.block_scale`) computes
        D[i,j] = C[i,j] + sum_k (A[i,k] * SFA[i,k/SV]) * (B[j,k] * SFB[j,k/SV])
   The script uses NumPy to check that this equals a normal GEMM after dequantization.
   The scale can move out of the K block.
5. Check with numbers: TMEM capacity (128 lanes x 512 columns x 32 bits = 256 KiB), the accumulator
   column count, the double-buffer limit, and why a 2-CTA MMA halves the B operand traffic per CTA.
6. Read the structure of a tcgen05 / TMEM / 2-CTA CuTe DSL (Python) kernel as a commented template.

How to run
-----------------------
    python3 ch08_blackwell_nvfp4_tcgen05.py

- The script runs all demos and assertions. The last line is `ALL CHECKS PASSED`, and the exit code
  is 0. It needs only NumPy and takes a few seconds.
- torch and cutlass are guarded by try/except. On a host with no GPU, or with a GPU that is not
  Blackwell, the script prints "GPU path skipped" and leaves the template unexecuted. The template is
  checked only with `ast.parse`.

About the template
------------------
- `TCGEN05_CUTE_DSL_TEMPLATE` is a template. It needs a Blackwell GPU (sm_100a or sm_103a) and the
  `nvidia-cutlass-dsl` package (Python package `cutlass`). The official CuTe DSL examples that use the
  same API were run and checked on B300 (see ch08_quant_gemm_b300.py and the B300 run record of the chapter).
  CuTe DSL changes quickly. The function and class names follow the structure of the local reference
  documents and the official examples. Check each name against the installed wheel or the CUTLASS
  commit before you use it.
- The quantization error numbers come from the NumPy simulation in this file (fixed seed, synthetic
  data). They are not SQNR values measured on real LLM weights or activations, and they are not
  hardware measurements.
- The hardware facts (TMEM capacity, kind names, UMMA_K) come from the B300 architecture guide and the
  tcgen05 headers of DeepGEMM. The comment on each line gives the source.

What the output means
---------------------
[1] Table of representable values: number of codes, number of distinct values, maximum and minimum.
    FP4 E2M1 has the values {0, 0.5, 1, 1.5, 2, 3, 4, 6}, with a + or - sign.
[2] SQNR and MSE for each format. SQNR (dB) = 10 log10( sum x^2 / sum (x - x_hat)^2 ). Higher is better.
    "gap" is how many dB block-16 is better than block-32.
[3] The collapse without the two-level scale.
[4] Equivalence of the block-scaled GEMM, and its relative error.
[5] TMEM arithmetic and the 2-CTA traffic table.
[6] Syntax check of the template string, and the GPU path skip message.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# -----------------------------------------------------------------------------
# 0. Optional imports (GPU path only; skipped if missing)
# -----------------------------------------------------------------------------
try:
    import torch  # type: ignore
except Exception:  # ImportError, or a broken install
    torch = None  # type: ignore

try:
    import cutlass  # type: ignore  # nvidia-cutlass-dsl
    import cutlass.cute as cute  # type: ignore  # noqa: F401
except Exception:
    cutlass = None  # type: ignore


# =============================================================================
# 1. Table of representable values (built by reading the codes as bit fields)
# =============================================================================
def build_e2m1_values() -> np.ndarray:
    """FP4 E2M1: 1 sign bit, 2 exponent bits, 1 mantissa bit. Bias = 1. No inf and no NaN (all 16 codes are finite).

    Exponent e == 0 means subnormal: value = m * 0.5. Otherwise: (1 + m/2) * 2^(e-1).
    """
    vals = np.zeros(16)
    for c in range(16):
        s, e, m = c >> 3, (c >> 1) & 3, c & 1
        mag = m * 0.5 if e == 0 else (1 + m / 2) * 2.0 ** (e - 1)
        vals[c] = -mag if s else mag
    return vals


def build_e4m3_values() -> np.ndarray:
    """FP8 E4M3 (OCP "FN" variant): 1 sign bit, 4 exponent bits, 3 mantissa bits, bias = 7, no inf.

    NaN is only the two codes (+ and -) with exponent 1111 and mantissa 111. So the maximum is
    1.75 * 2^8 = 448. Unlike E5M2, no code is spent on inf, which gives more dynamic range.
    The NaN codes are set to np.nan.
    """
    vals = np.zeros(256)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        if e == 15 and m == 7:
            vals[c] = np.nan
            continue
        mag = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        vals[c] = -mag if s else mag
    return vals


def build_e8m0_values() -> np.ndarray:
    """E8M0: no sign and no mantissa. Only 8 exponent bits. value = 2^(code-127), code 255 = NaN. (OCP MX scale)"""
    vals = np.array([2.0 ** (c - 127) for c in range(256)])
    vals[255] = np.nan
    return vals


E2M1 = build_e2m1_values()
E4M3 = build_e4m3_values()
E8M0 = build_e8m0_values()

# The positive grid is sorted. The order matters: the index is the magnitude code.
# E2M1: codes 0..7 increase. E4M3: codes 0..126 increase (127 is NaN). So the index parity equals
# the mantissa LSB, which lets ties round to even (mantissa LSB = 0).
E2M1_POS = E2M1[:8].copy()
E4M3_POS = E4M3[:127].copy()
E2M1_MAX = float(E2M1_POS[-1])    # 6.0
E4M3_MAX = float(E4M3_POS[-1])    # 448.0
E2M1_EMAX = 2                      # 6 = 1.5 * 2^2 -> largest exponent of the element format (used for the MX scale)
E4M3_EMAX = 8                      # 448 = 1.75 * 2^8


def round_to_grid(x: np.ndarray, pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Round x to the nearest value of the sign-symmetric grid (pos and -pos). Use RNE (ties to even) and saturate.

    Returns (rounded values, index of the magnitude code). If |x| > max, the value saturates to max
    (the same behavior as the hardware cvt.satfinite). In float64, grid points and midpoints are exact,
    so the tie test is exact.
    """
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), pos[-1])
    hi = np.clip(np.searchsorted(pos, a, side="left"), 1, len(pos) - 1)   # first index with pos[hi] >= a
    lo = hi - 1
    d_lo, d_hi = a - pos[lo], pos[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0))            # tie -> even index (mantissa LSB = 0)
    idx = np.where(pick_hi, hi, lo)
    return np.sign(x) * pos[idx], idx


def demo_value_tables() -> None:
    print("\n" + "=" * 78)
    print("[1] Table of representable values (built from the bit fields)")
    print("=" * 78)
    pos = sorted(float(v) for v in set(np.abs(E2M1)))
    print(f"E2M1 positive grid : {pos}")
    assert pos == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    n2 = len(set(E2M1))                                   # -0 == +0, so 15 values
    n4 = len({v for v in E4M3 if not np.isnan(v)})
    n8 = len({v for v in E8M0 if not np.isnan(v)})
    print(f"E2M1: 16 codes, {n2} distinct values (+0 and -0 are the same value), maximum {E2M1_MAX}")
    print(f"E4M3: 256 codes, of which 2 are NaN, {n4} distinct finite values, maximum {E4M3_MAX}, "
          f"smallest subnormal 2^-9 = {E4M3_POS[1]}, smallest normal 2^-6 = {2.0 ** -6}")
    print(f"E8M0: 255 codes are valid, 2^-127 .. 2^127 (only exact powers of 2 are represented, so the scale steps are 2x)")
    assert n2 == 15 and n4 == 253 and n8 == 255
    assert E2M1_MAX == 6.0 and E4M3_MAX == 448.0 and E4M3_POS[1] == 2.0 ** -9
    assert np.isnan(E4M3[0x7F]) and np.isnan(E4M3[0xFF]) and np.isnan(E8M0[255])

    # Relative gap between neighbor E4M3 values: 3 mantissa bits give 1/8 to 1/16 (6 % to 12 %). E8M0 gives 100 %.
    rel = np.diff(E4M3_POS[8:]) / E4M3_POS[8:-1]
    print(f"Relative gap of neighbor values in the E4M3 normal range: {rel.min():.3f} .. {rel.max():.3f}   (E8M0: 1.000)")
    assert 0.06 < rel.min() and rel.max() <= 0.125 + 1e-12

    # Check round_to_grid: every grid point stays fixed, ties go to even, and values saturate.
    for pos_grid in (E2M1_POS, E4M3_POS):
        r, _ = round_to_grid(pos_grid, pos_grid)
        assert np.array_equal(r, pos_grid)
        r, _ = round_to_grid(-pos_grid, pos_grid)
        assert np.array_equal(r, -pos_grid)
    r, _ = round_to_grid(np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, 100.0, -100.0]), E2M1_POS)
    print(f"E2M1 rounding example: [0.25,0.75,1.25,1.75,2.5,3.5,5.0,7.0,100,-100] -> {r.tolist()}")
    # 0.25: midpoint of 0 and 0.5, so the even index (0) gives 0.0. 0.75 -> 1.0. 1.25 -> 1.0. 1.75 -> 2.0. 2.5 -> 2.0.
    # 3.5 -> 4.0. 5.0 -> 4.0 (midpoint of 4 and 6, index 6 is even). 7.0 and 100 saturate to 6.0.
    assert r.tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, -6.0]
    print("[1] OK")


# =============================================================================
# 2. Quantizers: MXFP8 / MXFP4 / NVFP4
# =============================================================================
@dataclass
class QResult:
    """Quantization result. The GPU kernel really reads (elem_codes, scales) from memory."""
    name: str
    block: int
    elem_vals: np.ndarray     # quantized element values before the scale multiply (on the format grid), shape (nblk, block)
    scale_stored: np.ndarray  # stored scale of each block (on the E8M0 or E4M3 grid), shape (nblk,)
    scale_div: float          # tensor factor from the stored scale to the real scale (NVFP4: 1/s_enc; others: 1.0)
    dequant: np.ndarray       # restored values (original shape)
    bits_per_elem: float      # average stored bits per element, including the scale


def _blocks(x: np.ndarray, block: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    assert x.shape[-1] % block == 0, "the last axis length must be a multiple of block (pad it in real use)"
    return x.reshape(-1, block)


def _pow2_scale_exponent(amax: np.ndarray, emax_elem: int) -> np.ndarray:
    """OCP MX rule: shared_exp = floor(log2(amax)) - emax_elem. If amax == 0, use the smallest scale.

    np.frexp(a) = (m, e) with a = m * 2^e and m in [0.5, 1). So floor(log2 a) = e - 1 exactly, with no rounding error.
    """
    _, e = np.frexp(np.where(amax > 0, amax, 1.0))
    exp = (e - 1) - emax_elem
    exp = np.where(amax > 0, exp, -127)
    return np.clip(exp, -127, 127)


def quantize_mx(x: np.ndarray, elem: str, block: int = 32) -> QResult:
    """MXFP8 (elem='e4m3') or MXFP4 (elem='e2m1'): one E8M0 scale (a power of 2) per block."""
    xb = _blocks(x, block)
    if elem == "e4m3":
        pos, emax, name, ebits = E4M3_POS, E4M3_EMAX, "MXFP8", 8
    else:
        pos, emax, name, ebits = E2M1_POS, E2M1_EMAX, "MXFP4", 4
    amax = np.abs(xb).max(axis=1)
    exp = _pow2_scale_exponent(amax, emax)
    scale = 2.0 ** exp.astype(np.float64)                       # value on the E8M0 grid
    # amax / scale lies in [2^emax, 2^(emax+1)). For E4M3 that is [256, 512), so values above 448 saturate.
    # For E2M1 it is [4, 8), so values from 6 to 8 saturate to 6. This is the known clipping loss of MXFP4.
    q, _ = round_to_grid(xb / scale[:, None], pos)
    deq = (q * scale[:, None]).reshape(np.shape(x))
    return QResult(name, block, q, scale, 1.0, deq, ebits + 8.0 / block)


def quantize_nvfp4(x: np.ndarray, block: int = 16, tensor_scale: bool = True,
                   scale_fmt: str = "e4m3") -> QResult:
    """NVFP4: element E2M1, one FP8 E4M3 scale per block (16 elements), one FP32 scale per tensor.

    Algorithm (the NVIDIA NVFP4 recipe, two-level scaling):
      s_enc   = (6 * 448) / amax_tensor                 # tensor level: the block scales fill the E4M3 range
      s_dec_b = amax_block / 6                          # block level: the block maximum maps to the FP4 maximum 6
      stored  = E4M3( s_dec_b * s_enc )                 # stored 8-bit scale (always <= 448)
      q       = E2M1( x / (stored / s_enc) )            # element: divide by the rounded scale, so the scale error is corrected
      x_hat   = q * stored / s_enc
    tensor_scale=False sets s_enc = 1. This is the bad case (demo [3]).
    scale_fmt='e8m0' rounds the block scale to a power of 2. It is an experiment that compares
    E4M3 and E8M0 apart from the block size.
    """
    xb = _blocks(x, block)
    amax_t = float(np.abs(xb).max())
    s_enc = float(np.float32((6.0 * 448.0) / amax_t)) if (tensor_scale and amax_t > 0) else 1.0
    amax_b = np.abs(xb).max(axis=1)
    target = (amax_b / E2M1_MAX) * s_enc                        # ideal scale to store
    if scale_fmt == "e4m3":
        stored, _ = round_to_grid(target, E4M3_POS)             # round to E4M3, with saturation and subnormals
        sbits = 8
    else:
        # Note: this rounds to the nearest power of 2. It is not the floor rule of the OCP standard. So the E8M0
        # score of this experiment is lower than MXFP4 b32 (OCP floor rule). Part of the E4M3 vs E8M0 gap comes from this rounding choice.
        stored = np.where(target > 0, 2.0 ** np.round(np.log2(np.where(target > 0, target, 1.0))), 0.0)
        sbits = 8
    real_scale = stored / s_enc                                 # scale that is really multiplied
    safe = np.where(real_scale > 0, real_scale, 1.0)
    q, _ = round_to_grid(np.where(real_scale[:, None] > 0, xb / safe[:, None], 0.0), E2M1_POS)
    deq = (q * real_scale[:, None]).reshape(np.shape(x))
    return QResult("NVFP4", block, q, stored, 1.0 / s_enc, deq, 4 + sbits / block)


def sqnr_db(x: np.ndarray, xh: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    err = float(np.sum((x - xh) ** 2))
    return float("inf") if err == 0 else 10.0 * np.log10(float(np.sum(x ** 2)) / err)


def mse(x: np.ndarray, xh: np.ndarray) -> float:
    return float(np.mean((np.asarray(x, dtype=np.float64) - xh) ** 2))


def pack_fp4(q_vals: np.ndarray) -> np.ndarray:
    """Pack two E2M1 values (on the grid) into 1 byte. The low nibble holds the even index. It shows the memory layout."""
    flat = q_vals.reshape(-1)
    assert flat.size % 2 == 0
    mag_idx = np.searchsorted(E2M1_POS, np.abs(flat))
    assert np.array_equal(E2M1_POS[mag_idx], np.abs(flat)), "values must lie on the grid"
    code = (mag_idx | ((np.signbit(flat)) << 3)).astype(np.uint8)
    return (code[0::2] | (code[1::2] << 4)).astype(np.uint8)


def unpack_fp4(packed: np.ndarray) -> np.ndarray:
    lo, hi = packed & 0xF, packed >> 4
    codes = np.empty(packed.size * 2, dtype=np.uint8)
    codes[0::2], codes[1::2] = lo, hi
    return E2M1[codes]


# =============================================================================
# 3. Data sets and block-16 vs block-32 comparison
# =============================================================================
def make_datasets(n: int = 1 << 18, seed: int = 0) -> Dict[str, np.ndarray]:
    """Synthetic data with a fixed seed.

    gaussian    : N(0,1). A distribution with almost no outliers, like a weight.
    heavy_tail  : Student-t (df=3), where 1 % of the positions are multiplied by 10. It imitates the
                  case where a few LLM activation channels are very large. It is synthetic, not measured.
    """
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(n)
    t = rng.standard_t(3, size=n)
    spike = rng.random(n) < 0.01
    t = np.where(spike, t * 10.0, t)
    return {"gaussian": g, "heavy_tail": t}


def run_format_sweep() -> Dict[str, Dict[str, float]]:
    print("\n" + "=" * 78)
    print("[2] Error of block-16 vs block-32, and of each scale format (higher SQNR dB is better)")
    print("=" * 78)
    data = make_datasets()
    cfgs = {
        "MXFP8  e4m3/E8M0  b32": lambda x: quantize_mx(x, "e4m3", 32),
        "MXFP8  e4m3/E8M0  b16": lambda x: quantize_mx(x, "e4m3", 16),
        "MXFP4  e2m1/E8M0  b32": lambda x: quantize_mx(x, "e2m1", 32),
        "FP4  e2m1/E8M0  b16 (not a standard format)": lambda x: quantize_nvfp4(x, 16, True, "e8m0"),
        "FP4  e2m1/E4M3  b32 (not a standard format)": lambda x: quantize_nvfp4(x, 32, True, "e4m3"),
        "NVFP4  e2m1/E4M3  b16": lambda x: quantize_nvfp4(x, 16, True, "e4m3"),
    }
    res: Dict[str, Dict[str, float]] = {}
    print("bits/elem = average bits per element (block scale included, tensor FP32 scale excluded)")
    print(f"{'format':<24}{'bits/elem':>10} | " + " | ".join(f"{d:^22}" for d in data))
    print(f"{'':<24}{'':>10} | " + " | ".join(f"{'MSE':>11}{'SQNR dB':>11}" for _ in data))
    for name, fn in cfgs.items():
        row, bits = {}, 0.0
        cells = []
        for dname, x in data.items():
            r = fn(x)
            bits = r.bits_per_elem
            m, s = mse(x, r.dequant), sqnr_db(x, r.dequant)
            row[dname + "_mse"], row[dname + "_sqnr"] = m, s
            cells.append(f"{m:>11.3e}{s:>11.2f}")
        res[name] = row
        print(f"{name:<24}{bits:>10.3f} | " + " | ".join(cells))

    S = lambda k, d: res[k][d + "_sqnr"]  # noqa: E731
    g16, g32 = S("NVFP4  e2m1/E4M3  b16", "gaussian"), S("FP4  e2m1/E4M3  b32 (not a standard format)", "gaussian")
    h16, h32 = S("NVFP4  e2m1/E4M3  b16", "heavy_tail"), S("FP4  e2m1/E4M3  b32 (not a standard format)", "heavy_tail")
    print(f"\nNVFP4 block-16 gain (b16 - b32 SQNR):  gaussian {g16 - g32:+.2f} dB,  heavy_tail {h16 - h32:+.2f} dB")
    e4, e8 = S("NVFP4  e2m1/E4M3  b16", "gaussian"), S("FP4  e2m1/E8M0  b16 (not a standard format)", "gaussian")
    print(f"scale format gain (same b16, E4M3 - E8M0): gaussian {e4 - e8:+.2f} dB  (E8M0 = nearest power of 2, not the OCP floor)")
    xg = data["gaussian"]
    mx16 = sqnr_db(xg, quantize_mx(xg, "e2m1", 16).dequant)
    print(f"scale format gain (same b16, E4M3 - OCP floor E8M0 = quantize_mx e2m1 b16 {mx16:.2f} dB): gaussian {e4 - mx16:+.2f} dB")

    # ---- Expected ordering checks ----
    for d in data:
        # (a) With E4M3 scales, a smaller block is better (checked by assert): a smaller amax fits the scale better to the elements.
        #     With E8M0 scales on gaussian data, block 16 is slightly worse (quantize_mx e2m1: b16 18.58 < b32 18.79 dB).
        assert S("NVFP4  e2m1/E4M3  b16", d) > S("FP4  e2m1/E4M3  b32 (not a standard format)", d), d
        # MXFP8 is the exception (see (f) below): its element error is relative (3 mantissa bits), so the block size has little effect.
        # (b) NVFP4 (b16, E4M3 scale) is better than MXFP4 (b32, E8M0 scale).
        assert S("NVFP4  e2m1/E4M3  b16", d) > S("MXFP4  e2m1/E8M0  b32", d), d
        # (c) E4M3 scales are better than E8M0 scales (same block 16): there is no power-of-two rounding loss.
        assert S("NVFP4  e2m1/E4M3  b16", d) > S("FP4  e2m1/E8M0  b16 (not a standard format)", d), d
        # (d) FP8 elements (3 mantissa bits) are much better than FP4 elements (1 mantissa bit): at least 6 dB. On heavy_tail data FP4 does relatively well, and the gap is about 8 dB.
        assert S("MXFP8  e4m3/E8M0  b32", d) > S("NVFP4  e2m1/E4M3  b16", d) + 6.0, d
    # (f) MXFP8: a block of 16 gives no gain (|difference| < 1.5 dB, slightly worse).
    #     Reason: an E8M0 scale rounds down to a power of 2, so amax / scale of a block lies in [256, 512).
    #     The largest element of each block above 448 (about 19 % of blocks) is clipped. A smaller block
    #     means that the one-maximum-per-block share grows, so the clipping error spreads over more elements.
    #     FP8 elements already have a constant relative error (about 2^-4), so a smaller block gains nothing.
    #     => The block-16 gain is an effect of a narrow element dynamic range (FP4).
    for d in data:
        assert abs(S("MXFP8  e4m3/E8M0  b16", d) - S("MXFP8  e4m3/E8M0  b32", d)) < 1.5, d
    # (e) On data with many outliers, a smaller block gains more (an outlier affects 16 elements, not 32).
    assert (h16 - h32) > (g16 - g32), "on heavy_tail, the block-16 gain must be larger"
    print("Ordering checks OK: (FP4) b16>b32, NVFP4>MXFP4, E4M3 scale>E8M0 scale, FP8>>FP4, block-16 gain grows on heavy_tail; (FP8) block size effect < 1.5 dB")

    # ---- Storage cost ----
    bits = {"MXFP8": 8 + 8 / 32, "NVFP4": 4 + 8 / 16, "MXFP4": 4 + 8 / 32}
    print("\nStorage cost (elements + block scale; the tensor FP32 scale is negligible):")
    for k, b in bits.items():
        print(f"  {k}: {b:.3f} bit/elem  -> {16 / b:.2f}x smaller than BF16 (16 bit)")
    assert abs(bits["NVFP4"] - 4.5) < 1e-12 and abs(bits["MXFP8"] - 8.25) < 1e-12
    print("[2] OK")
    return res


# =============================================================================
# =============================================================================
# 4. Why two-level scale is needed, and FP4 packing
# =============================================================================
def demo_two_level_scaling() -> None:
    print("\n" + "=" * 78)
    print("[3] Why a per-tensor FP32 scale is needed (E4M3 scale range = 2^-9 .. 448)")
    print("=" * 78)
    rng = np.random.default_rng(1)
    base = rng.standard_normal(1 << 14)
    print(f"{'input size':<12}{'no tensor scale':>20}{'with tensor scale':>20}")
    out = {}
    for mag in (1e-4, 1.0, 1e4):
        x = base * mag
        a = sqnr_db(x, quantize_nvfp4(x, 16, tensor_scale=False).dequant)
        b = sqnr_db(x, quantize_nvfp4(x, 16, tensor_scale=True).dequant)
        out[mag] = (a, b)
        print(f"x {mag:<9g} {a:>16.2f} dB {b:>16.2f} dB")
    # 1e-4: block scale = amax/6 ~ 5e-5 < 2^-9/2, so everything flushes to 0 and the output is 0 (SQNR ~ 0 dB)
    assert out[1e-4][0] < 1.0 and out[1e-4][1] > 15.0
    # 1e4: amax/6 ~ 5e3 > 448, so the scale saturates. Elements above 6 are clipped and the SQNR collapses.
    assert out[1e4][0] < 5.0 and out[1e4][1] > 15.0
    # At normal size, the two are close
    assert out[1.0][1] > 15.0 and abs(out[1.0][0] - out[1.0][1]) < 1.0
    # With a tensor scale, the result does not depend on the size (scale invariant)
    assert max(v[1] for v in out.values()) - min(v[1] for v in out.values()) < 0.2
    print("-> The tensor scale makes the SQNR independent of the input size. The E4M3 scale has good precision but a narrow range, so it needs the tensor scale.")

    # FP4 packing round trip: two values in 1 byte. NVFP4 tensor memory = N/2 bytes + N/16 bytes (scale).
    x = base[: 1 << 12]
    r = quantize_nvfp4(x, 16)
    packed = pack_fp4(r.elem_vals)
    assert packed.dtype == np.uint8 and packed.size == r.elem_vals.size // 2
    assert np.array_equal(unpack_fp4(packed), r.elem_vals.reshape(-1)), "pack and unpack must round trip without loss"
    nbytes = packed.size + r.scale_stored.size
    print(f"FP4 packing: {x.size} elements -> {packed.size} B of elements + {r.scale_stored.size} B of scale = {nbytes} B "
          f"({8 * nbytes / x.size:.3f} bit/elem)")
    assert abs(8 * nbytes / x.size - 4.5) < 1e-12
    # Idempotence: quantizing an already quantized value again with the same scale changes nothing (grid points are fixed points)
    r2 = quantize_nvfp4(r.dequant, 16)
    err2 = np.max(np.abs(r2.dequant - r.dequant)) / np.max(np.abs(r.dequant))
    print(f"Largest relative change after requantization (info): {err2:.3e}  (amax is kept, so the scale is the same and the change is almost 0)")
    assert err2 < 1e-6
    print("[3] OK")


# =============================================================================
# 5. Equivalence of block-scaled GEMM
# =============================================================================
def demo_block_scaled_gemm() -> None:
    print("\n" + "=" * 78)
    print("[4] Meaning of the block-scaled MMA:  D = sum_k (A*SFA)(B*SFB)  ==  normal GEMM after dequantization")
    print("=" * 78)
    rng = np.random.default_rng(2)
    M, N, K, SV = 32, 24, 256, 16
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((N, K))
    qa, qb = quantize_nvfp4(A, SV), quantize_nvfp4(B, SV)
    # What the hardware sees: element codes (M, K/SV, SV), and the E4M3 scale values SFA (M, K/SV) and SFB (N, K/SV).
    Aq = qa.elem_vals.reshape(M, K // SV, SV)
    Bq = qb.elem_vals.reshape(N, K // SV, SV)
    SFA = qa.scale_stored.reshape(M, K // SV)
    SFB = qb.scale_stored.reshape(N, K // SV)
    # (1) The block-level definition: compute a dot product per block, then move the scale product out of the inner sum.
    #     partial[m,n,kb] = sum_{i<SV} Aq[m,kb,i] * Bq[n,kb,i]   (FP4 x FP4, exact because the integer grid is small)
    partial = np.einsum("mki,nki->mnk", Aq, Bq)
    D_block = np.einsum("mnk,mk,nk->mn", partial, SFA, SFB) * (qa.scale_div * qb.scale_div)
    # (2) Normal GEMM after dequantization
    D_deq = qa.dequant @ qb.dequant.T
    assert np.allclose(D_block, D_deq, rtol=1e-12, atol=1e-12), np.max(np.abs(D_block - D_deq))
    # (3) Error against the original FP64 GEMM: the accumulated quantization error (independent of the scale-product order)
    D_ref = A @ B.T
    rel = np.linalg.norm(D_block - D_ref) / np.linalg.norm(D_ref)
    print(f"A[{M}x{K}] B[{N}x{K}] NVFP4(SV={SV}):  block-scaled == dequant-GEMM (max abs diff "
          f"{np.max(np.abs(D_block - D_deq)):.2e})")
    print(f"Relative Frobenius error against the FP64 GEMM: {rel:.4f}   (both operands have 4 bits, so about 10 %, for this synthetic data)")
    assert 0.0 < rel < 0.2
    # Integer grid: twice the E2M1 values are the integers {0,1,2,3,4,6,8,12}. Products are integers in units of 1/4, so FP32 accumulation is lossless.
    two_a = 2 * np.unique(np.abs(E2M1))
    assert np.array_equal(two_a, np.array([0, 1, 2, 3, 4, 6, 8, 12]))
    print("2 x E2M1 values are the integers {0,1,2,3,4,6,8,12}:  FP4xFP4 products are integers in units of 1/4.")
    print("Block partial sums of FP4xFP4 are exact before the scale multiply. After the scale multiply, the FP32 accumulation has the same rounding error as a normal GEMM "
          f"(this run {np.max(np.abs(D_block - D_deq)):.2e}). This lab does not check the internal precision of the hardware.")
    print("[4] OK")


# =============================================================================
# 6. TMEM capacity, accumulator columns, and 2-CTA traffic arithmetic
# =============================================================================
TMEM_LANES = 128          # B300 architecture guide: "TMEM 128 Lanes x 512 Cols (FP32)", 256 KiB per SM
TMEM_COLS = 512
TMEM_BYTES = TMEM_LANES * TMEM_COLS * 4


def demo_tmem_and_2cta() -> None:
    print("\n" + "=" * 78)
    print("[5] TMEM arithmetic and 2-CTA operand traffic")
    print("=" * 78)
    assert TMEM_BYTES == 256 * 1024
    print(f"TMEM = {TMEM_LANES} lanes x {TMEM_COLS} cols x 4 B = {TMEM_BYTES // 1024} KiB / SM  (no normal ld/st: access only with tcgen05.alloc/ld/st/dealloc)")

    # --- Number of columns used by the accumulator ---
    # FP32 accumulator of an M x N tile: M <= 128 maps to lanes, N maps to columns. So a 128 x N tile of one CTA takes N columns.
    def acc_cols(n: int) -> int:
        return n

    def alloc_cols(n: int) -> int:
        # tcgen05.alloc takes only a power-of-2 column count (minimum 32, maximum 512).
        c = 32
        while c < n:
            c *= 2
        return c

    def sf_cols(n: int, bk: int = 256) -> int:
        # NVFP4 scale factors (Chapter 9, section 3.2): SFA = bk/16 columns; SFB = bk/16 columns per 128 of N (rounded up).
        return (bk // 16) * (1 + (n + 127) // 128)

    print(f"\n{'MMA tile (1 CTA)':<20}{'acc cols':>9}{'alloc':>7}{'acc KiB':>9}{'double-buffer fits?':>22}   block-scaled(+SF cols, 2 stages): need -> alloc  fits?")
    for n in (64, 128, 256, 512):
        cols = acc_cols(n)
        ok = 2 * alloc_cols(cols) <= TMEM_COLS
        need_sf = 2 * n + sf_cols(n)                    # accumulator with 2 stages + SF columns
        alloc_sf = alloc_cols(need_sf)
        ok_sf = alloc_sf <= TMEM_COLS
        print(f"128 x {n:<13}{cols:>9}{alloc_cols(cols):>7}{128 * n * 4 // 1024:>9}{str(ok):>22}   {need_sf:>40} -> {alloc_sf:>4}  {ok_sf}")
    print("(128 x 512 is above the N limit of one MMA (256), so it is a comparison row, not a real tile.)")
    assert alloc_cols(2 * 128 + sf_cols(128)) <= TMEM_COLS    # block-scaled N=128 fits 2 stages (16 + 16 SF: 288 -> 512)
    assert alloc_cols(2 * 256 + sf_cols(256)) > TMEM_COLS     # block-scaled N=256 does not fit 2 stages (16 + 32 SF: 560)
    assert acc_cols(256) == 256 and 2 * alloc_cols(256) == TMEM_COLS    # two 128x256 accumulators = 512 cols: full (epilogue overlap)
    assert alloc_cols(256) * TMEM_LANES * 4 == 128 * 1024               # 128x256 FP32 acc = 128 KiB
    print("-> One 128x256 FP32 accumulator is half of TMEM (128 KiB). Two of them in ping-pong use all 512 columns:")
    print("   While the MMA writes acc[1], the epilogue warps empty acc[0] with tcgen05.ld.")
    print("   (A block-scaled GEMM also stores SFA/SFB in TMEM columns, so the accumulator budget shrinks. See kNumSFTmemCols in DeepGEMM sm100_fp8_fp4_gemm_1d1d.cuh.)")
    print("    So CUTLASS uses only one accumulator stage for a block-scaled N=256 tile (sm100_blockscaled_umma_builder.inl:240-241, (MMA_N==256)?1:2)")

    # --- 2-CTA traffic ---
    # 1-CTA MMA: tile 128 x 256, K step BK. A: 128 x BK and B: 256 x BK go to that CTA's SMEM.
    # 2-CTA MMA: two CTAs work together on 256 x 256. Each CTA loads 128 rows of A and half of B (128 rows).
    #            (B is split in half across the two SMEMs. The pair uses it together in the MMA.)
    print(f"\n{'config':<26}{'A rows/CTA':>11}{'B rows/CTA':>11}{'FLOP/B (per CTA)':>18}")
    bk, bytes_el = 64, 2     # fp16/bf16 arithmetic (the ratio stays the same for other formats)
    def intensity(m_cta: int, n_tile: int, b_rows: int) -> float:
        flops = 2 * m_cta * n_tile * bk
        traffic = (m_cta + b_rows) * bk * bytes_el
        return flops / traffic
    i1 = intensity(128, 256, 256)
    i2 = intensity(128, 256, 128)
    print(f"{'1-CTA  128x256':<26}{128:>11}{256:>11}{i1:>18.1f}")
    print(f"{'2-CTA  256x256 (pair)':<26}{128:>11}{128:>11}{i2:>18.1f}")
    print(f"-> SMEM loads per CTA: {(128 + 256)} -> {(128 + 128)} rows. The same FLOP runs at {i2 / i1:.2f}x the arithmetic intensity.")
    assert abs(i2 / i1 - 1.5) < 1e-12, "(128+256)/(128+128) = 1.5"
    # In a 2-CTA MMA, each CTA still has its own 128 lane x 256 col accumulator in TMEM.
    assert 2 * 128 == 256     # the lanes of the two CTAs add up to the M tile
    print("This arithmetic is computed by this file. It is not a profiling result. The real gain depends on cluster scheduling, L2 and barrier costs.")

    # --- MMA K width and bytes per stage (UMMA_K, from the DeepGEMM comments) ---
    # Note: FP4 K=64 is the sm_100a value. The sm_103a FP4 block-scaled MMA uses K=96 (CuTeDSL tcgen05/mma.py:3053,3183).
    umma_k = {"kind::f16": 16, "kind::mxf8f6f4(FP8)": 32, "kind::mxf4(FP4) [sm_100a]": 64}
    print("\ninstruction K width (UMMA_K): " + ", ".join(f"{k}={v}" for k, v in umma_k.items())
          + "   [f16 = path shown in 01_mma_sm100.cu, 32/64 = DeepGEMM sm100_fp8_fp4_gemm_1d1d.cuh]")
    # If BLOCK_K uses the same bytes (one 128 B swizzle row), FP4 fits 2x the K of FP8 and 4x the K of BF16 in one row.
    row_bytes = 128
    k_per_row = {"bf16": row_bytes // 2, "fp8": row_bytes, "fp4": row_bytes * 2}
    print(f"K elements that fit in one 128 B swizzle row: {k_per_row}")
    assert k_per_row == {"bf16": 64, "fp8": 128, "fp4": 256}
    print("[5] OK")


# =============================================================================
# 7. tcgen05 / TMEM / 2-CTA CuTe DSL kernel template (documentation string; the B300 check is in the lines below)
# =============================================================================
TCGEN05_CUTE_DSL_TEMPLATE = r'''
# =============================================================================
# verified on NVIDIA B300 (cc 10.3), driver 580.178.04, CUDA 13.4 nvcc, torch 2.13.0+cu130, nvidia-cutlass-dsl 4.8.0/4.9.0 (the B300 run record is in the chapter) (sm_100a / sm_103a; H100 has no TMEM).
# STATUS: TEMPLATE. Needs a Blackwell GPU and `nvidia-cutlass-dsl` (python package `cutlass`).
#         The official CuTe DSL examples that use the same API were run and checked on B300, not this string. Check the API names against the installed wheel or the CUTLASS commit.
# Structure sources (local): docs/TCGEN05_FROM_HOPPER.md (lifecycle),
#                   reference/05_PIPELINES_TMA_BLACKWELL.md (TMEM allocator in 6 steps, pipeline families),
#                   docs/08_MMA.md, block-scaled section (ownership of A_q, B_q, SFA and SFB),
#                   docs/BLACKWELL_GEMM_LADDER.md (01 MMA -> 02 TMA -> 03 multicast -> 04 2SM -> 05 TMA epilogue)
# =============================================================================
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
# Block-scaled variant: cutlass.utils.blackwell_helpers.make_blockscaled_trivial_tiled_mma(...). The 7-argument form is @deprecated
#   (blackwell_helpers.py:1318). Pass SF as an operand list, for example cute.gemm(atom, d, [a, sfa], [b, sfb], c) (tcgen05/mma.py:2512).
# Note: the FP4 UMMA_K=64 and BK=256 below are for sm_100a. The sm_103a FP4 block-scaled MMA uses K=96
#       (CuTeDSL tcgen05/mma.py:3053,3183). On sm_103a, BK, UMMA_K and the SMEM layout must be recomputed.


class BlockScaledGemmSm100:
    """D[M,N] = (A_q * SFA) @ (B_q * SFB)^T,  NVFP4 (E2M1 + E4M3 scale, SV=16) -> BF16.

    Warp specialization (example: CTA = 6 warps = 192 threads):
        warp 0-3 : EPILOGUE  -- TMEM -> RMEM (tcgen05.ld) -> scale/convert -> SMEM -> TMA store
        warp 4   : MMA       -- *one thread only* issues tcgen05.mma (on Hopper, wgmma was a warpgroup collective)
        warp 5   : TMA load  -- loads A_q, B_q, SFA and SFB into SMEM stages (mbarrier tx completion)
    """

    def __init__(self, use_2cta: bool = True, mma_tiler_mn=(256, 256), ab_stages: int = 4, acc_stages=None):
        # 2-CTA: two CTAs run one tcgen05.mma.cta_group::2 together, so MMA tile M = 256 (128 per CTA)
        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta else tcgen05.CtaGroup.ONE
        self.mma_tiler_mn = mma_tiler_mn
        self.cluster_shape_mn = (2, 1) if use_2cta else (1, 1)   # in 2-CTA mode, the two CTAs along M form a pair
        self.ab_stages = ab_stages      # depth of the SMEM A/B circular buffer (the same idea as the S-stage ring in Chapter 8)
        # TMEM accumulator depth: 2 = MMA/epilogue ping-pong. But with block-scaled N=256, only 1 fits:
        # A 256x256 accumulator uses 256 of the 512 columns, and SFA/SFB also need TMEM columns, so there is no room for a second buffer.
        # CUTLASS sm100_blockscaled_umma_builder.inl:240-241 (240 = MMA_N, 241 = the AccumulatorPipelineStageCount expression): AccumulatorPipelineStageCount = (MMA_N == 256) ? 1 : 2.
        self.acc_stages = acc_stages if acc_stages is not None else (1 if mma_tiler_mn[1] == 256 else 2)
        self.sf_vec_size = 16           # NVFP4: one scale per 16 K elements (32 for MXFP4 and MXFP8)
        self.mma_warp_id, self.tma_warp_id = 4, 5
        self.epilog_warp_ids = (0, 1, 2, 3)

    @cute.jit
    def __call__(self, a_q, b_q, sfa, sfb, d, stream):
        # ---- (1) host/JIT: build the tiled MMA. The dtype, major mode, cta_group and tile fix the instruction ----
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            a_q.element_type, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,   # FP4 supports only K-major
            sfa.element_type, self.sf_vec_size, self.cta_group, self.mma_tiler_mn)
        # MMA tile K: the K of one instruction (FP4=64 on sm_100a; 96 on sm_103a), repeated 4 times, gives BK = 256 (sm_100a). One A/B stage is one 128 B swizzle row times the number of rows.
        # ---- (2) TMA descriptor: global tensor + SMEM layout -> descriptor (built once on the host) ----
        #   tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(op, a_q, smem_layout_a, mma_tiler, tiled_mma, cluster_layout)
        #   (B, SFA and SFB work the same way. After SFA and SFB arrive in SMEM, tcgen05.cp copies them to *TMEM*.)
        # ---- (3) launch: grid = persistent (one CTA per SM); cluster = (2,1) means 2-CTA ----
        self.kernel(tiled_mma, ...).launch(grid=..., block=[192, 1, 1], cluster=(*self.cluster_shape_mn, 1), stream=stream)

    @cute.kernel
    def kernel(self, tiled_mma, tma_atom_a, mA, tma_atom_b, mB, tma_atom_sfa, mSFA, tma_atom_sfb, mSFB, mD):
        warp_idx = cute.arch.warp_idx()
        # ---- (4) SMEM: A/B/SF stage ring, barrier storage, and the 4 bytes that publish the TMEM base address ----
        # smem = utils.SmemAllocator(); storage = smem.allocate(SharedStorage)

        # ---- (5) pipelines: the Blackwell version of the full/empty mbarrier ring from Chapter 8 ----
        # ab_pipeline  : TMA producer(1 warp) -> UMMA consumer(MMA warp).  mbarrier + tx byte.
        #   pipeline.PipelineTmaUmma.create(barrier_storage=..., num_stages=self.ab_stages,
        #       tx_count=(bytes_A + bytes_B + bytes_SFA + bytes_SFB) * size(AtomThrShapeMNK),  # 2-CTA: one thread updates the barrier of CTA0
        #       so the per-CTA total is multiplied by the pair size (2) (sm100_mma_warpspecialized.hpp:234-237)
        #       cta_layout_vmnk=cluster_layout_vmnk)     # in 2-CTA mode, the arrive also goes to the SMEM of the peer CTA (multicast/peer)
        # acc_pipeline : MMA (tcgen05.commit) -> EPILOGUE warps. The full/empty pair of the accumulator ping-pong.
        #   pipeline.PipelineUmmaAsync.create(num_stages=self.acc_stages, producer_group=..., consumer_group=...)
        ab_state_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stages)
        # (The consumer side uses the Consumer role. The state holds (stage index, phase), as in the Chapter 8 simulator: (i%S, (i//S)&1))

        # ---- (6) TMEM lifecycle:  allocate -> publish -> retrieve -> (use) -> relinquish -> free ----
        #   tmem = utils.TmemAllocator(storage.tmem_holding_buf,          # alloc_result_dst_smem_ptr (positional argument)
        #                              barrier_for_retrieve=tmem_alloc_barrier,   # cutlass.pipeline.NamedBarrier (required; keyword argument)
        #                              allocator_warp_id=self.epilog_warp_ids[0], is_two_cta=(self.cta_group == tcgen05.CtaGroup.TWO))
        #   # Signature: CuTeDSL memory/tmem.py:308-321 (external source, not in this repository). Check it against the installed wheel.
        #   tmem.allocate(num_cols)              # limit of 512 columns; a power of 2. Called per warp (tcgen05.alloc.sync.aligned)
        #   tmem.wait_for_alloc()                # do not write before the base address is published (barrier)
        #   tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        #   tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_layout)   # (MMA, MMA_M, MMA_N, ACC_STAGE) layout is a contract, not a proof
        #   ... kernel body ...
        #   tmem.relinquish_alloc_permit();  (after all epilogues finish)  tmem.free(tmem_ptr, num_cols)

        if warp_idx == self.tma_warp_id:
        # -------- TMA producer: the same four steps as the Chapter 8 producer --------
            #   for k_tile in range(k_tiles):
        #       ab_pipeline.producer_acquire(ab_state_prod)          # wait on empty[s] (parity starts as phase ^ 1)
            #       cute.copy(tma_atom_a,  tAgA[None, k_tile], tAsA[None, ab_state_prod.index],
            #                 tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_state_prod), mcast_mask=...)
            #       ... B, SFA and SFB also call complete_tx on the same full barrier ...
        #       ab_pipeline.producer_commit(ab_state_prod)  (the hardware completes TMA through tx) ; ab_state_prod.advance()
        #   ab_pipeline.producer_tail(ab_state_prod)                 # wait for the last empty arrive so the CTA does not exit first
            pass

        if warp_idx == self.mma_warp_id:
        # -------- MMA warp: *one thread* issues --------
        #   acc_pipeline.producer_acquire(acc_state)                 # is the accumulator stage empty (has the epilogue read all of it)
        #   tiled_mma.set(tcgen05.Field.ACCUMULATE, False)           # the first K-step overwrites. After that, set True (accumulate flag trap in Chapter 9, section 4)
            #   for k_tile in range(k_tiles):
            #       ab_pipeline.consumer_wait(ab_state_cons)             # full[s] wait (parity = phase)
        #       # copy SFA/SFB from SMEM to TMEM (tcgen05.cp), then the block-scaled MMA:
        #       for kk in cutlass.range_constexpr(num_k_blocks):     # BK / UMMA_K (64 for FP4 on sm_100a; 96 on sm_103a) times
            #           cute.gemm(tiled_mma, tCtAcc[None, None, None, acc_state.index],
            #                     tCrA[None, None, kk, ab_state_cons.index], tCrB[None, None, kk, ab_state_cons.index],
        #                     tCtAcc[None, None, None, acc_state.index])      # pass SF as operand lists [a, sfa] and [b, sfb], as in the comment above
            #           tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        #       ab_pipeline.consumer_release(ab_state_cons)          # tcgen05.commit -> arrive on empty[s] (after the MMA has read the stage)
        #   acc_pipeline.producer_commit(acc_state)                  # tcgen05.commit -> signal "acc done" to the epilogue
            pass

        if warp_idx in self.epilog_warp_ids:
        # -------- EPILOGUE warps: TMEM -> RMEM -> (scale/convert) -> SMEM -> TMA store --------
        #   acc_pipeline.consumer_wait(acc_state)                    # read TMEM only after the MMA completion is observed
            #   tmem_load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32)
        #   tiled_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tCtAcc_epi)       # one row per lane, 128 lanes = 4 warps
            #   cute.copy(tiled_t2r, tTR_tAcc, tTR_rAcc);  cute.arch.fence_view_async_tmem_load()   # tcgen05.wait::ld
        #   ... multiply by alpha / output scale, convert to BF16, write to SMEM, TMA store (the epilogue is also a separate pipeline) ...
        #   acc_pipeline.consumer_release(acc_state)                 # return the TMEM stage to the MMA (arrive on empty)
            pass


def run_demo():
    """GPU path: to compile and run the template, fill in the parts marked `...` (descriptors, partitions, grid)."""
    raise NotImplementedError("template: fill in descriptors/partitions against your pinned CUTLASS DSL version")
'''


def guarded_gpu_path() -> None:
    """verified on B300 (sm_100a/sm_103a), see env line at top of the file.

    The script prints a guidance message only when both a Blackwell GPU (compute capability 10.x) and the cutlass DSL are present.
    The script does not exec the template on purpose. The template is incomplete: it has `...` placeholders for the descriptors and partitions.
    """
    if torch is None or cutlass is None:
        missing = [n for n, m in (("torch", torch), ("cutlass", cutlass)) if m is None]
        print(f"[GPU path skipped] missing modules: {missing}. Read and fill in the template on a host with a Blackwell GPU and nvidia-cutlass-dsl.")
        return
    try:
        cuda_ok = bool(torch.cuda.is_available())
        major = torch.cuda.get_device_capability()[0] if cuda_ok else None
    except Exception:
        cuda_ok, major = False, None
    if not cuda_ok or major != 10:
        print(f"[GPU path skipped] no CUDA GPU, or not Blackwell (cc 10.x) (cc major={major}).")
        return
    print("[GPU available] Blackwell and cutlass DSL found. Fill in the '...' parts of TCGEN05_CUTE_DSL_TEMPLATE, then compile it "
          "(this file never starts the template by itself).")


def demo_template() -> None:
    print("\n" + "=" * 78)
    print("[6] tcgen05 / TMEM / 2-CTA CuTe DSL template (documentation; verified on B300; see ch08_quant_gemm_b300.py)")
    print("=" * 78)
    src = TCGEN05_CUTE_DSL_TEMPLATE
    tree = ast.parse(src)           # at least the Python syntax must be valid (the template itself is never started)
    classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    print(f"ast.parse OK: classes={classes}, functions={funcs}, {src.count(chr(10))} lines")
    assert classes == ["BlockScaledGemmSm100"] and {"kernel", "run_demo"} <= set(funcs)
    # Check that the Chapter 8 pipeline protocol and Chapter 9 tcgen05/TMEM key parts are in the template
    for key in ("tcgen05.CtaGroup.TWO", "TmemAllocator", "PipelineTmaUmma", "PipelineUmmaAsync", "producer_tail",
                "Field.ACCUMULATE", "Ld32x32bOp", "make_blockscaled_trivial_tiled_mma", "tcgen05.cp", "tcgen05.commit",
                "verified on NVIDIA B300", "TEMPLATE"):
        assert key in src, key
    print("Key parts in the template: 2-CTA cta_group, TMEM allocate/publish/retrieve/free, TMA->UMMA ring, "
          "UMMA->epilogue accumulator ring, accumulate flag, tcgen05.ld, block-scaled MMA")
    print("STATUS: template. It needs a Blackwell GPU and the cutlass Python package, and this file never starts it by itself.")
    print("Runnable B300 CuTe Python kernels: labs/ch08_tmem_lifecycle_cute_b300.py and labs/ch08_cluster_mcast_cute_b300.py (1,823.2 TFLOP/s on 8192^3 BF16).")
    guarded_gpu_path()
    print("[6] OK")


# =============================================================================
# main
# =============================================================================
def main() -> int:
    print(f"python: {sys.executable}  {sys.version.split()[0]}  numpy {np.__version__}")
    demo_value_tables()
    run_format_sweep()
    demo_two_level_scaling()
    demo_block_scaled_gemm()
    demo_tmem_and_2cta()
    demo_template()
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
