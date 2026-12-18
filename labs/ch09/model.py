#!/usr/bin/env python3
"""Model block-scaled GEMM and tensor memory budgets with NumPy.

Run python3 labs/ch09/model.py. Build the E2M1, E4M3 and E8M0 grids from
their bit fields. Compare block sizes, tensor scales and block scales on
synthetic inputs, then check that applying a scale to each partial product
agrees with multiplying the dequantized inputs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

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
    Set tensor_scale=False to use s_enc = 1 as in demo [3].
    The optional 'e8m0' mode rounds the scale to a power of two for a
    comparison with E4M3 at the same block size.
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
        # Round the logarithm to the nearest integer for this comparison.
        # The OCP MX rule in quantize_mx uses the floor of the logarithm of amax.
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
    heavy_tail  : Student-t with three degrees of freedom. Amplify a random 1% of values
                  by ten to model outliers in activation channels.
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
        # Check these inequalities only for the fixed synthetic inputs above.
        # For a narrower block, each outlier can affect fewer elements.
        assert S("NVFP4  e2m1/E4M3  b16", d) > S("FP4  e2m1/E4M3  b32 (not a standard format)", d), d
        # MXFP8 is the exception (see (f) below): its element error is relative (3 mantissa bits), so the block size has little effect.
        # (b) NVFP4 (b16, E4M3 scale) is better than MXFP4 (b32, E8M0 scale).
        assert S("NVFP4  e2m1/E4M3  b16", d) > S("MXFP4  e2m1/E8M0  b32", d), d
        # (c) E4M3 scales are better than E8M0 scales (same block 16): there is no power-of-two rounding loss.
        assert S("NVFP4  e2m1/E4M3  b16", d) > S("FP4  e2m1/E8M0  b16 (not a standard format)", d), d
        # Compare FP8 and FP4 with a 6 dB margin for this data set.
        assert S("MXFP8  e4m3/E8M0  b32", d) > S("NVFP4  e2m1/E4M3  b16", d) + 6.0, d
    # (f) MXFP8: a block of 16 gives no gain (|difference| < 1.5 dB, slightly worse).
    #     Reason: an E8M0 scale rounds down to a power of 2, so amax / scale of a block lies in [256, 512).
    #     An element above 448 after scaling clips. A smaller block
    #     contains fewer elements per maximum, increasing the effect of clipping.
    #     The additional E4M3 mantissa bits limit the rounding error for normal values.
    #     This test checks the effect of block size on the same synthetic inputs.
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
    print(f"Relative Frobenius error against the original FP64 GEMM: {rel:.4f}")
    assert 0.0 < rel < 0.2
    # Twice any E2M1 value is an integer. Sums of 16 products fit exactly in FP32.
    two_a = 2 * np.unique(np.abs(E2M1))
    assert np.array_equal(two_a, np.array([0, 1, 2, 3, 4, 6, 8, 12]))
    print("Twice the magnitudes on the E2M1 grid:", two_a)
    print("Before scaling, the block partial sums are exact multiples of 1/4.")
    print("This model uses FP64 arithmetic for the scaled sums and both reference products.")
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
        # At 16 elements per scale, SFA needs bk/16 columns and SFB needs bk/16 per 128 output columns.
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
    print("   Block-scaled GEMM also needs TMEM columns for SFA and SFB.")
    print("   For N=256, adding scales to two stages would exceed the 512-column budget.")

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
    print("The change in FLOP/B counts staged bytes. Runtime also depends on scheduling, L2 and barrier costs.")

    # --- MMA instruction depth and bytes per stage ---
    # SM103 also supports a depth of 96 for block-scaled FP4 MMA.
    umma_k = {"kind::f16": 16, "kind::mxf8f6f4(FP8)": 32, "kind::mxf4(FP4) [sm_100a]": 64, "kind::mxf4(FP4) [sm_103a]": 96}
    print("\ninstruction K width (UMMA_K): " + ", ".join(f"{k}={v}" for k, v in umma_k.items()))
    # If BLOCK_K uses the same bytes (one 128 B swizzle row), FP4 fits 2x the K of FP8 and 4x the K of BF16 in one row.
    row_bytes = 128
    k_per_row = {"bf16": row_bytes // 2, "fp8": row_bytes, "fp4": row_bytes * 2}
    print(f"K elements that fit in one 128 B swizzle row: {k_per_row}")
    assert k_per_row == {"bf16": 64, "fp8": 128, "fp4": 256}
    print("[5] OK")


def main() -> int:
    print(f"python: {sys.executable}  {sys.version.split()[0]}  numpy {np.__version__}")
    demo_value_tables()
    run_format_sweep()
    demo_two_level_scaling()
    demo_block_scaled_gemm()
    demo_tmem_and_2cta()
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
