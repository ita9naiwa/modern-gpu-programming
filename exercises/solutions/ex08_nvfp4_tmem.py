# -*- coding: utf-8 -*-
"""ex08: Hand calculations for MXFP8/NVFP4 quantization, TMEM size, and WGMMA vs tcgen05 (solution module, Python + NumPy).

Problem file: `exercises/problems/ex08_nvfp4_tmem.md`. It covers only the numeric rules, on the CPU (no GPU is used).
"""
import math

import numpy as np

# ---------------------------------------------------------------------------------------
# Problem 1. The E2M1 value grid and rounding
# ---------------------------------------------------------------------------------------
# E2M1 = 1 sign bit + 2 exponent bits + 1 mantissa bit. Bias = 1.
#   Code 000 gives 0. Code 001 gives 0.5 (subnormal). Code 010 gives 1. Code 011 gives 1.5.
#   Code 100 gives 2. Code 101 gives 3. Code 110 gives 4. Code 111 gives 6.
E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e2m1_grid():
    """The 8 positive E2M1 values (codes 0 to 7, in order)."""
    return list(E2M1_POS)


def quantize_e2m1(x):
    """Round x to the nearest E2M1 value. On a tie, choose the even code (round-to-nearest-even). If |x| > 6, saturate to 6.

    Solution: 2.4 is below 2.5, the midpoint of its neighbors 2.0 and 3.0, so the result is 2.0.
    2.5 is exactly the midpoint. Codes 100 (even) and 101 (odd) tie, so the result is 2.0.
    5.0 is the midpoint of 4.0 and 6.0. Code 110 is even, so the result is 4.0.
    7.3 saturates to 6.0. -0.2 is below 0.25, the midpoint of 0.0 and 0.5, so the result is -0.0 (value 0).
    """
    sign = -1.0 if x < 0 else 1.0
    a = min(abs(x), 6.0)
    best = None
    for code, v in enumerate(E2M1_POS):
        d = abs(a - v)
        if best is None or d < best[0] - 1e-15 or (abs(d - best[0]) <= 1e-15 and code % 2 == 0 and best[1] % 2 == 1):
            best = (d, code, v)
    return sign * best[2]


# ---------------------------------------------------------------------------------------
# Problem 2. MXFP4: block of 32, scale in E8M0 (a power of 2)
# ---------------------------------------------------------------------------------------


def mx_scale_exponent(amax, emax_elem=2):
    """OCP MX rule: scale = 2^(floor(log2(amax)) − emax_elem). The largest E2M1 value, 6 = 1.5 × 2^2, gives emax_elem = 2.

    Solution: amax = 10. floor(log2 10) = 3, so the exponent is 3 − 2 = 1 and the scale is 2.
    10 / 2 = 5. E2M1 rounds 5 to 4 (tie, even code). Restoring gives 8, so the error is 2.
    If amax = 0, the scale does not matter, so the function returns exponent 0.
    """
    if amax == 0:
        return 0
    return math.floor(math.log2(amax)) - emax_elem


def mxfp4_quantize_block(block):
    """Return (scale_exp, dequantized ndarray). A standard block has 32 values, but any length works."""
    block = np.asarray(block, dtype=np.float64)
    e = mx_scale_exponent(float(np.abs(block).max()))
    scale = 2.0 ** e
    deq = np.array([quantize_e2m1(v / scale) * scale for v in block])
    return e, deq


# ---------------------------------------------------------------------------------------
# Problem 3. NVFP4: block of 16, scale in FP8 E4M3 (plus one FP32 scale for the whole tensor)
# ---------------------------------------------------------------------------------------


def round_e4m3(v):
    """Round a positive v to FP8 E4M3 (bias 7, 3 mantissa bits, maximum 448, smallest subnormal 2^-9).

    Solution: v = 1.6667. The exponent is e = 0, so the mantissa step is 2^(0 − 3) = 0.125.
    1.6667 / 0.125 = 13.33, which rounds to 13. So the result is 13 × 0.125 = 1.625.
    """
    if v <= 0:
        return 0.0
    e = math.floor(math.log2(v))
    step = 2.0 ** (-9) if e < -6 else 2.0 ** (e - 3)
    q = round(v / step)  # Python round() breaks ties to the even number
    return min(q * step, 448.0)


def nvfp4_block_scale(amax):
    """Block scale = amax / 6, rounded to E4M3. The value 6 is the largest E2M1 value."""
    return round_e4m3(amax / 6.0)


def nvfp4_quantize_block(block):
    block = np.asarray(block, dtype=np.float64)
    amax = float(np.abs(block).max())
    scale = nvfp4_block_scale(amax)
    if scale == 0.0:  # all-zero block: do not divide by 0 (this avoids NaN)
        return 0.0, np.zeros_like(block)
    deq = np.array([quantize_e2m1(v / scale) * scale for v in block])
    return scale, deq


def compare_mx_nvfp4(block):
    """Quantize the same block (length 16) in two formats and compare the errors.

    Returns {"amax_err": (mx, nv), "mean_err": (mx, nv)}.
    Solution: with amax = 10, the MXFP4 scale is a power of 2 (= 2). So 10 / 2 = 5 drops to 4,
    and the largest element is restored as 8 (error 2).
    NVFP4's scale is 1.625 (E4M3), so 10 / 1.625 = 6.15, which rounds to 6, and 6 × 1.625 = 9.75 (error 0.25).
    The mean error can be smaller in either format, depending on the block contents.
    The design gain of NVFP4 is that the block maximum is kept almost exactly.
    """
    block = np.asarray(block, dtype=np.float64)
    _, a = mxfp4_quantize_block(block)
    _, b = nvfp4_quantize_block(block)
    i = int(np.abs(block).argmax())
    return {"amax_err": (float(abs(a[i] - block[i])), float(abs(b[i] - block[i]))),
            "mean_err": (float(np.abs(a - block).mean()), float(np.abs(b - block).mean()))}


# ---------------------------------------------------------------------------------------
# Problem 7. NVFP4 on a whole tensor
# ---------------------------------------------------------------------------------------


def quantize_nvfp4_tensor(x, block=16):
    """Quantize and restore a 1-D tensor in blocks of 16 values. The length must be a multiple of block."""
    x = np.asarray(x, dtype=np.float64)
    assert x.size % block == 0
    out = np.empty_like(x)
    for i in range(0, x.size, block):
        out[i:i + block] = nvfp4_quantize_block(x[i:i + block])[1]
    return out


# ---------------------------------------------------------------------------------------
# Problem 4. Bits per element
# ---------------------------------------------------------------------------------------


def bits_per_element(elem_bits, block, scale_bits=8):
    """Average bits per element: elem_bits + scale_bits / block.
    NVFP4 = 4 + 8/16 = 4.5. MXFP4 = 4 + 8/32 = 4.25. MXFP8 = 8 + 8/32 = 8.25.
    """
    return elem_bits + scale_bits / block


# ---------------------------------------------------------------------------------------
# Problem 5. TMEM size
# ---------------------------------------------------------------------------------------
TMEM_LANES, TMEM_COLS, TMEM_CELL_BYTES = 128, 512, 4


def tmem_total_bytes():
    """TMEM per SM = 128 lanes × 512 columns × 4 B = 262144 B = 256 KiB."""
    return TMEM_LANES * TMEM_COLS * TMEM_CELL_BYTES


def tmem_alloc_columns(n):
    """tcgen05.alloc requires the column count to be a power of 2 (minimum 32, maximum 512).

    Solution: a 128 × 192 fp32 accumulator needs 192 columns, which rounds up to 256.
    Two buffers use 512 columns, which is all of TMEM.
    """
    if not 1 <= n <= TMEM_COLS:
        raise ValueError(n)
    return max(32, 1 << (n - 1).bit_length())


def max_acc_stages(n_tile):
    """How many fp32 accumulators of width N can sit in TMEM at the same time.
    This is the number of buffers that lets the epilogue overlap with the MMA.
    """
    return TMEM_COLS // tmem_alloc_columns(n_tile)


# ---------------------------------------------------------------------------------------
# Problem 6. WGMMA vs tcgen05
# ---------------------------------------------------------------------------------------


def accumulator_regs_per_thread_wgmma(m, n, threads=128):
    """WGMMA: the accumulator lives in *registers*. The 128 threads of a warpgroup split the m × n fp32 values.
    64 × 256 gives 64 · 256 / 128 = 128 registers per thread (half of the 255 limit).
    tcgen05 keeps the accumulator in TMEM, so its register count is 0.
    """
    return m * n // threads


def wgmma_vs_tcgen05_facts():
    """The main differences between the two generations (items to memorize by hand)."""
    return {
        "wgmma": {"accumulator": "registers", "issued_by": "warpgroup (128 threads)", "max_m_per_instr": 64,
                  "completion": "wgmma.commit_group / wait_group", "a_operand": "registers or smem", "pair_cta": False},
        "tcgen05": {"accumulator": "tmem", "issued_by": "single thread", "max_m_per_instr": 256,  # when two CTAs form a pair
                    "completion": "tcgen05.commit -> mbarrier", "a_operand": "smem or tmem", "pair_cta": True},
    }
