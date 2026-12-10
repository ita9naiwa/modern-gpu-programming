# -*- coding: utf-8 -*-
"""ex10: HBM traffic of kernel fusion (solution module, NumPy). Problem file: `exercises/problems/ex10_fusion_traffic.md`.

Count every byte as elements × bytes per element. Also count the small vectors (weights, row statistics).

Bandwidth basis (B300, SM103). The vendor HBM bandwidth is 8 TB/s. The measured copy rate is 6.2217 TB/s (6221.7 GB/s).
Use the measured rate with efficiency 1.0 for the hand calculations of Problems 2 and 4. Use 8 TB/s with efficiency 0.8
(6.4 TB/s model) for the decode model of Problem 5.
"""
import numpy as np

VENDOR_TBS = 8.0          # B300 HBM, vendor figure
MEASURED_COPY_TBS = 6.2217  # B300 measured copy rate (6221.7 GB/s)
VENDOR_BF16_TFLOPS = 2250.0  # B300 dense BF16 per GPU, vendor

# ---------------------------------------------------------------------------------------
# Problems 1 and 3. HBM element count per chain (unfused / fused)
# ---------------------------------------------------------------------------------------


def chain_elems(chain, m, d):
    """Return (unfused_elems, fused_elems).

    Unfused: each operation reads its inputs and writes its outputs.
    Fused: the kernel reads the external inputs once and writes only the final outputs.

    Solution for each chain (MD = m · d):
      "rmsnorm" (h = x + r; ms = mean(h²); n = h · rsqrt(ms); y = n · w; outputs are y and h)
          Unfused: add 3MD + mean 1MD + M + norm 2MD + M + scale 2MD + D = 8MD + 2M + D.
          Fused: read x and r (2MD) + read w (D) + write y and h (2MD) = 4MD + D.
      "rope" (rotate_half, x · cos, rot · sin, then the sum; cos and sin are m × d)
          Unfused: 2 + 3 + 3 + 3 = 11MD. Fused: read x, cos, and sin, then write the output = 4MD.
      "swiglu" (shape m × f, where f takes the place of d; sigmoid, g · sg, s · u)
          Unfused: 2 + 3 + 3 = 8MF. Fused: read g and u, then write y = 3MF.
      "adaln" (LayerNorm statistics, normalize, multiply by (1 + scale), add shift)
          Unfused: stats 1MD + 2M, norm 2MD + 2M, mod 2MD + 2D = 5MD + 4M + 2D. Fused: 2MD + 2D.
    """
    md = m * d
    if chain == "rmsnorm":
        return 8 * md + 2 * m + d, 4 * md + d
    if chain == "rope":
        return 11 * md, 4 * md
    if chain == "swiglu":
        return 8 * md, 3 * md
    if chain == "adaln":
        return 5 * md + 4 * m + 2 * d, 2 * md + 2 * d
    raise ValueError(chain)


def chain_bytes(chain, m, d, bpe=2):
    u, f = chain_elems(chain, m, d)
    return u * bpe, f * bpe


# ---------------------------------------------------------------------------------------
# Problem 2. Predicted time and speedup
# ---------------------------------------------------------------------------------------


def predicted_time_us(nbytes, bw_tbps, eff=0.8):
    """Time of a memory-bound kernel, in µs = bytes / (efficiency × BW).

    Example: B300 with the measured copy rate 6.2217 TB/s and eff = 1.0. RMSNorm on 8192 × 8192 bf16, unfused, moves 1.074 × 10^9 B.
    The time is 1.074 × 10^9 B ÷ 6.2217 × 10^12 B/s = 172.6 µs. With the vendor 8 TB/s and eff = 0.8 the time is 167.8 µs.
    """
    return nbytes / (bw_tbps * 1e12 * eff) * 1e6


def predicted_speedup(chain, m, d, bpe=2):
    """With the same bandwidth and efficiency, the time ratio equals the byte ratio.
    RMSNorm (+ residual) gives 2.0× when D is large. RoPE gives 2.75×. SwiGLU gives 8/3×. AdaLN gives 2.5×.
    """
    u, f = chain_bytes(chain, m, d, bpe)
    return u / f


# ---------------------------------------------------------------------------------------
# Problem 4. When fusion does not help: compute-bound GEMM
# ---------------------------------------------------------------------------------------


def roofline_bound(flops, nbytes, peak_flops, bw):
    """Return ('compute' or 'memory', arithmetic intensity, ridge point).

    Arithmetic intensity = flops / bytes. Ridge point = peak / bw.
    Part (c), measured roof: 1770.6 TFLOP/s and 6.2217 TB/s (copy rate).
    Ridge = 1770.6 / 6.2217 = 284.58 FLOP/B. AI = 2 × 8192³ / (3 × 8192² × 2) = 8192 / 3 = 2730.67 FLOP/B.
    2730.67 > 284.58, so the GEMM is still compute-bound.
    """
    ai, ridge = flops / nbytes, peak_flops / bw
    return ("compute" if ai >= ridge else "memory"), ai, ridge


def kernel_time(flops, nbytes, peak_flops, bw):
    """Roofline time = max(compute time, memory time)."""
    return max(flops / peak_flops, nbytes / bw)


def epilogue_fusion_gain(m, n, k, bpe=2, peak_flops=VENDOR_BF16_TFLOPS * 1e12, bw=MEASURED_COPY_TBS * 1e12):
    """Compare a GEMM plus a separate bias-add or activation kernel with fusing that work into the epilogue.

    GEMM: flops = 2mnk, bytes = (mk + kn + mn) · bpe.
    Separate elementwise kernel: read mn values and write mn values = 2mn · bpe.
    Fusion removes the elementwise kernel time. The GEMM time (compute-bound) stays the same.
    8192³ bf16 on B300: GEMM = 2 × 8192³ FLOP ÷ 2250 TFLOP/s = 488.7 µs (compute dominates). Elementwise bias add = 268,435,456 B ÷ 6.2217 TB/s = 43.2 µs.
    So the saving is 43.2 ÷ (488.7 + 43.2) = 8.1 %, not 2×.
    Returns (unfused time in s, fused time in s, saving ratio).
    """
    g_time = kernel_time(2 * m * n * k, (m * k + k * n + m * n) * bpe, peak_flops, bw)
    e_time = 2 * m * n * bpe / bw
    return g_time + e_time, g_time, e_time / (g_time + e_time)


# ---------------------------------------------------------------------------------------
# Problem 5. Launch-bound: for small tensors, the kernel count matters, not the bytes
# ---------------------------------------------------------------------------------------


def chain_time_us(nbytes, n_kernels, bw_tbps=VENDOR_TBS, launch_us=5.0, eff=0.8):
    """Time ≈ number of kernels × launch overhead + bytes / BW.

    The 5 µs launch overhead is an adjustable assumption. A CUDA graph reduces it.
    Decode, m = 1, d = 4096, RMSNorm + residual, at 8 TB/s × 0.8: unfused uses 4 kernels, so the time ≈ 4 · 5 + 0.0115 ≈ 20.01 µs.
    Fused uses 1 kernel, so the time ≈ 5.006 µs. The ratio is about 4×.
    Note that the gain comes from the kernel count (4×), not from the byte saving (2×).
    """
    return n_kernels * launch_us + predicted_time_us(nbytes, bw_tbps, eff)


# ---------------------------------------------------------------------------------------
# Problem 6. When one row does not fit in registers (two-pass)
# ---------------------------------------------------------------------------------------


def row_fits_in_regs(d, bytes_per_elem=4, reg_budget_bytes=65536):
    """Can one CTA keep one row in registers as fp32? The budget is 64 KiB (65,536 B), so d ≤ 16384."""
    return d * bytes_per_elem <= reg_budget_bytes


def rmsnorm_fused_elems(m, d, row_fits):
    """HBM element count for fused RMSNorm + residual.

    If the row fits, the count is 4MD + D.
    If it does not fit, the kernel reads h once more after the sum reduction, so the count is 5MD + D.
    """
    return (4 if row_fits else 5) * m * d + d


# ---------------------------------------------------------------------------------------
# Problem 7. Count the traffic directly
# ---------------------------------------------------------------------------------------


class Hbm:
    """HBM byte counter. Arrays are touched only through load and store, so every access is counted."""

    def __init__(self):
        self.bytes = 0

    def load(self, a):
        self.bytes += a.nbytes
        return a.copy()

    def store(self, a):
        self.bytes += a.nbytes
        return a.copy()


def rmsnorm_residual_eager(x, r, w, eps=1e-6):
    """One HBM round trip per operation (like PyTorch eager). Returns (y, h, bytes)."""
    hbm = Hbm()
    h = hbm.store(hbm.load(x) + hbm.load(r))                       # add
    ms = hbm.store((hbm.load(h) ** 2).mean(axis=-1, keepdims=True))  # mean(h²)
    n = hbm.store(hbm.load(h) / np.sqrt(hbm.load(ms) + eps))        # normalize
    y = hbm.store(hbm.load(n) * hbm.load(w))                        # scale
    return y, h, hbm.bytes


def rmsnorm_residual_fused(x, r, w, eps=1e-6):
    """One kernel: read x, r, and w, and write only y and h. The intermediates (h, ms, n) live in registers, so they are local variables.
    Returns (y, h, bytes).
    """
    hbm = Hbm()
    xx, rr, ww = hbm.load(x), hbm.load(r), hbm.load(w)
    h = xx + rr
    y = h / np.sqrt((h ** 2).mean(axis=-1, keepdims=True) + eps) * ww
    hbm.store(y)
    hbm.store(h)
    return y, h, hbm.bytes
