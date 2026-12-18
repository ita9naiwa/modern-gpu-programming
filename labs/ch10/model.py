#!/usr/bin/env python3
"""Estimate HBM traffic and check RMSNorm gradients with NumPy.

Run python3 labs/ch10/model.py. Each chain counts the transfers required
with and without fusion. Predicted times assume a fixed fraction of the
nominal bandwidth. Vary ACHIEVED_FRACTION to see how both times change.
"""

import sys

import numpy as np

# ---------------------------------------------------------------------------------------
# 1. HBM traffic analyzer
# ---------------------------------------------------------------------------------------
# Model: a chain is a list of operations. Each operation is (reads, writes), a list of buffer names.
# The buffer sizes are in the `sizes` dict (element counts).
#   unfused: count all reads and writes of every operation as HBM accesses. (Eager mode: one kernel per operation;
#            step 4 groups pow and mean, and rsqrt and mul.)
#   fused: an intermediate buffer made inside the chain stays in registers, so it counts as 0 bytes.
#          An input from outside the chain is read once. Reuse in registers or L1 covers the rest.
#          Only the outputs that leave the chain are written.
# Assumption: one row fits in registers or SMEM (D up to tens of thousands). Small vectors (weights, row statistics) are counted too.


class Chain:
    def __init__(self, name, sizes, ops, outputs):
        self.name, self.sizes, self.ops, self.outputs = name, sizes, ops, outputs

    def unfused_elems(self):
        return sum(self.sizes[b] for r, w in self.ops for b in r + w)

    def fused_elems(self):
        produced = {b for _, w in self.ops for b in w}
        ext_reads = {b for r, _ in self.ops for b in r if b not in produced}
        return sum(self.sizes[b] for b in ext_reads) + sum(self.sizes[b] for b in self.outputs)

    def unfused_bytes(self, bpe):
        return self.unfused_elems() * bpe

    def fused_bytes(self, bpe):
        return self.fused_elems() * bpe


def rmsnorm_residual_chain(M, D):
    # h = x + r ; ms = mean(h²) ; n = h * rsqrt(ms+eps) ; y = n * w. h stays as an output for the next residual.
    sizes = dict(x=M * D, r=M * D, h=M * D, ms=M, n=M * D, w=D, y=M * D)
    ops = [(["x", "r"], ["h"]), (["h"], ["ms"]), (["h", "ms"], ["n"]), (["n", "w"], ["y"])]
    return Chain("RMSNorm+Residual", sizes, ops, ["y", "h"])


def rope_chain(M, D):
    # HF-style implementation: rotate_half(x) is built separately. cos and sin are tensors expanded to (M, D).
    sizes = dict(x=M * D, xr=M * D, cos=M * D, sin=M * D, a=M * D, b=M * D, out=M * D)
    ops = [(["x"], ["xr"]), (["x", "cos"], ["a"]), (["xr", "sin"], ["b"]), (["a", "b"], ["out"])]
    return Chain("RoPE", sizes, ops, ["out"])


def swiglu_chain(M, F):
    # eager: sigmoid, mul and mul as separate kernels (when silu is written out)
    sizes = dict(g=M * F, u=M * F, sg=M * F, s=M * F, y=M * F)
    ops = [(["g"], ["sg"]), (["g", "sg"], ["s"]), (["s", "u"], ["y"])]
    return Chain("SwiGLU", sizes, ops, ["y"])


def adaln_chain(M, D):
    # y = LayerNorm(x) * (1 + scale) + shift ; scale and shift broadcast to (D,) (approximation: one vector per batch item)
    sizes = dict(x=M * D, stats=2 * M, n=M * D, scale=D, shift=D, y=M * D)
    ops = [(["x"], ["stats"]), (["x", "stats"], ["n"]), (["n", "scale", "shift"], ["y"])]
    return Chain("AdaLN", sizes, ops, ["y"])


# Bandwidth constants (adjustable assumptions; source: the nominal HBM bandwidth in the NVIDIA public datasheets)
HBM_BW_TBPS = {"B300 (HBM3e, 8 TB/s vendor)": 8.0, "H100 SXM (HBM3, 3.35 TB/s vendor)": 3.35}   # B300 first (primary GPU)
ACHIEVED_FRACTION = 0.8  # Assumption: a memory-bound kernel reaches 80% of the nominal bandwidth


def predicted_time_us(nbytes, bw_tbps, eff=ACHIEVED_FRACTION):
    """memory-bound time ≈ bytes / (efficiency × BW). Unit: µs."""
    return nbytes / (bw_tbps * 1e12 * eff) * 1e6


def demo_traffic():
    M, D, F, bpe = 8192, 8192, 28672, 2  # 8192 tokens, hidden 8192, ffn 28672, bf16
    chains = [rmsnorm_residual_chain(M, D), rope_chain(M, D), swiglu_chain(M, F), adaln_chain(M, D)]

    # --- Arithmetic check: the closed-form formulas must match the code ---------------------------------
    c = chains[0]
    assert c.unfused_elems() == 8 * M * D + 2 * M + D   # add 3MD + sq 1MD + norm 2MD + scale 2MD = 8MD, ms write and read 2M, w D
    assert c.fused_elems() == 4 * M * D + D             # x,r read + y,h write = 4MD, w = D
    c = chains[1]
    assert c.unfused_elems() == 11 * M * D and c.fused_elems() == 4 * M * D
    c = chains[2]
    assert c.unfused_elems() == 8 * M * F and c.fused_elems() == 3 * M * F
    c = chains[3]
    assert c.unfused_elems() == 5 * M * D + 2 * M + 2 * M + 2 * D  # stats write 2M + read 2M
    assert c.fused_elems() == 2 * M * D + 2 * D

    print(f"M={M} tokens, D={D}, F={F}, bf16 ({bpe} B/elem)")
    print(f"{'chain':18s} {'unfused GiB':>11s} {'fused GiB':>10s} {'ratio':>6s}", end="")
    for hw in HBM_BW_TBPS:
        print(f" | {hw.split(' (')[0]:>9s} µs unf→fus", end="")
    print()
    for c in chains:
        ub, fb = c.unfused_bytes(bpe), c.fused_bytes(bpe)
        ratio = ub / fb
        assert ub > fb and ratio > 1.0
        line = f"{c.name:18s} {ub / 2**30:11.3f} {fb / 2**30:10.3f} {ratio:6.2f}"
        for bw in HBM_BW_TBPS.values():
            tu, tf = predicted_time_us(ub, bw), predicted_time_us(fb, bw)
            # Speedup = time ratio = bytes ratio (same BW and same efficiency, so they cancel)
            assert abs(tu / tf - ratio) < 1e-9
            line += f" | {tu:9.1f} → {tf:7.1f}"
        print(line)
    # Tip: the ratios are roughly RMSNorm 2.0×, RoPE 2.75×, SwiGLU 2.67×, AdaLN 2.5×.
    r = [c.unfused_bytes(bpe) / c.fused_bytes(bpe) for c in chains]
    assert abs(r[0] - 2.0) < 0.01 and abs(r[1] - 2.75) < 1e-9 and abs(r[2] - 8 / 3) < 1e-9 and abs(r[3] - 2.5) < 0.01
    # Launch overhead also counts: one kernel starts for each operation. At small M (for example decode M=1), launch overhead dominates, not bytes.
    print("\nReading: the gain equals the removed intermediate round trips. FLOP stays the same, so this does not apply to compute-bound GEMM.")


# ---------------------------------------------------------------------------------------
# 2. NumPy reference: RMSNorm + residual (forward / backward)
# ---------------------------------------------------------------------------------------
# Definition: h = x + r,  rstd = 1/sqrt(mean(h²) + eps),  y = h · rstd · w.
# Outputs are (y, h): h is the residual stream for the next layer.


def rmsnorm_residual_fwd(x, r, w, eps=1e-6):
    h = x + r
    rstd = 1.0 / np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h * rstd * w, h, rstd


def rmsnorm_residual_bwd(gy, gh, h, rstd, w):
    """Analytic backward. gy = ∂L/∂y, gh = ∂L/∂h_out (the gradient that flows in through the residual output).

    y_i = h_i · rstd · w_i,  rstd = (ms+eps)^(-1/2),  ms = mean(h²)
    ∂rstd/∂h_j = -(1/2)(ms+eps)^(-3/2) · 2h_j/D = -rstd³ · h_j / D
    ⇒ ∂L/∂h_j = rstd·gy_j·w_j − rstd³ · h_j/D · Σ_i gy_i·w_i·h_i   (+ gh_j)
    x and r get the same gradient, because h = x + r is an addition.
    ∂L/∂w = Σ_rows gy · h · rstd.
    """
    D = h.shape[-1]
    gw_ = gy * w
    dot = (gw_ * h).sum(axis=-1, keepdims=True)
    dh = rstd * gw_ - (rstd ** 3) * h * dot / D + gh
    dw = (gy * h * rstd).sum(axis=0)
    return dh, dh.copy(), dw  # dx, dr, dw


def demo_rmsnorm_reference():
    rng = np.random.default_rng(0)
    M, D, eps = 7, 33, 1e-6
    x, r, w = rng.normal(size=(M, D)), rng.normal(size=(M, D)), rng.normal(size=D)
    y, h, rstd = rmsnorm_residual_fwd(x, r, w, eps)
    # (a) Compute the definition directly with a Python loop for each row, then compare.
    for i in range(M):
        hi = x[i] + r[i]
        yi = hi / np.sqrt(np.mean(hi ** 2) + eps) * w
        assert np.allclose(y[i], yi, atol=1e-14) and np.allclose(h[i], hi, atol=1e-14)
    # After normalization (without w), the mean square must be ≈ 1. This is the defining property of RMSNorm.
    assert np.allclose(((y / w) ** 2).mean(axis=-1), 1.0, atol=1e-5)
    print(f"\n[RMSNorm+residual] forward matches the definition (M={M}, D={D})")

    # (b) Analytic backward vs central difference.
    gy, gh = rng.normal(size=(M, D)), rng.normal(size=(M, D))

    def loss(x_, r_, w_):
        y_, h_, _ = rmsnorm_residual_fwd(x_, r_, w_, eps)
        return (gy * y_).sum() + (gh * h_).sum()

    dx, dr, dw = rmsnorm_residual_bwd(gy, gh, h, rstd, w)
    eps_fd = 1e-6
    for name, arr, grad in (("x", x, dx), ("r", r, dr), ("w", w, dw)):
        num = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            a = arr.copy()
            a[idx] += eps_fd
            b = arr.copy()
            b[idx] -= eps_fd
            args_a = [a if n == name else v for n, v in (("x", x), ("r", r), ("w", w))]
            args_b = [b if n == name else v for n, v in (("x", x), ("r", r), ("w", w))]
            num[idx] = (loss(*args_a) - loss(*args_b)) / (2 * eps_fd)
        err = np.abs(num - grad).max()
        print(f"  d{name}: analytic vs finite-difference max abs err = {err:.2e}")
        assert err < 1e-6


def main():
    print(f"python: {sys.executable}")
    demo_traffic()
    demo_rmsnorm_reference()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
