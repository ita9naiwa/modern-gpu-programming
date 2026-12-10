#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Chapter 10 lab: why kernel fusion is fast. HBM traffic analysis, plus a fused RMSNorm + residual.
==============================================================================

Learning goals
---------
1. Operations such as RMSNorm, RoPE, SwiGLU and AdaLN do very few FLOP. The bytes that they read and write set the time.
   (memory-bound. In the ch01 roofline, their arithmetic intensity is far to the left of the ridge point.)
2. In PyTorch eager mode, each operation runs on its own. Each intermediate tensor is written to HBM and then read back.
   Fusion keeps the intermediate results in registers. Only the external input reads and the final output writes remain.
   The CPU analyzer in this script counts those bytes exactly: the unfused sum versus the fused sum.
3. The time of a memory-bound operation is about bytes / BW. So the predicted speedup = bytes_unfused / bytes_fused.
4. Write the fused RMSNorm + residual formulas (forward and backward) in NumPy. Check two things:
   (a) they match the definition, and (b) the analytic backward matches the numerical derivative.
5. Read the source of the same operation as a Triton kernel, a torch.library.custom_op registration, and an autograd wrapper.
   (These parts run only when torch, triton and CUDA are present.)

How to run
---------
    python3 labs/ch10_fused_rmsnorm_triton.py

It needs only NumPy and finishes in a few seconds. Without torch or triton, it prints "GPU path skipped".
The last line, `ALL CHECKS PASSED`, shows success.

What the output means
-----------
- For each chain, the total number of elements and bytes that unfused and fused read and write in HBM, and their ratio.
  The ratio is the ideal speedup limit. The real speedup differs a little, because of launch overhead, L2 hits and similar effects.
- The bandwidth constants are *adjustable assumptions*. The default is the nominal HBM bandwidth from the public NVIDIA specs
  (B300 HBM3e 8 TB/s per GPU, vendor; H100 SXM HBM3 3.35 TB/s, vendor for comparison), times an achieved efficiency of 0.8.
  The B300 measured fused time of the RMSNorm chain is printed after the table, for comparison.
  The 0.8 efficiency is also an assumption. Replace it with the DRAM Throughput value from the measured ncu SpeedOfLight section.

GPU code (the Triton kernel, custom_op, autograd wrapper and gradcheck): verified on NVIDIA B300 (cc 10.3, sm_103), driver 580.178.04, torch 2.13.0+cu130, Triton 3.7.1 (see the B300 section of chapter 10).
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
# MEASURED on B300 (RMSNorm + residual, M = D = 8192, bf16, median of the GPU run): fused kernel 84.02 us, unfused eager 990.02 us
B300_MEASURED_FUSED_US, B300_MEASURED_EAGER_US = 84.02, 990.02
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
    # Measured B300 row for the RMSNorm chain (M = D = 8192): the model fused time is 83.9 us at 0.8 x 8 TB/s
    rms = chains[0]
    eff_gbs = rms.fused_bytes(bpe) / (B300_MEASURED_FUSED_US * 1e-6) / 1e9
    print(f"B300 measured, RMSNorm + residual at M = D = 8192: fused {B300_MEASURED_FUSED_US} µs, "
          f"unfused eager {B300_MEASURED_EAGER_US} µs, fused effective about {eff_gbs:.0f} GB/s "
          f"({100 * eff_gbs / 8000:.0f} % of 8000 GB/s vendor)")
    assert abs(eff_gbs - 6390.0) < 0.5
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
            a = arr.copy(); a[idx] += eps_fd
            b = arr.copy(); b[idx] -= eps_fd
            args_a = [a if n == name else v for n, v in (("x", x), ("r", r), ("w", w))]
            args_b = [b if n == name else v for n, v in (("x", x), ("r", r), ("w", w))]
            num[idx] = (loss(*args_a) - loss(*args_b)) / (2 * eps_fd)
        err = np.abs(num - grad).max()
        print(f"  d{name}: analytic vs finite-difference max abs err = {err:.2e}")
        assert err < 1e-6


# ---------------------------------------------------------------------------------------
# 3. GPU path: Triton kernel + torch.library.custom_op + autograd wrapper
#    (verified on NVIDIA B300 (cc 10.3, sm_103), driver 580.178.04, torch 2.13.0+cu130, Triton 3.7.1 (the B300 run record is in the chapter))
# ---------------------------------------------------------------------------------------

try:
    import torch
    import triton
    import triton.language as tl

    HAS_GPU_PATH = torch.cuda.is_available()
except Exception:
    HAS_GPU_PATH = False

if HAS_GPU_PATH:

    @triton.jit
    def _fused_add_rmsnorm_kernel(X, R, W, Y, H, RSTD, D, eps, BLOCK: tl.constexpr):
        # One program handles one row. The whole row fits in registers, so h is written to HBM only once.
        # The sum-of-squares reduction and the normalization reuse the same register values. The two re-reads of h in unfused mode are gone.
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        m = cols < D
        x = tl.load(X + row * D + cols, mask=m, other=0.0).to(tl.float32)
        r = tl.load(R + row * D + cols, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        # residual add: round to the storage dtype first. The stored H is then exactly the h that rstd and y are built from.
        h = (x + r).to(H.dtype.element_ty).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / D + eps)  # row reduction
        y = h * rstd * w
        tl.store(H + row * D + cols, h.to(H.dtype.element_ty), mask=m)  # for the next residual
        tl.store(Y + row * D + cols, y.to(Y.dtype.element_ty), mask=m)
        tl.store(RSTD + row, rstd)                          # Store for backward, so it reads without recomputing (M floats).

    @torch.library.custom_op("bible::fused_add_rmsnorm", mutates_args=())
    def fused_add_rmsnorm(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float
                          ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
        # Registered as a custom_op, torch.compile treats this kernel as an opaque node and places it in the graph.
        # The kernel has no stride arguments: it works only for contiguous 2-D input. Non-contiguous input adds the read and write cost of .contiguous().
        assert x.dim() == 2 and x.shape == r.shape and w.shape == (x.shape[1],)
        assert x.is_contiguous() and r.is_contiguous() and w.is_contiguous()
        assert x.device == r.device == w.device and x.dtype == r.dtype == w.dtype
        M, D = x.shape
        y, h = torch.empty_like(x), torch.empty_like(x)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        _fused_add_rmsnorm_kernel[(M,)](x, r, w, y, h, rstd, D, eps, BLOCK=triton.next_power_of_2(D))
        return y, h, rstd

    @fused_add_rmsnorm.register_fake
    def _(x, r, w, eps):
        # FakeTensor path: for shape and dtype tracing in torch.compile. It does not compute anything.
        return torch.empty_like(x), torch.empty_like(x), x.new_empty(x.shape[0], dtype=torch.float32)

    class FusedAddRMSNorm(torch.autograd.Function):
        """forward uses the kernel above. backward writes the same formulas as rmsnorm_residual_bwd, as torch operations."""

        @staticmethod
        def forward(ctx, x, r, w, eps=1e-6):
            y, h, rstd = fused_add_rmsnorm(x, r, w, eps)
            ctx.save_for_backward(h, rstd, w)
            return y, h

        @staticmethod
        def backward(ctx, gy, gh):
            h, rstd, w = ctx.saved_tensors
            D = h.shape[-1]
            hf, gyf = h.float(), gy.float()
            gw_ = gyf * w.float()
            dot = (gw_ * hf).sum(-1, keepdim=True)
            dh = rstd[:, None] * gw_ - rstd[:, None] ** 3 * hf * dot / D
            if gh is not None:
                dh = dh + gh.float()
            dw = (gyf * hf * rstd[:, None]).sum(0)
            return dh.to(h.dtype), dh.to(h.dtype), dw.to(w.dtype), None


def demo_gpu_path():
    if not HAS_GPU_PATH:
        print("\n[torch/triton] GPU path skipped (torch+triton+CUDA not available on this host): "
              "kernel/custom_op/autograd sources above were verified on B300; run this on a GPU host")
        return
    import torch as T
    M, D = 4096, 4096
    x = T.randn(M, D, device="cuda", dtype=T.bfloat16, requires_grad=True)
    r = T.randn(M, D, device="cuda", dtype=T.bfloat16, requires_grad=True)
    w = T.randn(D, device="cuda", dtype=T.bfloat16, requires_grad=True)
    y, h = FusedAddRMSNorm.apply(x, r, w)
    xd, rd, wd = (t.detach().double().cpu().numpy() for t in (x, r, w))
    yr, hr, rstd_ref = rmsnorm_residual_fwd(xd, rd, wd)
    err = np.abs(y.detach().double().cpu().numpy() - yr).max()
    tol = 0.02 * float(np.abs(yr).max())   # bf16 output rounding (relative 2^-8) and bf16 h rounding grow in proportion to |y|
    print(f"[triton] fused forward max abs err vs float64 NumPy = {err:.2e} (tolerance {tol:.2e} = 2% of max|y|, bf16)")
    assert err < tol
    (y.float().sum() + h.float().sum()).backward()
    assert x.grad is not None and r.grad is not None and w.grad is not None
    # loss = y.sum() + h.sum(), so gy = gh = 1. Compare per input with the float64 NumPy backward (includes r.grad).
    ones = np.ones_like(hr)
    dx_ref, dr_ref, dw_ref = rmsnorm_residual_bwd(ones, ones, hr, rstd_ref, wd)
    for name, got, ref in (("x", x.grad, dx_ref), ("r", r.grad, dr_ref), ("w", w.grad, dw_ref)):
        rel = np.abs(got.double().cpu().numpy() - ref).max() / np.abs(ref).max()
        print(f"[triton] d{name}: max|a-b| / max|b| = {rel:.2e} (bf16: 1e-2 tolerance)")
        assert rel < 1e-2
    # torch.autograd.gradcheck: float64 inputs. The kernel computes internally in fp32, so it uses a large step and a loose tolerance.
    xg, rg, wg = (T.randn(*s, device="cuda", dtype=T.float64, requires_grad=True) for s in ((3, 8), (3, 8), (8,)))
    ok = T.autograd.gradcheck(lambda a, b, c: FusedAddRMSNorm.apply(a, b, c, 1e-6), (xg, rg, wg), eps=1e-2, atol=2e-3, rtol=2e-3)
    print(f"[triton] torch.autograd.gradcheck (float64, 3x8, eps=1e-2, atol=rtol=2e-3) = {ok}")
    assert ok
    # Inside a torch.compile graph, custom_op acts as an opaque node.
    cf = T.compile(lambda a, b, c: fused_add_rmsnorm(a, b, c, 1e-6)[0], fullgraph=True)
    yc = cf(x.detach(), r.detach(), w.detach())
    ec = np.abs(yc.double().cpu().numpy() - yr).max()
    print(f"[triton] custom_op inside torch.compile(fullgraph=True): max abs err vs float64 NumPy = {ec:.2e}")
    assert ec < 0.1


def main():
    print(f"python: {sys.executable}")
    demo_traffic()
    demo_rmsnorm_reference()
    demo_gpu_path()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
