#!/usr/bin/env python3
"""Chapter 13 (`ch14` semantic ID) CuTe Python thread-level twins & K2 Add+RMSNorm baseline on B300.

Verifies and times on NVIDIA B300 (SM103, nvidia-cutlass-dsl 4.9.0):
  1. vector_add_cute : 1-thread-1-element CuTe Python twin of cuTile VectorAdd & Helion add
  2. add_rmsnorm_cute: Thread-level CuTe Python baseline for Section 9 (Translate into each tool):
     one 256-thread CTA per D=4096 BF16 row, 16 elements/thread in register tensor h[16],
     BF16 rounding of h = bf16(x + r), warp_reduction_sum + sWarp[8] + sync_threads(),
     cute.math.rsqrt(tot / D + eps), and single-pass write of Y.
"""
import statistics
import sys
import cuda.bindings.driver as cuda
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


# ---------------------------------------------------------------------------
# 1. Element-wise VectorAdd twin (1 thread = 1 element, ch14 §3 & §4)
# ---------------------------------------------------------------------------
@cute.kernel
def vector_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, n: cutlass.Int32):
    tx, _, _ = arch.thread_idx()
    bx, _, _ = arch.block_idx()
    bdx, _, _ = arch.block_dim()
    i = bx * bdx + tx
    if i < n:
        gC[i] = gA[i] + gB[i]


@cute.jit
def launch_vector_add(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, n: cutlass.Int32
):
    block = 256
    vector_add_kernel(mA, mB, mC, n).launch(
        grid=((n + block - 1) // block, 1, 1), block=(block, 1, 1)
    )


# ---------------------------------------------------------------------------
# 2. K2 Fused Add + RMSNorm thread-level baseline in CuTe Python (ch14 §10)
#    One 256-thread CTA per D=4096 BF16 row (16 elements per thread in registers)
# ---------------------------------------------------------------------------
@cute.kernel
def add_rmsnorm_cute_kernel(
    gX: cute.Tensor,
    gR: cute.Tensor,
    gW: cute.Tensor,
    gY: cute.Tensor,
    gH: cute.Tensor,
    D: cutlass.Int32,
    eps: cutlass.Float32,
):
    t, _, _ = arch.thread_idx()
    row, _, _ = arch.block_idx()
    lane = arch.lane_idx()
    warp = arch.warp_idx()

    smem = cmem.SmemAllocator()
    warp_sums = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)
    h = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)  # D=4096 -> 16 vals/thread

    ss = cutlass.Float32(0.0)
    for k in cutlass.range_constexpr(16):
        c = k * 256 + t                          # coalesced: lane t reads consecutive BF16 words
        hq = cutlass.BFloat16(cutlass.Float32(gX[row, c]) + cutlass.Float32(gR[row, c]))
        v = cutlass.Float32(hq)                  # rounded to BF16 first, matching Triton/cuTile
        h[k] = v
        ss = ss + v * v
        gH[row, c] = hq

    ss = arch.warp_reduction_sum(ss)             # 5 butterfly/down shuffles across 32 lanes
    if lane == 0:
        warp_sums[warp] = ss
    arch.sync_threads()                          # CTA barrier before reading all 8 warp totals

    tot = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(8):
        tot = tot + warp_sums[i]
    rstd = cute.math.rsqrt(tot / cutlass.Float32(D) + eps)

    for k in cutlass.range_constexpr(16):
        c = k * 256 + t
        gY[row, c] = cutlass.BFloat16(h[k] * rstd * cutlass.Float32(gW[c]))


@cute.jit
def launch_add_rmsnorm_cute(
    mX: cute.Tensor,
    mR: cute.Tensor,
    mW: cute.Tensor,
    mY: cute.Tensor,
    mH: cute.Tensor,
    M: cutlass.Int32,
    D: cutlass.Int32,
    eps: cutlass.Float32,
    stream: cuda.CUstream,
):
    add_rmsnorm_cute_kernel(mX, mR, mW, mY, mH, D, eps).launch(
        grid=(M, 1, 1), block=(256, 1, 1), stream=stream
    )


def bench_us(fn, warmup=25, iters=200, trials=7):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    meds = []
    for _ in range(trials):
        ev_s.record()
        for _ in range(iters):
            fn()
        ev_e.record()
        torch.cuda.synchronize()
        meds.append(ev_s.elapsed_time(ev_e) * 1e3 / iters)
    meds.sort()
    return statistics.median(meds), meds[0], meds[-1]


def main():
    props = torch.cuda.get_device_properties(0)
    print(f"device: {props.name} cc {props.major}.{props.minor}, SMs={props.multi_processor_count}")
    print(f"env: python {sys.version.split()[0]}, torch {torch.__version__}, cutlass {cutlass.__version__}")

    # 1. VectorAdd twin check (N=50,000 and N=1,048,576)
    for n in (50_000, 1_048_576):
        a = torch.randn(n, device="cuda", dtype=torch.float32)
        b = torch.randn(n, device="cuda", dtype=torch.float32)
        c = torch.empty_like(a)
        ma, mb, mc = from_dlpack(a), from_dlpack(b), from_dlpack(c)
        fn = cute.compile(launch_vector_add, ma, mb, mc, cutlass.Int32(n))
        fn(ma, mb, mc, cutlass.Int32(n))
        torch.cuda.synchronize()
        err = (c - (a + b)).abs().max().item()
        assert err == 0.0
        print(f"[PASS] vector_add_cute n={n}: max|err|={err:.1e}")

    # 2. K2 Add + RMSNorm check & benchmark on M=4096, D=4096 BF16 (134.2 MB = 128 MiB)
    M, D, eps = 4096, 4096, 1e-6
    torch.manual_seed(0)
    x = torch.randn((M, D), device="cuda", dtype=torch.bfloat16)
    r = torch.randn((M, D), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((D,), device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    h = torch.empty_like(x)

    mx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mr = from_dlpack(r, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mw = from_dlpack(w, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    my = from_dlpack(y, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mh = from_dlpack(h, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    compiled_k2 = cute.compile(
        launch_add_rmsnorm_cute,
        mx, mr, mw, my, mh,
        cutlass.Int32(M), cutlass.Int32(D), cutlass.Float32(eps), st,
    )
    compiled_k2(mx, mr, mw, my, mh, cutlass.Int32(M), cutlass.Int32(D), cutlass.Float32(eps), st)
    torch.cuda.synchronize()

    # Reference matching exact BF16 intermediate rounding of h
    h_ref = (x.float() + r.float()).to(torch.bfloat16)
    hf = h_ref.float()
    rstd_ref = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_ref = (hf * rstd_ref * w.float()).to(torch.bfloat16)

    err_h = (h.float() - h_ref.float()).abs().max().item()
    err_y = (y.float() - y_ref.float()).abs().max().item()
    assert err_h == 0.0, f"err_h={err_h}"
    assert err_y <= 1.6e-2, f"err_y={err_y}"

    med_us, min_us, max_us = bench_us(
        lambda: compiled_k2(mx, mr, mw, my, mh, cutlass.Int32(M), cutlass.Int32(D), cutlass.Float32(eps), st)
    )
    # Traffic: X(read 2B) + R(read 2B) + H(write 2B) + Y(write 2B) = 8 B/elem (+ tiny W 8 KiB)
    total_bytes = (4 * M * D + D) * 2
    gbps = total_bytes / (med_us * 1e-6) / 1e9
    print(
        f"[PASS] add_rmsnorm_cute (K2 scalar-coalesced, M={M}, D={D}, BF16): "
        f"median={med_us:.3f} us [min={min_us:.3f}, max={max_us:.3f}]  "
        f"eff_bw={gbps:.1f} GB/s  max|err_h|={err_h:.1e}  max|err_y|={err_y:.3e}"
    )
    print("ALL CH14 CUTE TWINS CHECKS PASSED")


if __name__ == "__main__":
    main()
