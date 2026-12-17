#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CuTe Python (nvidia-cutlass-dsl 4.9.0) primary teaching kernel for Chapter 11 §2:
non-causal single-head FlashAttention forward with tiled SMEM K/V and FP32 online softmax,
storing both O (FP16) and logsumexp L = m + log(l) (FP32).

Uses only Constructs #1-19 (ch01-ch09): @cute.kernel, @cute.jit, from_dlpack, cute.compile,
cutlass.Constexpr, cutlass.range_constexpr, cutlass.memory.SmemAllocator, cute.make_layout,
cute.make_rmem_tensor, cute.arch.sync_threads, cute.math.exp / cute.math.log.

Checks: float64 naive attention, torch scaled_dot_product_attention, and L = logsumexp(S).
Times FP16, d=64, N in {1000 (tail mask), 1024, 4096} with CUDA events
(warm-up 10, 11 trials x 20 reps, median/min/max) on NVIDIA B300 (SM103).

Run:  python3 labs/ch11_flash_fwd_cute_b300.py      (needs a GPU + nvidia-cutlass-dsl 4.9.0)
"""
import math, statistics, sys
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

if not torch.cuda.is_available():
    print("no CUDA GPU on this host: %s needs a GPU (verified on B300) -- skipped" % __file__)
    sys.exit(0)


@cute.kernel
def flash_fwd_cute(
    gQ: cute.Tensor,
    gK: cute.Tensor,
    gV: cute.Tensor,
    gO: cute.Tensor,
    gL: cute.Tensor,
    N: cutlass.Int32,
    scale: cutlass.Float32,
    D: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    BN: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()                       # one thread = one query row inside the CTA
    bidx, _, _ = cute.arch.block_idx()                        # one CTA = BM query rows (FA2 loop order)
    row = bidx * BM + tidx

    smem = cutlass.memory.SmemAllocator()
    sK = smem.allocate_tensor(cutlass.Float16, cute.make_layout((BN, D), stride=(D, 1)), 16)
    sV = smem.allocate_tensor(cutlass.Float16, cute.make_layout((BN, D), stride=(D, 1)), 16)

    rQ = cute.make_rmem_tensor(cute.make_layout((D,)), cutlass.Float32)
    rO = cute.make_rmem_tensor(cute.make_layout((D,)), cutlass.Float32)
    rS = cute.make_rmem_tensor(cute.make_layout((BN,)), cutlass.Float32)

    for d in cutlass.range_constexpr(D):
        rQ[d] = cutlass.Float32(gQ[row, d]) if row < N else cutlass.Float32(0.0)
        rO[d] = cutlass.Float32(0.0)

    m_i = cutlass.Float32(-1.0e38)                            # running max (FP32)
    l_i = cutlass.Float32(0.0)                                # running sum of exp (FP32)

    start = cutlass.Int32(0)
    while start < N:                                          # stream K/V tiles through SMEM
        k_row = start + tidx
        if tidx < BN:
            for d in cutlass.range_constexpr(D):
                if k_row < N:
                    sK[tidx, d] = gK[k_row, d]
                    sV[tidx, d] = gV[k_row, d]
                else:
                    sK[tidx, d] = cutlass.Float16(0.0)
                    sV[tidx, d] = cutlass.Float16(0.0)
        cute.arch.sync_threads()

        if row < N:
            tile_max = cutlass.Float32(-1.0e38)
            for j in range(BN):
                if start + j < N:
                    dot = cutlass.Float32(0.0)
                    for d in cutlass.range_constexpr(D):
                        dot = dot + rQ[d] * cutlass.Float32(sK[j, d])
                    s_val = dot * scale
                    rS[j] = s_val
                    if s_val > tile_max:
                        tile_max = s_val
                else:
                    rS[j] = cutlass.Float32(-1.0e38)

            m_new = m_i if m_i > tile_max else tile_max
            alpha = cute.math.exp(m_i - m_new) if l_i > cutlass.Float32(0.0) else cutlass.Float32(0.0)
            l_i = l_i * alpha
            for d in cutlass.range_constexpr(D):
                rO[d] = rO[d] * alpha

            for j in range(BN):
                if start + j < N:
                    p = cute.math.exp(rS[j] - m_new)
                    l_i = l_i + p
                    for d in cutlass.range_constexpr(D):
                        rO[d] = rO[d] + p * cutlass.Float32(sV[j, d])
            m_i = m_new
        cute.arch.sync_threads()
        start = start + BN

    if row < N:
        l_safe = l_i if l_i > cutlass.Float32(0.0) else cutlass.Float32(1.0)
        inv_l = cutlass.Float32(1.0) / l_safe
        for d in cutlass.range_constexpr(D):
            gO[row, d] = cutlass.Float16(rO[d] * inv_l)
        gL[row] = m_i + cute.math.log(l_safe)                 # logsumexp read by backward


@cute.jit
def flash_fwd_launch(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mO: cute.Tensor,
    mL: cute.Tensor,
    N: cutlass.Int32,
    scale: cutlass.Float32,
    D: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    BN: cutlass.Constexpr[int],
):
    grid_x = (N + BM - 1) // BM
    flash_fwd_cute(mQ, mK, mV, mO, mL, N, scale, D, BM, BN).launch(
        grid=(grid_x, 1, 1),
        block=(BM, 1, 1),
    )


def compile_for(q, k, v, o, L, BM=64, BN=32):
    N, d = q.shape
    scale = 1.0 / math.sqrt(d)
    mQ, mK, mV, mO, mL = (from_dlpack(t) for t in (q, k, v, o, L))
    compiled = cute.compile(flash_fwd_launch, mQ, mK, mV, mO, mL, N, scale, d, BM, BN)
    return compiled, mQ, mK, mV, mO, mL, N, scale


def bench(fn, warm=10, trials=11, reps=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / reps * 1000.0)
    return statistics.median(ts), min(ts), max(ts)


def main():
    print(
        "device:",
        torch.cuda.get_device_name(0),
        torch.cuda.get_device_capability(0),
        "torch",
        torch.__version__,
        "cutlass",
        cutlass.__version__,
    )
    torch.manual_seed(0)
    d = 64
    ok = True
    for N in (1000, 1024, 4096):
        q, k, v = (torch.randn(N, d, device="cuda", dtype=torch.float16) for _ in range(3))
        o = torch.empty_like(q)
        L = torch.empty(N, device=q.device, dtype=torch.float32)
        compiled, mQ, mK, mV, mO, mL, N_val, scale = compile_for(q, k, v, o, L, BM=64, BN=32)
        compiled(mQ, mK, mV, mO, mL, N_val, scale)
        torch.cuda.synchronize()

        qd, kd, vd = (x.double() for x in (q, k, v))
        S = qd @ kd.T / math.sqrt(d)
        ref = torch.softmax(S, -1) @ vd
        Lref = torch.logsumexp(S, -1)
        sdpa = torch.nn.functional.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]
        e64 = (o.double() - ref).abs().max().item()
        esd = (o.float() - sdpa.float()).abs().max().item()
        eL = (L.double() - Lref).abs().max().item()
        good = e64 < 5e-3 and esd < 5e-3 and eL < 1e-3
        ok &= good

        t_k = bench(lambda: compiled(mQ, mK, mV, mO, mL, N_val, scale))
        t_s = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None]))
        flop = 4.0 * N * N * d
        print(f"N={N} d={d} fp16 non-causal: max|O-ref64|={e64:.2e} max|O-sdpa|={esd:.2e} max|L-lse|={eL:.2e} {'PASS' if good else 'FAIL'}")
        print(
            f"   time us median[min,max]: cute-python scalar teaching {t_k[0]:.2f} [{t_k[1]:.2f},{t_k[2]:.2f}] "
            f"({flop / t_k[0] / 1e6:.2f} TFLOP/s, FLOP={flop:.3e})   "
            f"torch SDPA {t_s[0]:.2f} [{t_s[1]:.2f},{t_s[2]:.2f}]"
        )
    print("ALL CHECKS PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
