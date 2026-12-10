#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Harness that runs the `flash_fwd` Triton kernel from section 2 of chapter 9 as is.
The kernel uses the FA2 loop order, and it also stores the logsumexp L.
The kernel source is the same as the code block in chapters/ch09_flash_attention_sparse.html
(its first line is `import triton, triton.language as tl`).
Checks: float64 naive attention, torch scaled_dot_product_attention, and L = logsumexp(S).
The script times fp16, d=64, N in {1000 (tail mask), 1024, 4096} with CUDA events
(warm-up 10, 11 trials x 20 reps, median/min/max).
verified on NVIDIA B300 (cc 10.3), torch 2.13.0+cu130, Triton 3.7.1. Log: the B300 run record of the chapter
Run:  python3 labs/ch09_flash_fwd_chapter_b300.py      (needs a GPU)
"""
import math, statistics, sys
import torch
import triton, triton.language as tl
if not torch.cuda.is_available():
    print("no CUDA GPU on this host: %s needs a GPU (verified on B300) -- skipped" % __file__); sys.exit(0)


@triton.jit
def flash_fwd(Q, K, V, O, L, stride_m, N, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)                                    # one program = one block of query rows (the FA2 loop order)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_m[:, None] * stride_m + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)           # running max (kept in FP32)
    l_i = tl.zeros([BM], tl.float32)                         # running sum of exp (kept in FP32)
    acc = tl.zeros([BM, D], tl.float32)                      # running weighted sum (kept in FP32)
    for start in range(0, N, BN):                            # load K/V tiles into SRAM one after another
        offs_n = start + tl.arange(0, BN)
        k = tl.load(K + offs_n[None, :] * stride_m + offs_d[:, None], mask=offs_n[None, :] < N, other=0.0)
        v = tl.load(V + offs_n[:, None] * stride_m + offs_d[None, :], mask=offs_n[:, None] < N, other=0.0)
        s = tl.dot(q, k) * scale                             # [BM, BN] scores: S exists only in registers or SMEM
        s = tl.where(offs_n[None, :] < N, s, float("-inf"))   # mask columns outside the range with -inf
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)   # avoid (-inf)-(-inf)=NaN in fully masked rows
        alpha = tl.exp(m_i - m_safe)                         # 0 if m_i is -inf
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)                  # empty row -> output 0
    tl.store(O + offs_m[:, None] * stride_m + offs_d[None, :], (acc / l_safe[:, None]).to(O.dtype.element_ty), mask=offs_m[:, None] < N)
    tl.store(L + offs_m, m_i + tl.log(l_safe), mask=offs_m < N)   # logsumexp that the backward pass uses


def run(q, k, v, BM=64, BN=64):
    N, d = q.shape
    o = torch.empty_like(q)
    L = torch.empty(N, device=q.device, dtype=torch.float32)
    flash_fwd[(triton.cdiv(N, BM),)](q, k, v, o, L, q.stride(0), N, 1.0 / math.sqrt(d), D=d, BM=BM, BN=BN)
    return o, L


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
        b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) / reps * 1000)  # us per call
    return statistics.median(ts), min(ts), max(ts)


def main():
    print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "torch", torch.__version__, "triton", triton.__version__)
    torch.manual_seed(0)
    d = 64
    ok = True
    for N in (1000, 1024, 4096):
        q, k, v = (torch.randn(N, d, device="cuda", dtype=torch.float16) for _ in range(3))
        o, L = run(q, k, v)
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
        t_k = bench(lambda: run(q, k, v))
        t_s = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None]))
        flop = 4.0 * N * N * d  # 2 matmuls x 2 N^2 d FLOP (non-causal)
        print(f"N={N} d={d} fp16 non-causal: max|O-ref64|={e64:.2e} max|O-sdpa|={esd:.2e} max|L-lse|={eL:.2e} {'PASS' if good else 'FAIL'}")
        print(f"   time us median[min,max]: chapter kernel {t_k[0]:.2f} [{t_k[1]:.2f},{t_k[2]:.2f}] ({flop / t_k[0] / 1e6:.1f} TFLOP/s, FLOP={flop:.3e})   torch SDPA {t_s[0]:.2f} [{t_s[1]:.2f},{t_s[2]:.2f}]")
    print("ALL CHECKS PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
