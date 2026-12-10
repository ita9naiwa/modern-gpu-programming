#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ch11 harness that runs the Python code blocks of the chapter on B300: bench, triton do_bench, determinism setup and bit_equal, the tolerance test, and the risks in train.py.
The source of each block is the same as in chapters/ch11_profiling_debugging_determinism.html. The comments mark only the places that we changed.
verified on NVIDIA B300 (cc 10.3), torch 2.13.0+cu130, Triton 3.7.1. Log: the B300 run record of the chapter
Run:  python labs/ch11_python_blocks_b300.py     (block B4 below sets CUBLAS_WORKSPACE_CONFIG before the CUDA context is created)
"""
import os
# ---- BLOCK B4 (ch11 determinism setup, copied as is): run before the CUDA context is created
import os, torch

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"      # cuBLAS docs, "Results reproducibility": :16:8 or :4096:8. The ch11 .sh lab uses the same value.

torch.manual_seed(0)                                    # Seed every RNG. The python and numpy RNGs need their own seed too.
torch.use_deterministic_algorithms(True)                # An op with no deterministic version raises an error. It does not fail silently.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False                  # Run-time algorithm search can change the results and the speed from run to run.

def bit_equal(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8)))

import sys
import numpy as np
import triton
if not torch.cuda.is_available():
    print("no CUDA GPU on this host: %s needs a GPU (verified on B300) -- skipped" % __file__); sys.exit(0)

RESULTS = []
def report(name, ok, detail=""):
    RESULTS.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

# ---- BLOCK B0 (ch11 bench, copied as is)
def bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()                         # Compile, allocator and library autotune cost the first call. Keep them out of the timing.
    torch.cuda.synchronize()         # Start from a GPU state where the warm-up is done.
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):           # Keep the time of each iteration, not one average over a long run, to see the spread.
        start.record(); fn(); end.record()
        end.synchronize()            # Wait until the event is recorded, so the host cannot get ahead of the GPU.
        times.append(start.elapsed_time(end))   # ms
    times.sort()
    return {"median": times[len(times)//2], "p90": times[int(len(times)*0.9)], "min": times[0], "max": times[-1]}


def main():
    print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "torch", torch.__version__, "triton", triton.__version__)
    # B0: bench() on the ch10 Triton op, M=D=4096 bf16 (the thing ch11 times)
    from ch10_fused_rmsnorm_triton import fused_add_rmsnorm      # the lab's custom_op (same kernel as ch10 section 2)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); r = torch.randn_like(x); w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    st = bench(lambda: fused_add_rmsnorm(x, r, w, 1e-6))
    report("B0 bench() warmup=10 iters=100, fused_add_rmsnorm bf16 4096x4096", st["median"] > 0,
           f"median {st['median']*1e3:.2f} us p90 {st['p90']*1e3:.2f} min {st['min']*1e3:.2f} max {st['max']*1e3:.2f} us")
    # ---- BLOCK B2 (ch11 triton do_bench, copied as is; fused_add_rmsnorm, x, r, w are defined above)
    ms_median, ms_p20, ms_p80 = triton.testing.do_bench(
        lambda: fused_add_rmsnorm(x, r, w, 1e-6),
        quantiles=[0.5, 0.2, 0.8],
    )
    report("B2 triton.testing.do_bench(quantiles=[0.5,0.2,0.8])", ms_median > 0, f"median {ms_median*1e3:.2f} us p20 {ms_p20*1e3:.2f} p80 {ms_p80*1e3:.2f} us")
    # B4: bit_equal on a deterministic GEMM chain, twice; and the atomic index_add_ behavior under deterministic mode
    a = torch.randn(2048, 2048, device="cuda"); b = torch.randn(2048, 2048, device="cuda")
    y1 = a @ b; y2 = a @ b
    report("B4 bit_equal(a@b, a@b) fp32 2048^2 with CUBLAS_WORKSPACE_CONFIG=:4096:8", bit_equal(y1, y2))
    f32 = torch.tensor([1.0, 2.0]); i64 = torch.tensor([1, 2])
    report("B4 torch.equal is NOT a bit comparison ([1.0,2.0] vs [1,2])", torch.equal(f32, i64) and not bit_equal(f32, i64), "torch.equal=True, bit_equal=False")
    idx = torch.randint(0, 1000, (1 << 20,), device="cuda"); vals = torch.randn(1 << 20, device="cuda")
    outs = []
    for _ in range(5):
        o = torch.zeros(1000, device="cuda"); o.index_add_(0, idx, vals); outs.append(o)
    report("B4 index_add_ under use_deterministic_algorithms(True), 5 runs bit-equal", all(bit_equal(outs[0], o) for o in outs[1:]))
    torch.use_deterministic_algorithms(False)
    outs = []
    for _ in range(20):
        o = torch.zeros(1000, device="cuda"); o.index_add_(0, idx, vals); outs.append(o)
    distinct = len({o.cpu().numpy().tobytes() for o in outs})
    torch.use_deterministic_algorithms(True)
    report("B4/B15 index_add_ with deterministic algorithms OFF: distinct result bit patterns over 20 runs (informational; >1 = atomic order)", True, f"distinct={distinct}")
    # B15: the 5 risk items of train.py excerpt, executed: cudnn.benchmark + conv, index_add_, bf16 matmul
    torch.backends.cudnn.benchmark = True
    net = torch.nn.Conv2d(8, 8, 3).cuda(); xin = torch.randn(4, 8, 32, 32, device="cuda")
    ys = [net(xin) for _ in range(3)]
    torch.backends.cudnn.benchmark = False
    report("B15 train.py excerpt: cudnn.benchmark=True conv runs (selection may differ between processes)", True, f"3 calls bit-equal={all(bit_equal(ys[0], q) for q in ys[1:])}")
    # B14 tolerance from the model: K=4096 bf16 GEMM, fp32 accumulate vs float64 NumPy
    K = 4096
    A = torch.randn(256, K, device="cuda", dtype=torch.bfloat16); Bm = torch.randn(K, 256, device="cuda", dtype=torch.bfloat16)
    out = (A @ Bm).cpu().float().numpy()
    ref = A.double().cpu().numpy() @ Bm.double().cpu().numpy()
    U_BF16, U_FP32 = 2.0 ** -8, 2.0 ** -24
    rtol = 2 * (U_BF16 + K ** 0.5 * U_FP32)          # = 0.00782: typical error from output rounding plus fp32 accumulation
    rel_l2 = np.linalg.norm(out.astype(np.float64) - ref) / np.linalg.norm(ref)
    report("B14 test_gemm_bias tolerance from the model (bf16 GEMM K=4096 on B300)", rel_l2 < rtol and np.isfinite(out.astype(np.float32)).all(), f"relative_L2 {rel_l2:.4g} < rtol {rtol:.4g}")
    print("ALL CHECKS PASSED" if all(RESULTS) else "SOME CHECKS FAILED")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
