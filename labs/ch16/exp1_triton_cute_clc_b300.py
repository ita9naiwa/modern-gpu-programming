#!/usr/bin/env python3
"""Chapter 16 Experiment 1 (Python DSL companion): CuTe DSL ClcDynamicPersistentTileScheduler
and Triton persistent TMA matmul on Blackwell B300 (SM103).

Runs and benchmarks:
  1. Official CuTe DSL `PersistentDenseGemmKernel` (`dense_gemm_persistent_dynamic.py`,
     `ClcDynamicPersistentTileScheduler`) in 1-CTA (128x256) and 2-CTA (256x128, cluster 2x1)
     modes across T in {148, 160, 296, 308} tiles and T = 592 tiles (M=4736, N=4096, K=8192).
  2. Triton 3.7.1 TMA persistent matmul (`triton.tools.tensor_descriptor.TensorDescriptor`)
     vs PyTorch `torch.matmul` (cuBLASLt) on the same shapes.
"""
from __future__ import annotations

import os
import sys
import time
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

CUTLASS_UPSTREAM = "/mnt/home/hyunsungl/.agents/skills/gpu-kernel-knowledge/upstream/cutlass"
CUTE_DENSE_CLC_DIR = os.path.join(
    CUTLASS_UPSTREAM, "examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm"
)
if os.path.isdir(CUTE_DENSE_CLC_DIR) and CUTE_DENSE_CLC_DIR not in sys.path:
    sys.path.insert(0, CUTE_DENSE_CLC_DIR)

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda


@triton.jit
def triton_tma_persistent_bf16_kernel(
    a_desc, b_desc, c_desc,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    k_tiles = tl.cdiv(K, BLOCK_K)

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m = tile_id // num_pid_n
        pid_n = tile_id % num_pid_n
        offs_m = pid_m * BLOCK_M
        offs_n = pid_n * BLOCK_N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_K
            a = a_desc.load([offs_m, offs_k])
            b = b_desc.load([offs_n, offs_k])
            acc = tl.dot(a, b.T, acc)
        c_desc.store([offs_m, offs_n], acc.to(tl.bfloat16))


def bench_cuda_us(fn, warmup: int = 15, iters: int = 50) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev0[i].record()
        fn()
        ev1[i].record()
    torch.cuda.synchronize()
    times = sorted(e0.elapsed_time(e1) * 1000.0 for e0, e1 in zip(ev0, ev1))
    return times[iters // 2], times[min(iters - 1, int(0.99 * iters))]


def run_triton_persistent(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> tuple[float, float]:
    M, K = a.shape
    N, _ = b.shape
    BM, BN, BK = 128, 256, 64
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    dummy = torch.empty(1, dtype=torch.uint8, device="cuda")
    triton.set_allocator(lambda sz, align, stream: torch.empty(sz, dtype=torch.uint8, device="cuda"))
    a_desc = TensorDescriptor(a, a.shape, a.stride(), [BM, BK])
    b_desc = TensorDescriptor(b, b.shape, b.stride(), [BN, BK])
    c_desc = TensorDescriptor(c, c.shape, c.stride(), [BM, BN])
    grid = (min(num_sms, (M // BM) * (N // BN)),)

    def launch():
        triton_tma_persistent_bf16_kernel[grid](
            a_desc, b_desc, c_desc, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, NUM_SMS=num_sms,
            num_warps=8, num_stages=3,
        )

    launch()
    torch.cuda.synchronize()
    ref = torch.matmul(a, b.T)
    err = (c.float() - ref.float()).abs().max().item()
    assert err < 0.05, f"Triton persistent error {err}"
    return bench_cuda_us(launch)


def run_cute_dsl_clc(M: int, N: int, K: int, use_2cta: bool = False) -> tuple[float, float]:
    from dense_gemm_persistent_dynamic import PersistentDenseGemmKernel

    a_torch = torch.randn((1, M, K), device="cuda", dtype=torch.bfloat16) * 0.25
    b_torch = torch.randn((1, N, K), device="cuda", dtype=torch.bfloat16) * 0.25
    c_torch = torch.zeros((1, M, N), device="cuda", dtype=torch.bfloat16)

    # Permute to (M, K, L), (N, K, L), (M, N, L) with K/N contiguous
    a_mkl = a_torch.permute(1, 2, 0)
    b_nkl = b_torch.permute(1, 2, 0)
    c_mnl = c_torch.permute(1, 2, 0)

    a_cute = from_dlpack(a_mkl, assumed_align=16)
    b_cute = from_dlpack(b_nkl, assumed_align=16)
    c_cute = from_dlpack(c_mnl, assumed_align=16)

    mma_tiler = (256, 128) if use_2cta else (128, 256)
    cluster_mn = (2, 1) if use_2cta else (1, 1)
    gemm = PersistentDenseGemmKernel(
        cutlass.Float32,
        use_2cta,
        mma_tiler,
        cluster_mn,
        use_tma_store=True,
    )
    torch_stream = torch.cuda.current_stream()
    cu_stream = cuda.CUstream(torch_stream.cuda_stream)

    compiled = cute.compile(gemm, a_cute, b_cute, c_cute, cu_stream)
    compiled(a_cute, b_cute, c_cute, cu_stream)
    torch.cuda.synchronize()

    ref = torch.matmul(a_torch[0], b_torch[0].T)
    err = (c_mnl[:, :, 0].float() - ref.float()).abs().max().item()
    assert err < 0.05, f"CuTe DSL CLC error {err}"
    return bench_cuda_us(lambda: compiled(a_cute, b_cute, c_cute, cu_stream))


def main():
    prop = torch.cuda.get_device_properties(0)
    print(f"=== Chapter 16 Exp 1 Python DSLs: CuTe DSL CLC & Triton on {prop.name} ({prop.multi_processor_count} SMs) ===")
    shapes = [
        (148, 37 * 128, 4 * 256, 8192),
        (160, 20 * 128, 8 * 256, 8192),
        (296, 37 * 128, 8 * 256, 8192),
        (308, 44 * 128, 7 * 256, 8192),
        (592, 37 * 128, 16 * 256, 8192),
    ]
    print(f"{'Tiles':<6} {'Shape':<16} {'Backend':<28} | {'Med(us)':>9} {'p99(us)':>9} {'TFLOP/s':>9}")
    for tiles, M, N, K in shapes:
        flops = 2.0 * M * N * K
        a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
        b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25
        c = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

        t_med, t_p99 = run_triton_persistent(a, b, c)
        print(f"{tiles:<6} {f'{M}x{N}x{K}':<16} {'Triton-3.7-TMA-Persistent':<28} | {t_med:9.2f} {t_p99:9.2f} {(flops/(t_med*1e-6))/1e12:9.1f}")

        c1_med, c1_p99 = run_cute_dsl_clc(M, N, K, use_2cta=False)
        print(f"{tiles:<6} {f'{M}x{N}x{K}':<16} {'CuTeDSL-CLC-1CTA-128x256':<28} | {c1_med:9.2f} {c1_p99:9.2f} {(flops/(c1_med*1e-6))/1e12:9.1f}")

        if (M % 256 == 0) and ((M // 256) % 2 == 0 or (M // 128) % 2 == 0):
            try:
                c2_med, c2_p99 = run_cute_dsl_clc(M, N, K, use_2cta=True)
                print(f"{tiles:<6} {f'{M}x{N}x{K}':<16} {'CuTeDSL-CLC-2CTA-256x128':<28} | {c2_med:9.2f} {c2_p99:9.2f} {(flops/(c2_med*1e-6))/1e12:9.1f}")
            except Exception as exc:
                print(f"{tiles:<6} {f'{M}x{N}x{K}':<16} {'CuTeDSL-CLC-2CTA-256x128':<28} | skipped ({exc})")

        pt_med, pt_p99 = bench_cuda_us(lambda: torch.matmul(a, b.T, out=c))
        print(f"{tiles:<6} {f'{M}x{N}x{K}':<16} {'PyTorch-cuBLASLt':<28} | {pt_med:9.2f} {pt_p99:9.2f} {(flops/(pt_med*1e-6))/1e12:9.1f}")
    print("EXP1_PY_DSL_SUCCESS")


if __name__ == "__main__":
    main()
