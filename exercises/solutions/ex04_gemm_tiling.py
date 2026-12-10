"""ex04: GEMM tile size, SMEM capacity, register pressure, and AI at each ladder step (solution module).

Problem file: ../problems/ex04_gemm_tiling.md   (uses NumPy only; it runs on the CPU)
The SMEM limit per block is 227 KiB (the whole SM has 228 KiB). The bandwidth and the compute roof are the B300
values of the Chapter 7 (`chapters/ch07.tex`) constants table: 8 TB/s HBM (vendor), 2,250 TFLOP/s dense BF16, 148 SMs.
"""
from __future__ import annotations

import math

import numpy as np

SMEM_BYTES = 227 * 1024              # the largest opt-in SMEM one block can use (232448 B)


# ---------------------------------------------------------------- Problem 1
def smem_bytes(BM: int, BN: int, BK: int, elem_bytes: int, stages: int = 1) -> int:
    """One `SmemAllocator` stage holds an A tile of BM × BK and a B tile of BK × BN. Total = stages × (BM·BK + BK·BN) × element bytes.

    128 × 128 × 32 fp32, 1 stage: (4096 + 4096) × 4 = 32768 B (32 KiB).
    128 × 256 × 64 fp16, 4 stages: (8192 + 16384) × 2 × 4 = 196608 B (192 KiB), which is at most 227 KiB.
    With 5 stages it is 245760 B, which is over the limit.
    """
    return stages * (BM * BK + BK * BN) * elem_bytes


def max_stages(BM: int, BN: int, BK: int, elem_bytes: int, smem: int = SMEM_BYTES) -> int:
    return smem // smem_bytes(BM, BN, BK, elem_bytes)


# ---------------------------------------------------------------- Problem 2
def tile_ai(BM: int, BN: int, elem_bytes: int) -> float:
    """AI of global-memory requests when one block consumes its tiles along K. Assumes no L2 reuse. Unit: FLOP/B.

    FLOP = 2·BM·BN·K. Bytes = (BM + BN)·K·b. So AI = 2·BM·BN / ((BM + BN)·b).
    fp32: 1 × 1 gives 0.25, 32 × 32 gives 8, 64 × 64 gives 16, 128 × 128 gives 32 FLOP/B.
    bf16 with a 256 × 256 tile gives 128 FLOP/B.
    """
    return 2 * BM * BN / ((BM + BN) * elem_bytes)


LADDER = [  # (name, BM, BN, elem_bytes): the block tile that each step of the Chapter 7 CuTe Python ladder assumes
    ("naive", 1, 1, 4), ("coalesced", 1, 1, 4), ("smem_tiled", 32, 32, 4), ("blocktile_1d", 64, 64, 4),
    ("blocktile_2d", 128, 128, 4), ("vectorized", 128, 128, 4), ("tensor_core", 256, 256, 2),
]


def ladder_ai() -> dict:
    return {name: tile_ai(bm, bn, b) for name, bm, bn, b in LADDER}


# ---------------------------------------------------------------- Problem 3
def blocktile_config(BM: int, BN: int, TM: int, TN: int) -> dict:
    """2D blocktile: one thread accumulates a TM × TN output in registers (`cute.make_rmem_tensor`).

    threads = BM·BN / (TM·TN). Accumulator registers = TM·TN.
    The minimum registers for one step of the dot product = TM·TN + TM + TN (TM pieces of A plus TN pieces of B).
    For 128 × 128 with an 8 × 8 thread tile: threads = 256, accumulators = 64, minimum = 80.
    Address and loop variables add overhead, so the real compiled code uses more registers than this.
    """
    assert BM % TM == 0 and BN % TN == 0
    return dict(threads=BM * BN // (TM * TN), acc_regs=TM * TN, min_regs=TM * TN + TM + TN)


# ---------------------------------------------------------------- Problem 4
def gmem_traffic_bytes(M: int, N: int, K: int, BM: int, BN: int, elem_bytes: int) -> int:
    """Bytes of A and B that a tiled GEMM reads from global memory, with no cache reuse = (number of blocks) × (BM + BN)·K·b.

    M = N = K = 4096, tile 128 × 128, fp32: 1024 blocks × 256 × 4096 × 4 = 4,294,967,296 B.
    Naive (no reuse, each element read 2K times): 2·M·N·K·b = 549,755,813,888 B.
    That is a factor of 128 more (the factor is 2·BM·BN/(BM + BN)).
    """
    return math.ceil(M / BM) * math.ceil(N / BN) * (BM + BN) * K * elem_bytes


def naive_traffic_bytes(M: int, N: int, K: int, elem_bytes: int) -> int:
    return 2 * M * N * K * elem_bytes


# ---------------------------------------------------------------- Problem 5
def num_waves(M: int, N: int, BM: int, BN: int, num_sms: int) -> dict:
    """Number of waves and wave-quantization efficiency = tiles / (waves × SMs). Waves are the tiles divided by the SM count, rounded up. Assumes one block per SM.

    Output of 4096 × 4096 with a 128 × 128 tile: 1024 tiles / 148 SMs = 6.92, so 7 waves. Efficiency = 1024 / 1036 = 98.84%.
    With a 128 × 256 tile: 512 tiles, ceil(512 / 148) = 4 waves, and 512 / 592 = 86.49%. The larger tile is less efficient here.
    Efficiency depends on the remainder of (tiles / SM count).
    """
    tiles = math.ceil(M / BM) * math.ceil(N / BN)
    waves = math.ceil(tiles / num_sms)
    return dict(tiles=tiles, waves=waves, efficiency=tiles / (waves * num_sms))


# ---------------------------------------------------------------- Problem 6
def tiled_gemm(A: np.ndarray, B: np.ndarray, BM: int, BN: int, BK: int) -> np.ndarray:
    """CPU reference for a block-tiled GEMM. It must give the right answer even when M, N, or K is not a multiple of the tile size. Edge tiles are cut short.

    For each output tile, start with acc = 0. Walk along K in steps of BK and do acc += A_tile @ B_tile.
    The last K tile can be shorter than BK.
    """
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = np.zeros((M, N), dtype=np.result_type(A, B, np.float32))
    for m0 in range(0, M, BM):
        for n0 in range(0, N, BN):
            acc = np.zeros((min(BM, M - m0), min(BN, N - n0)), dtype=C.dtype)
            for k0 in range(0, K, BK):
                acc += A[m0:m0 + BM, k0:k0 + BK] @ B[k0:k0 + BK, n0:n0 + BN]
            C[m0:m0 + BM, n0:n0 + BN] = acc
    return C


def buggy_tiled_gemm(A: np.ndarray, B: np.ndarray, BM: int, BN: int, BK: int) -> np.ndarray:
    """[Buggy version] The K loop runs only `K // BK` times. If K is not a multiple of BK, the tail (K % BK) is skipped."""
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=np.result_type(A, B, np.float32))
    for m0 in range(0, M, BM):
        for n0 in range(0, N, BN):
            acc = np.zeros((min(BM, M - m0), min(BN, N - n0)), dtype=C.dtype)
            for kt in range(K // BK):
                k0 = kt * BK
                acc += A[m0:m0 + BM, k0:k0 + BK] @ B[k0:k0 + BK, n0:n0 + BN]
            C[m0:m0 + BM, n0:n0 + BN] = acc
    return C


# ---------------------------------------------------------------- Problem 7
def gemm_time_lower_bound_us(M: int, N: int, K: int, elem_bytes: int, peak_tflops: float, bw_tbs: float) -> dict:
    """Lower bound on time = max(FLOP / peak, ideal bytes / bandwidth). Example: 4096³ fp16 with 2,250 TFLOP/s and 8 TB/s.

    Compute: 2 × 4096³ / 2.25e15 = 61.08 us. Memory: 3 × 4096² × 2 B / 8e12 = 12.58 us.
    So the kernel is compute-bound, and the lower bound is 61.08 us.

    Part (b), measured values of Chapter 1: 1,770.6 TFLOP/s and 6.7207 TB/s (6,720.7 GB/s).
    Compute: 2 × 4096³ / 1.7706e15 = 137,438,953,472 / 1.7706e15 = 77.62 us.
    Memory: 100,663,296 B / 6.7207e12 B/s = 14.98 us.
    Ridge point: 1,770.6 / 6.7207 = 263.45, which is 263.5 FLOP/B.
    The compute bound is still larger, so the kernel is still compute-bound.
    """
    t_c = 2 * M * N * K / (peak_tflops * 1e12) * 1e6
    t_m = (M * K + K * N + M * N) * elem_bytes / (bw_tbs * 1e12) * 1e6
    return dict(compute_us=t_c, memory_us=t_m, bound_us=max(t_c, t_m), limiter="compute" if t_c >= t_m else "memory",
                ridge_flop_per_b=peak_tflops / bw_tbs)
