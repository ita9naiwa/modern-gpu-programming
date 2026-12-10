"""ex01: Roofline, arithmetic intensity, and occupancy (solution module).

Pure Python. Problem file: ../problems/ex01_roofline_occupancy.md
The hardware numbers in this file are for the B300 (SM103) GPU: HBM bandwidth 8 TB/s (vendor), FP32 75 TFLOP/s
(vendor), BF16 dense 2250 TFLOP/s (vendor), 148 SMs, 65536 registers per SM, 2048 threads per SM, 32 blocks per SM,
228 KiB SMEM per SM, and a maximum SM clock of 2.032 GHz (measured). The exercise treats them as given values.
"""
from __future__ import annotations

import math

B300_SM = dict(max_threads=2048, max_blocks=32, regs=65536, smem=228 * 1024, max_warps=64, warp=32)
B300 = dict(bw_tbs=8.0, fp32_tflops=75.0, bf16_tflops=2250.0, num_sms=148, clock_ghz=2.032)


# ---------------------------------------------------------------- Problem 1
def arithmetic_intensity(flops: float, nbytes: float) -> float:
    """AI (arithmetic intensity) = FLOP / byte.

    Vector addition c[i] = a[i] + b[i] in fp32 (4 bytes per value):
    1 FLOP per element. Bytes = 4 (a) + 4 (b) + 4 (c) = 12 B. So AI = 1/12 ≈ 0.0833 FLOP/B.
    SAXPY y = a*x + y: 2 FLOP per element (one fused multiply-add, FMA, does one multiply and one add).
    Bytes = 4 (read x) + 4 (read y) + 4 (write y) = 12 B. So AI = 2/12 = 1/6 ≈ 0.1667 FLOP/B.
    """
    return flops / nbytes


# ---------------------------------------------------------------- Problem 2
def ridge_point(peak_tflops: float, bw_tbs: float) -> float:
    """Ridge point = peak compute / bandwidth. Units: (TFLOP/s) / (TB/s) = FLOP/B.

    FP32: 75 / 8 = 9.375 FLOP/B.  BF16 tensor: 2250 / 8 = 281.25 FLOP/B.
    If AI is below the ridge point, the kernel is memory-bound. If AI is above it, the kernel is compute-bound.
    """
    return peak_tflops / bw_tbs


# ---------------------------------------------------------------- Problem 3
def attainable_tflops(ai: float, peak_tflops: float, bw_tbs: float) -> float:
    """Roofline model: P = min(peak, AI * BW). Units: (FLOP/B) * (TB/s) = TFLOP/s.

    Vector addition (AI = 1/12 FLOP/B): 0.0833 FLOP/B * 8 TB/s = 0.667 TFLOP/s.
    That is far below 75 TFLOP/s, so memory bandwidth sets the limit.
    """
    return min(peak_tflops, ai * bw_tbs)


def classify(ai: float, peak_tflops: float, bw_tbs: float) -> str:
    return "memory-bound" if ai < ridge_point(peak_tflops, bw_tbs) else "compute-bound"


# ---------------------------------------------------------------- Problem 4
def gemm_ai(M: int, N: int, K: int, elem_bytes: int) -> float:
    """Ideal AI of C[M,N] = A[M,K] B[K,N]. Each matrix moves between DRAM and the chip exactly once.

    FLOP = 2MNK. Bytes = (MK + KN + MN) * b, where b is the number of bytes per element.
    M = N = K = 4096, fp16 (b = 2 bytes): 2 * 4096^3 / (3 * 4096^2 * 2) = 4096/3 = 1365.33 FLOP/B.
    That is far above the ridge point of 295 FLOP/B, so the kernel can be compute-bound.
    GEMV (matrix-vector multiply, M = 1, N = K = 8192, fp16): 2 * 8192 * 8192 / ((8192 + 8192*8192 + 8192) * 2) ≈ 0.99977 FLOP/B.
    That kernel is fully memory-bound.
    """
    return 2 * M * N * K / ((M * K + K * N + M * N) * elem_bytes)


def memory_time_us(nbytes: float, bw_tbs: float) -> float:
    """Bytes / bandwidth, in microseconds.

    GEMV (M = 1, 8192 x 8192, fp16): the total of A + B + C is 134,250,496 B.
    Of that, 134,217,728 B is the weight matrix.
    134,250,496 B / (8e12 B/s) = 16.78 us.
    """
    return nbytes / (bw_tbs * 1e12) * 1e6


# ---------------------------------------------------------------- Problem 5
def occupancy(threads_per_block: int, regs_per_thread: int, smem_per_block: int, limits: dict = B300_SM) -> dict:
    """Resident blocks per SM = min(thread limit, register limit, SMEM limit, block-count limit).

    Simplified: this ignores the register allocation unit (rounded up to 256 registers per warp) and the
    SMEM reservation (1 KiB per block, rounded up to 128 B). The full formula is in the Chapter 1 text, section 5.
    For the settings in this exercise, both formulas give the same answer.
    The two formulas can differ. Example: a request of 57 KiB per block. The simple formula gives
    228 // 57 = 4 blocks (values in KiB). The full formula gives 233,472 // (58,368 + 1,024) = 3 blocks (values in bytes).

    Worked example: 256 threads per block, 128 registers per thread, 48 KiB SMEM per block.
    Thread limit:   2048 // 256 = 8 blocks.
    Register limit: 65536 // (256 * 128) = 2 blocks.
    SMEM limit:     228 // 48 = 4 blocks.
    Result: 2 blocks = 16 warps. 16 / 64 warps = 25%. The bottleneck is the register limit.
    """
    warp = limits["warp"]
    warps_per_block = math.ceil(threads_per_block / warp)
    thr = threads_per_block
    by = {
        "threads": limits["max_threads"] // (warps_per_block * warp),
        "registers": limits["regs"] // (thr * regs_per_thread) if regs_per_thread else limits["max_blocks"],
        "smem": limits["smem"] // smem_per_block if smem_per_block else limits["max_blocks"],
        "blocks": limits["max_blocks"],
    }
    blocks = min(by.values())
    limiter = next(k for k in ("threads", "registers", "smem", "blocks") if by[k] == blocks)
    warps = blocks * warps_per_block
    return dict(blocks=blocks, warps=warps, occupancy=warps / limits["max_warps"], limiter=limiter, by=by)


# ---------------------------------------------------------------- Problem 7 (find the bug)
def buggy_occupancy(threads_per_block: int, regs_per_thread: int, smem_per_block: int, limits: dict = B300_SM) -> float:
    """[Buggy version] Occupancy calculation that leaves out the register limit. Problem 7 asks you to find the error."""
    warps_per_block = math.ceil(threads_per_block / limits["warp"])
    blocks = min(limits["max_threads"] // threads_per_block,
                 limits["smem"] // smem_per_block if smem_per_block else limits["max_blocks"],
                 limits["max_blocks"])
    return blocks * warps_per_block / limits["max_warps"]


# ---------------------------------------------------------------- Problem 6
def cycles_to_ns(cycles: float, clock_ghz: float) -> float:
    """Convert cycles to nanoseconds. 600 cycles / 2.032 GHz = 295.28 ns.

    1 GHz = 1 cycle per ns, so one cycle = 1/2.032 ns ≈ 0.492 ns.
    """
    return cycles / clock_ghz


def bytes_in_flight(latency_ns: float, bw_tbs: float) -> float:
    """Little's law: bytes in flight = bandwidth × latency.

    Bytes in flight are bytes that a load has requested but that have not come back yet.
    Latency of 600 cycles at 2.032 GHz = 295.28 ns.
    8e12 B/s × 295.28e-9 s = 2,362,205 B (about 2.36 × 10^6 B). The whole GPU must always keep
    this many bytes in flight to fill the bandwidth.
    """
    return bw_tbs * 1e12 * latency_ns * 1e-9


def warps_to_saturate(latency_ns: float, bw_tbs: float, num_sms: int, bytes_per_warp_load: int) -> int:
    """Number of warp-loads that must be in flight per SM = ceil(in-flight bytes per SM / bytes per warp-load).

    2,362,205 B / 148 SMs = 15,960.8 B per SM. One 128-bit (4xFloat32) warp-load is 32 threads × 16 B = 512 B.
    ceil(15,960.8 / 512) = ceil(31.17) = 32 warps.
    32 warps out of 64 warps per SM is 100 × 32 / 64 = 50.0%.
    (This is the answer to problem 6: (2,362,205, 32, 50.0).)
    This assumes each warp has one load in flight. With ILP (instruction-level parallelism, meaning several
    independent loads per thread), fewer warps are needed. With ILP 2, 16 warps are enough.
    """
    per_sm = bytes_in_flight(latency_ns, bw_tbs) / num_sms
    return math.ceil(per_sm / bytes_per_warp_load)


# ---------------------------------------------------------------- Problem 8 (coding)
def roofline_table(kernels: list, peak_tflops: float, bw_tbs: float) -> list:
    """kernels: list of (name, flops, bytes). Returns a list of (name, ai, bound, attainable_tflops).

    The output keeps the input order.
    """
    out = []
    for name, flops, nbytes in kernels:
        ai = arithmetic_intensity(flops, nbytes)
        out.append((name, ai, classify(ai, peak_tflops, bw_tbs), attainable_tflops(ai, peak_tflops, bw_tbs)))
    return out
