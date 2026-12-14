# -*- coding: utf-8 -*-
"""Analytical verification core for the Chapter 13 (`ch14` semantic ID) practice problems (plain Python).

Matches the inline drills and end-of-chapter practice problems in Chapter 13 (`chapters/ch13.tex`) and `exercises/problems/ex14_python_native_cuda.md`.
The timings, rates, and ncu values come from the B300 measurements in `labs/ch14_evidence/` and `labs/ch14_cute_twins_b300.log`.
This module recalculates each answer from those numbers. The numbering follows the chapter.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex14_python_native_cuda import b5_next_pow2, b5_padding  # noqa: E402


# ---------------------------------------------------------------- constants
ELEM_BYTES_BF16 = 2              # one bf16 value takes 2 B
FP32_BYTES = 4                   # one FP32 value takes 4 B
KIB = 1024                       # 1 KiB = 1024 B
MIB = 1024 ** 2                  # 1 MiB = 1024^2 B
REG_FILE_PER_SM = 65536          # 64 K 32-bit registers per SM
WARP_THREADS = 32                # threads per warp
MAX_THREADS_PER_SM = 2048        # resident threads per SM (64 warps)


def ctas_per_sm(regs_per_thread: int, threads_per_cta: int) -> int:
    """Estimate full-warp CTA residency from the register, thread and block budgets."""
    warps = (threads_per_cta + 31) // 32
    allocated = ((regs_per_thread * 32 + 255) // 256) * 256 * warps
    return min(32, REG_FILE_PER_SM // allocated, MAX_THREADS_PER_SM // (warps * 32))


def occupancy_percent(regs_per_thread: int, threads_per_cta: int) -> float:
    """Fraction of warp slots occupied, in percent."""
    warps = (threads_per_cta + 31) // 32
    return 100.0 * ctas_per_sm(regs_per_thread, threads_per_cta) * warps / 64


# ---------------------------------------------------------------- Practice 1: bytes of one row
def p1_row_bytes(d: int = 4096, arrays: int = 4, elem_bytes: int = ELEM_BYTES_BF16) -> int:
    """One row of the fused kernel: four arrays (x, r, h, y) with d bf16 values each."""
    return arrays * d * elem_bytes


def p1_row_kib(d: int = 4096) -> float:
    """The same row in KiB (1024 B)."""
    return p1_row_bytes(d) / KIB


# ---------------------------------------------------------------- Practice 2: two ncu reports
def p2_rate_gbs(read_mb: float, write_mb: float, duration_us: float) -> float:
    """DRAM rate in GB/s. One MB per us is 1000 GB/s, so the rate is (read + write) x 1000 / duration."""
    return (read_mb + write_mb) * 1000.0 / duration_us


def p2_duration_ratio(slow_us: float, fast_us: float) -> float:
    """Ratio of two durations: the slow duration divided by the fast duration."""
    return slow_us / fast_us


# ---------------------------------------------------------------- Practice 3: 16-byte loads
def p3_values_per_load(vector_bytes: int = 16, elem_bytes: int = ELEM_BYTES_BF16) -> int:
    """One LDG.E.128 moves 16 B, which is 8 bf16 values."""
    return vector_bytes // elem_bytes


def p3_elements_per_thread(block_cols: int = 4096, threads: int = 128) -> int:
    """Elements of the block that one thread loads for one tensor: block columns / threads."""
    return block_cols // threads


def p3_loads_per_tensor(block_cols: int = 4096, threads: int = 128) -> int:
    """LDG.E.128 instructions that one thread issues for one tensor."""
    return p3_elements_per_thread(block_cols, threads) // p3_values_per_load()


def p3_total_loads(tensors: int = 3, block_cols: int = 4096, threads: int = 128) -> int:
    """LDG.E.128 instructions that one thread issues for all input tensors."""
    return tensors * p3_loads_per_tensor(block_cols, threads)


# ---------------------------------------------------------------- Practice 4: register change
def p4_blocks_and_occupancy(regs_per_thread: int, threads_per_cta: int = 128) -> tuple:
    """Return (blocks per SM, theoretical occupancy in percent) for the given registers per thread."""
    return ctas_per_sm(regs_per_thread, threads_per_cta), occupancy_percent(regs_per_thread, threads_per_cta)


# ---------------------------------------------------------------- Practice 5: byte model
def p5_bytes_per_call(m: int = 4096, d: int = 4096) -> int:
    """Bytes of one call: 8 B per matrix element (x, r, h, y at 2 B each), plus w (2 B per column)
    and rstd (4 B per row)."""
    return 8 * m * d + 2 * d + 4 * m


def p5_rate_gbs(bytes_moved: float, time_us: float) -> float:
    """Effective bandwidth in GB/s (SI, 10^9 B/s): bytes divided by time."""
    return bytes_moved / (time_us * 1e-6) / 1e9


# ---------------------------------------------------------------- Practice 6: divisor bug
def p6_mean_factor(d: int = 4000, tile_n: int = 4096) -> float:
    """Wrong mean divided by the correct mean: D / TILE_N."""
    return d / tile_n


def p6_rstd_factor(d: int = 4000, tile_n: int = 4096) -> float:
    """rstd = 1 / sqrt(mean). A smaller mean makes rstd larger by the factor sqrt(TILE_N / D)."""
    return math.sqrt(tile_n / d)


def p6_y_error_percent(d: int = 4000, tile_n: int = 4096) -> float:
    """Relative error of y in percent. It equals the rstd factor minus 1, in percent."""
    return (p6_rstd_factor(d, tile_n) - 1.0) * 100.0


def p6_y_factor(mean: float, eps: float = 1e-6, d: int = 4000, tile_n: int = 4096) -> float:
    """Exact factor of y for a given correct mean: sqrt((mean + eps) / (mean x D / TILE_N + eps))."""
    return math.sqrt((mean + eps) / (mean * d / tile_n + eps))


# ---------------------------------------------------------------- Practice 7: D = 5000 padding and time
def p7_tile_cols(d: int = 5000) -> int:
    """Tile width for the row: the next power of 2 that is at least D. It is 8192 for D = 5000."""
    return b5_next_pow2(d)


def p7_padding_share_percent(d: int = 5000) -> float:
    """Share of the tile that holds padding, in percent."""
    return 100.0 * b5_padding(d) / b5_next_pow2(d)


def p7_time_ratio(cutile_us: float = 96.926, triton_us: float = 70.547) -> float:
    """Time ratio: cuTile time divided by Triton time."""
    return cutile_us / triton_us


# ---------------------------------------------------------------- Practice 8: copy gap
COPY_VALUES = 2 ** 26            # n = 2^26 FP32 values


def p8_bytes_per_copy(n: int = COPY_VALUES) -> int:
    """One copy reads one FP32 value and writes one: 2 x 4 B = 8 B per value."""
    return n * 2 * FP32_BYTES


def p8_rate_gbs(bytes_moved: int, time_ms: float) -> float:
    """Rate in GB/s (SI): bytes divided by time, with the time in ms."""
    return bytes_moved / (time_ms * 1e-3) / 1e9


def p8_time_ratio(strided_ms: float = 2.2694, coalesced_ms: float = 0.1964) -> float:
    """Time ratio: strided copy time divided by coalesced copy time."""
    return strided_ms / coalesced_ms


# ---------------------------------------------------------------- Practice 9: GEMM TFLOP/s
def p9_gemm_flop(m: int = 4096, n: int = 4096, k: int = 4096) -> int:
    """GEMM FLOP count: 2 x M x N x K (one multiply and one add for each step)."""
    return 2 * m * n * k


def p9_tflops(flop: int, time_us: float) -> float:
    """TFLOP/s = FLOP divided by seconds, then divided by 10^12."""
    return flop / (time_us * 1e-6) / 1e12


def p9_share_percent(kernel_us: float = 124.408, library_us: float = 78.904) -> float:
    """Share of the library rate that the kernel reaches, in percent: library time / kernel time x 100."""
    return 100.0 * library_us / kernel_us


# ---------------------------------------------------------------- Practice 10: attention FLOP
def p10_attention_flop(z: int = 4, h: int = 32, n: int = 4096, d: int = 64) -> int:
    """Attention FLOP count: 4 x Z x H x N^2 x d (two matrix products, 2 FLOP per multiply and add)."""
    return 4 * z * h * n * n * d


def p10_share_percent(kernel_us: float = 788.435, library_us: float = 519.901) -> float:
    """Share of the SDPA rate that the Triton kernel reaches, in percent."""
    return 100.0 * library_us / kernel_us


# ---------------------------------------------------------------- Practice 11: warp sum
def p11_shuffle_offsets(width: int = WARP_THREADS) -> list:
    """Offsets of the __shfl_down_sync loop: 16, 8, 4, 2, 1 for a warp of 32 lanes."""
    out = []
    off = width // 2
    while off >= 1:
        out.append(off)
        off //= 2
    return out


def p11_atomic_adds_per_block(threads: int = 256) -> int:
    """One atomicAdd for each warp of the block: threads / 32."""
    return threads // WARP_THREADS


def p12_tile_bytes(tile_n: int = 4096, elem_bytes: int = 2) -> int:
    """One bf16 tile of TILE_N values (D = 4000 rounds up to 4096): 4096 x 2 B = 8,192 B."""
    return tile_n * elem_bytes


def p12_lds128_passes(tile_bytes: int = 8192, threads: int = 256, per_read: int = 16) -> int:
    """LDS.128 passes when each of 256 threads reads 16 B per pass: 8,192 / (256 x 16) = 2."""
    return tile_bytes // (threads * per_read)


# Panel A ratings (Table 12.1) for the Hopper input of Practice 13. Weights: GPU 3, control 3, autotuning 1, PyTorch 3, maturity 1, CUDA C++ 3.
P13_WEIGHTS = {"gpu": 3, "ctrl": 3, "auto": 1, "torch": 3, "mature": 1, "cpp": 3}
P13_CUDACORE_HOPPER = {"gpu": 2, "ctrl": 3, "auto": 0, "torch": 3, "mature": 3, "cpp": 3}
P13_CUTILE_HOPPER = {"gpu": 1, "ctrl": 1, "auto": 1, "torch": 2, "mature": 2, "cpp": 1}


def p13_score(rates: dict) -> int:
    """Score = sum of rating x weight over the six criteria."""
    return sum(rates[c] * P13_WEIGHTS[c] for c in P13_WEIGHTS)


def p13_max_score() -> int:
    """3 x (3 + the sum of the other weights) = 3 x (3 + 3 + 1 + 3 + 1 + 3) = 42."""
    return 3 * (3 + sum(v for c, v in P13_WEIGHTS.items() if c != "gpu"))
