"""Answer module for the Chapter 7 (`chapters/ch07.tex`, formerly ch04) GEMM optimization ladder practice problems (standard library only, no GPU run needed).

The problem text is in the GEMM tiling exercise file, in the practice section.
The Chapter 7 practice section has the same problems.

Hardware constants. The module uses the B300 (SM103) values of the Chapter 7 constants table:
  - B300: 148 SMs, HBM bandwidth 8 TB/s (vendor, SI decimal), dense BF16 2,250 TFLOP/s, FP32 75 TFLOP/s.
    The FP32 value is 600 TFLOP/s divided by 8 GPUs in the HGX table. The BF16 value is 36 PFLOP/s sparse, halved, divided by 8.
  - Shared memory per SM: 228 KiB = 233472 bytes. Maximum per block: 227 KiB = 232448 bytes (opt-in).
    These values are measured on the B300 (log ch01_01_run.log, "smem / SM : 228 KiB").
  - Registers per SM: 65536. Maximum registers per thread: 255. Source: Chapter 7 and the Hopper/Blackwell tuning guides.
  - Maximum threads per block: 1024.
  - Estimate of registers per thread: TM * TN + TM + TN + 24 (`make_rmem_tensor` fragments plus loop/address state).
    The real count comes from `CUTE_DSL_KEEP=ptx` and `ptxas -v`.
"""
from __future__ import annotations

import math
from itertools import product
from statistics import median

B300_SMS = 148
SMEM_PER_SM = 233472          # 228 KiB
SMEM_PER_BLOCK_MAX = 232448   # 227 KiB
REGS_PER_SM = 65536
MAX_REGS_PER_THREAD = 255
MAX_THREADS_PER_BLOCK = 1024
BW_TBS = 8.0
PEAK_BF16_TFLOPS = 2250.0
PEAK_FP32_TFLOPS = 75.0


# ---------------------------------------------------------------- P1 (log diagnosis: pipeline shared memory)
def stage_bytes(BM: int, BN: int, BK: int, elem_bytes: int) -> int:
    """Bytes in one `SmemAllocator` pipeline stage: the A tile (BM x BK) plus the B tile (BK x BN)."""
    return (BM * BK + BK * BN) * elem_bytes


def check_pipeline_smem(BM: int, BN: int, BK: int, elem_bytes: int, stages: int) -> dict:
    """For a chosen number of stages, the total shared memory of the block, whether it is over the per-block limit,
    and the number of blocks per SM that the shared memory allows.

    Steps: one stage uses stage_bytes bytes. The block uses stages times that. Compare the total with the limit.
    Blocks per SM = shared memory per SM divided by the block total (rounded down).
    """
    per = stage_bytes(BM, BN, BK, elem_bytes)
    total = stages * per
    return dict(
        stage_bytes=per,
        total=total,
        fits_block=total <= SMEM_PER_BLOCK_MAX,
        over_by=max(0, total - SMEM_PER_BLOCK_MAX),
        blocks_per_sm=SMEM_PER_SM // total if total else 0,
    )


def max_stages_per_block(BM: int, BN: int, BK: int, elem_bytes: int) -> int:
    """Largest number of stages that fit in the per-block shared memory limit (rounded down)."""
    return SMEM_PER_BLOCK_MAX // stage_bytes(BM, BN, BK, elem_bytes)


# ---------------------------------------------------------------- P2 (design: prune the tuning search space)
P2_BM = (64, 128, 256)
P2_BN = (64, 128, 256)
P2_BK = (16, 32, 64)
P2_TILE = ((4, 4), (8, 4), (8, 8))   # (TM, TN): output elements per thread
P2_STAGES = 2
P2_ELEM = 2                           # bf16: 2 bytes per element
P2_MIN_BLOCKS_BY_REGS = 2             # Rule for this problem only: at least 2 blocks per SM. It does not guarantee speed.


def config_reject_reason(BM, BN, BK, TM, TN, stages=P2_STAGES, elem_bytes=P2_ELEM):
    """Check a configuration in this order: shape, threads, registers per thread, registers per block, shared memory, occupancy.

    A configuration that passes returns (None, info dict). A rejected one returns (reason string, {}).
    """
    if BM % TM or BN % TN:
        return "shape", {}
    # Threads per block = number of output tiles of size TM x TN. It must be a whole number of warps (32 threads).
    threads = (BM // TM) * (BN // TN)
    if threads > MAX_THREADS_PER_BLOCK or threads % 32:
        return "threads", {}
    regs_thread = TM * TN + TM + TN + 24
    if regs_thread > MAX_REGS_PER_THREAD:
        return "regs_thread", {}
    regs_block = threads * regs_thread
    if regs_block > REGS_PER_SM:
        return "regs_block", {}
    smem = stages * stage_bytes(BM, BN, BK, elem_bytes)
    if smem > SMEM_PER_BLOCK_MAX:
        return "smem", {}
    blocks_by_regs = REGS_PER_SM // regs_block
    if blocks_by_regs < P2_MIN_BLOCKS_BY_REGS:
        return "occupancy", {}
    info = dict(
        BM=BM, BN=BN, BK=BK, TM=TM, TN=TN,
        threads=threads,
        regs_thread=regs_thread,
        regs_block=regs_block,
        smem=smem,
        blocks_by_regs=blocks_by_regs,
        blocks_by_smem=SMEM_PER_SM // smem,
        # Arithmetic intensity of the tile: FLOP per byte loaded, 2 * BM * BN / ((BM + BN) * elem_bytes).
        ai=2 * BM * BN / ((BM + BN) * elem_bytes),
    )
    return None, info


def prune_tile_configs() -> dict:
    """Check all 81 candidates (3 x 3 x 3 x 3). Return total, survivors (list), reasons (count of each reason), and best.

    Ranking: the highest tile arithmetic intensity first. For a tie, the most blocks per SM from registers.
    For a tie again, the smallest shared memory.
    """
    reasons: dict[str, int] = {"ok": 0, "shape": 0, "threads": 0, "regs_thread": 0, "regs_block": 0, "smem": 0, "occupancy": 0}
    survivors = []
    total = 0
    for BM, BN, BK, (TM, TN) in product(P2_BM, P2_BN, P2_BK, P2_TILE):
        total += 1
        reason, info = config_reject_reason(BM, BN, BK, TM, TN)
        if reason is None:
            reasons["ok"] += 1
            survivors.append(info)
        else:
            reasons[reason] += 1
    best = sorted(survivors, key=lambda d: (-d["ai"], -d["blocks_by_regs"], d["smem"]))[0]
    return dict(total=total, survivors=survivors, reasons=reasons, best=best)


# ---------------------------------------------------------------- P3 (judge an ncu table: ladder step)
def ladder_step(m: dict) -> str:
    """Judge one kernel from its ncu-style metrics and return its ladder step.

    This is a teaching rule. Check it with measurements.
    Keys of m: dram_pct, compute_pct, tensor_pct, top_stall (the name of the top stall reason).
    """
    if m["tensor_pct"] < 1 and m["compute_pct"] >= 70 and m["top_stall"] == "Math Pipe Throttle":
        return "tensor_core"          # CUDA cores are saturated. Use another unit (step 9).
    if m["top_stall"] == "Long Scoreboard" and m["dram_pct"] >= 60:
        return "smem_tiling"          # Waiting on global memory and bandwidth is saturated. Reuse is too low (step 3).
    if m["top_stall"] in ("MIO Throttle", "Short Scoreboard"):
        return "blocktile_2d"         # Too many shared-memory load instructions (steps 4 and 5, from 1D to 2D).
    if m["top_stall"] == "Barrier":
        return "double_buffer"        # Waiting at arch.sync_threads() means loads and compute do not overlap (step 8).
    return "profile_more"


P3_KERNELS = {
    "A_smem_tiled_fp32": dict(dram_pct=35.0, compute_pct=25.0, tensor_pct=0.0, top_stall="MIO Throttle"),
    "B_blocktile_fp32": dict(dram_pct=20.0, compute_pct=62.0, tensor_pct=0.0, top_stall="Barrier"),
    "C_coalesced_no_smem": dict(dram_pct=75.0, compute_pct=12.0, tensor_pct=0.0, top_stall="Long Scoreboard"),
    "D_blocktile_fp32_v2": dict(dram_pct=18.0, compute_pct=88.0, tensor_pct=0.0, top_stall="Math Pipe Throttle"),
}


def classify_kernels() -> dict:
    """Ladder step of each kernel in P3_KERNELS."""
    return {name: ladder_step(m) for name, m in P3_KERNELS.items()}


P3_TIME_MS = {"A_smem_tiled_fp32": 12.76, "B_blocktile_fp32": 3.65, "C_coalesced_no_smem": 19.10, "D_blocktile_fp32_v2": 2.60}
P3_MNK = (4096, 4096, 4096)


def sm_pct_upper_bound_tflops(compute_pct: float, peak_tflops: float = PEAK_FP32_TFLOPS) -> float:
    """Upper bound of the achieved FP32 TFLOP/s: Compute (SM) % times the FP32 peak (TFLOP/s, 75 on B300).

    This is an upper bound, not the achieved value. The ncu Compute (SM) % is the highest utilization among the SM
    sub-units (issue, LSU/MIO, and each pipe). The FMA pipe utilization is at most this value.
    """
    return compute_pct / 100.0 * peak_tflops


def achieved_tflops(M: int, N: int, K: int, time_ms: float) -> float:
    """Achieved TFLOP/s = 2 * M * N * K FLOP divided by the measured time in seconds, divided by 1e12."""
    return 2 * M * N * K / (time_ms * 1e-3) / 1e12


def p3_report() -> dict:
    """For each kernel: the ladder step, the achieved TFLOP/s (from the time), and the Compute (SM) % upper bound."""
    M, N, K = P3_MNK
    return {name: dict(step=ladder_step(m),
                       achieved=achieved_tflops(M, N, K, P3_TIME_MS[name]),
                       upper=sm_pct_upper_bound_tflops(m["compute_pct"]))
            for name, m in P3_KERNELS.items()}


# ---------------------------------------------------------------- P4 (debug: output mapping of the 2D blocktile)
def thread_tile_origin(tid: int, BM: int, BN: int, TM: int, TN: int, buggy: bool = False) -> tuple[int, int]:
    """Top-left corner (row, column) of the TM x TN output piece that thread `tid` (`tid, _, _ = arch.thread_idx()`) owns.

    Correct: thread_row = tid // (BN // TN), thread_col = tid % (BN // TN).
    Bug: BM // TM is used where BN // TN should be. This is a leftover from square-tile code.
    """
    div = (BM // TM) if buggy else (BN // TN)
    tr, tc = tid // div, tid % div
    return tr * TM, tc * TN


def coverage_counts(BM: int, BN: int, TM: int, TN: int, nthreads: int, buggy: bool = False) -> dict:
    """Count how many threads write each output element.

    Returns four counts: elements written once, elements written two or more times,
    elements that no thread writes, and writes outside the tile (out of range).
    """
    hits = [[0] * BN for _ in range(BM)]
    oob = 0
    for tid in range(nthreads):
        r0, c0 = thread_tile_origin(tid, BM, BN, TM, TN, buggy)
        for i in range(TM):
            for j in range(TN):
                r, c = r0 + i, c0 + j
                if 0 <= r < BM and 0 <= c < BN:
                    hits[r][c] += 1
                else:
                    oob += 1
    flat = [h for row in hits for h in row]
    return dict(
        once=sum(1 for h in flat if h == 1),
        twice=sum(1 for h in flat if h >= 2),
        missing=sum(1 for h in flat if h == 0),
        oob=oob,
    )


# ---------------------------------------------------------------- P5 (cp.async wait_group safety)
def safe_wait_n(stages: int, k: int, T: int) -> int:
    """Largest N that guarantees tile k is done at iteration k.

    `cute.arch.cp_async_wait_group(N)` (with `cpasync.CopyG2SOp`) means: all groups are complete except the N most recent ones.
    After tile k, the number of groups still queued is min(stages - 1, T - 1 - k).
    So N must not be larger than this value.
    """
    return min(stages - 1, T - 1 - k)


def is_safe_wait(N: int, stages: int, k: int, T: int) -> bool:
    """True when wait_group N is safe at iteration k."""
    return N <= safe_wait_n(stages, k, T)


def wait_table(N_of_k, stages: int, T: int) -> list[tuple[int, int, bool]]:
    """Table of (k, N used, safe?). N_of_k(k) is the N that the kernel uses at iteration k."""
    return [(k, N_of_k(k), is_safe_wait(N_of_k(k), stages, k, T)) for k in range(T)]


# ---------------------------------------------------------------- P6 (alignment and tail tiles)
def pad_to(x: int, m: int) -> int:
    """Round x up to the next multiple of m."""
    return -(-x // m) * m


def misaligned_rows(M: int, K: int, elem_bytes: int, align: int = 16) -> list[int]:
    """Rows whose start address is not on an align-byte boundary.

    The base address is assumed to be aligned. The matrix is row-major with leading dimension lda = K.
    """
    return [r for r in range(M) if (r * K * elem_bytes) % align != 0]


def tail_plan(K: int, BK: int) -> dict:
    """Split K into full tiles of size BK and one tail tile.

    tiles: total tiles. full: full tiles. tail: size of the last tile in elements.
    """
    tiles = math.ceil(K / BK)
    return dict(tiles=tiles, full=K // BK, tail=K - (tiles - 1) * BK)


def k_padding_options(K: int, BK: int, elem_bytes: int = 2, align: int = 16) -> dict:
    """Two ways to pad K, and the wasted fraction of each.

    Vector padding: round K up so that each row starts on a 16-byte (`128-bit CopyUniversalOp` / `cpasync.CopyG2SOp`) boundary.
    Tile padding: round K up to a multiple of BK, which removes the tail tile.
    waste = (padded K - K) / K.
    """
    vec = align // elem_bytes                       # elements in one 16-byte vector load (bf16: 8)
    k_vec = pad_to(K, vec)                          # smallest padding that aligns each row start to 16 bytes
    k_tile = pad_to(K, BK)                          # padding that removes the tail tile
    return dict(
        vec_elems=vec,
        k_vec=k_vec, waste_vec=(k_vec - K) / K,
        k_tile=k_tile, waste_tile=(k_tile - K) / K,
    )


# ---------------------------------------------------------------- P7 (an honest cuBLAS ratio)
def flops_gemm(M: int, N: int, K: int) -> int:
    """FLOP of one GEMM: 2 * M * N * K (one multiply and one add for each term)."""
    return 2 * M * N * K


def summarize(times_ms: list[float], flops: int) -> dict:
    """Median, minimum and maximum time in ms, and the median TFLOP/s for the given FLOP count."""
    med = median(times_ms)
    return dict(
        median_ms=med,
        min_ms=min(times_ms),
        max_ms=max(times_ms),
        tflops_median=flops / (med * 1e-3) / 1e12,
    )


def cublas_fraction(ours_ms: list[float], ref_ms: list[float], M: int, N: int, K: int) -> dict:
    """Speed ratio from the medians, and a verdict that depends on whether the two measurement ranges (min to max) overlap.

    fraction = reference median time / our median time. 1.0 means the same speed, 0.99 means 1 % slower.
    If the ranges overlap, the result cannot say which kernel is faster.
    """
    f = flops_gemm(M, N, K)
    a = summarize(ours_ms, f)
    b = summarize(ref_ms, f)
    overlap = not (a["max_ms"] < b["min_ms"] or b["max_ms"] < a["min_ms"])
    fraction = b["median_ms"] / a["median_ms"]
    if overlap:
        verdict = "indistinguishable (the ranges overlap)"
    elif fraction > 1.0:
        verdict = "our kernel is faster"
    else:
        verdict = "cuBLAS is faster"
    return dict(
        ours=a, ref=b, fraction=fraction, overlap=overlap, verdict=verdict,
        fraction_pct=100.0 * fraction,
    )


P7_OURS_MS = [0.0912, 0.0904, 0.0918, 0.0907, 0.0935]
P7_REF_MS = [0.0900, 0.0923, 0.0902, 0.0897, 0.0917]


# ---------------------------------------------------------------- Extra checks used by the chapter numbers
def smem_over_sm(total: int) -> int:
    """Bytes by which a block's shared memory is over the SM limit (0 when it fits on one SM)."""
    return max(0, total - SMEM_PER_SM)


def ctas_fit_with_reserve(total: int, reserve: int = 1024) -> float:
    """SM shared memory divided by (block bytes + reserve), before rounding down.

    The reserve is 1 KiB (1,024 B) of SMEM for each CTA, as the NVIDIA tuning guide describes.
    """
    return SMEM_PER_SM / (total + reserve)


def worst_case_smem_2stage(BM: int = 256, BN: int = 256, BK: int = 64) -> int:
    """Shared memory of the 2-stage worst case: 2 stages x (BM x BK + BK x BN) elements x 2 B."""
    return 2 * (BM * BK + BK * BN) * P2_ELEM


def smem_per_bk_128(BK: int) -> int:
    """2-stage shared memory of a 128 x 128 tile. It equals 1,024 x BK bytes."""
    return 2 * (128 * BK + BK * 128) * P2_ELEM


def tile_ai(BM: int, BN: int, elem_bytes: int = P2_ELEM) -> float:
    """Arithmetic intensity of a BM x BN tile in FLOP/B: 2 BM BN / ((BM + BN) elem_bytes)."""
    return 2 * BM * BN / ((BM + BN) * elem_bytes)


def cta_regs(BM: int, BN: int, TM: int, TN: int, regs_thread: int | None = None) -> dict:
    """Threads, registers and warp share of one CTA, and how many CTAs the register file holds.

    regs_thread defaults to the estimate TM*TN + TM + TN + 24. Pass the ptxas count to use a measured value.
    """
    threads = (BM // TM) * (BN // TN)
    rt = TM * TN + TM + TN + 24 if regs_thread is None else regs_thread
    regs_block = threads * rt
    warps = threads // 32
    return dict(threads=threads, regs_thread=rt, regs_block=regs_block, warps=warps,
                warp_share_pct=100.0 * warps / 64, ctas_exact=REGS_PER_SM / regs_block,
                ctas=REGS_PER_SM // regs_block)


FLOP_4096 = 2 * 4096 ** 3                       # 137,438,953,472 FLOP per 4096^3 GEMM
P2_MEASURED_US = {"T1": 4555.6, "T2": 4628.4, "T3": 5174.6}   # B300 teaching timing, median of 5 calls


def tile_rate_tflops(time_us: float) -> float:
    """Rate of one 4096^3 GEMM call in TFLOP/s for a time in microseconds."""
    return FLOP_4096 / (time_us * 1e-6) / 1e12


def time_vs_base(time_us: float, base_us: float) -> float:
    """Time ratio against the base tile (T1). 1.02 means 2 % slower."""
    return time_us / base_us


def peak_fraction_pct(tflops: float, peak: float = PEAK_BF16_TFLOPS) -> float:
    """Share of a vendor peak in percent."""
    return 100.0 * tflops / peak


def spread_ms(times_ms: list[float]) -> float:
    """Gap between the slowest and the fastest run in ms."""
    return max(times_ms) - min(times_ms)


def overlap_window_ms(ours_ms: list[float], ref_ms: list[float]) -> tuple[float, float]:
    """Window where both measurement ranges (min to max) overlap, in ms: (largest minimum, smallest maximum)."""
    return max(min(ours_ms), min(ref_ms)), min(max(ours_ms), max(ref_ms))


def best_run_ratio_pct(ours_ms: list[float], ref_ms: list[float]) -> float:
    """Fastest cuBLAS run divided by fastest run of our kernel, in percent."""
    return 100.0 * min(ref_ms) / min(ours_ms)
