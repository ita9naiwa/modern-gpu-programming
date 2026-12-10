"""Calculations for the chapter 1 practice problems (plain Python, standard library only, no GPU needed).

Every number that the practice solutions in the chapter print comes from a function in this file.
The primary GPU is the B300 (SM103). Its values are the vendor values of the chapter's constants table:
HBM bandwidth 8 TB/s, BF16 dense peak 2250 TFLOP/s, FP32 peak 75 TFLOP/s, 148 SMs, a maximum SM clock of
2.032 GHz, and per SM 65536 registers, 2048 threads, 32 blocks, and 228 KiB of shared memory.
Practice 7 compares with the A100 (108 SMs, 2.039 TB/s, 1.41 GHz, 164 KiB of shared memory per SM).
"""
from __future__ import annotations

import math

# 1 KiB = 1024 bytes (binary prefix, used for capacities).
KB = 1024

# Resource limits of one SM, from the chapter's hardware table and occupancy formulas.
# smem is in bytes.
B300_SM = dict(regs=65536, max_threads=2048, max_blocks=32, smem=228 * KB, warp=32,
               reg_unit=256, smem_unit=128, smem_reserved=1 * KB)
A100_SM = dict(B300_SM, smem=164 * KB)

# Bandwidth (TB/s), BF16 dense peak (TFLOP/s), FP32 CUDA-core peak (TFLOP/s),
# number of SMs, and clock (GHz). Rates use SI decimal units.
B300 = dict(bw_tbs=8.0, bf16_tflops=2250.0, fp32_tflops=75.0, num_sms=148, clock_ghz=2.032)  # 2.032 GHz = maximum clock
A100 = dict(bw_tbs=2.039, bf16_tflops=312.0, fp32_tflops=19.5, num_sms=108, clock_ghz=1.41)


# ------------------------------------------------------------------ Practice 1: vector add log
def vec_add_bytes(n: int, elem_bytes: int = 4) -> int:
    """c = a + b reads a and b, and writes c. That is 3 transfers of n elements, each elem_bytes wide.

    Result unit: bytes moved per kernel launch.
    """
    return 3 * n * elem_bytes


def achieved_bw_tbs(nbytes: float, time_us: float) -> float:
    """Bytes moved divided by the time taken, in TB/s.

    Steps: convert microseconds to seconds (x 1e-6), divide bytes by seconds to get B/s,
    then divide by 1e12 to get TB/s.
    """
    return nbytes / (time_us * 1e-6) / 1e12


def bw_percent(nbytes: float, time_us: float, peak_tbs: float) -> float:
    """Achieved bandwidth as a percent of the peak bandwidth (TB/s)."""
    return 100.0 * achieved_bw_tbs(nbytes, time_us) / peak_tbs


def flops_percent(flops: float, time_us: float, peak_tflops: float) -> float:
    """Achieved FLOP/s as a percent of the peak TFLOP/s.

    This is a misleading measure for a memory-bound kernel, because such a kernel
    does few FLOP for each byte it moves.
    """
    return 100.0 * (flops / (time_us * 1e-6) / 1e12) / peak_tflops


def memory_floor_us(nbytes: float, bw_tbs: float) -> float:
    """Shortest possible time in microseconds to move nbytes at bw_tbs TB/s.

    Steps: multiply TB/s by 1e12 to get B/s, divide bytes by B/s to get seconds,
    then multiply by 1e6 to get microseconds.
    """
    return nbytes / (bw_tbs * 1e12) * 1e6


# ------------------------------------------------------------------ Practice 2 and 7: occupancy
def smem_alloc_bytes(smem_per_block: int, lim: dict = B300_SM) -> int:
    """Shared memory that one block really takes, in bytes.

    The hardware adds a 1 KiB reserved part to the request. Then it rounds the total up
    to a multiple of 128 bytes.
    """
    need = smem_per_block + lim["smem_reserved"]
    return math.ceil(need / lim["smem_unit"]) * lim["smem_unit"]


def regs_per_warp(regs_per_thread: int, lim: dict = B300_SM) -> int:
    """Registers that one warp takes.

    Steps: a warp has 32 threads, so multiply the registers per thread by 32.
    Then round up to a multiple of 256 registers.
    """
    return math.ceil(regs_per_thread * lim["warp"] / lim["reg_unit"]) * lim["reg_unit"]


def occupancy_detailed(threads: int, regs_per_thread: int, smem_per_block: int, lim: dict = B300_SM) -> dict:
    """Occupancy with the four limits from the chapter formula. The result is the smallest of the four limits.

    The thread limit counts whole warps. A block of 65 threads uses 3 warps (96 thread slots),
    so 2048 // 96 = 21 blocks fit on the SM.
    The function accepts 1 to 1024 threads per block and 1 to 255 registers per thread.
    Other values cannot be launched, so the function raises ValueError.
    """
    if not 1 <= threads <= 1024:
        raise ValueError(f"threads/block={threads}: must be 1 to 1024")
    if not 1 <= regs_per_thread <= 255:
        raise ValueError(f"regs/thread={regs_per_thread}: must be 1 to 255")
    wpb = math.ceil(threads / lim["warp"])
    by = {
        "threads": lim["max_threads"] // (wpb * lim["warp"]),
        "regs": lim["regs"] // (regs_per_warp(regs_per_thread, lim) * wpb),
        "smem": lim["smem"] // smem_alloc_bytes(smem_per_block, lim),
        "blocks": lim["max_blocks"],
    }
    # The smallest limit is the number of blocks that fit on one SM.
    blocks = min(by.values())
    # The limiter is the first limit in this order that equals the smallest value.
    limiter = next(k for k in ("regs", "smem", "threads", "blocks") if by[k] == blocks)
    # The SM holds this many warps when every thread slot is used.
    max_warps = lim["max_threads"] // lim["warp"]
    warps = blocks * wpb
    return dict(by=by, blocks=blocks, warps=warps, occupancy=warps / max_warps, limiter=limiter)


def occupancy_staircase(threads: int, regs_list, smem_per_block: int = 0, lim: dict = B300_SM) -> list:
    """Table of (registers per thread, blocks, warps, occupancy in percent) for each value in regs_list."""
    rows = []
    for r in regs_list:
        o = occupancy_detailed(threads, r, smem_per_block, lim)
        rows.append((r, o["blocks"], o["warps"], 100 * o["occupancy"]))
    return rows


def max_regs_for_blocks(threads: int, blocks: int, lim: dict = B300_SM) -> int:
    """Largest registers per thread that still lets `blocks` blocks fit on one SM.

    The search checks every value from 1 to 255 and keeps the largest one that works.
    """
    best = 0
    for r in range(1, 256):
        wpb = math.ceil(threads / lim["warp"])
        if lim["regs"] // (regs_per_warp(r, lim) * wpb) >= blocks:
            best = r
    return best


# ------------------------------------------------------------------ Practice 3 and 7: Little's law
def inflight_bytes_per_sm(gpu: dict, latency_cycles: float) -> float:
    """Bytes that one SM must keep in flight: bandwidth x latency / number of SMs.

    Steps: the latency in cycles is turned into seconds by dividing by the clock (GHz x 1e9).
    Then the total bandwidth (TB/s x 1e12 B/s) times the latency gives the bytes in flight
    for the whole GPU. Dividing by the SM count gives the share for one SM.
    """
    lat_s = latency_cycles / (gpu["clock_ghz"] * 1e9)
    return gpu["bw_tbs"] * 1e12 * lat_s / gpu["num_sms"]


def threads_needed(per_sm_bytes: float, bytes_per_load: int, loads_per_thread: int = 1) -> int:
    """Threads per SM needed to keep per_sm_bytes in flight.

    Each thread keeps `loads_per_thread` loads in flight at the same time.
    The result is rounded up to a whole thread.
    """
    return math.ceil(per_sm_bytes / (bytes_per_load * loads_per_thread))


def loads_per_thread_needed(per_sm_bytes: float, resident_threads: int, bytes_per_load: int) -> int:
    """Loads that each resident thread must keep in flight at the same time, rounded up.

    Here resident_threads is the number of threads that live on one SM.
    """
    return math.ceil(per_sm_bytes / (resident_threads * bytes_per_load))


def bandwidth_utilization(resident_threads: int, bytes_per_load: int, loads_per_thread: int, per_sm_bytes: float) -> float:
    """Bytes in flight divided by the bytes needed, capped at 1. This is the upper limit of the bandwidth used.

    A value of 1 or more means the SM can keep enough bytes in flight. The cap keeps the result at 1.
    """
    return min(1.0, resident_threads * bytes_per_load * loads_per_thread / per_sm_bytes)


# ------------------------------------------------------------------ Practice 4: roofline calculator with bugs
def rmsnorm_roofline(tokens: int, hidden: int, fix_units: bool, fix_bytes: bool, gpu: dict = B300,
                     peak_tflops: float | None = None) -> dict:
    """Roofline for RMSNorm in bf16. Each of the two bugs can be turned on or off separately.

    Bug (a): the unit of the ridge point. TFLOP/s divided by GB/s is missing a factor of 1000.
    Bug (b): the byte count counts only the reads and leaves out the writes.
             The right count is 4 bytes per element, not 2 bytes per element.
    Bug (c): the unit of the time floor. The denominators must be scaled to FLOP/s and B/s
             (times 1e12 and 1e9), so that the result comes out in seconds.
             The fix_units flag applies this fix together with bug (a).
    peak_tflops replaces the compute roof. RMSNorm does not use matrix units, so the
    FP32 CUDA-core peak of 75 TFLOP/s (B300 vendor value) can be used instead. The default is the BF16 Tensor Core peak.
    """
    n = tokens * hidden
    flops = 4 * n
    nbytes = (4 if fix_bytes else 2) * n
    bw_gbs = gpu["bw_tbs"] * 1000
    peak = gpu["bf16_tflops"] if peak_tflops is None else peak_tflops
    ridge = peak * 1000 / bw_gbs if fix_units else peak / bw_gbs
    ai = flops / nbytes
    if fix_units:
        t_us = max(flops / (peak * 1e12), nbytes / (bw_gbs * 1e9)) * 1e6
    else:
        t_us = max(flops / peak, nbytes / bw_gbs) * 1e6
    return dict(flops=flops, nbytes=nbytes, ridge=ridge, ai=ai,
                verdict="compute-bound" if ai > ridge else "memory-bound", time_us=t_us)


# ------------------------------------------------------------------ Practice 5: fusion and traffic
def rmsnorm_passes(variant: str) -> int:
    """Number of HBM round trips, counted in full-tensor passes (tokens x hidden elements).

    One read is one pass, and one write is one pass.
    unfused (eager, 5 kernels): pow (1 read + 1 write), mean (1 read), rsqrt (small tensor, ignored),
    x * r (1 read + 1 write), and * w (1 read + 1 write). Total: 7 passes.
    two_pass (a sum-of-squares kernel and a normalize kernel): 1 read, then 1 read + 1 write. Total: 3 passes.
    fused (one kernel that keeps the row in registers or shared memory): 1 read + 1 write. Total: 2 passes.
    """
    return {"unfused": 7, "two_pass": 3, "fused": 2}[variant]


def rmsnorm_time_us(tokens: int, hidden: int, variant: str, elem_bytes: int = 2, bw_tbs: float = 8.0) -> float:
    """Shortest time in microseconds for an RMSNorm variant, using the memory floor at bw_tbs TB/s."""
    nbytes = rmsnorm_passes(variant) * tokens * hidden * elem_bytes
    return memory_floor_us(nbytes, bw_tbs)


# ------------------------------------------------------------------ Practice 6: decode batch size
def matmul_ai(m: int, n: int, k: int, act_bytes: float, w_bytes: float, out_bytes: float) -> float:
    """Ideal arithmetic intensity of Y[m,n] = X[m,k] x W[k,n], in FLOP per byte.

    The function takes a separate byte width for the input, the weights and the output.
    FLOP count: 2 x m x n x k (one multiply and one add for each term).
    Byte count: each input and output element is read or written once.
    """
    flops = 2 * m * n * k
    nbytes = m * k * act_bytes + k * n * w_bytes + m * n * out_bytes
    return flops / nbytes


def matmul_time_floor_us(m, n, k, act_bytes, w_bytes, out_bytes, gpu: dict = B300) -> float:
    """Shortest time in microseconds for the matrix product: the larger of the compute time and the memory time."""
    flops = 2 * m * n * k
    nbytes = m * k * act_bytes + k * n * w_bytes + m * n * out_bytes
    return max(flops / (gpu["bf16_tflops"] * 1e12), nbytes / (gpu["bw_tbs"] * 1e12)) * 1e6


def min_batch_compute_bound(n: int, k: int, act_bytes: float, w_bytes: float, out_bytes: float,
                            gpu: dict = B300, max_m: int = 1 << 16) -> int:
    """Smallest batch size m (batch or token count) where the arithmetic intensity reaches the ridge point.

    The ridge point is the BF16 peak (TFLOP/s) divided by the bandwidth (TB/s), in FLOP/B.
    The search tries m from 1 up to max_m. It returns -1 when no m in that range reaches the ridge point.
    """
    ridge = gpu["bf16_tflops"] / gpu["bw_tbs"]
    for m in range(1, max_m + 1):
        if matmul_ai(m, n, k, act_bytes, w_bytes, out_bytes) >= ridge:
            return m
    return -1


# ------------------------------------------------------------------ Practice 7: porting from B300 to A100
def port_report(threads: int, regs: int, smem: int, latency_cycles: float, bytes_per_load: int) -> dict:
    """Result of running the same kernel settings on A100 and on B300.

    For each GPU the report gives the occupancy, the resident threads per SM,
    and the loads per thread that are needed to cover the latency.
    """
    out = {}
    for name, sm, gpu in (("A100", A100_SM, A100), ("B300", B300_SM, B300)):
        o = occupancy_detailed(threads, regs, smem, sm)
        resident = o["blocks"] * threads
        need = inflight_bytes_per_sm(gpu, latency_cycles)
        out[name] = dict(blocks=o["blocks"], occupancy=o["occupancy"], limiter=o["limiter"], by=o["by"],
                         resident_threads=resident, need_bytes=need,
                         loads_per_thread=loads_per_thread_needed(need, resident, bytes_per_load),
                         util_1load=bandwidth_utilization(resident, bytes_per_load, 1, need))
    return out


def max_smem_for_blocks(blocks: int, lim: dict = B300_SM) -> int:
    """Largest shared memory request per block, in bytes, that still lets `blocks` blocks fit on one SM.

    The search includes the 1 KiB reserved part and the rounding to 128 bytes.
    It returns -1 when no request in the range fits.
    """
    best = -1
    for req in range(0, lim["smem"] + 1, lim["smem_unit"]):
        if lim["smem"] // smem_alloc_bytes(req, lim) >= blocks:
            best = req
    return best
