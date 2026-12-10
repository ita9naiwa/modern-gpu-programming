# -*- coding: utf-8 -*-
"""Analytical verification core for the Chapter 5 (`ch11` semantic ID) practice problems (plain Python).

Matches the inline drills and end-of-chapter practice problems in Chapter 5 (`chapters/ch05.tex`) and `exercises/problems/ex11_ncu_triage.md` using B300 architectural constants (148 SMs, 65,536 regs/SM, 228 KiB SMEM/SM, 2,048 threads/SM, 6,720.7 GB/s STREAM HBM peak, 2.032 GHz max SM clock); live B300 GPU profiling/sanitizer counterparts live in `labs/ch11_cute_python_b300.py`.
"""
from __future__ import annotations

import math
import os
import struct
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex11_ncu_triage import (  # noqa: E402
    _f32, determinism_audit, fixed_tree_sum, occupancy_limiter, sectors_per_request, triage,
)

# ------------------------------------------------------------------ Practice 1: A/B benchmark verdict
A1 = [1.00, 1.01, 0.99, 1.02, 1.00, 1.04, 1.00, 0.99, 1.01, 1.00, 1.03, 1.00, 1.01, 0.99, 1.00, 1.05, 1.00, 1.02, 1.00, 1.01]
B = [0.98, 0.99, 0.97, 1.00, 0.98, 1.02, 0.98, 0.97, 0.99, 0.98, 1.01, 0.98, 0.99, 0.97, 0.98, 1.03, 0.98, 1.00, 0.98, 0.99]
A2 = [1.02, 1.03, 1.01, 1.04, 1.02, 1.06, 1.02, 1.01, 1.03, 1.02, 1.05, 1.02, 1.03, 1.01, 1.02, 1.07, 1.02, 1.04, 1.02, 1.03]


def async_timing_ratio(cpu_ms: float, gpu_ms: float) -> float:
    """Ratio of the real GPU completion time to the CPU timer, which measured only the enqueue."""
    return gpu_ms / cpu_ms


def bench_stats(times):
    """Same rule as the bench() function in the chapter text. After sorting: median = t[n // 2], p90 = t[int(n * 0.9)]."""
    t = sorted(times)
    n = len(t)
    return {"median": t[n // 2], "p90": t[int(n * 0.9)], "min": t[0], "max": t[-1],
            "spread": (t[int(n * 0.9)] - t[n // 2]) / t[n // 2]}


def ab_verdict(a1, b, a2):
    """Verdict of an A to B to A test.

    effect = (median A1 - median B) / median A1.
    noise floor = max(spread of A1, |median A1 - median A2| / median A1).
    If the effect is not larger than the noise floor, the verdict is 'indistinguishable'.
    """
    sa1, sb, sa2 = bench_stats(a1), bench_stats(b), bench_stats(a2)
    effect = (sa1["median"] - sb["median"]) / sa1["median"]
    drift = abs(sa2["median"] - sa1["median"]) / sa1["median"]
    noise = max(sa1["spread"], drift)
    return {"effect": effect, "spread_a1": sa1["spread"], "drift": drift, "noise": noise,
            "verdict": "improved" if effect > noise else "indistinguishable"}


# ------------------------------------------------------------------ Practice 2: launch-bound step
def step_time_us(n_kernels: int, dur_us: float, launch_us: float, graph_launch_us: float = 0.0) -> float:
    """Simple model: the host sends kernels every launch_us, and the GPU runs each kernel for dur_us.

    The period per kernel is max(dur, launch). The last kernel takes dur more.
    For a CUDA graph, the cost of one graph launch is added.
    """
    period = max(dur_us, launch_us)
    return (n_kernels - 1) * period + dur_us + graph_launch_us


def gpu_idle_fraction(n_kernels: int, dur_us: float, total_us: float) -> float:
    """Fraction of the step time in which the GPU runs no kernel (the empty gaps in the nsys timeline)."""
    return 1.0 - n_kernels * dur_us / total_us


# ------------------------------------------------------------------ Practice 3: coalescing diagnosis
def aos_stride_sectors(floats_per_elem: int) -> int:
    """Sectors per request for a warp that reads only the first field of an AoS array (a[tid * floats_per_elem])."""
    return sectors_per_request(floats_per_elem, 4)


def warp_traffic_bytes(sectors_load: int, sectors_store: int, sector_bytes: int = 32) -> int:
    """Bytes of sectors that one warp moves in one run: one load request and one store request, each counted in sectors."""
    return (sectors_load + sectors_store) * sector_bytes


def triage_report(sm, dram, dur_us, sectors, stalls):
    """Triage of one kernel from its SM %, DRAM %, duration, sectors per request, and stall reasons."""
    return triage({"sm_pct": sm, "dram_pct": dram, "duration_us": dur_us,
                   "sectors_per_request": sectors, "stalls": stalls})


# ------------------------------------------------------------------ Practice 4: occupancy and waves
def blocks_per_wave(blocks_per_sm: int, sms: int) -> int:
    """Blocks that run in one wave: blocks per SM times the number of SMs."""
    return blocks_per_sm * sms


def wave_quantization(grid: int, blocks_per_sm: int, sms: int):
    """Returns (number of waves, average SM use including the last wave).

    This is a simple model in which every block takes the same time.
    """
    per_wave = blocks_per_wave(blocks_per_sm, sms)
    waves = math.ceil(grid / per_wave)
    return waves, grid / (waves * per_wave)


def threads_needed_per_sm(bw_tbps: float, latency_cycles: float, clock_ghz: float, sms: int, bytes_per_thread: int) -> int:
    """Little's law (chapter 1). Threads needed on one SM to fill the bandwidth.

    Steps: bytes in flight per SM = bandwidth x latency / SMs. Then divide by the bytes in flight per thread.
    The latency is converted from cycles to seconds by dividing by the clock.
    """
    latency_s = latency_cycles / (clock_ghz * 1e9)
    in_flight_per_sm = bw_tbps * 1e12 * latency_s / sms
    return math.ceil(in_flight_per_sm / bytes_per_thread)


def occupancy_table(candidates):
    """Map each (threads, registers, shared memory bytes) to (blocks, limiter, occupancy)."""
    return [occupancy_limiter(t, r, s) for (t, r, s) in candidates]


# ------------------------------------------------------------------ Practice 5: designing a tolerance
U = {"fp32": 2.0 ** -24, "fp16": 2.0 ** -11, "bf16": 2.0 ** -8, "fp8_e4m3": 2.0 ** -4, "fp8_e5m2": 2.0 ** -3}


def unit_roundoff(dtype: str) -> float:
    """Unit roundoff u of a data type."""
    return U[dtype]


def error_bounds(n: int, dtype: str):
    """Error bounds for a sum of n terms, in units of u: worst case (n - 1) u, typical sqrt(n) u, and pairwise ceil(log2 n) u.

    The coefficients multiply sum |x_i|, which gives an absolute error bound.
    To get a relative error, multiply by kappa = sum |x_i| / |sum x_i|.
    """
    u = U[dtype]
    return (n - 1) * u, math.sqrt(n) * u, math.ceil(math.log2(n)) * u


def pick_rtol(out_dtype: str, acc_dtype: str, n: int, safety: float = 2.0) -> float:
    """Relative tolerance = safety x (rounding unit of the output + typical accumulation error sqrt(n) x u_acc)."""
    return safety * (U[out_dtype] + error_bounds(n, acc_dtype)[1])


def ulp_distance_f32(a: float, b: float) -> int:
    """ULP distance between two float32 values: an integer distance that handles the sign."""
    def key(x):
        i = struct.unpack("<i", struct.pack("<f", float(x)))[0]
        return i if i >= 0 else -(i & 0x7FFFFFFF)
    return abs(key(a) - key(b))


def relative_l2(actual, reference) -> float:
    """Relative L2 error: the norm of (actual - reference) divided by the norm of reference."""
    a = [float(t) for t in actual]
    r = [float(t) for t in reference]
    diff = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, r)))
    return diff / math.sqrt(sum(y * y for y in r))


# ------------------------------------------------------------------ Practice 6: determinism
def big_plus_ones_sum(big_position: int, n_ones: int = 16) -> float:
    """Add [1.0] * n_ones and one 2**24 in float32, from left to right. The big value comes at position big_position.

    Near 2**24 the float32 spacing is 2. Adding 1.0 one at a time rounds to an even number, so the 1.0 disappears.
    The order decides the result.
    """
    seq = [1.0] * n_ones
    seq.insert(big_position, 2.0 ** 24)
    s = 0.0
    for v in seq:
        s = _f32(s + v)                              # round each sum to float32
    return float(s)


def arrival_order_sweep(n_ones: int = 16):
    """float32 sum for every case where the big value arrives at position 0 to n_ones."""
    return [big_plus_ones_sum(k, n_ones) for k in range(n_ones + 1)]


def tree_sum_big_plus_ones(n_ones: int = 16) -> float:
    """The same values summed with a fixed pairwise tree. The result has the same bits whenever the input order is the same."""
    return fixed_tree_sum([2.0 ** 24] + [1.0] * n_ones)


TRAIN_SCRIPT = '''import torch
torch.backends.cudnn.benchmark = True
model = Net().cuda()
y = model(x) @ w
loss = crit(y, t)
out.index_add_(0, idx, vals)
'''


def audit_script(src: str):
    """Run the determinism audit on a script's source text."""
    return determinism_audit(src)


# ------------------------------------------------------------------ Practice 7: sanitizer
def tail_oob(n: int, block: int):
    """Out-of-bounds threads of a 1-D kernel that has no guard (`if (i < n)`).

    Returns (grid, number of OOB threads, first OOB threadIdx in the last block, its warp number,
    and the number of OOB lanes in that warp).
    """
    grid = math.ceil(n / block)
    oob = grid * block - n
    if oob == 0:
        return grid, 0, None, None, 0
    first_tid_in_block = n - (grid - 1) * block
    warp = first_tid_in_block // 32
    lanes = 32 - (first_tid_in_block % 32) if oob else 0
    return grid, oob, first_tid_in_block, warp, min(lanes, oob)


def ci_exit_code(app_exit: int, errors_reported: int, error_exitcode: int = 0) -> int:
    """Model of the compute-sanitizer exit code.

    If errors are reported and --error-exitcode is not 0, the function returns that value.
    Otherwise it returns the exit code of the application.
    """
    if errors_reported > 0 and error_exitcode != 0:
        return error_exitcode
    return app_exit


def accumulate_no_zero(buf, x):
    """CPU imitation of a kernel that runs `buf[row] += x[row].sum()` without clearing the accumulator first (in-place update)."""
    for i, row in enumerate(x):
        buf[i] += sum(row)
    return buf
