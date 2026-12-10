"""Analytical verification core for the Chapter 3 (`ch02` semantic ID) practice problems (plain Python and NumPy).

Matches the inline drills and end-of-chapter practice problems in Chapter 3 (`chapters/ch03.tex`) and `exercises/problems/ex02_coalescing_reduction.md`; live B300 CuTe Python kernel benchmarks live in `labs/ch02_cute_dsl_b300.py`.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex02_coalescing_reduction import SECTOR, WARP, efficiency, lines_touched, sectors_touched  # noqa: E402

HBM_TBS = 8.0  # Vendor HBM peak of the B300 in TB/s (SI decimal). Measured copy: 6.2217 TB/s (chapter 1).


def ideal_time_us(nbytes: float, bw_tbs: float = HBM_TBS, eff: float = 1.0) -> float:
    """Time in microseconds to move nbytes at bw_tbs TB/s times the efficiency eff.

    Steps: multiply TB/s by 1e12 to get B/s, and by eff to get the effective B/s.
    Divide the bytes by that rate to get seconds. Multiply by 1e6 to get microseconds.
    """
    return nbytes / (bw_tbs * 1e12 * eff) * 1e6


# ------------------------------------------------------------------ Practice 1: column access log
def column_vs_row_read(width: int, elem: int = 4) -> dict:
    """Compare one warp load along a column with one warp load along a row, in a row-major matrix with width columns.

    Column access: lane t reads (row t, column c). Address = t * width * elem.
    Row access: lane t reads (row r, column t). Address = t * elem.
    """
    col = [t * width * elem for t in range(WARP)]
    row = [t * elem for t in range(WARP)]
    return {
        "col_sectors": sectors_touched(col, elem),
        "col_eff": efficiency(col, elem),
        "row_sectors": sectors_touched(row, elem),
        "row_eff": efficiency(row, elem),
    }


def channel_extract_traffic(h: int, w: int, channels: int, elem: int = 4, bw_tbs: float = HBM_TBS) -> dict:
    """Kernel on an NHWC tensor x[h*w][channels]. Each pixel reads one channel and writes out[h*w]. Lane = pixel.

    Reads: the address of lane t is t * channels * elem, so the stride is `channels` elements.
    Writes: consecutive addresses, so one warp writes 4 sectors.
    The function compares the total bytes moved with the bytes and time after the reads are made consecutive
    (channel-major layout).
    """
    pixels = h * w
    if pixels % WARP:
        raise ValueError("tail warp not modelled")
    warps = pixels // WARP
    rd_sectors = column_vs_row_read(channels, elem)["col_sectors"]
    wr_sectors = column_vs_row_read(channels, elem)["row_sectors"]
    moved = warps * (rd_sectors + wr_sectors) * SECTOR
    fixed = warps * (wr_sectors + wr_sectors) * SECTOR
    return {"pixels": pixels, "warps": warps, "rd_sectors": rd_sectors, "read_bytes": warps * rd_sectors * SECTOR,
            "moved_bytes": moved, "fixed_bytes": fixed,
            "time_us": ideal_time_us(moved, bw_tbs), "fixed_us": ideal_time_us(fixed, bw_tbs),
            "speedup": moved / fixed}


# ------------------------------------------------------------------ Practice 2: pitch and row alignment
def round_up(x: int, unit: int) -> int:
    """Round x up to the next multiple of unit."""
    return (x + unit - 1) // unit * unit


def row_start_sector_stats(width: int, elem: int = 4, pitch_bytes: int | None = None, rows: int = 64) -> dict:
    """Sector statistics for a 2D array. Each row has width elements, and rows are pitch_bytes apart (default: width * elem).

    Each warp reads 32 elements of a row from left to right. A row of width elements gives width // 32 full
    requests, plus one tail request when width is not a multiple of 32. The start address of the array is assumed
    to be 256-byte aligned.
    avg_sectors: all sectors of all requests divided by all requests (tail included).
    full_avg: the same average over the full 32-element requests only.
    avg_eff: useful bytes (width * elem per row) divided by the bytes moved (sectors times 32 B).
    first_chunk_sectors: the sector count of the first full request of each row (a list of length rows).
    """
    if pitch_bytes is None:
        pitch_bytes = width * elem
    full, tail = width // WARP, width % WARP
    total_sectors = full_sectors = requests = 0
    for r in range(rows):
        for k in range(full):
            start = r * pitch_bytes + k * WARP * elem
            s = sectors_touched([start + t * elem for t in range(WARP)], elem)
            full_sectors += s
            total_sectors += s
            requests += 1
        if tail:
            start = r * pitch_bytes + full * WARP * elem
            total_sectors += sectors_touched([start + t * elem for t in range(tail)], elem)
            requests += 1
    first = [sectors_touched([r * pitch_bytes + t * elem for t in range(WARP)], elem) for r in range(rows)]
    useful = rows * width * elem
    return {
        "first_chunk_sectors": first,
        "avg_sectors": total_sectors / requests,
        "full_avg": full_sectors / (rows * full) if full else None,
        "total_sectors": total_sectors,
        "requests": requests,
        "frac_5": sum(1 for s in first if s == 5) / rows,
        "avg_eff": useful / (total_sectors * SECTOR),
        "pitch_bytes": pitch_bytes,
        "overhead": pitch_bytes / (width * elem) - 1.0,
    }


# ------------------------------------------------------------------ Practice 3: tail warp
def tail_warp_report(n: int, block: int = 256) -> dict:
    """Shape of the last block when n elements are processed by blocks of block threads (one element per thread)."""
    blocks = math.ceil(n / block)
    last_valid = n - (blocks - 1) * block
    full_warps = last_valid // WARP
    part_lanes = last_valid % WARP          # 0 means no partial warp
    idle_warps = block // WARP - full_warps - (1 if part_lanes else 0)
    # Warp 0 of sum_bug reads all of warp_part[0..7]. Nothing writes the slots of the warps that are
    # completely empty, so the kernel reads uninitialized shared memory there (idle_warps slots).
    # Both bugs are absent only when n % block == 0.
    return {
        "unwritten_slots_read": idle_warps,
        "bug_free_by_luck": n % block == 0,
        "blocks": blocks,
        "last_valid": last_valid,
        "full_warps": full_warps,
        "partial_warp_index": full_warps if part_lanes else None,
        "partial_lanes": part_lanes,
        "idle_warps": idle_warps,
    }


def block_sums_zero_fill(vals, block: int = 256) -> list:
    """Correct kernel: each thread takes one element. Threads outside the range join with the value 0.

    The function returns the sum of each block.
    """
    vals = list(vals)
    out = []
    for b in range(math.ceil(len(vals) / block)):
        chunk = vals[b * block:(b + 1) * block]
        padded = chunk + [0] * (block - len(chunk))
        warp_sums = [sum(padded[w * WARP:(w + 1) * WARP]) for w in range(block // WARP)]
        out.append(sum(warp_sums + [0] * (WARP - len(warp_sums))))
    return out


# ------------------------------------------------------------------ Practice 4: 128-bit (4xFloat32) vector copy plan
def vector_copy_plan(n: int, sms: int = 148, blocks_per_sm: int = 8, block: int = 256,
                     in_ptr: int = 0, out_ptr: int = 0, bw_tbs: float = HBM_TBS, eff: float = 0.8) -> dict:
    """Plan for copying n floats. The plan uses a 128-bit (4xFloat32, 16 B) vector body and a scalar tail.

    A 128-bit vector load needs a 16-byte aligned address. The plan checks this for both pointers.
    Bytes moved: read n * 4 bytes and write n * 4 bytes, so 2 * n * 4 in total.
    """
    aligned = ((in_ptr | out_ptr) & 15) == 0
    n4 = n // 4 if aligned else 0
    tail = n - n4 * 4
    grid = sms * blocks_per_sm
    threads = grid * block
    moved = 2 * n * 4                         # read n*4 bytes + write n*4 bytes
    return {
        "aligned": aligned,
        "n4": n4,
        "tail": tail,
        "blocks_one_per_thread": math.ceil(n4 / block),
        "grid_stride_blocks": grid,
        "threads": threads,
        "iters_per_thread": math.ceil(n4 / threads),
        "moved_bytes": moved,
        "bound_ms": ideal_time_us(moved, bw_tbs) / 1e3,
        "est_ms": ideal_time_us(moved, bw_tbs, eff) / 1e3,
        "int32_overflow_scalar": n > 2**31 - 1,
    }


def peel_plan(n: int, in_ptr: int, out_ptr: int) -> dict:
    """If the input and output pointers are off by the same offset from a 16-byte boundary, peel a head.

    The head is a few scalar elements at the start. After the head, both pointers are 16-byte aligned,
    so the rest can use 128-bit (4xFloat32) vector loads/stores.
    head = number of floats left until the next 16-byte boundary (0 to 3).
    If the two offsets differ, peeling cannot align both pointers, so the head is None.
    """
    if (in_ptr - out_ptr) % 16 != 0 or in_ptr % 4 != 0:
        return {"head": None, "n4": 0, "tail": n}
    head = min(((16 - (in_ptr & 15)) & 15) // 4, n)
    rest = n - head
    return {"head": head, "n4": rest // 4, "tail": rest % 4}


# ------------------------------------------------------------------ Practice 5: AoS field reads
def field_read_stats(struct_bytes: int, field_offsets, field_bytes: int = 4, lanes: int = WARP) -> dict:
    """Kernel where lane t reads each field (at offset) of its struct p[t], in a struct array of struct_bytes bytes per struct.

    instr_sectors: sectors touched by one load instruction (one field).
    union_sectors: distinct sectors touched by all the field loads together. This assumes that L1 absorbs
    repeated requests for the same sector.
    useful: bytes that the kernel really uses. eff = useful / (union_sectors * 32 bytes per sector).
    """
    instr, union = [], set()
    for off in field_offsets:
        addrs = [struct_bytes * t + off for t in range(lanes)]
        instr.append(sectors_touched(addrs, field_bytes))
        for a in addrs:
            union.update(range(a // SECTOR, (a + field_bytes - 1) // SECTOR + 1))
    useful = lanes * len(list(field_offsets)) * field_bytes
    return {
        "instr_sectors": instr,
        "union_sectors": len(union),
        "useful": useful,
        "eff": useful / (len(union) * SECTOR),
    }


def soa_read_stats(n_fields_read: int, elem: int = 4, lanes: int = WARP) -> dict:
    """Structure of arrays (SoA): each field is a separate contiguous array.

    One field read by one warp uses lanes * elem bytes, which fill whole sectors. So the efficiency is 1.0.
    """
    per = sectors_touched([elem * t for t in range(lanes)], elem)
    return {"instr_sectors": [per] * n_fields_read, "union_sectors": per * n_fields_read,
            "useful": lanes * n_fields_read * elem, "eff": 1.0}


def pass_traffic_bytes(n_elems: int, union_sectors_per_warp: int) -> int:
    """Bytes moved when n_elems elements are read one warp at a time."""
    return n_elems // WARP * union_sectors_per_warp * SECTOR


def pass_traffic_mib(n_elems: int, union_sectors_per_warp: int) -> float:
    """The same traffic in MiB (1 MiB = 2^20 B)."""
    return pass_traffic_bytes(n_elems, union_sectors_per_warp) / 2**20


# ------------------------------------------------------------------ Practice 6: warp-aggregated compaction
def warp_compact_ranks(pred) -> dict:
    """Imitate cute.arch.vote_ballot_sync, cute.arch.popc, and lowest-set-bit leader selection.

    mask: one bit per lane, set when that lane's predicate is 1.
    count: number of set bits, which is the number of lanes that pass.
    leader: the lowest lane that passes (popc((m & -m) - 1)).
    ranks: for each passing lane, the number of passing lanes below it. This is its output slot.
    """
    m = 0
    for lane, p in enumerate(pred):
        if p:
            m |= 1 << lane
    ranks = [bin(m & ((1 << lane) - 1)).count("1") if pred[lane] else None for lane in range(len(pred))]
    return {
        "mask": m,
        "count": bin(m).count("1"),
        "leader": (m & -m).bit_length() - 1 if m else None,   # popc((m & -m) - 1)
        "ranks": ranks,
    }


def compaction_atomic_counts(n: int, p: float) -> dict:
    """Expected number of global atomics when each element passes with probability p, independently."""
    if n % WARP:
        raise ValueError("tail warp not modelled")
    warps = n // WARP
    per_thread = n * p
    p_warp_any = 1.0 - (1.0 - p) ** WARP
    return {"warps": warps, "per_thread": per_thread, "p_warp_any": p_warp_any,
            "per_warp": warps * p_warp_any, "ratio": per_thread / (warps * p_warp_any)}


# ------------------------------------------------------------------ Practice 7: float sum order
def sequential_sum_f32(vals: np.ndarray) -> float:
    """Add from left to right with a float32 accumulator (one thread runs a loop)."""
    return float(np.cumsum(vals.astype(np.float32), dtype=np.float32)[-1])


def tree_sum_f32(vals: np.ndarray) -> float:
    """Fixed binary tree. Each step folds the array in half and adds the back half to the front half.

    This has the same shape as a shared-memory tree or a shuffle tree. The values stay in float32.
    """
    v = vals.astype(np.float32).copy()
    assert len(v) & (len(v) - 1) == 0, "only lengths that are powers of 2"
    while len(v) > 1:
        half = len(v) // 2
        v = (v[:half] + v[half:]).astype(np.float32)
    return float(v[0])


def steps_at_or_above_f32(vals: np.ndarray, threshold: float = 2.0**19) -> int:
    """Number of steps in a sequential float32 sum where the running total is at or above threshold."""
    acc = np.cumsum(vals.astype(np.float32), dtype=np.float32)
    return int(np.count_nonzero(acc >= np.float32(threshold)))


def exact_sum(vals: np.ndarray) -> float:
    """Exact sum of float32 values. math.fsum adds exactly and rounds once to float64."""
    return math.fsum(float(x) for x in vals.astype(np.float32))


def stall_point_f32(x: float) -> float:
    """Value s near the first power of 2 where adding x to a float32 accumulator no longer changes it (s + x == s).

    The function starts with s = 1.0 and doubles s until s + x equals s. Then it returns s.
    """
    xf = np.float32(x)
    s = np.float32(1.0)
    while True:
        if np.float32(s + xf) == s:
            return float(s)
        s = np.float32(s * 2)


# ------------------------------------------------------------------ Shared helpers for the chapter numbers
def per_request_efficiency(avg_sectors: float, useful_per_request: float = 128.0) -> float:
    """Useful bytes per request divided by the bytes moved per request (avg_sectors x 32 B).

    With 32 full lanes of 4 B, useful_per_request is 128 B. The tail requests carry less, so this value is
    an approximation. The exact whole-image value is row_start_sector_stats()["avg_eff"].
    """
    return useful_per_request / (avg_sectors * SECTOR)


def dram_share(moved_bytes: float, duration_us: float, bw_tbs: float = HBM_TBS) -> float:
    """Ideal time at bw_tbs divided by the measured duration in microseconds (1.0 means the peak)."""
    return ideal_time_us(moved_bytes, bw_tbs) / duration_us


def bytes_to_gib(nbytes: float) -> float:
    """Convert bytes to GiB (1 GiB = 2^30 B)."""
    return nbytes / 2**30
