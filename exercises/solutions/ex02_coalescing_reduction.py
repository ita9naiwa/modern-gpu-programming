"""ex02: Counting memory transactions, warp shuffle reduction, and warp scan (solution module).

Problem file: ../problems/ex02_coalescing_reduction.md
Model: one load by a warp of 32 lanes touches some 32 B sectors and 128 B lines. This model counts them
for aligned DRAM accesses. The functions compute addresses. They do not measure anything on a GPU.
"""
from __future__ import annotations

SECTOR, LINE, WARP = 32, 128, 32


def warp_addresses(base: int, stride_elems: int, elem_bytes: int = 4, lanes: int = WARP) -> list:
    """Byte address that lane t reads = base + t * stride_elems * elem_bytes."""
    return [base + t * stride_elems * elem_bytes for t in range(lanes)]


# ---------------------------------------------------------------- Problem 1
def sectors_touched(addrs: list, access_bytes: int = 4) -> int:
    """Count the different 32 B sectors that the byte range [a, a + access_bytes) touches, for each address a.

    Stride 1 (float, aligned): bytes 0..127 fall in sectors 0..3, so the count is 4.
    Stride 2: bytes 0..251 fall in 8 sectors.
    Stride 32: addresses 0, 128, ... fall in 32 sectors.
    Base = 16 B (not aligned) with stride 1: bytes 16..143 fall in sectors 0..4, so the count is 5.
    The same range spans 2 different 128 B lines.
    """
    s = set()
    for a in addrs:
        s.update(range(a // SECTOR, (a + access_bytes - 1) // SECTOR + 1))
    return len(s)


def lines_touched(addrs: list, access_bytes: int = 4) -> int:
    s = set()
    for a in addrs:
        s.update(range(a // LINE, (a + access_bytes - 1) // LINE + 1))
    return len(s)


# ---------------------------------------------------------------- Problem 2
def efficiency(addrs: list, access_bytes: int = 4) -> float:
    """Useful bytes / bytes actually moved = (number of different addresses × access_bytes) / (number of sectors × 32 B)."""
    return len(set(addrs)) * access_bytes / (sectors_touched(addrs, access_bytes) * SECTOR)


# ---------------------------------------------------------------- Problem 3
def aos_field_addresses(struct_bytes: int = 12, lanes: int = WARP) -> list:
    """Address that lane t reads for `p[t].x` in an AoS (array of structs) `struct{float x,y,z;}`. It is 12 * t.

    Bytes 0..375 fall in sectors 0..11, so the warp uses 12 sectors (384 B moved).
    Useful bytes are 128 B, so efficiency = 128 / 384 = 33.3%.
    With SoA (a separate x[] array), the warp uses 4 sectors, which is 100% efficiency.
    """
    return [struct_bytes * t for t in range(lanes)]


# ---------------------------------------------------------------- Problem 4
def transpose_sector_counts(n_cols: int) -> tuple:
    """Naive transpose of a row-major matrix with N columns: `out[x*N + y] = in[y*N + x]`.

    If lane = x, the write address is 4 * N * lane. For N >= 32, each lane writes to a different sector,
    so the write touches 32 sectors. The read touches 4 sectors.
    If you put a 32 x 32 tile in SMEM (shared memory) and read rows and columns swapped, the write
    also covers a contiguous 128 B range, which is 4 sectors.
    Returns (sectors for the naive write, sectors for the tiled write in SMEM).
    """
    naive = sectors_touched([4 * n_cols * t for t in range(WARP)])
    tiled = sectors_touched(warp_addresses(0, 1))
    return naive, tiled


# ---------------------------------------------------------------- Problem 5
def shfl_down_trace(vals: list) -> list:
    """State after each step of the arch.shuffle_sync_down reduction. offset = 16, 8, 4, 2, 1 (5 steps).

    v[i] += v[i + off]. If i + off >= 32, the shuffle returns lane i's own value, so v[i] += v[i].
    After 5 steps, only lane 0 holds the full sum. The other lanes hold partial sums and duplicates.
    Returns a list of length 6: the start state plus 5 steps.
    """
    v = list(vals)
    states = [list(v)]
    off = WARP // 2
    while off:
        v = [v[i] + (v[i + off] if i + off < WARP else v[i]) for i in range(WARP)]
        states.append(list(v))
        off //= 2
    return states


def warp_reduce_sum(vals: list) -> float:
    return shfl_down_trace(vals)[-1][0]


def shfl_xor_reduce(vals: list) -> list:
    """Butterfly reduction: v[i] += v[i ^ off], with off = 16, 8, 4, 2, 1. Every lane ends with the full sum."""
    v = list(vals)
    off = WARP // 2
    while off:
        v = [v[i] + v[i ^ off] for i in range(WARP)]
        off //= 2
    return v


# ---------------------------------------------------------------- Problem 6
def block_reduce(vals: list) -> float:
    """Sum of a whole block. len(vals) is a multiple of 32 and at most 1024.

    Step 1: each warp runs a shuffle reduction. Lane 0 of each warp writes its partial sum to SMEM[warp_id].
    Then arch.sync_threads() makes every thread wait for the others.
    Step 2: warp 0 reduces the partial sums with a shuffle reduction. It pads the list with 0 if there are fewer than 32 partial sums.
    """
    assert len(vals) % WARP == 0 and len(vals) <= 1024
    partial = [warp_reduce_sum(vals[w * WARP:(w + 1) * WARP]) for w in range(len(vals) // WARP)]
    partial += [0] * (WARP - len(partial))
    return warp_reduce_sum(partial)


def buggy_warp_result(vals: list) -> float:
    """[Buggy version] Reads the result from lane 31. shfl_down collects the sum in lane 0, not lane 31."""
    return shfl_down_trace(vals)[-1][WARP - 1]


# ---------------------------------------------------------------- Problem 7
def warp_inclusive_scan(vals: list) -> list:
    """Hillis-Steele scan with arch.shuffle_sync_up: offset = 1, 2, 4, 8, 16. Lanes below the offset keep their own value.

    An input of [1] * 32 gives [1, 2, 3, ..., 32].
    """
    v = list(vals)
    off = 1
    while off < WARP:
        v = [v[i] + (v[i - off] if i >= off else 0) for i in range(WARP)]
        off *= 2
    return v


def warp_exclusive_scan(vals: list) -> list:
    inc = warp_inclusive_scan(vals)
    return [0] + inc[:-1]


def hillis_steele_adds(n: int = WARP) -> int:
    """Number of additions in Hillis-Steele = sum over off = 1, 2, 4, ... < n of (n - off).

    For n = 32: 31 + 30 + 28 + 24 + 16 = 129. A sequential scan needs only 31 additions.
    """
    total, off = 0, 1
    while off < n:
        total += n - off
        off *= 2
    return total


# ---------------------------------------------------------------- Problem 8
def reduction_time_ms(n_elems: int, bw_tbs: float, elem_bytes: int = 4) -> float:
    """A sum reads N values once. It is memory-bound, so time = (N × 4 B) / bandwidth.

    N = 2^30 floats (2^30 × 4 B = 4 GiB). Bandwidth = 8 TB/s (B300 vendor value).
    4 × 2^30 B / (8e12 B/s) = 0.537 ms.
    """
    return n_elems * elem_bytes / (bw_tbs * 1e12) * 1e3
