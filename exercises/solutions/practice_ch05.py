"""Answer module for the Chapter 2 (`ch05` semantic ID: CuTe layout algebra) practice problems (standard library only).

Matches the inline drills and end-of-chapter practice problems in Chapter 2 (`chapters/ch02.tex`) and `exercises/problems/ex05_cute_layout.md`.

The layout operations (coalesce, composition, complement, logical_divide) come from the layout module
in the same folder. A layout is a (shape, stride) pair. Each shape and stride is an integer or a nested tuple.
Every result is computed by brute force: the code lists every index i and evaluates the layout at each one.
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ex05_cute_layout import (  # noqa: E402
    coalesce, composition, cosize, flatten, idx2crd, layout_eval, layout_table, logical_divide,
    same_function, show, size,
)

SECTOR_BYTES = 32   # Smallest unit of an L2 or DRAM access to global memory (one sector, 32 bytes)


def offsets(layout: tuple) -> list:
    """List of offsets, from enumerating the layout for i = 0 to size - 1."""
    return layout_table(layout[0], layout[1])


# ---------------------------------------------------------------- Practice 1 (cost of padding a shared-memory tile)
def padded_tile_report(shape: tuple, stride: tuple, elem_bytes: int) -> dict:
    """Size, cosize, holes and byte cost of a padded tile.

    A hole is an offset inside the cosize range that no coordinate points to.
    bytes_used = cosize * element bytes. bytes_ideal = size * element bytes.
    overhead_pct = (cosize - size) / size * 100.
    """
    offs = offsets((shape, stride))
    used = set(offs)
    cs = cosize(shape, stride)
    holes = [o for o in range(cs) if o not in used]
    return {
        "size": len(offs), "cosize": cs, "holes": len(holes), "hole_offsets": holes,
        "bytes_used": cs * elem_bytes, "bytes_ideal": len(offs) * elem_bytes,
        "overhead_pct": 100.0 * (cs - len(offs)) / len(offs),
        "coalesced": show(coalesce((shape, stride))),
    }


# ---------------------------------------------------------------- Practice 2 (stores through an overlapping layout)
def collision_report(shape: tuple, stride: tuple) -> dict:
    """How many coordinates share the same offset.

    If the layout is not injective (each offset is used once), two stores to the same offset race.
    """
    offs = offsets((shape, stride))
    cnt = Counter(offs)
    first = {}
    pair = None
    for i, o in enumerate(offs):
        if o in first and pair is None:
            pair = (first[o], i)
        first.setdefault(o, i)
    return {
        "size": len(offs), "distinct": len(cnt), "max_multiplicity": max(cnt.values()),
        "injective": len(cnt) == len(offs), "first_collision": pair,
    }


# ---------------------------------------------------------------- Practice 3 (diagnose the vector load width)
def vector_width_elems(shape: tuple, stride: tuple, elem_bits: int, max_bits: int = 128) -> int:
    """Number of elements that one vector load can move, when the first mode of the coalesced layout is a
    static, contiguous run with stride 1.

    Steps: take the gcd of three values: the run length, every other stride (how far each row or column
    start address is shifted, in elements), and the hardware maximum width max_bits // elem_bits.
    Round the gcd down to a power of 2. The base pointer is assumed to be 16-byte aligned.
    """
    c = coalesce((shape, stride))
    cs, cd = flatten(c[0]), flatten(c[1])
    if cd[0] != 1:
        return 1
    g = math.gcd(cs[0], max_bits // elem_bits)
    for d in cd[1:]:
        g = math.gcd(g, d)
    return 1 << (g.bit_length() - 1)


# ---------------------------------------------------------------- Practice 4 (ownership of a TV layout)
def tv_ownership(tv: tuple, tile_cosize: int) -> dict:
    """Check whether the TV layout owns every cell of the tile exactly once (exact cover).

    owners[o] is the list of (thread, value) pairs that map to cell o.
    Addresses outside the tile are counted separately as oob_cells.
    """
    shape = tv[0]
    nt, nv = size(shape[0]), size(shape[1])
    owners: dict = {}
    for t in range(nt):
        for v in range(nv):
            o = layout_eval(tv[0], tv[1], t + nt * v)
            owners.setdefault(o, []).append((t, v))
    dup = {o: w for o, w in owners.items() if len(w) > 1}
    oob = sum(1 for o in owners if not 0 <= o < tile_cosize)          # addresses outside the tile
    return {
        "threads": nt, "values": nv, "distinct": len(owners), "duplicated_cells": len(dup),
        "missing_cells": sum(1 for c in range(tile_cosize) if c not in owners), "oob_cells": oob,
        "exact_cover": len(dup) == 0 and set(owners) == set(range(tile_cosize)),
        "dup_example": next(iter(dup.items())) if dup else None,
    }


def tv_thread_offsets(data: tuple, tv: tuple, thread: int) -> list:
    """Compose the data layout A with the TV layout. Then return the offset of each value of one thread."""
    r = composition(data, tv)
    nt, nv = size(tv[0][0]), size(tv[0][1])
    return [layout_eval(r[0], r[1], thread + nt * v) for v in range(nv)]


# ---------------------------------------------------------------- Practice 5 (boundary tiles)
def boundary_report(m: int, n: int, bm: int, bn: int) -> dict:
    """Grid, waste and valid size of the last tile, when an M x N matrix is covered by bm x bn CTA tiles.

    Grid = ceil(M / bm) by ceil(N / bn). Padded = grid size times tile size. Wasted = padded - M * N.
    """
    gm, gn = -(-m // bm), -(-n // bn)
    padded = gm * bm * gn * bn
    return {
        "grid": (gm, gn), "ctas": gm * gn, "padded": padded, "real": m * n, "wasted": padded - m * n,
        "waste_pct": 100.0 * (padded - m * n) / padded,
        "last_valid": (m - (gm - 1) * bm, n - (gn - 1) * bn),
        "exact": m % bm == 0 and n % bn == 0,
    }


def divide_1d_oob(extent: int, tile: int) -> dict:
    """Count the cells outside the extent that the 1-D logical_divide(extent:1, tile:1) creates."""
    d = logical_divide((extent, 1), (tile, 1))
    offs = offsets(d)
    return {"layout": show(d), "size": len(offs), "covered": sorted(set(offs))[-1] + 1,
            "oob": sum(1 for o in offs if o >= extent)}


# ---------------------------------------------------------------- Practice 6 (SM80 16x8 C fragment store)
SM80_C_TV = (((4, 8), (2, 2)), ((32, 1), (16, 8)))   # LayoutC_TV: (lane, value) -> m + 16n


def c_store_sectors(ldc: int, elem_bytes: int, instr: int) -> dict:
    """Sectors of 32 bytes touched by one store instruction of a warp that writes the C fragment in row-major order.

    One store instruction is the pair of values 2 * instr and 2 * instr + 1.
    The row-major leading dimension is ldc elements.
    Each lane writes two neighboring columns (n and n + 1) of one row at once.
    With fp16x2, that is 4 bytes. The base pointer is assumed to be 32-byte aligned.
    """
    sectors = set()
    useful = 0
    for lane in range(32):
        for v in (2 * instr, 2 * instr + 1):
            o = layout_eval(SM80_C_TV[0], SM80_C_TV[1], lane + 32 * v)
            m, n = o % 16, o // 16
            lo = (m * ldc + n) * elem_bytes
            sectors.update(range(lo // SECTOR_BYTES, (lo + elem_bytes - 1) // SECTOR_BYTES + 1))
            useful += elem_bytes
    return {"sectors": len(sectors), "useful_bytes": useful,
            "efficiency_pct": 100.0 * useful / (len(sectors) * SECTOR_BYTES)}


# ---------------------------------------------------------------- Practice 7 (composition that fails silently)
def silent_composition_scan(a: tuple, strides: tuple, domain: int) -> dict:
    """Test A composed with (s:d) for every pair (s, d).

    Only the cases where the image of B lies inside the domain [0, domain) of A are checked.
    raised: pairs (s, d) that the implementation rejects because of a divisibility violation. This is a safe failure.
    ok: the result layout equals A(B(i)) for every i.
    silent: the call returns a result without an error, but for some i the result differs from A(B(i)). This is a bug.
    """
    raised, ok, silent = [], [], []
    for d in strides:
        for s in range(1, domain + 1):
            if (s - 1) * d >= domain:
                break
            try:
                r = composition(a, (s, d))
            except ValueError:
                raised.append((s, d))
                continue
            good = all(layout_eval(r[0], r[1], i) == layout_eval(a[0], a[1], d * i) for i in range(s))
            (ok if good else silent).append((s, d) if good else (s, d, show(r)))
    return {"raised": raised, "ok": ok, "silent": silent}


if __name__ == "__main__":
    print(padded_tile_report((128, 32), (1, 136), 2))
    print(collision_report((4, 8), (1, 3)))
    print(boundary_report(1000, 500, 128, 64))
    print(silent_composition_scan(((4, 6), (6, 1)), (1, 2, 3, 4, 6), 24)["silent"])
