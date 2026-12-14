# -*- coding: utf-8 -*-
"""Analytical verification core for the Chapter 12 (`ch13` semantic ID) practice problems (plain Python).

Matches the inline drills and end-of-chapter practice problems in Chapter 12 (`chapters/ch12.tex`) and `exercises/problems/ex13_cute_dsl_python.md`.

The PTX lines, ncu numbers and times in the problems come from the B300 measurement files of this book's lab evidence.
This module recalculates the intermediate values and the answers of the solutions from those numbers.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex13_cute_dsl_python import (  # noqa: E402
    MAX_WARPS_PER_SM, NUM_SMS, REGS_PER_SM, auto_stages, persistent_stages, smem_total, stage_bytes, stage_cap_range,
    swizzle, tmem_alloc_columns,
)


# ------------------------------------------------------------------ Practice 1: one K1 load line to PTX
def p1_k1_loads(contig_elems: int = 4, elems_per_thread: int = 16, elem_bytes: int = 4) -> dict:
    """Tensor thrA, stride-1 mode of size 4: 16 contiguous bytes per group.

    16 scalar b32 loads, or 4 .v4 loads. One warp instruction moves 128 bytes with scalar loads
    and 512 bytes with .v4 loads (32 threads x 4 bytes, or 32 threads x 4 x 4 bytes).
    """
    return {
        "contig_bytes": contig_elems * elem_bytes,                           # 16 bytes
        "scalar_loads": elems_per_thread,                                    # 16 loads
        "v4_loads": elems_per_thread // 4,                                   # 4 loads
        "warp_bytes_scalar": 32 * elem_bytes,                                # 128 bytes
        "warp_bytes_v4": 32 * 4 * elem_bytes,                                # 512 bytes
    }


# ------------------------------------------------------------------ Practice 2: check that ncu caught the right kernel
K1_EXPECTED = {"block": 32 * 4, "grid": (4096 // 16) * (4096 // 128)}       # 128 threads per block, 8,192 blocks
K1_NCU_REPORT = {"kernel": "distribution_elementwise_grid_stride_kernel", "block": 256, "grid": 1184,
                 "duration_us": 64.51, "regs": 56}
K1_PTX_ENTRY = "cutlass_dsl_elementwise_add_kernel_kernel_cutlass_elementwise_add_kernel_"


def p2_is_same_kernel(report: dict, expected: dict = K1_EXPECTED) -> bool:
    """True when the block size and the grid size of the report match the expected values."""
    return report["block"] == expected["block"] and report["grid"] == expected["grid"]


def p2_filter_matches(pattern_substring: str, kernel_name: str) -> bool:
    """Simple model of the -k regex:<pattern> filter: a kernel is caught when its name contains the substring."""
    return pattern_substring in kernel_name


# ------------------------------------------------------------------ Practice 3: PTX constants to a shared-memory map
def p3_smem_map(expect_tx: int = 32768, wrap: int = 6, shl: int = 14, a_off: int = 16512) -> dict:
    a_stage = 1 << shl                                    # 16,384 bytes per A stage
    b_stage = expect_tx - a_stage                         # 16,384 bytes per B stage
    a_end = a_off + wrap * a_stage                        # 114,816 (start of B)
    b_end = a_end + wrap * b_stage                        # 213,120
    lo, hi = stage_cap_range(6, expect_tx, 16384)         # [231,424, 264,192)
    return {"a_stage": a_stage, "b_stage": b_stage, "stages": wrap, "b_start": a_end, "end": b_end,
            "ncu_kbyte": b_end / 1000, "cap_lo": lo, "cap_hi": hi,
            "stages_at_b300": auto_stages(expect_tx, 16384), "remainder": (232448 - 34816) % expect_tx}


# ------------------------------------------------------------------ Practice 4: missing proxy fence
P4_FIX = {
    "writer_proxy": "generic",            # st.shared / STS.128
    "reader_proxy": "async",              # cp.async.bulk.tensor (TMA store) / UTMASTG.3D
    "python": 'cute.arch.fence_proxy("async.shared", space="cta")',
    "ptx": "fence.proxy.async.shared::cta",
    "sass": ("MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S"),
}


def p4_order_ok(ops: list) -> bool:
    """The order must be: generic write, then proxy fence, then barrier, then async read.

    Example ops: ['sts', 'fence', 'bar', 'tma_store'] is correct. The fence must come before the barrier,
    because the barrier tells the issuing thread that the writes are ready. A barrier before the fence is wrong.
    """
    try:
        w = ops.index("sts")
        f = ops.index("fence", w + 1)
        b = ops.index("bar", f + 1)
        r = ops.index("tma_store", b + 1)
    except ValueError:
        return False
    return w < f < b < r


# ------------------------------------------------------------------ Practice 5: 2-CTA expect_tx and stages
def p5_two_cta() -> dict:
    s = stage_bytes(256, 128, 64, eb=2, cg=2)            # a: 16,384 bytes, b: 8,192 bytes, ab: 24,576 bytes, expect_tx: 49,152 bytes
    st = auto_stages(s["ab"], 16384)                       # 8 stages
    total = smem_total(256, 16384, st, s["ab"])            # 213,248 bytes
    flop_k = 2 * 128 * 128 * 64                            # 2 x 128 x 128 x 64 = 2,097,152 FLOP per tile
    return {**s, "stages": st, "remainder": (232448 - 34816) - st * s["ab"], "total": total,
            "flop_per_b_2cta": flop_k / s["ab"], "flop_per_b_1cta": flop_k / 32768,
            "ratio": (flop_k / s["ab"]) / (flop_k / 32768)}


# ------------------------------------------------------------------ Practice 6: ncu triage of K4 and experiment design
K4_NCU = {"duration_us": 371.46, "sm_pct": 34.40, "mem_pct": 85.17, "dram_pct": 2.93, "l2_pct": 44.57,
          "l1_pct": 89.13, "tensor_pct": 28.4, "cycles_per_issue": 54.78, "l1tex_stall": 44.1}


def p6_k4() -> dict:
    """Triage of kernel K4 from its ncu numbers: launch-bound or not, memory or compute side, the busiest layer, and the stall share."""
    r = K4_NCU
    layers = {"DRAM": r["dram_pct"], "L2": r["l2_pct"], "L1TEX": r["l1_pct"]}
    return {
        "launch_bound": r["duration_us"] < 5,
        "side": "memory" if r["mem_pct"] > r["sm_pct"] else "compute",
        "layer": max(layers, key=layers.get),
        "stall_share": r["l1tex_stall"] / r["cycles_per_issue"],          # 44.1 / 54.78 = 0.805 (80.5 percent)
        "suspect_ptx": "st.global.L1::no_allocate.b16",
        "suspect_count": 128,
        "stages_with_tma_store": persistent_stages(32768, 16384),              # 6 stages (down from 7)
        "stages_without": persistent_stages(32768, 0),                          # 7 stages
    }


# ------------------------------------------------------------------ Practice 7: attention grid
def p7_fmha(B: int = 4, S: int = 1024, H: int = 8, cta_rows: int = 256, threads: int = 512, regs: int = 128) -> dict:
    tiles = (S // cta_rows) * H * B                         # 128 tiles
    grid = min(NUM_SMS, tiles)
    s_min = next(s for s in range(cta_rows, 1 << 16, cta_rows) if (s // cta_rows) * H * B >= NUM_SMS)
    tiles_min = (s_min // cta_rows) * H * B
    return {
        "tiles": tiles, "grid": grid, "waves": round(grid / NUM_SMS, 2),
        "regs_per_cta": threads * regs, "ctas_per_sm": REGS_PER_SM // (threads * regs),
        "occupancy": (threads // 32) / MAX_WARPS_PER_SM,
        "s_min": s_min, "tiles_at_s_min": tiles_min, "rounds_at_s_min": round(tiles_min / NUM_SMS, 2),
        "tail_ctas": tiles_min - NUM_SMS,
    }


# ------------------------------------------------------------------ Practice 8: TMEM allocation
def p8_tmem() -> dict:
    a_need, b_need, c_need = 192, 128 * 2, 256 * 2
    return {
        "a_need": a_need, "a_alloc": tmem_alloc_columns(a_need), "a_waste": tmem_alloc_columns(a_need) - a_need,
        "b_need": b_need, "b_alloc": tmem_alloc_columns(b_need),
        "c_need": c_need, "c_alloc": tmem_alloc_columns(c_need), "c_ctas": 512 // tmem_alloc_columns(c_need),
    }


# ------------------------------------------------------------------ Practice 9: K7 swizzle
def p9_k7() -> dict:
    plain = 32 * 5 + 7
    swz = swizzle(5, 0, 5, plain)
    banks_plain = {(32 * r) % 32 for r in range(32)}
    banks_swz = {swizzle(5, 0, 5, 32 * r) % 32 for r in range(32)}
    return {
        "plain": plain, "swizzled": swz, "byte_addr": swz * 4, "xor": 7 ^ 5,
        "banks_plain": len(banks_plain), "banks_swz": len(banks_swz),
        "noswz_wavefronts": 8 * 32, "min_wavefronts": 8 * 4, "noswz_conflicts": 8 * 32 - 8 * 4,
        "swz_wavefronts": 32 * 1, "swz_conflicts": 0,
    }


# ------------------------------------------------------------------ Practice 10: static layout and conversion cost
def p10_overhead(kernel_us: float = 37.20, n_tensors: int = 3) -> dict:
    """Conversion overhead of the static layout: 2 to 3 us per tensor, as a share of the kernel time."""
    lo, hi = n_tensors * 2.0, n_tensors * 3.0
    return {"lo_us": lo, "hi_us": hi, "lo_pct": round(100 * lo / kernel_us, 1), "hi_pct": round(100 * hi / kernel_us, 1)}
