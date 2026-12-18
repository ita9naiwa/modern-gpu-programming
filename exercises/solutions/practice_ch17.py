# -*- coding: utf-8 -*-
"""Verified solutions for Chapter 17 Practice Problems 1-12 (Python + NumPy, no GPU required)."""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex17_gpu_compiler_internals import (  # noqa: E402
    B300_MAX_SMEM_CTA,
    B300_REGS_PER_SM,
    B300_REG_WARP_GRAN,
    B300_TMEM_COLS,
    NVPTX_ADDRSPACES,
    classify_convert_layout_gf2,
    compute_b300_occupancy,
    cute_tmem_offset,
    decode_sm103_word1,
    pack_2d_intervals,
    parse_and_lint_sass_scoreboards,
)


def p1_nvptx_addrspaces() -> Dict[int, Dict[str, object]]:
    """Practice 1: Classify LLVM NVPTX addrspace(0..7) under SM103 shortptr."""
    return {k: dict(v) for k, v in NVPTX_ADDRSPACES.items()}


def p2_decode_four_word1() -> List[Dict[str, object]]:
    """Practice 2: Decode four SM103 SASS word1 hex control words by hand."""
    samples = [
        ("S2R R0, SR_TID.X", 0x000E6E0000002100),
        ("ISETP.GE.U32.AND P1, PT, R0, 0x20, PT", 0x002FDA0003F26070),
        ("IABS R8, R11", 0x004FE20000000000),
        ("LOP3.LUT R5, R134.reuse, R19, RZ, 0xfc, !PT", 0x040FE400078EFCFF),
    ]
    out = []
    for asm, w1 in samples:
        c = decode_sm103_word1(w1)
        out.append(
            {
                "asm": asm,
                "word1": w1,
                "stall": c.stall,
                "yield": c.yield_hint,
                "wrt": c.wrt_name,
                "rd": c.rd_name,
                "wait": c.wait_list,
                "reuse": c.reuse_list,
            }
        )
    return out


def p3_gf2_tier_classification() -> Dict[str, Dict[str, object]]:
    """Practice 3: Classify three 16x16 (4-warp, 8-bit) convert_layout pairs over GF(2).

    Bit ordering: [r0, r1, l0, l1, l2, l3, w0, w1] (2 reg bits, 4 lane bits, 2 warp bits).
    """
    I8 = np.eye(8, dtype=np.int64)
    # Pair A: swap r0 and r1 -> Tier 1 (intra-thread SSA rename)
    L_a = I8.copy()
    L_a[:, [0, 1]] = L_a[:, [1, 0]]
    # Pair B: swap r0 and l0 -> Tier 2 (intra-warp SHFL.BFLY)
    L_b = I8.copy()
    L_b[:, [0, 2]] = L_b[:, [2, 0]]
    # Pair C: swap l0 and w0 -> Tier 3 (cross-warp SMEM + BAR.SYNC)
    L_c = I8.copy()
    L_c[:, [2, 6]] = L_c[:, [6, 2]]
    return {
        "pair_A": classify_convert_layout_gf2(I8, L_a, 2, 4, 2),
        "pair_B": classify_convert_layout_gf2(I8, L_b, 2, 4, 2),
        "pair_C": classify_convert_layout_gf2(I8, L_c, 2, 4, 2),
    }


def p4_maxnreg_for_3_ctas_per_sm(threads_per_cta: int = 256) -> Dict[str, object]:
    """Practice 4: Derive the register budget for three resident CTAs."""
    warps = (threads_per_cta + 31) // 32
    units_per_warp = B300_REGS_PER_SM // (3 * warps * B300_REG_WARP_GRAN)
    target = min(255, units_per_warp * B300_REG_WARP_GRAN // 32)
    occ_80 = compute_b300_occupancy(80, threads_per_cta)
    occ_88 = compute_b300_occupancy(88, threads_per_cta)
    return {"target_maxnreg": target, "occ_at_80": occ_80, "occ_at_88": occ_88}


def p5_cute_tmem_address(lane: int = 95, col: int = 192) -> Dict[str, object]:
    """Practice 5: CuTe TMEM (128,256):(65536,1) address for (lane=95, col=192)."""
    off = cute_tmem_offset(lane, col)
    assert off == ((lane << 16) | col)
    return {"lane": lane, "col": col, "offset_dec": off, "offset_hex": f"0x{off:08x}"}


def p6_divisibility_vector_width(divisibility_elems: int, elem_bytes: int = 2) -> Dict[str, object]:
    """Practice 6: Compute max contiguous load bytes & SASS instruction for a given alignment."""
    max_bytes = min(16, divisibility_elems * elem_bytes)
    size_per_thread = max_bytes // elem_bytes
    sass = "LDG.E.128" if max_bytes == 16 else (f"LDG.E.U{max_bytes * 8}" if max_bytes < 4 else f"LDG.E.{max_bytes * 8}")
    return {"max_bytes": max_bytes, "size_per_thread": size_per_thread, "sass": sass}


def p7_addrspacecast_damage(iterations: int = 32, fixed_cost: float = 8, load_cost: float = 1) -> Dict[str, object]:
    """Compare a repeated load with a single hoisted load in arbitrary cost units."""
    generic = fixed_cost + iterations * load_cost
    disjoint = fixed_cost + load_cost
    return {
        "generic_cost": generic,
        "disjoint_cost": disjoint,
        "speedup": generic / disjoint,
        "generic_lds": iterations,
        "disjoint_lds": 1,
    }


def p8_2d_smem_tmem_packing() -> Dict[str, object]:
    """Practice 8: 2D liveness packing for 4 SMEM buffers and 3 TMEM tiles."""
    smem_intervals = [
        ("Q_smem", 0, 10, 32_768),
        ("K_stage0", 1, 5, 32_768),
        ("V_stage0", 3, 8, 32_768),
        ("K_stage1", 6, 10, 32_768),
    ]
    tmem_intervals = [
        ("S_acc", 1, 4, 128),
        ("P_tmem", 4, 7, 128),
        ("O_acc", 0, 10, 256),
    ]
    smem_res = pack_2d_intervals(smem_intervals)
    tmem_res = pack_2d_intervals(tmem_intervals)
    return {
        "smem_peak_bytes": smem_res["peak"],
        "smem_fits_b300": smem_res["peak"] <= B300_MAX_SMEM_CTA,
        "smem_offsets": smem_res["offsets"],
        "tmem_peak_cols": tmem_res["peak"],
        "tmem_fits_b300": tmem_res["peak"] <= B300_TMEM_COLS,
        "tmem_offsets": tmem_res["offsets"],
    }


def p9_epilogue_ldtm_vs_tma() -> Dict[str, object]:
    """Practice 9: Monolithic LDTM.x128 + Tier-3 convert_layout vs chunked LDTM.x32 + UTMASTG."""
    tile_bytes = 128 * 256 * 2  # 65,536 B = 64 KiB FP16/BF16
    n_reps = 4
    pass_bytes = tile_bytes // n_reps  # 16,384 B = 16 KiB
    occ_mono = compute_b300_occupancy(170, 256)
    occ_chunk = compute_b300_occupancy(39, 256)
    return {
        "tile_bytes": tile_bytes,
        "n_reps": n_reps,
        "pass_bytes": pass_bytes,
        "mono_occ_pct": occ_mono["occupancy_pct"],
        "chunk_occ_pct": occ_chunk["occupancy_pct"],
    }


def p10_register_occupancy() -> Dict[str, Dict[str, object]]:
    """Estimate residency from each design's register and thread counts."""
    designs = {"A": (64, 128), "B": (77, 128), "C": (255, 256)}
    return {name: compute_b300_occupancy(*pair) for name, pair in designs.items()}


def p11_scoreboard_linter_demo() -> Dict[str, object]:
    """Practice 11: Run the SM103 SASS scoreboard linter on four example instructions."""
    snippet = """
        /*0010*/                   S2R R0, SR_TID.X ;                                 /* 0x0000000000007919 */
                                                                                      /* 0x000e6e0000002100 */
        /*0050*/                   ISETP.GE.U32.AND P1, PT, R0, 0x20, PT ;            /* 0x000000200000780c */
                                                                                      /* 0x002fda0003f26070 */
        /*0210*/                   S2R R11, SR_CTAID.X ;                              /* 0x00000000000b7919 */
                                                                                      /* 0x000ea20000002500 */
        /*0320*/                   IABS R8, R11 ; /* 0x0000000b00087213 */
                                                                                      /* 0x004fe20000000000 */
    """
    return parse_and_lint_sass_scoreboards(snippet)


def p12_chunked_row_max(tile: np.ndarray, chunk_cols: int = 32) -> np.ndarray:
    """Keep one running maximum per row, including a final partial slice."""
    if tile.ndim != 2 or tile.shape[1] == 0 or chunk_cols <= 0:
        raise ValueError("expected a matrix with columns and a positive chunk size")
    maxima = np.full(tile.shape[0], -np.inf, dtype=tile.dtype)
    for start in range(0, tile.shape[1], chunk_cols):
        chunk = tile[:, start : start + chunk_cols]
        np.maximum(maxima, chunk.max(axis=1), out=maxima)
    return maxima
