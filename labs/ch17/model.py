#!/usr/bin/env python3
"""Trace layout changes, TMEM addresses, occupancy and scoreboard waits.

Run python3 labs/ch17/model.py with NumPy. All examples use synthetic inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# NVIDIA B300 (SM103) Architectural Constants
# ---------------------------------------------------------------------------
B300_REGS_PER_SM = 65536
B300_WARP_SIZE = 32
B300_MAX_WARPS_PER_SM = 64
B300_MAX_CTAS_PER_SM = 32
B300_REG_ALLOC_UNIT = 256        # 256 registers per warp = 8 registers per thread granularity
B300_MIN_REGS_PER_THREAD = 24    # assumed register floor for this model
B300_MAX_REGS_PER_THREAD = 255
B300_UNIFIED_L1_SMEM_BYTES = 256 * 1024   # 256 KiB unified L1/SMEM data cache per SM
B300_MAX_SMEM_PER_SM_BYTES = 228 * 1024   # 228 KiB shared memory capacity per SM
B300_MAX_SMEM_PER_CTA_BYTES = 227 * 1024  # 227 KiB opt-in max dynamic SMEM per CTA
B300_TMEM_COLS_PER_SM = 512


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"CHECK FAILED: {msg}")


# ---------------------------------------------------------------------------
# 1. GF(2) Linear Layout Algebra & communication costs
# ---------------------------------------------------------------------------
def gf2_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiplication over GF(2)."""
    A2 = (np.asarray(A, dtype=np.int64) & 1)
    B2 = (np.asarray(B, dtype=np.int64) & 1)
    return (A2 @ B2) & 1


def gf2_inv(M: np.ndarray) -> np.ndarray:
    """Gauss-Jordan matrix inverse over GF(2). Raises ValueError if singular."""
    M2 = (np.asarray(M, dtype=np.int64) & 1).copy()
    n, m = M2.shape
    if n != m:
        raise ValueError(f"Expected square matrix over GF(2), got {M2.shape}")
    aug = np.concatenate([M2, np.eye(n, dtype=np.int64)], axis=1)
    for col in range(n):
        piv = None
        for row in range(col, n):
            if aug[row, col] == 1:
                piv = row
                break
        if piv is None:
            raise ValueError("Matrix is singular over GF(2)")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for row in range(n):
            if row != col and aug[row, col] == 1:
                aug[row] ^= aug[col]
    return aug[:, n:] & 1


def classify_convert_layout_gf2(
    L_src: np.ndarray,
    L_dst: np.ndarray,
    n_reg_bits: int,
    n_lane_bits: int,
    n_warp_bits: int,
) -> Dict[str, object]:
    """Compute C = L_dst^-1 @ L_src (mod 2) on hardware bit coordinates (reg, lane, warp)
    and classify by the largest scope that must exchange data:
      - Tier 0: C == I (identity; 0 instructions, 0 renames)
      - Tier 1: lane & warp rows depend only on themselves identically, only reg bits permute
                within each thread (intra-thread SSA value rename; 0 instructions)
      - Tier 2: warp rows are identity (no cross-warp movement), but lane bits mix with
                reg/lane bits (intra-warp SHFL.BFLY + PRMT; 0 B SMEM, 0 barriers)
      - Tier 3: warp rows depend on reg/lane or permute across warps (cross-warp SMEM
                exchange: swizzled STS + BAR.SYNC + LDS/LDSM)
    Columns/rows are ordered [reg_bits..., lane_bits..., warp_bits...].
    """
    n_tot = n_reg_bits + n_lane_bits + n_warp_bits
    L_s = np.asarray(L_src, dtype=np.int64) & 1
    L_d = np.asarray(L_dst, dtype=np.int64) & 1
    check(L_s.shape == (n_tot, n_tot) and L_d.shape == (n_tot, n_tot), "Dimension mismatch")
    C = gf2_matmul(gf2_inv(L_d), L_s)
    I = np.eye(n_tot, dtype=np.int64)

    r_end = n_reg_bits
    l_end = n_reg_bits + n_lane_bits
    warp_rows = C[l_end:, :]
    warp_id = I[l_end:, :]
    lane_rows = C[r_end:l_end, :]
    lane_id = I[r_end:l_end, :]

    if np.array_equal(C, I):
        tier = 0
        mechanism = "identity (0 instructions)"
    elif np.array_equal(warp_rows, warp_id) and np.array_equal(lane_rows, lane_id):
        tier = 1
        mechanism = "intra-thread register SSA rename (0 instructions)"
    elif np.array_equal(warp_rows, warp_id):
        tier = 2
        mechanism = "intra-warp warp-shuffle (SHFL.BFLY / PRMT, 0 B SMEM, 0 barriers)"
    else:
        tier = 3
        mechanism = "cross-warp shared-memory exchange (swizzled STS + BAR.SYNC + LDSM/LDS)"

    return {
        "C": C,
        "tier": tier,
        "mechanism": mechanism,
        "cross_warp": not np.array_equal(warp_rows, warp_id),
        "cross_lane": not np.array_equal(lane_rows, lane_id),
    }


# ---------------------------------------------------------------------------
# 2. CuTe TMEM Offset Algebra
# ---------------------------------------------------------------------------
def cute_tmem_offset(lane: int, col: int, row_stride: int = 65536, col_stride: int = 1) -> int:
    """Evaluate CuTe layout (128, N):(65536, 1) -> (lane << 16) | col."""
    check(0 <= lane < 128, f"TMEM lane {lane} out of [0, 128)")
    check(0 <= col < B300_TMEM_COLS_PER_SM, f"TMEM col {col} out of [0, 512)")
    return lane * row_stride + col * col_stride


# ---------------------------------------------------------------------------
# 3. B300 SM Occupancy & Spill Stack Forensics
# ---------------------------------------------------------------------------
def compute_b300_occupancy(
    regs_per_thread: int,
    threads_per_cta: int,
    smem_per_cta_bytes: int = 0,
    tmem_cols_per_cta: int = 0,
) -> Dict[str, object]:
    """Estimate B300 CTA/warp occupancy per SM from register, SMEM, thread, and TMEM limits."""
    check(1 <= threads_per_cta <= 1024, "Invalid thread count")
    check(0 <= smem_per_cta_bytes <= B300_MAX_SMEM_PER_CTA_BYTES, "Invalid shared memory size")
    check(0 <= tmem_cols_per_cta <= B300_TMEM_COLS_PER_SM, "Invalid TMEM allocation")
    check(regs_per_thread >= 0, "Invalid register count")
    check(threads_per_cta % B300_WARP_SIZE == 0, "threads_per_cta must be a multiple of 32")
    warps_per_cta = threads_per_cta // B300_WARP_SIZE
    eff_regs = max(B300_MIN_REGS_PER_THREAD, regs_per_thread)
    check(eff_regs <= B300_MAX_REGS_PER_THREAD, f"regs_per_thread={regs_per_thread} > 255")

    regs_per_warp = math.ceil((eff_regs * B300_WARP_SIZE) / B300_REG_ALLOC_UNIT) * B300_REG_ALLOC_UNIT
    alloc_regs_per_thread = regs_per_warp // B300_WARP_SIZE
    regs_per_cta = regs_per_warp * warps_per_cta

    ctas_by_regs = B300_REGS_PER_SM // regs_per_cta
    ctas_by_warps = B300_MAX_WARPS_PER_SM // warps_per_cta
    ctas_by_smem = (
        B300_MAX_SMEM_PER_SM_BYTES // smem_per_cta_bytes
        if smem_per_cta_bytes > 0
        else B300_MAX_CTAS_PER_SM
    )
    ctas_by_tmem = (
        B300_TMEM_COLS_PER_SM // tmem_cols_per_cta
        if tmem_cols_per_cta > 0
        else B300_MAX_CTAS_PER_SM
    )
    ctas_per_sm = min(B300_MAX_CTAS_PER_SM, ctas_by_regs, ctas_by_warps, ctas_by_smem, ctas_by_tmem)
    active_warps = ctas_per_sm * warps_per_cta
    occ_pct = 100.0 * active_warps / B300_MAX_WARPS_PER_SM
    return {
        "alloc_regs_per_thread": alloc_regs_per_thread,
        "regs_per_warp": regs_per_warp,
        "regs_per_cta": regs_per_cta,
        "ctas_by_regs": ctas_by_regs,
        "ctas_by_warps": ctas_by_warps,
        "ctas_by_smem": ctas_by_smem,
        "ctas_by_tmem": ctas_by_tmem,
        "ctas_per_sm": ctas_per_sm,
        "active_warps_per_sm": active_warps,
        "occupancy_pct": occ_pct,
    }


# ---------------------------------------------------------------------------
# 4. 128-Bit SM103 SASS Control-Word Decoder & Scoreboard Linter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SassControlInfo:
    word1: int
    stall: int
    no_yield: int
    yield_hint: bool
    wrtdb: int
    readb: int
    watdb: int
    reuse: int

    @property
    def write_barrier_str(self) -> str:
        return f"SB{self.wrtdb}" if self.wrtdb < 6 else "none"

    @property
    def read_barrier_str(self) -> str:
        return f"SB{self.readb}" if self.readb < 6 else "none"

    @property
    def wait_barriers(self) -> List[str]:
        return [f"SB{b}" for b in range(6) if (self.watdb >> b) & 1]

    @property
    def reuse_operands(self) -> List[str]:
        return [f"src{i}" for i in range(4) if (self.reuse >> i) & 1]


def decode_sm103_word1(word1: int) -> SassControlInfo:
    """Decode the 21 scheduling bits in `word1[61:41]` of a 128-bit SM90/SM100/SM103 SASS instruction."""
    w1 = int(word1) & ((1 << 64) - 1)
    stall = (w1 >> 41) & 0xF
    no_yield = (w1 >> 45) & 0x1
    wrtdb = (w1 >> 46) & 0x7
    readb = (w1 >> 49) & 0x7
    watdb = (w1 >> 52) & 0x3F
    reuse = (w1 >> 58) & 0xF
    return SassControlInfo(
        word1=w1,
        stall=stall,
        no_yield=no_yield,
        yield_hint=(no_yield == 0),
        wrtdb=wrtdb,
        readb=readb,
        watdb=watdb,
        reuse=reuse,
    )


def verify_worked_examples() -> None:
    # --- WE1 Part A: 8x8 tile (6 bits: r0,r1 | l0,l1 | w0,w1) over GF(2) ---
    # Logical coords: [row_0, row_1, row_2, col_0, col_1, col_2]
    # Source layout: reg=(col_0, col_1), lane=(col_2, row_0), warp=(row_1, row_2)
    L_src = np.array([
        [0, 0, 0, 1, 0, 0],  # row_0 <- l1
        [0, 0, 0, 0, 1, 0],  # row_1 <- w0
        [0, 0, 0, 0, 0, 1],  # row_2 <- w1
        [1, 0, 0, 0, 0, 0],  # col_0 <- r0
        [0, 1, 0, 0, 0, 0],  # col_1 <- r1
        [0, 0, 1, 0, 0, 0],  # col_2 <- l0
    ], dtype=np.int64)
    # Dst Tier 1 (swap r0 <-> r1 inside each thread):
    L_dst_t1 = L_src[:, [1, 0, 2, 3, 4, 5]]
    res_t1 = classify_convert_layout_gf2(L_src, L_dst_t1, 2, 2, 2)
    check(res_t1["tier"] == 1, f"Expected Tier 1, got {res_t1}")

    # Dst Tier 2 (transpose r0 <-> l0 within each warp; warp rows unchanged):
    L_dst_t2 = L_src[:, [2, 1, 0, 3, 4, 5]]
    res_t2 = classify_convert_layout_gf2(L_src, L_dst_t2, 2, 2, 2)
    check(res_t2["tier"] == 2, f"Expected Tier 2, got {res_t2}")

    # Dst Tier 3 (sharding N across warps: swap l0 <-> w0 across warps):
    L_dst_t3 = L_src[:, [0, 1, 4, 3, 2, 5]]
    res_t3 = classify_convert_layout_gf2(L_src, L_dst_t3, 2, 2, 2)
    check(res_t3["tier"] == 3 and res_t3["cross_warp"] is True, f"Expected Tier 3, got {res_t3}")

    print("Layout tiers:", res_t1["tier"], res_t2["tier"], res_t3["tier"])

    # --- WE1 Part B: Model a 128x256 FP16/BF16 GEMM epilogue math ---
    tile_bytes = 128 * 256 * 2
    check(tile_bytes == 65536, "128x256x2B must equal 65,536 B (64.0 KiB)")
    pass_bytes = 16384
    n_reps = tile_bytes // pass_bytes
    check(n_reps == 4, "64 KiB / 16 KiB = 4 passes")

    # --- WE2: CuTe TMEM (128, 128):(65536, 1) at (lane=37, col=96) ---
    off = cute_tmem_offset(37, 96)
    check(off == 2424928 and off == 0x00250060 and off == ((37 << 16) | 96), f"WE2 offset={off:#x}")

    print(f"TMEM lane 37, column 96: {off:#010x}")

    # Read X and R, write H and Y, read the weights once and write a row scale.
    useful_bytes = 4 * (4096 * 4096 * 2) + 4096 * 2 + 4096 * 4
    check(useful_bytes == 134_242_304, "BF16 RMSNorm traffic")
    for design, regs, threads, expected in [("A", 64, 128, 8), ("B", 77, 128, 6), ("C", 255, 256, 1)]:
        occ = compute_b300_occupancy(regs, threads)
        check(occ["ctas_per_sm"] == expected, f"Unexpected limit for {design}")
        print(f"{design}: {expected} CTA{'s' if expected > 1 else ''}, {occ['occupancy_pct']:g}% occupancy")

    # A 1,120-byte stack per thread can exceed the unified L1/SMEM capacity.
    check(256 * 1120 > B300_UNIFIED_L1_SMEM_BYTES, "Stack example")
    producer = decode_sm103_word1(0x000E6E0000002100)
    consumer = decode_sm103_word1(0x002FDA0003F26070)
    check(producer.wrtdb == 1 and producer.stall == 7, "Producer scheduling bits")
    check(consumer.watdb == 2 and consumer.stall == 13, "Consumer scheduling bits")
    check(consumer.watdb & (1 << producer.wrtdb), "Unmatched wait")
    print(f"Write SB{producer.wrtdb}, wait mask {consumer.watdb:06b}")


if __name__ == "__main__":
    verify_worked_examples()
    print("ALL CHECKS PASSED")
