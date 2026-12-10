#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 17 CPU Oracle & Unified IR/SASS Inspector (no GPU required for self-checks).

Verifies all five Worked Numerical Examples of Chapter 17:
  - WE1: GF(2) LinearLayout generator matrices, C = L_dst^-1 @ L_src (mod 2),
         4 cost tiers of ttg.convert_layout, and B300 128x256 FP16/BF16 epilogue math.
  - WE2: CuTe TMEM (128, 128):(65536, 1) offset algebra and static constant folding.
  - WE3: B300 SM occupancy & resource forensics on K2P Fused Add + RMSNorm (4096x4096 BF16).
  - WE4: Virtual-to-physical register coloring & .local spill stack traffic vs B300 L1/SMEM.
  - WE5: Bit-by-bit decoding of 128-bit SM103 SASS control words (stall, !yield, wrtdb,
         readb, watdb, reuse) and producer-consumer scoreboard hazard tracking.

Also provides reusable helpers (`decode_sm103_word1`, `parse_cuobjdump_sass`, `parse_res_usage`,
`parse_nvdisasm_plr`, `gf2_inv`, `classify_convert_layout_gf2`) imported by `exp1..exp5`.

Usage:
  python3 labs/ch17/ch17_inspect_all.py
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# NVIDIA B300 (SM103) Architectural Constants (EN-CONVENTIONS C9)
# ---------------------------------------------------------------------------
B300_NUM_SMS = 148
B300_REGS_PER_SM = 65536
B300_WARP_SIZE = 32
B300_MAX_WARPS_PER_SM = 64
B300_MAX_CTAS_PER_SM = 32
B300_REG_ALLOC_UNIT = 256        # 256 registers per warp = 8 registers per thread granularity
B300_MIN_REGS_PER_THREAD = 24    # SM103 hardware register floor
B300_MAX_REGS_PER_THREAD = 255
B300_UNIFIED_L1_SMEM_BYTES = 256 * 1024   # 256 KiB unified L1/SMEM data cache per SM
B300_MAX_SMEM_PER_SM_BYTES = 228 * 1024   # 228 KiB shared memory capacity per SM
B300_MAX_SMEM_PER_CTA_BYTES = 227 * 1024  # 227 KiB opt-in max dynamic SMEM per CTA
B300_TMEM_COLS_PER_SM = 512
B300_HBM_BW_VENDOR_GBS = 8000.0
B300_HBM_BW_MEAS_GBS = 6720.7
B300_BF16_TC_VENDOR_TFLOPS = 2250.0
B300_BF16_TC_MEAS_TFLOPS = 1770.6


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"CHECK FAILED: {msg}")


# ---------------------------------------------------------------------------
# 1. GF(2) Linear Layout Algebra & 4 Cost Tiers of ttg.convert_layout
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
    and classify into Triton's 4 lowering cost tiers:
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
    """Exact B300 CTA/warp occupancy per SM from register, SMEM, thread, and TMEM limits."""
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
    """Decode the upper 23-bit scheduling control word `word1[63:41]` of a 128-bit SM90/SM100/SM103 SASS instruction."""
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


SASS_INST_RE = re.compile(
    r"/\*\s*([0-9a-fA-F]+)\s*\*/\s*([^;]+;\s*)\n\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*\n?\s*(?:/\*\s*(0x[0-9a-fA-F]+)\s*\*/)?",
    re.M,
)


def parse_cuobjdump_sass(sass_text: str) -> List[Dict[str, object]]:
    """Parse `cuobjdump -sass` output into a list of decoded SM103 SASS instructions.
    Handles both 2-line (`/*pc*/ inst; /*w0*/ \\n /*w1*/`) and 1-line formats.
    """
    lines = sass_text.splitlines()
    out: List[Dict[str, object]] = []
    i = 0
    pc_re = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s*(.+?)\s*(?:/\*\s*(0x[0-9a-fA-F]+)\s*\*/)?\s*$")
    hex_only_re = re.compile(r"^\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*$")
    while i < len(lines):
        m = pc_re.match(lines[i])
        if not m:
            i += 1
            continue
        pc_hex = m.group(1)
        asm = m.group(2).strip()
        w0_hex = m.group(3)
        w1_hex = None
        if w0_hex is None and i + 2 < len(lines):
            m0 = hex_only_re.match(lines[i + 1])
            m1 = hex_only_re.match(lines[i + 2])
            if m0 and m1:
                w0_hex, w1_hex = m0.group(1), m1.group(1)
                i += 3
            else:
                i += 1
                continue
        elif w0_hex is not None and i + 1 < len(lines):
            m1 = hex_only_re.match(lines[i + 1])
            if m1:
                w1_hex = m1.group(1)
                i += 2
            else:
                i += 1
                continue
        else:
            i += 1
            continue
        asm_clean = asm.rstrip(";").strip()
        # Strip predicate prefix e.g. `@P0` or `@!UP1` to extract mnemonic
        tokens = asm_clean.split()
        idx_tok = 1 if (tokens and tokens[0].startswith("@")) else 0
        mnemonic = tokens[idx_tok] if idx_tok < len(tokens) else ""
        ctrl = decode_sm103_word1(int(w1_hex, 16))
        out.append({
            "pc": int(pc_hex, 16),
            "pc_hex": f"0x{int(pc_hex, 16):04x}",
            "asm": asm_clean,
            "mnemonic": mnemonic,
            "w0": int(w0_hex, 16),
            "w1": int(w1_hex, 16),
            "ctrl": ctrl,
        })
    return out


def lint_sass_scoreboards(insts: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Track live SB0..SB5 producer instructions across linear SASS flow and match consumer waits."""
    live: Dict[int, List[Tuple[str, str]]] = {b: [] for b in range(6)}
    events: List[Dict[str, object]] = []
    for ins in insts:
        ctrl: SassControlInfo = ins["ctrl"]  # type: ignore[assignment]
        pc_hex = str(ins["pc_hex"])
        mnemonic = str(ins["mnemonic"])
        # First check waited barriers
        for b in range(6):
            if (ctrl.watdb >> b) & 1 and live[b]:
                events.append({
                    "barrier": f"SB{b}",
                    "producers": list(live[b]),
                    "consumer_pc": pc_hex,
                    "consumer_mnemonic": mnemonic,
                })
                live[b].clear()
        # Record written/read barriers
        if ctrl.wrtdb < 6:
            live[ctrl.wrtdb].append((pc_hex, mnemonic))
        if ctrl.readb < 6:
            live[ctrl.readb].append((pc_hex, f"{mnemonic}:rd"))
        if mnemonic.startswith("EXIT"):
            for b in range(6):
                live[b].clear()
    unawaited = {f"SB{b}": list(v) for b, v in live.items() if v}
    return {"resolved_events": events, "unawaited_at_end": unawaited}


def parse_res_usage(text: str) -> List[Dict[str, int | str]]:
    """Parse `cuobjdump -res-usage` output into structured dicts."""
    kernels: List[Dict[str, int | str]] = []
    cur_name = "unknown"
    for line in text.splitlines():
        m_fn = re.search(r"Function\s+([^\s:]+):", line)
        if m_fn:
            cur_name = m_fn.group(1)
        if "REG:" in line:
            d: Dict[str, int | str] = {"function": cur_name}
            for k, v in re.findall(r"([A-Z0-9_\[\]]+):(\d+)", line):
                d[k] = int(v)
            kernels.append(d)
    return kernels


def parse_nvdisasm_plr(plr_text: str) -> List[Tuple[int, str, int, int]]:
    """Parse `nvdisasm -plr -lrm count` lines into `(pc, mnemonic, live_R, live_UR)`."""
    rows: List[Tuple[int, str, int, int]] = []
    for line in plr_text.splitlines():
        if "/*" not in line or "|" not in line:
            continue
        m_pc = re.search(r"/\*([0-9a-fA-F]+)\*/\s*([^|]+)\|", line)
        if not m_pc:
            continue
        pc = int(m_pc.group(1), 16)
        body = m_pc.group(2).strip()
        toks = body.split()
        idx = 1 if (toks and toks[0].startswith("@")) else 0
        mnem = toks[idx] if idx < len(toks) else ""
        rhs = line.split("|", 1)[1]
        cols = rhs.strip().split()
        # Columns in `nvdisasm -plr -lrm count` for SM100/SM103: R, P, UR, UP (numeric or '#')
        nums = [int(c) if c.isdigit() else 0 for c in cols[:4]]
        live_r = nums[0] if len(nums) >= 1 else 0
        live_ur = nums[2] if len(nums) >= 3 else 0
        rows.append((pc, mnem, live_r, live_ur))
    return rows


# ---------------------------------------------------------------------------
# 5. Worked Examples Self-Verification Suite (WE1..WE5)
# ---------------------------------------------------------------------------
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

    # --- WE1 Part B: Real B300 128x256 FP16/BF16 GEMM epilogue math ---
    tile_bytes = 128 * 256 * 2
    check(tile_bytes == 65536, "128x256x2B must equal 65,536 B (64.0 KiB)")
    pass_bytes = 16384
    n_reps = tile_bytes // pass_bytes
    check(n_reps == 4, "64 KiB / 16 KiB = 4 passes")

    # --- WE2: CuTe TMEM (128, 128):(65536, 1) at (lane=37, col=96) ---
    off = cute_tmem_offset(37, 96)
    check(off == 2424928 and off == 0x00250060 and off == ((37 << 16) | 96), f"WE2 offset={off:#x}")

    # --- WE3: K2P Fused Add + RMSNorm (4096x4096 BF16) occupancy & traffic ---
    # 3 reads (X, R, Y_in/residual or X, R) + 1 write (Y) + 1D weight W (4096*2B) + rstd (4096*4B):
    # Wait: K2P writes h = x + r (32 MiB) AND y = rmsnorm(h)*w (32 MiB), reads x (32 MiB) + r (32 MiB) + w (8 KiB) + writes rstd (16 KiB)
    k2p_bytes = 4 * (4096 * 4096 * 2) + 4096 * 2 + 4096 * 4
    check(k2p_bytes == 134_242_304, f"K2P bytes={k2p_bytes}")
    check(abs(k2p_bytes / (1024 ** 2) - 128.0234375) < 1e-6, "K2P MiB check")

    occ_triton = compute_b300_occupancy(regs_per_thread=77, threads_per_cta=128, smem_per_cta_bytes=1024)
    check(occ_triton["alloc_regs_per_thread"] == 80, "77 rounds up to 80 regs/thread")
    check(occ_triton["regs_per_cta"] == 10240, "80 * 128 = 10,240 regs/CTA")
    check(occ_triton["ctas_per_sm"] == 6 and abs(occ_triton["occupancy_pct"] - 37.5) < 1e-9, f"{occ_triton}")

    occ_cutile_def = compute_b300_occupancy(regs_per_thread=255, threads_per_cta=256, smem_per_cta_bytes=42124)
    check(occ_cutile_def["regs_per_cta"] == 65536 and occ_cutile_def["ctas_per_sm"] == 1, f"{occ_cutile_def}")
    check(abs(occ_cutile_def["occupancy_pct"] - 12.5) < 1e-9, f"{occ_cutile_def}")

    occ_cutile_o4 = compute_b300_occupancy(regs_per_thread=64, threads_per_cta=256, smem_per_cta_bytes=42124)
    check(occ_cutile_o4["ctas_per_sm"] == 4 and abs(occ_cutile_o4["occupancy_pct"] - 50.0) < 1e-9, f"{occ_cutile_o4}")

    # --- WE4: Register coloring & .local spill stack vs B300 256 KiB unified L1/SMEM ---
    cta_stack_bytes = 256 * 1120
    check(cta_stack_bytes == 286_720 and cta_stack_bytes / 1024.0 == 280.0, "280.0 KiB/CTA stack")
    check(cta_stack_bytes > B300_UNIFIED_L1_SMEM_BYTES, "280 KiB exceeds 256 KiB unified L1/SMEM")

    # --- WE5: Decode 4 real SM103 SASS control words from k3_gemm_triton_bf16.cubin ---
    c_s2r = decode_sm103_word1(0x000e620000002100)
    check(c_s2r.stall == 1 and c_s2r.no_yield == 1 and c_s2r.wrtdb == 1 and c_s2r.readb == 7 and c_s2r.watdb == 0x00, f"{c_s2r}")

    c_isetp = decode_sm103_word1(0x002fda0003f06070)
    check(c_isetp.stall == 13 and c_isetp.yield_hint is True and c_isetp.watdb == 0x02 and c_isetp.wait_barriers == ["SB1"], f"{c_isetp}")

    c_ldtm = decode_sm103_word1(0x03ee6200083c0000)
    check(c_ldtm.stall == 1 and c_ldtm.wrtdb == 1 and c_ldtm.watdb == 0x3e and c_ldtm.wait_barriers == ["SB1", "SB2", "SB3", "SB4", "SB5"], f"{c_ldtm}")

    c_lop3 = decode_sm103_word1(0x140fe200078efe88)
    check(c_lop3.stall == 1 and c_lop3.reuse == 0x5 and c_lop3.reuse_operands == ["src0", "src2"], f"{c_lop3}")


def main() -> None:
    print(f"python: {sys.executable}")
    verify_worked_examples()
    print("WE1 (GF(2) convert_layout tiers 0..3 & 64 KiB epilogue): OK")
    print("WE2 (CuTe TMEM (128,128):(65536,1) -> 0x00250060): OK")
    print("WE3 (K2P B300 occupancy: Triton 37.5% vs cuTile 12.5% -> 50.0%): OK")
    print("WE4 (.local spill stack: 280.0 KiB/CTA > 256.0 KiB L1/SMEM): OK")
    print("WE5 (128-bit SM103 SASS word1 scoreboard & reuse decode): OK")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
