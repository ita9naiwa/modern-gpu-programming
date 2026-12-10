# -*- coding: utf-8 -*-
"""Core reference implementations for Chapter 17: GPU Compiler Internals (MLIR / Triton / CuTe / cuTile / NVPTX / SASS).

Pure Python + NumPy (no GPU required). All hardware constants follow NVIDIA B300 (SM103):
  - 65,536 32-bit registers per SM, 256-register warp allocation granularity (8 regs/thread/warp step)
  - 64 warps/SM max, 32 CTAs/SM max, 256 KiB unified L1/SMEM (227 KiB = 232,448 B max dynamic SMEM/CTA)
  - 512 TMEM columns x 128 lanes per SM (256 KiB TMEM)
  - 128-bit SM103 SASS instructions with 23-bit control word in word1[63:41]
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

B300_REGS_PER_SM = 65_536
B300_MAX_WARPS_PER_SM = 64
B300_MAX_CTAS_PER_SM = 32
B300_REG_WARP_GRAN = 256
B300_MAX_SMEM_CTA = 232_448  # 227 KiB
B300_UNIFIED_L1_SMEM = 262_144  # 256 KiB
B300_TMEM_COLS = 512
B300_TMEM_LANES = 128

NVPTX_ADDRSPACES: Dict[int, Dict[str, object]] = {
    0: {"ptx": "generic", "bits_shortptr": 64, "load_sass": "LD.E", "desc": "Generic (runtime-tagged)"},
    1: {"ptx": ".global", "bits_shortptr": 64, "load_sass": "LDG.E", "desc": "Global HBM / L2 / L1"},
    3: {"ptx": ".shared::cta", "bits_shortptr": 32, "load_sass": "LDS", "desc": "CTA-local shared memory"},
    4: {"ptx": ".const", "bits_shortptr": 32, "load_sass": "LDCU", "desc": "Constant bank c[0x0]"},
    5: {"ptx": ".local", "bits_shortptr": 32, "load_sass": "LDL", "desc": "Thread-private local stack"},
    6: {"ptx": "tmem", "bits_shortptr": 32, "load_sass": "LDTM", "desc": "Blackwell Tensor Memory"},
    7: {"ptx": ".shared::cluster", "bits_shortptr": 32, "load_sass": "LDS", "desc": "Cluster distributed SMEM"},
}


def gf2_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiplication over GF(2)."""
    return (A.astype(np.int64) @ B.astype(np.int64)) & 1


def gf2_inv(M: np.ndarray) -> np.ndarray:
    """Invert a square binary matrix over GF(2) using Gauss-Jordan elimination."""
    M = (np.array(M, dtype=np.int64) & 1).copy()
    n = M.shape[0]
    aug = np.concatenate([M, np.eye(n, dtype=np.int64)], axis=1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r, col]:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Matrix is singular over GF(2)")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, n:]


def classify_convert_layout_gf2(
    L_src: np.ndarray,
    L_dst: np.ndarray,
    n_reg_bits: int,
    n_lane_bits: int,
    n_warp_bits: int,
) -> Dict[str, object]:
    """Compute C = L_dst^{-1} L_src over GF(2) and classify into Tier 0..3.

    Hardware coordinate ordering: [reg_0..reg_{r-1}, lane_0..lane_{l-1}, warp_0..warp_{w-1}].
    - Tier 0: C == I (identity, 0 instructions)
    - Tier 1: lane and warp blocks are identity and off-diagonal blocks touching lane/warp are 0 (0 instructions)
    - Tier 2: warp block is identity and no cross-warp mixing (intra-warp SHFL.BFLY + PRMT, 0 B SMEM)
    - Tier 3: warp bits mix with reg/lane or permute across warps (swizzled SMEM + BAR.SYNC)
    """
    L_src = np.asarray(L_src, dtype=np.int64) & 1
    L_dst = np.asarray(L_dst, dtype=np.int64) & 1
    C = gf2_matmul(gf2_inv(L_dst), L_src)
    n = C.shape[0]
    assert n == n_reg_bits + n_lane_bits + n_warp_bits
    I = np.eye(n, dtype=np.int64)
    if np.array_equal(C, I):
        return {"tier": 0, "cost": "0 insts (identity)", "C": C}

    r_end = n_reg_bits
    l_end = n_reg_bits + n_lane_bits

    lane_warp_unchanged = (
        np.array_equal(C[r_end:, r_end:], np.eye(n - r_end, dtype=np.int64))
        and np.all(C[r_end:, :r_end] == 0)
        and np.all(C[:r_end, r_end:] == 0)
    )
    if lane_warp_unchanged:
        return {"tier": 1, "cost": "0 insts (intra-thread SSA rename)", "C": C}

    warp_unchanged = (
        np.array_equal(C[l_end:, l_end:], np.eye(n_warp_bits, dtype=np.int64))
        and np.all(C[l_end:, :l_end] == 0)
        and np.all(C[:l_end, l_end:] == 0)
    )
    if warp_unchanged:
        return {"tier": 2, "cost": "SHFL.BFLY + PRMT (0 B SMEM, 0 BAR.SYNC)", "C": C}

    return {"tier": 3, "cost": "STS.128 -> BAR.SYNC -> LDSM (swizzled SMEM)", "C": C}


def cute_tmem_offset(lane: int, col: int, row_stride: int = 65_536, col_stride: int = 1) -> int:
    """Evaluate CuTe TMEM layout (128, N):(65536, 1) -> (lane << 16) | col."""
    return lane * row_stride + col * col_stride


def compute_b300_occupancy(
    regs_per_thread: int,
    threads_per_cta: int,
    smem_per_cta: int = 0,
) -> Dict[str, object]:
    """Compute exact B300 SM103 occupancy from register, warp, CTA, and SMEM limits."""
    warps_per_cta = math.ceil(threads_per_cta / 32)
    regs_per_warp = math.ceil((regs_per_thread * 32) / B300_REG_WARP_GRAN) * B300_REG_WARP_GRAN
    alloc_regs_per_thread = regs_per_warp // 32
    regs_per_cta = regs_per_warp * warps_per_cta
    ctas_by_reg = B300_REGS_PER_SM // regs_per_cta if regs_per_cta > 0 else B300_MAX_CTAS_PER_SM
    ctas_by_warp = B300_MAX_WARPS_PER_SM // warps_per_cta
    ctas_by_smem = B300_MAX_SMEM_CTA // smem_per_cta if smem_per_cta > 0 else B300_MAX_CTAS_PER_SM
    ctas_per_sm = min(ctas_by_reg, ctas_by_warp, ctas_by_smem, B300_MAX_CTAS_PER_SM)
    active_warps = ctas_per_sm * warps_per_cta
    occ_pct = 100.0 * active_warps / B300_MAX_WARPS_PER_SM
    return {
        "regs_per_thread": regs_per_thread,
        "alloc_regs_per_thread": alloc_regs_per_thread,
        "regs_per_cta": regs_per_cta,
        "warps_per_cta": warps_per_cta,
        "ctas_by_reg": ctas_by_reg,
        "ctas_by_warp": ctas_by_warp,
        "ctas_by_smem": ctas_by_smem,
        "ctas_per_sm": ctas_per_sm,
        "active_warps": active_warps,
        "occupancy_pct": occ_pct,
    }


def pack_2d_intervals(intervals: Sequence[Tuple[str, int, int, int]]) -> Dict[str, object]:
    """Greedy first-fit 2D liveness-interval packing for SMEM bytes or TMEM columns.

    Each entry is (name, start_op, end_op, size). Intervals [start, end] are inclusive.
    Returns placements {name: offset} and peak total size.
    """
    ordered = sorted(intervals, key=lambda x: (x[1], -x[3]))
    placed: List[Tuple[str, int, int, int, int]] = []
    offsets: Dict[str, int] = {}
    peak = 0
    for name, s, e, sz in ordered:
        occ = sorted((o, o + z) for _, os_, oe_, o, z in placed if not (oe_ < s or e < os_))
        cand = 0
        for lo, hi in occ:
            if cand + sz <= lo:
                break
            cand = max(cand, hi)
        placed.append((name, s, e, cand, sz))
        offsets[name] = cand
        peak = max(peak, cand + sz)
    return {"offsets": offsets, "peak": peak}


@dataclass(frozen=True)
class SassControlWord:
    word1: int
    stall: int
    not_yield: int
    wrtdb: int
    readb: int
    watdb: int
    reuse: int

    @property
    def yield_hint(self) -> bool:
        return self.not_yield == 0

    @property
    def wrt_name(self) -> str:
        return f"SB{self.wrtdb}" if self.wrtdb < 6 else "none"

    @property
    def rd_name(self) -> str:
        return f"SB{self.readb}" if self.readb < 6 else "none"

    @property
    def wait_list(self) -> List[str]:
        return [f"SB{i}" for i in range(6) if (self.watdb >> i) & 1]

    @property
    def reuse_list(self) -> List[str]:
        return [f"src{i}" for i in range(4) if (self.reuse >> i) & 1]


def decode_sm103_word1(word1: int) -> SassControlWord:
    """Decode the 23-bit SM103 SASS hardware control word in word1[63:41]."""
    stall = (word1 >> 41) & 0xF
    not_yield = (word1 >> 45) & 0x1
    wrtdb = (word1 >> 46) & 0x7
    readb = (word1 >> 49) & 0x7
    watdb = (word1 >> 52) & 0x3F
    reuse = (word1 >> 58) & 0xF
    return SassControlWord(
        word1=word1,
        stall=stall,
        not_yield=not_yield,
        wrtdb=wrtdb,
        readb=readb,
        watdb=watdb,
        reuse=reuse,
    )


SASS_LINE_RE = re.compile(
    r"/\*([0-9a-fA-F]+)\*/\s+([^;]+?)\s*;\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/\s*\n\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/"
)


def parse_and_lint_sass_scoreboards(sass_text: str) -> Dict[str, object]:
    """Parse 128-bit SM103 cuobjdump -sass lines and track live SB0..SB5 producer->consumer pairs."""
    insts: List[Dict[str, object]] = []
    for m in SASS_LINE_RE.finditer(sass_text):
        pc = int(m.group(1), 16)
        asm = " ".join(m.group(2).split())
        w0 = int(m.group(3), 16)
        w1 = int(m.group(4), 16)
        ctrl = decode_sm103_word1(w1)
        insts.append({"pc": pc, "asm": asm, "w0": w0, "w1": w1, "ctrl": ctrl})

    active: Dict[int, Dict[str, object]] = {}
    events: List[Dict[str, object]] = []
    for ins in insts:
        ctrl: SassControlWord = ins["ctrl"]
        for sb in range(6):
            if (ctrl.watdb >> sb) & 1 and sb in active:
                prod = active.pop(sb)
                events.append(
                    {
                        "sb": f"SB{sb}",
                        "producer_pc": prod["pc"],
                        "producer_asm": prod["asm"],
                        "consumer_pc": ins["pc"],
                        "consumer_asm": ins["asm"],
                    }
                )
        if ctrl.wrtdb < 6:
            active[ctrl.wrtdb] = ins
        if ctrl.readb < 6:
            active[ctrl.readb] = ins

    return {
        "total_insts": len(insts),
        "resolved_events": events,
        "unawaited": {f"SB{k}": v["pc"] for k, v in active.items()},
    }
