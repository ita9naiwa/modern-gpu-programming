# -*- coding: utf-8 -*-
"""Analytical verification core for the Chapter 9 (`ch08` semantic ID) practice problems (plain Python and NumPy).

Matches the inline drills and end-of-chapter practice problems in Chapter 9 (`chapters/ch09.tex`) and `exercises/problems/ex08_nvfp4_tmem.md`; live B300 GPU counterparts run in `labs/ch08_tmem_lifecycle_cute_b300.py`, `labs/ch08_cluster_mcast_cute_b300.py`, and `labs/ch08_quant_gemm_b300.py`.
"""
from __future__ import annotations

import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex08_nvfp4_tmem import (  # noqa: E402
    TMEM_COLS, mxfp4_quantize_block, quantize_nvfp4_tensor, tmem_alloc_columns,
)

SMEM_BLOCK_LIMIT = 232448          # Dynamic shared memory limit per CTA with opt-in on B300: 227 KiB (232,448 B), Chapter 8 section 6.3.


def sf_cols(n_tile: int, bk: int = 256) -> int:
    """TMEM columns for the NVFP4 scale factors (Chapter 9, section 3.2): SFA = bk / 16, and SFB = bk / 16 for each 128 of N (rounded up)."""
    return (bk // 16) * (1 + (n_tile + 127) // 128)


# ------------------------------------------------------------------ Practice 1: TMEM budget (accumulators and scale factors)
def tmem_plan(n_tile: int, acc_stages: int, sf_cols: int = 0) -> dict:
    """TMEM needed for acc_stages FP32 accumulators of size 128 x n_tile, plus sf_cols columns of scale factors.

    need = n_tile * acc_stages + sf_cols.
    alloc = the smallest power of 2 that is at least need (at least 32, at most 512). If need is too large, fits is False.
    ctas_per_sm = 512 // alloc. This is the number of CTAs that fit on one SM, counting TMEM only.
    """
    need = n_tile * acc_stages + sf_cols
    if need > TMEM_COLS:
        return {"need": need, "alloc": None, "fits": False, "wasted": None, "ctas_per_sm": 0}
    alloc = tmem_alloc_columns(need)
    return {"need": need, "alloc": alloc, "fits": True, "wasted": alloc - need, "ctas_per_sm": TMEM_COLS // alloc}


def relative_ai(n_tile: int, m_tile: int = 128) -> float:
    """Value proportional to FLOP per byte loaded into shared memory for one CTA tile. The element bytes and BK cancel out.

    The value is 2 * m * n / (m + n).
    """
    return 2 * m_tile * n_tile / (m_tile + n_tile)


def best_n_tile(acc_stages: int, alloc_target: int, bk: int = 256, step: int = 8) -> int:
    """Largest N tile that fits in alloc_target columns, with the scale columns of sf_cols(N, bk). N is a multiple of step and at most 256."""
    best = 0
    for n in range(step, 257, step):
        if n * acc_stages + sf_cols(n, bk) <= alloc_target:
            best = n
    return best


# ------------------------------------------------------------------ Practice 2: epilogue warps and TMEM lane quadrants
def tmem_quadrant(warp_id: int) -> int:
    """Quadrant of TMEM lanes that a warp can access: the warp index inside the CTA, modulo 4."""
    return warp_id % 4


def tmem_lane_range(warp_id: int) -> tuple:
    """First and last lane that the warp can access. Each quadrant has 32 lanes."""
    q = tmem_quadrant(warp_id)
    return 32 * q, 32 * q + 31


def tmem_addr(base: int, lane: int, col: int) -> int:
    """TMEM address = base + (lane << 16) + column. The upper 16 bits hold the lane and the lower 16 bits hold the column."""
    return base + (lane << 16) + col


def epilogue_rows_buggy(warp_ids, base_warp: int = 4) -> list:
    """Buggy code: it sets the lane region with w = warp_id - base_warp.

    For each warp, the function returns the first lane it tries to read and whether that lane is legal for the warp.
    """
    out = []
    for wid in warp_ids:
        w = wid - base_warp
        first = 32 * w
        lo, hi = tmem_lane_range(wid)
        out.append({"warp": wid, "w": w, "first_lane": first, "legal": lo <= first <= hi and first >= 0})
    return out


def epilogue_rows_fixed(warp_ids) -> list:
    """Fixed code: w = warp_id % 4, and the first lane is 32 * w.

    The first lanes of these warps must cover {0, 32, 64, 96}, so that all 128 rows are read.
    """
    return [{"warp": wid, "w": wid % 4, "first_lane": 32 * (wid % 4), "legal": True} for wid in warp_ids]


def tcgen05_ld_iterations(n_cols: int, reps: int) -> dict:
    """Load n_cols columns of TMEM for one warp with tcgen05.ld.32x32b.xREPS.

    Returns the number of iterations, the registers per thread (equal to reps), and the bytes read by the warp.
    Bytes per warp = 32 lanes x n_cols columns x 4 bytes per FP32 value.
    """
    return {"iters": n_cols // reps, "regs_per_thread": reps, "bytes_per_warp": 32 * n_cols * 4}


# ------------------------------------------------------------------ Practice 3: ACCUMULATE flag
def accumulate_flags(k_tiles: int, mmas_per_tile: int, mode: str) -> list:
    """enable-input-d flags in MMA issue order: the K tile is the outer loop, and the MMAs inside a tile are the inner loop."""
    flags = []
    for t in range(k_tiles):
        for k in range(mmas_per_tile):
            if mode == "correct":
                flags.append(not (t == 0 and k == 0))
            elif mode == "per_tile":            # Bug: only looks at k inside the tile
                flags.append(k != 0)
            elif mode == "always_true":
                flags.append(True)
            elif mode == "always_false":
                flags.append(False)
            else:
                raise ValueError(mode)
    return flags


def emulate_mma_loop(A: np.ndarray, B: np.ndarray, bk: int, k_inst: int, mode: str, d_init: np.ndarray | None = None) -> np.ndarray:
    """Imitate the MMA sequence along K. D (the TMEM accumulator) starts from d_init, the value left by the previous tile.

    If the flag is true, D += A_k * B_k. If the flag is false, D = A_k * B_k (overwrite).
    """
    M, K = A.shape
    N = B.shape[1]
    D = np.zeros((M, N)) if d_init is None else d_init.copy()
    tiles = K // bk
    per = bk // k_inst
    flags = accumulate_flags(tiles, per, mode)
    i = 0
    for t in range(tiles):
        for k in range(per):
            k0 = t * bk + k * k_inst
            step = A[:, k0:k0 + k_inst] @ B[k0:k0 + k_inst, :]
            D = D + step if flags[i] else step
            i += 1
    return D


def mma_issues_per_tile(bk: int, k_inst: int) -> int:
    """Number of MMA instructions in one K tile: bk divided by the K size of one instruction."""
    return bk // k_inst


# ------------------------------------------------------------------ Practice 4: multicast mask
def multicast_masks(cluster: tuple, rank: int, atom: tuple = (2, 1)) -> dict:
    """Rule from Chapter 9, section 6.3. cluster = (X, Y), rank = x + X * y, and the 2-CTA atom = (2, 1).

    A mask: every CTA with the same x.
    B mask: every CTA with the same y and the same parity of x. The two CTAs of a pair each load half of B.
    MMA mask: every CTA with the same x / atom_x, or the same y / atom_y.
    consumer arrival = X / atom_x + Y / atom_y - 1, for one consumer warpgroup.
    """
    X, Y = cluster
    ax, ay = atom
    x, y = rank % X, rank // X
    a = b = c = 0
    for yy in range(Y):
        for xx in range(X):
            r = xx + X * yy
            if xx == x:
                a |= 1 << r
            if yy == y and xx % 2 == x % 2:
                b |= 1 << r
            if xx // ax == x // ax or yy // ay == y // ay:
                c |= 1 << r
    return {"a": a, "b": b, "mma": c, "arrival": X // ax + Y // ay - 1}


# ------------------------------------------------------------------ Practice 5: post-mortem of block-scaled quantization
def postmortem_tensor() -> np.ndarray:
    """64 values in 4 blocks of 16. The blocks hold: a range of large values, one outlier, a very small range, and a normal range."""
    base = np.array([(i - 7.5) * 0.1 for i in range(16)])        # -0.75 to 0.75
    b0 = base.copy()
    b1 = base.copy()
    b1[3] = 12.0                                                  # one outlier
    b2 = base * 0.01                                              # a very small range
    b3 = base * 0.5
    return np.concatenate([b0, b1, b2, b3])


def quantize_mxfp4_tensor(x: np.ndarray, block: int = 32) -> np.ndarray:
    """Quantize x to MXFP4 one block at a time. Return the dequantized values."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    for i in range(0, x.size, block):
        out[i:i + block] = mxfp4_quantize_block(x[i:i + block])[1]
    return out


def quant_report(x: np.ndarray, xq: np.ndarray, block: int) -> dict:
    """For each block of `block` values: the number of values flushed to zero (nonzero in x, but 0 after quantization),
    and the mean squared error (MSE). It also gives the overall MSE and the SQNR in dB.

    SQNR = 10 * log10(mean of x^2 / mean squared error).
    """
    zero_flush, mse = [], []
    for i in range(0, x.size, block):
        a, b = x[i:i + block], xq[i:i + block]
        zero_flush.append(int(np.sum((a != 0) & (b == 0))))
        mse.append(float(np.mean((a - b) ** 2)))
    err = float(np.mean((x - xq) ** 2))
    sqnr = 10 * math.log10(float(np.mean(x ** 2)) / err) if err > 0 else float("inf")
    return {"zero_flush": zero_flush, "mse": mse, "mse_total": err, "sqnr_db": sqnr}


def postmortem() -> dict:
    """Quantization report for the test tensor: MXFP4 and NVFP4, each with two block sizes (32 and 16)."""
    x = postmortem_tensor()
    return {"mxfp4": quant_report(x, quantize_mxfp4_tensor(x, 32), 32),
            "nvfp4": quant_report(x, quantize_nvfp4_tensor(x, 16), 16),
            "mxfp4_by16": quant_report(x, quantize_mxfp4_tensor(x, 32), 16),
            "nvfp4_by32": quant_report(x, quantize_nvfp4_tensor(x, 16), 32)}


# ------------------------------------------------------------------ Practice 6: SM100 and SM103 build matrix
def target_runs_on(target: str, cc: tuple) -> bool:
    """Whether a cubin built for target runs on a GPU with compute capability cc.

    sm_XXXa: only the exact same cc.
    sm_XXXf: the same major version, and cc at least the target (the family).
    no suffix: the same major version, and a minor version at least the target's minor version.
    """
    m = re.fullmatch(r"sm_(\d+)([af]?)", target)
    t = int(m.group(1))
    tmaj, tmin = divmod(t, 10)
    suf = m.group(2)
    if suf == "a":
        return cc == (tmaj, tmin)
    return cc[0] == tmaj and cc[1] >= tmin


# Feature -> the targets that can compile this feature. A model that reduces the chapter table to four targets.
FEATURE_TARGETS = {
    "basic_mma": ("sm_100a", "sm_100f", "sm_103a", "sm_103f"),
    "int8_mma": ("sm_100a",),
    "mxf4_k96": ("sm_103a",),
    "ld_red": ("sm_103a", "sm_103f"),
}
GPU_CC = {"B200": (10, 0), "B300": (10, 3)}


def plan_images(features: list, gpus=("B200", "B300"), order=("sm_100a", "sm_100f", "sm_103f", "sm_103a")) -> dict:
    """For each (feature, GPU) pair, the first target that runs on that GPU and supports the feature. None if there is no such target."""
    plan = {}
    for f in features:
        for g in gpus:
            pick = None
            for t in order:
                if t in FEATURE_TARGETS[f] and target_runs_on(t, GPU_CC[g]):
                    pick = t
                    break
            plan[(f, g)] = pick
    return plan


def images_needed(plan: dict) -> dict:
    """For each feature, the set of different images (targets) that it needs."""
    need: dict = {}
    for (f, g), t in plan.items():
        if t:
            need.setdefault(f, set()).add(t)
    return need


# ------------------------------------------------------------------ Practice 7: 2-CTA and shared-memory stages
def cta_stage_bytes(n_tile: int, bk: int, elem_bytes: int, cta_group: int, m_tile: int = 128) -> int:
    """Shared memory of one pipeline stage in one CTA: A (m_tile x bk) plus B ((n_tile / cta_group) x bk).

    In 2-CTA mode each CTA loads half of B.
    """
    return (m_tile + n_tile // cta_group) * bk * elem_bytes


def flops_per_smem_byte(n_tile: int, bk: int, elem_bytes: int, cta_group: int, m_tile: int = 128) -> float:
    """FLOP per CTA divided by shared-memory bytes loaded per CTA: 2 * m_tile * n_tile * bk / stage bytes.

    This is the formula from Chapter 9, section 6.1.
    """
    return 2 * m_tile * n_tile * bk / cta_stage_bytes(n_tile, bk, elem_bytes, cta_group, m_tile)


def stages_that_fit(stage_bytes: int, epi_bytes: int, limit: int = SMEM_BLOCK_LIMIT) -> int:
    """Number of whole stages that fit after the epilogue takes its bytes (rounded down)."""
    return (limit - epi_bytes) // stage_bytes


def leader_expect_tx(stage_bytes_per_cta: int, cta_group: int) -> int:
    """Bytes that the leader (CTA 0) declares with expect_tx for one stage in cta_group::2: the sum of the shares of both CTAs."""
    return stage_bytes_per_cta * cta_group
