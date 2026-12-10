# -*- coding: utf-8 -*-
"""Calculation and simulation core for Chapter 15 practice problems (Python + NumPy, no GPU required).

Covers Practice Problems 1-12 of Chapter 15 (Mixture-of-Experts, NVFP4, and Grouped GEMM on B300).
All hardware constants follow NVIDIA B300 (148 SMs, 268.6 GiB HBM3e, 6,720.7 GB/s measured / 8 TB/s vendor).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex15_moe_nvfp4_grouped_gemm import (  # noqa: E402
    E2M1_POS,
    HBM_BW_MEAS_GBS,
    NUM_SMS,
    SM100_SF_ATOM_SHAPE,
    SM100_SF_ATOM_STRIDE,
    SM103_SF_ATOM_SHAPE,
    SM103_SF_ATOM_STRIDE,
    TMEM_COLS,
    active_experts_expected,
    align_up,
    coalesce_flat_mode,
    dsv3_grouped_topk,
    moe_padding_bounds,
    moe_weight_footprint,
    nvfp4_quantize_block16,
    sf_atom_offset_sm100,
    sf_atom_offset_sm103,
    sm103_circular_smem_trace,
    sm103_tmem_ledger,
    sqnr_db,
)


# ------------------------------------------------------------------ Practice 1: NVFP4 Storage & Bandwidth Floor
def p1_storage_and_bw_floor(
    E: int = 64,
    K: int = 8,
    H: int = 4096,
    I: int = 2048,
    T: int = 16,
    bw_gbs: float = HBM_BW_MEAS_GBS,
) -> dict:
    """Weight storage (B, MiB, GiB) and ideal B300 HBM decode floor (us) across 4 formats."""
    e_act = active_experts_expected(T, K, E)
    out: dict[str, dict] = {}
    for fmt in ("bf16", "mxfp8", "mxfp4", "nvfp4"):
        fp = moe_weight_footprint(E, H, I, L=1, fmt=fmt, include_global_fp32_scales=(fmt == "nvfp4"))
        all_us = (fp["bytes"] / (bw_gbs * 1e9)) * 1e6
        act_bytes = fp["bytes"] * (e_act / E)
        act_us = (act_bytes / (bw_gbs * 1e9)) * 1e6
        out[fmt] = {
            "bytes": fp["bytes"],
            "global_scale_bytes": fp["global_scale_bytes"],
            "mib": fp["mib"],
            "gib": fp["gib"],
            "all_experts_floor_us": all_us,
            "active_experts": e_act,
            "active_floor_us": act_us,
        }
    return out


# ------------------------------------------------------------------ Practice 2: Hand Quantization in Dual-Level NVFP4
P2_BLOCK = [0.25, -0.60, 1.10, -0.45, 0.89, -1.30, 0.15, 7.20]


def p2_hand_quantize_nvfp4(block=None, tensor_amax: float = 36.0) -> dict:
    """Compare dividing by rounded UE4M3 scale vs exact FP32 scale on an 8-element half-block."""
    blk = P2_BLOCK if block is None else list(block)
    res_rounded = nvfp4_quantize_block16(blk, tensor_amax, divide_by_rounded=True)
    res_exact = nvfp4_quantize_block16(blk, tensor_amax, divide_by_rounded=False)
    return {
        "s_enc": res_rounded["s_enc"],
        "s_raw": res_rounded["s_raw"],
        "s_ue4m3": res_rounded["s_ue4m3"],
        "s_real": res_rounded["s_real"],
        "s_exact_unrounded": max(abs(x) for x in blk) / 6.0,
        "rounded_e2m1": res_rounded["e2m1_vals"].tolist(),
        "exact_e2m1": res_exact["e2m1_vals"].tolist(),
        "rounded_deq": res_rounded["dequantized"].tolist(),
        "exact_deq": res_exact["dequantized"].tolist(),
        "sqnr_rounded_db": res_rounded["sqnr_db"],
        "sqnr_exact_db": res_exact["sqnr_db"],
    }


# ------------------------------------------------------------------ Practice 3: DeepSeek-V3 Grouped Sigmoid Router (16 Experts)
P3_LOGITS = [
    -1.2, 0.4, 1.5, -0.8,
    -0.3, 0.9, -2.0, 0.1,
    -105.0, -106.0, -108.0, -110.0,
    -107.0, -109.0, -1.5, -2.5,
]
P3_BIAS_NORMAL = [
    0.05, -0.05, 0.00, 0.10,
    0.00, 0.05, 0.00, -0.05,
    0.10, 0.10, 0.00, 0.00,
    0.05, 0.05, 0.00, 0.00,
]
P3_BIAS_UNDERFLOW = [
    0.05, -0.05, -0.40, 0.10,
    0.00, -0.30, 0.00, -0.05,
    0.95, 0.90, 0.00, 0.00,
    0.92, 0.88, 0.00, 0.00,
]


def p3_dsv3_grouped_router_16() -> dict:
    """Trace 16-expert (n_group=4, topk_group=2, topk=4) routing in normal and FP32-underflow regimes."""
    normal = dsv3_grouped_topk(P3_LOGITS, P3_BIAS_NORMAL, n_group=4, topk_group=2, topk=4, eps=1e-20)
    under_guarded = dsv3_grouped_topk(P3_LOGITS, P3_BIAS_UNDERFLOW, n_group=4, topk_group=2, topk=4, eps=1e-20)
    under_unguarded = dsv3_grouped_topk(P3_LOGITS, P3_BIAS_UNDERFLOW, n_group=4, topk_group=2, topk=4, eps=None)
    return {
        "normal_groups": normal["selected_groups"].tolist(),
        "normal_topk": normal["topk_idx"].tolist(),
        "normal_weight_sum": float(normal["weights"].sum()),
        "underflow_groups": under_guarded["selected_groups"].tolist(),
        "underflow_topk": under_guarded["topk_idx"].tolist(),
        "underflow_affinities": under_guarded["s"][under_guarded["topk_idx"]].tolist(),
        "unguarded_all_nan": bool(np.all(np.isnan(under_unguarded["weights"]))),
        "guarded_weights": under_guarded["weights"].tolist(),
    }


# ------------------------------------------------------------------ Practice 4: Three Token Counts & CUDA-Graph Buffer Sizing
P4_COUNTS = [190, 0, 33, 128, 12, 256, 5, 64, 1, 0, 140, 27, 95, 0, 70, 3]


def p4_can_reach_m_alloc(R: int, E: int, tile_m: int) -> bool:
    """M_post_pad == R + E*(tile_m - 1) iff every expert has m_e >= 1 and m_e % tile_m == 1."""
    return R >= E and (R - E) % tile_m == 0


def p4_three_token_counts(counts=None, T: int = 256, K: int = 4, E: int = 16, tile_m: int = 128) -> dict:
    """Compute R, M_post_pad, M_alloc, achievable min/max M_post_pad, and equality condition."""
    cnts = P4_COUNTS if counts is None else list(counts)
    stats = moe_padding_bounds(cnts, T=T, K=K, tile_m=tile_m)
    R = stats["R"]
    m_alloc = stats["m_alloc"]
    min_post_pad = align_up(R, tile_m)
    max_post_pad = (m_alloc // tile_m) * tile_m
    witness_min = [tile_m] * (R // tile_m) + ([R % tile_m] if R % tile_m else [])
    witness_min += [0] * (E - len(witness_min))
    # Witness for max_post_pad = 2,944 respecting 0 <= m_e <= T = 256
    witness_max = [129] * 7 + [113] + [1] * 8
    return {
        **stats,
        "min_post_pad": min_post_pad,
        "max_post_pad": max_post_pad,
        "witness_min": witness_min,
        "witness_max": witness_max,
        "can_reach_m_alloc": p4_can_reach_m_alloc(R, E, tile_m),
    }


# ------------------------------------------------------------------ Practice 5: 512-Byte Scale-Factor Atom & Coalesce Proof
def p5_sf_atom_coalesce_and_offset(m: int = 77, k_sf: int = 9, num_k_sf: int = 16) -> dict:
    """Compute SWIZZLE_32_4_4 byte offset of (m, k_sf) and verify SM103 -> SM100 coalesce identity."""
    m_tile, m_in = m // 128, m % 128
    k_tile, k_in = k_sf // 4, k_sf % 4
    k_atoms = align_up(num_k_sf, 4) // 4
    in_atom = (m_in % 32) * 16 + (m_in // 32) * 4 + k_in
    byte_offset = (m_tile * k_atoms + k_tile) * 512 + in_atom

    coal_shape, coal_stride = coalesce_flat_mode(SM103_SF_ATOM_SHAPE[0], SM103_SF_ATOM_STRIDE[0])
    mismatches = sum(
        1
        for r in range(128)
        for c in range(64)
        if sf_atom_offset_sm100(r, c) != sf_atom_offset_sm103(r, c)
    )
    return {
        "m_tile": m_tile,
        "k_tile": k_tile,
        "in_atom_offset": in_atom,
        "byte_offset": byte_offset,
        "coalesced_m_mode": (coal_shape, coal_stride),
        "matches_sm100_m_mode": (coal_shape, coal_stride) == (SM100_SF_ATOM_SHAPE[0], SM100_SF_ATOM_STRIDE[0]),
        "exhaustive_mismatches": mismatches,
    }


# ------------------------------------------------------------------ Practice 6: Router Weight Placement Bug Hunt
def _swiglu(gate: np.ndarray, up: np.ndarray, beta: float = 1.0) -> np.ndarray:
    return (gate / (1.0 + np.exp(-beta * gate))) * up


def p6_router_weight_placement_bug(alpha: float = 0.4, beta: float = 1.0) -> dict:
    """Quantify SwiGLU(alpha*x) != alpha*SwiGLU(x) algebraically and on a 2-expert toy MoE."""
    xg = np.array([-1.5, -0.5, 0.8, 2.0], dtype=np.float64)
    xu = np.array([1.2, -0.7, 0.5, 1.1], dtype=np.float64)
    correct = alpha * _swiglu(xg, xu, beta=beta)
    buggy = _swiglu(alpha * xg, alpha * xu, beta=beta)
    measured_ratio = buggy / correct
    closed_form_ratio = (alpha**2 * (1.0 / (1.0 + np.exp(-beta * alpha * xg)))) / (
        alpha * (1.0 / (1.0 + np.exp(-beta * xg)))
    )

    # 2-expert toy MoE check: y_correct = sum_k w_k * W2_k(SwiGLU(x @ W1_k))
    rng = np.random.default_rng(15)
    x = rng.standard_normal(4)
    weights = [0.35, 0.65]
    y_correct = np.zeros(4, dtype=np.float64)
    y_buggy = np.zeros(4, dtype=np.float64)
    for w in weights:
        wg = rng.standard_normal((4, 3))
        wu = rng.standard_normal((4, 3))
        w2 = rng.standard_normal((3, 4))
        y_correct += w * (_swiglu(x @ wg, x @ wu, beta=beta) @ w2)
        x_pre = w * x
        y_buggy += _swiglu(x_pre @ wg, x_pre @ wu, beta=beta) @ w2
    return {
        "measured_ratio": measured_ratio,
        "closed_form_ratio": closed_form_ratio,
        "ratio_matches_closed_form": bool(np.allclose(measured_ratio, closed_form_ratio, atol=1e-12)),
        "max_moe_abs_err": float(np.max(np.abs(y_correct - y_buggy))),
    }


# ------------------------------------------------------------------ Practice 7: TMEM Column Budget & Overlapping Accumulators
def p7_tmem_column_budget(
    mma_m: int = 256,
    mma_n: int = 256,
    cta_group: int = 2,
    k_sf: int = 192,
    sf_vec_size: int = 16,
    epi_tile_n: int = 32,
) -> dict:
    """Budget 512 TMEM cols/SM for 1 vs 2 accumulator stages and derive early subtile release."""
    one = sm103_tmem_ledger(mma_m, mma_n, cta_group, k_sf, sf_vec_size, acc_stages=1)
    two = sm103_tmem_ledger(mma_m, mma_n, cta_group, k_sf, sf_vec_size, acc_stages=2)
    overflow = two["overflow_cols"]  # 548 - 512 = 36
    early_subtiles = math.ceil(overflow / epi_tile_n)  # ceil(36 / 32) = 2
    freed_cols = early_subtiles * epi_tile_n  # 64
    peak_overlapped_cols = two["total_cols"] - freed_cols  # 548 - 64 = 484 <= 512
    return {
        "stage1": one,
        "stage2": two,
        "overflow_cols": overflow,
        "early_subtiles": early_subtiles,
        "freed_cols": freed_cols,
        "peak_overlapped_cols": peak_overlapped_cols,
        "overlapped_fits": peak_overlapped_cols <= TMEM_COLS,
    }


# ------------------------------------------------------------------ Practice 8: SM103 K=96 Circular SMEM Descriptor Trace
def p8_sm103_circular_smem_bug_diagnosis() -> dict:
    """Trace 8 MMAs across TileK=768 and simulate output corruption if lbo_mode=0 on MMA2 & MMA5."""
    trace = sm103_circular_smem_trace(tile_k=768, inst_k=96, buf_bytes=128)
    rng = np.random.default_rng(103)
    # 768 FP4-like values split across 3 non-adjacent 256-element (128 B) SMEM buffers + canary guard tails
    a_true = rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], size=768)
    b_true = rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], size=768)
    canary_a = np.full(128, 6.0)
    canary_b = np.full(128, 6.0)
    smem_a = [np.concatenate([a_true[i * 256 : (i + 1) * 256], canary_a]) for i in range(3)]
    smem_b = [np.concatenate([b_true[i * 256 : (i + 1) * 256], canary_b]) for i in range(3)]

    acc_lbo1 = 0.0
    acc_lbo0 = 0.0
    corrupted_k_elems = 0
    for row in trace:
        cb = row["cur_buf"]
        e0 = row["cur_start"] * 2
        e1 = row["cur_end"] * 2
        if not row["straddle"]:
            a_seg1 = smem_a[cb][e0:e1]
            b_seg1 = smem_b[cb][e0:e1]
            acc_lbo1 += float(np.dot(a_seg1, b_seg1))
            acc_lbo0 += float(np.dot(a_seg1, b_seg1))
        else:
            nb = row["next_buf"]
            ne = row["next_end"] * 2
            a_wrap = np.concatenate([smem_a[cb][e0:256], smem_a[nb][0:ne]])
            b_wrap = np.concatenate([smem_b[cb][e0:256], smem_b[nb][0:ne]])
            acc_lbo1 += float(np.dot(a_wrap, b_wrap))
            # Buggy lbo_mode=0 reads linearly past end of cur_buf into adjacent canary SMEM
            a_overrun = smem_a[cb][e0 : e0 + 96]
            b_overrun = smem_b[cb][e0 : e0 + 96]
            acc_lbo0 += float(np.dot(a_overrun, b_overrun))
            corrupted_k_elems += ne

    ref_dot = float(np.dot(a_true, b_true))
    return {
        "trace": trace,
        "straddle_indices": [r["mma_idx"] for r in trace if r["straddle"]],
        "ref_dot": ref_dot,
        "lbo1_dot": acc_lbo1,
        "lbo0_dot": acc_lbo0,
        "corrupted_k_elems": corrupted_k_elems,
        "corrupted_fraction": corrupted_k_elems / 768.0,
    }


# ------------------------------------------------------------------ Practice 9: Swap-AB Decode Efficiency & Crossover
def p9_swap_ab_decode_crossover(
    m_values: tuple[int, ...] = (1, 2, 4, 8, 32, 128),
    N: int = 3072,
    K: int = 4096,
) -> dict:
    """Compare token-on-A (128x128) vs Swap-AB weight-on-A (128x16) FLOPs and SMEM traffic."""
    bpe = 0.5625  # NVFP4 data + UE4M3 scale
    tiles_n_reg = align_up(N, 128) // 128
    tiles_m_swap = align_up(N, 128) // 128

    def metrics_for(m_e: int) -> dict:
        useful_flops = 2 * m_e * N * K
        pad_reg = align_up(m_e, 128)
        pad_swap = align_up(m_e, 16)
        flops_reg = 2 * pad_reg * N * K
        flops_swap = 2 * pad_swap * N * K
        ctas_reg = (pad_reg // 128) * tiles_n_reg
        ctas_swap = tiles_m_swap * (pad_swap // 16)
        smem_reg = ctas_reg * (128 + 128) * K * bpe
        smem_swap = ctas_swap * (128 + 16) * K * bpe
        return {
            "m_e": m_e,
            "pad_reg": pad_reg,
            "pad_swap": pad_swap,
            "amp_reg": pad_reg / m_e,
            "amp_swap": pad_swap / m_e,
            "waste_frac_reg": 1.0 - (useful_flops / flops_reg),
            "waste_frac_swap": 1.0 - (useful_flops / flops_swap),
            "smem_bytes_reg": smem_reg,
            "smem_bytes_swap": smem_swap,
        }

    table = {m: metrics_for(m) for m in m_values}
    smem_crossover_m = next(m for m in range(1, 257) if metrics_for(m)["smem_bytes_swap"] > metrics_for(m)["smem_bytes_reg"])
    flop_equal_m = next(m for m in range(1, 257) if align_up(m, 16) == align_up(m, 128))
    return {
        "table": table,
        "smem_crossover_m": smem_crossover_m,
        "flop_equal_m": flop_equal_m,
    }


# ------------------------------------------------------------------ Practice 10: Debugging 32-Bit Overflow & Unaligned Scales
def p10_audit_int32_and_sf_align(
    T: int = 16_384,
    K: int = 8,
    I: int = 16_384,
    m0: int = 37,
    K_dim: int = 4096,
) -> dict:
    """Audit signed int32 row-stride overflow and unaligned per-expert SFA base offset."""
    R = T * K
    row_stride = 2 * I  # 32,768 elements per FC1 output row
    int32_max = (1 << 31) - 1
    first_overflow_row = (int32_max // row_stride) + 1  # 65,536
    with np.errstate(over="ignore"):
        wrapped_i32 = int(np.int32(first_overflow_row) * np.int32(row_stride))
    exact_i64 = int(np.int64(first_overflow_row) * np.int64(row_stride))
    corrupted_rows = max(0, R - first_overflow_row)

    k_sf = K_dim // 16  # 256 scale bytes per row
    buggy_sfa_offset = m0 * k_sf
    fixed_sfa_offset = align_up(m0, 128) * k_sf
    padded_zero_rows = align_up(m0, 128) - m0
    return {
        "R": R,
        "row_stride": row_stride,
        "first_overflow_row": first_overflow_row,
        "wrapped_int32_offset": wrapped_i32,
        "exact_int64_offset": exact_i64,
        "corrupted_logical_rows": corrupted_rows,
        "buggy_sfa_expert1_byte_offset": buggy_sfa_offset,
        "fixed_sfa_expert1_byte_offset": fixed_sfa_offset,
        "sfa_atom_aligned_buggy": (buggy_sfa_offset % 512 == 0) and (m0 % 128 == 0),
        "sfa_atom_aligned_fixed": (fixed_sfa_offset % 512 == 0) and (align_up(m0, 128) % 128 == 0),
        "padded_zero_rows": padded_zero_rows,
    }


# ------------------------------------------------------------------ Practice 11: Fused SwiGLU + Dynamic NVFP4 + 128x4 Swizzle
def _quantize_e2m1_vec(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized round-to-nearest-even E2M1 quantizer returning (uint8 4-bit codes, float64 values)."""
    neg = x < 0.0
    a = np.minimum(np.abs(x), 6.0)
    mag = np.zeros(a.shape, dtype=np.uint8)
    mag = np.where(a > 0.25, 1, mag)
    mag = np.where(a >= 0.75, 2, mag)
    mag = np.where(a > 1.25, 3, mag)
    mag = np.where(a >= 1.75, 4, mag)
    mag = np.where(a > 2.50, 5, mag)
    mag = np.where(a >= 3.50, 6, mag)
    mag = np.where(a > 5.00, 7, mag).astype(np.uint8)
    grid = np.asarray(E2M1_POS, dtype=np.float64)[mag]
    nonzero_neg = neg & (mag > 0)
    codes = np.where(nonzero_neg, mag | np.uint8(0x8), mag).astype(np.uint8)
    vals = np.where(nonzero_neg, -grid, grid)
    return codes, vals


def p11_fused_swiglu_nvfp4_quant(fc1_out: np.ndarray, valid_mask: np.ndarray) -> dict:
    """Fused SwiGLU + dual-level NVFP4 quantizer + SWIZZLE_32_4_4 scale packer with zeroed padding."""
    x = np.asarray(fc1_out, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    M_pad, two_I = x.shape
    if M_pad % 128 != 0 or two_I % 128 != 0:
        raise ValueError("M_pad must be a multiple of 128 and 2*I must be a multiple of 128 (I multiple of 64)")
    I = two_I // 2
    up, gate = x[:, :I], x[:, I:]
    act = np.where(mask[:, None], _swiglu(gate, up), 0.0)

    amax = float(np.max(np.abs(act)))
    s_enc = (2688.0 / amax) if amax > 0.0 else 0.0

    blocks = act.reshape(M_pad, I // 16, 16)
    blk_amax = np.max(np.abs(blocks), axis=-1)
    s_raw = (blk_amax / 6.0) * s_enc
    pos = s_raw > 0.0
    e = np.floor(np.log2(np.where(pos, s_raw, 1.0)))
    step = np.where(e < -6.0, 2.0 ** (-9), 2.0 ** (e - 3.0))
    s_ue4m3 = np.where(pos, np.minimum(np.rint(s_raw / step) * step, 448.0), 0.0)
    s_real = (s_ue4m3 / s_enc) if s_enc > 0.0 else np.zeros_like(s_ue4m3)

    scaled = np.divide(blocks, s_real[..., None], out=np.zeros_like(blocks), where=s_real[..., None] > 0.0)
    codes4, grid_vals = _quantize_e2m1_vec(scaled)
    codes_flat = codes4.reshape(M_pad, I)
    packed_e2m1x2 = (codes_flat[:, 0::2] | (codes_flat[:, 1::2] << np.uint8(4))).astype(np.uint8)

    # Pack [M_pad, K_sf] into 1-D SWIZZLE_32_4_4 order (Step<_2, _1>)
    k_sf = I // 16
    swizzled_scales = (
        s_ue4m3.reshape(M_pad // 128, 4, 32, k_sf // 4, 4)
        .transpose(0, 3, 2, 1, 4)
        .ravel()
    )

    deq = (grid_vals * s_real[..., None]).reshape(M_pad, I)
    valid_sqnr = sqnr_db(act[mask], deq[mask])
    padded_scales_all_zero = bool(np.all(s_ue4m3[~mask] == 0.0)) and bool(np.all(packed_e2m1x2[~mask] == 0))
    return {
        "s_enc": s_enc,
        "global_scale": (1.0 / s_enc) if s_enc > 0.0 else 0.0,
        "packed_e2m1x2": packed_e2m1x2,
        "scales_2d": s_ue4m3,
        "swizzled_scales": swizzled_scales,
        "dequantized": deq,
        "ref_swiglu": act,
        "valid_sqnr_db": valid_sqnr,
        "padded_zero_clean": padded_scales_all_zero,
    }


# ------------------------------------------------------------------ Practice 12: Dual-Stream Overlap & CUDA-Graph Bucketing
P12_CANDIDATE_T = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
# Monotone calibration model (us) anchored to Experiment 5's B300 CUDAGraph crossover T* = 128
# (exp5_e2e_overlap.log: dual-stream wins for T <= 128 on 148 SMs and loses at T >= 256 due to SM contention).
P12_B300_TIMINGS_US = {
    1:    {"routed": 48.0,  "shared": 18.0, "dual": 51.0},
    2:    {"routed": 54.0,  "shared": 18.2, "dual": 56.8},
    4:    {"routed": 68.0,  "shared": 18.5, "dual": 71.0},
    8:    {"routed": 92.0,  "shared": 19.0, "dual": 95.5},
    16:   {"routed": 118.0, "shared": 20.0, "dual": 122.5},
    32:   {"routed": 136.0, "shared": 21.5, "dual": 142.0},
    64:   {"routed": 152.0, "shared": 24.0, "dual": 161.0},
    128:  {"routed": 175.0, "shared": 29.0, "dual": 193.0},
    256:  {"routed": 218.0, "shared": 38.0, "dual": 261.0},
    512:  {"routed": 295.0, "shared": 55.0, "dual": 358.0},
    1024: {"routed": 450.0, "shared": 89.0, "dual": 551.0},
    2048: {"routed": 770.0, "shared": 156.0, "dual": 944.0},
    4096: {"routed": 1410.0, "shared": 290.0, "dual": 1726.0},
}


def p12_graph_workspace_bytes(bucket_t: int, E: int = 64, K: int = 8, H: int = 4096, I: int = 1536, tile_m: int = 128) -> int:
    """Per-graph static MoE activation workspace (permuted BF16/NVFP4 + FC1 [M_alloc, 2I] + FC2 [M_alloc, H])."""
    m_alloc = bucket_t * K + E * (tile_m - 1)
    fc1_in = int(round(m_alloc * H * 0.5625))
    fc1_out = m_alloc * (2 * I) * 2
    fc2_in = int(round(m_alloc * I * 0.5625))
    fc2_out = m_alloc * H * 2
    return fc1_in + fc1_out + fc2_in + fc2_out


def p12_cudagraph_stream_overlap_design(
    max_graphs: int = 8,
    workspace_limit_gib: float = 2.0,
) -> dict:
    """Choose SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD and <= max_graphs CUDA-Graph buckets within memory budget."""
    seq_us = {t: v["routed"] + v["shared"] for t, v in P12_B300_TIMINGS_US.items()}
    dual_us = {t: v["dual"] for t, v in P12_B300_TIMINGS_US.items()}
    best_mode_us = {t: min(seq_us[t], dual_us[t]) for t in P12_CANDIDATE_T}

    # Largest T where dual-stream strictly beats sequential
    overlap_wins = [t for t in P12_CANDIDATE_T if dual_us[t] < seq_us[t]]
    stream_threshold = max(overlap_wins)  # 128

    # Dynamic programming to pick <= max_graphs buckets (ending at 4096) minimizing mean relative padding latency
    n = len(P12_CANDIDATE_T)
    ws_bytes = [p12_graph_workspace_bytes(t) for t in P12_CANDIDATE_T]
    limit_bytes = int(workspace_limit_gib * (1024**3))

    # Segment cost if queries in (prev_idx, b_idx] pad up to bucket b_idx
    def seg_cost(prev_idx: int, b_idx: int) -> float:
        bt = P12_CANDIDATE_T[b_idx]
        return sum(best_mode_us[bt] / best_mode_us[P12_CANDIDATE_T[j]] for j in range(prev_idx + 1, b_idx + 1))

    dp: dict[tuple[int, int], tuple[float, int, tuple[int, ...]]] = {(-1, 0): (0.0, 0, ())}
    for g in range(1, max_graphs + 1):
        for b_idx in range(n):
            for prev_idx in range(-1, b_idx):
                if (prev_idx, g - 1) not in dp:
                    continue
                prev_cost, prev_ws, prev_path = dp[(prev_idx, g - 1)]
                new_ws = prev_ws + ws_bytes[b_idx]
                if new_ws > limit_bytes:
                    continue
                new_cost = prev_cost + seg_cost(prev_idx, b_idx)
                key = (b_idx, g)
                if key not in dp or new_cost < dp[key][0]:
                    dp[key] = (new_cost, new_ws, prev_path + (P12_CANDIDATE_T[b_idx],))

    best_solution = min(
        (dp[(n - 1, g)] for g in range(1, max_graphs + 1) if (n - 1, g) in dp),
        key=lambda item: item[0],
    )
    _, total_ws, buckets = best_solution
    p99_us = best_mode_us[next(b for b in buckets if b >= 2048)]  # 99th-percentile query T <= 2048
    return {
        "num_sms": NUM_SMS,
        "shared_experts_stream_token_threshold": stream_threshold,
        "seq_us_at_threshold": seq_us[stream_threshold],
        "dual_us_at_threshold": dual_us[stream_threshold],
        "seq_us_above_threshold": seq_us[256],
        "dual_us_above_threshold": dual_us[256],
        "buckets": list(buckets),
        "num_graphs": len(buckets),
        "total_workspace_gib": total_ws / (1024.0**3),
        "fits_budget": total_ws <= limit_bytes,
        "p99_bucket_latency_us": p99_us,
    }
