# -*- coding: utf-8 -*-
"""ex15: Mixture-of-Experts (MoE), Dual-Level NVFP4, and SM103 Grouped GEMM on B300 (Python + NumPy).

Problem file: `exercises/problems/ex15_moe_nvfp4_grouped_gemm.md`.
All hardware constants follow NVIDIA Blackwell Ultra B300 (EN-CONVENTIONS C9).
"""
from __future__ import annotations

import math

import numpy as np

# NVIDIA B300 hardware constants
NUM_SMS = 148
BOOST_CLOCK_GHZ = 2.032
HBM_CAPACITY_GIB = 268.6
HBM_BW_VENDOR_GBS = 8000.0
HBM_BW_MEAS_GBS = 6720.7
L2_MIB = 126
SMEM_BYTES_PER_SM = 233_472
SMEM_MAX_PER_CTA = 232_448
TMEM_LANES = 128
TMEM_COLS = 512
TMEM_CELL_BYTES = 4
BF16_VENDOR_TFLOPS = 2250.0
BF16_MEAS_TFLOPS = 1770.6
NVFP4_VENDOR_TFLOPS = 13500.0
NVFP4_K5B_MEAS_TFLOPS = 4190.2

E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FORMAT_BITS_PER_ELEM = {
    "bf16": 16.0,
    "fp8": 8.0,
    "mxfp8": 8.25,   # 8-bit E4M3 + 8-bit UE8M0 per 32 elements
    "mxfp4": 4.25,   # 4-bit E2M1 + 8-bit UE8M0 per 32 elements
    "nvfp4": 4.50,   # 4-bit E2M1 + 8-bit UE4M3 per 16 elements
}

SM100_SF_ATOM_SHAPE = ((32, 4), (16, 4))
SM100_SF_ATOM_STRIDE = ((16, 4), (0, 1))
SM103_SF_ATOM_SHAPE = ((8, 4, 4), (16, 4))
SM103_SF_ATOM_STRIDE = ((16, 128, 4), (0, 1))


def align_up(x: int, alignment: int) -> int:
    """Round non-negative integer x up to a multiple of alignment (align_up(0, a) == 0)."""
    if x < 0 or alignment <= 0:
        raise ValueError(f"Invalid align_up({x}, {alignment})")
    return ((x + alignment - 1) // alignment) * alignment


# ---------------------------------------------------------------------------------------
# Problem 1: MoE weight capacity on a single B300 GPU
# ---------------------------------------------------------------------------------------
def moe_weight_footprint(
    E: int,
    H: int,
    I: int,
    L: int = 1,
    fmt: str = "nvfp4",
    include_global_fp32_scales: bool = False,
) -> dict:
    """Compute parameter counts and HBM footprint (B, MiB, GiB) of an L-layer SwiGLU MoE stack."""
    key = fmt.lower()
    if key not in FORMAT_BITS_PER_ELEM:
        raise ValueError(f"Unsupported format: {fmt}")
    bits = FORMAT_BITS_PER_ELEM[key]
    bpe = bits / 8.0
    params_per_expert = 3 * H * I
    params_per_layer = E * params_per_expert
    total_params = L * params_per_layer
    extra_bytes = (L * E * 2 * 4) if (key == "nvfp4" and include_global_fp32_scales) else 0
    total_bytes = int(round(total_params * bpe)) + extra_bytes
    mib = total_bytes / (1024.0**2)
    gib = total_bytes / (1024.0**3)
    return {
        "fmt": key,
        "bits_per_elem": bits,
        "bytes_per_elem": bpe,
        "params_per_expert": params_per_expert,
        "params_per_layer": params_per_layer,
        "total_params": total_params,
        "global_scale_bytes": extra_bytes,
        "bytes": total_bytes,
        "mib": mib,
        "gib": gib,
        "free_hbm_gib": HBM_CAPACITY_GIB - gib,
        "fits_single_b300": gib <= HBM_CAPACITY_GIB,
    }


# ---------------------------------------------------------------------------------------
# Problem 2: Active-expert coupon collector & decode vs prefill roofline on B300
# ---------------------------------------------------------------------------------------
def active_experts_expected(T: int, K: int, E: int) -> float:
    """Expected unique active experts E * (1 - (1 - K / E)^T) under uniform Top-K routing."""
    if not (0 <= K <= E and E > 0 and T >= 0):
        raise ValueError(f"Invalid (T={T}, K={K}, E={E})")
    return float(E * (1.0 - (1.0 - K / E) ** T))


def moe_roofline_stats(
    T: int,
    K: int,
    E: int,
    H: int,
    I: int,
    active_experts: float | None = None,
    fmt: str = "nvfp4",
    bw_gbs: float = HBM_BW_MEAS_GBS,
) -> dict:
    """Compute MoE weight traffic, ideal B300 HBM floor, weight-only AI, and full-GEMM AI."""
    key = fmt.lower()
    bpe = FORMAT_BITS_PER_ELEM[key] / 8.0
    e_act = active_experts_expected(T, K, E) if active_experts is None else float(active_experts)
    R = T * K
    params_per_expert = 3 * H * I
    flops_fc1 = 4 * R * H * I
    flops_fc2 = 2 * R * H * I
    flops_total = flops_fc1 + flops_fc2

    weight_bytes = e_act * params_per_expert * bpe
    decode_floor_us = (weight_bytes / (bw_gbs * 1e9)) * 1e6
    ai_weight_only = flops_total / weight_bytes

    # Full grouped-GEMM traffic including input reads and compulsory 2-byte BF16 epilogue writes
    bytes_fc1 = bpe * (R * H + e_act * (2 * I) * H) + 2.0 * (R * (2 * I))
    bytes_fc2 = bpe * (R * I + e_act * H * I) + 2.0 * (R * H)
    return {
        "R": R,
        "active_experts": e_act,
        "weight_bytes": weight_bytes,
        "weight_mib": weight_bytes / (1024.0**2),
        "decode_floor_us": decode_floor_us,
        "flops_total": flops_total,
        "ai_weight_only": ai_weight_only,
        "ai_fc1": flops_fc1 / bytes_fc1,
        "ai_fc2": flops_fc2 / bytes_fc2,
        "ai_full": flops_total / (bytes_fc1 + bytes_fc2),
    }


# ---------------------------------------------------------------------------------------
# Problem 3: DeepSeek-V3 grouped sigmoid + dynamic bias router (with FP32 1e-20 guard)
# ---------------------------------------------------------------------------------------
def dsv3_grouped_topk(
    logits,
    bias,
    n_group: int = 2,
    topk_group: int = 1,
    topk: int = 2,
    routed_scaling_factor: float = 2.5,
    eps: float | None = 1e-20,
) -> dict:
    """DeepSeek-V3 auxiliary-loss-free FP32 sigmoid + bias grouped Top-K router for 1 token."""
    l32 = np.asarray(logits, dtype=np.float32)
    b32 = np.asarray(bias, dtype=np.float32)
    E = l32.size
    if E % n_group != 0 or topk_group > n_group or topk > E:
        raise ValueError("Invalid group/topk configuration")

    with np.errstate(over="ignore"):
        s = np.float32(1.0) / (np.float32(1.0) + np.exp(-l32, dtype=np.float32))
    s_tilde = s + b32

    per_group = E // n_group
    grouped = s_tilde.reshape(n_group, per_group)
    group_scores = np.sort(grouped, axis=1)[:, -min(2, per_group) :].sum(axis=1, dtype=np.float32)
    selected_groups = np.argsort(-group_scores, kind="stable")[:topk_group]

    masked = np.full(E, -np.inf, dtype=np.float32)
    for g in selected_groups:
        masked[g * per_group : (g + 1) * per_group] = s_tilde[g * per_group : (g + 1) * per_group]

    topk_idx = np.argsort(-masked, kind="stable")[:topk]
    s_top = s[topk_idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = s_top.sum(dtype=np.float32) if eps is None else (s_top.sum(dtype=np.float32) + np.float32(eps))
        weights = np.float32(routed_scaling_factor) * (s_top / denom)

    return {
        "s": s,
        "s_tilde": s_tilde,
        "group_scores": group_scores,
        "selected_groups": selected_groups,
        "topk_idx": topk_idx,
        "weights": weights,
    }


# ---------------------------------------------------------------------------------------
# Problem 4: Three MoE token counts (R, M_post_pad, M_alloc)
# ---------------------------------------------------------------------------------------
def moe_padding_bounds(expert_counts, T: int, K: int, tile_m: int = 128) -> dict:
    """Compute logical R, exclusive offs, padded M_post_pad, and static CUDA-Graph M_alloc."""
    counts = [int(c) for c in expert_counts]
    R = T * K
    if sum(counts) != R:
        raise ValueError(f"sum(expert_counts)={sum(counts)} != T*K={R}")
    E = len(counts)
    padded = [align_up(c, tile_m) for c in counts]
    offs = np.cumsum([0] + counts[:-1]).tolist()
    offs_padded = np.cumsum([0] + padded[:-1]).tolist()
    m_post_pad = sum(padded)
    m_alloc = R + E * (tile_m - 1)
    overhead_pct = (100.0 * (m_post_pad - R) / R) if R > 0 else 0.0
    return {
        "R": R,
        "E": E,
        "tile_m": tile_m,
        "offs": offs,
        "padded_counts": padded,
        "offs_padded": offs_padded,
        "m_post_pad": m_post_pad,
        "num_tiles": m_post_pad // tile_m,
        "m_alloc": m_alloc,
        "padding_overhead_pct": overhead_pct,
    }


# ---------------------------------------------------------------------------------------
# Problem 5: Dual-level NVFP4 block-16 quantization vs MXFP4
# ---------------------------------------------------------------------------------------
def quantize_e2m1_with_code(x: float) -> tuple[int, float]:
    """Round scalar x to signed 4-bit E2M1 (round-to-nearest-even); return (4-bit code, value)."""
    neg = x < 0.0
    a = min(abs(float(x)), 6.0)
    best: tuple[float, int, float] | None = None
    for mag_code, val in enumerate(E2M1_POS):
        diff = abs(a - val)
        if (
            best is None
            or diff < best[0] - 1e-15
            or (abs(diff - best[0]) <= 1e-15 and mag_code % 2 == 0 and best[1] % 2 == 1)
        ):
            best = (diff, mag_code, val)
    assert best is not None
    mag_code, mag_val = best[1], best[2]
    code = (0x8 | mag_code) if (neg and mag_val > 0.0) else mag_code
    return code, (-mag_val if (neg and mag_val > 0.0) else mag_val)


def round_ue4m3(v: float) -> float:
    """Round non-negative v to unsigned FP8 E4M3 (bias 7, max 448.0, min subnormal 2^-9)."""
    if v <= 0.0:
        return 0.0
    e = math.floor(math.log2(v))
    step = 2.0 ** (-9) if e < -6 else 2.0 ** (e - 3)
    return min(round(v / step) * step, 448.0)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB: 10 * log10(mean(ref^2) / mean((ref - approx)^2))."""
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    sig = float(np.mean(r**2))
    err = float(np.mean((r - a) ** 2))
    if sig == 0.0:
        return math.inf if err == 0.0 else -math.inf
    if err == 0.0:
        return math.inf
    return 10.0 * math.log10(sig / err)


def nvfp4_quantize_block16(block, tensor_amax: float, divide_by_rounded: bool = True) -> dict:
    """Dual-level NVFP4 block quantizer (UE4M3 micro-scale + FP32 tensor global encode scale)."""
    blk = np.asarray(block, dtype=np.float64)
    if tensor_amax <= 0.0:
        return {
            "s_enc": 0.0,
            "s_raw": 0.0,
            "s_ue4m3": 0.0,
            "s_real": 0.0,
            "codes": [0] * blk.size,
            "e2m1_vals": np.zeros_like(blk),
            "dequantized": np.zeros_like(blk),
            "sqnr_db": math.inf,
        }
    s_enc = 2688.0 / float(tensor_amax)
    blk_amax = float(np.max(np.abs(blk)))
    s_raw = (blk_amax / 6.0) * s_enc
    s_ue4m3 = round_ue4m3(s_raw)
    s_real = s_ue4m3 / s_enc
    q_div = s_real if divide_by_rounded else (blk_amax / 6.0)
    if q_div <= 0.0 or s_real <= 0.0:
        codes = [0] * blk.size
        grid = np.zeros_like(blk)
        deq = np.zeros_like(blk)
    else:
        pairs = [quantize_e2m1_with_code(v / q_div) for v in blk]
        codes = [p[0] for p in pairs]
        grid = np.array([p[1] for p in pairs], dtype=np.float64)
        deq = grid * s_real
    return {
        "s_enc": s_enc,
        "s_raw": s_raw,
        "s_ue4m3": s_ue4m3,
        "s_real": s_real,
        "codes": codes,
        "e2m1_vals": grid,
        "dequantized": deq,
        "sqnr_db": sqnr_db(blk, deq),
    }


def mxfp4_quantize_block_ref(block) -> dict:
    """Reference OCP MXFP4 quantizer using UE8M0 scale = 2^(floor(log2(amax)) - 2)."""
    blk = np.asarray(block, dtype=np.float64)
    blk_amax = float(np.max(np.abs(blk)))
    if blk_amax <= 0.0:
        return {"exp": 0, "scale": 1.0, "codes": [0] * blk.size, "dequantized": np.zeros_like(blk), "sqnr_db": math.inf}
    exp = math.floor(math.log2(blk_amax)) - 2
    scale = 2.0**exp
    pairs = [quantize_e2m1_with_code(v / scale) for v in blk]
    codes = [p[0] for p in pairs]
    deq = np.array([p[1] * scale for p in pairs], dtype=np.float64)
    return {"exp": exp, "scale": scale, "codes": codes, "dequantized": deq, "sqnr_db": sqnr_db(blk, deq)}


# ---------------------------------------------------------------------------------------
# Problem 6: SM103 K=96 circular SMEM trace, SWIZZLE_32_4_4 coalesce, and TMEM ledger
# ---------------------------------------------------------------------------------------
def cute_crd2off(idx: int, shape: int | tuple, stride: int | tuple) -> int:
    """Evaluate a hierarchical CuTe Layout(shape, stride) at colexicographic 1-D index."""
    if isinstance(shape, int):
        assert isinstance(stride, int)
        return (idx % shape) * stride
    off = 0
    rem = idx
    for s, d in zip(shape, stride):
        sz = math.prod(s) if isinstance(s, tuple) else s
        off += cute_crd2off(rem % sz, s, d)
        rem //= sz
    return off


def coalesce_flat_mode(shape: tuple[int, ...], stride: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Coalesce adjacent sub-modes when s_i * d_i == d_{i+1} (Chapter 2 CuTe algebra)."""
    out_s = [shape[0]]
    out_d = [stride[0]]
    for s, d in zip(shape[1:], stride[1:]):
        if s == 1:
            continue
        if out_s[-1] == 1:
            out_s[-1], out_d[-1] = s, d
        elif out_s[-1] * out_d[-1] == d:
            out_s[-1] *= s
        else:
            out_s.append(s)
            out_d.append(d)
    return tuple(out_s), tuple(out_d)


def sf_atom_offset_sm100(m: int, k: int) -> int:
    """Evaluate Sm1xxBlockScaledBasicChunk ((32,4),(16,4)):((16,4),(0,1)) inside 128x64."""
    return cute_crd2off(m, SM100_SF_ATOM_SHAPE[0], SM100_SF_ATOM_STRIDE[0]) + cute_crd2off(
        k, SM100_SF_ATOM_SHAPE[1], SM100_SF_ATOM_STRIDE[1]
    )


def sf_atom_offset_sm103(m: int, k: int) -> int:
    """Evaluate Sm103BlockScaledBasicChunk ((8,4,4),(16,4)):((16,128,4),(0,1)) inside 128x64."""
    return cute_crd2off(m, SM103_SF_ATOM_SHAPE[0], SM103_SF_ATOM_STRIDE[0]) + cute_crd2off(
        k, SM103_SF_ATOM_SHAPE[1], SM103_SF_ATOM_STRIDE[1]
    )


def sm103_circular_smem_trace(tile_k: int = 768, inst_k: int = 96, buf_bytes: int = 128) -> list[dict]:
    """Trace UTCOMMA.BLOCK16 SMEM byte windows across circular 128-byte swizzled buffers."""
    if tile_k % inst_k != 0:
        raise ValueError("tile_k must be divisible by inst_k")
    inst_bytes = inst_k // 2  # FP4 = 0.5 B/elem -> 48 B for K=96
    num_mma = tile_k // inst_k
    num_bufs = (tile_k // 2) // buf_bytes
    rows: list[dict] = []
    for idx in range(num_mma):
        b0 = idx * inst_bytes
        b1 = (idx + 1) * inst_bytes
        cur_buf = (b0 // buf_bytes) % num_bufs
        cur_start = b0 % buf_bytes
        end_buf = ((b1 - 1) // buf_bytes) % num_bufs
        end_pos = ((b1 - 1) % buf_bytes) + 1
        straddle = cur_buf != end_buf
        rows.append(
            {
                "mma_idx": idx,
                "k_start": idx * inst_k,
                "k_end": (idx + 1) * inst_k,
                "byte_start": b0,
                "byte_end": b1,
                "cur_buf": cur_buf,
                "cur_start": cur_start,
                "cur_end": buf_bytes if straddle else end_pos,
                "next_buf": end_buf if straddle else cur_buf,
                "next_end": end_pos if straddle else 0,
                "straddle": straddle,
                "lbo_mode": 1 if straddle else 0,
            }
        )
    return rows


def sm103_tmem_ledger(
    mma_m: int = 256,
    mma_n: int = 256,
    cta_group: int = 2,
    k_sf: int = 192,
    sf_vec_size: int = 16,
    acc_stages: int = 1,
) -> dict:
    """Compute per-SM TMEM column ranges for SM103 block-scaled MMA."""
    cta_m = mma_m // cta_group
    k_atoms = (k_sf // sf_vec_size) // 4
    acc_cols = acc_stages * mma_n
    sfa_cols = (align_up(cta_m, 128) // 128) * k_atoms * 4
    sfb_cols = (align_up(mma_n, 128) // 128) * k_atoms * 4
    total_cols = acc_cols + sfa_cols + sfb_cols
    fits = total_cols <= TMEM_COLS
    alloc_cols = max(32, 1 << (total_cols - 1).bit_length()) if fits else None
    active_kib = (total_cols * TMEM_LANES * TMEM_CELL_BYTES) / 1024.0
    return {
        "acc_cols": acc_cols,
        "acc_range": (0, acc_cols - 1),
        "sfa_cols": sfa_cols,
        "sfa_range": (acc_cols, acc_cols + sfa_cols - 1),
        "sfb_cols": sfb_cols,
        "sfb_range": (acc_cols + sfa_cols, total_cols - 1),
        "total_cols": total_cols,
        "fits": fits,
        "overflow_cols": max(0, total_cols - TMEM_COLS),
        "alloc_cols": alloc_cols,
        "active_kib": active_kib,
    }
