#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 15 CPU Oracle: Mixture-of-Experts (MoE), Dual-Level NVFP4, and SM103 Grouped GEMM.

Pure Python + NumPy reference oracle verifying Worked Examples 1-5 of Chapter 15 on NVIDIA B300:
  WE1: 116B MoE capacity (60.75 GiB NVFP4 vs 216.00 GiB BF16) and decode vs prefill roofline.
  WE2: DeepSeek-V3 grouped sigmoid + dynamic bias routing (E=8, G=2, K=2) and FP32 1e-20 guard.
  WE3: Histogram, exclusive prefix-sum offs, M_post_pad (tile_M=128 vs Swap-AB MMA_N=16), M_alloc.
  WE4: Dual-level NVFP4 (UE4M3 + FP32 global scale) vs MXFP4 (UE8M0) on a 16-element outlier block.
  WE5: SM100 vs SM103 SWIZZLE_32_4_4 coalesce proof, K=96 circular SMEM trace, and 292-col TMEM map.

Run:
    python3 labs/ch15/ch15_moe_nvfp4_cpu.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

# B300 hardware constants (EN-CONVENTIONS C9)
B300_NUM_SMS = 148
B300_HBM_GIB = 268.6
B300_BW_VENDOR_GBS = 8000.0
B300_BW_MEAS_GBS = 6720.7
B300_BF16_VENDOR_TFLOPS = 2250.0
B300_BF16_MEAS_TFLOPS = 1770.6
B300_NVFP4_VENDOR_TFLOPS = 13500.0
B300_NVFP4_K5B_TFLOPS = 4190.2
B300_TMEM_LANES = 128
B300_TMEM_COLS = 512
B300_TMEM_CELL_BYTES = 4

E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CHECKS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    CHECKS.append(msg)
    print(f"  [OK] {msg}")


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def quantize_e2m1_with_code(x: float) -> tuple[int, float]:
    """Round scalar x to signed E2M1 using round-to-nearest-even; return (4-bit code, value)."""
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
    raw_code = (0x8 | mag_code) if (neg and mag_val > 0.0) else mag_code
    return raw_code, (-mag_val if neg and mag_val > 0.0 else mag_val)


def round_ue4m3(v: float) -> float:
    """Round non-negative v to unsigned FP8 E4M3 (bias 7, max 448.0, min subnormal 2^-9)."""
    if v <= 0.0:
        return 0.0
    e = math.floor(math.log2(v))
    step = 2.0 ** (-9) if e < -6 else 2.0 ** (e - 3)
    return min(round(v / step) * step, 448.0)


def cute_crd2off(idx: int, shape: int | tuple, stride: int | tuple) -> int:
    """Evaluate a CuTe Layout(shape, stride) at colexicographic 1-D coordinate idx."""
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
    """Apply Chapter 5 CuTe 1-D mode coalescing to a flat (shape, stride) tuple."""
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


# ==============================================================================
# Worked Example 1: 116B MoE Capacity and Decode vs Prefill Roofline on 1x B300
# ==============================================================================
def run_we1() -> None:
    print("\n=== Worked Example 1: 116B MoE Capacity & Decode vs Prefill Roofline on B300 ===")
    E, K, H, I, L = 128, 8, 4096, 1536, 48
    params_per_expert = 3 * H * I  # gate + up (2I x H) + down (H x I)
    params_per_layer = E * params_per_expert
    total_params = L * params_per_layer

    bpe_bf16 = 2.0
    bpe_nvfp4 = 0.5 + (1.0 / 16.0)  # 0.5625 B/param (4-bit E2M1 + 8-bit UE4M3 per 16)
    gib_bf16 = (total_params * bpe_bf16) / (1024**3)
    gib_nvfp4 = (total_params * bpe_nvfp4) / (1024**3)
    free_nvfp4 = B300_HBM_GIB - gib_nvfp4

    print(f"  Geometry: E={E}, K={K}, H={H}, I={I}, L={L}")
    print(f"  Params/expert = {params_per_expert:,} | Params/layer = {params_per_layer / 1e9:.3f}B | Total = {total_params / 1e9:.2f}B")
    print(f"  Capacity: BF16  = {gib_bf16:6.2f} GiB ({100.0 * gib_bf16 / B300_HBM_GIB:4.1f}% of {B300_HBM_GIB} GiB B300 HBM3e)")
    print(f"            NVFP4 = {gib_nvfp4:6.2f} GiB ({gib_bf16 / gib_nvfp4:4.2f}x smaller, saving {gib_bf16 - gib_nvfp4:6.2f} GiB, leaving {free_nvfp4:6.2f} GiB after expert weights)")

    # Decode: T=16, K=8 => R=128 assignments; uniform coupon collector vs 80 skewed active experts
    T_dec = 16
    e_unif = E * (1.0 - (1.0 - K / E) ** T_dec)
    e_act = 80
    flops_dec = T_dec * K * (6 * H * I)  # FC1: 4*H*I, FC2: 2*H*I => 6*H*I FLOPs per token-expert
    bytes_dec_bf16 = e_act * params_per_expert * bpe_bf16
    bytes_dec_nvfp4 = e_act * params_per_expert * bpe_nvfp4
    us_dec_bf16 = (bytes_dec_bf16 / (B300_BW_MEAS_GBS * 1e9)) * 1e6
    us_dec_nvfp4 = (bytes_dec_nvfp4 / (B300_BW_MEAS_GBS * 1e9)) * 1e6
    ai_dec_bf16 = flops_dec / bytes_dec_bf16
    ai_dec_nvfp4 = flops_dec / bytes_dec_nvfp4

    # Prefill: T=8192, K=8 => m_bar = 512 tokens/expert across all 128 experts
    T_pre = 8192
    m_bar = (T_pre * K) // E  # 512
    flops_fc1 = 2 * m_bar * (2 * I) * H
    flops_fc2 = 2 * m_bar * H * I
    bytes_fc1_bf16 = 2.0 * (m_bar * H + (2 * I) * H + m_bar * (2 * I))
    bytes_fc2_bf16 = 2.0 * (m_bar * I + H * I + m_bar * H)
    ai_pre_bf16_wonly = (flops_fc1 + flops_fc2) / (2.0 * params_per_expert)
    ai_pre_bf16_full = (flops_fc1 + flops_fc2) / (bytes_fc1_bf16 + bytes_fc2_bf16)

    bytes_fc1_nvfp4 = bpe_nvfp4 * (m_bar * H + (2 * I) * H) + 2.0 * (m_bar * (2 * I))
    bytes_fc2_nvfp4 = bpe_nvfp4 * (m_bar * I + H * I) + 2.0 * (m_bar * H)
    ai_pre_nvfp4_wonly = (flops_fc1 + flops_fc2) / (bpe_nvfp4 * params_per_expert)
    ai_pre_nvfp4_fc1 = flops_fc1 / bytes_fc1_nvfp4
    ai_pre_nvfp4_fc2 = flops_fc2 / bytes_fc2_nvfp4
    ai_pre_nvfp4_comb = (flops_fc1 + flops_fc2) / (bytes_fc1_nvfp4 + bytes_fc2_nvfp4)

    print(f"  Coupon-collector E_active(T=16, K=8, E=128) = {e_unif:.1f} uniform | {e_act} under Zipf skew")
    print("  Regime               | Format | Weight Traffic | Floor (us) | AI (FLOP/B)")
    print("  ---------------------+--------+----------------+------------+------------------------")
    print(f"  Decode (T=16, E=80)  | BF16   | {bytes_dec_bf16 / 1024**2:10.1f} MiB | {us_dec_bf16:10.1f} | {ai_dec_bf16:6.2f} (weight-only)")
    print(f"  Decode (T=16, E=80)  | NVFP4  | {bytes_dec_nvfp4 / 1024**2:10.1f} MiB | {us_dec_nvfp4:10.1f} | {ai_dec_nvfp4:6.2f} (weight-only)")
    print(f"  Prefill (T=8192)     | BF16   | {E * params_per_expert * 2 / 1024**2:10.1f} MiB | {'compute':>10} | {ai_pre_bf16_full:6.1f} ({ai_pre_bf16_wonly:.1f} w-only)")
    print(f"  Prefill (T=8192)     | NVFP4  | {E * params_per_expert * bpe_nvfp4 / 1024**2:10.1f} MiB | {'compute':>10} | {ai_pre_nvfp4_comb:6.1f} (FC1 {ai_pre_nvfp4_fc1:.1f}, FC2 {ai_pre_nvfp4_fc2:.1f})")

    check(params_per_expert == 18_874_368 and round(total_params / 1e9, 2) == 115.96, "WE1 parameter counts (18,874,368/expert, 115.96B total)")
    check(gib_bf16 == 216.00 and gib_nvfp4 == 60.75 and round(free_nvfp4, 2) == 207.85, "WE1 footprints: 216.00 GiB BF16 vs 60.75 GiB NVFP4")
    check(round(e_unif, 1) == 82.4, "WE1 uniform active experts = 82.4")
    check(round(bytes_dec_bf16 / 1024**2, 1) == 2880.0 and round(us_dec_bf16, 1) == 449.3 and round(ai_dec_bf16, 2) == 1.60, "WE1 BF16 decode: 2880.0 MiB, 449.3 us, 1.60 FLOP/B")
    check(round(bytes_dec_nvfp4 / 1024**2, 1) == 810.0 and round(us_dec_nvfp4, 1) == 126.4 and round(ai_dec_nvfp4, 2) == 5.69, "WE1 NVFP4 decode: 810.0 MiB, 126.4 us, 5.69 FLOP/B")
    check(round(ai_pre_bf16_full, 1) == 380.0 and round(ai_pre_nvfp4_wonly, 1) == 1820.4, "WE1 prefill BF16 AI = 380.0 FLOP/B, NVFP4 weight-only = 1820.4 FLOP/B")
    check(
        round(ai_pre_nvfp4_fc1, 1) == 1129.9 and round(ai_pre_nvfp4_fc2, 1) == 788.0 and round(ai_pre_nvfp4_comb, 1) == 987.2,
        "WE1 prefill NVFP4 AI with BF16 writes: FC1=1129.9, FC2=788.0, combined=987.2 FLOP/B",
    )


# ==============================================================================
# Worked Example 2: DeepSeek-V3 Grouped Sigmoid + Bias Routing (E=8, G=2, K=2)
# ==============================================================================
def dsv3_route_one(
    logits: np.ndarray,
    bias: np.ndarray,
    n_group: int = 2,
    topk_group: int = 1,
    topk: int = 2,
    scale: float = 2.5,
    eps: float | None = 1e-20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l32 = logits.astype(np.float32)
    b32 = bias.astype(np.float32)
    with np.errstate(over="ignore"):
        s = np.float32(1.0) / (np.float32(1.0) + np.exp(-l32, dtype=np.float32))
    s_tilde = s + b32
    grouped = s_tilde.reshape(n_group, -1)
    group_scores = np.sort(grouped, axis=1)[:, -2:].sum(axis=1)
    win_groups = np.argsort(-group_scores, kind="stable")[:topk_group]
    masked = np.full_like(s_tilde, -np.inf)
    for g in win_groups:
        per_g = s_tilde.size // n_group
        masked[g * per_g : (g + 1) * per_g] = s_tilde[g * per_g : (g + 1) * per_g]
    top_idx = np.argsort(-masked, kind="stable")[:topk]
    s_top = s[top_idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = s_top.sum(dtype=np.float32) if eps is None else (s_top.sum(dtype=np.float32) + np.float32(eps))
        weights = np.float32(scale) * (s_top / denom)
    return s, s_tilde, group_scores, top_idx, weights


def run_we2() -> None:
    print("\n=== Worked Example 2: DeepSeek-V3 Grouped Sigmoid + Bias Router (E=8, G=2, K=2) ===")
    logits = np.array([-1.5, 0.0, 1.0, -0.5, -105.0, -108.0, -2.0, -3.0], dtype=np.float32)
    bias_mild = np.array([0.05, -0.10, -0.20, 0.15, 0.00, 0.00, 0.00, 0.00], dtype=np.float32)
    bias_skew = np.array([0.05, -0.10, -0.20, 0.15, 0.90, 0.85, 0.00, 0.00], dtype=np.float32)

    s0, st0, gs0, idx0, w0 = dsv3_route_one(logits, bias_mild, eps=1e-20)
    s1, st1, gs1, idx1, w1_guard = dsv3_route_one(logits, bias_skew, eps=1e-20)
    _, _, _, _, w1_noguard = dsv3_route_one(logits, bias_skew, eps=None)

    print("  Expert |  Logit | FP32 sigma(l) | Bias (skew) | Biased s_tilde")
    print("  -------+--------+---------------+-------------+---------------")
    for e in range(8):
        print(f"    {e:4d} | {logits[e]:6.1f} | {s1[e]:13.6f} | {bias_skew[e]:11.2f} | {st1[e]:14.6f}")
    print(f"  Baseline (b4=b5=0): group top-2 sums = [{gs0[0]:.4f}, {gs0[1]:.4f}] -> experts {idx0.tolist()}, weights = [{w0[0]:.4f}, {w0[1]:.4f}]")
    print(f"  High-bias (b4=0.90, b5=0.85): group top-2 sums = [{gs1[0]:.4f}, {gs1[1]:.4f}] -> experts {idx1.tolist()}")
    print(f"    Without 1e-20 guard: weights = {w1_noguard.tolist()} | With +1e-20 guard: weights = {w1_guard.tolist()}")

    check(float(s1[4]) == 0.0 and float(s1[5]) == 0.0, "WE2 FP32 underflow: sigma(-105.0) == 0.0f and sigma(-108.0) == 0.0f")
    check(idx0.tolist() == [2, 3] and round(float(w0.sum()), 4) == 2.5000, "WE2 mild-bias selects Group 0 experts [2, 3] summing to gamma=2.5")
    check(round(float(gs1[0]), 4) == 1.0586 and round(float(gs1[1]), 4) == 1.7500, "WE2 group top-2 sums: Group 0 = 1.0586, Group 1 = 1.7500")
    check(idx1.tolist() == [4, 5] and bool(np.all(np.isnan(w1_noguard))), "WE2 unguarded 0.0 / 0.0 produces NaN on experts [4, 5]")
    check(bool(np.all(np.isfinite(w1_guard))) and w1_guard.tolist() == [0.0, 0.0], "WE2 +1e-20 guard prevents NaN and yields clean [0.0, 0.0]")


# ==============================================================================
# Worked Example 3: Histogram, Prefix-Sum, and Padding Amplification
# ==============================================================================
def run_we3() -> None:
    print("\n=== Worked Example 3: Histogram, Prefix-Sum, and Padding Amplification ===")
    T, K, E = 512, 2, 8
    counts = [310, 0, 45, 128, 19, 512, 3, 7]
    R = sum(counts)
    offs = np.cumsum([0] + counts[:-1]).tolist()

    pad_128 = [align_up(c, 128) for c in counts]
    offs_128 = np.cumsum([0] + pad_128[:-1]).tolist()
    m_post_pad_128 = sum(pad_128)
    tiles_128 = [p // 128 for p in pad_128]
    overhead_128 = 100.0 * (m_post_pad_128 - R) / R
    m_alloc_128 = R + E * (128 - 1)

    pad_16 = [align_up(c, 16) for c in counts]
    m_post_pad_16 = sum(pad_16)
    overhead_16 = 100.0 * (m_post_pad_16 - R) / R

    print(f"  counts          = {counts}  (R = {R})")
    print(f"  offs            = {offs}")
    print(f"  padded (M=128)  = {pad_128}  -> M_post_pad = {m_post_pad_128:,} ({sum(tiles_128)} tiles, {overhead_128:.1f}% overhead)")
    print(f"  offs_padded     = {offs_128}  | static M_alloc = {m_alloc_128:,}")
    print(f"  Swap-AB (N=16)  = {pad_16}  -> M_post_pad = {m_post_pad_16:,} ({overhead_16:.1f}% overhead)")

    check(R == T * K == 1024 and offs == [0, 310, 310, 355, 483, 502, 1014, 1017], "WE3 R=1024 and exclusive prefix sum offs")
    check(pad_128 == [384, 0, 128, 128, 128, 512, 128, 128] and tiles_128[1] == 0, "WE3 padded counts [384,0,128,128,128,512,128,128] (0 tiles for empty expert 1)")
    check(m_post_pad_128 == 1536 and sum(tiles_128) == 12 and round(overhead_128, 1) == 50.0, "WE3 M_post_pad=1536 (12 tiles, 50.0% overhead)")
    check(m_alloc_128 == 2040, "WE3 CUDA-Graph static upper bound M_alloc=2040")
    check(m_post_pad_16 == 1072 and round(overhead_16, 1) == 4.7, "WE3 Swap-AB (MMA_N=16) M_post_pad=1072 (4.7% overhead)")


# ==============================================================================
# Worked Example 4: Dual-Level NVFP4 vs MXFP4 on a 16-Element Outlier Block
# ==============================================================================
def run_we4() -> None:
    print("\n=== Worked Example 4: Dual-Level NVFP4 vs MXFP4 on 16-Element Outlier Block ===")
    block = np.array(
        [0.18, -0.42, 0.75, -1.10, 0.33, 0.62, -0.88, 1.25, -0.15, 0.51, -0.94, 0.44, -0.29, 0.83, -0.67, 9.60],
        dtype=np.float64,
    )
    tensor_amax = 48.0
    s_enc = 2688.0 / tensor_amax  # 56.0
    blk_amax = float(np.max(np.abs(block)))  # 9.60
    s_raw = (blk_amax / 6.0) * s_enc  # 89.6
    s_ue4m3 = round_ue4m3(s_raw)  # 88.0
    s_real = s_ue4m3 / s_enc  # 88 / 56 = 1.57142857...

    nv_pairs = [quantize_e2m1_with_code(v / s_real) for v in block]
    nv_codes = [p[0] for p in nv_pairs]
    nv_grid = np.array([p[1] for p in nv_pairs], dtype=np.float64)
    nv_deq = nv_grid * s_real
    sqnr_nv = 10.0 * math.log10(float(np.mean(block**2) / np.mean((block - nv_deq) ** 2)))

    # MXFP4 (UE8M0 power-of-two scale): scale = 2^(floor(log2(9.60)) - 2) = 2^(3 - 2) = 2.0
    mx_exp = math.floor(math.log2(blk_amax)) - 2
    mx_scale = 2.0**mx_exp
    mx_pairs = [quantize_e2m1_with_code(v / mx_scale) for v in block]
    mx_codes = [p[0] for p in mx_pairs]
    mx_grid = np.array([p[1] for p in mx_pairs], dtype=np.float64)
    mx_deq = mx_grid * mx_scale
    sqnr_mx = 10.0 * math.log10(float(np.mean(block**2) / np.mean((block - mx_deq) ** 2)))

    print(f"  NVFP4 scales: s_enc = {s_enc:.1f}, s_raw = {s_raw:.1f} -> UE4M3 = {s_ue4m3:.1f}, s_real = {s_real:.6f}")
    print(f"  MXFP4 scale : UE8M0 exp = {mx_exp}, scale = {mx_scale:.1f}")
    print("  Idx |   Input | NV code | NV E2M1 |   NV Deq | MX code | MX E2M1 |   MX Deq")
    print("  ----+---------+---------+---------+----------+---------+---------+---------")
    for i, x in enumerate(block):
        print(f"  {i:3d} | {x:7.2f} |   0x{nv_codes[i]:01x}   | {nv_grid[i]:7.1f} | {nv_deq[i]:8.4f} |   0x{mx_codes[i]:01x}   | {mx_grid[i]:7.1f} | {mx_deq[i]:8.4f}")
    print(f"  SQNR: NVFP4 = {sqnr_nv:.2f} dB vs MXFP4 = {sqnr_mx:.2f} dB (gain = +{sqnr_nv - sqnr_mx:.2f} dB)")

    check(s_enc == 56.0 and round(s_raw, 1) == 89.6 and s_ue4m3 == 88.0 and round(s_real, 6) == 1.571429, "WE4 NVFP4 scale chain (56.0 -> 89.6 -> 88.0 -> 1.571429)")
    check(mx_scale == 2.0 and mx_deq[-1] == 8.0 and round(nv_deq[-1], 4) == 9.4286, "WE4 outlier restoration: NVFP4=9.4286 vs MXFP4=8.0000 on 9.60")
    check(round(sqnr_nv, 2) == 20.51 and round(sqnr_mx, 2) == 14.12 and round(sqnr_nv - sqnr_mx, 2) == 6.39, "WE4 SQNR: 20.51 dB NVFP4 vs 14.12 dB MXFP4 (+6.39 dB)")


# ==============================================================================
# Worked Example 5: SWIZZLE_32_4_4 Coalesce, SM103 Circular SMEM & TMEM Ledger
# ==============================================================================
def run_we5() -> None:
    print("\n=== Worked Example 5: SM100 vs SM103 Scale Atom, Circular SMEM & TMEM Ledger ===")
    sm100_shape, sm100_stride = ((32, 4), (16, 4)), ((16, 4), (0, 1))
    sm103_shape, sm103_stride = ((8, 4, 4), (16, 4)), ((16, 128, 4), (0, 1))

    coal_m_shape, coal_m_stride = coalesce_flat_mode(sm103_shape[0], sm103_stride[0])
    print(f"  Algebraic coalesce of SM103 M-mode {sm103_shape[0]}:{sm103_stride[0]} -> {coal_m_shape}:{coal_m_stride}")

    mismatches = 0
    seen_offsets: set[int] = set()
    for m in range(128):
        for k in range(64):
            off100 = cute_crd2off(m, sm100_shape[0], sm100_stride[0]) + cute_crd2off(k, sm100_shape[1], sm100_stride[1])
            off103 = cute_crd2off(m, sm103_shape[0], sm103_stride[0]) + cute_crd2off(k, sm103_shape[1], sm103_stride[1])
            closed = (m % 32) * 16 + (m // 32) * 4 + (k // 16)
            if not (off100 == off103 == closed):
                mismatches += 1
            seen_offsets.add(off100)
    print(f"  Exhaustive 128x64 check: {128 * 64} pairs tested, {mismatches} mismatches, image size = {len(seen_offsets)} bytes")

    # 8-instruction SM103 K=96 (48 B per MMA) circular SMEM trace across 3 x 128 B buffers (TileK=768 = 384 B)
    print("  MMA# | Logical K elem | Logical Bytes | SMEM Buffer Byte Windows        | Straddle | lbo_mode")
    print("  -----+----------------+---------------+---------------------------------+----------+---------")
    trace_rows = []
    for idx in range(8):
        b0, b1 = idx * 48, (idx + 1) * 48
        cur_buf, cur_off = b0 // 128, b0 % 128
        end_buf, end_off = (b1 - 1) // 128, ((b1 - 1) % 128) + 1
        straddle = cur_buf != end_buf
        lbo = 1 if straddle else 0
        if not straddle:
            win = f"buf{cur_buf}[{cur_off}..{end_off})"
        else:
            win = f"buf{cur_buf}[{cur_off}..128) + buf{end_buf}[0..{end_off})"
        trace_rows.append((idx, cur_buf, cur_off, end_buf, end_off, straddle, lbo, win))
        print(f"  MMA{idx} | [{idx * 96:3d}..{(idx + 1) * 96:3d})     | [{b0:3d}..{b1:3d}) B   | {win:<31} | {str(straddle):<8} | {lbo}")

    # TMEM ledger for cta_group::2, MMA_M=256 (CTA_M=128), MMA_N=256, K_sf=192 (3 scale atoms of 4 blocks)
    acc_cols = 256
    sfa_cols = (128 // 128) * (192 // 64) * 4  # 12 cols
    sfb_cols = (256 // 128) * (192 // 64) * 4  # 24 cols
    total_cols = acc_cols + sfa_cols + sfb_cols  # 292 cols
    alloc_cols = 1 << (total_cols - 1).bit_length()  # 512 cols
    active_kib = (total_cols * B300_TMEM_LANES * B300_TMEM_CELL_BYTES) / 1024.0
    two_stage_cols = 2 * acc_cols + sfa_cols + sfb_cols  # 548 > 512
    print(
        f"  TMEM ledger (cta_group::2, MMA 256x256, K_sf=192): Acc [0..{acc_cols - 1}] ({acc_cols}) + "
        f"SFA [{acc_cols}..{acc_cols + sfa_cols - 1}] ({sfa_cols}) + "
        f"SFB [{acc_cols + sfa_cols}..{total_cols - 1}] ({sfb_cols}) = {total_cols} <= {B300_TMEM_COLS} cols "
        f"({active_kib:.0f} KiB active, alloc={alloc_cols}; 2-stage={two_stage_cols} > 512)"
    )

    check(coal_m_shape == sm100_shape[0] and coal_m_stride == sm100_stride[0], "WE5 algebraic coalesce ((8,4,4):(16,128,4)) == ((32,4):(16,4))")
    check(mismatches == 0 and seen_offsets == set(range(512)), "WE5 exhaustive 8,192-point SM100 == SM103 512-byte scale-factor bijection")
    check([r[0] for r in trace_rows if r[5]] == [2, 5], "WE5 exactly MMA2 and MMA5 straddle 128 B SMEM buffer boundaries")
    check(
        trace_rows[2][7] == "buf0[96..128) + buf1[0..16)" and trace_rows[5][7] == "buf1[112..128) + buf2[0..32)",
        "WE5 exact straddling windows on MMA2 and MMA5",
    )
    check(
        (acc_cols, sfa_cols, sfb_cols, total_cols, alloc_cols, int(active_kib), two_stage_cols) == (256, 12, 24, 292, 512, 146, 548),
        "WE5 TMEM column ledger: 256 + 12 + 24 = 292 cols (146 KiB active, 512-col alloc, 548-col 2-stage overflow)",
    )


def main() -> int:
    print(f"python: {sys.executable}  {sys.version.split()[0]}  numpy {np.__version__}")
    run_we1()
    run_we2()
    run_we3()
    run_we4()
    run_we5()
    print(f"\nVerified {len(CHECKS)} checks across Worked Examples 1-5.")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
