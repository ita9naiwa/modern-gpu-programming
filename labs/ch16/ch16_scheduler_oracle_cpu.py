#!/usr/bin/env python3
"""CPU reference oracle for Chapter 16 (Megakernels & Persistent Scheduling on Blackwell B300).

Verifies on CPU (no GPU required):
  1. Wave quantization vs Static Persistent vs Whole-Tile CLC vs Two-Phase Stream-K vs CLC+Stream-K
     on B300 (148 SMs), both homogeneous and under busy-SM preemption skew.
  2. SM103 128-bit Cluster Launch Control (UGETNEXTWORKID.BROADCAST) response bitfield decoding
     across arbitrary 3D cluster shapes and validation of the two PTX ISA 9.5 UB rules.
  3. 32-bit sense-reversing full-grid L2 barrier (`kFinishSumTag = 0x80000000u`) exact wraparound
     across arbitrary epochs and arrival permutations on N_SM = 148 SMs.
  4. Single-layer GQA Transformer weight, activation, and barrier L2 residency budgets on B300
     (126 MiB L2, 6,720.7 GB/s measured HBM bandwidth).
  5. Paged 227 KiB (232,448 B) shared-memory allocator budget and asymmetric `setmaxnreg` register
     allocation under B300's 65,536-register/SM ceiling.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Canonical B300 (SM103) hardware constants (per notes/EN-CONVENTIONS.md & Ch01 measured baseline)
B300_NUM_SMS = 148
B300_REGS_PER_SM = 65_536
B300_REG_ALLOC_UNIT = 256          # 8 regs/lane * 32 lanes/warp = 256 32-bit regs
B300_WARP_REG_GRANULARITY = 8
B300_MIN_WARP_REGS = 24
B300_MAX_WARP_REGS = 256
B300_SMEM_PER_SM_BYTES = 228 * 1024        # 233,472 B
B300_MAX_CTA_SMEM_BYTES = 227 * 1024       # 232,448 B (1 KiB driver reservation)
B300_TMEM_PER_SM_BYTES = 256 * 1024        # 262,144 B (128 lanes x 512 cols x 4 B)
B300_L2_CACHE_MIB = 126.0
B300_L2_CACHE_BYTES = 126 * 1024 * 1024
B300_MEASURED_HBM_GBS = 6720.7
B300_VENDOR_BF16_TFLOPS = 2250.0


def simulate_homogeneous_schedules(
    num_tiles: int,
    k_iters_per_tile: int,
    num_sms: int = B300_NUM_SMS,
) -> Dict[str, float]:
    """Compare whole-tile schedulers vs two-phase Stream-K on homogeneous tiles."""
    assert num_tiles > 0 and k_iters_per_tile > 0 and num_sms > 0
    total_work = num_tiles * k_iters_per_tile
    waves = math.ceil(num_tiles / num_sms)
    whole_tile_max_iters = waves * k_iters_per_tile
    whole_tile_util = total_work / (num_sms * whole_tile_max_iters)

    full_waves = num_tiles // num_sms
    rem_tiles = num_tiles % num_sms
    if rem_tiles == 0:
        sk_max_iters = full_waves * k_iters_per_tile
    elif full_waves == 0:
        sk_max_iters = math.ceil(total_work / num_sms)
    else:
        dp_tiles = (full_waves if rem_tiles >= 1 else max(0, full_waves - 1)) * num_sms
        sk_tiles = num_tiles - dp_tiles
        dp_iters_per_sm = (dp_tiles // num_sms) * k_iters_per_tile
        sk_iters_per_sm = math.ceil((sk_tiles * k_iters_per_tile) / num_sms)
        sk_max_iters = dp_iters_per_sm + sk_iters_per_sm

    sk_util = total_work / (num_sms * sk_max_iters)
    return {
        "num_tiles": num_tiles,
        "waves": waves,
        "whole_tile_max_k_iters": whole_tile_max_iters,
        "whole_tile_sm_util_pct": 100.0 * whole_tile_util,
        "stream_k_max_k_iters": sk_max_iters,
        "stream_k_sm_util_pct": 100.0 * sk_util,
        "ideal_stream_k_speedup": whole_tile_max_iters / sk_max_iters,
    }


def simulate_busy_sm_skew(
    num_tiles: int,
    k_iters_per_tile: int = 128,
    num_sms: int = B300_NUM_SMS,
    busy_sms: int = 28,
    busy_duration_tiles: float = 2.0,
) -> Dict[str, float]:
    """Simulate Static Persistent vs pure CLC vs CLC+Stream-K when `busy_sms` are occupied initially."""
    free_sms = num_sms - busy_sms
    assert 0 <= busy_sms < num_sms
    # 1. Static Persistent (grid = num_sms, round-robin tile assignment)
    tiles_per_cta = [len(range(cta, num_tiles, num_sms)) for cta in range(num_sms)]
    static_finish = max(
        (busy_duration_tiles if cta < busy_sms else 0.0) + tiles_per_cta[cta]
        for cta in range(num_sms)
    )

    # 2. Whole-Tile CLC: free SMs steal tiles during [0, busy_duration_tiles], then all SMs share remainder
    whole_waves_before = int(math.floor(busy_duration_tiles))
    # Exact event-driven whole-tile completion
    avail_time = [busy_duration_tiles if sm < busy_sms else 0.0 for sm in range(num_sms)]
    for _ in range(num_tiles):
        idx = int(np.argmin(avail_time))
        avail_time[idx] += 1.0
    clc_finish = max(avail_time)

    # 3. Composed CLC + Stream-K: free SMs execute whole tiles until busy_duration_tiles, then split remainder K-iters
    done_before = min(num_tiles, free_sms * whole_waves_before)
    rem_tiles = num_tiles - done_before
    rem_k_iters = rem_tiles * k_iters_per_tile
    clc_sk_finish = whole_waves_before + math.ceil(rem_k_iters / num_sms) / k_iters_per_tile
    return {
        "static_persistent_tiles_eq": static_finish,
        "clc_whole_tile_tiles_eq": clc_finish,
        "clc_stream_k_tiles_eq": clc_sk_finish,
    }


def decode_clc_b128(
    words_u32: Sequence[int],
    cluster_dims: Tuple[int, int, int] = (1, 1, 1),
) -> Dict[str, object]:
    """Decode the 16-byte SM103 CLC response written by UGETNEXTWORKID.BROADCAST.

    Verified against SM103 SASS (`clc_sm103a_probe_build.log`):
      - `LDS.128 R4, [UR4]` loads `{R4, R5, R6, R7}`
      - `is_canceled = bool(R6 & 0x1)`
      - When `is_canceled` is True, `first_ctaid = (R4, R5 & 0xffff, (R5 >> 16) & 0xffff)`
      - Each CTA `(cx, cy, cz)` in `cluster_dims` executes `(first_x + cx, first_y + cy, first_z + cz)`.
      - Per PTX ISA 9.5 UB Rule 1, querying `first_ctaid` when `is_canceled == False` is undefined behavior.
    """
    if len(words_u32) != 4:
        raise ValueError("CLC b128 response requires 4 uint32 words")
    r4, r5, r6, r7 = [int(w) & 0xFFFFFFFF for w in words_u32]
    is_canceled = bool(r6 & 0x1)
    if not is_canceled:
        return {"is_canceled": False, "first_ctaid": None, "cluster_ctaids": []}

    fx = r4
    fy = r5 & 0xFFFF
    fz = (r5 >> 16) & 0xFFFF
    cx_dim, cy_dim, cz_dim = cluster_dims
    coords = []
    for cz in range(cz_dim):
        for cy in range(cy_dim):
            for cx in range(cx_dim):
                coords.append((fx + cx, fy + cy, fz + cz))
    return {
        "is_canceled": True,
        "first_ctaid": (fx, fy, fz),
        "cluster_ctaids": coords,
        "raw_words": (r4, r5, r6, r7),
    }


def trace_sense_reversing_barrier(
    num_sms: int = B300_NUM_SMS,
    num_epochs: int = 4,
    arrival_orders: Sequence[Sequence[int]] | None = None,
) -> List[Dict[str, int]]:
    """Simulate FlashInfer's 32-bit `0x80000000u` sense-reversing full-grid barrier."""
    tag = 0x80000000
    mask32 = 0xFFFFFFFF
    counter = 0
    history = []
    for ep in range(num_epochs):
        order = list(range(num_sms)) if arrival_orders is None else list(arrival_orders[ep])
        assert sorted(order) == list(range(num_sms))
        start_val = counter
        old_vals = {}
        pre_last_val = counter
        for step, sm_idx in enumerate(order):
            delta = (tag - (num_sms - 1)) if sm_idx == 0 else 1
            old_vals[sm_idx] = counter
            counter = (counter + delta) & mask32
            if step < num_sms - 1:
                # Phase bit 31 MUST NOT flip before the final SM arrives
                assert ((counter ^ start_val) & tag) == 0, (
                    f"Premature phase flip at epoch {ep}, step {step}: {hex(counter)}"
                )
            if step == num_sms - 2:
                pre_last_val = counter
        # After all N_SM arrivals, bit 31 MUST have flipped and low 31 bits MUST be zero
        assert ((counter ^ start_val) & tag) == tag
        assert (counter & 0x7FFFFFFF) == 0
        for sm_idx in range(num_sms):
            assert ((counter ^ old_vals[sm_idx]) & tag) == tag
        history.append({
            "epoch": ep,
            "start": start_val,
            "before_last": pre_last_val,
            "end": counter,
        })
    return history


def layer_l2_residency_budget(
    D: int,
    H_q: int,
    H_kv: int,
    d_h: int,
    I: int,
    batch_size: int = 1,
    weight_fmt: str = "bf16",
    barrier_bytes: int = 48 * 1024,
) -> Dict[str, float]:
    """Compute single-layer GQA Transformer weight & live activation L2 residency on B300."""
    q_dim = H_q * d_h
    kv_dim = H_kv * d_h
    linear_params = D * (q_dim + 2 * kv_dim) + (q_dim * D) + (3 * D * I)
    norm_params = 2 * D
    bps = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "nvfp4": 0.5625}[weight_fmt]
    weight_bytes = linear_params * bps
    norm_bytes = norm_params * 2.0  # BF16 norms

    # Live BF16 activation buffers across fused layer pipeline:
    # residual x [B, D], QKV scratch [B, q_dim + 2*kv_dim], attn_out [B, q_dim], MLP gate/up [B, 2*I] -> post-SwiGLU [B, I]
    # In-place / liveness-reused arena per Hazy/MPK layer schedule:
    # x_res (B*D) + qkv (B*(q_dim + 2*kv_dim)) + o_buf (B*D) + mlp_inter (B*I) in BF16 (2 B)
    act_bytes = 2 * batch_size * (D + (q_dim + 2 * kv_dim) + D + I)
    weight_mib = weight_bytes / (1024.0 ** 2)
    cold_floor_us = (weight_bytes / (B300_MEASURED_HBM_GBS * 1e9)) * 1e6
    return {
        "linear_params": linear_params,
        "weight_bytes": weight_bytes,
        "weight_mib": weight_mib,
        "norm_kib": norm_bytes / 1024.0,
        "l2_fraction_pct": 100.0 * weight_mib / B300_L2_CACHE_MIB,
        "fits_in_b300_l2": weight_mib + (act_bytes + barrier_bytes) / (1024.0 ** 2) <= B300_L2_CACHE_MIB,
        "cold_hbm_floor_us": cold_floor_us,
        "live_act_kib": act_bytes / 1024.0,
        "barrier_kib": barrier_bytes / 1024.0,
        "hot_arena_kib": (act_bytes + barrier_bytes) / 1024.0,
    }


def paged_smem_budget(
    num_pages: int = 13,
    page_bytes: int = 16 * 1024,
    static_bytes: int = 19 * 1024,
    max_cta_smem_bytes: int = B300_MAX_CTA_SMEM_BYTES,
) -> Dict[str, int | bool]:
    """Validate paged shared-memory layout against B300's 227 KiB (232,448 B) per-CTA limit."""
    paged_bytes = num_pages * page_bytes
    total = paged_bytes + static_bytes
    return {
        "paged_bytes": paged_bytes,
        "static_bytes": static_bytes,
        "total_bytes": total,
        "slack_bytes": max_cta_smem_bytes - total,
        "fits_optin_smem": total <= max_cta_smem_bytes,
    }


def setmaxnreg_cta_budget(
    sys_warps: int,
    cons_warps: int,
    r_sys: int,
    r_cons: int,
) -> Dict[str, int | float | bool]:
    """Verify warp-specialized `setmaxnreg.dec` / `setmaxnreg.inc` budget on B300 (65,536 regs/SM)."""
    valid_gran = (
        r_sys % B300_WARP_REG_GRANULARITY == 0
        and r_cons % B300_WARP_REG_GRANULARITY == 0
        and B300_MIN_WARP_REGS <= r_sys <= B300_MAX_WARP_REGS
        and B300_MIN_WARP_REGS <= r_cons <= B300_MAX_WARP_REGS
    )
    sys_regs = sys_warps * 32 * r_sys
    cons_regs = cons_warps * 32 * r_cons
    total_regs = sys_regs + cons_regs
    uniform_regs = (sys_warps + cons_warps) * 32 * max(r_sys, r_cons)
    return {
        "valid_granularity": valid_gran,
        "sys_regs": sys_regs,
        "cons_regs": cons_regs,
        "total_regs": total_regs,
        "uniform_regs_without_reconfig": uniform_regs,
        "spare_regs": B300_REGS_PER_SM - total_regs,
        "rf_utilization_pct": 100.0 * total_regs / B300_REGS_PER_SM,
        "fits_1cta_per_sm": valid_gran and total_regs <= B300_REGS_PER_SM,
    }


if __name__ == "__main__":
    ex1 = simulate_homogeneous_schedules(160, 128)
    skew = simulate_busy_sm_skew(592, 128, 148, 28, 2.0)
    clc = decode_clc_b128([0x1C, 0x0003000A, 0x1, 0x0], (2, 2, 1))
    bar = trace_sense_reversing_barrier(148, 4)
    l1b = layer_l2_residency_budget(2048, 32, 8, 64, 8192, batch_size=1, weight_fmt="bf16")
    l8b_bf16 = layer_l2_residency_budget(4096, 32, 8, 128, 14336, batch_size=1, weight_fmt="bf16")
    l8b_fp4 = layer_l2_residency_budget(4096, 32, 8, 128, 14336, batch_size=1, weight_fmt="nvfp4")
    smem_ok = paged_smem_budget(13, 16384, 19456)
    smem_bad = paged_smem_budget(13, 16384, 19968)
    regs = setmaxnreg_cta_budget(4, 16, 64, 104)

    print("=== Ch16 CPU Oracle Summary ===")
    print(f"WE1 (T=160, K_iters=128): whole-tile util={ex1['whole_tile_sm_util_pct']:.2f}%, "
          f"Stream-K util={ex1['stream_k_sm_util_pct']:.2f}%, speedup={ex1['ideal_stream_k_speedup']:.2f}x")
    print(f"WE1 Skew (T=592, 28 busy SMs for 2t): Static={skew['static_persistent_tiles_eq']:.2f}t, "
          f"CLC={skew['clc_whole_tile_tiles_eq']:.2f}t, CLC+SK={skew['clc_stream_k_tiles_eq']:.2f}t")
    print(f"CLC decode (2x2): canceled={clc['is_canceled']}, first={clc['first_ctaid']}, peers={clc['cluster_ctaids']}")
    print(f"WE2 Sense Barrier (148 SMs): ep0={hex(bar[0]['before_last'])}->{hex(bar[0]['end'])}, "
          f"ep1={hex(bar[1]['before_last'])}->{hex(bar[1]['end'])}")
    print(f"WE3 L2 Residency: 1B BF16={l1b['weight_mib']:.2f} MiB ({l1b['cold_hbm_floor_us']:.2f} us), "
          f"8B BF16={l8b_bf16['weight_mib']:.2f} MiB ({l8b_bf16['cold_hbm_floor_us']:.2f} us, hot={l8b_bf16['hot_arena_kib']:.1f} KiB), "
          f"8B NVFP4={l8b_fp4['weight_mib']:.2f} MiB ({l8b_fp4['cold_hbm_floor_us']:.2f} us)")
    print(f"WE4 Paged SMEM: 19.0 KiB static -> {smem_ok['total_bytes']} B (fits={smem_ok['fits_optin_smem']}), "
          f"19.5 KiB static -> {smem_bad['total_bytes']} B (fits={smem_bad['fits_optin_smem']})")
    print(f"WE5 setmaxnreg (4x64 + 16x104): total={regs['total_regs']} regs ({regs['rf_utilization_pct']:.2f}%), "
          f"uniform={regs['uniform_regs_without_reconfig']} regs, fits={regs['fits_1cta_per_sm']}")
