#!/usr/bin/env python3
"""Chapter 16. CPU models for scheduling, barriers and resource budgets.

Run python3 labs/ch16/model.py with NumPy. All rates are illustrative inputs.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Resource limits and capacity assumptions for the chapter examples.
B300_NUM_SMS = 148
B300_REGS_PER_SM = 65_536
B300_REG_ALLOC_UNIT = 256          # 8 regs/lane * 32 lanes/warp = 256 32-bit regs
B300_WARP_REG_GRANULARITY = B300_REG_ALLOC_UNIT // 32
B300_MIN_WARP_REGS = 24
B300_MAX_WARP_REGS = 256
B300_SMEM_PER_SM_BYTES = 228 * 1024        # 233,472 B
B300_MAX_CTA_SMEM_BYTES = B300_SMEM_PER_SM_BYTES - 1024       # 232,448 B (1 KiB driver reservation)

B300_L2_CACHE_MIB = 126.0
B300_L2_CACHE_BYTES = int(B300_L2_CACHE_MIB * 1024**2)
ASSUMED_BW_GBS = 0.8 * 8_000
ASSUMED_BF16_TFLOPS = 0.8 * 2_250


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

    full_waves, rem_tiles = divmod(num_tiles, num_sms)
    tail_iters = math.ceil(rem_tiles * k_iters_per_tile / num_sms)
    sk_max_iters = full_waves * k_iters_per_tile + tail_iters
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
    busy_duration_tiles: int = 2,
) -> Dict[str, float]:
    """Simulate Static Persistent vs pure CLC vs CLC+Stream-K when `busy_sms` are occupied initially."""
    free_sms = num_sms - busy_sms
    assert 0 <= busy_sms < num_sms and num_tiles > 0 and k_iters_per_tile > 0
    assert busy_duration_tiles >= 0 and int(busy_duration_tiles) == busy_duration_tiles
    # 1. Static Persistent (grid = num_sms, round-robin tile assignment)
    tiles_per_cta = [len(range(cta, num_tiles, num_sms)) for cta in range(num_sms)]
    static_finish = max(
        (busy_duration_tiles if cta < busy_sms else 0.0) + tiles_per_cta[cta]
        for cta in range(min(num_sms, num_tiles))
    )

    # 2. Whole-Tile CLC: free SMs steal tiles during [0, busy_duration_tiles], then all SMs share remainder
    whole_waves_before = int(math.floor(busy_duration_tiles))
    # Exact event-driven whole-tile completion
    avail_time = [busy_duration_tiles if sm < busy_sms else 0.0 for sm in range(num_sms)]
    clc_finish = 0.0
    for _ in range(num_tiles):
        idx = int(np.argmin(avail_time))
        avail_time[idx] += 1.0
        clc_finish = max(clc_finish, avail_time[idx])

    # 3. Composed CLC + Stream-K: free SMs execute whole tiles until busy_duration_tiles, then split remainder K-iters
    done_before = min(num_tiles, free_sms * whole_waves_before)
    rem_tiles = num_tiles - done_before
    rem_k_iters = rem_tiles * k_iters_per_tile
    clc_sk_finish = clc_finish if not rem_tiles else (
        whole_waves_before + math.ceil(rem_k_iters / num_sms) / k_iters_per_tile
    )
    return {
        "static_persistent_tiles_eq": static_finish,
        "clc_whole_tile_tiles_eq": clc_finish,
        "clc_stream_k_tiles_eq": clc_sk_finish,
    }


def decode_clc_b128(
    words_u32: Sequence[int],
    cluster_dims: Tuple[int, int, int] = (1, 1, 1),
) -> Dict[str, object]:
    """Expand a teaching encoding of a 16-byte CLC response into CTA coordinates.

    Use the CuTe response helper on device. This sample word layout is only
    for reasoning about the validity bit and cluster-relative offsets.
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
    """Simulate a 32-bit sense-reversing full-grid barrier."""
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

    # Reuse scratch space. Keep the residual, QKV, output and post-SwiGLU buffers.
    act_bytes = 2 * batch_size * (D + (q_dim + 2 * kv_dim) + D + I)
    weight_mib = weight_bytes / (1024.0 ** 2)
    cold_floor_us = (weight_bytes / (ASSUMED_BW_GBS * 1e9)) * 1e6
    return {
        "linear_params": linear_params,
        "weight_bytes": weight_bytes,
        "weight_mib": weight_mib,
        "norm_kib": norm_bytes / 1024.0,
        "l2_fraction_pct": 100.0 * weight_mib / B300_L2_CACHE_MIB,
        "fits_in_b300_l2": weight_bytes + norm_bytes + act_bytes + barrier_bytes <= B300_L2_CACHE_BYTES,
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


def projection_cost_us(batch: int) -> tuple[float, float]:
    """Problem 10. Compare one weight stream against the two compute bounds."""
    weights = 218_103_808
    read_us = (2 * weights) / (0.85 * ASSUMED_BW_GBS * 1e3)  # BF16 bytes
    compute_us = batch * (2 * weights) / (ASSUMED_BF16_TFLOPS * 1e6)  # FLOPs
    megakernel = 1.2 + max(read_us, compute_us / 0.85)
    graph = 12.6 + max(read_us, compute_us / 0.95)
    return megakernel, graph


if __name__ == "__main__":
    ex1 = simulate_homogeneous_schedules(160, 128)
    skew = simulate_busy_sm_skew(592, 128, 148, 28, 2)
    clc = decode_clc_b128([0x1C, 0x0003000A, 0x1, 0x0], (2, 2, 1))
    order = list(range(148))
    bar = trace_sense_reversing_barrier(148, 4, [order, order[::-1]] * 2)
    l1b = layer_l2_residency_budget(2048, 32, 8, 64, 8192, batch_size=1, weight_fmt="bf16")
    l8b_bf16 = layer_l2_residency_budget(4096, 32, 8, 128, 14336, batch_size=1, weight_fmt="bf16")
    l8b_fp4 = layer_l2_residency_budget(4096, 32, 8, 128, 14336, batch_size=1, weight_fmt="nvfp4")
    smem_ok = paged_smem_budget(13, 16384, 19456)
    smem_bad = paged_smem_budget(13, 16384, 19968)
    regs = setmaxnreg_cta_budget(4, 16, 64, 104)

    assert ex1["stream_k_max_k_iters"] == 139
    assert skew["static_persistent_tiles_eq"] == 6 and skew["clc_whole_tile_tiles_eq"] == 5
    assert clc["cluster_ctaids"] == [(28, 10, 3), (29, 10, 3), (28, 11, 3), (29, 11, 3)]
    assert decode_clc_b128([1, 2, 0, 3])["first_ctaid"] is None
    assert smem_ok["slack_bytes"] == 0 and smem_bad["slack_bytes"] == -512
    assert regs["total_regs"] == 61_440 and regs["fits_1cta_per_sm"]
    assert l8b_fp4["fits_in_b300_l2"] and not l8b_bf16["fits_in_b300_l2"]
    print(f"Assumed rates: {ASSUMED_BW_GBS:.1f} GB/s, {ASSUMED_BF16_TFLOPS:.1f} BF16 TFLOP/s")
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
    for batch in (1, 315, 379, 380):
        mk, graph = projection_cost_us(batch)
        assert (graph < mk) == (batch == 380)
        print(f"B={batch}: megakernel={mk:.4f} us, graph={graph:.4f} us")
