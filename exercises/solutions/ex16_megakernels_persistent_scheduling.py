# -*- coding: utf-8 -*-
"""ex16: Megakernels, Cluster Launch Control (CLC), Stream-K, and Persistent Scheduling on B300.

Problem file: `exercises/problems/ex16_megakernels_persistent_scheduling.md`.
All hardware constants follow NVIDIA Blackwell Ultra B300 (SM103, 148 SMs, 126 MiB L2, 6,720.7 GB/s measured HBM).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

# NVIDIA B300 (SM103) canonical hardware constants
NUM_SMS = 148
REGS_PER_SM = 65_536
WARP_REG_GRANULARITY = 8
MIN_WARP_REGS = 24
MAX_WARP_REGS = 256
SMEM_PER_SM_BYTES = 228 * 1024        # 233,472 B
MAX_CTA_SMEM_BYTES = 227 * 1024       # 232,448 B (1 KiB driver reservation)
TMEM_PER_SM_BYTES = 256 * 1024        # 262,144 B (128 lanes x 512 cols x 4 B)
L2_CACHE_MIB = 126.0
HBM_BW_MEAS_GBS = 6720.7
BF16_PEAK_MEAS_TFLOPS = 1770.6
BF16_VENDOR_TFLOPS = 2250.0

FORMAT_BYTES_PER_ELEM = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "mxfp8": 8.25 / 8.0,
    "mxfp4": 4.25 / 8.0,
    "nvfp4": 0.5625,
}


# ---------------------------------------------------------------------------------------
# Problem 1: Wave quantization vs two-phase Stream-K and busy-SM skew on 148 B300 SMs
# ---------------------------------------------------------------------------------------
def schedule_wave_vs_streamk(
    num_tiles: int,
    k_iters_per_tile: int,
    num_sms: int = NUM_SMS,
) -> Dict[str, float]:
    """Compute whole-tile wave utilization vs two-phase Stream-K utilization on `num_sms` SMs."""
    if num_tiles <= 0 or k_iters_per_tile <= 0 or num_sms <= 0:
        raise ValueError("num_tiles, k_iters_per_tile, and num_sms must be positive")
    total_work = num_tiles * k_iters_per_tile
    waves = math.ceil(num_tiles / num_sms)
    whole_max_iters = waves * k_iters_per_tile
    whole_util = total_work / (num_sms * whole_max_iters)

    full_waves = num_tiles // num_sms
    rem_tiles = num_tiles % num_sms
    if rem_tiles == 0:
        sk_max_iters = full_waves * k_iters_per_tile
        sk_fixup_tiles = 0
    elif full_waves == 0:
        sk_max_iters = math.ceil(total_work / num_sms)
        sk_fixup_tiles = num_tiles
    else:
        dp_iters = full_waves * k_iters_per_tile
        sk_iters = math.ceil((rem_tiles * k_iters_per_tile) / num_sms)
        sk_max_iters = dp_iters + sk_iters
        sk_fixup_tiles = rem_tiles

    sk_util = total_work / (num_sms * sk_max_iters)
    return {
        "num_tiles": num_tiles,
        "k_iters_per_tile": k_iters_per_tile,
        "waves": waves,
        "idle_sms_last_wave": (waves * num_sms - num_tiles),
        "whole_tile_max_k_iters": whole_max_iters,
        "whole_tile_sm_util_pct": 100.0 * whole_util,
        "stream_k_max_k_iters": sk_max_iters,
        "stream_k_sm_util_pct": 100.0 * sk_util,
        "stream_k_fixup_tiles": sk_fixup_tiles,
        "ideal_stream_k_speedup": whole_max_iters / sk_max_iters,
    }


def busy_sm_skew_completion(
    num_tiles: int,
    k_iters_per_tile: int = 128,
    num_sms: int = NUM_SMS,
    busy_sms: int = 28,
    busy_tiles: float = 2.0,
) -> Dict[str, float]:
    """Compare Static Persistent, whole-tile CLC, and composed CLC+Stream-K under busy-SM contention."""
    if not (0 <= busy_sms < num_sms):
        raise ValueError("busy_sms must be in [0, num_sms)")
    free_sms = num_sms - busy_sms

    # Static Persistent: grid = num_sms, CTA `c` executes tiles `c, c + num_sms, ...`
    static_finish = max(
        (busy_tiles if c < busy_sms else 0.0) + len(range(c, num_tiles, num_sms))
        for c in range(num_sms)
    )

    # Whole-tile CLC: event-driven greedy steal across earliest-available SMs
    avail = [float(busy_tiles) if sm < busy_sms else 0.0 for sm in range(num_sms)]
    for _ in range(num_tiles):
        idx = int(np.argmin(avail))
        avail[idx] += 1.0
    clc_finish = max(avail)

    # Composed CLC + Stream-K: free SMs steal whole tiles during [0, floor(busy_tiles)], then all SMs split remainder K
    whole_waves_before = int(math.floor(busy_tiles))
    done_before = min(num_tiles, free_sms * whole_waves_before)
    rem_k_iters = (num_tiles - done_before) * k_iters_per_tile
    base_time = max(float(whole_waves_before), float(busy_tiles)) if done_before < num_tiles else float(math.ceil(num_tiles / free_sms))
    clc_sk_finish = base_time + math.ceil(rem_k_iters / num_sms) / float(k_iters_per_tile)

    return {
        "static_tiles": static_finish,
        "clc_tiles": clc_finish,
        "clc_stream_k_tiles": clc_sk_finish,
        "clc_speedup_vs_static": static_finish / clc_finish,
        "clc_sk_speedup_vs_static": static_finish / clc_sk_finish,
    }


# ---------------------------------------------------------------------------------------
# Problem 2: SM103 128-bit CLC response decoding & PTX ISA 9.5 UB audit
# ---------------------------------------------------------------------------------------
def decode_clc_response_b128(
    words_u32: Sequence[int],
    cluster_dims: Tuple[int, int, int] = (1, 1, 1),
) -> Dict[str, object]:
    """Decode the 4 x uint32 (`b128`) SMEM response written by `UGETNEXTWORKID.BROADCAST`."""
    if len(words_u32) != 4:
        raise ValueError("CLC b128 response requires 4 uint32 words")
    r4, r5, r6, r7 = [int(w) & 0xFFFFFFFF for w in words_u32]
    is_canceled = bool(r6 & 0x1)
    if not is_canceled:
        return {
            "is_canceled": False,
            "first_ctaid": None,
            "cluster_ctaids": [],
            "raw_words": (r4, r5, r6, r7),
        }
    fx = r4
    fy = r5 & 0xFFFF
    fz = (r5 >> 16) & 0xFFFF
    dx, dy, dz = cluster_dims
    coords = [
        (fx + cx, fy + cy, fz + cz)
        for cz in range(dz)
        for cy in range(dy)
        for cx in range(dx)
    ]
    return {
        "is_canceled": True,
        "first_ctaid": (fx, fy, fz),
        "cluster_ctaids": coords,
        "raw_words": (r4, r5, r6, r7),
    }


def audit_clc_pipeline_trace(
    events: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Audit a sequence of CLC pipeline events against PTX ISA 9.5 UB Rules 1 & 2.

    Each event dict has:
      - `issue_step`: int (time step when `try_cancel` was issued)
      - `observe_step`: int (time step when `query_cancel.is_canceled` was evaluated)
      - `is_canceled`: bool
      - `queried_ctaid`: bool (True if `get_first_ctaid` was executed on this response)
    """
    ub1_violations: List[int] = []
    ub2_violations: List[int] = []
    first_decline_step: int | None = None

    for idx, ev in enumerate(events):
        ok = bool(ev["is_canceled"])
        obs = int(ev["observe_step"])
        if not ok:
            if first_decline_step is None or obs < first_decline_step:
                first_decline_step = obs
            if bool(ev.get("queried_ctaid", False)):
                ub1_violations.append(idx)

    if first_decline_step is not None:
        for idx, ev in enumerate(events):
            if int(ev["issue_step"]) > first_decline_step:
                ub2_violations.append(idx)

    return {
        "first_decline_observe_step": first_decline_step,
        "ub1_violations": ub1_violations,
        "ub2_violations": ub2_violations,
        "is_valid": len(ub1_violations) == 0 and len(ub2_violations) == 0,
    }


# ---------------------------------------------------------------------------------------
# Problem 3: 32-bit `0x80000000u` sense-reversing full-grid L2 barrier
# ---------------------------------------------------------------------------------------
def simulate_sense_barrier(
    num_sms: int = NUM_SMS,
    num_epochs: int = 4,
    arrival_orders: Sequence[Sequence[int]] | None = None,
) -> List[Dict[str, object]]:
    """Trace FlashInfer's 4-byte `0x80000000u` sense-reversing barrier across `num_epochs`."""
    if num_sms <= 0 or num_sms > 0x7FFFFFFF:
        raise ValueError("Invalid num_sms")
    tag = 0x80000000
    mask32 = 0xFFFFFFFF
    counter = 0
    epochs: List[Dict[str, object]] = []

    for ep in range(num_epochs):
        order = list(range(num_sms)) if arrival_orders is None else list(arrival_orders[ep])
        if sorted(order) != list(range(num_sms)):
            raise ValueError("arrival_orders[ep] must be a permutation of 0..num_sms-1")
        start_val = counter
        premature_flip = False
        before_last = counter
        old_per_sm: Dict[int, int] = {}

        for step, sm in enumerate(order):
            delta = (tag - (num_sms - 1)) if sm == 0 else 1
            old_per_sm[sm] = counter
            counter = (counter + delta) & mask32
            if step < num_sms - 1 and (((counter ^ start_val) & tag) != 0):
                premature_flip = True
            if step == num_sms - 2:
                before_last = counter

        all_released = all(((counter ^ old_per_sm[sm]) & tag) == tag for sm in range(num_sms))
        low_bits_zero = (counter & 0x7FFFFFFF) == 0
        epochs.append({
            "epoch": ep,
            "start": start_val,
            "before_last": before_last,
            "end": counter,
            "premature_flip": premature_flip,
            "all_released": all_released,
            "low_bits_zero": low_bits_zero,
        })
    return epochs


# ---------------------------------------------------------------------------------------
# Problem 4: Single-layer GQA Transformer L2 residency and hot-arena budget
# ---------------------------------------------------------------------------------------
def transformer_layer_l2_budget(
    D: int,
    H_q: int,
    H_kv: int,
    d_h: int,
    I: int,
    B: int = 1,
    fmt: str = "bf16",
    barrier_kib: float = 48.0,
    bw_gbs: float = HBM_BW_MEAS_GBS,
) -> Dict[str, object]:
    """Compute weight MiB, cold HBM floor, live activation KiB, and L2 sweeps on B300."""
    key = fmt.lower()
    if key not in FORMAT_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported format: {fmt}")
    q_dim = H_q * d_h
    kv_dim = H_kv * d_h
    linear_params = D * (q_dim + 2 * kv_dim) + (q_dim * D) + (3 * D * I)
    norm_params = 2 * D
    bpe = FORMAT_BYTES_PER_ELEM[key]
    weight_bytes = linear_params * bpe
    norm_bytes = norm_params * 2.0
    weight_mib = weight_bytes / (1024.0**2)
    norm_kib = norm_bytes / 1024.0

    # Live BF16 activations across fused stages: x_res [B,D] + qkv [B, Q+2KV] + attn_out [B, Q] + mlp_inter [B, I]
    live_act_bytes = 2.0 * B * (D + (q_dim + 2 * kv_dim) + q_dim + I)
    live_act_kib = live_act_bytes / 1024.0
    hot_arena_kib = live_act_kib + barrier_kib
    total_mib = weight_mib + (norm_kib + hot_arena_kib) / 1024.0
    cold_floor_us = (weight_bytes / (bw_gbs * 1e9)) * 1e6

    return {
        "linear_params": linear_params,
        "norm_params": norm_params,
        "weight_bytes": weight_bytes,
        "weight_mib": weight_mib,
        "norm_kib": norm_kib,
        "l2_fraction_pct": 100.0 * weight_mib / L2_CACHE_MIB,
        "l2_sweeps": weight_mib / L2_CACHE_MIB,
        "fits_in_l2": total_mib <= L2_CACHE_MIB,
        "cold_floor_us": cold_floor_us,
        "live_act_kib": live_act_kib,
        "barrier_kib": barrier_kib,
        "hot_arena_kib": hot_arena_kib,
    }


# ---------------------------------------------------------------------------------------
# Problem 5: Paged `227 KiB` SMEM ledger & asymmetric `setmaxnreg` enumeration
# ---------------------------------------------------------------------------------------
def paged_smem_ledger(
    num_pages: int = 13,
    page_bytes: int = 16 * 1024,
    static_bytes: int = 19 * 1024,
    max_cta_smem_bytes: int = MAX_CTA_SMEM_BYTES,
) -> Dict[str, object]:
    """Validate paged shared-memory layout against B300's 232,448 B (227 KiB) per-CTA limit."""
    paged_bytes = num_pages * page_bytes
    total_bytes = paged_bytes + static_bytes
    slack_bytes = max_cta_smem_bytes - total_bytes
    return {
        "num_pages": num_pages,
        "page_bytes": page_bytes,
        "paged_bytes": paged_bytes,
        "static_bytes": static_bytes,
        "total_bytes": total_bytes,
        "slack_bytes": slack_bytes,
        "fits": total_bytes <= max_cta_smem_bytes,
    }


def enumerate_setmaxnreg_pairs(
    sys_warps: int = 4,
    cons_warps: int = 16,
    min_sys: int = 48,
    min_cons: int = 104,
    regs_per_sm: int = REGS_PER_SM,
) -> List[Tuple[int, int, int]]:
    """Enumerate all legal SM103 `(r_sys, r_cons, total_regs)` pairs fitting 1 CTA/SM."""
    sys_threads = sys_warps * 32
    cons_threads = cons_warps * 32
    pairs: List[Tuple[int, int, int]] = []
    for r_sys in range(max(MIN_WARP_REGS, min_sys), MAX_WARP_REGS + 1):
        if r_sys % WARP_REG_GRANULARITY != 0:
            continue
        for r_cons in range(max(MIN_WARP_REGS, min_cons), MAX_WARP_REGS + 1):
            if r_cons % WARP_REG_GRANULARITY != 0:
                continue
            total = sys_threads * r_sys + cons_threads * r_cons
            if total <= regs_per_sm:
                pairs.append((r_sys, r_cons, total))
    return pairs


# ---------------------------------------------------------------------------------------
# Problem 6: Megakernel vs CUDA Graph crossover & interpreter vs scheduler SM split
# ---------------------------------------------------------------------------------------
def megakernel_cudagraph_crossover(
    weight_bytes: float,
    linear_params: float,
    kv_bytes_per_token: float = 0.0,
    num_graph_nodes: int = 9,
    t_graph_node_us: float = 1.4,
    num_mega_syncs: int = 8,
    t_mega_sync_us: float = 0.15,
    bw_gbs: float = HBM_BW_MEAS_GBS,
    eta_bw: float = 0.85,
    f_peak_tflops: float = BF16_PEAK_MEAS_TFLOPS,
    eta_tc_graph: float = 0.95,
    eta_tc_mega: float = 0.85,
) -> Dict[str, float]:
    """Analytical latency model and batch-size crossover `B*` between Megakernel and CUDA Graph."""
    graph_ovh_us = num_graph_nodes * t_graph_node_us
    mega_ovh_us = num_mega_syncs * t_mega_sync_us
    delta_ovh_us = graph_ovh_us - mega_ovh_us

    # Compute slope per batch token (us / token): 2 * linear_params / (eta * F_peak * 1e12) * 1e6
    slope_mega_us = (2.0 * linear_params) / (eta_tc_mega * f_peak_tflops * 1e6)
    slope_graph_us = (2.0 * linear_params) / (eta_tc_graph * f_peak_tflops * 1e6)
    if slope_mega_us <= slope_graph_us:
        raise ValueError("eta_tc_graph must exceed eta_tc_mega for a finite compute crossover")

    # Solve exact continuous B* where T_mega(B) == T_graph(B) across piecewise rooflines
    def t_graph(b: float) -> float:
        bw_us = ((weight_bytes + b * kv_bytes_per_token) / (eta_bw * bw_gbs * 1e9)) * 1e6
        return graph_ovh_us + max(bw_us, b * slope_graph_us)

    def t_mega(b: float) -> float:
        bw_us = ((weight_bytes + b * kv_bytes_per_token) / (eta_bw * bw_gbs * 1e9)) * 1e6
        return mega_ovh_us + max(bw_us, b * slope_mega_us)

    lo, hi = 1.0, 1e6
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_mega(mid) < t_graph(mid):
            lo = mid
        else:
            hi = mid
    b_star_exact = 0.5 * (lo + hi)
    b_compute_only = delta_ovh_us / (slope_mega_us - slope_graph_us)
    return {
        "graph_overhead_us": graph_ovh_us,
        "mega_overhead_us": mega_ovh_us,
        "saved_overhead_us": delta_ovh_us,
        "t_graph_b1_us": t_graph(1.0),
        "t_mega_b1_us": t_mega(1.0),
        "compute_branch_crossover_B": b_compute_only,
        "crossover_batch_B": b_star_exact,
        "crossover_batch_int": int(math.ceil(b_star_exact)),
    }


def interpreter_vs_scheduler_sm_tradeoff(
    useful_work_us_on_all_sms: float,
    padding_waste_frac: float,
    total_sms: int = NUM_SMS,
    scheduler_sms: int = 16,
    queue_dispatch_us: float = 1.2,
) -> Dict[str, float]:
    """Compare homogeneous static bytecode (all 148 SMs, padded tiles) vs Mirage SM split (`132` workers + `16` schedulers)."""
    worker_sms = total_sms - scheduler_sms
    t_homogeneous_us = useful_work_us_on_all_sms * (1.0 + padding_waste_frac)
    t_partitioned_us = useful_work_us_on_all_sms * (total_sms / float(worker_sms)) + queue_dispatch_us
    # Threshold alpha* where t_homogeneous_us == t_partitioned_us:
    # W * (1 + alpha*) = W * (total_sms / worker_sms) + queue_dispatch_us
    alpha_star = (scheduler_sms / float(worker_sms)) + (queue_dispatch_us / useful_work_us_on_all_sms)
    return {
        "worker_sms": worker_sms,
        "scheduler_sms": scheduler_sms,
        "t_homogeneous_us": t_homogeneous_us,
        "t_partitioned_us": t_partitioned_us,
        "waste_threshold_frac": alpha_star,
        "waste_threshold_pct": 100.0 * alpha_star,
        "partitioned_wins": t_partitioned_us < t_homogeneous_us,
    }
