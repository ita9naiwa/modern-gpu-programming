# -*- coding: utf-8 -*-
"""Calculation and simulation core for Chapter 16 Practice Problems 1-12 (Python + NumPy, no GPU required).

Covers Practice Problems 1-12 of Chapter 16 (Megakernels & Persistent Scheduling on Blackwell B300).
All hardware constants follow NVIDIA B300 (148 SMs, 65,536 regs/SM, 227 KiB max CTA SMEM, 126 MiB L2, 6,720.7 GB/s measured HBM).
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex16_megakernels_persistent_scheduling import (  # noqa: E402
    BF16_PEAK_MEAS_TFLOPS,
    HBM_BW_MEAS_GBS,
    L2_CACHE_MIB,
    MAX_CTA_SMEM_BYTES,
    NUM_SMS,
    REGS_PER_SM,
    SMEM_PER_SM_BYTES,
    audit_clc_pipeline_trace,
    busy_sm_skew_completion,
    decode_clc_response_b128,
    enumerate_setmaxnreg_pairs,
    interpreter_vs_scheduler_sm_tradeoff,
    megakernel_cudagraph_crossover,
    paged_smem_ledger,
    schedule_wave_vs_streamk,
    simulate_sense_barrier,
    transformer_layer_l2_budget,
)


# ------------------------------------------------------------------ Practice 1: Wave Quantization vs Stream-K Speedup Ceiling
def p1_wave_quantization_sweep(
    tiles_list: Sequence[int] = (148, 149, 222, 296, 300),
    k_iters: int = 64,
    num_sms: int = NUM_SMS,
) -> Dict[int, Dict[str, float]]:
    """Evaluate whole-tile wave efficiency vs two-phase Stream-K ceiling across `tiles_list`."""
    return {int(t): schedule_wave_vs_streamk(int(t), k_iters, num_sms) for t in tiles_list}


# ------------------------------------------------------------------ Practice 2: Single-Layer Weight Residency in B300's 126 MiB L2
def p2_qwen_layer_l2_residency(
    D: int = 3584,
    H_q: int = 28,
    H_kv: int = 4,
    d_h: int = 128,
    I: int = 18944,
    bw_gbs: float = HBM_BW_MEAS_GBS,
) -> Dict[str, Dict[str, object]]:
    """Compute weight MiB, cold HBM floor (us), and B300 126 MiB L2 residency across BF16, FP8, and NVFP4."""
    return {
        fmt: transformer_layer_l2_budget(D, H_q, H_kv, d_h, I, B=1, fmt=fmt, bw_gbs=bw_gbs)
        for fmt in ("bf16", "fp8", "nvfp4")
    }


# ------------------------------------------------------------------ Practice 3: Decoding a Raw 128-Bit SM103 CLC Response
def p3_decode_clc_2x2(
    words_u32: Sequence[int] = (0x0000001C, 0x0003000A, 0x00000001, 0x00000000),
    cluster_dims: Tuple[int, int, int] = (2, 2, 1),
) -> Dict[str, object]:
    """Decode `{R4, R5, R6, R7}` for a `2 x 2` cluster after `UGETNEXTWORKID.BROADCAST`."""
    return decode_clc_response_b128(words_u32, cluster_dims)


# ------------------------------------------------------------------ Practice 4: Spot Two UB Bugs + Proxy Fence Bug in CLC PTX
def p4_audit_buggy_clc_ptx() -> Dict[str, object]:
    """Contrast a buggy 2-stage CLC pipeline trace against a compliant trace."""
    buggy_events = [
        {"issue_step": 0, "observe_step": 2, "is_canceled": True, "queried_ctaid": True},
        {"issue_step": 1, "observe_step": 4, "is_canceled": False, "queried_ctaid": True},   # UB Rule 1: unpredicated get_first_ctaid!
        {"issue_step": 5, "observe_step": 7, "is_canceled": False, "queried_ctaid": False},  # UB Rule 2: issued at step 5 > decline step 4!
    ]
    fixed_events = [
        {"issue_step": 0, "observe_step": 2, "is_canceled": True, "queried_ctaid": True},
        {"issue_step": 1, "observe_step": 4, "is_canceled": False, "queried_ctaid": False},  # In-flight issue_step=1 < 4 is legal!
    ]
    return {
        "buggy": audit_clc_pipeline_trace(buggy_events),
        "fixed": audit_clc_pipeline_trace(fixed_events),
        "requires_fence_proxy_async_shared": True,
    }


# ------------------------------------------------------------------ Practice 5: Sense-Reversing Full-Grid Barrier Trace
def p5_sense_barrier_traces() -> Dict[str, object]:
    """Trace 3 epochs on N_SM=4 and N_SM=148 with CTA 0 arriving first vs arriving last."""
    orders_4_first = [[0, 1, 2, 3]] * 3
    orders_4_last = [[1, 2, 3, 0]] * 3
    orders_148_first = [list(range(148))] * 3
    orders_148_last = [list(range(1, 148)) + [0]] * 3
    return {
        "sm4_cta0_first": simulate_sense_barrier(4, 3, orders_4_first),
        "sm4_cta0_last": simulate_sense_barrier(4, 3, orders_4_last),
        "sm148_cta0_first": simulate_sense_barrier(148, 3, orders_148_first),
        "sm148_cta0_last": simulate_sense_barrier(148, 3, orders_148_last),
    }


# ------------------------------------------------------------------ Practice 6: Diagnosing a Stale-L1 Megakernel Bug
def p6_memory_ordering_litmus_model() -> Dict[str, object]:
    """Simulate why relaxed `atomicAdd` + `volatile` fails when Consumer L1 holds a cached stale line."""
    # Model two memory hierarchies: L2 global dict + private Consumer L1 dict
    l2_mem = {"payload": 0xCAFEBABE, "flag": 0}
    cons_l1 = {"payload": 0xCAFEBABE}  # Consumer pre-cached old activation in private L1

    # Buggy sequence: Producer writes L2 payload + relaxed flag; Consumer polls L2 flag (`volatile` / `.cg`)
    # WITHOUT `.acquire.gpu` (`CCTL.IVALL`), then reads `payload` from private L1 -> STALE!
    l2_mem["payload"] = 0x12345678
    l2_mem["flag"] = 1
    buggy_observed = cons_l1["payload"]  # Stale L1 hit!

    # Sound sequence: Producer issues `cp.async.bulk.wait_group 0` (for TMA) or `st.global` + `red.release.gpu`,
    # Consumer issues `ld.global.acquire.gpu` (`LDG.E.STRONG.GPU` + `CCTL.IVALL`), invalidating `cons_l1`!
    cons_l1.clear()  # `CCTL.IVALL` effect
    sound_observed = l2_mem["payload"]

    return {
        "expected": 0x12345678,
        "buggy_observed": buggy_observed,
        "sound_observed": sound_observed,
        "buggy_corrupted": buggy_observed != 0x12345678,
        "sound_ok": sound_observed == 0x12345678,
        "tma_store_requires": "cp.async.bulk.wait_group 0",
    }


# ------------------------------------------------------------------ Practice 7: Paged 227 KiB SMEM Allocator Budget
def p7_paged_smem_schedule() -> Dict[str, object]:
    """Verify 13 x 16 KiB page overlap schedule inside B300's 232,448 B (227 KiB) opt-in SMEM limit."""
    ledger_ok = paged_smem_ledger(13, 16384, 19456)
    ledger_overflow = paged_smem_ledger(13, 16384, 19968)
    # Concurrent live pages during transition:
    #   - Storer draining KV-Append: 2 pages (32 KiB)
    #   - Consumer finishing GQA Softmax: 5 pages (80 KiB: Q + K/V double buffer)
    #   - Loader prefetching O-Proj weights + residual: 6 pages (96 KiB)
    storer_pages = 2
    consumer_pages = 5
    loader_pages = 6
    concurrent_pages = storer_pages + consumer_pages + loader_pages
    return {
        "ledger_19_0_kib": ledger_ok,
        "ledger_19_5_kib": ledger_overflow,
        "storer_pages": storer_pages,
        "consumer_pages": consumer_pages,
        "loader_pages": loader_pages,
        "concurrent_pages": concurrent_pages,
        "zero_fragmentation_fits": concurrent_pages <= 13 and bool(ledger_ok["fits"]),
    }


# ------------------------------------------------------------------ Practice 8: Asymmetric setmaxnreg Allocation
def p8_valid_setmaxnreg_pairs() -> Dict[str, object]:
    """Enumerate all 10 valid `(R_sys, R_cons)` pairs (`R_sys >= 48, R_cons >= 104`) on B300."""
    pairs = enumerate_setmaxnreg_pairs(sys_warps=4, cons_warps=16, min_sys=48, min_cons=104)
    return {
        "count": len(pairs),
        "pairs": pairs,
        "max_r_cons": max(rc for _, rc, _ in pairs),
        "canonical_64_104_regs": 128 * 64 + 512 * 104,
    }


# ------------------------------------------------------------------ Practice 9: Co-Residency Deadlock Analysis
def p9_coresidency_deadlock_check(
    grid_ctas: int = 296,
    threads_per_cta: int = 256,
    regs_per_thread: int = 96,
) -> Dict[str, Dict[str, object]]:
    """Compare 96 KiB vs 128 KiB dynamic SMEM per CTA for a 296-CTA cross-communicating grid on 148 B300 SMs."""
    out: Dict[str, Dict[str, object]] = {}
    for label, smem_kib in (("smem_96kib", 96), ("smem_128kib", 128)):
        smem_bytes = smem_kib * 1024
        # CUDA driver reserves 1 KiB shared memory per CTA block on SM90/SM100/SM103
        cta_smem_footprint = smem_bytes + 1024
        bps_smem = SMEM_PER_SM_BYTES // cta_smem_footprint
        bps_regs = REGS_PER_SM // (threads_per_cta * regs_per_thread)
        bps_threads = 2048 // threads_per_cta
        max_bps = min(bps_smem, bps_regs, bps_threads)
        max_coresident = max_bps * NUM_SMS
        out[label] = {
            "max_blocks_per_sm": max_bps,
            "max_coresident_ctas": max_coresident,
            "cta_200_resident_in_wave_0": 200 < max_coresident,
            "deadlocks": grid_ctas > max_coresident,
        }
    return out


# ------------------------------------------------------------------ Practice 10: Megakernel vs CUDA Graph Crossover Modeling
def p10_llama8b_crossover() -> Dict[str, float]:
    """Compute analytical batch-size crossover `B*` for a Llama-3.1-8B BF16 layer on B300."""
    l8b = transformer_layer_l2_budget(4096, 32, 8, 128, 14336, B=1, fmt="bf16")
    return megakernel_cudagraph_crossover(
        weight_bytes=float(l8b["weight_bytes"]),
        linear_params=float(l8b["linear_params"]),
        kv_bytes_per_token=0.0,
        num_graph_nodes=9,
        t_graph_node_us=1.4,
        num_mega_syncs=8,
        t_mega_sync_us=0.15,
        bw_gbs=HBM_BW_MEAS_GBS,
        eta_bw=0.85,
        f_peak_tflops=BF16_PEAK_MEAS_TFLOPS,
        eta_tc_graph=0.95,
        eta_tc_mega=0.85,
    )


# ------------------------------------------------------------------ Practice 11: Pipelined 4-Chunk SwiGLU + Down-Proj Simulation
def p11_chunked_swiglu_downproj_cpu(
    D: int = 256,
    I: int = 512,
    B: int = 4,
    num_chunks: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """Simulate a 148-CTA 4-chunk `.release.gpu` / `.acquire.gpu` SwiGLU + Down-Proj pipeline vs dense reference."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((B, D)).astype(np.float32) * 0.25
    w_gate = rng.standard_normal((I, D)).astype(np.float32) * 0.1
    w_up = rng.standard_normal((I, D)).astype(np.float32) * 0.1
    w_down = rng.standard_normal((D, I)).astype(np.float32) * 0.1

    def silu(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-z))

    # Full dense reference
    ref_inter = silu(x @ w_gate.T) * (x @ w_up.T)
    y_ref = ref_inter @ w_down.T

    # 4-chunk pipelined execution (37 CTAs per chunk on 148 SMs, zero full-grid barrier between FC1 and FC2!)
    chunk_i = I // num_chunks
    chunk_counters = [0] * num_chunks
    partials = np.zeros((num_chunks, B, D), dtype=np.float32)
    sms_per_chunk = NUM_SMS // num_chunks  # 37

    for c in range(num_chunks):
        c0, c1 = c * chunk_i, (c + 1) * chunk_i
        inter_c = silu(x @ w_gate[c0:c1].T) * (x @ w_up[c0:c1].T)
        # 37 producer CTAs release chunk `c`
        for _ in range(sms_per_chunk):
            chunk_counters[c] += 1
        assert chunk_counters[c] == sms_per_chunk
        # 37 consumer CTAs acquire chunk `c` immediately and compute `W_down[:, c0:c1] @ inter_c^T`
        partials[c] = inter_c @ w_down[:, c0:c1].T

    y_pipelined = partials.sum(axis=0)
    max_abs_err = float(np.max(np.abs(y_pipelined - y_ref)))
    return {
        "sms_per_chunk": sms_per_chunk,
        "chunk_counters": chunk_counters,
        "max_abs_err": max_abs_err,
        "matches_reference": max_abs_err < 1e-5,
    }


# ------------------------------------------------------------------ Practice 12: Homogeneous Interpreter vs Mirage SM Split
def p12_moe_megakernel_sm_split(
    useful_work_us: float = 40.0,
    padding_waste_frac: float = 0.25,
    total_sms: int = NUM_SMS,
    scheduler_sms: int = 16,
    queue_dispatch_us: float = 1.2,
) -> Dict[str, float]:
    """Evaluate homogeneous static bytecode vs `132` worker / `16` scheduler SM split on B300."""
    return interpreter_vs_scheduler_sm_tradeoff(
        useful_work_us_on_all_sms=useful_work_us,
        padding_waste_frac=padding_waste_frac,
        total_sms=total_sms,
        scheduler_sms=scheduler_sms,
        queue_dispatch_us=queue_dispatch_us,
    )
