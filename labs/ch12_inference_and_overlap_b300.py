#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 12 B300 Lab: CUDA Graphs & GQA PagedAttention (BF16 / FP8 KV Cache) Ground Truth
=========================================================================================

Provides measured NVIDIA B300 (SM103, 148 SMs, 6,720.7 GB/s measured HBM3e peak)
ground truth for Chapter 12 inference sections:

Part 1 -- B300 CUDA Graphs Ground Truth (Rank 6a, replacing 2019 V100 numbers):
  1A. Sequential chain of N_KERNELS in {200, 1000} small elementwise BF16 kernels
      (65,536 BF16 elements = 128 KiB, x = x * 1.0001 + y).
  1B. Realistic 8-layer GQA Transformer Decode Layer Stack (8 layers x 9 ops/layer
      = 72 GPU kernels: RMSNorm, QKV Linear, RoPE+KVWrite, PagedDecode, O Linear,
      Residual+RMSNorm, GateUp Linear, SiLU-Mul, Down Linear+Residual with
      d_model=2048, H_q=16, H_kv=4, d=128, d_ff=5632 BF16) for batch_size in {1, 8, 32}.
  Measures over 5 trials (median + [min, max]):
    (a) Eager launch with per-kernel torch.cuda.synchronize() (us/step and us/kernel)
    (b) Eager async launch + single synchronize() at end of step (us/step and us/kernel)
    (c) torch.cuda.CUDAGraph steady-state replay (us/step and us/kernel)
    (d) Graph capture + cudaGraphInstantiate wall time (us) and first-replay wall time (us),
        computing the exact B300 break-even step count vs eager async.
  Verifies bit-exact output agreement between CUDA Graph replay and Eager (max|diff| == 0).

Part 2 -- GQA PagedAttention & FP8 KV Cache Ground Truth on B300 (Rank 6b):
  - Llama-3-70B GQA head geometry: H_q=64, H_kv=8, d=128 (G=8 query heads per KV group),
    B in {8, 32}, T_kv in {1024, 8192, 32768}, page_size in {16, 64, 128}.
  - Physically scatters KV blocks across HBM via torch.randperm(total_pages).
  - Benchmarks:
    * Triton 3.7.1 Split-K GQA PagedAttention (grouping G=8 Q heads into a 16x128
      Tensor Core tl.dot tile + split-KV log2-LSE reduction) for BOTH BF16 KV cache
      and FP8 (torch.float8_e4m3fn with per-tensor k_scale, v_scale) KV cache.
    * Contiguous BF16 KV cache via F.scaled_dot_product_attention(..., enable_gqa=True).
    * Optional FlashInfer BatchDecodeWithPagedKVCacheWrapper (backend="cute-dsl" or
      "cutile" for BF16), wrapped safely so unsupported page sizes skip cleanly.
  - Reports median latency (us), effective KV+QO HBM bandwidth (GB/s), % of B300's
    6,720.7 GB/s measured HBM peak, and numerical accuracy (max_abs_err, cos_sim vs
    exact FP32 reference -> PASS).

How to run:
    python labs/ch12_inference_and_overlap_b300.py
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
import warnings
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Measured B300 HBM3e STREAM/copy peak from Chapter 1 / Chapter 12 (GB/s, SI 10^9 B/s)
B300_HBM_PEAK_GBS = 6720.7
FP8_E4M3_MAX = 448.0


# =============================================================================
# Triton Kernels for Part 1 & Part 2
# =============================================================================


@triton.jit
def _small_elemwise_bf16_kernel(
    inp_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = (x * 1.0001 + y).to(tl.bfloat16)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _rmsnorm_bf16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_xb,
    stride_ob,
    eps,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, D)
    x = tl.load(x_ptr + row * stride_xb + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + eps)
    y = (x * inv_rms * w).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_ob + offs, y)


@triton.jit
def _add_rmsnorm_bf16_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    x_out_ptr,
    norm_out_ptr,
    stride_b,
    eps,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, D)
    x = tl.load(x_ptr + row * stride_b + offs).to(tl.float32)
    r = tl.load(res_ptr + row * stride_b + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    s_bf16 = (x + r).to(tl.bfloat16)
    s = s_bf16.to(tl.float32)
    tl.store(x_out_ptr + row * stride_b + offs, s_bf16)
    inv_rms = tl.math.rsqrt(tl.sum(s * s, axis=0) * (1.0 / D) + eps)
    normed = (s * inv_rms * w).to(tl.bfloat16)
    tl.store(norm_out_ptr + row * stride_b + offs, normed)


@triton.jit
def _silu_mul_bf16_kernel(
    gate_up_ptr,
    out_ptr,
    stride_gub,
    stride_ob,
    D_FF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs = pid_c * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D_FF
    base_gu = gate_up_ptr + row * stride_gub
    gate = tl.load(base_gu + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base_gu + D_FF + offs, mask=mask, other=0.0).to(tl.float32)
    act = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_ob + offs, act, mask=mask)


@triton.jit
def _rope_qkv_paged_write_kernel(
    qkv_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    bt_ptr,
    stride_qkvb,
    stride_qob,
    stride_qoh,
    stride_kp,
    stride_kn,
    stride_kh,
    stride_btb,
    last_page_idx,
    last_in_page,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    b_idx = tl.program_id(0)
    h_id = tl.program_id(1)
    offs_half = tl.arange(0, HALF_D)
    base_in = qkv_ptr + b_idx * stride_qkvb + h_id * HEAD_D

    if h_id < H_Q:
        x0 = tl.load(base_in + offs_half).to(tl.float32)
        x1 = tl.load(base_in + HALF_D + offs_half).to(tl.float32)
        c = tl.load(cos_ptr + offs_half).to(tl.float32)
        s = tl.load(sin_ptr + offs_half).to(tl.float32)
        y0 = (x0 * c - x1 * s).to(tl.bfloat16)
        y1 = (x1 * c + x0 * s).to(tl.bfloat16)
        q_dst = q_out_ptr + b_idx * stride_qob + h_id * stride_qoh
        tl.store(q_dst + offs_half, y0)
        tl.store(q_dst + HALF_D + offs_half, y1)
    elif h_id < H_Q + H_KV:
        kv_h = h_id - H_Q
        x0 = tl.load(base_in + offs_half).to(tl.float32)
        x1 = tl.load(base_in + HALF_D + offs_half).to(tl.float32)
        c = tl.load(cos_ptr + offs_half).to(tl.float32)
        s = tl.load(sin_ptr + offs_half).to(tl.float32)
        y0 = (x0 * c - x1 * s).to(tl.bfloat16)
        y1 = (x1 * c + x0 * s).to(tl.bfloat16)
        phys_page = tl.load(bt_ptr + b_idx * stride_btb + last_page_idx).to(tl.int64)
        k_dst = k_cache_ptr + phys_page * stride_kp + last_in_page * stride_kn + kv_h * stride_kh
        tl.store(k_dst + offs_half, y0)
        tl.store(k_dst + HALF_D + offs_half, y1)
    else:
        kv_h = h_id - (H_Q + H_KV)
        offs_d = tl.arange(0, HEAD_D)
        v = tl.load(base_in + offs_d).to(tl.bfloat16)
        phys_page = tl.load(bt_ptr + b_idx * stride_btb + last_page_idx).to(tl.int64)
        v_dst = v_cache_ptr + phys_page * stride_kp + last_in_page * stride_kn + kv_h * stride_kh
        tl.store(v_dst + offs_d, v)


@triton.jit
def _paged_gqa_splitk_stage1_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    BT_ptr,
    Seq_ptr,
    Out_part_ptr,
    LSE_part_ptr,
    Out_final_ptr,
    qk_scale,
    v_scale,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vp,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_btb,
    stride_btn,
    stride_opb,
    stride_oph,
    stride_ops,
    stride_opd,
    stride_lseb,
    stride_lseh,
    stride_lses,
    stride_ob,
    stride_oh,
    stride_od,
    G: tl.constexpr,
    HEAD_D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    KV_PER_SPLIT: tl.constexpr,
    WRITE_FINAL: tl.constexpr,
):
    """Split-K GQA PagedAttention Stage 1.

    Groups G = H_q // H_kv query heads per KV head into a [BLOCK_H=16, HEAD_D=128]
    Tensor Core tile so every K/V page read from scattered HBM is shared across all
    G query heads in registers/SMEM via tl.dot. Supports both BF16 and FP8 E4M3 KV.
    """
    b_idx = tl.program_id(0)
    h_kv = tl.program_id(1)
    s_idx = tl.program_id(2)

    seq_len = tl.load(Seq_ptr + b_idx)
    start_tok = s_idx * KV_PER_SPLIT
    end_tok = tl.minimum(start_tok + KV_PER_SPLIT, seq_len)

    offs_g = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, HEAD_D)
    mask_g = offs_g < G
    q_head = h_kv * G + offs_g

    q_ptrs = Q_ptr + b_idx * stride_qb + q_head[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0).to(tl.bfloat16)

    if start_tok >= end_tok:
        if not WRITE_FINAL:
            lse_ptrs = LSE_part_ptr + b_idx * stride_lseb + q_head * stride_lseh + s_idx * stride_lses
            tl.store(lse_ptrs, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32), mask=mask_g)
        return

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_D], dtype=tl.float32)

    # Convert natural-log softmax scale to log2 so SFU uses single-instruction exp2
    qk_scale_log2 = qk_scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)

    for tok0 in range(start_tok, end_tok, BLOCK_N):
        offs_tok = tok0 + offs_n_base
        mask_n = offs_tok < end_tok

        if PAGE_SIZE >= BLOCK_N:
            # Entire BLOCK_N slice lies inside a single physical KV page -> scalar page lookup
            page_log = tok0 // PAGE_SIZE
            in_page_base = tok0 % PAGE_SIZE
            phys_page = tl.load(BT_ptr + b_idx * stride_btb + page_log * stride_btn).to(tl.int64)
            in_page = in_page_base + offs_n_base
            k_ptrs = (
                K_ptr
                + phys_page * stride_kp
                + in_page[:, None] * stride_kn
                + h_kv * stride_kh
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr
                + phys_page * stride_vp
                + in_page[:, None] * stride_vn
                + h_kv * stride_vh
                + offs_d[None, :] * stride_vd
            )
        else:
            # Multiple smaller pages (e.g. PAGE_SIZE=16, BLOCK_N=64 -> 4 pages/tile)
            page_log = offs_tok // PAGE_SIZE
            in_page = offs_tok % PAGE_SIZE
            phys_page = tl.load(
                BT_ptr + b_idx * stride_btb + page_log * stride_btn,
                mask=mask_n,
                other=0,
            ).to(tl.int64)
            k_ptrs = (
                K_ptr
                + phys_page[:, None] * stride_kp
                + in_page[:, None] * stride_kn
                + h_kv * stride_kh
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                V_ptr
                + phys_page[:, None] * stride_vp
                + in_page[:, None] * stride_vn
                + h_kv * stride_vh
                + offs_d[None, :] * stride_vd
            )

        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * qk_scale_log2
        s = tl.where(mask_n[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = 1.0 / tl.where(l_i > 0.0, l_i, 1.0)
    out_scaled = acc * (inv_l[:, None] * v_scale)

    if WRITE_FINAL:
        o_ptrs = Out_final_ptr + b_idx * stride_ob + q_head[:, None] * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out_scaled.to(tl.bfloat16), mask=mask_g[:, None])
    else:
        lse_log2 = m_i + tl.math.log2(tl.where(l_i > 0.0, l_i, 1.0))
        op_ptrs = (
            Out_part_ptr
            + b_idx * stride_opb
            + q_head[:, None] * stride_oph
            + s_idx * stride_ops
            + offs_d[None, :] * stride_opd
        )
        tl.store(op_ptrs, out_scaled, mask=mask_g[:, None])
        lse_ptrs = LSE_part_ptr + b_idx * stride_lseb + q_head * stride_lseh + s_idx * stride_lses
        tl.store(lse_ptrs, lse_log2, mask=mask_g)


@triton.jit
def _paged_gqa_splitk_reduce_kernel(
    Out_part_ptr,
    LSE_part_ptr,
    Out_ptr,
    num_splits,
    stride_opb,
    stride_oph,
    stride_ops,
    stride_opd,
    stride_lseb,
    stride_lseh,
    stride_lses,
    stride_ob,
    stride_oh,
    stride_od,
    HEAD_D: tl.constexpr,
    SPLIT_POW2: tl.constexpr,
):
    """Split-K Stage 2: exact log2-LSE reduction across KV partitions."""
    b_idx = tl.program_id(0)
    h_q = tl.program_id(1)

    offs_s = tl.arange(0, SPLIT_POW2)
    offs_d = tl.arange(0, HEAD_D)
    mask_s = offs_s < num_splits

    lse_ptrs = LSE_part_ptr + b_idx * stride_lseb + h_q * stride_lseh + offs_s * stride_lses
    lse = tl.load(lse_ptrs, mask=mask_s, other=float("-inf"))
    m_max = tl.max(lse, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.math.exp2(lse - m_safe)
    denom = tl.sum(w, axis=0)
    w = w / tl.where(denom > 0.0, denom, 1.0)

    op_ptrs = (
        Out_part_ptr
        + b_idx * stride_opb
        + h_q * stride_oph
        + offs_s[:, None] * stride_ops
        + offs_d[None, :] * stride_opd
    )
    o_part = tl.load(op_ptrs, mask=mask_s[:, None], other=0.0)
    out = tl.sum(o_part * w[:, None], axis=0)

    o_ptrs = Out_ptr + b_idx * stride_ob + h_q * stride_oh + offs_d * stride_od
    tl.store(o_ptrs, out.to(tl.bfloat16))


# =============================================================================
# Split-K GQA PagedAttention Launcher & Plan Helper
# =============================================================================


def choose_splitk_config(batch_size: int, h_kv: int, t_kv: int, page_size: int) -> Tuple[int, int, int]:
    """Select (num_splits, kv_per_split, split_pow2) aligned to max(128, page_size)."""
    groups = batch_size * h_kv
    # Target ~1024-4096 CTAs across B300's 148 SMs while keeping kv_per_split >= 128
    if groups <= 64:
        target_splits = 8 if t_kv <= 1024 else 32
    else:
        target_splits = 4 if t_kv <= 1024 else (16 if t_kv <= 8192 else 32)
    granularity = max(128, page_size)
    kv_per_split = max(granularity, ((t_kv + target_splits - 1) // target_splits + granularity - 1) // granularity * granularity)
    num_splits = (t_kv + kv_per_split - 1) // kv_per_split
    split_pow2 = 1 << (max(num_splits, 1) - 1).bit_length()
    return num_splits, kv_per_split, split_pow2


def launch_triton_paged_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    out_part: Optional[torch.Tensor],
    lse_part: Optional[torch.Tensor],
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    num_splits: int = 1,
    kv_per_split: int = 512,
    split_pow2: int = 1,
    block_n: int = 64,
) -> torch.Tensor:
    """Launch 1-stage (num_splits == 1) or 2-stage Split-K Triton GQA PagedAttention."""
    bsz, h_q, head_d = q.shape
    page_size = k_cache.shape[1]
    h_kv = k_cache.shape[2]
    g = h_q // h_kv
    qk_scale = sm_scale * k_scale
    write_final = num_splits == 1

    if write_final:
        dummy_fp32 = out_part if out_part is not None else seq_lens
        op_strides = (0, 0, 0, 0)
        lse_strides = (0, 0, 0)
        op_ptr = dummy_fp32
        lse_ptr = dummy_fp32
    else:
        assert out_part is not None and lse_part is not None
        op_strides = out_part.stride()
        lse_strides = lse_part.stride()
        op_ptr = out_part
        lse_ptr = lse_part

    grid1 = (bsz, h_kv, num_splits)
    _paged_gqa_splitk_stage1_kernel[grid1](
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        op_ptr,
        lse_ptr,
        out,
        qk_scale,
        v_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        block_table.stride(0),
        block_table.stride(1),
        op_strides[0],
        op_strides[1],
        op_strides[2],
        op_strides[3],
        lse_strides[0],
        lse_strides[1],
        lse_strides[2],
        out.stride(0),
        out.stride(1),
        out.stride(2),
        G=g,
        HEAD_D=head_d,
        PAGE_SIZE=page_size,
        BLOCK_N=block_n,
        BLOCK_H=16,
        KV_PER_SPLIT=kv_per_split,
        WRITE_FINAL=write_final,
        num_warps=4,
        num_stages=3,
    )

    if not write_final:
        assert out_part is not None and lse_part is not None
        grid2 = (bsz, h_q)
        _paged_gqa_splitk_reduce_kernel[grid2](
            out_part,
            lse_part,
            out,
            num_splits,
            out_part.stride(0),
            out_part.stride(1),
            out_part.stride(2),
            out_part.stride(3),
            lse_part.stride(0),
            lse_part.stride(1),
            lse_part.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HEAD_D=head_d,
            SPLIT_POW2=split_pow2,
            num_warps=4,
        )
    return out


# =============================================================================
# Part 1 -- B300 CUDA Graphs Ground Truth
# =============================================================================


def summarize_trials(samples: Sequence[float]) -> Tuple[float, float, float]:
    return float(statistics.median(samples)), float(min(samples)), float(max(samples))


def build_elementwise_chain_ops(
    n_kernels: int,
    n_elements: int,
    device: torch.device,
) -> Tuple[List[Callable[[], None]], torch.Tensor]:
    """Build a sequential chain of N_KERNELS dependent 128 KiB BF16 Triton kernels."""
    g_cpu = torch.Generator(device="cpu").manual_seed(1000 + n_kernels)
    x0 = (torch.randn(n_elements, generator=g_cpu, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    y = (torch.randn(n_elements, generator=g_cpu, dtype=torch.float32) * 1e-4).to(
        device=device, dtype=torch.bfloat16
    )
    buf_a = torch.empty_like(x0)
    buf_b = torch.empty_like(x0)
    block = 256
    grid = (triton.cdiv(n_elements, block),)

    ops: List[Callable[[], None]] = []
    for k in range(n_kernels):
        src = x0 if k == 0 else (buf_a if (k % 2 == 1) else buf_b)
        dst = buf_a if (k % 2 == 0) else buf_b

        def _make_op(s_buf: torch.Tensor, d_buf: torch.Tensor) -> Callable[[], None]:
            return lambda: _small_elemwise_bf16_kernel[grid](
                s_buf, y, d_buf, n_elements, BLOCK=block, num_warps=4
            )

        ops.append(_make_op(src, dst))

    final_out = buf_a if ((n_kernels - 1) % 2 == 0) else buf_b
    return ops, final_out


def build_gqa_decode_stack_ops(
    batch_size: int,
    device: torch.device,
    num_layers: int = 8,
    d_model: int = 2048,
    h_q: int = 16,
    h_kv: int = 4,
    head_d: int = 128,
    d_ff: int = 5632,
    t_kv: int = 512,
    page_size: int = 16,
) -> Tuple[List[Callable[[], None]], torch.Tensor]:
    """Build 8-layer x 9-op/layer = 72-kernel BF16 GQA Transformer decode stack."""
    g_cpu = torch.Generator(device="cpu").manual_seed(2026 + batch_size)
    x_layers = [
        torch.empty((batch_size, d_model), device=device, dtype=torch.bfloat16)
        for _ in range(num_layers + 1)
    ]
    x_layers[0].copy_(
        (torch.randn((batch_size, d_model), generator=g_cpu, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    )

    qkv_dim = (h_q + 2 * h_kv) * head_d
    half_d = head_d // 2
    sm_scale = 1.0 / math.sqrt(head_d)

    # Static RoPE cos/sin for current decode position
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half_d, dtype=torch.float32) / half_d))
    angles = (t_kv - 1) * inv_freq
    cos_buf = torch.cos(angles).to(device=device, dtype=torch.bfloat16)
    sin_buf = torch.sin(angles).to(device=device, dtype=torch.bfloat16)

    # Scattered paged KV pool shared by block table structure (separate weights/KV per layer)
    pages_per_seq = t_kv // page_size
    active_pages = batch_size * pages_per_seq
    total_pages = active_pages + 32
    perm = torch.randperm(total_pages, generator=g_cpu, dtype=torch.int32).to(device=device)
    block_table = perm[:active_pages].view(batch_size, pages_per_seq).contiguous()
    seq_lens = torch.full((batch_size,), t_kv, dtype=torch.int32, device=device)
    last_page_idx = pages_per_seq - 1
    last_in_page = page_size - 1

    # Reusable static intermediate activation buffers (capturable fixed device addresses)
    norm1_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.bfloat16)
    qkv_buf = torch.empty((batch_size, qkv_dim), device=device, dtype=torch.bfloat16)
    q_rot_buf = torch.empty((batch_size, h_q, head_d), device=device, dtype=torch.bfloat16)
    attn_out_buf = torch.empty((batch_size, h_q, head_d), device=device, dtype=torch.bfloat16)
    attn_out_flat = attn_out_buf.view(batch_size, d_model)
    o_proj_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.bfloat16)
    x_mid_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.bfloat16)
    norm2_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.bfloat16)
    gate_up_buf = torch.empty((batch_size, 2 * d_ff), device=device, dtype=torch.bfloat16)
    mlp_act_buf = torch.empty((batch_size, d_ff), device=device, dtype=torch.bfloat16)

    ops: List[Callable[[], None]] = []
    scale_w = 0.02

    for layer_idx in range(num_layers):
        w_norm1 = torch.ones(d_model, device=device, dtype=torch.bfloat16)
        w_norm2 = torch.ones(d_model, device=device, dtype=torch.bfloat16)
        w_qkv = (torch.randn((qkv_dim, d_model), generator=g_cpu) * scale_w).to(device=device, dtype=torch.bfloat16)
        w_o = (torch.randn((d_model, d_model), generator=g_cpu) * scale_w).to(device=device, dtype=torch.bfloat16)
        w_gu = (torch.randn((2 * d_ff, d_model), generator=g_cpu) * scale_w).to(device=device, dtype=torch.bfloat16)
        w_down = (torch.randn((d_model, d_ff), generator=g_cpu) * scale_w).to(device=device, dtype=torch.bfloat16)

        w_qkv_t = w_qkv.t()
        w_o_t = w_o.t()
        w_gu_t = w_gu.t()
        w_down_t = w_down.t()

        k_cache = (torch.randn((total_pages, page_size, h_kv, head_d), generator=g_cpu) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        v_cache = (torch.randn((total_pages, page_size, h_kv, head_d), generator=g_cpu) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )

        x_in = x_layers[layer_idx]
        x_out = x_layers[layer_idx + 1]

        def _add_layer_ops(
            xi: torch.Tensor,
            xo: torch.Tensor,
            wn1: torch.Tensor,
            wn2: torch.Tensor,
            wqkv_t: torch.Tensor,
            wo_t: torch.Tensor,
            wgu_t: torch.Tensor,
            wd_t: torch.Tensor,
            kc: torch.Tensor,
            vc: torch.Tensor,
        ) -> None:
            # 1. Pre-Attn RMSNorm
            ops.append(
                lambda: _rmsnorm_bf16_kernel[(batch_size,)](
                    xi, wn1, norm1_buf, xi.stride(0), norm1_buf.stride(0), 1e-5, D=d_model, num_warps=8
                )
            )
            # 2. QKV Linear
            ops.append(lambda: torch.mm(norm1_buf, wqkv_t, out=qkv_buf))
            # 3. RoPE + Paged KV Write
            ops.append(
                lambda: _rope_qkv_paged_write_kernel[(batch_size, h_q + 2 * h_kv)](
                    qkv_buf,
                    cos_buf,
                    sin_buf,
                    q_rot_buf,
                    kc,
                    vc,
                    block_table,
                    qkv_buf.stride(0),
                    q_rot_buf.stride(0),
                    q_rot_buf.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    kc.stride(2),
                    block_table.stride(0),
                    last_page_idx,
                    last_in_page,
                    H_Q=h_q,
                    H_KV=h_kv,
                    HEAD_D=head_d,
                    HALF_D=half_d,
                    num_warps=4,
                )
            )
            # 4. PagedDecode Attention (1-stage Tensor Core GQA tile)
            ops.append(
                lambda: launch_triton_paged_gqa_decode(
                    q_rot_buf,
                    kc,
                    vc,
                    block_table,
                    seq_lens,
                    attn_out_buf,
                    None,
                    None,
                    sm_scale=sm_scale,
                    num_splits=1,
                    kv_per_split=t_kv,
                    split_pow2=1,
                    block_n=64,
                )
            )
            # 5. O Linear
            ops.append(lambda: torch.mm(attn_out_flat, wo_t, out=o_proj_buf))
            # 6. Residual Add + Post-Attn RMSNorm
            ops.append(
                lambda: _add_rmsnorm_bf16_kernel[(batch_size,)](
                    xi, o_proj_buf, wn2, x_mid_buf, norm2_buf, xi.stride(0), 1e-5, D=d_model, num_warps=8
                )
            )
            # 7. GateUp Linear
            ops.append(lambda: torch.mm(norm2_buf, wgu_t, out=gate_up_buf))
            # 8. SiLU-Mul
            ops.append(
                lambda: _silu_mul_bf16_kernel[(batch_size, triton.cdiv(d_ff, 256))](
                    gate_up_buf, mlp_act_buf, gate_up_buf.stride(0), mlp_act_buf.stride(0), D_FF=d_ff, BLOCK=256, num_warps=4
                )
            )
            # 9. Down Linear + Residual Epilogue
            ops.append(lambda: torch.addmm(x_mid_buf, mlp_act_buf, wd_t, out=xo))

        _add_layer_ops(x_in, x_out, w_norm1, w_norm2, w_qkv_t, w_o_t, w_gu_t, w_down_t, k_cache, v_cache)

    return ops, x_layers[-1]


def benchmark_cuda_graph_case(
    label: str,
    ops: Sequence[Callable[[], None]],
    out_tensor: torch.Tensor,
    trials: int = 5,
    async_repeats: int = 8,
) -> bool:
    """Measure (a) per-kernel sync, (b) eager async, (c) CUDAGraph replay, and (d) capture+first replay."""
    n_kernels = len(ops)
    capture_stream = torch.cuda.Stream()

    def run_step() -> None:
        for op in ops:
            op()

    # Warm up Triton/cuBLAS JIT & allocator on capture_stream so capture sees steady-state workspaces
    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            run_step()
    torch.cuda.synchronize()

    # Reference eager output on capture_stream
    with torch.cuda.stream(capture_stream):
        run_step()
    torch.cuda.synchronize()
    eager_ref = out_tensor.detach().clone()

    # (a) Eager launch with per-kernel torch.cuda.synchronize()
    with torch.cuda.stream(capture_stream):
        for op in ops:
            op()
            torch.cuda.synchronize()
    sync_step_us: List[float] = []
    for _ in range(trials):
        with torch.cuda.stream(capture_stream):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for op in ops:
                op()
                torch.cuda.synchronize()
            sync_step_us.append((time.perf_counter() - t0) * 1e6)

    # (b) Eager async launch + single torch.cuda.synchronize() at end of step
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            run_step()
            torch.cuda.synchronize()
    async_step_us: List[float] = []
    for _ in range(trials):
        with torch.cuda.stream(capture_stream):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(async_repeats):
                run_step()
                torch.cuda.synchronize()
            async_step_us.append((time.perf_counter() - t0) * 1e6 / async_repeats)

    # (d) Graph capture + cudaGraphInstantiate wall time AND first-replay wall time (5 fresh graphs)
    cap_inst_us: List[float] = []
    first_replay_us: List[float] = []
    last_graph: Optional[torch.cuda.CUDAGraph] = None
    for _ in range(trials):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            run_step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.cuda.graph(g, stream=capture_stream):
            run_step()
        torch.cuda.synchronize()
        cap_inst_us.append((time.perf_counter() - t0) * 1e6)

        with torch.cuda.stream(capture_stream):
            t1 = time.perf_counter()
            g.replay()
            torch.cuda.synchronize()
            first_replay_us.append((time.perf_counter() - t1) * 1e6)
        last_graph = g

    assert last_graph is not None
    graph_out = out_tensor.detach().clone()
    max_diff = float((graph_out.float() - eager_ref.float()).abs().max().item())
    exact_ok = max_diff == 0.0

    # (c) Steady-state CUDAGraph replay
    with torch.cuda.stream(capture_stream):
        for _ in range(5):
            last_graph.replay()
            torch.cuda.synchronize()
    graph_step_us: List[float] = []
    for _ in range(trials):
        with torch.cuda.stream(capture_stream):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(async_repeats):
                last_graph.replay()
                torch.cuda.synchronize()
            graph_step_us.append((time.perf_counter() - t0) * 1e6 / async_repeats)

    sync_med, sync_min, sync_max = summarize_trials(sync_step_us)
    async_med, async_min, async_max = summarize_trials(async_step_us)
    graph_med, graph_min, graph_max = summarize_trials(graph_step_us)
    cap_med, cap_min, cap_max = summarize_trials(cap_inst_us)
    first_med, first_min, first_max = summarize_trials(first_replay_us)

    saving_per_step_us = async_med - graph_med
    first_extra_us = max(0.0, first_med - graph_med)
    one_time_cost_us = cap_med + first_extra_us
    if saving_per_step_us > 0.0:
        breakeven_exact = one_time_cost_us / saving_per_step_us
        breakeven_str = f"{breakeven_exact:5.1f} ({math.ceil(breakeven_exact)} steps)"
    else:
        breakeven_str = "inf (compute-bound)"

    print(f"\n  Case: {label}  ({n_kernels} GPU kernels/step)")
    print(
        f"    (a) Eager + per-kernel sync : {sync_med:9.1f} us/step [{sync_min:8.1f}, {sync_max:8.1f}]"
        f"  | {sync_med / n_kernels:6.2f} us/kernel"
    )
    print(
        f"    (b) Eager async + step sync : {async_med:9.1f} us/step [{async_min:8.1f}, {async_max:8.1f}]"
        f"  | {async_med / n_kernels:6.2f} us/kernel"
    )
    print(
        f"    (c) CUDAGraph steady replay : {graph_med:9.1f} us/step [{graph_min:8.1f}, {graph_max:8.1f}]"
        f"  | {graph_med / n_kernels:6.2f} us/kernel  ({async_med / graph_med:4.2f}x vs async)"
    )
    print(
        f"    (d) Capture + Instantiate   : {cap_med:9.1f} us      [{cap_min:8.1f}, {cap_max:8.1f}]"
        f"  | 1st replay: {first_med:8.1f} us [{first_min:7.1f}, {first_max:7.1f}]"
    )
    print(
        f"        Break-even vs eager async: {breakeven_str}"
        f"  (recover {one_time_cost_us:.1f} us at {saving_per_step_us:.1f} us/step)"
        f"  | max|diff|={max_diff:.1e} -> {'PASS' if exact_ok else 'FAIL'}"
    )
    return exact_ok


def run_part1_cuda_graphs(device: torch.device, trials: int = 5) -> bool:
    print("\n" + "=" * 108)
    print("PART 1: B300 CUDA Graphs Ground Truth (Replacing 2019 V100 Numbers)")
    print("=" * 108)
    all_ok = True

    # 1A: Small elementwise kernel chains (65,536 BF16 elements = 128 KiB)
    n_elements = 65536
    for n_kernels in (200, 1000):
        ops, out_buf = build_elementwise_chain_ops(n_kernels, n_elements, device)
        ok = benchmark_cuda_graph_case(
            f"Elementwise BF16 Chain (N_KERNELS={n_kernels}, 65,536 elems = 128 KiB)",
            ops,
            out_buf,
            trials=trials,
        )
        all_ok = all_ok and ok
        del ops, out_buf

    # 1B: 8-layer x 9-op = 72-kernel GQA Transformer Decode Layer Stack
    for bsz in (1, 8, 32):
        ops, out_buf = build_gqa_decode_stack_ops(bsz, device)
        ok = benchmark_cuda_graph_case(
            f"8-Layer GQA Decode Stack (B={bsz}, d_model=2048, H_q=16, H_kv=4, d=128, d_ff=5632)",
            ops,
            out_buf,
            trials=trials,
        )
        all_ok = all_ok and ok
        del ops, out_buf

    torch.cuda.empty_cache()
    return all_ok


# =============================================================================
# Part 2 -- GQA PagedAttention & FP8 KV Cache Ground Truth on B300
# =============================================================================


def compute_fp32_gqa_decode_reference(
    q: torch.Tensor,
    k_contig: torch.Tensor,
    v_contig: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Exact FP32 decode reference (per-request loop keeps peak scratch <= 8 MiB)."""
    bsz, h_q, head_d = q.shape
    h_kv = k_contig.shape[1]
    g = h_q // h_kv
    out_fp32 = torch.empty((bsz, h_q, head_d), device=q.device, dtype=torch.float32)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for b in range(bsz):
            qb = q[b].float().view(h_kv, g, head_d)  # [H_kv, G, d]
            kb = k_contig[b].float()  # [H_kv, T_kv, d]
            vb = v_contig[b].float()  # [H_kv, T_kv, d]
            scores = torch.matmul(qb, kb.transpose(-1, -2)) * sm_scale  # [H_kv, G, T_kv]
            probs = torch.softmax(scores, dim=-1)
            ob = torch.matmul(probs, vb)  # [H_kv, G, d]
            out_fp32[b] = ob.reshape(h_q, head_d)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out_fp32


def accuracy_metrics(candidate: torch.Tensor, ref_fp32: torch.Tensor) -> Tuple[float, float]:
    cand_f = candidate.float()
    max_abs = float((cand_f - ref_fp32).abs().max().item())
    cos = float(
        F.cosine_similarity(cand_f.reshape(1, -1), ref_fp32.reshape(1, -1), dim=-1).item()
    )
    return max_abs, cos


def time_cuda_callable_us(
    fn: Callable[[], object],
    warmup: int = 3,
    trials: int = 5,
    iters_per_trial: int = 5,
) -> Tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_stop = torch.cuda.Event(enable_timing=True)
    samples_us: List[float] = []
    for _ in range(trials):
        ev_start.record()
        for _ in range(iters_per_trial):
            fn()
        ev_stop.record()
        ev_stop.synchronize()
        samples_us.append(ev_start.elapsed_time(ev_stop) * 1000.0 / iters_per_trial)
    return summarize_trials(samples_us)


def try_load_flashinfer_wrapper(backend: str):
    if backend == "none":
        return None
    if backend == "cutile":
        os.environ.setdefault("FLASHINFER_CUTILE_AUTOTUNE_DISABLED", "1")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
        return BatchDecodeWithPagedKVCacheWrapper
    except Exception as exc:
        print(f"  [FlashInfer] unavailable ({exc}); continuing with Triton + Contiguous SDPA.")
        return None


def run_part2_paged_gqa(
    device: torch.device,
    fi_backend: str = "cute-dsl",
    trials: int = 5,
) -> bool:
    print("\n" + "=" * 108)
    print(
        "PART 2: Llama-3-70B GQA PagedAttention & FP8 KV Cache Ground Truth on B300 "
        f"(H_q=64, H_kv=8, d=128, peak={B300_HBM_PEAK_GBS} GB/s)"
    )
    print("=" * 108)

    h_q, h_kv, head_d = 64, 8, 128
    sm_scale = 1.0 / math.sqrt(head_d)
    all_ok = True

    fi_cls = try_load_flashinfer_wrapper(fi_backend)
    fi_workspace: Optional[torch.Tensor] = None
    if fi_cls is not None:
        # 256 MiB float32 workspace covers split-K partial buffers across all (B, T_kv)
        fi_workspace = torch.zeros(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

    header = (
        f"{'B':>3} {'T_kv':>6} {'Page':>4} | {'Kernel / KV Format':<28} | "
        f"{'Med us':>8} {'[Min, Max]':>17} | {'BW GB/s':>8} {'%B300':>6} | "
        f"{'max|err|':>9} {'cos_sim':>8} {'Status':>6}"
    )
    print(header)
    print("-" * len(header))

    for bsz in (8, 32):
        for t_kv in (1024, 8192, 32768):
            g_cpu = torch.Generator(device="cpu").manual_seed(5000 + bsz * 100 + t_kv)
            q = (torch.randn((bsz, h_q, head_d), generator=g_cpu, dtype=torch.float32) * 0.5).to(
                device=device, dtype=torch.bfloat16
            )
            k_contig = (
                torch.randn((bsz, h_kv, t_kv, head_d), generator=g_cpu, dtype=torch.float32) * 0.5
            ).to(device=device, dtype=torch.bfloat16)
            v_contig = (
                torch.randn((bsz, h_kv, t_kv, head_d), generator=g_cpu, dtype=torch.float32) * 0.5
            ).to(device=device, dtype=torch.bfloat16)

            ref_fp32 = compute_fp32_gqa_decode_reference(q, k_contig, v_contig, sm_scale)

            # Per-tensor symmetric FP8 E4M3 KV scales
            k_amax = float(k_contig.float().abs().max().item())
            v_amax = float(v_contig.float().abs().max().item())
            k_scale = max(k_amax / FP8_E4M3_MAX, 1e-8)
            v_scale = max(v_amax / FP8_E4M3_MAX, 1e-8)

            qo_bytes = 2 * bsz * h_q * head_d * 2  # BF16 Q read + BF16 O write
            kv_bytes_bf16 = 2 * bsz * t_kv * h_kv * head_d * 2
            kv_bytes_fp8 = 2 * bsz * t_kv * h_kv * head_d * 1
            total_bytes_bf16 = kv_bytes_bf16 + qo_bytes
            total_bytes_fp8 = kv_bytes_fp8 + qo_bytes

            # 1) Contiguous BF16 KV baseline via PyTorch SDPA (enable_gqa=True)
            q_sdpa = q.unsqueeze(2).contiguous()  # [B, H_q, 1, d]
            out_sdpa = F.scaled_dot_product_attention(
                q_sdpa, k_contig, v_contig, is_causal=False, enable_gqa=True
            ).squeeze(2)
            sdpa_err, sdpa_cos = accuracy_metrics(out_sdpa, ref_fp32)
            sdpa_ok = (sdpa_err < 1.5e-2) and (sdpa_cos > 0.9999)
            all_ok = all_ok and sdpa_ok
            sdpa_med, sdpa_min, sdpa_max = time_cuda_callable_us(
                lambda: F.scaled_dot_product_attention(
                    q_sdpa, k_contig, v_contig, is_causal=False, enable_gqa=True
                ),
                trials=trials,
            )
            sdpa_bw = total_bytes_bf16 / (sdpa_med * 1e-6) / 1e9
            print(
                f"{bsz:3d} {t_kv:6d} {'contig':>4} | {'PyTorch SDPA Contig (BF16)':<28} | "
                f"{sdpa_med:8.1f} [{sdpa_min:7.1f},{sdpa_max:7.1f}] | "
                f"{sdpa_bw:8.1f} {100.0 * sdpa_bw / B300_HBM_PEAK_GBS:5.1f}% | "
                f"{sdpa_err:9.2e} {sdpa_cos:8.6f} {'PASS' if sdpa_ok else 'FAIL':>6}"
            )

            seq_lens = torch.full((bsz,), t_kv, dtype=torch.int32, device=device)

            # 2) Scattered Paged KV across page_size in {16, 64, 128}
            for page_size in (16, 64, 128):
                pages_per_seq = t_kv // page_size
                active_pages = bsz * pages_per_seq
                # Allocate +12.5% spare physical pages and permute so pages scatter across HBM
                total_pages = max(active_pages + 64, int(active_pages * 1.125))
                perm = torch.randperm(total_pages, generator=g_cpu, dtype=torch.int32).to(device=device)
                block_table = perm[:active_pages].view(bsz, pages_per_seq).contiguous()

                # Verify genuine physical scattering (not contiguous 0..N-1)
                scattered_ok = bool((block_table[:, 1:] - block_table[:, :-1] != 1).any().item())
                all_ok = all_ok and scattered_ok

                # Populate NHD [total_pages, page_size, H_kv, d] BF16 & FP8 E4M3 paged caches
                k_cache_bf16 = torch.zeros(
                    (total_pages, page_size, h_kv, head_d), device=device, dtype=torch.bfloat16
                )
                v_cache_bf16 = torch.zeros(
                    (total_pages, page_size, h_kv, head_d), device=device, dtype=torch.bfloat16
                )
                # k_contig [B, H_kv, T_kv, d] -> [B, pages_per_seq, page_size, H_kv, d]
                k_pages_src = (
                    k_contig.view(bsz, h_kv, pages_per_seq, page_size, head_d)
                    .permute(0, 2, 3, 1, 4)
                    .contiguous()
                )
                v_pages_src = (
                    v_contig.view(bsz, h_kv, pages_per_seq, page_size, head_d)
                    .permute(0, 2, 3, 1, 4)
                    .contiguous()
                )
                flat_bt = block_table.reshape(-1).long()
                k_cache_bf16.index_copy_(0, flat_bt, k_pages_src.view(-1, page_size, h_kv, head_d))
                v_cache_bf16.index_copy_(0, flat_bt, v_pages_src.view(-1, page_size, h_kv, head_d))
                del k_pages_src, v_pages_src

                k_cache_fp8 = (
                    (k_cache_bf16.float() / k_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                )
                v_cache_fp8 = (
                    (v_cache_bf16.float() / v_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                )

                num_splits, kv_per_split, split_pow2 = choose_splitk_config(bsz, h_kv, t_kv, page_size)
                out_triton = torch.empty((bsz, h_q, head_d), device=device, dtype=torch.bfloat16)
                out_part = torch.empty(
                    (bsz, h_q, num_splits, head_d), device=device, dtype=torch.float32
                )
                lse_part = torch.empty((bsz, h_q, num_splits), device=device, dtype=torch.float32)

                # 2a) Triton Split-K PagedAttention (BF16 KV)
                launch_triton_paged_gqa_decode(
                    q,
                    k_cache_bf16,
                    v_cache_bf16,
                    block_table,
                    seq_lens,
                    out_triton,
                    out_part,
                    lse_part,
                    sm_scale=sm_scale,
                    k_scale=1.0,
                    v_scale=1.0,
                    num_splits=num_splits,
                    kv_per_split=kv_per_split,
                    split_pow2=split_pow2,
                )
                bf16_err, bf16_cos = accuracy_metrics(out_triton, ref_fp32)
                bf16_ok = (bf16_err < 1.5e-2) and (bf16_cos > 0.9999)
                all_ok = all_ok and bf16_ok
                bf16_med, bf16_min, bf16_max = time_cuda_callable_us(
                    lambda: launch_triton_paged_gqa_decode(
                        q,
                        k_cache_bf16,
                        v_cache_bf16,
                        block_table,
                        seq_lens,
                        out_triton,
                        out_part,
                        lse_part,
                        sm_scale=sm_scale,
                        k_scale=1.0,
                        v_scale=1.0,
                        num_splits=num_splits,
                        kv_per_split=kv_per_split,
                        split_pow2=split_pow2,
                    ),
                    trials=trials,
                )
                bf16_bw = total_bytes_bf16 / (bf16_med * 1e-6) / 1e9
                print(
                    f"{bsz:3d} {t_kv:6d} {page_size:4d} | {'Triton Split-K Paged (BF16)':<28} | "
                    f"{bf16_med:8.1f} [{bf16_min:7.1f},{bf16_max:7.1f}] | "
                    f"{bf16_bw:8.1f} {100.0 * bf16_bw / B300_HBM_PEAK_GBS:5.1f}% | "
                    f"{bf16_err:9.2e} {bf16_cos:8.6f} {'PASS' if bf16_ok else 'FAIL':>6}"
                )

                # 2b) Triton Split-K PagedAttention (FP8 E4M3 KV + k_scale, v_scale)
                launch_triton_paged_gqa_decode(
                    q,
                    k_cache_fp8,
                    v_cache_fp8,
                    block_table,
                    seq_lens,
                    out_triton,
                    out_part,
                    lse_part,
                    sm_scale=sm_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    num_splits=num_splits,
                    kv_per_split=kv_per_split,
                    split_pow2=split_pow2,
                )
                fp8_err, fp8_cos = accuracy_metrics(out_triton, ref_fp32)
                fp8_ok = (fp8_err < 8.0e-2) and (fp8_cos > 0.9990)
                all_ok = all_ok and fp8_ok
                fp8_med, fp8_min, fp8_max = time_cuda_callable_us(
                    lambda: launch_triton_paged_gqa_decode(
                        q,
                        k_cache_fp8,
                        v_cache_fp8,
                        block_table,
                        seq_lens,
                        out_triton,
                        out_part,
                        lse_part,
                        sm_scale=sm_scale,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        num_splits=num_splits,
                        kv_per_split=kv_per_split,
                        split_pow2=split_pow2,
                    ),
                    trials=trials,
                )
                fp8_bw = total_bytes_fp8 / (fp8_med * 1e-6) / 1e9
                speedup_fp8 = bf16_med / fp8_med
                fp8_label = f"Triton Split-K FP8 ({speedup_fp8:4.2f}x)"
                print(
                    f"{bsz:3d} {t_kv:6d} {page_size:4d} | {fp8_label:<28} | "
                    f"{fp8_med:8.1f} [{fp8_min:7.1f},{fp8_max:7.1f}] | "
                    f"{fp8_bw:8.1f} {100.0 * fp8_bw / B300_HBM_PEAK_GBS:5.1f}% | "
                    f"{fp8_err:9.2e} {fp8_cos:8.6f} {'PASS' if fp8_ok else 'FAIL':>6}"
                )

                # 2c) Optional FlashInfer BatchDecodeWithPagedKVCacheWrapper (BF16 KV)
                if fi_cls is not None and fi_workspace is not None:
                    fi_name = f"FlashInfer ({fi_backend}) BF16"
                    try:
                        indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device=device) * pages_per_seq
                        indices = block_table.reshape(-1).to(torch.int32).contiguous()
                        last_page_len = torch.full((bsz,), page_size, dtype=torch.int32, device=device)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            fi_wrapper = fi_cls(
                                fi_workspace,
                                kv_layout="NHD",
                                backend=fi_backend,
                            )
                            fi_wrapper.plan(
                                indptr,
                                indices,
                                last_page_len,
                                num_qo_heads=h_q,
                                num_kv_heads=h_kv,
                                head_dim=head_d,
                                page_size=page_size,
                                q_data_type=torch.bfloat16,
                                kv_data_type=torch.bfloat16,
                                o_data_type=torch.bfloat16,
                            )
                            out_fi = fi_wrapper.run(q, (k_cache_bf16, v_cache_bf16))
                        fi_err, fi_cos = accuracy_metrics(out_fi, ref_fp32)
                        fi_ok = (fi_err < 2.0e-2) and (fi_cos > 0.9999)
                        all_ok = all_ok and fi_ok
                        fi_med, fi_min, fi_max = time_cuda_callable_us(
                            lambda: fi_wrapper.run(q, (k_cache_bf16, v_cache_bf16)),
                            trials=trials,
                        )
                        fi_bw = total_bytes_bf16 / (fi_med * 1e-6) / 1e9
                        print(
                            f"{bsz:3d} {t_kv:6d} {page_size:4d} | {fi_name:<28} | "
                            f"{fi_med:8.1f} [{fi_min:7.1f},{fi_max:7.1f}] | "
                            f"{fi_bw:8.1f} {100.0 * fi_bw / B300_HBM_PEAK_GBS:5.1f}% | "
                            f"{fi_err:9.2e} {fi_cos:8.6f} {'PASS' if fi_ok else 'FAIL':>6}"
                        )
                    except (ValueError, NotImplementedError, RuntimeError) as exc:
                        short_reason = str(exc).splitlines()[0][:44]
                        print(
                            f"{bsz:3d} {t_kv:6d} {page_size:4d} | {fi_name:<28} | "
                            f"{'SKIP':>8} {'(' + short_reason + ')':<46}"
                        )

                del k_cache_bf16, v_cache_bf16, k_cache_fp8, v_cache_fp8, out_triton, out_part, lse_part

            print("-" * len(header))
            del q, k_contig, v_contig, ref_fp32
            torch.cuda.empty_cache()

    return all_ok


# =============================================================================
# CLI Entrypoint
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chapter 12 B300 Ground Truth: CUDA Graphs + Split-K GQA PagedAttention (BF16/FP8 KV)."
    )
    parser.add_argument(
        "--part",
        choices=("all", "1", "2"),
        default="all",
        help="Run both parts ('all'), only Part 1 ('1', CUDA Graphs), or only Part 2 ('2', PagedAttention).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of timed trials per benchmark configuration (default: 5).",
    )
    parser.add_argument(
        "--flashinfer-backend",
        choices=("cute-dsl", "cutile", "none"),
        default="cute-dsl",
        help="Optional FlashInfer BF16 decode backend in Part 2 (default: cute-dsl).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        print(f"No CUDA GPU detected on this host: {__file__} requires a GPU (verified on B300) -- skipped")
        return 0

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    fi_ver = "unavailable"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import flashinfer

            fi_ver = getattr(flashinfer, "__version__", "unknown")
    except Exception:
        pass

    t_wall0 = time.perf_counter()
    print("=" * 108)
    print("Chapter 12 B300 Inference Ground Truth: CUDA Graphs & GQA PagedAttention (BF16 / FP8 KV)")
    print(
        f"  GPU      : {props.name} (cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, "
        f"{props.total_memory / (1024 ** 3):.1f} GiB HBM)"
    )
    print(
        f"  Software : PyTorch {torch.__version__} (CUDA {torch.version.cuda}), "
        f"Triton {triton.__version__}, FlashInfer {fi_ver}"
    )
    print(f"  Command  : python {os.path.relpath(__file__)}")
    print("=" * 108)

    ok1 = True
    ok2 = True
    if args.part in ("all", "1"):
        ok1 = run_part1_cuda_graphs(device, trials=args.trials)
    if args.part in ("all", "2"):
        ok2 = run_part2_paged_gqa(device, fi_backend=args.flashinfer_backend, trials=args.trials)

    elapsed_s = time.perf_counter() - t_wall0
    print(f"\nTotal benchmark wall time: {elapsed_s:.1f} s")
    if not (ok1 and ok2):
        print("ONE OR MORE CHECKS FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
