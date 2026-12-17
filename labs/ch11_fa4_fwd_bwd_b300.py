#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
[Chapter 11 Lab] FlashAttention-4 (CuTe DSL) vs cuDNN 9.20 SDPA vs Triton on B300
===============================================================================

Companion benchmark and verification suite for Chapter 11 on NVIDIA B300 (SM103,
148 SMs, 126 MiB L2, 268.6 GiB HBM3e), verified against the exact API of
`flash-attn-4==4.0.0b42` (`flash_attn.cute`), `torch==2.13.0+cu130` (cuDNN 9.20),
`triton==3.7.1`, and `nvidia-cutlass-dsl==4.9.0`.

Structure
---------
Part 1 -- Single-head wave starvation vs Multi-head LLM saturation (d=64, 128):
  - Reproduces why Chapter 11's single-head (B=1, H=1, N=8192, d=64) launch
    (<= 128 CTAs on 148 SMs) achieves ~185 TFLOP/s and why unpruned or 1-wave
    causal appears slower in TFLOP/s than non-causal.
  - Sweeps multi-head (B=4, H=32, N in {2048, 4096, 8192, 16384}, d in {64, 128},
    BF16, causal in {False, True}) across:
      * FA4 CuTe DSL (`flash_attn.cute`): `auto` heuristic (reporting 1-CTA vs
        2-CTA, kv_stage, CLC/persistent scheduler, and `ex2_emu_freq`), explicit
        1-CTA vs 2-CTA comparison where valid (`d=128, causal=False`), and an
        SM103 `ex2_emu_freq` override ablation (`0` vs `16, 10, 4, 2`).
      * PyTorch cuDNN 9.20 SDPA (`SDPBackend.CUDNN_ATTENTION`).
      * Multi-head 4D Triton FlashAttention (`@triton.jit`) with causal LPT
        scheduling and loop-bound pruning `hi = tl.minimum(N, (start_m + 1) * BLOCK_M)`.
  - Verifies max abs error of all forward backends against FP32 and cuDNN at N=2048.

Part 2 -- Attention Backward & Determinism Cost on B300 (B=4, H=32, d=128):
  - Measures standalone backward (`_flash_attn_bwd` and `torch.autograd.grad`
    under `SDPBackend.CUDNN_ATTENTION`) and combined `fwd + bwd` wall-clock ms
    and TFLOP/s across N in {2048, 4096, 8192, 16384}, BF16, causal & non-causal:
      * FA4 Backward 2-CTA (`use_2cta_instrs=True`, `deterministic=False`)
      * FA4 Backward 1-CTA (`use_2cta_instrs=False`, `deterministic=False`) --
        testing Chapter 11's 13 MNd/8192 vs 10.5 MNd/8192 SMEM cycle-ratio model.
      * FA4 Backward deterministic (`deterministic=True`) -- measuring exact
        throughput % vs Tri Dao's 85-90% blog figure + bitwise `max|dq1 - dq2| == 0`.
      * cuDNN 9.20 SDPA Backward (`torch.use_deterministic_algorithms(False/True)`).
  - Verifies `dq, dk, dv` accuracy against an FP32 oracle at B=2, H=4, N=512, d=128.

Part 3 -- Single-launch Nsight Compute mode (`--ncu-case`, B-F3-9):
  - `--ncu-case single_head_8k` (B=1, H=1, N=8192, d=128: K+V = 4.00 MiB << 126 MiB L2)
  - `--ncu-case multi_head_8k`  (B=4, H=32, N=8192, d=128: K+V = 512.00 MiB > 126 MiB L2)
  - Prints theoretical minimum HBM bytes (`Q+K+V+O` once) vs uncached K/V re-read
    bytes (`Q+O + (N/Br)*(K+V)`) so `ncu` `dram__bytes_read.sum` and
    `lts__t_bytes.sum` directly prove L2 caching.

How to run
----------
  # Full benchmark & verification (< 5 minutes on 1 B300 GPU):
  python labs/ch11_fa4_fwd_bwd_b300.py

  # Host-only config inspection (safe on CPU login node):
  python labs/ch11_fa4_fwd_bwd_b300.py --dry-configs

  # Nsight Compute DRAM vs L2 byte capture on B300:
  ncu --profile-from-start off \\
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \\
      python labs/ch11_fa4_fwd_bwd_b300.py --ncu-case single_head_8k
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import statistics
import sys
import warnings
from typing import Callable

# Ensure cuBLAS deterministic workspace is configured before any CUDA context init
# so `torch.use_deterministic_algorithms(True)` never fails on workspace checks.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

warnings.filterwarnings("ignore", message=".*LayoutEnum is deprecated.*")

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import triton.language as tl

import cutlass  # noqa: F401  # verified package availability: nvidia-cutlass-dsl
from flash_attn.cute import flash_attn_func
from flash_attn.cute.config import (
    BwdConfig,
    BwdHeuristicInputs,
    FwdConfig,
    FwdHeuristicInputs,
    derive_fwd_config,
    is_2cta_eligible,
    select_bwd_config,
    select_fwd_config,
    validate_bwd_config,
    validate_fwd_config,
)
from flash_attn.cute.interface import (
    _flash_attn_bwd,
    _flash_attn_fwd,
    _get_fwd_config,
)

B300_L2_BYTES = 126 * 1024 * 1024  # 126.00 MiB L2 cache on NVIDIA B300 (SM103)
MIB = float(1024 * 1024)
GIB = float(1024 * 1024 * 1024)


# =============================================================================
# 0. Formatting, FLOPs, Timing, and FA4 Config Builders
# =============================================================================


def fmt_iec_bytes(num_bytes: float) -> str:
    if num_bytes >= GIB:
        return f"{num_bytes / GIB:.3f} GiB ({num_bytes / MIB:.1f} MiB)"
    return f"{num_bytes / MIB:.2f} MiB ({int(round(num_bytes)):,} B)"


def attn_fwd_flops(B: int, H: int, N: int, d: int, causal: bool) -> float:
    return 4.0 * B * H * N * N * d * (0.5 if causal else 1.0)


def bench_ms(
    fn: Callable[[], object],
    warmup: int = 5,
    trials: int = 5,
    reps: int = 10,
) -> tuple[float, float, float]:
    """Return (median_ms, min_ms, max_ms) per call using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples_ms: list[float] = []
    for _ in range(trials):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(reps):
            fn()
        ev_end.record()
        ev_end.synchronize()
        samples_ms.append(ev_start.elapsed_time(ev_end) / reps)
    return statistics.median(samples_ms), min(samples_ms), max(samples_ms)


@contextlib.contextmanager
def deterministic_algorithms_guard(enabled: bool):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(enabled)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev)


def get_fa4_fwd_auto_and_inputs(
    B: int,
    N: int,
    H: int,
    d: int,
    causal: bool,
    dtype: torch.dtype = torch.bfloat16,
    arch: int = 103,
    num_sms: int = 148,
    num_splits: int = 1,
    has_lse: bool = False,
    requires_grad: bool = False,
) -> tuple[FwdConfig, FwdHeuristicInputs]:
    """Build exact host-side (FwdConfig, FwdHeuristicInputs) matching `_flash_attn_fwd`."""
    cfg, inp = _get_fwd_config(
        config=None,
        pack_gqa=None,
        arch=arch,
        num_sms=num_sms,
        dtype=dtype,
        head_dim=d,
        head_dim_v=d,
        num_heads=H,
        num_heads_kv=H,
        batch_size=B,
        total_q=B * N,
        total_k=B * N,
        seqlen_q=N,
        max_seqlen_q=N,
        max_seqlen_k=N,
        has_max_seqlen_q_hint=False,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        scheduler_metadata=None,
        page_size=None,
        block_sparse_tensors=None,
        causal=causal,
        local=False,
        window_size_left=None,
        window_size_right=None,
        has_score_mod=False,
        has_mask_mod=False,
        has_learnable_sink=False,
        has_lse=has_lse,
        tile_mn=None,
        num_splits=num_splits,
        seqlen_k_per_split=None,
        requested_mma_pv_is_rs=None,
        requested_intra_wg_overlap=None,
        disable_scheduler_metadata=False,
        seqlen_k_capacity=N,
        requires_grad=requires_grad,
        has_aux_scalars=False,
        mxfp8_path=None,
        mla=None,
    )
    assert isinstance(cfg, FwdConfig)
    assert isinstance(inp, FwdHeuristicInputs)
    return cfg, inp


def build_fa4_fwd_1cta_config(inp: FwdHeuristicInputs) -> FwdConfig:
    """Select and validate a 1-CTA FwdConfig (`use_2cta_instrs=False`) for `inp`."""
    cfg_1cta = select_fwd_config(inp._replace(disable_2cta=True))
    validate_fwd_config(cfg_1cta, inp)
    assert not cfg_1cta.use_2cta_instrs
    return cfg_1cta


def build_fa4_fwd_ex2_config(
    base_cfg: FwdConfig,
    inp: FwdHeuristicInputs,
    ex2_emu_freq: int,
    ex2_emu_start_frg: int,
) -> FwdConfig:
    """Override SM100/SM103 softmax polynomial exp2 emulation on top of `base_cfg`."""
    cfg = derive_fwd_config(
        base_cfg,
        inp,
        ex2_emu_freq=ex2_emu_freq,
        ex2_emu_start_frg=ex2_emu_start_frg,
    )
    validate_fwd_config(cfg, inp)
    return cfg


def ex2_emulated_fraction(ex2_emu_freq: int, ex2_emu_start_frg: int, tile_n: int = 128) -> float:
    """Exact fraction of softmax row elements using `utils.ex2_emulation_2` (`softmax.py:489-510`)."""
    if ex2_emu_freq == 0:
        return 0.0
    frg_tile = 32
    ex2_emu_res = 4
    frg_cnt = tile_n // frg_tile
    emu_elems = 0
    for j in range(frg_cnt):
        for k in range(0, frg_tile, 2):
            use_hw = (
                (k % ex2_emu_freq < ex2_emu_freq - ex2_emu_res)
                or (j >= frg_cnt - 1)
                or (j < ex2_emu_start_frg)
            )
            if not use_hw:
                emu_elems += 2
    return emu_elems / float(tile_n)


def build_fa4_bwd_config(
    B: int,
    N: int,
    H: int,
    d: int,
    causal: bool,
    deterministic: bool,
    use_2cta: bool,
    dtype: torch.dtype = torch.bfloat16,
    arch: int = 103,
    num_sms: int = 148,
) -> tuple[BwdConfig, BwdHeuristicInputs]:
    """Build and validate explicit 1-CTA or 2-CTA `BwdConfig` matching `_flash_attn_bwd`."""
    inp = BwdHeuristicInputs(
        device_arch=arch,
        head_dim=d,
        head_dim_v=d,
        num_heads=H,
        num_heads_kv=H,
        dtype=str(dtype),
        num_sms=num_sms,
        batch_size=B,
        max_seqlen_q=N,
        max_seqlen_k=N,
        total_q=B * N,
        total_k=B * N,
        has_cu_seqlens=False,
        causal=causal,
        local=False,
        deterministic=deterministic,
    )
    cfg = select_bwd_config(inp if use_2cta else inp._replace(disable_2cta=True))
    validate_bwd_config(cfg, inp)
    assert cfg.use_2cta_instrs == use_2cta
    return cfg, inp


def fmt_fwd_cfg_short(cfg: FwdConfig) -> str:
    cta = "2CTA" if cfg.use_2cta_instrs else "1CTA"
    sched = "CLC" if cfg.use_clc_scheduler else ("pers" if cfg.is_static_persistent else "1tile")
    return (
        f"{cta} m{cfg.tile_m}n{cfg.tile_n} q{cfg.q_stage}kv{cfg.kv_stage} "
        f"sp{cfg.num_splits} {sched} ex2={cfg.ex2_emu_freq}"
    )


class _FA4ExplicitAutograd(torch.autograd.Function):
    """Autograd wrapper matching `FlashAttnFunc` while forwarding explicit `BwdConfig`."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        deterministic: bool,
        fwd_cfg: FwdConfig | None,
        bwd_cfg: BwdConfig | None,
    ) -> torch.Tensor:
        out, lse, _, _, _ = _flash_attn_fwd(
            q,
            k,
            v,
            causal=causal,
            return_lse=True,
            config=fwd_cfg,
        )
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.deterministic = deterministic
        ctx.bwd_cfg = bwd_cfg
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _flash_attn_bwd(
            q,
            k,
            v,
            out,
            dout,
            lse,
            causal=ctx.causal,
            deterministic=ctx.deterministic,
            config=ctx.bwd_cfg,
        )
        return dq, dk, dv, None, None, None, None


# =============================================================================
# 1. Triton Kernels: Chapter 11 Single-Head Baseline + Multi-Head 4D Pruned FA2
# =============================================================================


@triton.jit
def _ch11_single_head_kernel(
    Q,
    K,
    V,
    O,
    stride_m,
    N,
    scale,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    PRUNE_CAUSAL_LOOP: tl.constexpr,
):
    """Single-head (N, d) kernel from Ch11 Section 2/11 (`BM=64, BN=64`).

    With `PRUNE_CAUSAL_LOOP=False`, reproduces why applying a causal `tl.where`
    mask over the full `range(0, N, BN)` loop makes causal slower than non-causal.
    With `PRUNE_CAUSAL_LOOP=True`, shows that on a single head (`N/BM = 128 <= 148`
    SMs = 1 wave), CTA 127 still executes all 128 KV tiles while 147 SMs wait!
    """
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_m[:, None] * stride_m + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    hi = tl.minimum(N, (pid + 1) * BM) if (IS_CAUSAL and PRUNE_CAUSAL_LOOP) else N
    for start in range(0, hi, BN):
        offs_n = start + tl.arange(0, BN)
        k = tl.load(K + offs_n[None, :] * stride_m + offs_d[:, None], mask=offs_n[None, :] < N, other=0.0)
        v = tl.load(V + offs_n[:, None] * stride_m + offs_d[None, :], mask=offs_n[:, None] < N, other=0.0)
        s = tl.dot(q, k) * scale
        if IS_CAUSAL:
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))
        s = tl.where(offs_n[None, :] < N, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    tl.store(
        O + offs_m[:, None] * stride_m + offs_d[None, :],
        (acc / l_safe[:, None]).to(O.dtype.element_ty),
        mask=offs_m[:, None] < N,
    )


def run_ch11_single_head_triton(
    q_bhnd: torch.Tensor,
    k_bhnd: torch.Tensor,
    v_bhnd: torch.Tensor,
    causal: bool,
    prune_causal_loop: bool,
    out: torch.Tensor | None = None,
    BM: int = 64,
    BN: int = 64,
) -> torch.Tensor:
    assert q_bhnd.shape[:2] == (1, 1)
    N, d = q_bhnd.shape[2], q_bhnd.shape[3]
    q2, k2, v2 = q_bhnd[0, 0], k_bhnd[0, 0], v_bhnd[0, 0]
    o = torch.empty_like(q_bhnd) if out is None else out
    grid = (triton.cdiv(N, BM),)
    _ch11_single_head_kernel[grid](
        q2,
        k2,
        v2,
        o[0, 0],
        q2.stride(0),
        N,
        1.0 / math.sqrt(d),
        D=d,
        BM=BM,
        BN=BN,
        IS_CAUSAL=causal,
        PRUNE_CAUSAL_LOOP=prune_causal_loop,
    )
    return o


@triton.jit
def _triton_fa_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K_head,
    V_head,
    stride_kn,
    stride_vn,
    offs_m,
    offs_d,
    lo,
    hi,
    N,
    qk_scale_log2,
    BLOCK_N: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    EVEN_MN: tl.constexpr,
):
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        if EVEN_MN:
            k = tl.load(K_head + offs_n[None, :] * stride_kn + offs_d[:, None])
        else:
            k = tl.load(
                K_head + offs_n[None, :] * stride_kn + offs_d[:, None],
                mask=offs_n[None, :] < N,
                other=0.0,
            )
        s = tl.dot(q, k) * qk_scale_log2
        if MASK_CAUSAL:
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))
        if not EVEN_MN:
            s = tl.where(offs_n[None, :] < N, s, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if EVEN_MN:
            v = tl.load(V_head + offs_n[:, None] * stride_vn + offs_d[None, :])
        else:
            v = tl.load(
                V_head + offs_n[:, None] * stride_vn + offs_d[None, :],
                mask=offs_n[:, None] < N,
                other=0.0,
            )
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij
    return acc, l_i, m_i


@triton.jit
def _triton_fa_fwd_4d(
    Q,
    K,
    V,
    O,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_om,
    H,
    N,
    qk_scale_log2,
    HEAD_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_MN: tl.constexpr,
):
    """Multi-head 4D FlashAttention-2 forward over `(B, H, N, d)`.

    - Grid `(cdiv(N, BLOCK_M), B * H)`: CTAs of the same `(b, h)` launch together
      so active heads share K and V in B300's 126 MiB L2 cache.
    - Causal LPT (`start_m` reversed) launches the longest bottom-of-triangle Q
      blocks first so wave tail stragglers execute 1 KV block instead of `N/BN`.
    - Causal loop-bound pruning `hi = tl.minimum(N, (start_m + 1) * BLOCK_M)`
      skips the upper triangle completely, splitting `[0, start_m * BLOCK_M)`
      (unmasked) and `[start_m * BLOCK_M, hi)` (diagonal masked).
    """
    raw_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    num_m_blocks = tl.cdiv(N, BLOCK_M)
    start_m = (num_m_blocks - 1 - raw_m) if IS_CAUSAL else raw_m

    off_b = pid_bh // H
    off_h = pid_bh % H

    Q_head = Q + off_b.to(tl.int64) * stride_qb + off_h.to(tl.int64) * stride_qh
    K_head = K + off_b.to(tl.int64) * stride_kb + off_h.to(tl.int64) * stride_kh
    V_head = V + off_b.to(tl.int64) * stride_vb + off_h.to(tl.int64) * stride_vh
    O_head = O + off_b.to(tl.int64) * stride_ob + off_h.to(tl.int64) * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_D)
    if EVEN_MN:
        q = tl.load(Q_head + offs_m[:, None] * stride_qm + offs_d[None, :])
    else:
        q = tl.load(
            Q_head + offs_m[:, None] * stride_qm + offs_d[None, :],
            mask=offs_m[:, None] < N,
            other=0.0,
        )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)

    if not IS_CAUSAL:
        acc, l_i, m_i = _triton_fa_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            K_head,
            V_head,
            stride_kn,
            stride_vn,
            offs_m,
            offs_d,
            0,
            N,
            N,
            qk_scale_log2,
            BLOCK_N=BLOCK_N,
            MASK_CAUSAL=False,
            EVEN_MN=EVEN_MN,
        )
    else:
        lo_diag = start_m * BLOCK_M
        hi = tl.minimum(N, (start_m + 1) * BLOCK_M)
        acc, l_i, m_i = _triton_fa_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            K_head,
            V_head,
            stride_kn,
            stride_vn,
            offs_m,
            offs_d,
            0,
            lo_diag,
            N,
            qk_scale_log2,
            BLOCK_N=BLOCK_N,
            MASK_CAUSAL=False,
            EVEN_MN=EVEN_MN,
        )
        acc, l_i, m_i = _triton_fa_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            K_head,
            V_head,
            stride_kn,
            stride_vn,
            offs_m,
            offs_d,
            lo_diag,
            hi,
            N,
            qk_scale_log2,
            BLOCK_N=BLOCK_N,
            MASK_CAUSAL=True,
            EVEN_MN=EVEN_MN,
        )

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out_tile = (acc / l_safe[:, None]).to(O.dtype.element_ty)
    if EVEN_MN:
        tl.store(O_head + offs_m[:, None] * stride_om + offs_d[None, :], out_tile)
    else:
        tl.store(
            O_head + offs_m[:, None] * stride_om + offs_d[None, :],
            out_tile,
            mask=offs_m[:, None] < N,
        )


def triton_flash_fwd_4d(
    q_bhnd: torch.Tensor,
    k_bhnd: torch.Tensor,
    v_bhnd: torch.Tensor,
    causal: bool = False,
    out: torch.Tensor | None = None,
    BLOCK_M: int = 128,
    BLOCK_N: int = 64,
) -> torch.Tensor:
    """Launch 4D Triton FlashAttention over `(B, H, N, d)` with `stride(-1) == 1`."""
    assert q_bhnd.ndim == 4 and q_bhnd.stride(-1) == 1
    assert k_bhnd.shape == q_bhnd.shape and v_bhnd.shape == q_bhnd.shape
    B, H, N, d = q_bhnd.shape
    assert d in (64, 128), f"Expected d in {{64, 128}}, got {d}"
    o = torch.empty_like(q_bhnd) if out is None else out
    even_mn = (N % BLOCK_M == 0) and (N % BLOCK_N == 0)
    qk_scale_log2 = (1.0 / math.sqrt(d)) * 1.4426950408889634
    num_warps = 8 if d == 128 else 4
    num_stages = 3
    grid = (triton.cdiv(N, BLOCK_M), B * H)
    _triton_fa_fwd_4d[grid](
        q_bhnd,
        k_bhnd,
        v_bhnd,
        o,
        q_bhnd.stride(0),
        q_bhnd.stride(1),
        q_bhnd.stride(2),
        k_bhnd.stride(0),
        k_bhnd.stride(1),
        k_bhnd.stride(2),
        v_bhnd.stride(0),
        v_bhnd.stride(1),
        v_bhnd.stride(2),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        H,
        N,
        qk_scale_log2,
        HEAD_D=d,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_CAUSAL=causal,
        EVEN_MN=even_mn,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o


# =============================================================================
# 2. Exact FP32 Reference Implementations (Forward & Backward)
# =============================================================================


@torch.no_grad()
def reference_attn_fwd_fp32(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    causal: bool,
) -> torch.Tensor:
    """Exact FP32 attention reference in BSHD layout `(B, N, H, d)`, batched slice by slice."""
    B, N, H, d = q_bshd.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q_bshd, dtype=torch.float32)
    causal_mask = (
        torch.tril(torch.ones((N, N), device=q_bshd.device, dtype=torch.bool))
        if causal
        else None
    )
    for b in range(B):
        qf = q_bshd[b].permute(1, 0, 2).float()  # (H, N, d)
        kf = k_bshd[b].permute(1, 0, 2).float()
        vf = v_bshd[b].permute(1, 0, 2).float()
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # (H, N, N)
        if causal_mask is not None:
            scores = scores.masked_fill(~causal_mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.matmul(probs, vf).permute(1, 0, 2)
    return out


def reference_attn_fwd_bwd_fp32(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    dout_bshd: torch.Tensor,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 forward + backward oracle returning `(out, dq, dk, dv)` in FP32 BSHD."""
    qf = q_bshd.detach().float().requires_grad_(True)
    kf = k_bshd.detach().float().requires_grad_(True)
    vf = v_bshd.detach().float().requires_grad_(True)
    N, d = qf.shape[1], qf.shape[3]
    scale = 1.0 / math.sqrt(d)
    scores = torch.einsum("bthd,bshd->bhts", qf * scale, kf)
    if causal:
        mask = torch.tril(torch.ones((N, N), device=qf.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhts,bshd->bthd", probs, vf)
    dq, dk, dv = torch.autograd.grad(out, (qf, kf, vf), dout_bshd.float())
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


# =============================================================================
# 3. Host-Only Config Verification Summary (Safe on CPU Login Node)
# =============================================================================


def print_verified_fa4_config_summary(arch: int = 103, num_sms: int = 148) -> None:
    print("=" * 98)
    print(
        f"[Host Config Audit] flash-attn-4 (flash_attn.cute) selector for SM{arch} "
        f"({num_sms} SMs, BF16)"
    )
    print("=" * 98)
    print("Forward `select_fwd_config` decisions (`num_splits=1` default vs `num_splits=0` auto-SplitKV):")
    for B, H, N, d, splits in [
        (1, 1, 8192, 64, 1),
        (1, 1, 8192, 64, 0),
        (4, 32, 8192, 64, 1),
        (4, 32, 8192, 128, 1),
    ]:
        for causal in (False, True):
            cfg, inp = get_fa4_fwd_auto_and_inputs(
                B, N, H, d, causal=causal, arch=arch, num_sms=num_sms, num_splits=splits
            )
            elig_2cta = is_2cta_eligible(
                inp, tile_m=cfg.tile_m, q_stage=cfg.q_stage, num_splits=cfg.num_splits
            )
            print(
                f"  B={B:<2d} H={H:<2d} N={N:<5d} d={d:<3d} causal={str(causal):<5s} "
                f"req_splits={splits}: {fmt_fwd_cfg_short(cfg)} | 2cta_eligible={elig_2cta} "
                f"| regs={cfg.registers}"
            )
    print("\nBackward `select_bwd_config` decisions (`B=4, H=32, N=8192, d=128`, 2-CTA vs 1-CTA):")
    for causal in (False, True):
        for det in (False, True):
            cfg_2cta, _ = build_fa4_bwd_config(
                4, 8192, 32, 128, causal=causal, deterministic=det, use_2cta=True, arch=arch, num_sms=num_sms
            )
            cfg_1cta, _ = build_fa4_bwd_config(
                4, 8192, 32, 128, causal=causal, deterministic=det, use_2cta=False, arch=arch, num_sms=num_sms
            )
            print(
                f"  causal={str(causal):<5s} det={str(det):<5s}: "
                f"auto=2CTA(cluster={cfg_2cta.cluster_size}, Q_stg={cfg_2cta.num_stages_Q}, spt={cfg_2cta.spt}, regs={cfg_2cta.registers}) | "
                f"override=1CTA(cluster={cfg_1cta.cluster_size}, Q_stg={cfg_1cta.num_stages_Q}, spt={cfg_1cta.spt})"
            )


# =============================================================================
# 4. Part 1 -- Single-Head Wave Starvation vs Multi-Head LLM Saturation
# =============================================================================


@torch.no_grad()
def run_part1(arch: int, num_sms: int, warmup: int, trials: int, reps: int, reps_16k: int) -> bool:
    ok = True
    print("\n" + "=" * 98)
    print("PART 1 -- Single-Head Wave Starvation vs Multi-Head LLM Saturation (d=64 & d=128)")
    print("=" * 98)

    # -------------------------------------------------------------------------
    # Part 1A: Numerical accuracy check at B=4, H=32, N=2048 (BF16)
    # -------------------------------------------------------------------------
    print("\n[Part 1A] Forward numerical verification at B=4, H=32, N=2048 (BF16 vs FP32 & cuDNN):")
    torch.manual_seed(42)
    B_chk, H_chk, N_chk = 4, 32, 2048
    tol_bf16 = 2.0e-2
    for d in (64, 128):
        q = torch.randn(B_chk, N_chk, H_chk, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B_chk, N_chk, H_chk, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B_chk, N_chk, H_chk, d, device="cuda", dtype=torch.bfloat16)
        q_bh = q.transpose(1, 2).contiguous()
        k_bh = k.transpose(1, 2).contiguous()
        v_bh = v.transpose(1, 2).contiguous()

        for causal in (False, True):
            ref_fp32 = reference_attn_fwd_fp32(q, k, v, causal=causal)
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                o_cudnn_bh = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=causal)
            o_cudnn = o_cudnn_bh.transpose(1, 2)

            # Verify public `flash_attn_func` 2-tuple `(out, lse)` matches `_flash_attn_fwd` 5-tuple
            o_pub, lse_pub = flash_attn_func(q, k, v, causal=causal, return_lse=False)
            assert lse_pub is None
            o_fa4, _, _, _, _ = _flash_attn_fwd(q, k, v, causal=causal, return_lse=False)
            pub_diff = (o_pub.float() - o_fa4.float()).abs().max().item()

            o_tri_bh = triton_flash_fwd_4d(q_bh, k_bh, v_bh, causal=causal)
            o_tri = o_tri_bh.transpose(1, 2)

            auto_cfg, inp = get_fa4_fwd_auto_and_inputs(
                B_chk, N_chk, H_chk, d, causal=causal, arch=arch, num_sms=num_sms
            )
            cfg_ex2 = build_fa4_fwd_ex2_config(auto_cfg, inp, ex2_emu_freq=4, ex2_emu_start_frg=0)
            o_ex2, _, _, _, _ = _flash_attn_fwd(q, k, v, causal=causal, return_lse=False, config=cfg_ex2)

            errs = {
                "FA4-auto": (
                    (o_fa4.float() - ref_fp32).abs().max().item(),
                    (o_fa4.float() - o_cudnn.float()).abs().max().item(),
                ),
                "FA4-ex2(f=4)": (
                    (o_ex2.float() - ref_fp32).abs().max().item(),
                    (o_ex2.float() - o_cudnn.float()).abs().max().item(),
                ),
                "cuDNN-9.20": (
                    (o_cudnn.float() - ref_fp32).abs().max().item(),
                    0.0,
                ),
                "Triton-4D": (
                    (o_tri.float() - ref_fp32).abs().max().item(),
                    (o_tri.float() - o_cudnn.float()).abs().max().item(),
                ),
            }
            if auto_cfg.use_2cta_instrs:
                cfg_1cta = build_fa4_fwd_1cta_config(inp)
                o_1cta, _, _, _, _ = _flash_attn_fwd(
                    q, k, v, causal=causal, return_lse=False, config=cfg_1cta
                )
                errs["FA4-1CTA"] = (
                    (o_1cta.float() - ref_fp32).abs().max().item(),
                    (o_1cta.float() - o_cudnn.float()).abs().max().item(),
                )

            case_ok = pub_diff == 0.0 and all(
                e_fp32 < tol_bf16 and e_cd < tol_bf16 for e_fp32, e_cd in errs.values()
            )
            ok &= case_ok
            summary = " | ".join(
                f"{name}: fp32={ef:.2e}, cudnn={ec:.2e}" for name, (ef, ec) in errs.items()
            )
            print(
                f"  d={d:<3d} causal={str(causal):<5s} [pub==_fwd diff={pub_diff:.1e}] "
                f"{summary} -> {'PASS' if case_ok else 'FAIL'}"
            )
        del q, k, v, q_bh, k_bh, v_bh

    # -------------------------------------------------------------------------
    # Part 1B: Single-head (B=1, H=1, N=8192, d=64) wave starvation reproduction
    # -------------------------------------------------------------------------
    print(
        f"\n[Part 1B] Single-head wave starvation (B=1, H=1, N=8192, d=64 on {num_sms} SMs):"
    )
    print(
        "  Why Ch11's single-head launch gets ~185 TFLOP/s and causal looks slower:\n"
        "  (1) Grid has <= 128 CTAs on 148 SMs (< 1 full wave: at least 20 SMs sit idle).\n"
        "  (2) Without causal loop-bound pruning, every CTA still runs all 128 KV tiles + mask.\n"
        "  (3) Even WITH causal loop pruning, 128 CTAs run in a single wave, so wall-clock time is\n"
        "      pinned by the bottom-row CTA (128 KV tiles) while 147 SMs wait with empty queues!"
    )
    B1, H1, N1, d1 = 1, 1, 8192, 64
    for dt_name, dt in (("FP16 (Ch11 table)", torch.float16), ("BF16", torch.bfloat16)):
        q1 = torch.randn(B1, N1, H1, d1, device="cuda", dtype=dt)
        k1 = torch.randn(B1, N1, H1, d1, device="cuda", dtype=dt)
        v1 = torch.randn(B1, N1, H1, d1, device="cuda", dtype=dt)
        o1 = torch.empty_like(q1)
        q1_bh = q1.transpose(1, 2).contiguous()
        k1_bh = k1.transpose(1, 2).contiguous()
        v1_bh = v1.transpose(1, 2).contiguous()
        o1_bh = torch.empty_like(q1_bh)
        print(f"  --- {dt_name}: (B=1, H=1, N=8192, d=64) ---")
        print(
            f"  {'Backend / Variant':<34s} {'CTAs':>6s} {'non-causal us (TFLOP/s)':>26s} "
            f"{'causal us (TFLOP/s)':>24s} {'nc/causal time':>15s}"
        )
        f_nc = attn_fwd_flops(B1, H1, N1, d1, causal=False)
        f_ca = attn_fwd_flops(B1, H1, N1, d1, causal=True)

        variants = [
            (
                "Ch11 Triton BM=64 (unpruned loop)",
                "128",
                lambda: run_ch11_single_head_triton(
                    q1_bh, k1_bh, v1_bh, causal=False, prune_causal_loop=False, out=o1_bh
                ),
                lambda: run_ch11_single_head_triton(
                    q1_bh, k1_bh, v1_bh, causal=True, prune_causal_loop=False, out=o1_bh
                ),
            ),
            (
                "Ch11 Triton BM=64 (pruned loop)",
                "128",
                lambda: run_ch11_single_head_triton(
                    q1_bh, k1_bh, v1_bh, causal=False, prune_causal_loop=True, out=o1_bh
                ),
                lambda: run_ch11_single_head_triton(
                    q1_bh, k1_bh, v1_bh, causal=True, prune_causal_loop=True, out=o1_bh
                ),
            ),
            (
                "Triton 4D BM=128 (pruned + LPT)",
                "64",
                lambda: triton_flash_fwd_4d(q1_bh, k1_bh, v1_bh, causal=False, out=o1_bh),
                lambda: triton_flash_fwd_4d(q1_bh, k1_bh, v1_bh, causal=True, out=o1_bh),
            ),
            (
                "FA4 CuTe (num_splits=1 default)",
                "32",
                lambda: _flash_attn_fwd(q1, k1, v1, causal=False, num_splits=1, out=o1),
                lambda: _flash_attn_fwd(q1, k1, v1, causal=True, num_splits=1, out=o1),
            ),
            (
                "FA4 CuTe (num_splits=0 SplitKV=4)",
                "128",
                lambda: _flash_attn_fwd(q1, k1, v1, causal=False, num_splits=0, out=o1),
                lambda: _flash_attn_fwd(q1, k1, v1, causal=True, num_splits=0, out=o1),
            ),
            (
                "cuDNN 9.20 SDPA",
                "auto",
                lambda: _run_cudnn_fwd(q1_bh, k1_bh, v1_bh, causal=False),
                lambda: _run_cudnn_fwd(q1_bh, k1_bh, v1_bh, causal=True),
            ),
        ]
        for label, ctas_str, fn_nc, fn_ca in variants:
            ms_nc, _, _ = bench_ms(fn_nc, warmup=warmup, trials=trials, reps=reps)
            ms_ca, _, _ = bench_ms(fn_ca, warmup=warmup, trials=trials, reps=reps)
            tf_nc = f_nc / (ms_nc * 1e-3) / 1e12
            tf_ca = f_ca / (ms_ca * 1e-3) / 1e12
            print(
                f"  {label:<34s} {ctas_str:>6s} "
                f"{ms_nc * 1e3:>9.1f} us ({tf_nc:>6.1f})   "
                f"{ms_ca * 1e3:>9.1f} us ({tf_ca:>6.1f}) "
                f"{ms_nc / ms_ca:>13.2f}x"
            )
        del q1, k1, v1, o1, q1_bh, k1_bh, v1_bh, o1_bh

    # -------------------------------------------------------------------------
    # Part 1C: Multi-head LLM saturation sweep (B=4, H=32, N in {2048..16384})
    # -------------------------------------------------------------------------
    B, H = 4, 32
    seqlens = (2048, 4096, 8192, 16384)
    print(
        f"\n[Part 1C] Multi-head LLM forward saturation (B={B}, H={H}, BF16, {B * H} head streams):"
    )
    print(
        "  Note on FA4 forward 2-CTA eligibility (`config.is_2cta_eligible`):\n"
        "    - Supported for d=128, causal=False (`FA4-auto` selects 2-CTA, kv_stage=6; explicit 1-CTA\n"
        "      uses kv_stage=3).\n"
        "    - Disallowed by `validate_fwd_config` for d=64 (any causal) and d=128 with causal=True."
    )
    header = (
        f"  {'d':>3s} {'N':>5s} {'causal':<6s} | {'FA4-auto cfg':<33s} "
        f"{'FA4-auto ms (TFLOP/s)':>22s} {'FA4-1CTA ms (TFLOP/s)':>22s} "
        f"{'cuDNN ms (TFLOP/s)':>20s} {'Triton ms (TFLOP/s)':>21s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    triton_nc_ms: dict[tuple[int, int], float] = {}
    triton_ca_ms: dict[tuple[int, int], float] = {}

    for d in (64, 128):
        for N in seqlens:
            cur_reps = reps_16k if N >= 16384 else reps
            q = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            o_buf = torch.empty_like(q)
            q_bh = q.transpose(1, 2).contiguous()
            k_bh = k.transpose(1, 2).contiguous()
            v_bh = v.transpose(1, 2).contiguous()
            o_bh = torch.empty_like(q_bh)

            for causal in (False, True):
                flops = attn_fwd_flops(B, H, N, d, causal=causal)
                auto_cfg, inp = get_fa4_fwd_auto_and_inputs(
                    B, N, H, d, causal=causal, arch=arch, num_sms=num_sms
                )
                ms_fa4, _, _ = bench_ms(
                    lambda: _flash_attn_fwd(q, k, v, causal=causal, out=o_buf),
                    warmup=warmup,
                    trials=trials,
                    reps=cur_reps,
                )
                tf_fa4 = flops / (ms_fa4 * 1e-3) / 1e12

                if auto_cfg.use_2cta_instrs:
                    cfg_1cta = build_fa4_fwd_1cta_config(inp)
                    ms_1cta, _, _ = bench_ms(
                        lambda: _flash_attn_fwd(
                            q, k, v, causal=causal, out=o_buf, config=cfg_1cta
                        ),
                        warmup=warmup,
                        trials=trials,
                        reps=cur_reps,
                    )
                    tf_1cta = flops / (ms_1cta * 1e-3) / 1e12
                    s_1cta = f"{ms_1cta:>7.3f} ({tf_1cta:>7.1f})"
                else:
                    # Verify 2-CTA is indeed rejected when auto picked 1-CTA
                    assert not is_2cta_eligible(
                        inp,
                        tile_m=auto_cfg.tile_m,
                        q_stage=auto_cfg.q_stage,
                        num_splits=auto_cfg.num_splits,
                    )
                    s_1cta = "  (auto is 1CTA)      "

                ms_cd, _, _ = bench_ms(
                    lambda: _run_cudnn_fwd(q_bh, k_bh, v_bh, causal=causal),
                    warmup=warmup,
                    trials=trials,
                    reps=cur_reps,
                )
                tf_cd = flops / (ms_cd * 1e-3) / 1e12

                ms_tr, _, _ = bench_ms(
                    lambda: triton_flash_fwd_4d(q_bh, k_bh, v_bh, causal=causal, out=o_bh),
                    warmup=warmup,
                    trials=trials,
                    reps=cur_reps,
                )
                tf_tr = flops / (ms_tr * 1e-3) / 1e12
                if causal:
                    triton_ca_ms[(d, N)] = ms_tr
                else:
                    triton_nc_ms[(d, N)] = ms_tr

                print(
                    f"  {d:>3d} {N:>5d} {str(causal):<6s} | {fmt_fwd_cfg_short(auto_cfg):<33s} "
                    f"{ms_fa4:>7.3f} ({tf_fa4:>7.1f})     {s_1cta:<22s} "
                    f"{ms_cd:>7.3f} ({tf_cd:>7.1f})   {ms_tr:>7.3f} ({tf_tr:>7.1f})"
                )
            del q, k, v, o_buf, q_bh, k_bh, v_bh, o_bh

    print("  Triton 4D wall-clock causal speedup (`ms_noncausal / ms_causal`):")
    for d in (64, 128):
        ratios = ", ".join(
            f"N={N}: {triton_nc_ms[(d, N)] / triton_ca_ms[(d, N)]:.2f}x" for N in seqlens
        )
        print(f"    d={d:<3d} -> {ratios}")

    # -------------------------------------------------------------------------
    # Part 1D: SM103 `ex2_emu_freq` override ablation (B=4, H=32, N=8192)
    # -------------------------------------------------------------------------
    print(
        "\n[Part 1D] SM103 `ex2_emu_freq` override ablation (B=4, H=32, N=8192, BF16):\n"
        "  `flash_fwd_sm100.py` (lines 300-301, 3144-3150) honors explicit `FwdConfig.ex2_emu_freq`\n"
        "  on SM103 via `derive_fwd_config`, while `SM100_TUNING` defaults SM103 to `ex2_emu_freq=0`\n"
        "  because SM103 has fast native `MUFU.EX2` (plus `tcgen05.ld.red` hardware row-max)."
    )
    N_ex2 = 8192
    ex2_cases = [
        (0, 0, "SM103 default (100% MUFU.EX2)"),
        (16, 1, "B200 causal tune (12.5% poly)"),
        (10, 1, "B200 non-causal tune (18.8% poly)"),
        (4, 0, "Aggressive f=4,s=0 (75.0% poly)"),
        (2, 0, "Aggressive f=2,s=0 (75.0% poly)"),
    ]
    for d in (64, 128):
        q = torch.randn(B, N_ex2, H, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, N_ex2, H, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, N_ex2, H, d, device="cuda", dtype=torch.bfloat16)
        o_ref = torch.empty_like(q)
        o_cur = torch.empty_like(q)
        for causal in (False, True):
            flops = attn_fwd_flops(B, H, N_ex2, d, causal=causal)
            base_cfg, inp = get_fa4_fwd_auto_and_inputs(
                B, N_ex2, H, d, causal=causal, arch=arch, num_sms=num_sms
            )
            _flash_attn_fwd(q, k, v, causal=causal, out=o_ref, config=base_cfg)
            ms_base = None
            print(f"  --- d={d}, causal={causal} ({fmt_fwd_cfg_short(base_cfg)}) ---")
            for freq, start_frg, desc in ex2_cases:
                cfg_e = build_fa4_fwd_ex2_config(base_cfg, inp, freq, start_frg)
                _flash_attn_fwd(q, k, v, causal=causal, out=o_cur, config=cfg_e)
                max_diff = (o_cur.float() - o_ref.float()).abs().max().item()
                ms_e, _, _ = bench_ms(
                    lambda: _flash_attn_fwd(q, k, v, causal=causal, out=o_cur, config=cfg_e),
                    warmup=warmup,
                    trials=trials,
                    reps=reps,
                )
                if ms_base is None:
                    ms_base = ms_e
                tf_e = flops / (ms_e * 1e-3) / 1e12
                emu_pct = 100.0 * ex2_emulated_fraction(freq, start_frg, cfg_e.tile_n)
                ok &= max_diff < 2.0e-2
                print(
                    f"    freq={freq:<2d} start_frg={start_frg} ({emu_pct:>4.1f}% FMA, {desc:<33s}): "
                    f"{ms_e:>6.3f} ms  {tf_e:>7.1f} TFLOP/s  ({ms_base / ms_e:>5.3f}x vs freq=0)  "
                    f"max|O-O_f0|={max_diff:.2e}"
                )
        del q, k, v, o_ref, o_cur

    return ok


def _run_cudnn_fwd(
    q_bh: torch.Tensor, k_bh: torch.Tensor, v_bh: torch.Tensor, causal: bool
) -> torch.Tensor:
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        return F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=causal)


# =============================================================================
# 5. Part 2 -- Attention Backward & Determinism Cost on B300
# =============================================================================


def run_part2(arch: int, num_sms: int, warmup: int, trials: int, reps: int, reps_16k: int) -> bool:
    ok = True
    print("\n" + "=" * 98)
    print("PART 2 -- Attention Backward & Determinism Cost on B300 (B=4, H=32, d=128, BF16)")
    print("=" * 98)
    print(
        "  Chapter 11 SMEM bottleneck model for backward (M=N=d=128, 5 MMAs => T_MMA = 2560 cyc/tile):\n"
        "    - 1-CTA: T_smem = 13   * MNd / 8192 = 3328 cyc/tile (1.30x T_MMA)\n"
        "    - 2-CTA: T_smem = 10.5 * MNd / 8192 = 2688 cyc/tile (1.05x T_MMA) -> 13/10.5 = 1.238x ratio\n"
        "  Determinism reference: Tri Dao's FA4 blog reports ~85-90% of non-deterministic throughput."
    )

    # -------------------------------------------------------------------------
    # Part 2A: Numerical accuracy + bitwise determinism at B=2, H=4, N=512, d=128
    # -------------------------------------------------------------------------
    print("\n[Part 2A] Backward `dq, dk, dv` accuracy vs FP32 & bitwise determinism (B=2, H=4, N=512, d=128):")
    torch.manual_seed(123)
    Bv, Hv, Nv, dv_dim = 2, 4, 512, 128
    tol_grad = 5.0e-2
    q_v = torch.randn(Bv, Nv, Hv, dv_dim, device="cuda", dtype=torch.bfloat16)
    k_v = torch.randn(Bv, Nv, Hv, dv_dim, device="cuda", dtype=torch.bfloat16)
    v_v = torch.randn(Bv, Nv, Hv, dv_dim, device="cuda", dtype=torch.bfloat16)
    do_v = torch.randn(Bv, Nv, Hv, dv_dim, device="cuda", dtype=torch.bfloat16)

    for causal in (False, True):
        _, dq_ref, dk_ref, dv_ref = reference_attn_fwd_bwd_fp32(q_v, k_v, v_v, do_v, causal=causal)
        with torch.no_grad():
            out_v, lse_v, _, _, _ = _flash_attn_fwd(q_v, k_v, v_v, causal=causal, return_lse=True)

        for use_2cta in (True, False):
            for det in (False, True):
                bcfg, _ = build_fa4_bwd_config(
                    Bv,
                    Nv,
                    Hv,
                    dv_dim,
                    causal=causal,
                    deterministic=det,
                    use_2cta=use_2cta,
                    arch=arch,
                    num_sms=num_sms,
                )
                dq1, dk1, dv1 = _flash_attn_bwd(
                    q_v, k_v, v_v, out_v, do_v, lse_v, causal=causal, deterministic=det, config=bcfg
                )
                dq2, dk2, dv2 = _flash_attn_bwd(
                    q_v, k_v, v_v, out_v, do_v, lse_v, causal=causal, deterministic=det, config=bcfg
                )
                eq_err = (dq1.float() - dq_ref).abs().max().item()
                ek_err = (dk1.float() - dk_ref).abs().max().item()
                ev_err = (dv1.float() - dv_ref).abs().max().item()
                run2run_dq = (dq1.float() - dq2.float()).abs().max().item()
                run2run_dk = (dk1.float() - dk2.float()).abs().max().item()
                run2run_dv = (dv1.float() - dv2.float()).abs().max().item()
                det_pass = (not det) or (run2run_dq == 0.0 and run2run_dk == 0.0 and run2run_dv == 0.0)
                acc_pass = max(eq_err, ek_err, ev_err) < tol_grad and det_pass
                ok &= acc_pass
                tag = f"FA4 {'2CTA' if use_2cta else '1CTA'} det={str(det):<5s}"
                print(
                    f"  causal={str(causal):<5s} {tag}: max|dQ|={eq_err:.2e} max|dK|={ek_err:.2e} "
                    f"max|dV|={ev_err:.2e} | run2run|dQ1-dQ2|={run2run_dq:.2e} -> "
                    f"{'PASS' if acc_pass else 'FAIL'}"
                )

        # Verify cuDNN SDPA backward accuracy + determinism at B=2, H=4, N=512, d=128
        for det in (False, True):
            with deterministic_algorithms_guard(det):
                q_c = q_v.transpose(1, 2).contiguous().requires_grad_(True)
                k_c = k_v.transpose(1, 2).contiguous().requires_grad_(True)
                v_c = v_v.transpose(1, 2).contiguous().requires_grad_(True)
                do_c = do_v.transpose(1, 2).contiguous()
                backends = (
                    [SDPBackend.CUDNN_ATTENTION]
                    if not det
                    else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
                )
                with sdpa_kernel(backends):
                    out_c = F.scaled_dot_product_attention(q_c, k_c, v_c, is_causal=causal)
                    dq_c1, dk_c1, dv_c1 = torch.autograd.grad(
                        out_c, (q_c, k_c, v_c), do_c, retain_graph=True
                    )
                    dq_c2, dk_c2, dv_c2 = torch.autograd.grad(
                        out_c, (q_c, k_c, v_c), do_c, retain_graph=False
                    )
            eq_err = (dq_c1.transpose(1, 2).float() - dq_ref).abs().max().item()
            ek_err = (dk_c1.transpose(1, 2).float() - dk_ref).abs().max().item()
            ev_err = (dv_c1.transpose(1, 2).float() - dv_ref).abs().max().item()
            r2r = (dq_c1.float() - dq_c2.float()).abs().max().item()
            det_pass = (not det) or (
                r2r == 0.0
                and (dk_c1.float() - dk_c2.float()).abs().max().item() == 0.0
                and (dv_c1.float() - dv_c2.float()).abs().max().item() == 0.0
            )
            acc_pass = max(eq_err, ek_err, ev_err) < tol_grad and det_pass
            ok &= acc_pass
            sdpa_lbl = "cuDNN-9.20" if not det else "SDPA-det-fb"
            print(
                f"  causal={str(causal):<5s} {sdpa_lbl:<11s} det={str(det):<5s}: max|dQ|={eq_err:.2e} "
                f"max|dK|={ek_err:.2e} max|dV|={ev_err:.2e} | run2run|dQ1-dQ2|={r2r:.2e} -> "
                f"{'PASS' if acc_pass else 'FAIL'}"
            )
    del q_v, k_v, v_v, do_v

    # -------------------------------------------------------------------------
    # Part 2B: Multi-head Backward & Combined Fwd+Bwd Sweep (B=4, H=32, d=128)
    # -------------------------------------------------------------------------
    B, H, d = 4, 32, 128
    seqlens = (2048, 4096, 8192, 16384)
    print(
        f"\n[Part 2B] Standalone Backward & Combined Fwd+Bwd Sweep (B={B}, H={H}, d={d}, BF16):"
    )
    for causal in (False, True):
        print(f"\n  === causal={causal} (bwd_flops = 2.5 * fwd_flops, total_flops = 3.5 * fwd_flops) ===")
        hdr = (
            f"  {'N':>5s} | {'Backend / Mode':<28s} | {'Bwd-only ms':>11s} {'Bwd TFLOP/s':>12s} | "
            f"{'Fwd+Bwd ms':>10s} {'Total TFLOP/s':>13s} | {'Notes / Ratios':<28s}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        for N in seqlens:
            cur_reps = reps_16k if N >= 16384 else reps
            fwd_flops = attn_fwd_flops(B, H, N, d, causal=causal)
            bwd_flops = 2.5 * fwd_flops
            tot_flops = 3.5 * fwd_flops

            q = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            dout = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
            dq_buf = torch.empty_like(q)
            dk_buf = torch.empty_like(k)
            dv_buf = torch.empty_like(v)

            with torch.no_grad():
                out_fa4, lse_fa4, _, _, _ = _flash_attn_fwd(
                    q, k, v, causal=causal, return_lse=True
                )

            bcfg_2cta, _ = build_fa4_bwd_config(
                B, N, H, d, causal=causal, deterministic=False, use_2cta=True, arch=arch, num_sms=num_sms
            )
            bcfg_1cta, _ = build_fa4_bwd_config(
                B, N, H, d, causal=causal, deterministic=False, use_2cta=False, arch=arch, num_sms=num_sms
            )
            bcfg_det, _ = build_fa4_bwd_config(
                B, N, H, d, causal=causal, deterministic=True, use_2cta=True, arch=arch, num_sms=num_sms
            )

            # At N=8192, also check bitwise run-to-run on full multi-head shape
            det_note_extra = ""
            if N == 8192:
                with torch.no_grad():
                    dq_nd1, _, _ = _flash_attn_bwd(
                        q, k, v, out_fa4, dout, lse_fa4, causal=causal, deterministic=False, config=bcfg_2cta
                    )
                    dq_nd2, _, _ = _flash_attn_bwd(
                        q, k, v, out_fa4, dout, lse_fa4, causal=causal, deterministic=False, config=bcfg_2cta
                    )
                    dq_dt1, _, _ = _flash_attn_bwd(
                        q, k, v, out_fa4, dout, lse_fa4, causal=causal, deterministic=True, config=bcfg_det
                    )
                    dq_dt2, _, _ = _flash_attn_bwd(
                        q, k, v, out_fa4, dout, lse_fa4, causal=causal, deterministic=True, config=bcfg_det
                    )
                    nd_jitter = (dq_nd1.float() - dq_nd2.float()).abs().max().item()
                    dt_jitter = (dq_dt1.float() - dq_dt2.float()).abs().max().item()
                    ok &= dt_jitter == 0.0
                    det_note_extra = f" |dQ1-dQ2|={dt_jitter:.0e} (nd:{nd_jitter:.1e})"
                    del dq_nd1, dq_nd2, dq_dt1, dq_dt2

            q_req = q.detach().requires_grad_(True)
            k_req = k.detach().requires_grad_(True)
            v_req = v.detach().requires_grad_(True)

            # 1) FA4 2-CTA (deterministic=False)
            ms_bwd_2cta, _, _ = bench_ms(
                lambda: _flash_attn_bwd(
                    q, k, v, out_fa4, dout, lse_fa4,
                    causal=causal, deterministic=False,
                    dq=dq_buf, dk=dk_buf, dv=dv_buf, config=bcfg_2cta,
                ),
                warmup=warmup,
                trials=trials,
                reps=cur_reps,
            )
            ms_tot_2cta, _, _ = bench_ms(
                lambda: _run_fa4_fwdbwd_public(q_req, k_req, v_req, dout, causal=causal, deterministic=False),
                warmup=warmup,
                trials=trials,
                reps=cur_reps,
            )
            tf_bwd_2cta = bwd_flops / (ms_bwd_2cta * 1e-3) / 1e12
            tf_tot_2cta = tot_flops / (ms_tot_2cta * 1e-3) / 1e12

            # 2) FA4 1-CTA (deterministic=False)
            ms_bwd_1cta, _, _ = bench_ms(
                lambda: _flash_attn_bwd(
                    q, k, v, out_fa4, dout, lse_fa4,
                    causal=causal, deterministic=False,
                    dq=dq_buf, dk=dk_buf, dv=dv_buf, config=bcfg_1cta,
                ),
                warmup=warmup,
                trials=trials,
                reps=cur_reps,
            )
            ms_tot_1cta, _, _ = bench_ms(
                lambda: _run_fa4_fwdbwd_explicit(
                    q_req, k_req, v_req, dout, causal=causal, deterministic=False,
                    fwd_cfg=None, bwd_cfg=bcfg_1cta,
                ),
                warmup=warmup,
                trials=trials,
                reps=cur_reps,
            )
            tf_bwd_1cta = bwd_flops / (ms_bwd_1cta * 1e-3) / 1e12
            tf_tot_1cta = tot_flops / (ms_tot_1cta * 1e-3) / 1e12

            # 3) FA4 2-CTA (deterministic=True)
            ms_bwd_det, _, _ = bench_ms(
                lambda: _flash_attn_bwd(
                    q, k, v, out_fa4, dout, lse_fa4,
                    causal=causal, deterministic=True,
                    dq=dq_buf, dk=dk_buf, dv=dv_buf, config=bcfg_det,
                ),
                warmup=warmup,
                trials=trials,
                reps=cur_reps,
            )
            ms_tot_det, _, _ = bench_ms(
                lambda: _run_fa4_fwdbwd_public(q_req, k_req, v_req, dout, causal=causal, deterministic=True),
                warmup=warmup,
                trials=trials,
                reps=cur_reps,
            )
            tf_bwd_det = bwd_flops / (ms_bwd_det * 1e-3) / 1e12
            tf_tot_det = tot_flops / (ms_tot_det * 1e-3) / 1e12

            del out_fa4, lse_fa4, dq_buf, dk_buf, dv_buf

            # 4) & 5) cuDNN 9.20 SDPA Backward (det=False and det=True)
            q_bh = q.transpose(1, 2).contiguous().requires_grad_(True)
            k_bh = k.transpose(1, 2).contiguous().requires_grad_(True)
            v_bh = v.transpose(1, 2).contiguous().requires_grad_(True)
            do_bh = dout.transpose(1, 2).contiguous()

            ms_bwd_cd_nd, ms_tot_cd_nd, _ = _bench_cudnn_bwd_and_fwdbwd(
                q_bh, k_bh, v_bh, do_bh, causal=causal, deterministic=False,
                check_bitwise=False, warmup=warmup, trials=trials, reps=cur_reps,
            )
            ms_bwd_cd_dt, ms_tot_cd_dt, cd_dt_diff = _bench_cudnn_bwd_and_fwdbwd(
                q_bh, k_bh, v_bh, do_bh, causal=causal, deterministic=True,
                check_bitwise=(N == 8192), warmup=warmup, trials=trials, reps=cur_reps,
            )
            if N == 8192:
                ok &= cd_dt_diff == 0.0

            tf_bwd_cd_nd = bwd_flops / (ms_bwd_cd_nd * 1e-3) / 1e12
            tf_tot_cd_nd = tot_flops / (ms_tot_cd_nd * 1e-3) / 1e12
            tf_bwd_cd_dt = bwd_flops / (ms_bwd_cd_dt * 1e-3) / 1e12
            tf_tot_cd_dt = tot_flops / (ms_tot_cd_dt * 1e-3) / 1e12

            ratio_2cta_1cta = tf_bwd_2cta / tf_bwd_1cta
            fa4_det_pct = 100.0 * tf_bwd_det / tf_bwd_2cta
            cd_det_pct = 100.0 * tf_bwd_cd_dt / tf_bwd_cd_nd

            rows = [
                ("FA4 2-CTA (det=False)", ms_bwd_2cta, tf_bwd_2cta, ms_tot_2cta, tf_tot_2cta, f"2CTA/1CTA={ratio_2cta_1cta:.2f}x (Ch11: 1.24x)"),
                ("FA4 1-CTA (det=False)", ms_bwd_1cta, tf_bwd_1cta, ms_tot_1cta, tf_tot_1cta, f"1CTA={100.0 / ratio_2cta_1cta:.1f}% of 2CTA"),
                ("FA4 2-CTA (det=True)", ms_bwd_det, tf_bwd_det, ms_tot_det, tf_tot_det, f"{fa4_det_pct:.1f}% of nondet{det_note_extra}"),
                ("cuDNN 9.20 (det=False)", ms_bwd_cd_nd, tf_bwd_cd_nd, ms_tot_cd_nd, tf_tot_cd_nd, f"FA4/cuDNN bwd={tf_bwd_2cta / tf_bwd_cd_nd:.2f}x"),
                (
                    "SDPA det=True (FA2 fb)",
                    ms_bwd_cd_dt,
                    tf_bwd_cd_dt,
                    ms_tot_cd_dt,
                    tf_tot_cd_dt,
                    f"{cd_det_pct:.1f}% of cuDNN(nd)"
                    + (f" |dQ1-dQ2|={cd_dt_diff:.0e}" if N == 8192 else ""),
                ),
            ]
            for idx, (mode, mb, tfb, mt, tft, note) in enumerate(rows):
                n_col = f"{N:>5d}" if idx == 0 else "     "
                print(
                    f"  {n_col} | {mode:<28s} | {mb:>11.3f} {tfb:>12.1f} | "
                    f"{mt:>10.3f} {tft:>13.1f} | {note}"
                )
            print("  " + "-" * (len(hdr) - 2))
            del q, k, v, dout, q_req, k_req, v_req, q_bh, k_bh, v_bh, do_bh

    return ok


def _run_fa4_fwdbwd_public(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    causal: bool,
    deterministic: bool,
) -> None:
    out, _ = flash_attn_func(q, k, v, causal=causal, deterministic=deterministic)
    torch.autograd.grad(out, (q, k, v), dout)


def _run_fa4_fwdbwd_explicit(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    causal: bool,
    deterministic: bool,
    fwd_cfg: FwdConfig | None,
    bwd_cfg: BwdConfig | None,
) -> None:
    out = _FA4ExplicitAutograd.apply(q, k, v, causal, deterministic, fwd_cfg, bwd_cfg)
    torch.autograd.grad(out, (q, k, v), dout)


def _bench_cudnn_bwd_and_fwdbwd(
    q_bh: torch.Tensor,
    k_bh: torch.Tensor,
    v_bh: torch.Tensor,
    do_bh: torch.Tensor,
    causal: bool,
    deterministic: bool,
    check_bitwise: bool,
    warmup: int,
    trials: int,
    reps: int,
) -> tuple[float, float, float]:
    bitwise_diff = 0.0
    backends = (
        [SDPBackend.CUDNN_ATTENTION]
        if not deterministic
        else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    )
    with deterministic_algorithms_guard(deterministic):
        with sdpa_kernel(backends):
            out_saved = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=causal)
            if check_bitwise:
                dq1, _, _ = torch.autograd.grad(
                    out_saved, (q_bh, k_bh, v_bh), do_bh, retain_graph=True
                )
                dq2, _, _ = torch.autograd.grad(
                    out_saved, (q_bh, k_bh, v_bh), do_bh, retain_graph=True
                )
                bitwise_diff = (dq1.float() - dq2.float()).abs().max().item()
                del dq1, dq2

            ms_bwd, _, _ = bench_ms(
                lambda: torch.autograd.grad(
                    out_saved, (q_bh, k_bh, v_bh), do_bh, retain_graph=True
                ),
                warmup=warmup,
                trials=trials,
                reps=reps,
            )
            del out_saved

            def _fwdbwd():
                out_c = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=causal)
                torch.autograd.grad(out_c, (q_bh, k_bh, v_bh), do_bh)

            ms_tot, _, _ = bench_ms(_fwdbwd, warmup=warmup, trials=trials, reps=reps)
    return ms_bwd, ms_tot, bitwise_diff


# =============================================================================
# 6. Part 3 -- DRAM vs L2 Traffic Model & Single-Launch `--ncu-case` (B-F3-9)
# =============================================================================


NCU_CASES: dict[str, tuple[int, int, int, int]] = {
    "single_head_8k": (1, 1, 8192, 128),
    "multi_head_8k": (4, 32, 8192, 128),
}


def compute_traffic_model(
    B: int, H: int, N: int, d: int, causal: bool = False, arch: int = 103, num_sms: int = 148
) -> dict[str, float | int | str]:
    elem_bytes = 2  # BF16
    one_tensor = B * H * N * d * elem_bytes
    kv_bytes = 2 * one_tensor
    min_hbm_read = 3 * one_tensor  # Q + K + V once
    min_hbm_write = one_tensor     # O once
    min_hbm_total = min_hbm_read + min_hbm_write

    # Uncached K/V re-streaming: Q + O + (N / Br) * (K + V) * (0.5 approx when causal)
    tri_br = 128
    tri_passes = math.ceil(N / tri_br)
    tri_eff_passes = (tri_passes + 1) / 2.0 if causal else float(tri_passes)
    uncached_tri_read = one_tensor + tri_eff_passes * kv_bytes
    uncached_tri_total = uncached_tri_read + min_hbm_write

    fa4_cfg, _ = get_fa4_fwd_auto_and_inputs(B, N, H, d, causal=causal, arch=arch, num_sms=num_sms)
    cta_group = 2 if fa4_cfg.use_2cta_instrs else 1
    fa4_br_eff = fa4_cfg.q_stage * fa4_cfg.tile_m * cta_group
    fa4_passes = math.ceil(N / fa4_br_eff)
    fa4_eff_passes = (fa4_passes + 1) / 2.0 if causal else float(fa4_passes)
    uncached_fa4_read = one_tensor + fa4_eff_passes * kv_bytes
    uncached_fa4_total = uncached_fa4_read + min_hbm_write

    return {
        "one_tensor": one_tensor,
        "kv_bytes": kv_bytes,
        "min_hbm_read": min_hbm_read,
        "min_hbm_write": min_hbm_write,
        "min_hbm_total": min_hbm_total,
        "tri_br": tri_br,
        "uncached_tri_read": uncached_tri_read,
        "uncached_tri_total": uncached_tri_total,
        "fa4_br_eff": fa4_br_eff,
        "fa4_cfg_str": fmt_fwd_cfg_short(fa4_cfg),
        "uncached_fa4_read": uncached_fa4_read,
        "uncached_fa4_total": uncached_fa4_total,
    }


def print_part3_traffic_summary(causal: bool = False, arch: int = 103, num_sms: int = 148) -> None:
    print("\n" + "=" * 98)
    print(
        f"PART 3 -- DRAM vs L2 Byte Reuse Model (B-F3-9, BF16, causal={causal}, "
        f"B300 L2 = {B300_L2_BYTES / MIB:.2f} MiB)"
    )
    print("=" * 98)
    for case_name, (B, H, N, d) in NCU_CASES.items():
        m = compute_traffic_model(B, H, N, d, causal=causal, arch=arch, num_sms=num_sms)
        kv_b = float(m["kv_bytes"])
        rel_l2 = (
            f"<< {B300_L2_BYTES / MIB:.0f} MiB L2 (fits {B300_L2_BYTES / kv_b:.1f}x)"
            if kv_b < B300_L2_BYTES
            else f">  {B300_L2_BYTES / MIB:.0f} MiB L2 ({kv_b / B300_L2_BYTES:.2f}x L2; per-head K+V = 4.00 MiB)"
        )
        print(f"\n  Case `{case_name}`: B={B}, H={H}, N={N}, d={d} (BF16)")
        print(f"    K + V total footprint                   : {fmt_iec_bytes(kv_b)}  [{rel_l2}]")
        print(
            f"    Ideal HBM min (`Q+K+V` read / `O` write) : "
            f"read {fmt_iec_bytes(float(m['min_hbm_read']))} | "
            f"write {fmt_iec_bytes(float(m['min_hbm_write']))} | "
            f"total {fmt_iec_bytes(float(m['min_hbm_total']))}"
        )
        print(
            f"    Uncached K/V re-read (Triton Br={m['tri_br']})    : "
            f"read {fmt_iec_bytes(float(m['uncached_tri_read']))} | "
            f"total {fmt_iec_bytes(float(m['uncached_tri_total']))}"
        )
        print(
            f"    Uncached K/V re-read (FA4 Br_eff={m['fa4_br_eff']})   : "
            f"read {fmt_iec_bytes(float(m['uncached_fa4_read']))} | "
            f"total {fmt_iec_bytes(float(m['uncached_fa4_total']))}  [{m['fa4_cfg_str']}]"
        )
    print(
        "\n  Nsight Compute (`ncu`) verification command:\n"
        "    ncu --profile-from-start off \\\n"
        "        --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \\\n"
        "        python labs/ch11_fa4_fwd_bwd_b300.py --ncu-case single_head_8k"
    )


@torch.no_grad()
def run_ncu_single_launch(
    case_name: str,
    backend: str,
    causal: bool,
    arch: int,
    num_sms: int,
) -> None:
    B, H, N, d = NCU_CASES[case_name]
    print_part3_traffic_summary(causal=causal, arch=arch, num_sms=num_sms)
    print(f"\n[NCU Single-Launch] Running `{case_name}` (B={B}, H={H}, N={N}, d={d}, causal={causal}, backend={backend})")

    torch.manual_seed(0)
    q = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, N, H, d, device="cuda", dtype=torch.bfloat16)
    o_fa4 = torch.empty_like(q)

    q_bh = q.transpose(1, 2).contiguous()
    k_bh = k.transpose(1, 2).contiguous()
    v_bh = v.transpose(1, 2).contiguous()
    o_tri = torch.empty_like(q_bh)

    # 1 warmup launch outside profiler range so CuTe DSL / Triton JIT finishes first
    if backend in ("both", "fa4"):
        _flash_attn_fwd(q, k, v, causal=causal, out=o_fa4)
    if backend in ("both", "triton"):
        triton_flash_fwd_4d(q_bh, k_bh, v_bh, causal=causal, out=o_tri)

    # Scrub B300's 126 MiB L2 cache with a 256 MiB buffer before `cudaProfilerStart()`
    l2_scrub = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    l2_scrub.zero_()
    torch.cuda.synchronize()

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    if backend in ("both", "fa4"):
        _flash_attn_fwd(q, k, v, causal=causal, out=o_fa4)
    if backend in ("both", "triton"):
        triton_flash_fwd_4d(q_bh, k_bh, v_bh, causal=causal, out=o_tri)
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()
    print("NCU SINGLE-LAUNCH COMPLETE")


# =============================================================================
# 7. CLI Entry Point
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chapter 11 B300 lab: FA4 (CuTe DSL) vs cuDNN 9.20 SDPA vs Triton (fwd, bwd, determinism, NCU)."
    )
    parser.add_argument(
        "--part",
        choices=("all", "1", "2", "3"),
        default="all",
        help="Which benchmark section to run (default: all).",
    )
    parser.add_argument(
        "--ncu-case",
        choices=tuple(NCU_CASES.keys()),
        default=None,
        help="Run single-launch Nsight Compute mode (`single_head_8k` or `multi_head_8k`).",
    )
    parser.add_argument(
        "--ncu-backend",
        choices=("both", "fa4", "triton"),
        default="both",
        help="Backend(s) to launch inside `cudaProfilerStart..Stop` in `--ncu-case` mode.",
    )
    parser.add_argument(
        "--ncu-causal",
        action="store_true",
        help="Enable causal masking in `--ncu-case` mode (default: False, matching Ch11 Sec 1).",
    )
    parser.add_argument(
        "--dry-configs",
        action="store_true",
        help="Print host-validated SM103 FA4 FwdConfig/BwdConfig decisions and exit (CPU safe).",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup launches per point (default: 5).")
    parser.add_argument("--trials", type=int, default=5, help="CUDA Event trials per point (default: 5).")
    parser.add_argument("--reps", type=int, default=10, help="Launches per trial for N <= 8192 (default: 10).")
    parser.add_argument("--reps-16k", type=int, default=5, help="Launches per trial for N = 16384 (default: 5).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"python: {sys.executable}")

    if args.dry_configs:
        print_verified_fa4_config_summary(arch=103, num_sms=148)
        print_part3_traffic_summary(causal=args.ncu_causal, arch=103, num_sms=148)
        print("ALL CHECKS PASSED")
        return

    if not torch.cuda.is_available():
        print_verified_fa4_config_summary(arch=103, num_sms=148)
        print(f"no CUDA GPU on this host: {__file__} needs a Blackwell GPU (verified on B300) -- skipped")
        sys.exit(0)

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    arch = major * 10 + minor
    num_sms = props.multi_processor_count
    total_mem_gib = props.total_memory / GIB
    cudnn_ver = torch.backends.cudnn.version()
    print(
        f"device: {props.name} (cc {major}.{minor}, sm_{arch}, {num_sms} SMs, "
        f"{total_mem_gib:.1f} GiB HBM) | torch {torch.__version__} (cuDNN {cudnn_ver}) | "
        f"triton {triton.__version__}"
    )

    if args.ncu_case is not None:
        run_ncu_single_launch(
            args.ncu_case,
            backend=args.ncu_backend,
            causal=args.ncu_causal,
            arch=arch,
            num_sms=num_sms,
        )
        return

    print_verified_fa4_config_summary(arch=arch, num_sms=num_sms)

    all_ok = True
    if args.part in ("all", "1"):
        all_ok &= run_part1(
            arch=arch,
            num_sms=num_sms,
            warmup=args.warmup,
            trials=args.trials,
            reps=args.reps,
            reps_16k=args.reps_16k,
        )
    if args.part in ("all", "2"):
        all_ok &= run_part2(
            arch=arch,
            num_sms=num_sms,
            warmup=args.warmup,
            trials=args.trials,
            reps=args.reps,
            reps_16k=args.reps_16k,
        )
    if args.part in ("all", "3"):
        print_part3_traffic_summary(causal=False, arch=arch, num_sms=num_sms)
        print_part3_traffic_summary(causal=True, arch=arch, num_sms=num_sms)

    print("\n" + ("ALL CHECKS PASSED" if all_ok else "FAILED"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
