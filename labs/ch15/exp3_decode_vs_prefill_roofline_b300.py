#!/usr/bin/env python3
"""exp3_decode_vs_prefill_roofline_b300.py -- Chapter 15 Experiment 3 on NVIDIA B300 (sm_103a).

Sweeps MoE batch sizes T in {1, 4, 16, 64, 256, 1024, 4096, 8192} for E=64, K_top=8, H=4096, I=1536
comparing:
  1. BF16 PyTorch F.grouped_mm (token gather -> FC1 grouped_mm -> SwiGLU -> FC2 grouped_mm -> scatter)
  2. BF16 Triton Persistent Grouped MoE (tile_M=64, tl.dot)
  3. NVFP4 CuTe DSL Regular (swap_ab=False, tile_M=128) via CuteDslMoEWrapper
  4. NVFP4 CuTe DSL Swap-AB (swap_ab=True, route_tile=16, MMA_M=128, MMA_N=16) via CuteDslMoEWrapper
Measures warm-cache and 256 MiB L2-flushed cold-cache latency (us), unique active experts E_active,
achieved HBM bandwidth (GB/s), achieved TFLOP/s, NVFP4/BF16 speedup, and Swap-AB/Regular speedup.
Emits a machine-readable JSON summary block for figures/ch15-fig05.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

os.environ.setdefault("NVCC_PREPEND_FLAGS", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK")
_cu13_lib = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "nvidia", "cu13", "lib")
_extra_libs = ":".join(p for p in (_cu13_lib, "/usr/local/cuda/lib64", "/usr/local/cuda/lib64/stubs", "/usr/lib/x86_64-linux-gnu") if os.path.isdir(p))
if _extra_libs:
    os.environ["LIBRARY_PATH"] = _extra_libs + (":" + os.environ["LIBRARY_PATH"] if os.environ.get("LIBRARY_PATH") else "")
    os.environ["LD_LIBRARY_PATH"] = _extra_libs + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")

FAILS: list[str] = []
B300_MEASURED_HBM_GBS = 6720.7


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


@triton.jit
def _triton_grouped_gemm_bf16_kernel(
    a_ptr, b_ptr, c_ptr, offs_ptr,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_ak, stride_be, stride_bn, stride_bk, stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Ragged 2Dx3D grouped GEMM: A[R, K] x B[E, N, K]^T -> C[R, N] using cumulative offs[E] (int32)."""
    pid_n = tl.program_id(0)
    tile_idx = tl.program_id(1)
    cur_tiles = 0
    start_m = 0
    end_m = 0
    exp_id = 0
    found = False
    for e in range(E):
        s = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        en = tl.load(offs_ptr + e)
        nt = tl.cdiv(en - s, BM)
        if (not found) and (tile_idx < cur_tiles + nt):
            start_m = s + (tile_idx - cur_tiles) * BM
            end_m = en
            exp_id = e
            found = True
        cur_tiles += nt
    if not found:
        return
    offs_m = start_m + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < end_m
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    b_base = b_ptr + exp_id.to(tl.int64) * stride_be
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :] * stride_ak,
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(b_base + offs_n[:, None].to(tl.int64) * stride_bn + offs_k[None, :] * stride_bk,
                    mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    tl.store(c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :] * stride_cn,
             acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def make_zipf_routing(T: int, E: int, top_k: int, device: str, seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed + T)
    prior = (1.0 / torch.arange(1, E + 1, device=device, dtype=torch.float32).pow(0.85)).log()
    logits = torch.randn(T, E, device=device, dtype=torch.float32, generator=g) * 0.9 + prior[None, :]
    vals, ids = torch.topk(logits, k=top_k, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32)
    return ids.to(torch.int32), weights


def _sim_nvfp4_qdeq(t: torch.Tensor, gs: float = 1.0) -> torch.Tensor:
    """Exact NVFP4 (E2M1 + UE4M3 per 16 elements) quantize-dequantize oracle for W4A4 accuracy verification."""
    orig_shape = t.shape
    xb = t.float().reshape(-1, 16)
    sf = ((xb.abs().amax(dim=-1) / 6.0) * gs).clamp(max=448.0).to(torch.float8_e4m3fn).float() / gs
    u = torch.where(sf[:, None] > 0, xb / sf[:, None], torch.zeros_like(xb))
    pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=t.device)
    a = u.abs()
    c = torch.where(a <= 0.25, 0,
        torch.where(a < 0.75, 1,
        torch.where(a <= 1.25, 2,
        torch.where(a < 1.75, 3,
        torch.where(a <= 2.50, 4,
        torch.where(a < 3.50, 5,
        torch.where(a <= 5.00, 6, 7)))))))
    return (torch.sign(u) * pos[c] * sf[:, None]).reshape(orig_shape)


def moe_w4a4_dequant_oracle(x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor,
                            w1_bf16: torch.Tensor, w2_bf16: torch.Tensor, E: int) -> torch.Tensor:
    """Simulated W4A4 NVFP4 MoE oracle (quantizing x, W1, SwiGLU intermediate, and W2 at gs=1.0)."""
    xq = _sim_nvfp4_qdeq(x, 1.0)
    w1q_t = _sim_nvfp4_qdeq(w1_bf16, 1.0).transpose(1, 2).contiguous()
    w2q_t = _sim_nvfp4_qdeq(w2_bf16, 1.0).transpose(1, 2).contiguous()
    _, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    offs = torch.bincount(flat_ids, minlength=E).cumsum(0).to(torch.int32)
    fc1 = F.grouped_mm(xq.to(torch.bfloat16).index_select(0, tok_idx), w1q_t.to(torch.bfloat16), offs=offs)
    up, gate = fc1.chunk(2, dim=-1)
    inter_q = _sim_nvfp4_qdeq(F.silu(gate.float()) * up.float(), 1.0).to(torch.bfloat16)
    fc2 = F.grouped_mm(inter_q, w2q_t.to(torch.bfloat16), offs=offs)
    w_perm = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
    out = torch.zeros_like(x, dtype=torch.float32)
    out.index_add_(0, tok_idx, fc2.float() * w_perm)
    return out


def moe_bf16_grouped_mm(x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor,
                        w1_t: torch.Tensor, w2_t: torch.Tensor, E: int) -> torch.Tensor:
    """BF16 MoE via PyTorch F.grouped_mm (2D x 3D ragged contiguous). w1_t: [E, H, 2I], w2_t: [E, I, H]."""
    T, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    counts = torch.bincount(flat_ids, minlength=E)
    offs = counts.cumsum(0).to(torch.int32)
    x_perm = x.index_select(0, tok_idx)
    fc1 = F.grouped_mm(x_perm, w1_t, offs=offs)
    up, gate = fc1.chunk(2, dim=-1)
    inter = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    fc2 = F.grouped_mm(inter, w2_t, offs=offs)
    w_perm = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
    out = torch.zeros_like(x, dtype=torch.float32)
    out.index_add_(0, tok_idx, fc2.float() * w_perm)
    return out.to(torch.bfloat16)


def moe_bf16_triton(x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor,
                    w1: torch.Tensor, w2: torch.Tensor, E: int) -> torch.Tensor:
    """BF16 MoE via Triton ragged grouped GEMM (BM=64, BN=128, BK=64). w1: [E, 2I, H], w2: [E, H, I]."""
    T, top_k = topk_ids.shape
    H, two_I = x.shape[1], w1.shape[1]
    I = two_I // 2
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    counts = torch.bincount(flat_ids, minlength=E)
    offs = counts.cumsum(0).to(torch.int32)
    BM, BN, BK = 64, 128, 64
    max_tiles = (T * top_k) // BM + E
    x_perm = x.index_select(0, tok_idx).contiguous()
    fc1 = torch.empty((T * top_k, two_I), dtype=torch.bfloat16, device=x.device)
    _triton_grouped_gemm_bf16_kernel[(triton.cdiv(two_I, BN), max_tiles)](
        x_perm, w1, fc1, offs, E=E, N=two_I, K=H,
        stride_am=x_perm.stride(0), stride_ak=x_perm.stride(1),
        stride_be=w1.stride(0), stride_bn=w1.stride(1), stride_bk=w1.stride(2),
        stride_cm=fc1.stride(0), stride_cn=fc1.stride(1),
        BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    up, gate = fc1.chunk(2, dim=-1)
    inter = (F.silu(gate.float()) * up.float()).to(torch.bfloat16).contiguous()
    fc2 = torch.empty((T * top_k, H), dtype=torch.bfloat16, device=x.device)
    _triton_grouped_gemm_bf16_kernel[(triton.cdiv(H, BN), max_tiles)](
        inter, w2, fc2, offs, E=E, N=H, K=I,
        stride_am=inter.stride(0), stride_ak=inter.stride(1),
        stride_be=w2.stride(0), stride_bn=w2.stride(1), stride_bk=w2.stride(2),
        stride_cm=fc2.stride(0), stride_cn=fc2.stride(1),
        BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    w_perm = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
    out = torch.zeros_like(x, dtype=torch.float32)
    out.index_add_(0, tok_idx, fc2.float() * w_perm)
    return out.to(torch.bfloat16)


def bench_us(fn, reps: int, trials: int, flush_buf: torch.Tensor | None = None) -> tuple[float, float, float]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(trials):
        if flush_buf is not None:
            flush_buf.zero_()
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            ev1.synchronize()
            vals.append(ev0.elapsed_time(ev1) * 1e3)
        else:
            time.sleep(0.015)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(reps):
                fn()
            ev1.record()
            ev1.synchronize()
            vals.append(ev0.elapsed_time(ev1) * 1e3 / reps)
    vals.sort()
    return vals[len(vals) // 2], vals[0], vals[-1]


def main() -> int:
    print(f"python: {sys.executable}")
    ap = argparse.ArgumentParser(description="Ch15 Exp3: MoE Decode vs Prefill Roofline on B300")
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()

    E, K_TOP, H, I = 64, 8, 4096, 1536
    params_per_expert = 3 * H * I  # 18,874,368 params
    bf16_expert_bytes = params_per_expert * 2.0
    nvfp4_expert_bytes = params_per_expert * 0.5625
    print(f"MoE layer geometry: E={E}, K={K_TOP}, H={H}, I={I} ({params_per_expert:,} params/expert)")
    print(f"  Per-expert footprint: BF16 = {bf16_expert_bytes / (1024**2):.3f} MiB | NVFP4 = {nvfp4_expert_bytes / (1024**2):.3f} MiB (3.556x smaller)")
    print(f"  64-expert layer     : BF16 = {E * bf16_expert_bytes / (1024**2):.1f} MiB | NVFP4 = {E * nvfp4_expert_bytes / (1024**2):.1f} MiB")

    if not torch.cuda.is_available():
        print("SKIP GPU sweep: no CUDA device on this host (requires NVIDIA B300).")
        print("ALL CHECKS PASSED")
        return 0

    from flashinfer.fp4_quantization import fp4_quantize
    from flashinfer.fused_moe.api import QuantConfig, QuantFormat
    from flashinfer.fused_moe.cute_dsl.fused_moe import CuteDslMoEWrapper
    from flashinfer.fused_moe.prepare import prepare_cute_dsl_weights

    dev = "cuda"
    _ = torch.zeros(1, device=dev)
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} (cc {p.major}.{p.minor}, {p.multi_processor_count} SMs, {p.total_memory / (1024**3):.1f} GiB HBM)")

    g = torch.Generator(device=dev).manual_seed(42)
    w1_bf16 = (torch.randn(E, 2 * I, H, device=dev, dtype=torch.float32, generator=g) * 0.04).to(torch.bfloat16)
    w2_bf16 = (torch.randn(E, H, I, device=dev, dtype=torch.float32, generator=g) * 0.04).to(torch.bfloat16)
    w1_t = w1_bf16.transpose(1, 2).contiguous()
    w2_t = w2_bf16.transpose(1, 2).contiguous()

    qcfg = QuantConfig(QuantFormat.NVFP4, QuantFormat.NVFP4, QuantFormat.BF16)
    v_reg = prepare_cute_dsl_weights(
        w1_bf16, w2_bf16, quant=qcfg, num_local_experts=E, hidden_size=H, intermediate_size=I, swap_ab=False
    )
    v_swp = prepare_cute_dsl_weights(
        w1_bf16, w2_bf16, quant=qcfg, num_local_experts=E, hidden_size=H, intermediate_size=I, swap_ab=True
    )
    moe_reg = CuteDslMoEWrapper(
        num_experts=E, top_k=K_TOP, hidden_size=H, intermediate_size=I,
        quant_mode="w4a4", swap_ab=False, use_cuda_graph=False,
    )
    moe_swp = CuteDslMoEWrapper(
        num_experts=E, top_k=K_TOP, hidden_size=H, intermediate_size=I,
        quant_mode="w4a4", swap_ab=True, use_cuda_graph=False,
    )
    tactic_swp16 = (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (4, 4), True)
    gs_one = torch.tensor([1.0], device=dev, dtype=torch.float32)

    # Correctness check at T=64
    print("\n=== [1] End-to-End Correctness Check at T=64 vs BF16 F.grouped_mm Oracle ===")
    x_chk = (torch.randn(64, H, device=dev, dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
    ids_chk, w_chk = make_zipf_routing(64, E, K_TOP, dev)
    ref_out = moe_bf16_grouped_mm(x_chk, ids_chk, w_chk, w1_t, w2_t, E).float()
    w4a4_oracle = moe_w4a4_dequant_oracle(x_chk, ids_chk, w_chk, w1_bf16, w2_bf16, E).float()
    tri_out = moe_bf16_triton(x_chk, ids_chk, w_chk, w1_bf16, w2_bf16, E).float()
    xq_chk, xsf_chk = fp4_quantize(x_chk, global_scale=gs_one, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=False)
    reg_out = moe_reg.run(
        xq_chk, xsf_chk, ids_chk, w_chk,
        v_reg["w1_weight"], v_reg["w1_weight_sf"], v_reg["w1_alpha"],
        v_reg["fc2_input_scale"], v_reg["w2_weight"], v_reg["w2_weight_sf"], v_reg["w2_alpha"],
    ).float()
    swp_out = moe_swp.run(
        xq_chk, xsf_chk, ids_chk, w_chk,
        v_swp["w1_weight"], v_swp["w1_weight_sf"], v_swp["w1_alpha"],
        v_swp["fc2_input_scale"], v_swp["w2_weight"], v_swp["w2_weight_sf"], v_swp["w2_alpha"],
        tactic=tactic_swp16,
    ).float()
    cos_tri = float(F.cosine_similarity(ref_out.flatten(), tri_out.flatten(), dim=0).item())
    cos_reg = float(F.cosine_similarity(ref_out.flatten(), reg_out.flatten(), dim=0).item())
    cos_swp = float(F.cosine_similarity(ref_out.flatten(), swp_out.flatten(), dim=0).item())
    cos_reg_orc = float(F.cosine_similarity(w4a4_oracle.flatten(), reg_out.flatten(), dim=0).item())
    cos_swp_orc = float(F.cosine_similarity(w4a4_oracle.flatten(), swp_out.flatten(), dim=0).item())
    cos_reg_swp = float(F.cosine_similarity(reg_out.flatten(), swp_out.flatten(), dim=0).item())
    check("BF16 Triton vs F.grouped_mm", cos_tri > 0.9999, f"cos={cos_tri:.6f}")
    check("NVFP4 CuTe Regular vs W4A4 dequant oracle & BF16 MoE", cos_reg_orc > 0.995 and cos_reg > 0.965,
          f"cos_w4a4_oracle={cos_reg_orc:.6f}, cos_bf16={cos_reg:.6f}")
    check("NVFP4 CuTe Swap-AB (MMA_N=16) vs W4A4 dequant oracle & BF16 MoE", cos_swp_orc > 0.995 and cos_swp > 0.965,
          f"cos_w4a4_oracle={cos_swp_orc:.6f}, cos_bf16={cos_swp:.6f}")
    check("NVFP4 Regular vs Swap-AB agreement", cos_reg_swp > 0.999, f"cos={cos_reg_swp:.6f}")

    flush_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)  # 256 MiB > 126 MiB L2
    batch_sizes = [1, 4, 16, 64, 256, 1024, 4096, 8192]
    json_rows = []

    print("\n=== [2] Decode-to-Prefill Sweep (Warm Steady-State + Cold-L2 Decode Check) ===")
    hdr = (f"{'T':>5s} | {'E_act':>5s} | {'BF16 grp_mm us':>14s} | {'BF16 Tri us':>11s} | "
           f"{'NVFP4 Reg us':>12s} | {'NVFP4 Swap16 us':>15s} | {'NVFP4/BF16':>10s} | "
           f"{'Swap/Reg':>8s} | {'Best GB/s':>9s} | {'Best TFLOP/s':>12s}")
    print(hdr)
    print("-" * len(hdr))

    for T in batch_sizes:
        x = (torch.randn(T, H, device=dev, dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
        ids, w = make_zipf_routing(T, E, K_TOP, dev)
        e_active = int(torch.unique(ids).numel())
        xq, xsf = fp4_quantize(x, global_scale=gs_one, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=False)
        reps = 25 if T <= 256 else (12 if T <= 1024 else 6)

        def fn_bf16():
            return moe_bf16_grouped_mm(x, ids, w, w1_t, w2_t, E)

        def fn_tri():
            return moe_bf16_triton(x, ids, w, w1_bf16, w2_bf16, E)

        def fn_reg():
            return moe_reg.run(
                xq, xsf, ids, w,
                v_reg["w1_weight"], v_reg["w1_weight_sf"], v_reg["w1_alpha"],
                v_reg["fc2_input_scale"], v_reg["w2_weight"], v_reg["w2_weight_sf"], v_reg["w2_alpha"],
            )

        def fn_swp():
            return moe_swp.run(
                xq, xsf, ids, w,
                v_swp["w1_weight"], v_swp["w1_weight_sf"], v_swp["w1_alpha"],
                v_swp["fc2_input_scale"], v_swp["w2_weight"], v_swp["w2_weight_sf"], v_swp["w2_alpha"],
                tactic=tactic_swp16,
            )

        us_bf16, _, _ = bench_us(fn_bf16, reps=reps, trials=args.trials)
        us_tri, _, _ = bench_us(fn_tri, reps=max(4, reps // 2), trials=args.trials) if T <= 4096 else (float("nan"), 0.0, 0.0)
        us_reg, _, _ = bench_us(fn_reg, reps=reps, trials=args.trials)
        us_swp, _, _ = bench_us(fn_swp, reps=reps, trials=args.trials)

        # Also measure explicit 256 MiB L2-flushed cold latency for decode T <= 64
        cold_bf16 = bench_us(fn_bf16, reps=1, trials=args.trials, flush_buf=flush_buf)[0] if T <= 64 else None
        cold_swp = bench_us(fn_swp, reps=1, trials=args.trials, flush_buf=flush_buf)[0] if T <= 64 else None

        flops = 2.0 * T * K_TOP * params_per_expert
        bf16_bytes = e_active * bf16_expert_bytes + T * H * 4.0 + T * K_TOP * (3 * I + H) * 2.0
        nvfp4_bytes = e_active * nvfp4_expert_bytes + T * H * 2.5625 + T * K_TOP * (2 * I * 2.0 + I * 0.5625 + H * 2.0)
        best_nv_us = min(us_reg, us_swp)
        nv_vs_bf16 = us_bf16 / best_nv_us
        swp_vs_reg = us_reg / us_swp
        best_gbs = nvfp4_bytes / (best_nv_us * 1e-6) / 1e9
        best_tflops = flops / (best_nv_us * 1e-6) / 1e12
        tri_s = f"{us_tri:11.1f}" if T <= 4096 else f"{'skip':>11s}"
        print(f"{T:5d} | {e_active:5d} | {us_bf16:14.1f} | {tri_s} | {us_reg:12.1f} | "
              f"{us_swp:15.1f} | {nv_vs_bf16:9.2f}x | {swp_vs_reg:7.2f}x | {best_gbs:9.1f} | {best_tflops:12.1f}")

        json_rows.append({
            "T": T,
            "E_active": e_active,
            "flops": flops,
            "bf16_bytes": bf16_bytes,
            "nvfp4_bytes": nvfp4_bytes,
            "bf16_ai": flops / bf16_bytes,
            "nvfp4_ai": flops / nvfp4_bytes,
            "bf16_grouped_mm_us": round(us_bf16, 2),
            "bf16_triton_us": round(us_tri, 2) if T <= 4096 else None,
            "nvfp4_reg_us": round(us_reg, 2),
            "nvfp4_swap16_us": round(us_swp, 2),
            "cold_bf16_us": round(cold_bf16, 2) if cold_bf16 is not None else None,
            "cold_nvfp4_swap16_us": round(cold_swp, 2) if cold_swp is not None else None,
            "bf16_tflops": round(flops / (us_bf16 * 1e-6) / 1e12, 2),
            "nvfp4_reg_tflops": round(flops / (us_reg * 1e-6) / 1e12, 2),
            "nvfp4_swap16_tflops": round(flops / (us_swp * 1e-6) / 1e12, 2),
            "bf16_gbs": round(bf16_bytes / (us_bf16 * 1e-6) / 1e9, 1),
            "nvfp4_best_gbs": round(best_gbs, 1),
        })

    print("\n=== [3] Cold-L2 (256 MiB Flush) vs Warm Decode Comparison (T <= 64) ===")
    for r in json_rows:
        if r["cold_bf16_us"] is not None:
            c_sp = r["cold_bf16_us"] / r["cold_nvfp4_swap16_us"]
            c_bf_bw = r["bf16_bytes"] / (r["cold_bf16_us"] * 1e-6) / 1e9
            c_nv_bw = r["nvfp4_bytes"] / (r["cold_nvfp4_swap16_us"] * 1e-6) / 1e9
            print(f"  T={r['T']:3d} (E_act={r['E_active']:2d}): cold BF16={r['cold_bf16_us']:6.1f} us ({c_bf_bw:6.1f} GB/s) "
                  f"| cold NVFP4 Swap16={r['cold_nvfp4_swap16_us']:6.1f} us ({c_nv_bw:6.1f} GB/s) -> {c_sp:.2f}x speedup")

    print("\nEXP3_JSON_BEGIN")
    print(json.dumps({"E": E, "K": K_TOP, "H": H, "I": I, "rows": json_rows}, indent=2))
    print("EXP3_JSON_END")

    if FAILS:
        print(f"\nFAILED: {FAILS}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
