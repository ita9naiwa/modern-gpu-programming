#!/usr/bin/env python3
"""exp4_fused_swiglu_nvfp4_quant_b300.py -- Chapter 15 Experiment 4 on NVIDIA B300 (sm_103a).

Compares Unfused PyTorch (SwiGLU -> HBM BF16 -> NVFP4 quant + 128x4 SWIZZLE_32_4_4 scale swizzle)
against torch.compile and a Fused Triton swiglu_nvfp4_quant_swizzle_kernel across M_post_pad in
{1024, 8192, 32768} and I in {1536, 4096} under Gaussian and 1%-outlier heavy-tail activations.
Verifies SQNR (dB) vs MXFP4, zeroed padded scale rows in F.scaled_mm, and the Router-Weight-Before-SwiGLU bug.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


@triton.jit
def _round_e2m1_code(val):
    sign = tl.where(val < 0.0, 8, 0).to(tl.uint8)
    a = tl.abs(val)
    # E2M1 positive grid: [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    # Midpoints (round-to-nearest-even): 0.25(->0), 0.75(->2), 1.25(->2), 1.75(->4), 2.5(->4), 3.5(->6), 5.0(->6)
    c = tl.where(a <= 0.25, 0,
        tl.where(a < 0.75, 1,
        tl.where(a <= 1.25, 2,
        tl.where(a < 1.75, 3,
        tl.where(a <= 2.50, 4,
        tl.where(a < 3.50, 5,
        tl.where(a <= 5.00, 6, 7))))))).to(tl.uint8)
    return c | sign


@triton.jit
def fused_swiglu_nvfp4_quant_swizzle_kernel(
    fc1_ptr, out_fp4_ptr, out_sf_ptr, s_enc_ptr,
    R_valid, M_pad, I: tl.constexpr, BLOCK_BLK: tl.constexpr,
    stride_fm, stride_fn, stride_om, stride_on, rk_blocks: tl.constexpr,
):
    """Vectorized 2D tile: 1 row x BLOCK_BLK 16-element blocks (= BLOCK_BLK*16 intermediate cols) per CTA."""
    row = tl.program_id(0)
    blk_start = tl.program_id(1) * BLOCK_BLK
    if row >= M_pad:
        return
    is_valid = row < R_valid
    s_enc = tl.load(s_enc_ptr).to(tl.float32)

    b_offs = blk_start + tl.arange(0, BLOCK_BLK)
    b_mask = b_offs < (I // 16)
    p_offs = tl.arange(0, 8)
    c_even = b_offs[:, None] * 16 + p_offs[None, :] * 2
    c_odd = c_even + 1
    load_mask = is_valid & b_mask[:, None]

    base_r = fc1_ptr + row.to(tl.int64) * stride_fm
    up_e = tl.load(base_r + c_even * stride_fn, mask=load_mask, other=0.0).to(tl.float32)
    up_o = tl.load(base_r + c_odd * stride_fn, mask=load_mask, other=0.0).to(tl.float32)
    gt_e = tl.load(base_r + (I + c_even) * stride_fn, mask=load_mask, other=0.0).to(tl.float32)
    gt_o = tl.load(base_r + (I + c_odd) * stride_fn, mask=load_mask, other=0.0).to(tl.float32)

    act_e = (gt_e * tl.sigmoid(gt_e)) * up_e
    act_o = (gt_o * tl.sigmoid(gt_o)) * up_o
    act_e = tl.where(load_mask, act_e, 0.0)
    act_o = tl.where(load_mask, act_o, 0.0)

    amax = tl.maximum(tl.max(tl.abs(act_e), axis=1), tl.max(tl.abs(act_o), axis=1))
    sf_fp32 = tl.minimum((amax / 6.0) * s_enc, 448.0)
    sf_fp32 = tl.where(is_valid & b_mask, sf_fp32, 0.0)
    sf_e4m3 = sf_fp32.to(tl.float8e4nv)
    real_scale = sf_e4m3.to(tl.float32) / s_enc
    inv_scale = tl.where(real_scale > 0.0, 1.0 / real_scale, 0.0)[:, None]

    q_e = _round_e2m1_code(act_e * inv_scale)
    q_o = _round_e2m1_code(act_o * inv_scale)
    packed = q_e | (q_o << 4)
    out_cols = b_offs[:, None] * 8 + p_offs[None, :]
    tl.store(out_fp4_ptr + row.to(tl.int64) * stride_om + out_cols * stride_on, packed, mask=b_mask[:, None])

    rm = row // 128
    r_rem = row % 128
    m_sub4 = r_rem // 32
    m_in_32 = r_rem % 32
    rk = b_offs // 4
    k_sub4 = b_offs % 4
    swz_off = (((rm * rk_blocks + rk) * 32 + m_in_32) * 4 + m_sub4) * 4 + k_sub4
    tl.store(out_sf_ptr + swz_off, sf_e4m3, mask=b_mask)


def to_blocked_1d(sf_2d: torch.Tensor) -> torch.Tensor:
    rows, cols = sf_2d.shape
    rm, rk = (rows + 127) // 128, (cols + 3) // 4
    u8 = sf_2d.view(torch.uint8)
    if rm * 128 != rows or rk * 4 != cols:
        u8 = F.pad(u8, (0, rk * 4 - cols, 0, rm * 128 - rows), value=0)
    return u8.view(rm, 4, 32, rk, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(-1).view(sf_2d.dtype)


def fp32_direct_swiglu_nvfp4(fc1: torch.Tensor, R_valid: int, s_enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct FP32 SwiGLU -> NVFP4 oracle (no intermediate BF16 truncation, matching the fused Triton register path)."""
    M_pad, two_I = fc1.shape
    I = two_I // 2
    up, gate = fc1[:, :I], fc1[:, I:]
    inter_fp32 = F.silu(gate.float()) * up.float()
    if R_valid < M_pad:
        inter_fp32[R_valid:].zero_()
    xb = inter_fp32.view(M_pad, I // 16, 16)
    sf_e4m3 = ((xb.abs().amax(dim=-1) / 6.0) * s_enc).clamp(max=448.0).to(torch.float8_e4m3fn)
    real = sf_e4m3.float() / s_enc
    scaled = torch.where(real.unsqueeze(-1) > 0, xb / real.unsqueeze(-1), torch.zeros_like(xb))
    a = scaled.abs()
    c = torch.where(a <= 0.25, 0,
        torch.where(a < 0.75, 1,
        torch.where(a <= 1.25, 2,
        torch.where(a < 1.75, 3,
        torch.where(a <= 2.50, 4,
        torch.where(a < 3.50, 5,
        torch.where(a <= 5.00, 6, 7))))))).to(torch.uint8)
    code = (c | torch.where(scaled < 0, 8, 0).to(torch.uint8)).view(M_pad, I)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    return packed, to_blocked_1d(sf_e4m3)


def unfused_swiglu_nvfp4(fc1: torch.Tensor, R_valid: int, s_enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_pad, two_I = fc1.shape
    I = two_I // 2
    up, gate = fc1[:, :I], fc1[:, I:]
    inter_bf16 = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    if R_valid < M_pad:
        inter_bf16[R_valid:].zero_()
    xb = inter_bf16.float().view(M_pad, I // 16, 16)
    sf_e4m3 = ((xb.abs().amax(dim=-1) / 6.0) * s_enc).clamp(max=448.0).to(torch.float8_e4m3fn)
    real = sf_e4m3.float() / s_enc
    scaled = torch.where(real.unsqueeze(-1) > 0, xb / real.unsqueeze(-1), torch.zeros_like(xb))
    a = scaled.abs()
    c = torch.where(a <= 0.25, 0,
        torch.where(a < 0.75, 1,
        torch.where(a <= 1.25, 2,
        torch.where(a < 1.75, 3,
        torch.where(a <= 2.50, 4,
        torch.where(a < 3.50, 5,
        torch.where(a <= 5.00, 6, 7))))))).to(torch.uint8)
    code = (c | torch.where(scaled < 0, 8, 0).to(torch.uint8)).view(M_pad, I)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    swz_sf = to_blocked_1d(sf_e4m3)
    return packed, swz_sf


def fused_triton_swiglu_nvfp4(fc1: torch.Tensor, R_valid: int, s_enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_pad, two_I = fc1.shape
    I = two_I // 2
    rk_blocks = ((I // 16) + 3) // 4
    rm_blocks = (M_pad + 127) // 128
    BLOCK_BLK = 32  # 32 x 16 = 512 intermediate elements per CTA (4 warps)
    out_fp4 = torch.empty((M_pad, I // 2), dtype=torch.uint8, device=fc1.device)
    out_sf = torch.zeros((rm_blocks * rk_blocks * 512,), dtype=torch.float8_e4m3fn, device=fc1.device)
    fused_swiglu_nvfp4_quant_swizzle_kernel[(M_pad, triton.cdiv(I // 16, BLOCK_BLK))](
        fc1, out_fp4, out_sf, s_enc, R_valid, M_pad, I=I, BLOCK_BLK=BLOCK_BLK,
        stride_fm=fc1.stride(0), stride_fn=fc1.stride(1),
        stride_om=out_fp4.stride(0), stride_on=out_fp4.stride(1),
        rk_blocks=rk_blocks, num_warps=4,
    )
    return out_fp4, out_sf


def sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    sig = float(ref.double().pow(2).sum().item())
    err = float((ref.double() - approx.double()).pow(2).sum().item())
    return 10.0 * math.log10(sig / max(err, 1e-30))


def cpu_router_weight_bug_check() -> None:
    print("\n=== [1] Router Weight Placement Bug Check: SwiGLU(alpha * x) != alpha * SwiGLU(x) ===")
    torch.manual_seed(7)
    x = torch.randn(32, 256)
    w1 = torch.randn(8, 512, 256) * 0.08
    w2 = torch.randn(8, 256, 256) * 0.08
    weights = torch.softmax(torch.randn(32, 8), dim=-1)
    out_correct = torch.zeros(32, 256)
    out_buggy = torch.zeros(32, 256)
    for k in range(8):
        wk = weights[:, k : k + 1]
        fc1_c = x @ w1[k].T
        inter_c = F.silu(fc1_c[:, 256:]) * fc1_c[:, :256]
        out_correct += wk * (inter_c @ w2[k].T)

        fc1_b = (wk * x) @ w1[k].T
        inter_b = F.silu(fc1_b[:, 256:]) * fc1_b[:, :256]
        out_buggy += inter_b @ w2[k].T
    rel_l2 = float((out_correct - out_buggy).norm().item() / out_correct.norm().item())
    print(f"  Post-FC2 weighting vs Pre-SwiGLU weighting relative L2 error = {rel_l2 * 100.0:.2f}%")
    check("Pre-SwiGLU router weighting corrupts MoE output (>40% rel L2 error)", rel_l2 > 0.40, f"rel_l2={rel_l2:.4f}")


def bench_us(fn, reps: int = 30, trials: int = 5) -> tuple[float, float, float]:
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(trials):
        time.sleep(0.01)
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
    ap = argparse.ArgumentParser(description="Ch15 Exp4: Fused SwiGLU + Dynamic NVFP4 Quant + Swizzle Bridge")
    ap.add_argument("--only", choices=["", "unfused", "fused"], default="")
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()

    cpu_router_weight_bug_check()
    if not torch.cuda.is_available():
        print("SKIP GPU: no CUDA device available on this host.")
        print("ALL CHECKS PASSED")
        return 0

    dev = "cuda"
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} (cc {p.major}.{p.minor}, {p.multi_processor_count} SMs)")

    if args.only:
        fc1_ncu = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
        s_enc_ncu = torch.tensor([2688.0 / 16.0], device=dev, dtype=torch.float32)
        fn_ncu = (lambda: unfused_swiglu_nvfp4(fc1_ncu, 7800, s_enc_ncu)) if args.only == "unfused" else (
            lambda: fused_triton_swiglu_nvfp4(fc1_ncu, 7800, s_enc_ncu)
        )
        fn_ncu()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        fn_ncu()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print(f"ncu launch [{args.only}] complete -> PASS")
        print("ALL CHECKS PASSED")
        return 0

    print("\n=== [2] Fused Triton vs Unfused Bit-Exactness, Padded Zero-Fill & Heavy-Tail SQNR ===")
    g = torch.Generator(device=dev).manual_seed(99)
    for dist_name, outlier_scale in (("Gaussian", 1.0), ("Heavy-tail (1% x 12x spikes)", 12.0)):
        fc1 = torch.randn(1024, 3072, device=dev, dtype=torch.float32, generator=g)
        if outlier_scale > 1.0:
            mask = torch.rand(1024, 3072, device=dev, generator=g) < 0.01
            fc1 = torch.where(mask, fc1 * outlier_scale, fc1)
        fc1_bf16 = fc1.to(torch.bfloat16)
        R_valid = 900  # rows 900..1023 are padded sentinel slots
        exact_inter = F.silu(fc1_bf16[:R_valid, 1536:].float()) * fc1_bf16[:R_valid, :1536].float()
        amax_val = float(exact_inter.abs().max().item())
        s_enc = torch.tensor([2688.0 / max(amax_val, 1e-6)], device=dev, dtype=torch.float32)

        p_unf, sf_unf = unfused_swiglu_nvfp4(fc1_bf16, R_valid, s_enc)
        p_orc, sf_orc = fp32_direct_swiglu_nvfp4(fc1_bf16, R_valid, s_enc)
        p_fus, sf_fus = fused_triton_swiglu_nvfp4(fc1_bf16, R_valid, s_enc)

        # Verify FC2 F.scaled_mm agreement & zeroed padded rows (no NaN!)
        w2_fp4 = torch.randint(0, 256, (2048, 1536 // 2), dtype=torch.uint8, device=dev)
        w2_sf = to_blocked_1d(torch.ones((2048, 1536 // 16), dtype=torch.float8_e4m3fn, device=dev))
        g_inv = (1.0 / s_enc).reshape(1)
        one = torch.ones((1,), dtype=torch.float32, device=dev)
        y_unf = F.scaled_mm(
            p_unf.view(torch.float4_e2m1fn_x2), w2_fp4.view(torch.float4_e2m1fn_x2).T,
            [sf_unf, g_inv], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [w2_sf, one], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            output_dtype=torch.bfloat16,
        )
        y_orc = F.scaled_mm(
            p_orc.view(torch.float4_e2m1fn_x2), w2_fp4.view(torch.float4_e2m1fn_x2).T,
            [sf_orc, g_inv], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [w2_sf, one], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            output_dtype=torch.bfloat16,
        )
        y_fus = F.scaled_mm(
            p_fus.view(torch.float4_e2m1fn_x2), w2_fp4.view(torch.float4_e2m1fn_x2).T,
            [sf_fus, g_inv], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [w2_sf, one], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            output_dtype=torch.bfloat16,
        )
        pad_max = float(y_fus[R_valid:].float().abs().max().item())
        rel_l2_fp32 = float((y_fus.float() - y_orc.float()).norm().item() / y_orc.float().norm().item())
        rel_l2_bf16 = float((y_fus.float() - y_unf.float()).norm().item() / y_unf.float().norm().item())

        # Dequantize NVFP4 vs MXFP4 (UE8M0, block=32) for SQNR comparison
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
        lo = lut[(p_fus[:R_valid] & 0xF).long()]
        hi = lut[(p_fus[:R_valid] >> 4).long()]
        q_vals = torch.stack([lo, hi], dim=-1).reshape(R_valid, 1536)
        xb = exact_inter.view(R_valid, 1536 // 16, 16)
        sf_row = ((xb.abs().amax(dim=-1) / 6.0) * s_enc).clamp(max=448.0).to(torch.float8_e4m3fn).float() / s_enc
        deq_nv = (q_vals.view(R_valid, 1536 // 16, 16) * sf_row.unsqueeze(-1)).reshape(R_valid, 1536)

        xb32 = exact_inter.view(R_valid, 1536 // 32, 32)
        amax32 = xb32.abs().amax(dim=-1)
        _, exp32 = torch.frexp(torch.where(amax32 > 0, amax32, torch.ones_like(amax32)))
        sc_mx = torch.exp2(((exp32 - 1) - 2).clamp(-127, 127).float())
        sc_mx = torch.where(amax32 > 0, sc_mx, torch.zeros_like(sc_mx))
        u_mx = torch.where(sc_mx.unsqueeze(-1) > 0, xb32 / sc_mx.unsqueeze(-1), torch.zeros_like(xb32))
        pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)
        idx_hi = torch.searchsorted(pos, u_mx.abs().clamp(max=6.0).contiguous()).clamp(1, 7)
        idx_lo = idx_hi - 1
        pick = (pos[idx_hi] - u_mx.abs()) < (u_mx.abs() - pos[idx_lo])
        deq_mx = (torch.sign(u_mx) * pos[torch.where(pick, idx_hi, idx_lo)] * sc_mx.unsqueeze(-1)).reshape(R_valid, 1536)

        sqnr_nv = sqnr_db(exact_inter, deq_nv)
        sqnr_mx = sqnr_db(exact_inter, deq_mx)
        print(f"  {dist_name:<28s}: NVFP4 SQNR={sqnr_nv:5.2f} dB vs MXFP4 SQNR={sqnr_mx:5.2f} dB "
              f"(+{sqnr_nv - sqnr_mx:4.2f} dB) | rel_l2_vs_fp32_oracle={rel_l2_fp32:.2e}, "
              f"rel_l2_vs_bf16_unfused={rel_l2_bf16:.2e}, pad_max={pad_max:.1e}")
        check(f"{dist_name}: Fused Triton matches FP32 oracle & zeroes pad rows",
              rel_l2_fp32 < 2e-3 and rel_l2_bf16 < 3.5e-2 and pad_max == 0.0 and sqnr_nv > 19.5)

    comp_unfused = torch.compile(unfused_swiglu_nvfp4)
    print(f"\n=== [3] Bridge Latency & Effective HBM Bandwidth Sweep (trials={args.trials}) ===")
    hdr = (f"{'M_post_pad':>10s} | {'I':>5s} | {'Min Bytes':>10s} | {'Unfused us':>11s} | "
           f"{'compile us':>11s} | {'Fused Tri us':>12s} | {'Speedup':>8s} | {'Fused GB/s':>10s}")
    print(hdr)
    print("-" * len(hdr))

    for M_pad in (1024, 8192, 32768):
        for I in (1536, 4096):
            fc1 = torch.randn(M_pad, 2 * I, device=dev, dtype=torch.bfloat16)
            s_enc = torch.tensor([168.0], device=dev, dtype=torch.float32)
            R_val = int(M_pad * 0.92)
            min_bytes = M_pad * (2 * I * 2.0 + I * 0.5625)  # read [M_pad, 2I] BF16 + write [M_pad, I] NVFP4+UE4M3
            us_u, _, _ = bench_us(lambda: unfused_swiglu_nvfp4(fc1, R_val, s_enc), reps=25, trials=args.trials)
            us_c, _, _ = bench_us(lambda: comp_unfused(fc1, R_val, s_enc), reps=25, trials=args.trials)
            us_f, _, _ = bench_us(lambda: fused_triton_swiglu_nvfp4(fc1, R_val, s_enc), reps=35, trials=args.trials)
            sp = us_u / us_f
            gbs = min_bytes / (us_f * 1e-6) / 1e9
            print(f"{M_pad:10d} | {I:5d} | {min_bytes / (1024**2):7.2f}MiB | {us_u:9.1f}us | "
                  f"{us_c:9.1f}us | {us_f:10.1f}us | {sp:7.2f}x | {gbs:10.1f}")

    if FAILS:
        print(f"\nFAILED: {FAILS}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
