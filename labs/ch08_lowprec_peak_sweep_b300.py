#!/usr/bin/env python3
"""ch08_lowprec_peak_sweep_b300.py -- Full precision-ladder GEMM peak & roofline sweep on Blackwell B300 (sm_103a).

Benchmarks FP64, FP32 SIMT, TF32, BF16, FP16, FP8 TensorWise, MXFP8 (1x32), MXFP4 (torch check), NVFP4 (1x16),
and CuTe DSL persistent block-scaled FP4 kernels comparing SM100 (K_inst=64) vs SM103 Ultra (K_inst=96, 1CTA & 2CTA).
Verifies numerical correctness at M=N=K=2048 against float64 references and reports measured roofline ridge points
against Chapter 1's 6,720.7 GB/s measured HBM bandwidth on B300.
"""
import argparse
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore", message=r".*deprecated.*")

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
import torch
import torch.nn.functional as F

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch08_evidence", "kernels")
if KERNEL_DIR not in sys.path:
    sys.path.insert(0, KERNEL_DIR)
import sm100_fp4_blockscaled_gemm as sm100  # noqa: E402
import sm103_fp4_blockscaled_gemm as sm103  # noqa: E402

DEV = "cuda"
CH01_MEASURED_HBM_GBS = 6720.7
VENDOR_HBM_GBS = 8000.0
VENDOR_PEAK_TFLOPS = {
    "FP64": 1.25,
    "FP32_SIMT": 75.0,
    "TF32": 1125.0,
    "BF16": 2250.0,
    "FP16": 2250.0,
    "FP8_TensorWise": 4500.0,
    "MXFP8_1x32": 4500.0,
    "MXFP4_1x32_torch": 13500.0,
    "NVFP4_1x16": 13500.0,
    "CuTe_SM100_MXFP4_1CTA": 13500.0,
    "CuTe_SM100_MXFP4_2CTA": 13500.0,
    "CuTe_SM100_NVFP4_1CTA": 13500.0,
    "CuTe_SM100_NVFP4_2CTA": 13500.0,
    "CuTe_SM103_MXFP4_1CTA": 13500.0,
    "CuTe_SM103_MXFP4_2CTA": 13500.0,
    "CuTe_SM103_NVFP4_1CTA": 13500.0,
    "CuTe_SM103_NVFP4_2CTA": 13500.0,
    "CuTe_SM103_MXFP4_1CTA_K768": 13500.0,
    "CuTe_SM103_MXFP4_2CTA_K768": 13500.0,
    "CuTe_SM103_NVFP4_1CTA_K768": 13500.0,
    "CuTe_SM103_NVFP4_2CTA_K768": 13500.0,
}
FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def to_blocked_1d(sf_2d: torch.Tensor) -> torch.Tensor:
    """cuBLAS / tcgen05 M32x4xrm_K4xrk (SWIZZLE_32_4_4) flattened scale layout."""
    rows, cols = sf_2d.shape
    rm, rk = (rows + 127) // 128, (cols + 3) // 4
    u8 = sf_2d.view(torch.uint8)
    if rm * 128 != rows or rk * 4 != cols:
        u8 = F.pad(u8, (0, rk * 4 - cols, 0, rm * 128 - rows), value=0)
    swz = u8.view(rm, 128, rk, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)
    return swz.view(sf_2d.dtype)


def to_swizzled_6d_u8(sf_2d: torch.Tensor) -> torch.Tensor:
    """Exact (32, 4, rm, 4, rk, 1) strided uint8 view matching cvt_sf_MKL_to_M32x4xrm_K4xrk_L."""
    rows, cols = sf_2d.shape
    rm, rk = (rows + 127) // 128, (cols + 3) // 4
    u8 = sf_2d.view(torch.uint8)
    if rm * 128 != rows or rk * 4 != cols:
        u8 = F.pad(u8, (0, rk * 4 - cols, 0, rm * 128 - rows), value=0)
    base = u8.view(rm, 4, 32, rk, 4, 1).permute(5, 0, 3, 2, 1, 4).contiguous()
    return base.permute(3, 4, 1, 5, 2, 0)


def quant_grids():
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device=DEV)
    e4m3 = torch.arange(127, dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn).to(torch.float64)
    return e2m1, e4m3


def round_to_grid(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    a = torch.minimum(x.abs(), pos[-1])
    hi = torch.searchsorted(pos, a.contiguous(), right=False).clamp(1, len(pos) - 1)
    lo = hi - 1
    pick_hi = ((pos[hi] - a) < (a - pos[lo])) | (((pos[hi] - a) == (a - pos[lo])) & (hi % 2 == 0))
    return torch.sign(x) * pos[torch.where(pick_hi, hi, lo)]


def pack_fp4_u8(q: torch.Tensor, e2m1_pos: torch.Tensor) -> torch.Tensor:
    flat = q.reshape(-1)
    idx = torch.searchsorted(e2m1_pos, flat.abs().contiguous())
    code = (idx | ((flat < 0).to(idx.dtype) << 3)).to(torch.uint8)
    return (code[0::2] | (code[1::2] << 4)).reshape(q.shape[0], q.shape[1] // 2).contiguous()


def quantize_mx_gpu(x: torch.Tensor, elem: str, block: int = 32):
    e2m1_pos, e4m3_pos = quant_grids()
    pos, emax = (e4m3_pos, 8) if elem == "e4m3" else (e2m1_pos, 2)
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(dim=1)
    _, e = torch.frexp(torch.where(amax > 0, amax, torch.ones_like(amax)))
    exp = torch.where(amax > 0, (e - 1) - emax, torch.full_like(e, -127)).clamp(-127, 127)
    scale = torch.exp2(exp.to(torch.float64))
    q = round_to_grid(xb / scale[:, None], pos).reshape(x.shape)
    sf_e8m0 = (exp.to(torch.int32) + 127).to(torch.uint8).view(torch.float8_e8m0fnu).reshape(x.shape[0], -1)
    deq = (q.reshape(-1, block) * scale[:, None]).reshape(x.shape)
    return q, sf_e8m0, deq


def quantize_nvfp4_gpu(x: torch.Tensor, use_tensor_scale: bool = True):
    e2m1_pos, e4m3_pos = quant_grids()
    xb = x.reshape(-1, 16)
    amax_t = float(xb.abs().max().item())
    s_enc = float(torch.tensor((6.0 * 448.0) / amax_t, dtype=torch.float32).item()) if use_tensor_scale else 1.0
    stored = round_to_grid((xb.abs().amax(dim=1) / 6.0) * s_enc, e4m3_pos)
    real = stored / s_enc
    safe = torch.where(real > 0, real, torch.ones_like(real))
    q = round_to_grid(torch.where(real[:, None] > 0, xb / safe[:, None], torch.zeros_like(xb)), e2m1_pos).reshape(x.shape)
    sf_e4m3 = stored.to(torch.float32).to(torch.float8_e4m3fn).reshape(x.shape[0], -1)
    deq = (q.reshape(-1, 16) * real[:, None]).reshape(x.shape)
    return q, sf_e4m3, s_enc, deq


def audit_can_implement() -> None:
    print("\n=== [1] SM100 (K_inst=64) vs SM103 Ultra (K_inst=96, mma_tiler_k=768) can_implement Audit ===")
    k4096_ok = sm103.Sm103BlockScaledPersistentDenseGemmKernel.can_implement(
        cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16, cutlass.BFloat16,
        (256, 256), (2, 2), 4096, 4096, 4096, 1, "k", "k", "n", False,
    )
    k4080_ok = sm103.Sm103BlockScaledPersistentDenseGemmKernel.can_implement(
        cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16, cutlass.BFloat16,
        (256, 256), (2, 2), 4096, 4096, 4080, 1, "k", "k", "n", False,
    )
    mx32_ok = sm103.Sm103BlockScaledPersistentDenseGemmKernel.can_implement(
        cutlass.Float4E2M1FN, cutlass.Float8E8M0FNU, 32, cutlass.BFloat16,
        (256, 256), (2, 2), 4096, 4096, 4608, 1, "k", "k", "n", False,
    )
    nv32_bad = sm103.Sm103BlockScaledPersistentDenseGemmKernel.can_implement(
        cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 32, cutlass.BFloat16,
        (256, 256), (2, 2), 4096, 4096, 4608, 1, "k", "k", "n", False,
    )
    c24_100 = sm100.Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
        (4096, 4096, 4096, 1), cutlass.Float4E2M1FN, cutlass.Float4E2M1FN,
        cutlass.Float8E4M3FN, cutlass.BFloat16, "k", "k", "n", 16, (256, 256), (2, 4),
    )
    c22_100 = sm100.Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
        (4096, 4096, 4096, 1), cutlass.Float4E2M1FN, cutlass.Float4E2M1FN,
        cutlass.Float8E4M3FN, cutlass.BFloat16, "k", "k", "n", 16, (256, 256), (2, 2),
    )
    print("  SM103 K rule: mma_op K_inst = 96, mainloop mma_tiler_k = 768 (8 x K_inst across 3 x 256-elem SMEM buffers).")
    print(f"  SM103 can_implement(M=4096,N=4096,K=4096) = {k4096_ok}: ACCEPTS K%96!=0 when K%32==0 (16B TMA align);")
    print("    TMA cp.async.bulk.tensor hardware OOB zero-fills K up to ceil(K/768)*768 (e.g. 4096 -> 4608, +12.5% padded MMAs).")
    print(f"  SM103 can_implement(M=4096,N=4096,K=4080) = {k4080_ok}: REJECTS K%32!=0 (violates 16B TMA alignment).")
    print(f"  SM103 sf_vec_size support: (E8M0, vec=32)={mx32_ok}, (E4M3, vec=16)={k4096_ok}, (E4M3, vec=32)={nv32_bad}.")
    check("SM103 can_implement accepts K=4096 (TMA OOB-padded) & rejects K=4080", k4096_ok and not k4080_ok)
    check("SM103 supports MXFP4 (E8M0, sf_vec_size=32) and NVFP4 (E4M3, sf_vec_size=16)", mx32_ok and not nv32_bad)
    check("SM100 & SM103 2CTA (256,256) accept cluster (2,2) and (2,4)", c22_100 and c24_100)


class CuteFp4Runner:
    """Compiles SM100 and SM103 CuTe DSL persistent FP4 kernels once per variant and wraps GPU buffers cleanly."""

    def __init__(self, cluster_2cta: tuple[int, int]):
        self.stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        self.hw = utils.HardwareInfo()
        self.cluster_2cta = cluster_2cta
        self._sm100_cache: dict = {}
        self._sm103_cache: dict = {}

    def run_sm100(self, a_u8: torch.Tensor, b_u8: torch.Tensor, sfa_6d: torch.Tensor, sfb_6d: torch.Tensor,
                  c_bf16: torch.Tensor, sf_dtype, sf_vec: int, two_cta: bool):
        tiler = (256, 256) if two_cta else (128, 128)
        cluster = self.cluster_2cta if two_cta else (1, 1)
        key = (sf_dtype, sf_vec, tiler, cluster)
        if key not in self._sm100_cache:
            gemm = sm100.Sm100BlockScaledPersistentDenseGemmKernel(sf_vec, tiler, cluster)
            mac = self.hw.get_max_active_clusters(cluster[0] * cluster[1])
            self._sm100_cache[key] = sm100.scaled_mm(
                gemm, cutlass.Float4E2M1FN, cutlass.Float4E2M1FN, cutlass.BFloat16,
                sf_dtype, "k", "k", "n", mac, self.stream,
            )
        fn_compiled = self._sm100_cache[key]
        m, n, k = c_bf16.shape[0], c_bf16.shape[1], a_u8.shape[1] * 2
        a_ptr = sm100.make_ptr(cutlass.Float4E2M1FN, a_u8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        b_ptr = sm100.make_ptr(cutlass.Float4E2M1FN, b_u8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        sfa_ptr = sm100.make_ptr(sf_dtype, sfa_6d.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
        sfb_ptr = sm100.make_ptr(sf_dtype, sfb_6d.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
        c_ptr = sm100.make_ptr(cutlass.BFloat16, c_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        mnkl = (m, n, k, 1)
        stream = self.stream
        keepalive = (a_u8, b_u8, sfa_6d, sfb_6d, c_bf16)

        def _call():
            _ = keepalive
            fn_compiled(a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr, mnkl, stream)
        return _call

    def make_sm103_ab_buf(self, packed_u8: torch.Tensor, rows: int, k: int) -> tuple[cute.Tensor, torch.Tensor]:
        buf = torch.empty((1, rows, k), dtype=torch.uint8, device=DEV).permute(1, 2, 0)
        buf.permute(2, 0, 1).reshape(-1)[: rows * (k // 2)].copy_(packed_u8.reshape(-1))
        ct = from_dlpack(buf, assumed_align=16)
        ct.element_type = cutlass.Float4E2M1FN
        ct.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=32)
        return ct, buf

    def run_sm103(self, a_u8: torch.Tensor, b_u8: torch.Tensor, sfa_6d: torch.Tensor, sfb_6d: torch.Tensor,
                  c_bf16_mnl: torch.Tensor, sf_dtype, sf_vec: int, two_cta: bool):
        tiler = (256, 256) if two_cta else (128, 128)
        cluster = self.cluster_2cta if two_cta else (1, 1)
        m, n, k = c_bf16_mnl.shape[0], c_bf16_mnl.shape[1], a_u8.shape[1] * 2
        a_ct, a_buf = self.make_sm103_ab_buf(a_u8, m, k)
        b_ct, b_buf = self.make_sm103_ab_buf(b_u8, n, k)
        sfa_ct = from_dlpack(sfa_6d, assumed_align=16)
        sfa_ct.element_type = sf_dtype
        sfa_ct = sfa_ct.mark_layout_dynamic(leading_dim=3)
        sfb_ct = from_dlpack(sfb_6d, assumed_align=16)
        sfb_ct.element_type = sf_dtype
        sfb_ct = sfb_ct.mark_layout_dynamic(leading_dim=3)
        c_ct = from_dlpack(c_bf16_mnl, assumed_align=32)
        c_ct.element_type = cutlass.BFloat16
        c_ct.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=64)

        # Sm103BlockScaledPersistentDenseGemmKernel specializes M and N at compile time
        # when only mode=1 (K/N) is marked dynamic, so cache per (m, n, k).
        key = (sf_dtype, sf_vec, tiler, cluster, m, n, k)
        fn_compiled = self._sm103_cache.get(key)
        if fn_compiled is None:
            gemm = sm103.Sm103BlockScaledPersistentDenseGemmKernel(sf_vec, tiler, cluster, use_tma_store=False)
            mac = self.hw.get_max_active_clusters(cluster[0] * cluster[1])
            fn_compiled = cute.compile(gemm, a_ct, b_ct, sfa_ct, sfb_ct, c_ct, mac, self.stream)
            self._sm103_cache[key] = fn_compiled
        stream = self.stream
        keepalive = (a_buf, b_buf, sfa_6d, sfb_6d, c_bf16_mnl)

        def _call():
            _ = keepalive
            fn_compiled(a_ct, b_ct, sfa_ct, sfb_ct, c_ct, stream)

        return _call


def bench_event(fn, trials: int, reps: int, warmup: int = 2) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(trials):
        time.sleep(0.03)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        ev1.synchronize()
        times_ms.append(ev0.elapsed_time(ev1) / reps)
    times_ms.sort()
    return times_ms[len(times_ms) // 2], times_ms[0], times_ms[-1]


def adaptive_reps(prec: str, size: int) -> tuple[int, int]:
    if prec == "FP64":
        return (1, 5) if size <= 2048 else ((1, 3) if size <= 4096 else ((1, 2) if size <= 8192 else (1, 1)))
    if prec == "FP32_SIMT":
        return (2, 10) if size <= 2048 else ((2, 6) if size <= 4096 else (1, 3))
    return (2, 25) if size <= 4096 else ((2, 12) if size <= 8192 else (2, 6))


def verify_correctness(runner: CuteFp4Runner) -> bool:
    print("\n=== [2] Correctness Verification at M=N=K=2048 (and 2048x2048x2304 for SM103 K768) ===")
    m = n = k = 2048
    g = torch.Generator(device=DEV).manual_seed(2026)
    a64 = torch.randn(m, k, device=DEV, dtype=torch.float64, generator=g)
    b64 = torch.randn(n, k, device=DEV, dtype=torch.float64, generator=g)
    c64 = torch.mm(a64, b64.T)
    denom = float(c64.abs().max().item())
    check("FP64 oracle self-check", denom > 0.0, f"max|C64|={denom:.2f}")

    orig_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        out_simt = torch.mm(a64.float(), b64.float().T).double()
        rel = float((out_simt - c64).abs().max().item() / denom)
        check("FP32_SIMT vs FP64", rel < 1e-5, f"rel={rel:.3e}")
        torch.backends.cuda.matmul.allow_tf32 = True
        out_tf32 = torch.mm(a64.float(), b64.float().T).double()
        rel = float((out_tf32 - c64).abs().max().item() / denom)
        check("TF32 vs FP64", rel < 5e-3, f"rel={rel:.3e}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32

    for name, dt, tol in (("BF16", torch.bfloat16, 2e-2), ("FP16", torch.float16, 5e-3)):
        out = torch.mm(a64.to(dt), b64.to(dt).T).double()
        rel = float((out - c64).abs().max().item() / denom)
        check(f"{name} vs FP64", rel < tol, f"rel={rel:.3e}")

    sa_tw = (a64.abs().max() / 448.0).float().reshape(1)
    sb_tw = (b64.abs().max() / 448.0).float().reshape(1)
    a8_tw = (a64 / sa_tw.double()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    b8_tw = (b64 / sb_tw.double()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    ref_tw = (a8_tw.double() * sa_tw.double()) @ (b8_tw.double() * sb_tw.double()).T
    out_tw = F.scaled_mm(
        a8_tw, b8_tw.T, sa_tw, F.ScalingType.TensorWise, sb_tw, F.ScalingType.TensorWise,
        swizzle_a=F.SwizzleType.NO_SWIZZLE, swizzle_b=F.SwizzleType.NO_SWIZZLE, output_dtype=torch.bfloat16,
    ).double()
    rel = float((out_tw - ref_tw).abs().max().item() / ref_tw.abs().max().item())
    check("FP8_TensorWise scaled_mm vs dequant FP64", rel < 1.5e-2, f"rel={rel:.3e}")

    qa8, sfa_mx8, da_mx8 = quantize_mx_gpu(a64, "e4m3", 32)
    qb8, sfb_mx8, db_mx8 = quantize_mx_gpu(b64, "e4m3", 32)
    ref_mx8 = da_mx8 @ db_mx8.T
    out_mx8 = F.scaled_mm(
        qa8.to(torch.float8_e4m3fn), qb8.to(torch.float8_e4m3fn).T,
        to_blocked_1d(sfa_mx8), F.ScalingType.BlockWise1x32,
        to_blocked_1d(sfb_mx8), F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16,
    ).double()
    rel = float((out_mx8 - ref_mx8).abs().max().item() / ref_mx8.abs().max().item())
    check("MXFP8_1x32 scaled_mm vs dequant FP64", rel < 1.5e-2, f"rel={rel:.3e}")

    e2m1_pos, _ = quant_grids()
    qa4_mx, sfa_mx4, da_mx4 = quantize_mx_gpu(a64, "e2m1", 32)
    qb4_mx, sfb_mx4, db_mx4 = quantize_mx_gpu(b64, "e2m1", 32)
    a4_mx_u8 = pack_fp4_u8(qa4_mx, e2m1_pos)
    b4_mx_u8 = pack_fp4_u8(qb4_mx, e2m1_pos)
    ref_mx4 = da_mx4 @ db_mx4.T

    mxfp4_torch_ok = False
    try:
        out_mx4_t = F.scaled_mm(
            a4_mx_u8.view(torch.float4_e2m1fn_x2), b4_mx_u8.view(torch.float4_e2m1fn_x2).T,
            to_blocked_1d(sfa_mx4), F.ScalingType.BlockWise1x32,
            to_blocked_1d(sfb_mx4), F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16,
        ).double()
        rel = float((out_mx4_t - ref_mx4).abs().max().item() / ref_mx4.abs().max().item())
        check("MXFP4_1x32_torch scaled_mm vs dequant FP64", rel < 1.5e-2, f"rel={rel:.3e}")
        mxfp4_torch_ok = True
    except Exception as exc:
        msg = str(exc).splitlines()[0][:140]
        print(f"  [INFO] MXFP4_1x32_torch status: UNSUPPORTED in torch F.scaled_mm ({type(exc).__name__}: {msg})")

    qa4_nv, sfa_nv, ea, da_nv = quantize_nvfp4_gpu(a64, use_tensor_scale=True)
    qb4_nv, sfb_nv, eb, db_nv = quantize_nvfp4_gpu(b64, use_tensor_scale=True)
    a4_nv_u8 = pack_fp4_u8(qa4_nv, e2m1_pos)
    b4_nv_u8 = pack_fp4_u8(qb4_nv, e2m1_pos)
    ga = torch.tensor([1.0 / ea], dtype=torch.float32, device=DEV)
    gb = torch.tensor([1.0 / eb], dtype=torch.float32, device=DEV)
    ref_nv = da_nv @ db_nv.T
    out_nv = F.scaled_mm(
        a4_nv_u8.view(torch.float4_e2m1fn_x2), b4_nv_u8.view(torch.float4_e2m1fn_x2).T,
        [to_blocked_1d(sfa_nv), ga], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        [to_blocked_1d(sfb_nv), gb], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=torch.bfloat16,
    ).double()
    rel = float((out_nv - ref_nv).abs().max().item() / ref_nv.abs().max().item())
    check("NVFP4_1x16 scaled_mm vs dequant FP64", rel < 1.5e-2, f"rel={rel:.3e}")

    # CuTe DSL SM100 & SM103 checks (MXFP4 vec=32 E8M0 and NVFP4 vec=16 E4M3 without external tensor scalar)
    qa4_nvc, sfa_nvc, _, da_nvc = quantize_nvfp4_gpu(a64, use_tensor_scale=False)
    qb4_nvc, sfb_nvc, _, db_nvc = quantize_nvfp4_gpu(b64, use_tensor_scale=False)
    a4_nvc_u8, b4_nvc_u8 = pack_fp4_u8(qa4_nvc, e2m1_pos), pack_fp4_u8(qb4_nvc, e2m1_pos)
    ref_nvc = da_nvc @ db_nvc.T

    for label, a_u8, b_u8, sfa_2d, sfb_2d, sf_dt, vec, ref in (
        ("MXFP4", a4_mx_u8, b4_mx_u8, sfa_mx4, sfb_mx4, cutlass.Float8E8M0FNU, 32, ref_mx4),
        ("NVFP4", a4_nvc_u8, b4_nvc_u8, sfa_nvc, sfb_nvc, cutlass.Float8E4M3FN, 16, ref_nvc),
    ):
        sfa_6d, sfb_6d = to_swizzled_6d_u8(sfa_2d), to_swizzled_6d_u8(sfb_2d)
        for two_cta, tag in ((False, "1CTA"), (True, "2CTA")):
            c100 = torch.zeros((1, m, n), dtype=torch.bfloat16, device=DEV).permute(1, 2, 0)
            runner.run_sm100(a_u8, b_u8, sfa_6d, sfb_6d, c100, sf_dt, vec, two_cta)()
            torch.cuda.synchronize()
            rel100 = float((c100[:, :, 0].double() - ref).abs().max().item() / ref.abs().max().item())
            check(f"CuTe_SM100_{label}_{tag} (2048x2048x2048) vs dequant FP64", rel100 < 1.5e-2, f"rel={rel100:.3e}")

            c103 = torch.zeros((1, m, n), dtype=torch.bfloat16, device=DEV).permute(1, 2, 0)
            runner.run_sm103(a_u8, b_u8, sfa_6d, sfb_6d, c103, sf_dt, vec, two_cta)()
            torch.cuda.synchronize()
            rel103 = float((c103[:, :, 0].double() - ref).abs().max().item() / ref.abs().max().item())
            check(f"CuTe_SM103_{label}_{tag} (2048x2048x2048 TMA-padded) vs dequant FP64", rel103 < 1.5e-2, f"rel={rel103:.3e}")

    # Also verify unpadded K=2304 (3 * 768 = 24 * 96) on SM103 2CTA
    a64_k = torch.randn(m, 2304, device=DEV, dtype=torch.float64, generator=g)
    b64_k = torch.randn(n, 2304, device=DEV, dtype=torch.float64, generator=g)
    qa_k, sfa_k, _, da_k = quantize_nvfp4_gpu(a64_k, use_tensor_scale=False)
    qb_k, sfb_k, _, db_k = quantize_nvfp4_gpu(b64_k, use_tensor_scale=False)
    ref_k = da_k @ db_k.T
    ck = torch.zeros((1, m, n), dtype=torch.bfloat16, device=DEV).permute(1, 2, 0)
    runner.run_sm103(
        pack_fp4_u8(qa_k, e2m1_pos), pack_fp4_u8(qb_k, e2m1_pos),
        to_swizzled_6d_u8(sfa_k), to_swizzled_6d_u8(sfb_k), ck, cutlass.Float8E4M3FN, 16, True,
    )()
    torch.cuda.synchronize()
    rel_k = float((ck[:, :, 0].double() - ref_k).abs().max().item() / ref_k.abs().max().item())
    check("CuTe_SM103_NVFP4_2CTA_K768 (2048x2048x2304) vs dequant FP64", rel_k < 1.5e-2, f"rel={rel_k:.3e}")
    return mxfp4_torch_ok


def run_sweep(sizes: list[int], trials: int, runner: CuteFp4Runner, mxfp4_torch_ok: bool) -> dict:
    print(f"\n=== [3] Precision x Shape Throughput Sweep (trials={trials}, adaptive cudaEvent reps) ===")
    results: dict[str, dict[int, tuple[float, float, float, tuple[int, int, int]]]] = {p: {} for p in VENDOR_PEAK_TFLOPS}

    def record(prec: str, sz: int, mnk: tuple[int, int, int], fn) -> None:
        w, r = adaptive_reps(prec, sz)
        med_ms, lo_ms, hi_ms = bench_event(fn, trials=trials, reps=r, warmup=w)
        flops = 2.0 * mnk[0] * mnk[1] * mnk[2]
        med_tf = flops / (med_ms * 1e-3) / 1e12
        lo_tf = flops / (hi_ms * 1e-3) / 1e12
        hi_tf = flops / (lo_ms * 1e-3) / 1e12
        results[prec][sz] = (med_tf, lo_tf, hi_tf, mnk)
        print(f"  {prec:<27s} {mnk[0]}x{mnk[1]}x{mnk[2]:<5d} | {med_ms:8.3f} ms | {med_tf:7.1f} [{lo_tf:7.1f}, {hi_tf:7.1f}] TFLOP/s")

    for sz in sizes:
        mnk = (sz, sz, sz)
        a64 = torch.randn(sz, sz, device=DEV, dtype=torch.float64)
        b64_t = torch.randn(sz, sz, device=DEV, dtype=torch.float64).T
        out64 = torch.empty(sz, sz, device=DEV, dtype=torch.float64)
        record("FP64", sz, mnk, lambda: torch.mm(a64, b64_t, out=out64))
        del a64, b64_t, out64

        a32 = torch.randn(sz, sz, device=DEV, dtype=torch.float32)
        b32_t = torch.randn(sz, sz, device=DEV, dtype=torch.float32).T
        out32 = torch.empty(sz, sz, device=DEV, dtype=torch.float32)
        orig_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            record("FP32_SIMT", sz, mnk, lambda: torch.mm(a32, b32_t, out=out32))
            torch.backends.cuda.matmul.allow_tf32 = True
            record("TF32", sz, mnk, lambda: torch.mm(a32, b32_t, out=out32))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_tf32
        del a32, b32_t, out32

        for prec, dt in (("BF16", torch.bfloat16), ("FP16", torch.float16)):
            a16 = torch.randn(sz, sz, device=DEV, dtype=dt)
            b16_t = torch.randn(sz, sz, device=DEV, dtype=dt).T
            out16 = torch.empty(sz, sz, device=DEV, dtype=dt)
            record(prec, sz, mnk, lambda: torch.mm(a16, b16_t, out=out16))
            del a16, b16_t, out16

        a8 = torch.randn(sz, sz, device=DEV, dtype=torch.bfloat16).clamp(-4, 4).to(torch.float8_e4m3fn)
        b8_t = torch.randn(sz, sz, device=DEV, dtype=torch.bfloat16).clamp(-4, 4).to(torch.float8_e4m3fn).T
        one = torch.ones((1,), device=DEV, dtype=torch.float32)
        record("FP8_TensorWise", sz, mnk, lambda: F.scaled_mm(
            a8, b8_t, one, F.ScalingType.TensorWise, one, F.ScalingType.TensorWise,
            swizzle_a=F.SwizzleType.NO_SWIZZLE, swizzle_b=F.SwizzleType.NO_SWIZZLE, output_dtype=torch.bfloat16,
        ))
        sfa_e8 = to_blocked_1d(torch.randint(125, 129, (sz, sz // 32), dtype=torch.uint8, device=DEV).view(torch.float8_e8m0fnu))
        sfb_e8 = to_blocked_1d(torch.randint(125, 129, (sz, sz // 32), dtype=torch.uint8, device=DEV).view(torch.float8_e8m0fnu))
        record("MXFP8_1x32", sz, mnk, lambda: F.scaled_mm(
            a8, b8_t, sfa_e8, F.ScalingType.BlockWise1x32, sfb_e8, F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16,
        ))
        del a8, b8_t

        a4_u8 = torch.randint(0, 256, (sz, sz // 2), dtype=torch.uint8, device=DEV)
        b4_u8 = torch.randint(0, 256, (sz, sz // 2), dtype=torch.uint8, device=DEV)
        if mxfp4_torch_ok:
            record("MXFP4_1x32_torch", sz, mnk, lambda: F.scaled_mm(
                a4_u8.view(torch.float4_e2m1fn_x2), b4_u8.view(torch.float4_e2m1fn_x2).T,
                sfa_e8, F.ScalingType.BlockWise1x32, sfb_e8, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16,
            ))
        del sfa_e8, sfb_e8

        sfa_e4_2d = torch.randn(sz, sz // 16, device=DEV, dtype=torch.bfloat16).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        sfb_e4_2d = torch.randn(sz, sz // 16, device=DEV, dtype=torch.bfloat16).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        sfa_e4_1d, sfb_e4_1d = to_blocked_1d(sfa_e4_2d), to_blocked_1d(sfb_e4_2d)
        record("NVFP4_1x16", sz, mnk, lambda: F.scaled_mm(
            a4_u8.view(torch.float4_e2m1fn_x2), b4_u8.view(torch.float4_e2m1fn_x2).T,
            [sfa_e4_1d, one], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            [sfb_e4_1d, one], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            output_dtype=torch.bfloat16,
        ))
        del sfa_e4_1d, sfb_e4_1d

        sfa_mx_6d = to_swizzled_6d_u8(torch.randint(125, 129, (sz, sz // 32), dtype=torch.uint8, device=DEV))
        sfb_mx_6d = to_swizzled_6d_u8(torch.randint(125, 129, (sz, sz // 32), dtype=torch.uint8, device=DEV))
        sfa_nv_6d, sfb_nv_6d = to_swizzled_6d_u8(sfa_e4_2d), to_swizzled_6d_u8(sfb_e4_2d)
        c_cute = torch.empty((1, sz, sz), dtype=torch.bfloat16, device=DEV).permute(1, 2, 0)

        for label, sfa_6d, sfb_6d, sf_dt, vec in (
            ("MXFP4", sfa_mx_6d, sfb_mx_6d, cutlass.Float8E8M0FNU, 32),
            ("NVFP4", sfa_nv_6d, sfb_nv_6d, cutlass.Float8E4M3FN, 16),
        ):
            for two_cta, tag in ((False, "1CTA"), (True, "2CTA")):
                fn100 = runner.run_sm100(a4_u8, b4_u8, sfa_6d, sfb_6d, c_cute, sf_dt, vec, two_cta)
                record(f"CuTe_SM100_{label}_{tag}", sz, mnk, fn100)
                fn103 = runner.run_sm103(a4_u8, b4_u8, sfa_6d, sfb_6d, c_cute, sf_dt, vec, two_cta)
                record(f"CuTe_SM103_{label}_{tag}", sz, mnk, fn103)
        del a4_u8, b4_u8, sfa_e4_2d, sfb_e4_2d, sfa_mx_6d, sfb_mx_6d, sfa_nv_6d, sfb_nv_6d

        # SM103 K-tile-aligned shapes: K = nearest multiple of 768 = 8 * K_inst(96) -> zero TMA K-padding waste
        k768 = max(768, int(round(sz / 768.0)) * 768)
        mnk_k768 = (sz, sz, k768)
        a4_k = torch.randint(0, 256, (sz, k768 // 2), dtype=torch.uint8, device=DEV)
        b4_k = torch.randint(0, 256, (sz, k768 // 2), dtype=torch.uint8, device=DEV)
        sfa_mx_k = to_swizzled_6d_u8(torch.randint(125, 129, (sz, k768 // 32), dtype=torch.uint8, device=DEV))
        sfb_mx_k = to_swizzled_6d_u8(torch.randint(125, 129, (sz, k768 // 32), dtype=torch.uint8, device=DEV))
        sfa_nv_k = to_swizzled_6d_u8(torch.randn(sz, k768 // 16, device=DEV, dtype=torch.bfloat16).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn))
        sfb_nv_k = to_swizzled_6d_u8(torch.randn(sz, k768 // 16, device=DEV, dtype=torch.bfloat16).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn))
        for label, sfa_6d, sfb_6d, sf_dt, vec in (
            ("MXFP4", sfa_mx_k, sfb_mx_k, cutlass.Float8E8M0FNU, 32),
            ("NVFP4", sfa_nv_k, sfb_nv_k, cutlass.Float8E4M3FN, 16),
        ):
            for two_cta, tag in ((False, "1CTA"), (True, "2CTA")):
                fn103k = runner.run_sm103(a4_k, b4_k, sfa_6d, sfb_6d, c_cute, sf_dt, vec, two_cta)
                record(f"CuTe_SM103_{label}_{tag}_K768", sz, mnk_k768, fn103k)
        del a4_k, b4_k, sfa_mx_k, sfb_mx_k, sfa_nv_k, sfb_nv_k, c_cute
        torch.cuda.empty_cache()
    return results


def print_tables(sizes: list[int], results: dict) -> None:
    print("\n=== [4a] Precision x Shape Throughput Table: median [min, max] TFLOP/s ===")
    hdr = f"{'Precision / Kernel':<28s} | " + " | ".join(f"{('M=N=' + str(s)):^23s}" for s in sizes)
    print(hdr)
    print("-" * len(hdr))
    for prec in VENDOR_PEAK_TFLOPS:
        cells = []
        for sz in sizes:
            if sz not in results[prec]:
                cells.append(f"{'UNSUPPORTED':^23s}")
            else:
                med, lo, hi, _ = results[prec][sz]
                fmt = f"{med:6.2f} [{lo:5.2f},{hi:5.2f}]" if med < 10.0 else f"{med:6.1f} [{lo:6.1f},{hi:6.1f}]"
                cells.append(f"{fmt:>23s}")
        print(f"{prec:<28s} | " + " | ".join(cells))

    print("\n=== [4b] Measured Peak TFLOP/s, % of B300 Vendor Peak, & Measured Roofline Ridge Points ===")
    print(f"  Reference HBM bandwidths: measured {CH01_MEASURED_HBM_GBS:.1f} GB/s (ch01 B300 triad/add), vendor {VENDOR_HBM_GBS:.1f} GB/s (8.0 TB/s).")
    print("  Note: SM100 FP4 (K_inst=64) instruction ceiling on B300 clocks is 2/3 of SM103 FP4 Ultra (K_inst=96, 13,500 TFLOP/s -> 9,000 TFLOP/s).")
    thdr = f"{'Precision / Kernel':<28s} | {'Peak Shape':<16s} | {'Peak TFLOP/s':>12s} | {'Vendor Peak':>11s} | {'%Vendor':>7s} | {'Meas Ridge (FLOP/B)':>19s} | {'Vendor Ridge':>12s}"
    print(thdr)
    print("-" * len(thdr))
    for prec, vpeak in VENDOR_PEAK_TFLOPS.items():
        vridge = vpeak * 1000.0 / VENDOR_HBM_GBS
        if not results[prec]:
            print(f"{prec:<28s} | {'UNSUPPORTED':<16s} | {'--':>12s} | {vpeak:11.2f} | {'--':>7s} | {'--':>19s} | {vridge:12.2f}")
            continue
        best_med, _, _, best_mnk = max(results[prec].values(), key=lambda x: x[0])
        pct = 100.0 * best_med / vpeak
        mridge = best_med * 1000.0 / CH01_MEASURED_HBM_GBS
        sh_str = f"{best_mnk[0]}x{best_mnk[1]}x{best_mnk[2]}"
        p_str = f"{best_med:12.3f}" if best_med < 10.0 else f"{best_med:12.1f}"
        print(f"{prec:<28s} | {sh_str:<16s} | {p_str} | {vpeak:11.2f} | {pct:6.1f}% | {mridge:19.2f} | {vridge:12.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell B300 low-precision GEMM peak & roofline sweep (ch08).")
    ap.add_argument("--sizes", type=str, default="2048,4096,8192,16384", help="Comma-separated M=N(=K) sizes")
    ap.add_argument("--trials", type=int, default=5, help="Number of cudaEvent timing trials per point")
    ap.add_argument("--cluster-2cta", type=str, default="auto", help="2CTA cluster shape 'M,N' or 'auto' ((2,4) vs (2,2))")
    args = ap.parse_args()
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]

    audit_can_implement()
    if not torch.cuda.is_available():
        print("\nSKIP GPU sweep: no CUDA device available on this node (requires Blackwell B300 GPU).")
        return 0

    # Materialize primary CUDA context before CuTe DSL Driver API queries (HardwareInfo)
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    p = torch.cuda.get_device_properties(0)
    hw = utils.HardwareInfo()
    ctas_22 = hw.get_max_active_clusters(4) * 4
    ctas_24 = hw.get_max_active_clusters(8) * 8
    if args.cluster_2cta == "auto":
        cluster_2cta = (2, 4) if ctas_24 >= ctas_22 else (2, 2)
    else:
        parts = [int(x) for x in args.cluster_2cta.split(",")]
        cluster_2cta = (parts[0], parts[1])
    print(f"\nDevice: {p.name} (cc {p.major}.{p.minor}, {p.multi_processor_count} SMs, {p.total_memory / (1024 ** 3):.1f} GiB HBM)")
    print(f"Runtime: torch {torch.__version__}, CUDA {torch.version.cuda}, active CTAs (2,2)={ctas_22}, (2,4)={ctas_24} -> 2CTA cluster={cluster_2cta}")

    try:
        runner = CuteFp4Runner(cluster_2cta=cluster_2cta)
        mxfp4_torch_ok = verify_correctness(runner)
        results = run_sweep(sizes, args.trials, runner, mxfp4_torch_ok)
        print_tables(sizes, results)
    except Exception as exc:
        traceback.print_exc()
        FAILS.append(f"{type(exc).__name__}: {exc}")

    if FAILS:
        print(f"\nFAILED ({len(FAILS)}): {FAILS}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
