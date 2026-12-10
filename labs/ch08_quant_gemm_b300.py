#!/usr/bin/env python3
"""ch08_quant_gemm_b300.py -- MXFP8 / NVFP4 quantization and block-scaled GEMM checked on the GPU (Blackwell B300).
Origin: written for this book.  It imports the CPU oracle (ch08_blackwell_nvfp4_tcgen05.py, same directory) and
checks three things on the GPU:
  [1] a torch/CUDA float64 port of the oracle quantizers (MXFP8, MXFP4, NVFP4) gives the same dequantized values
      and SQNR as the NumPy oracle;
  [2] the hardware FP8 E4M3 conversion (torch .to(float8_e4m3fn), cvt.rn.satfinite on the GPU) equals the oracle's
      round-to-nearest-even E4M3 grid rounding on every test value;
  [3] the real block-scaled tensor-core GEMMs (cuBLASLt through torch.nn.functional.scaled_mm: MXFP8 with E8M0 scales
      per 32, NVFP4 with E4M3 scales per 16 + tensor scale) consume the oracle's codes/scales and match the
      dequantize-then-GEMM float64 reference.
Verified on B300 (sm_103a, CUDA 13): see the B300 environment box of Chapter 9, section 12.2.
Run:   python ch08_quant_gemm_b300.py        (needs a Blackwell GPU, torch >= 2.9 with CUDA; last line ALL CHECKS PASSED)
"""
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ch08_blackwell_nvfp4_tcgen05 as O   # the CPU oracle

DEV = "cuda"
FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


# ---------------------------------------------------------------------------------------------
# torch float64 port of the oracle quantizers
# ---------------------------------------------------------------------------------------------
E2M1_POS = torch.tensor(O.E2M1_POS, dtype=torch.float64, device=DEV)
E4M3_POS = torch.tensor(O.E4M3_POS, dtype=torch.float64, device=DEV)


def round_to_grid(x, pos):
    a = torch.minimum(x.abs(), pos[-1])
    hi = torch.searchsorted(pos, a.contiguous(), right=False).clamp(1, len(pos) - 1)
    lo = hi - 1
    d_lo, d_hi = a - pos[lo], pos[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0))
    idx = torch.where(pick_hi, hi, lo)
    return torch.sign(x) * pos[idx], idx


def quantize_mx(x, elem, block=32):
    xb = x.reshape(-1, block)
    pos, emax = (E4M3_POS, O.E4M3_EMAX) if elem == "e4m3" else (E2M1_POS, O.E2M1_EMAX)
    amax = xb.abs().amax(dim=1)
    _, e = torch.frexp(torch.where(amax > 0, amax, torch.ones_like(amax)))
    exp = torch.where(amax > 0, (e - 1) - emax, torch.full_like(e, -127)).clamp(-127, 127)
    scale = torch.exp2(exp.to(torch.float64))
    q, _ = round_to_grid(xb / scale[:, None], pos)
    return q, scale, (q * scale[:, None]).reshape(x.shape)


def quantize_nvfp4(x, block=16):
    xb = x.reshape(-1, block)
    amax_t = float(xb.abs().max())
    s_enc = float(np.float32((6.0 * 448.0) / amax_t))
    target = (xb.abs().amax(dim=1) / O.E2M1_MAX) * s_enc
    stored, _ = round_to_grid(target, E4M3_POS)
    real = stored / s_enc
    safe = torch.where(real > 0, real, torch.ones_like(real))
    q, _ = round_to_grid(torch.where(real[:, None] > 0, xb / safe[:, None], torch.zeros_like(xb)), E2M1_POS)
    return q, stored, s_enc, (q * real[:, None]).reshape(x.shape)


def sqnr(x, xh):
    x, xh = x.double(), xh.double()
    return float(10 * torch.log10((x ** 2).sum() / ((x - xh) ** 2).sum()))


def part1_quantizers():
    print("\n=== [1] GPU (torch float64) quantizers vs the NumPy oracle ===")
    data = O.make_datasets(1 << 18, 0)
    for name, x in data.items():
        xg = torch.tensor(x, device=DEV)
        for label, gpu_fn, cpu_fn in (
            ("MXFP8 b32 ", lambda t: quantize_mx(t, "e4m3", 32)[2], lambda a: O.quantize_mx(a, "e4m3", 32).dequant),
            ("MXFP4 b32 ", lambda t: quantize_mx(t, "e2m1", 32)[2], lambda a: O.quantize_mx(a, "e2m1", 32).dequant),
            ("NVFP4 b16 ", lambda t: quantize_nvfp4(t, 16)[3], lambda a: O.quantize_nvfp4(a, 16).dequant),
        ):
            g = gpu_fn(xg).cpu().numpy()
            c = cpu_fn(x)
            err = float(np.abs(g - c).max())
            s_g, s_c = sqnr(xg, torch.tensor(g, device=DEV)), O.sqnr_db(x, c)
            check(f"{name:10s} {label}", err <= 1e-12, f"max|gpu-oracle|={err:.3g}  SQNR gpu {s_g:.3f} dB  oracle {s_c:.3f} dB")


def part2_hw_fp8():
    print("\n=== [2] hardware FP8 E4M3 conversion vs oracle RNE grid ===")
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.standard_normal(1 << 20) * 10 ** rng.uniform(-3, 2.6, 1 << 20),
                        np.array([0.0, 448.0, -448.0, 464.0, 2.0 ** -9, 2.0 ** -10, 1.0625, 1.1875])])
    x = np.clip(x, -448, 448)                       # torch's cast does not saturate; the oracle does
    xg = torch.tensor(x, dtype=torch.float32, device=DEV)
    hw = xg.to(torch.float8_e4m3fn).to(torch.float64).cpu().numpy()
    ref, _ = O.round_to_grid(x.astype(np.float32).astype(np.float64), O.E4M3_POS)
    bad = int((hw != ref).sum())
    check("float32 -> float8_e4m3fn (GPU) == oracle round_to_grid", bad == 0, f"{bad} mismatches of {x.size} values")


# ---------------------------------------------------------------------------------------------
# block-scaled GEMMs on the tensor cores
# ---------------------------------------------------------------------------------------------
def to_blocked(sf):
    """cuBLAS 128x4 block layout of a [rows, cols] scale matrix (SWIZZLE_32_4_4)."""
    rows, cols = sf.shape
    nr, nc = -(-rows // 128), -(-cols // 4)
    padded = torch.zeros(nr * 128, nc * 4, dtype=sf.dtype, device=sf.device)
    padded[:rows, :cols] = sf
    blocks = padded.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def timeit(fn, trials=7):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1]


def part3_mxfp8_gemm(M=2048, N=2048, K=4096):
    print(f"\n=== [3a] MXFP8 GEMM on tensor cores: M={M} N={N} K={K}, E4M3 elements, E8M0 scale per 32 along K ===")
    import torch.nn.functional as F
    g = torch.Generator(device=DEV).manual_seed(0)
    A = torch.randn(M, K, device=DEV, dtype=torch.float64, generator=g)
    B = torch.randn(N, K, device=DEV, dtype=torch.float64, generator=g)
    qa, sa, da = quantize_mx(A, "e4m3", 32)
    qb, sb, db = quantize_mx(B, "e4m3", 32)
    a8 = qa.reshape(M, K).to(torch.float8_e4m3fn)
    b8 = qb.reshape(N, K).to(torch.float8_e4m3fn)
    e8 = lambda s: (torch.log2(s).round().to(torch.int32) + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
    sa_t = to_blocked(e8(sa).reshape(M, K // 32))
    sb_t = to_blocked(e8(sb).reshape(N, K // 32))
    ref = da.reshape(M, K) @ db.reshape(N, K).T                              # float64 dequantize-then-GEMM
    run = lambda: F.scaled_mm(a8, b8.T, sa_t, F.ScalingType.BlockWise1x32, sb_t, F.ScalingType.BlockWise1x32,
                              swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                              output_dtype=torch.bfloat16)
    out = run().double()
    rel = float((out - ref).abs().max() / ref.abs().max())
    # bf16 output rounding is 2^-8 relative; a wrong scale layout would be O(1)
    check("MXFP8 scaled_mm vs float64 dequant GEMM", rel < 1e-2, f"max|err|/max|ref| = {rel:.3e} (bf16 output)")
    med, lo, hi = timeit(run)
    fl = 2.0 * M * N * K
    print(f"  time median {med:.4f} ms  min {lo:.4f}  max {hi:.4f}  -> {fl / (med * 1e-3) / 1e12:.1f} TFLOP/s "
          f"(2*M*N*K = {fl / 1e9:.2f} GFLOP per GEMM, whole GPU, 7 trials after warm-up)")


def part3_nvfp4_gemm(M=2048, N=2048, K=4096):
    print(f"\n=== [3b] NVFP4 GEMM on tensor cores: M={M} N={N} K={K}, E2M1 elements, E4M3 scale per 16 + tensor scale ===")
    import torch.nn.functional as F
    g = torch.Generator(device=DEV).manual_seed(0)
    A = torch.randn(M, K, device=DEV, dtype=torch.float64, generator=g)
    B = torch.randn(N, K, device=DEV, dtype=torch.float64, generator=g)
    qa, sta, ea, da = quantize_nvfp4(A, 16)
    qb, stb, eb, db = quantize_nvfp4(B, 16)

    def pack(q):                                   # E2M1 values -> 2 codes per byte (low nibble = even index)
        flat = q.reshape(-1)
        idx = torch.searchsorted(E2M1_POS, flat.abs().contiguous())
        code = (idx | ((flat < 0).to(idx.dtype) << 3)).to(torch.uint8)
        return (code[0::2] | (code[1::2] << 4)).view(torch.float4_e2m1fn_x2)

    a4 = pack(qa).reshape(M, K // 2)
    b4 = pack(qb).reshape(N, K // 2)
    sa_t = to_blocked(sta.to(torch.float8_e4m3fn).reshape(M, K // 16))
    sb_t = to_blocked(stb.to(torch.float8_e4m3fn).reshape(N, K // 16))
    ga = torch.tensor([1.0 / ea], dtype=torch.float32, device=DEV)           # tensor-level decode scale
    gb = torch.tensor([1.0 / eb], dtype=torch.float32, device=DEV)
    ref = da.reshape(M, K) @ db.reshape(N, K).T
    run = lambda: F.scaled_mm(a4, b4.T, [sa_t, ga], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                              [sb_t, gb], [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                              swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                              swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                              output_dtype=torch.bfloat16)
    out = run().double()
    rel = float((out - ref).abs().max() / ref.abs().max())
    check("NVFP4 scaled_mm vs float64 dequant GEMM", rel < 1e-2, f"max|err|/max|ref| = {rel:.3e} (bf16 output)")
    # how far is NVFP4 from the unquantized GEMM (this is the quantization error, not a kernel error)
    full = A @ B.T
    qerr = float((ref - full).norm() / full.norm())
    print(f"  quantization error ||dequant GEMM - exact GEMM|| / ||exact|| = {qerr:.4f}")
    med, lo, hi = timeit(run)
    fl = 2.0 * M * N * K
    print(f"  time median {med:.4f} ms  min {lo:.4f}  max {hi:.4f}  -> {fl / (med * 1e-3) / 1e12:.1f} TFLOP/s "
          f"(2*M*N*K = {fl / 1e9:.2f} GFLOP per GEMM, whole GPU, 7 trials after warm-up)")


def main():
    if not torch.cuda.is_available():
        print("no CUDA device: this file needs a GPU (the CPU oracle is ch08_blackwell_nvfp4_tcgen05.py)")
        return 2
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} cc {p.major}.{p.minor}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    for part in (part1_quantizers, part2_hw_fp8, part3_mxfp8_gemm, part3_nvfp4_gemm):
        try:
            part()
        except Exception as e:                       # report the exact error text, keep going
            traceback.print_exc()
            FAILS.append(f"{part.__name__}: {type(e).__name__}: {str(e)[:200]}")
    if FAILS:
        print("\nFAILED:", FAILS)
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
