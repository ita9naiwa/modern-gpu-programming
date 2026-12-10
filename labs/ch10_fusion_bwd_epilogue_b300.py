#!/usr/bin/env python3
"""Pass C1 (Rank 3): Fused backward RMSNorm, RoPE/SwiGLU/AdaLN, D=4096..65536 1-pass vs 2-pass Triton RMSNorm,
and max-autotune Linear+SiLU on B300."""
import sys
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

def median_ms(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        s.record(); fn(); e.record(); e.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]

# 1-pass Triton RMSNorm (keeps full row in registers) vs 2-pass Triton RMSNorm (tiles along D)
@triton.jit
def rmsnorm_1pass_kernel(X, W, Y, stride, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + 1e-6)
    tl.store(Y + row * stride + cols, (x * rstd * w).to(tl.bfloat16), mask=mask)

@triton.jit
def rmsnorm_2pass_kernel(X, W, Y, stride, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        ss += x * x
    rstd = tl.rsqrt(tl.sum(ss, axis=0) / D + 1e-6)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * stride + cols, (x * rstd * w).to(tl.bfloat16), mask=mask)

def main():
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, Triton {triton.__version__}, GPU {torch.cuda.get_device_name(0)}")

    # 1. Forward + Backward fused add + RMSNorm (eager vs torch.compile)
    print("\n=== [1] Fused Add+RMSNorm Fwd & Fwd+Bwd (BF16: eager vs torch.compile) ===")
    def add_rmsnorm(x, r, w):
        h = x + r
        var = h.float().pow(2).mean(dim=-1, keepdim=True)
        return (h * torch.rsqrt(var + 1e-6).to(h.dtype)) * w
    comp_add_rms = torch.compile(add_rmsnorm)

    for M, D in ((4096, 4096), (8192, 8192)):
        x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        r = torch.randn(M, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        ms_ef = median_ms(lambda: add_rmsnorm(x.detach(), r.detach(), w.detach()))
        ms_cf = median_ms(lambda: comp_add_rms(x.detach(), r.detach(), w.detach()))
        def step_e():
            x.grad = r.grad = w.grad = None
            y = add_rmsnorm(x, r, w); y.backward(dy)
        def step_c():
            x.grad = r.grad = w.grad = None
            y = comp_add_rms(x, r, w); y.backward(dy)
        ms_efb = median_ms(step_e)
        ms_cfb = median_ms(step_c)
        print(f"  ({M}x{D}) Fwd: eager={ms_ef*1000:.1f} us, compile={ms_cf*1000:.1f} us ({ms_ef/ms_cf:.2f}x) | "
              f"Fwd+Bwd: eager={ms_efb*1000:.1f} us, compile={ms_cfb*1000:.1f} us ({ms_efb/ms_cfb:.2f}x)")

    # 2. RoPE, SwiGLU, AdaLN (eager vs torch.compile)
    print("\n=== [2] Elementwise Chains: RoPE, SwiGLU, AdaLN (BF16: eager vs torch.compile) ===")
    def rope_fn(x, cos, sin):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    xr = torch.randn(4, 4096, 32, 128, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(1, 4096, 1, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(1, 4096, 1, 64, device="cuda", dtype=torch.bfloat16)
    c_rope = torch.compile(rope_fn)
    ms_re = median_ms(lambda: rope_fn(xr, cos, sin))
    ms_rc = median_ms(lambda: c_rope(xr, cos, sin))
    print(f"  RoPE (4,4096,32,128) : eager={ms_re*1000:.1f} us, compile={ms_rc*1000:.1f} us ({ms_re/ms_rc:.2f}x)")

    def swiglu_fn(g, u): return F.silu(g) * u
    c_swi = torch.compile(swiglu_fn)
    for Fdim in (14336, 28672):
        g = torch.randn(4096, Fdim, device="cuda", dtype=torch.bfloat16)
        u = torch.randn_like(g)
        ms_se = median_ms(lambda: swiglu_fn(g, u))
        ms_sc = median_ms(lambda: c_swi(g, u))
        bw_c = (3.0 * 4096 * Fdim * 2) / (ms_sc * 1e6)
        print(f"  SwiGLU (4096,{Fdim}) : eager={ms_se*1000:.1f} us, compile={ms_sc*1000:.1f} us ({ms_se/ms_sc:.2f}x, {bw_c:.0f} GB/s)")

    def adaln_fn(x, shift, scale):
        m = x.float().mean(dim=-1, keepdim=True)
        v = (x.float() - m).pow(2).mean(dim=-1, keepdim=True)
        y = ((x.float() - m) * torch.rsqrt(v + 1e-6)).to(x.dtype)
        return y * (1.0 + scale) + shift
    xa = torch.randn(4, 4096, 4096, device="cuda", dtype=torch.bfloat16)
    sh = torch.randn(4, 1, 4096, device="cuda", dtype=torch.bfloat16)
    sc = torch.randn(4, 1, 4096, device="cuda", dtype=torch.bfloat16)
    c_ada = torch.compile(adaln_fn)
    ms_ae = median_ms(lambda: adaln_fn(xa, sh, sc))
    ms_ac = median_ms(lambda: c_ada(xa, sh, sc))
    print(f"  AdaLN (4,4096,4096)  : eager={ms_ae*1000:.1f} us, compile={ms_ac*1000:.1f} us ({ms_ae/ms_ac:.2f}x)")

    # 3. 1-pass vs 2-pass Triton RMSNorm across D = 4096..65536 (M = 2048)
    print("\n=== [3] 1-Pass vs 2-Pass Triton RMSNorm Spill Crossover (M=2048, BF16) ===")
    M_s = 2048
    for D in (4096, 8192, 16384, 32768, 65536):
        xs = torch.randn(M_s, D, device="cuda", dtype=torch.bfloat16)
        ws = torch.ones(D, device="cuda", dtype=torch.bfloat16)
        ys = torch.empty_like(xs)
        bytes_rw = 2.0 * M_s * D * 2
        ms_1p_str = "OOR/skip"
        if D <= 32768:
            try:
                ms1 = median_ms(lambda: rmsnorm_1pass_kernel[(M_s,)](xs, ws, ys, D, D=D, BLOCK=D))
                ms_1p_str = f"{ms1*1000:6.1f} us ({bytes_rw/(ms1*1e6):6.0f} GB/s)"
            except Exception as e:
                ms_1p_str = f"ERR:{type(e).__name__}"
        ms2 = median_ms(lambda: rmsnorm_2pass_kernel[(M_s,)](xs, ws, ys, D, D=D, BLOCK=4096))
        print(f"  D={D:5d} (row={D*2/1024:5.1f} KiB) | 1-pass: {ms_1p_str:24s} | 2-pass(4K): {ms2*1000:6.1f} us ({bytes_rw/(ms2*1e6):6.0f} GB/s)")

    # 4. max-autotune-no-cudagraphs Linear + SiLU (K=N=4096)
    print("\n=== [4] Linear + SiLU Epilogue Fusion (K=N=4096, BF16: eager vs max-autotune-no-cudagraphs) ===")
    def lin_silu(a, b): return F.silu(a @ b)
    c_ls = torch.compile(lin_silu, mode="max-autotune-no-cudagraphs")
    bmat = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for M_l in (128, 512, 2048, 8192):
        amat = torch.randn(M_l, 4096, device="cuda", dtype=torch.bfloat16)
        ms_le = median_ms(lambda: lin_silu(amat, bmat))
        ms_lc = median_ms(lambda: c_ls(amat, bmat))
        print(f"  M={M_l:4d}: eager={ms_le*1000:6.1f} us, max-autotune={ms_lc*1000:6.1f} us ({ms_le/ms_lc:.2f}x)")

    print("CH10 FUSION PASS")

if __name__ == "__main__":
    main()
