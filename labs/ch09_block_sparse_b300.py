#!/usr/bin/env python3
"""Pass C1 (Rank 7): GPU Block-Sparse Attention (flex_attention BlockMask) crossover on B300."""
import sys
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def median_ms(fn, warmup=5, iters=15):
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

def main():
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")
    B, H, D = 2, 16, 128
    compiled_flex = torch.compile(flex_attention)

    for N in (8192, 16384):
        q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        # Dense baseline (cuDNN / Flash SDPA)
        ms_dense = median_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False))
        dense_flops = 4.0 * B * H * N * N * D
        tflops_dense = dense_flops / (ms_dense * 1e9)
        print(f"\n=== N={N} (B={B}, H={H}, d={D}, BF16) | Dense SDPA: {ms_dense:.3f} ms ({tflops_dense:.1f} TFLOP/s) ===")

        # Block-sparse sliding-window + 128-token attention sink across densities
        for frac in (1.0, 0.50, 0.25, 0.125, 0.0625):
            win = max(128, int(N * frac))
            def make_mask_mod(w):
                def mask_mod(b, h, q_idx, kv_idx):
                    return (kv_idx < 128) | ((q_idx - kv_idx >= 0) & (q_idx - kv_idx < w))
                return mask_mod
            bmask = create_block_mask(make_mask_mod(win), B=None, H=None, Q_LEN=N, KV_LEN=N, device="cuda")
            actual_density = bmask.sparsity() / 100.0
            # Note: bmask.sparsity() returns % of SKIPPED blocks in PyTorch; kept fraction = 1 - sparsity/100
            kept_frac = 1.0 - actual_density
            out = compiled_flex(q, k, v, block_mask=bmask)
            torch.cuda.synchronize()
            ms = median_ms(lambda: compiled_flex(q, k, v, block_mask=bmask))
            eff_tflops = dense_flops / (ms * 1e9)
            real_tflops = (dense_flops * kept_frac) / (ms * 1e9)
            speedup = ms_dense / ms
            print(f"  win={win:5d}  kept={kept_frac*100:5.1f}%  time={ms:6.3f} ms  speedup_vs_dense={speedup:5.2f}x  "
                  f"eff_TFLOP/s={eff_tflops:7.1f}  real_TFLOP/s={real_tflops:6.1f}")
    print("CH09 BLOCK-SPARSE PASS")

if __name__ == "__main__":
    main()
