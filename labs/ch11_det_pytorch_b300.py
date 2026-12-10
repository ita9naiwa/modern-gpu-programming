#!/usr/bin/env python3
"""Pass C1 (Rank 4): PyTorch torch.use_deterministic_algorithms(True) overhead on B300."""
import os, sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import torch.nn.functional as F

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
    torch.manual_seed(0)

    # 1. index_add_ (1M indices into 4096 x 256 FP32)
    dst = torch.zeros(4096, 256, device="cuda", dtype=torch.float32)
    idx = torch.randint(0, 4096, (1_000_000,), device="cuda", dtype=torch.int64)
    src = torch.randn(1_000_000, 256, device="cuda", dtype=torch.float32)

    # 2. torch.mm (4096^3 and skinny 256 x 8192 x 256 BF16)
    a4 = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b4 = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    as_ = torch.randn(256, 8192, device="cuda", dtype=torch.bfloat16)
    bs_ = torch.randn(8192, 256, device="cuda", dtype=torch.bfloat16)

    # 3. SDPA backward (4, 16, 4096, 128) BF16
    q = torch.randn(4, 16, 4096, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    dy = torch.randn(4, 16, 4096, 128, device="cuda", dtype=torch.bfloat16)

    results = {}
    for det in (False, True):
        torch.use_deterministic_algorithms(det)
        ms_ia = median_ms(lambda: (dst.zero_(), dst.index_add_(0, idx, src)))
        ms_m4 = median_ms(lambda: torch.mm(a4, b4))
        ms_ms = median_ms(lambda: torch.mm(as_, bs_))
        def sdpa_bwd():
            q.grad = k.grad = v.grad = None
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y.backward(dy)
        ms_sd = median_ms(sdpa_bwd, warmup=3, iters=10)
        results[det] = (ms_ia, ms_m4, ms_ms, ms_sd)

    names = ["index_add_ (1M -> 4096x256 FP32)", "mm (4096^3 BF16)", "mm skinny (256x8192x256 BF16)", "SDPA fwd+bwd (4,16,4096,128 BF16)"]
    print("\n=== PyTorch Determinism Overhead on B300 ===")
    for i, nm in enumerate(names):
        t0, t1 = results[False][i], results[True][i]
        print(f"  {nm:36s}: non-det={t0:7.3f} ms  det={t1:7.3f} ms  ratio={t1/t0:5.2f}x ({(t1/t0-1)*100:+.1f}%)")
    print("CH11 PYTORCH DET PASS")

if __name__ == "__main__":
    main()
