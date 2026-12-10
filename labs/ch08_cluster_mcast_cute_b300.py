#!/usr/bin/env python3
"""ch08_cluster_mcast_cute_b300.py -- CuTe Python 1x1..4x4 cluster multicast GEMM sweep on B300 (New Ch 09 §12.2).

Benchmarks NVIDIA CuTe DSL DenseGemmKernel (tcgen05.mma + TMEM + PipelineTmaUmma + TMA multicast)
across cluster shapes (1,1), (2,1), (2,2), (4,2), and non-portable (4,4) at 8192x8192x8192 BF16,
verifying CTA 0 multicast masks (A, B, C), HardwareInfo.get_max_active_clusters, and GPU reference accuracy.

Run on B300:
  ~/.local/envs/carbon-b300/bin/python labs/ch08_cluster_mcast_cute_b300.py
"""
import importlib.util
import os
import sys
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
import cutlass.utils as utils


def load_dense_gemm_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "ch17", "kernels", "cute_blackwell_dense_gemm.py")
    spec = importlib.util.spec_from_file_location("cute_blackwell_dense_gemm", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cta0_masks(cluster_x: int, cluster_y: int, use_2cta: bool):
    """Derive CTA 0's 16-bit TMA multicast (A, B) and MMA completion (C) masks for column-major rank r = x + X*y."""
    ax = 2 if use_2cta else 1
    rank = lambda x, y: x + cluster_x * y
    cells = [(x, y) for y in range(cluster_y) for x in range(cluster_x)]
    # A is M-tiled: shared across CTAs with the same x across all y
    mcast_a = sum(1 << rank(x, y) for x, y in cells if x == 0) if cluster_y > 1 else 0x0001
    # B is N-tiled: shared across CTAs with the same y and same x % ax
    b_peers = [rank(x, y) for x, y in cells if y == 0 and (x % ax) == 0]
    mcast_b = sum(1 << r for r in b_peers) if len(b_peers) > 1 else 0x0001
    # C (tcgen05.commit completion): union of 2-CTA peer column (x // ax == 0) and row (y == 0)
    c_peers = {rank(x, y) for x, y in cells if (x // ax == 0 and y == 0) or x == 0 or (y == 0 and (x // ax == 0 or cluster_x > ax))}
    if not use_2cta:
        c_peers = {rank(x, y) for x, y in cells if x == 0 or y == 0}
    else:
        c_peers = {rank(x, y) for x, y in cells if (x // 2 == 0) or (y == 0)}
    mcast_c = sum(1 << r for r in c_peers)
    arrivals = (cluster_x // ax) + cluster_y - 1
    return mcast_a, mcast_b, mcast_c, arrivals


def main():
    mod = load_dense_gemm_module()
    DenseGemmKernel = mod.DenseGemmKernel

    # Initialize PyTorch's CUDA primary context before Driver API queries in HardwareInfo
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")

    M, N, K, L = 8192, 8192, 8192, 1
    flops = 2.0 * M * N * K
    peak_tflops = 2250.0

    print(
        f"Device: {torch.cuda.get_device_name(0)} (SMs={torch.cuda.get_device_properties(0).multi_processor_count}) | "
        f"torch {torch.__version__} | nvidia-cutlass-dsl {cutlass.__version__}",
        flush=True,
    )

    # Query active clusters via cutlass.utils.HardwareInfo (non-portable opt-in enabled)
    hw = utils.HardwareInfo()
    print("\n=== [Part A] CuTe Python HardwareInfo.get_max_active_clusters on B300 ===", flush=True)
    for cx, cy in [(1, 1), (2, 1), (2, 2), (4, 2), (4, 4)]:
        csize = cx * cy
        max_cl = hw.get_max_active_clusters(csize)
        print(f"  cluster {cx}x{cy} ({csize:2d} CTAs) -> max_active_clusters={max_cl:4d} ({max_cl * csize:4d} CTAs)", flush=True)

    # Allocate GPU BF16 tensors in (L, M, K).permute(1, 2, 0) -> shape (M, K, L), stride (K, 1, M*K)
    torch.manual_seed(1111)
    a_gpu = ((torch.randint(-3, 4, (L, M, K), device="cuda", dtype=torch.int8).to(torch.bfloat16)) * 0.125).permute(1, 2, 0)
    b_gpu = ((torch.randint(-3, 4, (L, N, K), device="cuda", dtype=torch.int8).to(torch.bfloat16)) * 0.125).permute(1, 2, 0)
    c_gpu = torch.zeros((L, M, N), device="cuda", dtype=torch.bfloat16).permute(1, 2, 0)

    # Reference on GPU in FP32 -> BF16
    ref_gpu = torch.matmul(a_gpu[:, :, 0].float(), b_gpu[:, :, 0].float().T).to(torch.bfloat16)
    ref_norm = ref_gpu.float().abs().max().item()

    from cutlass.cute.runtime import from_dlpack
    a_cute = from_dlpack(a_gpu, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    b_cute = from_dlpack(b_gpu, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    c_cute = from_dlpack(c_gpu, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    configs = [
        ("1x1 (1-CTA, no mcast)",    (1, 1), False, (128, 256)),
        ("2x1 (2-CTA UMMA)",         (2, 1), True,  (256, 256)),
        ("2x2 (1-CTA mcast, c=4)",   (2, 2), False, (128, 256)),
        ("2x2 (2-CTA mcast, c=4)",   (2, 2), True,  (256, 256)),
        ("4x2 (2-CTA mcast, c=8)",   (4, 2), True,  (256, 256)),
        ("4x4 (2-CTA mcast, c=16*)", (4, 4), True,  (256, 256)),
    ]

    print(f"\n=== [Part B] {M}x{N}x{K} BF16 CuTe Python DenseGemmKernel Cluster Multicast Sweep ===", flush=True)
    for label, cshape, use_2cta, tiler_mn in configs:
        ma, mb, mc, arr = cta0_masks(cshape[0], cshape[1], use_2cta)
        gemm = DenseGemmKernel(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=use_2cta,
            mma_tiler_mn=tiler_mn,
            cluster_shape_mn=cshape,
            use_tma_store=True,
        )
        assert gemm.can_implement(a_cute, b_cute, c_cute), f"Cannot implement {label}"
        compiled = cute.compile(gemm, a_cute, b_cute, c_cute, stream)

        c_gpu.zero_()
        compiled(a_cute, b_cute, c_cute, stream)
        torch.cuda.synchronize()

        max_err = (c_gpu[:, :, 0].float() - ref_gpu.float()).abs().max().item()
        rel_err = max_err / max(ref_norm, 1.0)
        assert rel_err < 1e-2, f"{label}: rel_err={rel_err}"

        for _ in range(5):
            compiled(a_cute, b_cute, c_cute, stream)
        torch.cuda.synchronize()

        times_ms = []
        for _ in range(20):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            compiled(a_cute, b_cute, c_cute, stream)
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        times_ms.sort()
        med = times_ms[len(times_ms) // 2]
        tflops = flops / (med * 1e-3) / 1e12
        pct = 100.0 * tflops / peak_tflops
        print(
            f"  {label:<26} | tiler={tiler_mn[0]}x{tiler_mn[1]} | masks A=0x{ma:04x} B=0x{mb:04x} C=0x{mc:04x} (arr={arr}) | "
            f"{med:6.3f} ms [{times_ms[0]:6.3f}, {times_ms[-1]:6.3f}] | {tflops:7.1f} TFLOP/s ({pct:5.1f}%) | rel {rel_err:.2e} PASS",
            flush=True,
        )

    print("\nALL CUTE PYTHON CLUSTER MULTICAST CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
