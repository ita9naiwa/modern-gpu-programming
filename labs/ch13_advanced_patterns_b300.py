"""Chapter 12 (`ch13` semantic ID) B300 lab: Advanced CuTe DSL Patterns & Zero-Overhead Launch Benchmark.

Executes and measures on NVIDIA B300 with nvidia-cutlass-dsl 4.9.0:
  1. Advanced Patterns: @cute.struct SharedStorage with 128-B alignment,
     cutlass.Constexpr + cutlass.range_constexpr metaprogramming,
     SmemAllocator().allocate(SharedStorage), and assumed_align=16 + mark_layout_dynamic.
  2. Launch-Latency Benchmark:
       (a) Per-call from_dlpack + mark_layout_dynamic
       (b) Reused cute.Tensor + standard cute.compile
       (c) --enable-tvm-ffi (Construct #21)
       (d) CUDA Graph replay (torch.cuda.CUDAGraph)
     measured across both a small launch-bound shape (64x64) and K1 shape (4096x4096).
"""

import statistics
import time
import cuda.bindings.driver as cuda
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


# ---------------------------------------------------------------------------
# 1. Advanced Pattern: @cute.struct SharedStorage + Constexpr metaprogramming
# ---------------------------------------------------------------------------
@cute.struct
class SharedTileStorage:
    tile_a: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 128], 128]
    tile_b: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 128], 128]


@cute.kernel
def struct_smem_scale_kernel(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
    scale: cutlass.Constexpr,
):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    smem = cmem.SmemAllocator()
    storage = smem.allocate(SharedTileStorage)
    sA = storage.tile_a.get_tensor(cute.make_layout(128, stride=1))
    sB = storage.tile_b.get_tensor(cute.make_layout(128, stride=1))

    idx = bidx * 128 + tidx
    sA[tidx] = mA[idx]
    sB[tidx] = mB[idx]
    arch.sync_threads()
    mC[idx] = (sA[tidx] + sB[tidx]) * scale


@cute.jit
def launch_struct_smem(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
    scale: cutlass.Constexpr,
):
    n = cute.size(mA)
    struct_smem_scale_kernel(mA, mB, mC, scale).launch(
        grid=(n // 128, 1, 1), block=(128, 1, 1)
    )


# ---------------------------------------------------------------------------
# 1b. K1 Manual Indexing Equivalent (ch13 §2: manual 16x128 tile vs TV-layout)
# ---------------------------------------------------------------------------
@cute.kernel
def add_f32_manual_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32,
):
    tid, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    lane = tid % 32
    w = tid // 32
    tiles_m = M // 16
    tm = bidx % tiles_m          # colex tile order matching zipped_divide(mC, (16, 128))
    tn = bidx // tiles_m
    col = tn * 128 + 4 * lane
    for r in cutlass.range_constexpr(4):
        row = tm * 16 + 4 * w + r
        if row < M and col + 3 < N:
            for v in cutlass.range_constexpr(4):
                mC[row, col + v] = mA[row, col + v] + mB[row, col + v]


@cute.jit
def launch_add_f32_manual(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32,
):
    add_f32_manual_kernel(mA, mB, mC, M, N).launch(
        grid=((M // 16) * (N // 128), 1, 1), block=(128, 1, 1)
    )


# ---------------------------------------------------------------------------
# 2. Zero-Overhead Dispatch Kernel (vectorized 1-D add, dynamic layout)
# ---------------------------------------------------------------------------
@cute.kernel
def vec_add_kernel(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    idx = bidx * 256 + tidx
    if idx < cute.size(mA):
        mC[idx] = mA[idx] + mB[idx]


@cute.jit
def launch_vec_add(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, stream: cuda.CUstream
):
    n = cute.size(mA)
    vec_add_kernel(mA, mB, mC).launch(
        grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
    )


def time_host_us(fn, iters=1000, trials=5):
    """Return median [min, max] host+GPU amortized us/call across `trials` runs."""
    results = []
    for _ in range(trials):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        results.append((t1 - t0) * 1e6 / iters)
    return statistics.median(results), min(results), max(results)


def run_bench_for_shape(label, n):
    a = torch.randn(n, dtype=torch.float32, device="cuda")
    b = torch.randn(n, dtype=torch.float32, device="cuda")
    c = torch.empty_like(a)
    ref = a + b

    ta = from_dlpack(a, assumed_align=16).mark_layout_dynamic()
    tb = from_dlpack(b, assumed_align=16).mark_layout_dynamic()
    tc = from_dlpack(c, assumed_align=16).mark_layout_dynamic()
    cur_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    # Standard compile (dynamic layout)
    compiled_std = cute.compile(launch_vec_add, ta, tb, tc, cur_stream)
    compiled_std(ta, tb, tc, cur_stream)
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() == 0.0

    # TVM-FFI compile (Construct #21)
    compiled_tvm = cute.compile(
        launch_vec_add, ta, tb, tc, cur_stream, options="--enable-tvm-ffi"
    )
    c.zero_()
    # Check if raw torch.Tensor works directly with --enable-tvm-ffi in 4.9.0
    tvm_mode = "torch.Tensor"
    try:
        compiled_tvm(a, b, c, cur_stream)
        torch.cuda.synchronize()
        assert (c - ref).abs().max().item() == 0.0
        tvm_call = lambda: compiled_tvm(a, b, c, cur_stream)
    except Exception as exc:
        tvm_mode = f"from_dlpack(enable_tvm_ffi=True) [raw torch err: {type(exc).__name__}]"
        ta_t = from_dlpack(a, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic()
        tb_t = from_dlpack(b, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic()
        tc_t = from_dlpack(c, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic()
        compiled_tvm = cute.compile(
            launch_vec_add, ta_t, tb_t, tc_t, cur_stream, options="--enable-tvm-ffi"
        )
        compiled_tvm(ta_t, tb_t, tc_t, cur_stream)
        torch.cuda.synchronize()
        assert (c - ref).abs().max().item() == 0.0
        tvm_call = lambda: compiled_tvm(ta_t, tb_t, tc_t, cur_stream)

    # CUDA Graph capture of TVM-FFI / standard dispatch
    # Warmup on a side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cap_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        for _ in range(3):
            compiled_std(ta, tb, tc, cap_stream)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled_std(ta, tb, tc, cap_stream)
    c.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert (c - ref).abs().max().item() == 0.0

    # Warmup all paths
    for _ in range(20):
        compiled_std(
            from_dlpack(a, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(b, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(c, assumed_align=16).mark_layout_dynamic(),
            cur_stream,
        )
        compiled_std(ta, tb, tc, cur_stream)
        tvm_call()
        g.replay()
    torch.cuda.synchronize()

    iters = 1000 if n <= 65536 else 200
    m_percall = time_host_us(
        lambda: compiled_std(
            from_dlpack(a, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(b, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(c, assumed_align=16).mark_layout_dynamic(),
            cur_stream,
        ),
        iters=iters,
    )
    m_reused = time_host_us(lambda: compiled_std(ta, tb, tc, cur_stream), iters=iters)
    m_tvm = time_host_us(tvm_call, iters=iters)
    m_graph = time_host_us(lambda: g.replay(), iters=iters)

    print(f"\n=== Launch Benchmark: {label} (N={n}, {iters} calls/trial, median [min, max] of 5 trials) ===")
    print(f"  TVM-FFI call mode: {tvm_mode}")
    print(f"  (a) per-call from_dlpack + dynamic : {m_percall[0]:6.2f} us [{m_percall[1]:6.2f}, {m_percall[2]:6.2f}]")
    print(f"  (b) reused cute.Tensor (std)       : {m_reused[0]:6.2f} us [{m_reused[1]:6.2f}, {m_reused[2]:6.2f}]")
    print(f"  (c) --enable-tvm-ffi               : {m_tvm[0]:6.2f} us [{m_tvm[1]:6.2f}, {m_tvm[2]:6.2f}]")
    print(f"  (d) CUDA Graph replay              : {m_graph[0]:6.2f} us [{m_graph[1]:6.2f}, {m_graph[2]:6.2f}]")


def main():
    print("device:", torch.cuda.get_device_name(0), "cutlass:", cutlass.__version__)

    print("\n=== [1] Advanced Pattern: @cute.struct SharedTileStorage + Constexpr ===")
    n_s = 1024
    a = torch.randn(n_s, dtype=torch.float32, device="cuda")
    b = torch.randn(n_s, dtype=torch.float32, device="cuda")
    c = torch.empty_like(a)
    ta = from_dlpack(a, assumed_align=16).mark_layout_dynamic()
    tb = from_dlpack(b, assumed_align=16).mark_layout_dynamic()
    tc = from_dlpack(c, assumed_align=16).mark_layout_dynamic()
    fn_struct = cute.compile(launch_struct_smem, ta, tb, tc, 2.5)
    fn_struct(ta, tb, tc)
    torch.cuda.synchronize()
    err = (c - (a + b) * 2.5).abs().max().item()
    assert err < 1e-5, f"err={err}"
    # Verify dynamic shape reuse (no recompile) on 2x larger tensor
    a2 = torch.randn(2 * n_s, dtype=torch.float32, device="cuda")
    b2 = torch.randn(2 * n_s, dtype=torch.float32, device="cuda")
    c2 = torch.empty_like(a2)
    fn_struct(
        from_dlpack(a2, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(b2, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(c2, assumed_align=16).mark_layout_dynamic(),
    )
    torch.cuda.synchronize()
    err2 = (c2 - (a2 + b2) * 2.5).abs().max().item()
    assert err2 < 1e-5, f"err2={err2}"
    print(f"  struct_smem_scale (N=1024 -> N=2048 dynamic reuse): max_err={err:.2e}, {err2:.2e} PASS")

    M_k1, N_k1 = 256, 512
    a_m = torch.randn((M_k1, N_k1), dtype=torch.float32, device="cuda")
    b_m = torch.randn((M_k1, N_k1), dtype=torch.float32, device="cuda")
    c_m = torch.empty_like(a_m)
    ma_m, mb_m, mc_m = from_dlpack(a_m), from_dlpack(b_m), from_dlpack(c_m)
    fn_man = cute.compile(launch_add_f32_manual, ma_m, mb_m, mc_m, cutlass.Int32(M_k1), cutlass.Int32(N_k1))
    fn_man(ma_m, mb_m, mc_m, cutlass.Int32(M_k1), cutlass.Int32(N_k1))
    torch.cuda.synchronize()
    err_man = (c_m - (a_m + b_m)).abs().max().item()
    assert err_man == 0.0
    print(f"  add_f32_manual (16x128 tile, 128 threads, {M_k1}x{N_k1}): max_err={err_man:.2e} PASS")

    run_bench_for_shape("small launch-bound (64x64)", 64 * 64)
    run_bench_for_shape("K1 bandwidth-bound (4096x4096)", 4096 * 4096)

    print("\nALL CH13 PHASE 2 B300 CHECKS PASSED")


if __name__ == "__main__":
    main()
