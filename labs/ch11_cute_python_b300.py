#!/usr/bin/env python3
"""New Chapter 5 (old ch11, CuTe Python primary) — B300 verification, profiling & sanitizer lab.

Modes:
  python labs/ch11_cute_python_b300.py                 # full verification & Event benchmarks
  python labs/ch11_cute_python_b300.py --mode profile  # 1-warmup + timed launches for nsys / ncu
  python labs/ch11_cute_python_b300.py --mode trace    # torch.profiler CUDA kernel ranking table
  python labs/ch11_cute_python_b300.py --mode scale_bug    # unguarded n=1000 OOB for compute-sanitizer
  python labs/ch11_cute_python_b300.py --mode scale_fixed  # guarded n=1000 clean run for compute-sanitizer

Covers all CuTe Python kernels in New Ch 05:
  1. scale (bounds-guarded 1D kernel — sanitizer_cases & scale_fixed)
  2. shift (SMEM neighbor shift with sync_threads — sanitizer_cases)
  3. sum_atomic vs sum_block_tree (nondeterministic atomic_add vs deterministic 2-stage tree)
  4. get_x_aos vs get_x_soa (AoS 12 B stride vs SoA 4 B stride at N = 2**26)

Environment: ~/.local/envs/carbon-b300 (nvidia-cutlass-dsl 4.9.0, PyTorch 2.13.0+cu130)
"""
import argparse
import struct
import time
import torch
import cutlass
import cutlass.cute as cute
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


# ---------------------------------------------------------------------------
# 1. Sanitizer cases: scale (guarded) & shift (SMEM + sync_threads)
# ---------------------------------------------------------------------------
@cute.kernel
def scale_kernel(gX: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        gX[i] = gX[i] * cutlass.Float32(2.0)


@cute.jit
def launch_scale(mX: cute.Tensor, n: cutlass.Int32):
    grid = ((n + 255) // 256, 1, 1)
    scale_kernel(mX, n).launch(grid=grid, block=(256, 1, 1))


@cute.kernel
def scale_oob_kernel(gX: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    # Intentionally missing `if i < n:` bounds guard for compute-sanitizer memcheck demo
    gX[i] = gX[i] * cutlass.Float32(2.0)


@cute.jit
def launch_scale_oob(mX: cute.Tensor, n: cutlass.Int32):
    grid = ((n + 255) // 256, 1, 1)
    scale_oob_kernel(mX, n).launch(grid=grid, block=(256, 1, 1))


@cute.kernel
def shift_kernel(gIn: cute.Tensor, gOut: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cmem.SmemAllocator()
    s = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256), byte_alignment=16)
    s[tidx] = gIn[tidx]
    cute.arch.sync_threads()
    gOut[tidx] = s[(tidx + 1) % 256]


@cute.jit
def launch_shift(mIn: cute.Tensor, mOut: cute.Tensor):
    shift_kernel(mIn, mOut).launch(grid=(1, 1, 1), block=(256, 1, 1))


# ---------------------------------------------------------------------------
# 2. Determinism: sum_atomic vs sum_block_tree
# ---------------------------------------------------------------------------
@cute.kernel
def sum_atomic_kernel(gX: cute.Tensor, gOut: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        cute.arch.atomic_add(gOut.iterator, gX[i])


@cute.jit
def launch_sum_atomic(mX: cute.Tensor, mOut: cute.Tensor, n: cutlass.Int32):
    grid = ((n + 255) // 256, 1, 1)
    sum_atomic_kernel(mX, mOut, n).launch(grid=grid, block=(256, 1, 1))


@cute.kernel
def sum_block_tree_kernel(gX: cute.Tensor, gPartial: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    smem = cmem.SmemAllocator()
    s = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256), byte_alignment=16)
    i = bidx * 256 + tidx
    s[tidx] = gX[i] if i < n else cutlass.Float32(0.0)
    cute.arch.sync_threads()
    for step in cutlass.range_constexpr(8):
        off = 128 >> step
        if tidx < off:
            s[tidx] = s[tidx] + s[tidx + off]
        cute.arch.sync_threads()
    if tidx == 0:
        gPartial[bidx] = s[0]


@cute.jit
def launch_sum_block_tree(mX: cute.Tensor, mPartial: cute.Tensor, n: cutlass.Int32):
    grid = ((n + 255) // 256, 1, 1)
    sum_block_tree_kernel(mX, mPartial, n).launch(grid=grid, block=(256, 1, 1))


# ---------------------------------------------------------------------------
# 3. Practice 3: AoS (12 B stride) vs SoA (4 B stride)
# ---------------------------------------------------------------------------
@cute.kernel
def get_x_aos_kernel(gP: cute.Tensor, gOut: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        gOut[i] = gP[i, 0]


@cute.jit
def launch_get_x_aos(mP: cute.Tensor, mOut: cute.Tensor, n: cutlass.Int32):
    grid = ((n + 255) // 256, 1, 1)
    get_x_aos_kernel(mP, mOut, n).launch(grid=grid, block=(256, 1, 1))


@cute.kernel
def get_x_soa_kernel(gPx: cute.Tensor, gOut: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        gOut[i] = gPx[i]


@cute.jit
def launch_get_x_soa(mPx: cute.Tensor, mOut: cute.Tensor, n: cutlass.Int32):
    grid = ((n + 255) // 256, 1, 1)
    get_x_soa_kernel(mPx, mOut, n).launch(grid=grid, block=(256, 1, 1))


def time_cuda_ms(fn, warmup=10, iters=50, flush_l2=False):
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda") if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    times.sort()
    return times[len(times) // 2]


def float_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("all", "profile", "trace", "scale_bug", "scale_fixed"),
        default="all",
    )
    args = ap.parse_args()

    if args.mode in ("scale_bug", "scale_fixed"):
        n_scale = 1000
        x = torch.ones(n_scale, dtype=torch.float32, device="cuda")
        launcher = launch_scale_oob if args.mode == "scale_bug" else launch_scale
        fn = cute.compile(launcher, from_dlpack(x), cutlass.Int32(n_scale))
        fn(from_dlpack(x), cutlass.Int32(n_scale))
        torch.cuda.synchronize()
        bad = int((x != 2.0).sum().item())
        print(f"{args.mode} n={n_scale}: {bad} of {n_scale} elements != 2.0 -> {'PASS' if bad == 0 else 'FAIL'}")
        return

    if args.mode in ("profile", "trace"):
        n_p = 1 << 24
        aos = torch.randn((n_p, 3), dtype=torch.float32, device="cuda").contiguous()
        soa_x = aos[:, 0].contiguous()
        out_aos = torch.empty(n_p, dtype=torch.float32, device="cuda")
        out_soa = torch.empty(n_p, dtype=torch.float32, device="cuda")
        out_atom = torch.zeros(1, dtype=torch.float32, device="cuda")
        partial = torch.zeros((n_p + 255) // 256, dtype=torch.float32, device="cuda")
        fn_aos = cute.compile(launch_get_x_aos, from_dlpack(aos), from_dlpack(out_aos), cutlass.Int32(n_p))
        fn_soa = cute.compile(launch_get_x_soa, from_dlpack(soa_x), from_dlpack(out_soa), cutlass.Int32(n_p))
        fn_atom = cute.compile(launch_sum_atomic, from_dlpack(soa_x), from_dlpack(out_atom), cutlass.Int32(n_p))
        fn_tree = cute.compile(launch_sum_block_tree, from_dlpack(soa_x), from_dlpack(partial), cutlass.Int32(n_p))
        # Warm up once outside profiler
        out_atom.zero_()
        fn_atom(from_dlpack(soa_x), from_dlpack(out_atom), cutlass.Int32(n_p))
        fn_aos(from_dlpack(aos), from_dlpack(out_aos), cutlass.Int32(n_p))
        fn_soa(from_dlpack(soa_x), from_dlpack(out_soa), cutlass.Int32(n_p))
        fn_tree(from_dlpack(soa_x), from_dlpack(partial), cutlass.Int32(n_p))
        torch.cuda.synchronize()
        if args.mode == "trace":
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                for _ in range(4):
                    out_atom.zero_()
                    fn_atom(from_dlpack(soa_x), from_dlpack(out_atom), cutlass.Int32(n_p))
                    fn_aos(from_dlpack(aos), from_dlpack(out_aos), cutlass.Int32(n_p))
                    fn_soa(from_dlpack(soa_x), from_dlpack(out_soa), cutlass.Int32(n_p))
                    fn_tree(from_dlpack(soa_x), from_dlpack(partial), cutlass.Int32(n_p))
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
        else:
            for _ in range(2):
                out_atom.zero_()
                fn_atom(from_dlpack(soa_x), from_dlpack(out_atom), cutlass.Int32(n_p))
                fn_aos(from_dlpack(aos), from_dlpack(out_aos), cutlass.Int32(n_p))
                fn_soa(from_dlpack(soa_x), from_dlpack(out_soa), cutlass.Int32(n_p))
                fn_tree(from_dlpack(soa_x), from_dlpack(partial), cutlass.Int32(n_p))
            torch.cuda.synchronize()
            print(f"profile mode N={n_p} complete")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}  cutlass: {cutlass.__version__}")

    # 1. scale (n = 1000)
    n_scale = 1000
    x = torch.ones(n_scale, dtype=torch.float32, device="cuda")
    fn_scale = cute.compile(launch_scale, from_dlpack(x), cutlass.Int32(n_scale))
    fn_scale(from_dlpack(x), cutlass.Int32(n_scale))
    torch.cuda.synchronize()
    err_scale = (x - 2.0).abs().max().item()
    print(f"[scale] n={n_scale} max_err={err_scale:.1e} PASS={err_scale == 0.0}")
    assert err_scale == 0.0

    # 2. shift (256 threads)
    inp = torch.arange(256, dtype=torch.float32, device="cuda")
    out = torch.zeros_like(inp)
    fn_shift = cute.compile(launch_shift, from_dlpack(inp), from_dlpack(out))
    fn_shift(from_dlpack(inp), from_dlpack(out))
    torch.cuda.synchronize()
    ref_shift = torch.roll(inp, shifts=-1)
    err_shift = (out - ref_shift).abs().max().item()
    print(f"[shift] n=256 max_err={err_shift:.1e} PASS={err_shift == 0.0}")
    assert err_shift == 0.0

    # 3. sum_atomic vs sum_block_tree (n = 1_000_000, 30 runs)
    torch.manual_seed(0)
    n_det = 1_000_000
    x_det = torch.randn(n_det, dtype=torch.float32, device="cuda")
    out_atom = torch.zeros(1, dtype=torch.float32, device="cuda")
    n_blocks = (n_det + 255) // 256
    partial = torch.zeros(n_blocks, dtype=torch.float32, device="cuda")
    fn_atom = cute.compile(launch_sum_atomic, from_dlpack(x_det), from_dlpack(out_atom), cutlass.Int32(n_det))
    fn_tree = cute.compile(launch_sum_block_tree, from_dlpack(x_det), from_dlpack(partial), cutlass.Int32(n_det))

    atom_bits = set()
    tree_bits = set()
    for _ in range(30):
        out_atom.zero_()
        fn_atom(from_dlpack(x_det), from_dlpack(out_atom), cutlass.Int32(n_det))
        fn_tree(from_dlpack(x_det), from_dlpack(partial), cutlass.Int32(n_det))
        torch.cuda.synchronize()
        atom_bits.add(float_bits(out_atom.item()))
        # Stage 2 deterministic fixed-order reduction on host in float32
        p_cpu = partial.cpu().numpy()
        s2 = float(p_cpu.sum())
        tree_bits.add(float_bits(s2))
    ref_f64 = x_det.double().sum().item()
    print(f"[determinism] n={n_det} 30 runs: sum_atomic unique_bits={len(atom_bits)}, "
          f"sum_block_tree unique_bits={len(tree_bits)}, tree_val={s2:.6f}, ref_f64={ref_f64:.6f}")
    assert len(tree_bits) == 1

    # 4. Practice 3: AoS vs SoA at N = 2**26
    n_p = 1 << 26
    aos = torch.randn((n_p, 3), dtype=torch.float32, device="cuda").contiguous()
    soa_x = aos[:, 0].contiguous()
    out_aos = torch.empty(n_p, dtype=torch.float32, device="cuda")
    out_soa = torch.empty(n_p, dtype=torch.float32, device="cuda")
    t_aos_dl = from_dlpack(aos)
    t_soa_dl = from_dlpack(soa_x)
    t_out_aos = from_dlpack(out_aos)
    t_out_soa = from_dlpack(out_soa)
    fn_aos = cute.compile(launch_get_x_aos, t_aos_dl, t_out_aos, cutlass.Int32(n_p))
    fn_soa = cute.compile(launch_get_x_soa, t_soa_dl, t_out_soa, cutlass.Int32(n_p))
    fn_aos(t_aos_dl, t_out_aos, cutlass.Int32(n_p))
    fn_soa(t_soa_dl, t_out_soa, cutlass.Int32(n_p))
    torch.cuda.synchronize()
    assert torch.equal(out_aos, soa_x) and torch.equal(out_soa, soa_x)

    ms_aos = time_cuda_ms(lambda: fn_aos(t_aos_dl, t_out_aos, cutlass.Int32(n_p)))
    ms_soa = time_cuda_ms(lambda: fn_soa(t_soa_dl, t_out_soa, cutlass.Int32(n_p)))
    ms_soa_cold = time_cuda_ms(lambda: fn_soa(t_soa_dl, t_out_soa, cutlass.Int32(n_p)), flush_l2=True)
    us_aos = ms_aos * 1e3
    us_soa = ms_soa * 1e3
    us_soa_cold = ms_soa_cold * 1e3
    useful_bytes = 2 * n_p * 4  # 4 B read + 4 B write per particle
    sector_bytes_aos = n_p * (12 + 4)  # 12 B read sectors + 4 B write
    bw_soa = useful_bytes / (ms_soa * 1e-3) / 1e9
    bw_soa_cold = useful_bytes / (ms_soa_cold * 1e-3) / 1e9
    bw_aos_sec = sector_bytes_aos / (ms_aos * 1e-3) / 1e9
    print(f"[aos_vs_soa] N=2^26: AoS={us_aos:.1f} us ({bw_aos_sec:.0f} GB/s sectors), "
          f"SoA={us_soa:.1f} us ({bw_soa:.0f} GB/s useful; L2-flushed={us_soa_cold:.1f} us, {bw_soa_cold:.0f} GB/s), "
          f"speedup={us_aos/us_soa:.2f}x, mismatches=0")
    print("CH11_CUTE_PYTHON_ALL_PASS")


if __name__ == "__main__":
    main()
