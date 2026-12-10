#!/usr/bin/env python3
"""Chapter 01 CuTe Python kernels & B300 verification/benchmarks.

Covers all New Ch 01 kernels using Constructs C01-C04 only:
  1. divergence_bad / divergence_good  (Sec 2.1: SM, warp, SIMT)
  2. saxpy_tile + CUTE_DSL_KEEP=ptx    (Sec 4: Occupancy, Constexpr, range_constexpr & ptxas -v)
  3. copy_ilp                          (Practice 3: ILP K=1,2,4,8,16 at 25% & 100% occupancy)
  4. compute_div_cute                  (Sec 10.1: compute-isolated P-way warp divergence P=1..32)
  5. wave_staircase_cute               (Sec 10.1: 148-SM wave-quantization staircase at 1 CTA/SM)
"""

import glob
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack


# ---------------------------------------------------------------------------
# 1. Warp divergence: bad (odd/even lane split) vs good (warp-uniform branch)
# ---------------------------------------------------------------------------
@cute.kernel
def divergence_bad_kernel(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        val = x[i]
        if i % 2 == 0:
            y[i] = cute.math.exp(val)
        else:
            y[i] = cute.math.sqrt(val)


@cute.kernel
def divergence_good_kernel(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        val = x[i]
        warp = i // 32
        if warp % 2 == 0:
            y[i] = cute.math.exp(val)
        else:
            y[i] = cute.math.sqrt(val)


@cute.jit
def launch_divergence_bad(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
    threads = 256
    blocks = (n + threads - 1) // threads
    divergence_bad_kernel(x, y, n).launch(grid=(blocks, 1, 1), block=(threads, 1, 1))


@cute.jit
def launch_divergence_good(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
    threads = 256
    blocks = (n + threads - 1) // threads
    divergence_good_kernel(x, y, n).launch(grid=(blocks, 1, 1), block=(threads, 1, 1))


# ---------------------------------------------------------------------------
# 2. SAXPY with compile-time BLOCK & UNROLL (Construct #4: Constexpr)
# ---------------------------------------------------------------------------
@cute.kernel
def saxpy_tile_kernel(
    a: cutlass.Float32,
    x: cute.Tensor,
    y: cute.Tensor,
    n: cutlass.Int32,
    BLOCK: cutlass.Constexpr[int],
    UNROLL: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    base = bidx * (BLOCK * UNROLL) + tidx
    for k in cutlass.range_constexpr(UNROLL):
        i = base + k * BLOCK
        if i < n:
            y[i] = a * x[i] + y[i]


@cute.jit
def launch_saxpy_tile(
    a: cutlass.Float32,
    x: cute.Tensor,
    y: cute.Tensor,
    n: cutlass.Int32,
    BLOCK: cutlass.Constexpr[int] = 256,
    UNROLL: cutlass.Constexpr[int] = 4,
):
    tile = BLOCK * UNROLL
    blocks = (n + tile - 1) // tile
    saxpy_tile_kernel(a, x, y, n, BLOCK, UNROLL).launch(
        grid=(blocks, 1, 1), block=(BLOCK, 1, 1)
    )


# ---------------------------------------------------------------------------
# 3. ILP copy kernel (Practice 3: K loads in flight per thread)
# ---------------------------------------------------------------------------
@cute.kernel
def copy_ilp_kernel(
    inp: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
    K: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    gdim, _, _ = cute.arch.grid_dim()
    tid = bidx * bdim + tidx
    stride = gdim * bdim
    base = tid
    while base < n:
        vals = [cutlass.Float32(0.0)] * K
        for k in cutlass.range_constexpr(K):
            i = base + k * stride
            if i < n:
                vals[k] = inp[i]
        for k in cutlass.range_constexpr(K):
            i = base + k * stride
            if i < n:
                out[i] = vals[k]
        base = base + K * stride


@cute.jit
def launch_copy_ilp(
    inp: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
    blocks: cutlass.Int32,
    K: cutlass.Constexpr[int],
):
    copy_ilp_kernel(inp, out, n, K).launch(grid=(blocks, 1, 1), block=(256, 1, 1))


# ---------------------------------------------------------------------------
# 4. Compute-isolated P-way warp divergence (P = 1, 2, 4, 8, 16, 32)
# ---------------------------------------------------------------------------
@cute.kernel
def compute_div_cute_kernel(
    out: cute.Tensor,
    iters: cutlass.Int32,
    P: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    tid = bidx * bdim + tidx
    lane = tidx % 32
    bucket = lane % P
    a = cutlass.Float32(1.0001) + cutlass.Float32(1e-6) * cutlass.Float32(lane)
    b = cutlass.Float32(0.9999)
    c_base = cutlass.Float32(0.0001)
    for p in cutlass.range_constexpr(P):
        if bucket == p:
            c = c_base + cutlass.Float32(p) * cutlass.Float32(1e-7)
            k = cutlass.Int32(0)
            while k < iters:
                for _ in cutlass.range_constexpr(4):
                    a = a * b + c
                k = k + 4
    if a == cutlass.Float32(987654321.0):
        out[tid] = a


@cute.jit
def launch_compute_div_cute(
    out: cute.Tensor,
    blocks: cutlass.Int32,
    iters: cutlass.Int32,
    P: cutlass.Constexpr[int],
):
    compute_div_cute_kernel(out, iters, P).launch(grid=(blocks, 1, 1), block=(256, 1, 1))


# ---------------------------------------------------------------------------
# 5. 148-SM wave-quantization staircase (1 CTA/SM via register footprint)
#    With block=1024 (32 warps/CTA), >32 regs/thread uses >32,768 regs/CTA,
#    capping SM103 (65,536 regs/SM) at strictly 1 resident CTA per SM using
#    Constructs C01-C04 only (verified below via ptxas -v).
# ---------------------------------------------------------------------------
@cute.kernel
def wave_staircase_cute_kernel(
    seed: cute.Tensor,
    out: cute.Tensor,
    iters: cutlass.Int32,
    NREG: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    tid = bidx * bdim + tidx
    base = seed[tidx]
    b = cutlass.Float32(0.99999)
    acc = [cutlass.Float32(0.0)] * NREG
    for r in cutlass.range_constexpr(NREG):
        acc[r] = base + cutlass.Float32(r + 1) * cutlass.Float32(1e-4)
    k = cutlass.Int32(0)
    while k < iters:
        for r in cutlass.range_constexpr(NREG):
            acc[r] = acc[r] * b + cutlass.Float32(1e-5) * cutlass.Float32(r + 1)
        k = k + 1
    total = cutlass.Float32(0.0)
    for r in cutlass.range_constexpr(NREG):
        total = total + acc[r]
    if total == cutlass.Float32(987654321.0):
        out[tid % 4096] = total


@cute.jit
def launch_wave_staircase_cute(
    seed: cute.Tensor,
    out: cute.Tensor,
    blocks: cutlass.Int32,
    iters: cutlass.Int32,
    NREG: cutlass.Constexpr[int] = 40,
):
    wave_staircase_cute_kernel(seed, out, iters, NREG).launch(
        grid=(blocks, 1, 1), block=(1024, 1, 1)
    )


def find_ptxas() -> str | None:
    env_bin = os.path.join(
        sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages", "nvidia", "cu13", "bin", "ptxas",
    )
    if os.path.isfile(env_bin):
        return env_bin
    return shutil.which("ptxas")


def inspect_ptxas_registers(label: str, fn_jit, *args, arch_flag: str = "sm_103a") -> str:
    dump_dir = tempfile.mkdtemp(prefix=f"ch01_ptx_{label}_")
    try:
        cute.compile(fn_jit, *args, options=f"--keep-ptx --dump-dir {dump_dir}")
        ptx_files = sorted(glob.glob(os.path.join(dump_dir, "*.ptx")))
        if not ptx_files:
            return f"[{label}] no .ptx emitted"
        ptxas = find_ptxas()
        if not ptxas:
            return f"[{label}] ptx={os.path.basename(ptx_files[-1])} (ptxas not on PATH)"
        proc = subprocess.run(
            [ptxas, f"-arch={arch_flag}", "-v", ptx_files[-1], "-o", os.path.join(dump_dir, "out.cubin")],
            capture_output=True,
            text=True,
            check=True,
        )
        info = (proc.stderr or proc.stdout).strip()
        return f"[{label}]\n" + "\n".join("  " + ln for ln in info.splitlines())
    finally:
        shutil.rmtree(dump_dir, ignore_errors=True)


def bench_ms(fn, warmup=5, reps=9):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} (cc {p.major}.{p.minor}, {p.multi_processor_count} SMs)")
    print(
        f"Versions: python={platform.python_version()}, "
        f"torch={torch.__version__}, cuda={torch.version.cuda}, "
        f"cutlass={cutlass.__version__}"
    )

    # --- 1. Divergence benchmark (N = 16,777,216 floats, matching Sec 10.2) ---
    n_div = 16_777_216
    x_div = torch.linspace(0.5, 2.0, n_div, device="cuda", dtype=torch.float32)
    y_bad = torch.empty_like(x_div)
    y_good = torch.empty_like(x_div)
    x_div_c, y_bad_c, y_good_c = from_dlpack(x_div), from_dlpack(y_bad), from_dlpack(y_good)

    fn_bad = cute.compile(launch_divergence_bad, x_div_c, y_bad_c, cutlass.Int32(n_div))
    fn_good = cute.compile(launch_divergence_good, x_div_c, y_good_c, cutlass.Int32(n_div))

    ms_bad = bench_ms(lambda: fn_bad(x_div_c, y_bad_c, cutlass.Int32(n_div)))
    ms_good = bench_ms(lambda: fn_good(x_div_c, y_good_c, cutlass.Int32(n_div)))
    idx = torch.arange(n_div, device="cuda")
    ref_bad = torch.where(idx % 2 == 0, torch.exp(x_div), torch.sqrt(x_div))
    ref_good = torch.where((idx // 32) % 2 == 0, torch.exp(x_div), torch.sqrt(x_div))
    err_bad = (y_bad - ref_bad).abs().max().item()
    err_good = (y_good - ref_good).abs().max().item()
    bw_bad = (n_div * 8) / (ms_bad * 1e-3) / 1e9
    bw_good = (n_div * 8) / (ms_good * 1e-3) / 1e9
    print(
        f"[divergence N={n_div}] bad: {ms_bad:.4f} ms ({bw_bad:.1f} GB/s, max_err={err_bad:.2e}) | "
        f"good: {ms_good:.4f} ms ({bw_good:.1f} GB/s, max_err={err_good:.2e}) | "
        f"ratio={ms_bad / ms_good:.2f}x"
    )
    assert err_bad < 1e-5 and err_good < 1e-5

    # --- 2. SAXPY tile check (N = 16,777,216 floats, 12 B/elem) ---
    a_val = cutlass.Float32(2.5)
    y_saxpy = torch.ones_like(x_div)
    y_saxpy_c = from_dlpack(y_saxpy)
    fn_saxpy = cute.compile(launch_saxpy_tile, a_val, x_div_c, y_saxpy_c, cutlass.Int32(n_div), 256, 4)
    fn_saxpy(a_val, x_div_c, y_saxpy_c, cutlass.Int32(n_div))
    torch.cuda.synchronize()
    ref_saxpy = 2.5 * x_div + 1.0
    err_saxpy = (y_saxpy - ref_saxpy).abs().max().item()
    ms_saxpy = bench_ms(lambda: fn_saxpy(a_val, x_div_c, y_saxpy_c, cutlass.Int32(n_div)))
    bw_saxpy = (n_div * 12) / (ms_saxpy * 1e-3) / 1e9
    print(f"[saxpy_tile N={n_div} BLOCK=256 UNROLL=4] {ms_saxpy:.4f} ms ({bw_saxpy:.1f} GB/s, max_err={err_saxpy:.2e})")
    assert err_saxpy < 1e-5

    # --- 3a. copy_ilp4 (Sec 10.2: N = 16,777,216, 148*8 blocks) ---
    out_div = torch.empty_like(x_div)
    out_div_c = from_dlpack(out_div)
    sm_count = p.multi_processor_count
    fn_ilp4_16m = cute.compile(
        launch_copy_ilp, x_div_c, out_div_c, cutlass.Int32(n_div), cutlass.Int32(sm_count * 8), 4
    )
    ms_ilp4_16m = bench_ms(
        lambda: fn_ilp4_16m(x_div_c, out_div_c, cutlass.Int32(n_div), cutlass.Int32(sm_count * 8))
    )
    err_ilp4_16m = (out_div - x_div).abs().max().item()
    bw_ilp4_16m = (n_div * 8) / (ms_ilp4_16m * 1e-3) / 1e9
    print(
        f"[copy_ilp4 N={n_div} blocks={sm_count*8}] {ms_ilp4_16m:.4f} ms "
        f"({bw_ilp4_16m:.1f} GB/s, max_err={err_ilp4_16m:.2e})"
    )
    assert err_ilp4_16m == 0.0

    # --- 3b. Practice 3 ILP sweep: N = 2^28 floats, K in {1,2,4,8,16}, 25% & 100% occ ---
    n_ilp = 1 << 28
    inp = torch.arange(n_ilp, device="cuda", dtype=torch.float32)
    out = torch.empty_like(inp)
    inp_c, out_c = from_dlpack(inp), from_dlpack(out)
    print(f"\n[copy_ilp sweep N=2^28={n_ilp} ({n_ilp*8/1e9:.3f} GB R+W)]")
    print(f"{'K':>4s} | {'25% occ (148*2 blks)':>22s} | {'100% occ (148*8 blks)':>22s} | {'max_err':>8s}")
    for K in (1, 2, 4, 8, 16):
        fn_k = cute.compile(
            launch_copy_ilp, inp_c, out_c, cutlass.Int32(n_ilp), cutlass.Int32(sm_count * 2), K
        )
        ms_25 = bench_ms(
            lambda fn=fn_k: fn(inp_c, out_c, cutlass.Int32(n_ilp), cutlass.Int32(sm_count * 2))
        )
        bw_25 = (n_ilp * 8) / (ms_25 * 1e-3) / 1e9
        ms_100 = bench_ms(
            lambda fn=fn_k: fn(inp_c, out_c, cutlass.Int32(n_ilp), cutlass.Int32(sm_count * 8))
        )
        bw_100 = (n_ilp * 8) / (ms_100 * 1e-3) / 1e9
        err = (out - inp).abs().max().item()
        assert err == 0.0
        print(f"{K:4d} | {bw_25:8.1f} GB/s ({ms_25:6.3f} ms) | {bw_100:8.1f} GB/s ({ms_100:6.3f} ms) | {err:8.1e}")

    # --- 4. CUTE_DSL_KEEP=ptx + ptxas -v register check (Construct C04) ---
    arch_flag = f"sm_{p.major}{p.minor}a" if p.major >= 9 else f"sm_{p.major}{p.minor}"
    print(f"\n[ptxas -v register check via --keep-ptx ({arch_flag})]")
    print(inspect_ptxas_registers("saxpy_tile_U4", launch_saxpy_tile, a_val, x_div_c, y_saxpy_c, cutlass.Int32(n_div), 256, 4, arch_flag=arch_flag))
    print(inspect_ptxas_registers("copy_ilp_K1", launch_copy_ilp, x_div_c, out_div_c, cutlass.Int32(n_div), cutlass.Int32(sm_count * 8), 1, arch_flag=arch_flag))
    print(inspect_ptxas_registers("copy_ilp_K16", launch_copy_ilp, x_div_c, out_div_c, cutlass.Int32(n_div), cutlass.Int32(sm_count * 2), 16, arch_flag=arch_flag))

    # --- 5. Compute-isolated P-way warp divergence (P = 1..32) ---
    sink = torch.zeros(max(4096, sm_count * 4 * 256), device="cuda", dtype=torch.float32)
    sink_c = from_dlpack(sink)
    print("\n[compute_div_cute P-way warp divergence (iters=4096, grid=148*4 x 256)]")
    base_div_ms = None
    for P in (1, 2, 4, 8, 16, 32):
        fn_p = cute.compile(
            launch_compute_div_cute, sink_c, cutlass.Int32(sm_count * 4), cutlass.Int32(4096), P
        )
        ms_p = bench_ms(
            lambda fn=fn_p: fn(sink_c, cutlass.Int32(sm_count * 4), cutlass.Int32(4096)),
            warmup=5,
            reps=11,
        )
        if base_div_ms is None:
            base_div_ms = ms_p
        print(
            f"  P={P:2d}  time={ms_p:.4f} ms  slowdown={ms_p / base_div_ms:5.2f}x  "
            f"rel_throughput={base_div_ms / ms_p:.3f} (ideal {1.0 / P:.3f})"
        )

    # --- 6. 148-SM wave-quantization staircase (1 CTA/SM via >32 regs x 1024 threads) ---
    seed = torch.linspace(1.0, 1.001, 1024, device="cuda", dtype=torch.float32)
    seed_c = from_dlpack(seed)
    print("\n[wave_staircase_cute 148-SM staircase (block=1024, NREG=40 -> 1 CTA/SM)]")
    print(inspect_ptxas_registers("wave_staircase_NREG40", launch_wave_staircase_cute, seed_c, sink_c, cutlass.Int32(sm_count), cutlass.Int32(4096), 40, arch_flag=arch_flag))
    fn_wave = cute.compile(
        launch_wave_staircase_cute, seed_c, sink_c, cutlass.Int32(sm_count), cutlass.Int32(4096), 40
    )
    w1_ms = None
    for g in (140, 148, 149, 222, 296, 297, 370, 444, 445):
        ms_g = bench_ms(
            lambda grid_ctas=g: fn_wave(seed_c, sink_c, cutlass.Int32(grid_ctas), cutlass.Int32(4096)),
            warmup=5,
            reps=11,
        )
        if g == sm_count:
            w1_ms = ms_g
        waves = (g + sm_count - 1) // sm_count
        eff = g / (waves * sm_count) * 100.0
        ratio = (ms_g / w1_ms) if w1_ms else 1.0
        print(
            f"  CTAs={g:3d}  waves={waves}  wave_eff={eff:5.1f}%  "
            f"time={ms_g:.4f} ms  ratio_vs_{sm_count}={ratio:.2f}x"
        )

    print("\nALL CH01 CUTE PYTHON CHECKS PASSED")


if __name__ == "__main__":
    main()
