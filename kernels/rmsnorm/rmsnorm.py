#!/usr/bin/env python3
"""Read the kernels in order. Keep fused.py beside this file.

python3 kernels/rmsnorm/rmsnorm.py --stage naive --shape 7 5
python3 kernels/rmsnorm/rmsnorm.py --stage vector --shape 4096 4096 --dump-dir /tmp/rms
python3 kernels/rmsnorm/rmsnorm.py
"""
import argparse
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch

from fused import _fused_add_rmsnorm_1pass_jit, bench_us

THREADS = 256
VEC = 8
TILE = THREADS * VEC
EPS = 1e-6
STAGES = ("naive", "warp", "block", "vector", "split", "fused")


@cute.kernel
def naive(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, inv: cute.Tensor,
          M: cutlass.Int32, D: cutlass.Int32, eps: cutlass.Float32):
    # One thread owns every column of one row.
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    row = block * THREADS + tid
    if row < M:  # The last block can have more threads than remaining rows.
        total = cutlass.Float32(0.0)
        col = cutlass.Int32(0)  # Pass 1 only needs x.
        while col < D:
            v = cutlass.Float32(x[row, col])
            total = total + v * v
            col = col + 1
        scale = cute.math.rsqrt(total / cutlass.Float32(D) + eps)
        inv[row] = scale
        col = cutlass.Int32(0)  # Pass 2 needs x again, this time with the scale.
        while col < D:
            v = cutlass.Float32(x[row, col])
            weight = cutlass.Float32(w[0, col])
            y[row, col] = cutlass.BFloat16(v * scale * weight)
            col = col + 1


@cute.kernel
def warp(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, inv: cute.Tensor,
         D: cutlass.Int32, eps: cutlass.Float32):
    # A block has one warp. Each lane accumulates a different stripe.
    row, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    local = cutlass.Float32(0.0)
    col = lane
    while col < D:
        v = cutlass.Float32(x[row, col])
        local = local + v * v
        col = col + 32

    # Lanes with empty stripes participate with zero.
    total = cute.arch.warp_reduction_sum(local)
    scale = cute.math.rsqrt(total / cutlass.Float32(D) + eps)
    if lane == 0:  # Every lane has the scale. Only one should store it.
        inv[row] = scale
    col = lane
    while col < D:
        v = cutlass.Float32(x[row, col])
        weight = cutlass.Float32(w[0, col])
        y[row, col] = cutlass.BFloat16(v * scale * weight)
        col = col + 32


@cute.jit
def block_scale(local: cutlass.Float32, D: cutlass.Int32, eps: cutlass.Float32):
    lane = cute.arch.lane_idx()
    wid = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    slots = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)
    partial = cute.arch.warp_reduction_sum(local)
    if lane == 0:
        slots[wid] = partial  # Warp 1 publishes its sum from thread 32.
    cute.arch.sync_threads()  # All eight warp sums are ready.

    if wid == 0:  # Thread 1 can now read warp 1's contribution.
        value = slots[lane] if lane < 8 else cutlass.Float32(0.0)
        total = cute.arch.warp_reduction_sum(value)
        if lane == 0:
            slots[0] = cute.math.rsqrt(total / cutlass.Float32(D) + eps)
    cute.arch.sync_threads()  # Slot zero now contains the scale.
    return slots[0]


@cute.kernel
def block(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, inv: cute.Tensor,
          D: cutlass.Int32, eps: cutlass.Float32):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    local = cutlass.Float32(0.0)
    col = tid
    while col < D:
        v = cutlass.Float32(x[row, col])
        local = local + v * v
        col = col + THREADS  # Eight warps share the row.

    scale = block_scale(local, D, eps)  # Even a thread with no columns joins.
    if tid == 0:
        inv[row] = scale
    col = tid
    while col < D:
        v = cutlass.Float32(x[row, col])
        weight = cutlass.Float32(w[0, col])
        y[row, col] = cutlass.BFloat16(v * scale * weight)
        col = col + THREADS


@cute.kernel
def vector(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, inv: cute.Tensor,
           D: cutlass.Int32, eps: cutlass.Float32, tiles: cutlass.Constexpr[int]):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16,
                               num_bits_per_copy=128)
    threads = cute.make_layout((1, THREADS), stride=(THREADS, 1))
    values = cute.make_layout((1, VEC), stride=(VEC, 1))
    part = cute.make_tiled_copy_tv(atom, threads, values).get_slice(tid)
    saved = cute.make_rmem_tensor(cute.make_layout((tiles, VEC)), cutlass.BFloat16)

    local = cutlass.Float32(0.0)
    for t in cutlass.range_constexpr(tiles):
        base = t * TILE + tid * VEC  # First column of this thread's pack.
        src = part.partition_S(cute.local_tile(x, (1, TILE), (row, t)))
        frag = cute.make_fragment_like(src)
        if base + VEC <= D:
            cute.copy(atom, src, frag)
        else:
            # A scalar guard must precede each access in a short pack.
            for j in cutlass.range_constexpr(VEC):
                frag[j] = cutlass.BFloat16(0.0)
                if base + j < D:
                    frag[j] = x[row, base + j]
        for j in cutlass.range_constexpr(VEC):
            saved[t, j] = frag[j]  # Keep both tiles alive when D = 4096.
            v = cutlass.Float32(frag[j])
            local = local + v * v

    scale = block_scale(local, D, eps)
    if tid == 0:
        inv[row] = scale
    for t in cutlass.range_constexpr(tiles):
        base = t * TILE + tid * VEC
        weights = part.partition_S(cute.local_tile(w, (1, TILE), (0, t)))
        dst = part.partition_D(cute.local_tile(y, (1, TILE), (row, t)))
        if base + VEC <= D:
            rw = cute.make_fragment_like(weights)
            ry = cute.make_fragment_like(dst)
            cute.copy(atom, weights, rw)
            for j in cutlass.range_constexpr(VEC):
                v = cutlass.Float32(saved[t, j])  # No second global read of x.
                ry[j] = cutlass.BFloat16(v * scale * cutlass.Float32(rw[j]))
            cute.copy(atom, ry, dst)
        else:
            for j in cutlass.range_constexpr(VEC):
                if base + j < D:
                    v = cutlass.Float32(saved[t, j])
                    weight = cutlass.Float32(w[0, base + j])
                    y[row, base + j] = cutlass.BFloat16(v * scale * weight)


@cute.jit
def launch(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, inv: cute.Tensor,
           M: cutlass.Int32, D: cutlass.Int32, eps: cutlass.Float32,
           stage: cutlass.Constexpr[str], tiles: cutlass.Constexpr[int],
           stream: cuda.CUstream):
    if cutlass.const_expr(stage == "naive"):
        naive(x, w, y, inv, M, D, eps).launch(
            grid=((M + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1), stream=stream)
    elif cutlass.const_expr(stage == "warp"):
        warp(x, w, y, inv, D, eps).launch(
            grid=(M, 1, 1), block=(32, 1, 1), stream=stream)
    elif cutlass.const_expr(stage == "block"):
        block(x, w, y, inv, D, eps).launch(
            grid=(M, 1, 1), block=(THREADS, 1, 1), stream=stream)
    else:
        vector(x, w, y, inv, D, eps, tiles).launch(
            grid=(M, 1, 1), block=(THREADS, 1, 1), stream=stream)


def reference(x, w, residual=None):
    # Round the residual once, before computing the row statistic in FP64.
    h = x if residual is None else (x.float() + residual.float()).bfloat16()
    hf = h.double()
    inv = torch.rsqrt(hf.square().mean(dim=1) + EPS)
    y = (hf * inv[:, None] * w.double()).bfloat16()
    return y, h, inv.float()


def prepare(stage, x, r, w, y, h, inv, dump_dir):
    M, D = x.shape
    tiles = (D + TILE - 1) // TILE
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (cutlass.Int32(M), cutlass.Int32(D), cutlass.Float32(EPS))
    options = ""
    if dump_dir:
        path = Path(dump_dir) / stage / f"{M}x{D}"
        path.mkdir(parents=True, exist_ok=True)
        major, minor = torch.cuda.get_device_capability()
        options = f"--gpu-arch sm_{major}{minor}a --keep-ptx --keep-sass --dump-dir {path}"

    def view(tensor):
        assert tensor.data_ptr() % 16 == 0 and tensor.stride(0) % VEC == 0
        return from_dlpack(tensor, assumed_align=16)

    if stage == "fused":
        tensors = (view(x), view(r), view(w), view(y), view(h), from_dlpack(inv))
        fn = cute.compile(_fused_add_rmsnorm_1pass_jit, *tensors, *args, tiles, stream,
                          options=options)
    else:
        src = h if stage == "split" else x  # Bind the view before filling h.
        tensors = (view(src), view(w), view(y), from_dlpack(inv))
        kernel = "vector" if stage == "split" else stage
        fn = cute.compile(launch, *tensors, *args, kernel, tiles, stream, options=options)

    def run():
        if stage == "split":
            torch.add(x, r, out=h)  # The next call reads h on the same stream.
        fn(*tensors, *args, stream)

    return run


def experiment(M, D, stages, timing, dump_dir):
    # Keep every row 16-byte aligned. Extra storage is outside the logical view.
    pitch = ((D + VEC - 1) // VEC) * VEC
    spec = dict(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(0)

    def input_matrix(rows):
        storage = torch.randn(rows, pitch, **spec)
        storage[:, D:] = float("nan")
        return storage[:, :D]

    x, r, w = input_matrix(M), input_matrix(M), input_matrix(1)
    if M >= 3 and D >= 2:
        # Trace the first row by hand. The next row checks epsilon.
        x[:2].zero_()
        r[:2].zero_()
        x[0, 0], x[0, -1], w[0, 0] = 3, 4, 1
    print(f"M={M} D={D} pitch={pitch} BF16 eps={EPS:g}")
    for stage in stages:
        residual = stage in ("split", "fused")
        y_store = torch.full((M, pitch), -99, **spec)
        h_store = torch.full_like(y_store, -99)
        y, h = y_store[:, :D], h_store[:, :D]
        y.fill_(float("nan"))
        h.fill_(float("nan"))
        inv = torch.full((M,), float("nan"), device="cuda", dtype=torch.float32)
        run = prepare(stage, x, r, w, y, h, inv, dump_dir)
        run()
        ref_y, ref_h, ref_inv = reference(x, w, r if residual else None)
        torch.testing.assert_close(inv, ref_inv, rtol=5e-5, atol=0)
        torch.testing.assert_close(y, ref_y, rtol=8e-3, atol=1e-6)
        if residual:
            torch.testing.assert_close(h, ref_h, rtol=0, atol=0)
        assert (y_store[:, D:] == -99).all() and (h_store[:, D:] == -99).all()
        err = (y.float() - ref_y.float()).abs().max().item()
        rel = ((inv - ref_inv) / ref_inv).abs().max().item()
        print(f"  [PASS] {stage:6s} y[0,0]={y[0, 0].item():.6g} "
              f"max_abs_y={err:.3g} max_rel_scale={rel:.3g}", end="")
        if timing:
            med, low, high = bench_us(run, warmup=3, trials=7, reps=5)
            print(f" median={med:.3f} us [{low:.3f}, {high:.3f}]", end="")
        print(flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compare CuTe RMSNorm implementations")
    parser.add_argument("--stage", choices=STAGES, help="default: all six implementations")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("M", "D"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dump-dir", help="save PTX and SASS by stage and shape")
    args = parser.parse_args()
    if args.shape and (min(args.shape) <= 0 or args.shape[1] > 8192):
        parser.error("provide positive dimensions with D <= 8192 for this register cache")
    print(torch.cuda.get_device_name(), "torch", torch.__version__, "CUDA", torch.version.cuda,
          "cutlass", cutlass.__version__)
    if not args.check_only:
        print("CUDA events, 3 warmups, 7 trials of 5 calls each, median [min, max]")
    stages = [args.stage] if args.stage else STAGES
    shapes = [args.shape] if args.shape else [(7, 5), (7, 33), (7, 2051), (7, 5000), (4096, 4096)]
    for M, D in shapes:
        timing = not args.check_only and (args.shape is not None or M == 4096)
        experiment(M, D, stages, timing, args.dump_dir)


if __name__ == "__main__":
    main()
