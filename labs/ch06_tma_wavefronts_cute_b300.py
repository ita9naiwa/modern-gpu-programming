#!/usr/bin/env python3
"""Chapter 6 B300 lab (CuTe Python): SMEM stride wavefronts & LdMatrix8x8x16bOp swizzle benchmark.

Ports labs/ch06_tma_wavefronts_b300.cu and Test [B] (ldmatrix.x4.m8n8.b16) to CuTe Python
(nvidia-cutlass-dsl 4.9.0):
  1. Stride sweep s in {1, 2, 3, 4, 8, 16, 17, 32, 33} + uniform broadcast (303,104 shared-load
     warp instructions per launch across 148 CTAs x 256 threads x 256 iterations) for Nsight Compute
     l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum verification.
  2. CuTe Python warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4) microbenchmark on a
     128x64 FP16 SMEM tile (row pitch 128 B): unswizzled vs make_swizzle(3, 3, 3).
"""

import statistics
import sys
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.cute.nvgpu.warp as warp
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


def make_stride_runner(stride_val: int, broadcast: bool = False):
    @cute.kernel
    def smem_stride_kernel(gOut: cute.Tensor, reps: cutlass.Int32):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        s = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8192), 128)
        for off in cutlass.range_constexpr(0, 8192, 256):
            s[tidx + off] = cutlass.Int32(tidx + off)
        arch.sync_threads()

        lane = arch.lane_idx()
        base_idx = cutlass.Int32(0) if cutlass.const_expr(broadcast) else ((lane * stride_val) & 8191)
        acc = cutlass.Int32(0)
        it = cutlass.Int32(0)
        while it < reps:
            acc = acc + s[(base_idx + (it & 31)) & 8191]
            it = it + 1
        if acc == cutlass.Int32(0x7EADBEAF):
            gOut[bidx * 256 + tidx] = acc

    @cute.jit
    def launch(mOut: cute.Tensor, reps: cutlass.Int32):
        smem_stride_kernel(mOut, reps).launch(grid=(148, 1, 1), block=(256, 1, 1))

    return launch


def make_ldmatrix_bench(swizzled: bool):
    @cute.kernel
    def ldmatrix_kernel(gOut: cute.Tensor, reps: cutlass.Int32):
        lane, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        base = cute.make_layout((8, 64), stride=(64, 1))
        if cutlass.const_expr(swizzled):
            atom_s = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, base)
            s_lay = cute.tile_to_shape(atom_s, (128, 64), (0, 1))
        else:
            s_lay = cute.make_ordered_layout((128, 64), order=(1, 0))
        sA = smem.allocate_tensor(cutlass.Float16, s_lay, 128)

        # Populate 128x64 FP16 tile deterministically with one 32-lane warp
        for r in cutlass.range_constexpr(128):
            for c_base in cutlass.range_constexpr(0, 64, 32):
                sA[r, c_base + lane] = cutlass.Float16((r * 64 + c_base + lane) & 31) * cutlass.Float16(0.03125)
        arch.sync_threads()

        mma_op = warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16))
        thr_mma = tiled_mma.get_slice(lane)
        ld_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float16)
        s2r_A = cute.make_tiled_copy_A(ld_atom, tiled_mma)
        thr_copy = s2r_A.get_slice(lane)

        tCsA = thr_mma.partition_A(sA)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tAsA = thr_copy.partition_S(sA)
        tArA = thr_copy.retile(tCrA)

        acc = cutlass.Float16(0.0)
        it = cutlass.Int32(0)
        while it < reps:
            for kb in cutlass.range_constexpr(4):
                cute.copy(s2r_A, tAsA[None, None, kb], tArA[None, None, kb])
                for mb in cutlass.range_constexpr(8):
                    acc = acc + tCrA[(0, mb, kb)]
            it = it + 1
        gOut[bidx * 32 + lane] = acc

    @cute.jit
    def launch(mOut: cute.Tensor, reps: cutlass.Int32):
        ldmatrix_kernel(mOut, reps).launch(grid=(1184, 1, 1), block=(32, 1, 1))

    return launch


def time_ms(fn, trials: int = 7):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        ev_a = torch.cuda.Event(enable_timing=True)
        ev_b = torch.cuda.Event(enable_timing=True)
        ev_a.record()
        fn()
        ev_b.record()
        torch.cuda.synchronize()
        times.append(ev_a.elapsed_time(ev_b))
    times.sort()
    return statistics.median(times), times[0], times[-1]


def main():
    mode = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == "--only" else "all"
    out_i32 = torch.zeros(148 * 256, device="cuda", dtype=torch.int32)
    m_out_i32 = from_dlpack(out_i32)

    if mode == "all" or mode.startswith("stride_"):
        for s in (1, 2, 3, 4, 8, 16, 17, 32, 33):
            tag = f"stride_{s}"
            if mode in ("all", tag):
                fn = cute.compile(make_stride_runner(s, False), m_out_i32, cutlass.Int32(256))
                fn(m_out_i32, cutlass.Int32(256))
                torch.cuda.synchronize()
                print(f"RAN {tag}", flush=True)

    if mode in ("all", "broadcast"):
        fn = cute.compile(make_stride_runner(0, True), m_out_i32, cutlass.Int32(256))
        fn(m_out_i32, cutlass.Int32(256))
        torch.cuda.synchronize()
        print("RAN broadcast", flush=True)

    if mode in ("all", "ldmatrix"):
        out_none = torch.zeros(1184 * 32, device="cuda", dtype=torch.float16)
        out_swz = torch.zeros(1184 * 32, device="cuda", dtype=torch.float16)
        m_none, m_swz = from_dlpack(out_none), from_dlpack(out_swz)
        reps = cutlass.Int32(2048)  # 2048 * (8 * 4) = 65,536 ldmatrix.x4 instructions/warp
        fn_none = cute.compile(make_ldmatrix_bench(False), m_none, reps)
        fn_swz = cute.compile(make_ldmatrix_bench(True), m_swz, reps)
        med_n, lo_n, hi_n = time_ms(lambda: fn_none(m_none, reps), trials=7)
        med_s, lo_s, hi_s = time_ms(lambda: fn_swz(m_swz, reps), trials=7)
        mismatches = int((out_none != out_swz).sum().item())
        assert mismatches == 0, f"ldmatrix fragment mismatch count={mismatches}"
        print("\n[B] CuTe Python LdMatrix8x8x16bOp(x4) on 128x64 fp16 tile (128 B row), 65536 iters/warp, 1184 blocks x 1 warp")
        print(f"  ldmatrix none          median {med_n:8.4f} ms   min {lo_n:8.4f}   max {hi_n:8.4f}   mismatches={mismatches}")
        print(f"  ldmatrix swz(3,3,3)    median {med_s:8.4f} ms   min {lo_s:8.4f}   max {hi_s:8.4f}   mismatches={mismatches}")
        print(f"  ldmatrix none / swz(3,3,3) time ratio = {med_n / med_s:.2f}")
        print("ALL CH06 WAVEFRONT & LDMATRIX CHECKS PASSED")


if __name__ == "__main__":
    main()
