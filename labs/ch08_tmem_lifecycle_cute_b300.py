#!/usr/bin/env python3
"""ch08_tmem_lifecycle_cute_b300.py -- Standalone CuTe Python tcgen05 + TMEM lifecycle GEMM on Blackwell B300.

Demonstrates Constructs C19-C20 of Chapter 9 (`ch08` semantic ID, CuTe Python primary):
  - tcgen05.MmaF16BF16Op + cute.make_tiled_mma + cute.gemm (Construct C19)
  - cutlass.memory.TmemAllocator (alloc_tmem / retrieve_tmem_ptr / relinquish / free),
    tcgen05.commit -> mbarrier, tcgen05.Ld32x32bOp + tcgen05.make_tmem_copy (Construct C20)

Runs four modes matching New Ch 09 (old ch08):
  mode 0 (correct, 128 threads): ACCUMULATE=(k_tile != 0 or kblk != 0), warps 0..3 epilogue
  mode 1 (drill bug, ch08:p03): ACCUMULATE=(kblk != 0) -> overwrites TMEM on every K-tile
  mode 2 (drill fix, ch08:p02): 192 threads, warps 2..5 epilogue with q = warp_idx % 4 -> 0 wrong
  mode 3 (drill bug, ch08:p02): 192 threads, warps 2..5 epilogue with w = warp_idx - 4 -> rows 64..127 wrong (524,288 / 1,048,576)

Run on B300:
  ~/.local/envs/carbon-b300/bin/python labs/ch08_tmem_lifecycle_cute_b300.py
"""
import sys
import time
import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.memory as memory
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.runtime import from_dlpack

BM, BN, BK = 128, 256, 64
MMA_INST_MNK = (128, 256, 16)
MMA_TILER_MNK = (BM, BN, BK)
NUM_TMEM_COLS = 256


class TmemLifecycleGemm:
    def __init__(self, bug_accum: bool = False, epi_warps_2to5: bool = False, bug_epi_quad: bool = False):
        self.bug_accum = bug_accum
        self.epi_warps_2to5 = epi_warps_2to5
        self.bug_epi_quad = bug_epi_quad
        self.num_threads = 192 if epi_warps_2to5 else 128

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        stream: cuda.CUstream,
    ):
        op = tcgen05.MmaF16BF16Op(
            cutlass.Float16,
            cutlass.Float32,
            MMA_INST_MNK,
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)

        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, MMA_TILER_MNK, cutlass.Float16, 1
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, MMA_TILER_MNK, cutlass.Float16, 1
        )

        a_smem_layout_tile = cute.slice_(a_smem_layout, (None, None, None, 0))
        b_smem_layout_tile = cute.slice_(b_smem_layout, (None, None, None, 0))

        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mA, a_smem_layout_tile, MMA_TILER_MNK, tiled_mma
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mB, b_smem_layout_tile, MMA_TILER_MNK, tiled_mma
        )

        a_tx_bytes = cute.size_in_bytes(cutlass.Float16, a_smem_layout_tile)
        b_tx_bytes = cute.size_in_bytes(cutlass.Float16, b_smem_layout_tile)
        tma_tx_bytes = a_tx_bytes + b_tx_bytes

        @cute.struct
        class SharedStorage:
            tma_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            mma_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float16, cute.cosize(a_smem_layout.outer)],
                128,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float16, cute.cosize(b_smem_layout.outer)],
                128,
            ]

        grid = (
            cute.ceil_div(cute.size(mC, mode=[0]), BM),
            cute.ceil_div(cute.size(mC, mode=[1]), BN),
            1,
        )

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            mC,
            a_smem_layout,
            b_smem_layout,
            tma_tx_bytes,
            SharedStorage,
        ).launch(grid=grid, block=(self.num_threads, 1, 1), cluster=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        mC: cute.Tensor,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        tma_tx_bytes: cutlass.Constexpr[int],
        SharedStorage: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        lane_idx = cute.arch.lane_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        smem = memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        tma_mbar = storage.tma_mbar.data_ptr()
        mma_mbar = storage.mma_mbar.data_ptr()

        # (0) Init mbarriers (1 arrival each) and TMEM allocator
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(tma_mbar, 1)
                cute.arch.mbarrier_init(mma_mbar, 1)
        cute.arch.mbarrier_init_fence()

        tmem_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
        tmem = memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_barrier,
            allocator_warp_id=0,
        )

        # (1) Allocate 256 TMEM columns (128x256 FP32 accumulator)
        tmem.allocate(NUM_TMEM_COLS)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)

        # Partition GMEM / SMEM / TMEM tiles
        gA = cute.local_tile(mA, MMA_TILER_MNK, (bidx, bidy, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, MMA_TILER_MNK, (bidx, bidy, None), proj=(None, 1, 1))
        gC = cute.local_tile(mC, MMA_TILER_MNK, (bidx, bidy, None), proj=(1, 1, None))

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgC = thr_mma.partition_C(gC)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((BM, BN))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        # (2) + (3) Mainloop: TMA load -> tcgen05.mma -> tcgen05.commit -> wait
        num_k_tiles = cute.size(gA, mode=[2])
        num_kblks = cute.size(tCrA, mode=[2])
        phase = cutlass.Int32(0)

        for k_tile in cutlass.range(num_k_tiles):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(tma_mbar, tma_tx_bytes)
                cute.copy(tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, 0)], tma_bar_ptr=tma_mbar)
                cute.copy(tma_atom_b, tBgB[(None, k_tile)], tBsB[(None, 0)], tma_bar_ptr=tma_mbar)

            cute.arch.mbarrier_wait(tma_mbar, phase)

            if warp_idx == 0:
                for kblk in cutlass.range(num_kblks, unroll_full=True):
                    if cutlass.const_expr(self.bug_accum):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kblk != 0)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) or (kblk != 0))
                    k_crd = (None, None, kblk, 0)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[k_crd], tCrB[k_crd], tCtAcc)
                with cute.arch.elect_one():
                    tcgen05.commit(mma_mbar, None, tcgen05.CtaGroup.ONE)

            cute.arch.mbarrier_wait(mma_mbar, phase)
            phase = phase ^ 1

        # (4) Epilogue: TMEM -> RMEM via tcgen05.Ld32x32bOp(x8), then store to GMEM
        tmem.relinquish_alloc_permit()
        cute.arch.fence_view_async_tmem_load()

        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), cutlass.Float32
        )
        tAcc_2d = tCtAcc[((None, None), 0, 0)]
        gC_2d = tCgC[((None, None), 0, 0)]
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_2d)

        if cutlass.const_expr(not self.epi_warps_2to5):
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc = thr_copy_t2r.partition_S(tAcc_2d)
            tTR_gC = thr_copy_t2r.partition_D(gC_2d)
            tTR_rAcc = cute.make_rmem_tensor(tTR_gC.shape, cutlass.Float32)
            cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.autovec_copy(tTR_rAcc, tTR_gC)
        else:
            # Practice 2 (ch08:p02): warps 2..5 run the epilogue (warp 0 = TMA/MMA, warp 1 idle)
            if warp_idx >= 2 and warp_idx <= 5:
                if cutlass.const_expr(self.bug_epi_quad):
                    w = warp_idx - 4          # bug: copied from warps 4..7 -> negative for warps 2, 3
                else:
                    w = warp_idx % 4          # fix: hardware TMEM lane quadrant is warp_idx % 4
                epi_tidx = 32 * w + lane_idx
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_2d)
                tTR_gC = thr_copy_t2r.partition_D(gC_2d)
                tTR_rAcc = cute.make_rmem_tensor(tTR_gC.shape, cutlass.Float32)
                cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
                cute.arch.fence_view_async_tmem_load()
                if w >= 0 and w < 4:
                    cute.autovec_copy(tTR_rAcc, tTR_gC)

        # (5) Sync all CTA threads before deallocating TMEM
        cute.arch.barrier()
        tmem.free(tmem_ptr)


def run_case(
    M: int,
    N: int,
    K: int,
    bug_accum: bool = False,
    epi_warps_2to5: bool = False,
    bug_epi_quad: bool = False,
    bench: bool = True,
):
    torch.manual_seed(42)
    # Small integer-valued FP16 inputs so FP16->FP32 GEMM is exact (0.0 abs error)
    A = torch.randint(-2, 3, (M, K), device="cuda", dtype=torch.float16)
    B = torch.randint(-2, 3, (N, K), device="cuda", dtype=torch.float16)
    C = torch.full((M, N), -12345.0, device="cuda", dtype=torch.float32)

    a_t = from_dlpack(A, assumed_align=16)
    b_t = from_dlpack(B, assumed_align=16)
    c_t = from_dlpack(C, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    gemm = TmemLifecycleGemm(
        bug_accum=bug_accum,
        epi_warps_2to5=epi_warps_2to5,
        bug_epi_quad=bug_epi_quad,
    )
    compiled = cute.compile(gemm, a_t, b_t, c_t, stream)
    compiled(a_t, b_t, c_t, stream)
    torch.cuda.synchronize()

    ref = torch.matmul(A.float(), B.float().T)
    diff = (C - ref).abs()
    max_err = diff.max().item()
    wrong_mask = diff > 1e-3
    wrong = int(wrong_mask.sum().item())
    rows_idx = torch.arange(M, device="cuda").unsqueeze(1) % 128
    wrong_lo = int((wrong_mask & (rows_idx < 64)).sum().item())
    wrong_hi = int((wrong_mask & (rows_idx >= 64)).sum().item())

    if bug_accum:
        tag = "BUG(accum kblk!=0)"
    elif epi_warps_2to5 and bug_epi_quad:
        tag = "BUG(warps2..5 w=warp-4)"
    elif epi_warps_2to5:
        tag = "FIXED(warps2..5 q=warp%4)"
    else:
        tag = "CORRECT"
    print(
        f"[{tag}] shape {M}x{N}x{K}: max_abs_err={max_err:.3e}, wrong={wrong}/{M*N} "
        f"(rows 0-63: {wrong_lo}, rows 64-127: {wrong_hi})"
    )

    if not bug_accum and not bug_epi_quad:
        assert wrong == 0 and max_err == 0.0, f"Expected exact match, got max_err={max_err}"
    elif bug_epi_quad:
        assert wrong_lo == 0 and wrong_hi == (M * N) // 2, f"got lo={wrong_lo}, hi={wrong_hi}"
    else:
        assert wrong > 0, "Expected bug_accum mode to fail for K > BK!"

    if bench and not bug_accum and not bug_epi_quad:
        for _ in range(5):
            compiled(a_t, b_t, c_t, stream)
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(20):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            compiled(a_t, b_t, c_t, stream)
            e_ev.record()
            torch.cuda.synchronize()
            times_ms.append(s_ev.elapsed_time(e_ev))
        times_ms.sort()
        med_us = times_ms[len(times_ms) // 2] * 1e3
        min_us = times_ms[0] * 1e3
        max_us = times_ms[-1] * 1e3
        tflops = (2.0 * M * N * K) / (med_us * 1e-6) / 1e12
        print(
            f"  timing {M}x{N}x{K} fp16->fp32 (20 trials, 5 warmup): "
            f"median {med_us:.1f} us [min {min_us:.1f}, max {max_us:.1f}] -> {tflops:.1f} TFLOP/s"
        )


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, cutlass {cutlass.__version__}")
    run_case(1024, 1024, 1024, bug_accum=False, bench=True)
    run_case(1024, 1024, 1024, bug_accum=True, bench=False)
    run_case(1024, 1024, 1024, epi_warps_2to5=True, bug_epi_quad=False, bench=False)
    run_case(1024, 1024, 1024, epi_warps_2to5=True, bug_epi_quad=True, bench=False)
    run_case(4096, 4096, 4096, bug_accum=False, bench=True)
    print("ALL CHECKS PASSED")
