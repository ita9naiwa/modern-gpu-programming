"""Chapter 7 CuTe Python GEMM Optimization Ladder on NVIDIA B300.

Executes, verifies, and benchmarks all CuTe Python FP32 SIMT and BF16 Tensor Core
GEMM ladder rungs on NVIDIA B300 (SM103) using nvidia-cutlass-dsl 4.9.0:
  Step 1:  sgemm_naive         (uncoalesced, tx -> row)
  Step 2:  sgemm_coalesced     (coalesced, tx -> col)
  Step 3:  sgemm_smem          (32x32 SMEM tile, SmemAllocator + sync_threads)
  Step 4:  sgemm_1d_blocktile  (BM=BN=64, BK=8, TM=8, 1D make_rmem_tensor)
  Step 5:  sgemm_2d_blocktile  (BM=BN=128, BK=8, TM=TN=8, 2D outer product)
  Step 6:  sgemm_2d_vec4       (128-bit CopyUniversalOp + transposed sA)
  Step 8:  sgemm_2d_dbuf       (2-stage cp.async CopyG2SOp, row-major sA)
  Step 9:  bf16_warp_mma       (BF16 warp MmaF16BF16Op + LdMatrix8x8x16bOp + make_swizzle(3,3,3) + cute.gemm)
  Step 10: bf16_tcgen05        (Blackwell tcgen05 + TMA + TMEM BF16 CuTe Python rung)
"""

import glob
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

_PTX_DUMP_DIR = os.environ.get("CUTE_DSL_DUMP_DIR") or tempfile.mkdtemp(prefix="ch07_ladder_ptx_")
os.environ.setdefault("CUTE_DSL_KEEP", "ptx")
os.environ.setdefault("CUTE_DSL_DUMP_DIR", _PTX_DUMP_DIR)

import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.warp as warp
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


# ---------------------------------------------------------------------------
# Step 1: Naive (x = row, bad mapping)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_naive_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    tx, ty, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    row = bx * 32 + tx   # x = row (bad mapping: strided A loads)
    col = by * 32 + ty
    if row < M and col < N:
        acc = cutlass.Float32(0.0)
        for k in range(K):
            acc = acc + mA[row, k] * mB[k, col]
        mC[row, col] = acc


@cute.jit
def launch_naive(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_naive_kernel(mA, mB, mC, M, N, K).launch(
        grid=((M + 31) // 32, (N + 31) // 32, 1), block=(32, 32, 1)
    )


# ---------------------------------------------------------------------------
# Step 2: Coalesced (x = col, good mapping)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_coalesced_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    tx, ty, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    row = by * 32 + ty
    col = bx * 32 + tx   # x = column (coalesced B loads and C stores)
    if row < M and col < N:
        acc = cutlass.Float32(0.0)
        for k in range(K):
            acc = acc + mA[row, k] * mB[k, col]
        mC[row, col] = acc


@cute.jit
def launch_coalesced(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_coalesced_kernel(mA, mB, mC, M, N, K).launch(
        grid=((N + 31) // 32, (M + 31) // 32, 1), block=(32, 32, 1)
    )


# ---------------------------------------------------------------------------
# Step 3: Shared-memory tiling (32x32, Construct #10)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_smem_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32,
):
    tx, ty, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    smem = cmem.SmemAllocator()
    s_lay = cute.make_ordered_layout((32, 32), order=(1, 0))
    sA = smem.allocate_tensor(cutlass.Float32, s_lay, 16)
    sB = smem.allocate_tensor(cutlass.Float32, s_lay, 16)
    row = by * 32 + ty
    col = bx * 32 + tx
    acc = cutlass.Float32(0.0)
    for bk in range(0, K, 32):
        sA[ty, tx] = mA[row, bk + tx]
        sB[ty, tx] = mB[bk + ty, col]
        arch.sync_threads()
        for k in cutlass.range_constexpr(32):
            acc = acc + sA[ty, k] * sB[k, tx]
        arch.sync_threads()
    mC[row, col] = acc


@cute.jit
def launch_smem(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_smem_kernel(mA, mB, mC, K).launch(
        grid=(N // 32, M // 32, 1), block=(32, 32, 1)
    )


# ---------------------------------------------------------------------------
# Step 4: 1D register tiling (BM=BN=64, BK=8, TM=8, Construct #11)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_1d_blocktile_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32,
):
    tid, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    smem = cmem.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((64, 8), order=(1, 0)), 16)
    sB = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 64), order=(1, 0)), 16)

    thread_col = tid % 64
    thread_row = tid // 64
    a_row, a_col = tid // 8, tid % 8
    b_row, b_col = tid // 64, tid % 64
    row_base = by * 64
    col_base = bx * 64

    res = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    res.fill(0.0)

    for bk in range(0, K, 8):
        sA[a_row, a_col] = mA[row_base + a_row, bk + a_col]
        sB[b_row, b_col] = mB[bk + b_row, col_base + b_col]
        arch.sync_threads()
        for dot in cutlass.range_constexpr(8):
            b_val = sB[dot, thread_col]
            for r in cutlass.range_constexpr(8):
                res[r] = res[r] + sA[thread_row * 8 + r, dot] * b_val
        arch.sync_threads()

    for r in cutlass.range_constexpr(8):
        mC[row_base + thread_row * 8 + r, col_base + thread_col] = res[r]


@cute.jit
def launch_1d(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_1d_blocktile_kernel(mA, mB, mC, K).launch(
        grid=(N // 64, M // 64, 1), block=(512, 1, 1)
    )


# ---------------------------------------------------------------------------
# Step 5: 2D register tiling (BM=BN=128, BK=8, TM=TN=8, 256 threads)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_2d_blocktile_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32,
):
    tid, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    smem = cmem.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((128, 8), order=(1, 0)), 16)
    sB = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 128), order=(1, 0)), 16)

    thread_col = tid % 16
    thread_row = tid // 16
    a_row, a_col = tid // 8, tid % 8
    b_row, b_col = tid // 128, tid % 128
    row_base = by * 128
    col_base = bx * 128

    acc = cute.make_rmem_tensor(cute.make_ordered_layout((8, 8), order=(1, 0)), cutlass.Float32)
    regM = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    regN = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    acc.fill(0.0)

    for bk in range(0, K, 8):
        for off in cutlass.range_constexpr(0, 128, 32):
            sA[a_row + off, a_col] = mA[row_base + a_row + off, bk + a_col]
        for off in cutlass.range_constexpr(0, 8, 2):
            sB[b_row + off, b_col] = mB[bk + b_row + off, col_base + b_col]
        arch.sync_threads()
        for dot in cutlass.range_constexpr(8):
            for i in cutlass.range_constexpr(8):
                regM[i] = sA[thread_row * 8 + i, dot]
            for j in cutlass.range_constexpr(8):
                regN[j] = sB[dot, thread_col * 8 + j]
            for i in cutlass.range_constexpr(8):
                for j in cutlass.range_constexpr(8):
                    acc[i, j] = acc[i, j] + regM[i] * regN[j]
        arch.sync_threads()

    for i in cutlass.range_constexpr(8):
        for j in cutlass.range_constexpr(8):
            mC[row_base + thread_row * 8 + i, col_base + thread_col * 8 + j] = acc[i, j]


@cute.jit
def launch_2d(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_2d_blocktile_kernel(mA, mB, mC, K).launch(
        grid=(N // 128, M // 128, 1), block=(256, 1, 1)
    )


# ---------------------------------------------------------------------------
# Step 6: Vectorized 128-bit loads + transposed sA (BM=BN=128, BK=8, TM=TN=8)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_2d_vec4_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32,
):
    tid, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    smem = cmem.SmemAllocator()
    # sA stored transposed [BK, BM] so regM reads 8 contiguous floats along BM
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 128), order=(1, 0)), 16)
    sB = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 128), order=(1, 0)), 16)

    thread_col = tid % 16
    thread_row = tid // 16
    a_row, a_col4 = tid // 2, (tid % 2) * 4
    b_row, b_col4 = tid // 32, (tid % 32) * 4

    # 128-bit (float4) tiled copy atoms for A (via register fragment for transpose) and B
    atom128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128)
    tcA = cute.make_tiled_copy_tv(
        atom128,
        cute.make_ordered_layout((128, 2), order=(1, 0)),
        cute.make_ordered_layout((1, 4), order=(1, 0)),
    ).get_slice(tid)
    tcB = cute.make_tiled_copy_tv(
        atom128,
        cute.make_ordered_layout((8, 32), order=(1, 0)),
        cute.make_ordered_layout((1, 4), order=(1, 0)),
    ).get_slice(tid)

    gA_tiles = cute.zipped_divide(mA, (128, 8))
    gB_tiles = cute.zipped_divide(mB, (8, 128))
    gC_tiles = cute.zipped_divide(mC, (128, 128))
    gC_cta = gC_tiles[(None, None), (by, bx)]

    tAgA0 = tcA.partition_S(gA_tiles[(None, None), (by, 0)])
    rA_vec = cute.make_fragment_like(tAgA0)
    acc = cute.make_rmem_tensor(cute.make_ordered_layout((8, 8), order=(1, 0)), cutlass.Float32)
    regM = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    regN = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    acc.fill(0.0)

    num_k_tiles = K // 8
    for kt in range(num_k_tiles):
        gA_k = gA_tiles[(None, None), (by, kt)]
        gB_k = gB_tiles[(None, None), (kt, bx)]
        # 128-bit GMEM load of A into rA_vec, then transpose-store into sA[k, m]
        cute.copy(atom128, tcA.partition_S(gA_k), rA_vec)
        for c in cutlass.range_constexpr(4):
            sA[a_col4 + c, a_row] = rA_vec[c]
        # 128-bit GMEM -> SMEM copy of B
        cute.copy(atom128, tcB.partition_S(gB_k), tcB.partition_D(sB))
        arch.sync_threads()

        for dot in cutlass.range_constexpr(8):
            for i in cutlass.range_constexpr(8):
                regM[i] = sA[dot, thread_row * 8 + i]
            for j in cutlass.range_constexpr(8):
                regN[j] = sB[dot, thread_col * 8 + j]
            for i in cutlass.range_constexpr(8):
                for j in cutlass.range_constexpr(8):
                    acc[i, j] = acc[i, j] + regM[i] * regN[j]
        arch.sync_threads()

    for i in cutlass.range_constexpr(8):
        for j in cutlass.range_constexpr(8):
            gC_cta[thread_row * 8 + i, thread_col * 8 + j] = acc[i, j]


@cute.jit
def launch_vec4(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_2d_vec4_kernel(mA, mB, mC, K).launch(
        grid=(N // 128, M // 128, 1), block=(256, 1, 1)
    )


# ---------------------------------------------------------------------------
# Step 8: 2-stage cp.async double buffering (Construct #12)
# ---------------------------------------------------------------------------
@cute.kernel
def sgemm_2d_dbuf_kernel(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32,
):
    tid, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    smem = cmem.SmemAllocator()
    # Two SMEM stages per operand (doubled SMEM)
    sA_lay = cute.make_ordered_layout((128, 8), order=(1, 0))
    sB_lay = cute.make_ordered_layout((8, 128), order=(1, 0))
    sA0 = smem.allocate_tensor(cutlass.Float32, sA_lay, 16)
    sA1 = smem.allocate_tensor(cutlass.Float32, sA_lay, 16)
    sB0 = smem.allocate_tensor(cutlass.Float32, sB_lay, 16)
    sB1 = smem.allocate_tensor(cutlass.Float32, sB_lay, 16)

    thread_col = tid % 16
    thread_row = tid // 16

    # Construct #12: 128-bit asynchronous GMEM->SMEM copy (cp.async)
    cp_atom = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=128)
    tcA = cute.make_tiled_copy_tv(
        cp_atom,
        cute.make_ordered_layout((128, 2), order=(1, 0)),
        cute.make_ordered_layout((1, 4), order=(1, 0)),
    ).get_slice(tid)
    tcB = cute.make_tiled_copy_tv(
        cp_atom,
        cute.make_ordered_layout((8, 32), order=(1, 0)),
        cute.make_ordered_layout((1, 4), order=(1, 0)),
    ).get_slice(tid)

    gA_tiles = cute.zipped_divide(mA, (128, 8))
    gB_tiles = cute.zipped_divide(mB, (8, 128))
    gC_tiles = cute.zipped_divide(mC, (128, 128))
    gC_cta = gC_tiles[(None, None), (by, bx)]

    acc = cute.make_rmem_tensor(cute.make_ordered_layout((8, 8), order=(1, 0)), cutlass.Float32)
    regM = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    regN = cute.make_rmem_tensor(cute.make_ordered_layout((8,), order=(0,)), cutlass.Float32)
    acc.fill(0.0)

    num_k_tiles = K // 8
    # Prologue: issue tile 0 into stage 0 and commit group 0
    cute.copy(cp_atom, tcA.partition_S(gA_tiles[(None, None), (by, 0)]), tcA.partition_D(sA0))
    cute.copy(cp_atom, tcB.partition_S(gB_tiles[(None, None), (0, bx)]), tcB.partition_D(sB0))
    arch.cp_async_commit_group()

    for kt in range(num_k_tiles):
        stage = kt & 1
        if kt + 1 < num_k_tiles:
            if stage == 0:
                cute.copy(cp_atom, tcA.partition_S(gA_tiles[(None, None), (by, kt + 1)]), tcA.partition_D(sA1))
                cute.copy(cp_atom, tcB.partition_S(gB_tiles[(None, None), (kt + 1, bx)]), tcB.partition_D(sB1))
            else:
                cute.copy(cp_atom, tcA.partition_S(gA_tiles[(None, None), (by, kt + 1)]), tcA.partition_D(sA0))
                cute.copy(cp_atom, tcB.partition_S(gB_tiles[(None, None), (kt + 1, bx)]), tcB.partition_D(sB0))
            arch.cp_async_commit_group()
            arch.cp_async_wait_group(1)   # wait for tile kt while tile kt+1 stays in flight
        else:
            arch.cp_async_wait_group(0)   # final tile: drain all in-flight groups
        arch.sync_threads()

        if stage == 0:
            for dot in cutlass.range_constexpr(8):
                for i in cutlass.range_constexpr(8):
                    regM[i] = sA0[thread_row * 8 + i, dot]
                for j in cutlass.range_constexpr(8):
                    regN[j] = sB0[dot, thread_col * 8 + j]
                for i in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(8):
                        acc[i, j] = acc[i, j] + regM[i] * regN[j]
        else:
            for dot in cutlass.range_constexpr(8):
                for i in cutlass.range_constexpr(8):
                    regM[i] = sA1[thread_row * 8 + i, dot]
                for j in cutlass.range_constexpr(8):
                    regN[j] = sB1[dot, thread_col * 8 + j]
                for i in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(8):
                        acc[i, j] = acc[i, j] + regM[i] * regN[j]
        arch.sync_threads()

    for i in cutlass.range_constexpr(8):
        for j in cutlass.range_constexpr(8):
            gC_cta[thread_row * 8 + i, thread_col * 8 + j] = acc[i, j]


@cute.jit
def launch_dbuf(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    sgemm_2d_dbuf_kernel(mA, mB, mC, K).launch(
        grid=(N // 128, M // 128, 1), block=(256, 1, 1)
    )


# ---------------------------------------------------------------------------
# Step 9: BF16 Tensor Core GEMM in CuTe Python (MmaF16BF16Op + LdMatrix8x8x16bOp + make_swizzle(3,3,3) + cute.gemm)
# mA: (M, K) K-major BF16, mB_nk: (N, K) K-major BF16, mC: (M, N) FP32
# ---------------------------------------------------------------------------
@cute.kernel
def bf16_warp_mma_kernel(
    mA: cute.Tensor, mB_nk: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32,
):
    tid, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    smem = cmem.SmemAllocator()

    # 128x64 BF16 tiles (128 B row) with Ch 06 make_swizzle(3, 3, 3) + 2-stage cp.async (64 KiB SMEM)
    atom_swz = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
    )
    s_lay = cute.tile_to_shape(atom_swz, (128, 64), (0, 1))
    sA0 = smem.allocate_tensor(cutlass.BFloat16, s_lay, 128)
    sA1 = smem.allocate_tensor(cutlass.BFloat16, s_lay, 128)
    sB0 = smem.allocate_tensor(cutlass.BFloat16, s_lay, 128)
    sB1 = smem.allocate_tensor(cutlass.BFloat16, s_lay, 128)

    # 128-bit cp.async (8 BF16 elements per thread): 256 threads = 32x8 tiles a (32, 64) strip; 4 strips cover (128, 64)
    cp_atom = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
    tc_g2s = cute.make_tiled_copy_tv(
        cp_atom,
        cute.make_ordered_layout((32, 8), order=(1, 0)),
        cute.make_ordered_layout((1, 8), order=(1, 0)),
    ).get_slice(tid)

    # Construct C15: make_tiled_mma + cute.gemm across 8 warps (4x2 warp layout, 128x128x64 CTA tile)
    mma_op = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((4, 2, 1)), permutation_mnk=(64, 32, 16))
    thr_mma = tiled_mma.get_slice(tid)

    ld_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
    s2r_A = cute.make_tiled_copy_A(ld_atom, tiled_mma)
    s2r_B = cute.make_tiled_copy_B(ld_atom, tiled_mma)
    thr_s2r_A = s2r_A.get_slice(tid)
    thr_s2r_B = s2r_B.get_slice(tid)

    gA_tiles = cute.zipped_divide(mA, (128, 64))
    gB_tiles = cute.zipped_divide(mB_nk, (128, 64))
    gC_tiles = cute.zipped_divide(mC, (128, 128))
    gC_cta = gC_tiles[(None, None), (by, bx)]

    tCsA0 = thr_mma.partition_A(sA0)
    tCsB0 = thr_mma.partition_B(sB0)
    tCrA = tiled_mma.make_fragment_A(tCsA0)
    tCrB = tiled_mma.make_fragment_B(tCsB0)
    tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((128, 128)), cutlass.Float32)
    tCrC.fill(0.0)

    tAsA0 = thr_s2r_A.partition_S(sA0)
    tAsA1 = thr_s2r_A.partition_S(sA1)
    tBsB0 = thr_s2r_B.partition_S(sB0)
    tBsB1 = thr_s2r_B.partition_S(sB1)
    tArA = thr_s2r_A.retile(tCrA)
    tBrB = thr_s2r_B.retile(tCrB)

    num_k_tiles = K // 64
    cute.copy(cp_atom, tc_g2s.partition_S(gA_tiles[(None, None), (by, 0)]), tc_g2s.partition_D(sA0))
    cute.copy(cp_atom, tc_g2s.partition_S(gB_tiles[(None, None), (bx, 0)]), tc_g2s.partition_D(sB0))
    arch.cp_async_commit_group()

    for kt in range(num_k_tiles):
        stage = kt & 1
        if kt + 1 < num_k_tiles:
            if stage == 0:
                cute.copy(cp_atom, tc_g2s.partition_S(gA_tiles[(None, None), (by, kt + 1)]), tc_g2s.partition_D(sA1))
                cute.copy(cp_atom, tc_g2s.partition_S(gB_tiles[(None, None), (bx, kt + 1)]), tc_g2s.partition_D(sB1))
            else:
                cute.copy(cp_atom, tc_g2s.partition_S(gA_tiles[(None, None), (by, kt + 1)]), tc_g2s.partition_D(sA0))
                cute.copy(cp_atom, tc_g2s.partition_S(gB_tiles[(None, None), (bx, kt + 1)]), tc_g2s.partition_D(sB0))
            arch.cp_async_commit_group()
            arch.cp_async_wait_group(1)
        else:
            arch.cp_async_wait_group(0)
        arch.sync_threads()

        if stage == 0:
            for kb in cutlass.range_constexpr(4):
                cute.copy(s2r_A, tAsA0[None, None, kb], tArA[None, None, kb])
                cute.copy(s2r_B, tBsB0[None, None, kb], tBrB[None, None, kb])
                cute.gemm(tiled_mma, tCrC, tCrA[None, None, kb], tCrB[None, None, kb], tCrC)
        else:
            for kb in cutlass.range_constexpr(4):
                cute.copy(s2r_A, tAsA1[None, None, kb], tArA[None, None, kb])
                cute.copy(s2r_B, tBsB1[None, None, kb], tBrB[None, None, kb])
                cute.gemm(tiled_mma, tCrC, tCrA[None, None, kb], tCrB[None, None, kb], tCrC)
        arch.sync_threads()

    tCgC = thr_mma.partition_C(gC_cta)
    for idx in cutlass.range_constexpr(cute.size(tCrC)):
        tCgC[idx] = tCrC[idx]


@cute.jit
def launch_bf16_warp_mma(
    mA: cute.Tensor, mB_nk: cute.Tensor, mC: cute.Tensor,
    M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
):
    bf16_warp_mma_kernel(mA, mB_nk, mC, K).launch(
        grid=(N // 128, M // 128, 1), block=(256, 1, 1)
    )


def extract_ptxas_stats(ptx_dir: str) -> str:
    ptx_files = sorted(glob.glob(os.path.join(ptx_dir, "*.ptx")), key=os.path.getmtime)
    if not ptx_files:
        return "regs=?"
    r = subprocess.run(
        ["ptxas", "-v", "--gpu-name", "sm_103a", ptx_files[-1], "-o", os.devnull],
        capture_output=True, text=True,
    )
    txt = (r.stdout or "") + (r.stderr or "")
    m_reg = re.search(r"Used (\d+) registers", txt)
    m_smem = re.search(r"(\d+) bytes smem", txt)
    m_spill = re.search(r"(\d+) bytes spill stores", txt)
    m_stack = re.search(r"(\d+) bytes cumulative stack size", txt)
    regs = m_reg.group(1) if m_reg else "?"
    smem_b = m_smem.group(1) if m_smem else "0"
    spill_b = m_spill.group(1) if m_spill else (m_stack.group(1) if m_stack else "0")
    return f"regs={regs:>3s} smem={smem_b:>5s}B spill={spill_b}B"


def bench_rung(name, launcher, a, b, ref, warmup=3, reps=10, collect_ptxas=False):
    M, K = a.shape
    N = ref.shape[1]
    c = torch.zeros((M, N), dtype=torch.float32, device="cuda")
    ta = from_dlpack(a, assumed_align=16)
    tb = from_dlpack(b, assumed_align=16)
    tc = from_dlpack(c, assumed_align=16)
    ptx_info = ""
    if collect_ptxas:
        for old_ptx in glob.glob(os.path.join(_PTX_DUMP_DIR, "*.ptx")):
            os.remove(old_ptx)
        fn = cute.compile(launcher, ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
        ptx_info = "  [" + extract_ptxas_stats(_PTX_DUMP_DIR) + "]"
    else:
        fn = cute.compile(launcher, ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
    fn(ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
    torch.cuda.synchronize()
    err = (c - ref).abs().max().item()
    tol = 5e-2 if a.dtype == torch.bfloat16 else 1e-2
    assert err < tol, f"{name} failed accuracy check: max_err={err} (tol={tol})"

    for _ in range(warmup):
        fn(ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    med_ms = statistics.median(times_ms)
    gflops = (2.0 * M * N * K) / (med_ms * 1e-3) / 1e9
    print(f"  {name:20s}  N={N}  med={med_ms:7.3f} ms  {gflops:9.1f} GFLOP/s  max_err={err:.2e}  PASS{ptx_info}", flush=True)
    return med_ms, gflops, err


def bench_torch_matmul(label: str, a: torch.Tensor, b: torch.Tensor, warmup: int = 5, reps: int = 10):
    M, K = a.shape
    _, N = b.shape
    for _ in range(warmup):
        _ = a @ b
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _ = a @ b
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    med_ms = statistics.median(times_ms)
    gflops = (2.0 * M * N * K) / (med_ms * 1e-3) / 1e9
    print(f"  {label:20s}  N={N}  med={med_ms:7.3f} ms  {gflops:9.1f} GFLOP/s  (reference)", flush=True)
    return med_ms, gflops


def run_tcgen05_cute_rung(N: int):
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch17", "kernels")
    if not os.path.exists(os.path.join(kdir, "cute_blackwell_dense_gemm.py")):
        raise FileNotFoundError(os.path.join(kdir, "cute_blackwell_dense_gemm.py"))
    code = (
        f"import sys; sys.path.insert(0, {kdir!r}); import cutlass; "
        f"from cute_blackwell_dense_gemm import run; "
        f"us1 = run(({N},{N},{N},1), cutlass.BFloat16, cutlass.BFloat16, cutlass.Float32, 'k', 'k', 'n', "
        f"mma_tiler_mn=(128,256), cluster_shape_mn=(1,1), use_2cta_instrs=False, use_tma_store=True, "
        f"tolerance=0.1, warmup_iterations=10, iterations=20, skip_ref_check=False, use_cold_l2=False); "
        f"us2 = run(({N},{N},{N},1), cutlass.BFloat16, cutlass.BFloat16, cutlass.Float32, 'k', 'k', 'n', "
        f"mma_tiler_mn=(256,256), cluster_shape_mn=(2,1), use_2cta_instrs=True, use_tma_store=True, "
        f"tolerance=0.1, warmup_iterations=10, iterations=20, skip_ref_check=False, use_cold_l2=False); "
        f"print(f'TCGEN05_OK {{us1:.4f}} {{us2:.4f}}')"
    )
    env_sub = os.environ.copy()
    env_sub.pop("CUTE_DSL_KEEP", None)
    env_sub.pop("CUTE_DSL_DUMP_DIR", None)
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, env=env_sub)
    out = (r.stdout or "") + (r.stderr or "")
    m_ok = re.search(r"^TCGEN05_OK (\d+\.\d+) (\d+\.\d+)$", r.stdout or "", re.MULTILINE)
    if r.returncode == 0 and m_ok and all(float(t) > 0 for t in m_ok.groups()):
        for label, us_s in (("10a_tcgen05_1cta", m_ok.group(1)), ("10b_tcgen05_2cta", m_ok.group(2))):
            us = float(us_s)
            ms = us * 1e-3
            tflops = (2.0 * N * N * N) / (us * 1e-6) / 1e12
            print(f"  {label:20s}  N={N}  med={ms:7.3f} ms  {tflops*1e3:9.1f} GFLOP/s  ({tflops:7.1f} TFLOP/s)  PASS", flush=True)
    else:
        tail = " | ".join(l.strip() for l in out.splitlines()[-4:] if l.strip())
        raise RuntimeError(f"Step 10 failed for N={N} (exit {r.returncode}, expected two positive timings). {tail}")


def main():
    torch.manual_seed(0)
    rungs = [
        ("1_naive", launch_naive),
        ("2_coalesced", launch_coalesced),
        ("3_smem", launch_smem),
        ("4_1d_blocktile", launch_1d),
        ("5_2d_blocktile", launch_2d),
        ("6_2d_vec4", launch_vec4),
        ("8_2d_dbuf", launch_dbuf),
    ]

    if len(sys.argv) >= 3 and sys.argv[1] == "--only":
        target = sys.argv[2]
        N = int(sys.argv[3]) if len(sys.argv) >= 4 else 2048
        a = torch.randn((N, N), dtype=torch.float32, device="cuda") * 0.1
        b = torch.randn((N, N), dtype=torch.float32, device="cuda") * 0.1
        c = torch.zeros((N, N), dtype=torch.float32, device="cuda")
        ta = from_dlpack(a, assumed_align=16)
        tb = from_dlpack(b, assumed_align=16)
        tc = from_dlpack(c, assumed_align=16)
        rdict = dict(rungs)
        fn = cute.compile(rdict[target], ta, tb, tc, cutlass.Int32(N), cutlass.Int32(N), cutlass.Int32(N))
        fn(ta, tb, tc, cutlass.Int32(N), cutlass.Int32(N), cutlass.Int32(N))
        torch.cuda.synchronize()
        print(f"RAN {target} N={N}")
        return

    props = torch.cuda.get_device_properties(0)
    print(f"device: {props.name} (cc {props.major}.{props.minor}, {props.multi_processor_count} SMs) | torch: {torch.__version__} | cutlass: {cutlass.__version__}")
    torch.backends.cuda.matmul.allow_tf32 = False

    for idx_n, N in enumerate((2048, 4096)):
        a = torch.randn((N, N), dtype=torch.float32, device="cuda") * 0.1
        b = torch.randn((N, N), dtype=torch.float32, device="cuda") * 0.1
        ref = a @ b
        reps = 10 if N == 2048 else 5
        print(f"\n=== CuTe Python FP32 GEMM Ladder on B300 (M=N=K={N}, median of {reps} runs) ===", flush=True)
        bench_torch_matmul("cublas_fp32", a, b, warmup=3, reps=reps)
        for name, fn in rungs:
            r_reps = 3 if (N == 4096 and name == "1_naive") else reps
            bench_rung(name, fn, a, b, ref, warmup=2, reps=r_reps, collect_ptxas=(idx_n == 0))

    print("\n=== CuTe Python BF16 Tensor Core Rungs on B300 (Step 9 warp MMA + Step 10 tcgen05) ===", flush=True)
    for idx_n, N in enumerate((2048, 4096, 8192)):
        a_bf16 = (torch.randn((N, N), dtype=torch.float32, device="cuda") * 0.1).to(torch.bfloat16)
        b_bf16 = (torch.randn((N, N), dtype=torch.float32, device="cuda") * 0.1).to(torch.bfloat16)
        b_nk_bf16 = b_bf16.t().contiguous()
        ref_bf16 = a_bf16.float() @ b_bf16.float()
        bench_rung("9_warp_mma_bf16", launch_bf16_warp_mma, a_bf16, b_nk_bf16, ref_bf16, warmup=3, reps=10, collect_ptxas=(idx_n == 0))
        run_tcgen05_cute_rung(N)
        bench_torch_matmul("cublas_bf16", a_bf16, b_bf16, warmup=5, reps=10)

    print("\nALL CH07 CUTE PYTHON LADDER RUNGS PASSED", flush=True)


if __name__ == "__main__":
    main()
