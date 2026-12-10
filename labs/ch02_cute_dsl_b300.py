#!/usr/bin/env python3
"""New Chapter 03 (Memory Coalescing, 128-Bit TiledCopy, Warp Collectives, Scan & Atomics)
CuTe Python (nvidia-cutlass-dsl 4.9.0) labs & B300 benchmarks.

Covers all listings & B300 benchmark tables in New Ch 03 (old ch02):
  1. indexing.py        : scale_kernel (1 thread = 1 elem), scale_gs_kernel (grid-stride)
  2. extract_ch0.py     : strided load (stride 64) + coalesced store
     + read_stride      : strided read sweep (s = 1, 2, 4, 8, 32) & out-of-L2 paired s = 1 vs 8
  3. copy_vec128.py     : copy_scalar vs 128-bit vectorized copy (make_tiled_copy_tv + pred)
     + vector_tail.py   : 16 B alignment check + tail handling
     + peel_copy.py     : head-peel + aligned 128-bit vector body + tail
  4. reduce_shfl.py     : SMEM tree reduction vs warp shuffle reduction (shuffle_sync_down)
  5. hillis_steele.py   : Hillis-Steele warp inclusive/exclusive scan (shuffle_sync_up)
     + blelloch_scan.py : Blelloch exclusive scan (2*BLOCK elements per CTA)
  6. atomics.py         : naive per-element vs CTA-reduced atomic_add (N = 2^26) + emit_if
  7. filter_gt.py       : warp-aggregated stream compaction drill
  8. sum_bug.py         : early-return warp-shuffle bug reproduction drill

Run on B300:
  ~/.local/envs/carbon-b300/bin/python labs/ch02_cute_dsl_b300.py
"""
import statistics
import sys
import time
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


def grid_for(m: int, block: int = 256) -> int:
    return (m + block - 1) // block


def bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


# ---------------------------------------------------------------------------
# 1. Indexing idioms: 1-thread-1-element & grid-stride loop (ch02 §1)
# ---------------------------------------------------------------------------
@cute.kernel
def scale_kernel(gX: cute.Tensor, gY: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        gY[i] = alpha * gX[i]


@cute.jit
def launch_scale(mX: cute.Tensor, mY: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32):
    block = 256
    grid = (n + block - 1) // block
    scale_kernel(mX, mY, alpha, n).launch(grid=(grid, 1, 1), block=(block, 1, 1))


@cute.kernel
def scale_gs_kernel(gX: cute.Tensor, gY: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    gdim, _, _ = arch.grid_dim()
    stride = gdim * bdim
    i = bidx * bdim + tidx
    while i < n:
        gY[i] = alpha * gX[i]
        i = i + stride


@cute.jit
def launch_scale_gs(mX: cute.Tensor, mY: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32):
    block = 256
    grid = 148 * 4  # 4 CTAs per SM on B300 (592 blocks)
    scale_gs_kernel(mX, mY, alpha, n).launch(grid=(grid, 1, 1), block=(block, 1, 1))


# ---------------------------------------------------------------------------
# 2. Strided access drill: extract_ch0 (ch02 §2 drill)
# ---------------------------------------------------------------------------
@cute.kernel
def extract_ch0_kernel(gX: cute.Tensor, gOut: cute.Tensor, npix: cutlass.Int32):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    p = bidx * bdim + tidx
    if p < npix:
        gOut[p] = gX[p * 64]


@cute.jit
def launch_extract_ch0(mX: cute.Tensor, mOut: cute.Tensor, npix: cutlass.Int32):
    block = 256
    grid = (npix + block - 1) // block
    extract_ch0_kernel(mX, mOut, npix).launch(grid=(grid, 1, 1), block=(block, 1, 1))


# ---------------------------------------------------------------------------
# 2b. Pitched 2D row access (ch02 §2.4, replaces pitch_rows.cu filt kernel)
# ---------------------------------------------------------------------------
@cute.kernel
def filt_pitched_kernel(
    gImg: cute.Tensor, gOut: cute.Tensor, W: cutlass.Int32, H: cutlass.Int32
):
    tx, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    r = by                  # row
    c = bx * bdim + tx      # column: thread_idx.x runs along the unit-stride axis
    if c < W and r < H:
        gOut[r, c] = cutlass.Float32(0.5) * gImg[r, c]


@cute.jit
def launch_filt_pitched(
    mImg: cute.Tensor, mOut: cute.Tensor, W: cutlass.Int32, H: cutlass.Int32
):
    block = 256
    filt_pitched_kernel(mImg, mOut, W, H).launch(
        grid=((W + block - 1) // block, H, 1), block=(block, 1, 1)
    )


# ---------------------------------------------------------------------------
# 2c. Strided read kernels: L2-resident sweep & out-of-L2 paired stride 1 vs 8
# ---------------------------------------------------------------------------
@cute.kernel
def read_stride_8_kernel(
    gX: cute.Tensor, gSink: cute.Tensor, n_threads: cutlass.Int32, s: cutlass.Int32
):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    tid = bidx * bdim + tidx
    if tid < n_threads:
        acc = cutlass.Float32(0.0)
        s64 = cutlass.Int64(s)
        nt64 = cutlass.Int64(n_threads)
        base64 = cutlass.Int64(tid)
        for k in cutlass.range_constexpr(8):
            idx = (base64 + cutlass.Int64(k) * nt64) * s64
            acc = acc + gX[idx]
        if acc == cutlass.Float32(1.2345e30):
            gSink[0] = acc


@cute.jit
def launch_read_stride_8(
    mX: cute.Tensor, mSink: cute.Tensor, n_threads: cutlass.Int32, s: cutlass.Int32
):
    block = 256
    grid = (n_threads + block - 1) // block
    read_stride_8_kernel(mX, mSink, n_threads, s).launch(grid=(grid, 1, 1), block=(block, 1, 1))


@cute.kernel
def read_stride_pair_kernel(
    gX: cute.Tensor, gSink: cute.Tensor, useful: cutlass.Int64, s: cutlass.Int64
):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    gdim, _, _ = arch.grid_dim()
    t = cutlass.Int64(bidx) * cutlass.Int64(bdim) + cutlass.Int64(tidx)
    step = cutlass.Int64(gdim) * cutlass.Int64(bdim)
    acc = cutlass.Float32(0.0)
    while t < useful:
        acc = acc + gX[t * s]
        t = t + step
    if acc == cutlass.Float32(1.2345e30):
        gSink[0] = acc


@cute.jit
def launch_read_stride_pair(
    mX: cute.Tensor, mSink: cute.Tensor, useful: cutlass.Int64, s: cutlass.Int64
):
    read_stride_pair_kernel(mX, mSink, useful, s).launch(grid=(4096, 1, 1), block=(256, 1, 1))


# ---------------------------------------------------------------------------
# 3. Vectorized 128-bit I/O + tail predication (ch02 §3, Constructs #5–#6)
# ---------------------------------------------------------------------------
@cute.kernel
def copy_scalar_kernel(gIn: cute.Tensor, gOut: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    gdim, _, _ = arch.grid_dim()
    stride = gdim * bdim
    i = bidx * bdim + tidx
    while i < n:
        gOut[i] = gIn[i]
        i = i + stride


@cute.jit
def launch_copy_scalar(mIn: cute.Tensor, mOut: cute.Tensor, n: cutlass.Int32, grid: cutlass.Int32):
    copy_scalar_kernel(mIn, mOut, n).launch(grid=(grid, 1, 1), block=(256, 1, 1))


@cute.kernel
def copy_vec128_kernel(
    gIn: cute.Tensor,
    gOut: cute.Tensor,
    cOut: cute.Tensor,
    shape: cute.Shape,
    thr_layout: cute.Layout,
    val_layout: cute.Layout,
):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    blk_coord = (None, bidx)
    copy_load = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gIn.element_type)
    copy_store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gOut.element_type)
    tcIn = cute.make_tiled_copy_tv(copy_load, thr_layout, val_layout).get_slice(tidx)
    tcOut = cute.make_tiled_copy_tv(copy_store, thr_layout, val_layout).get_slice(tidx)
    tIn = tcIn.partition_S(gIn[blk_coord])
    tOut = tcOut.partition_D(gOut[blk_coord])
    tCrd = tcOut.partition_S(cOut[blk_coord])
    rVal = cute.make_fragment_like(tIn)
    pred = cute.make_rmem_tensor(tCrd.shape, cutlass.Boolean)
    for i in cutlass.range_constexpr(cute.size(pred)):
        pred[i] = cute.elem_less(tCrd[i], shape)
    cute.copy(copy_load, tIn, rVal, pred=pred)
    cute.copy(copy_store, rVal, tOut, pred=pred)


@cute.jit
def launch_copy_vec128(mIn: cute.Tensor, mOut: cute.Tensor):
    # 256 threads x 4 float32s (16 B = 128-bit LDG.E.128 / STG.E.128) = 1024 floats/CTA
    thr_layout = cute.make_ordered_layout((256,), order=(0,))
    val_layout = cute.make_ordered_layout((4,), order=(0,))
    tiler, tv_layout = cute.make_layout_tv(thr_layout, val_layout)
    gIn = cute.zipped_divide(mIn, tiler)
    gOut = cute.zipped_divide(mOut, tiler)
    cOut = cute.zipped_divide(cute.make_identity_tensor(mOut.shape), tiler=tiler)
    copy_vec128_kernel(gIn, gOut, cOut, mOut.shape, thr_layout, val_layout).launch(
        grid=(cute.size(gOut, mode=[1]), 1, 1),
        block=(cute.size(tv_layout, mode=[0]), 1, 1),
    )


# ---------------------------------------------------------------------------
# 4. SMEM tree reduce vs Warp shuffle CTA block_reduce (New Ch 03 §4)
# ---------------------------------------------------------------------------
@cute.kernel
def smem_tree_reduce_kernel(gIn: cute.Tensor, gPartial: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    smem = cmem.SmemAllocator()
    sdata = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK,)), byte_alignment=16)

    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    i = bidx * (BLOCK * 2) + tidx
    v = cutlass.Float32(0.0)
    if i < n:
        v = v + gIn[i]
    if i + BLOCK < n:
        v = v + gIn[i + BLOCK]
    sdata[tidx] = v
    arch.sync_threads()

    for s in (128, 64, 32, 16, 8, 4, 2, 1):
        if tidx < s:
            sdata[tidx] = sdata[tidx] + sdata[tidx + s]
        arch.sync_threads()

    if tidx == 0:
        gPartial[bidx] = sdata[0]


@cute.jit
def launch_smem_tree_reduce(mIn: cute.Tensor, mPartial: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    grid = (n + BLOCK * 2 - 1) // (BLOCK * 2)
    smem_tree_reduce_kernel(mIn, mPartial, n).launch(grid=(grid, 1, 1), block=(BLOCK, 1, 1))


@cute.kernel
def block_reduce_kernel(gIn: cute.Tensor, gPartial: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    smem = cmem.SmemAllocator()
    warp_part = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK // 32,)), byte_alignment=16)

    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    i = bidx * (BLOCK * 2) + tidx
    v = cutlass.Float32(0.0)
    if i < n:
        v = v + gIn[i]
    if i + BLOCK < n:
        v = v + gIn[i + BLOCK]

    # Warp reduction via shuffle_sync_down (5 steps: 16, 8, 4, 2, 1)
    v = v + arch.shuffle_sync_down(v, 16)
    v = v + arch.shuffle_sync_down(v, 8)
    v = v + arch.shuffle_sync_down(v, 4)
    v = v + arch.shuffle_sync_down(v, 2)
    v = v + arch.shuffle_sync_down(v, 1)

    lane = arch.lane_idx()
    wid = arch.warp_idx()
    if lane == 0:
        warp_part[wid] = v
    arch.sync_threads()

    if wid == 0:
        v = warp_part[lane] if lane < (BLOCK // 32) else cutlass.Float32(0.0)
        v = arch.warp_reduction_sum(v)
        if lane == 0:
            gPartial[bidx] = v


@cute.jit
def launch_block_reduce(mIn: cute.Tensor, mPartial: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    grid = (n + BLOCK * 2 - 1) // (BLOCK * 2)
    block_reduce_kernel(mIn, mPartial, n).launch(grid=(grid, 1, 1), block=(BLOCK, 1, 1))


# ---------------------------------------------------------------------------
# 5. Hillis-Steele warp scan (§5.2) & Blelloch exclusive CTA scan (§5.3)
# ---------------------------------------------------------------------------
@cute.kernel
def hillis_steele_warp_scan_kernel(
    gIn: cute.Tensor, gInc: cute.Tensor, gExc: cute.Tensor, n: cutlass.Int32
):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    i = bidx * bdim + tidx
    lane = arch.lane_idx()
    orig = gIn[i] if i < n else cutlass.Float32(0.0)
    v = orig
    for off in cutlass.range_constexpr(5):
        step = 1 << off  # 1, 2, 4, 8, 16
        prev = arch.shuffle_sync_up(v, step)
        if lane >= step:
            v = v + prev
    if i < n:
        gInc[i] = v
        gExc[i] = v - orig


@cute.jit
def launch_hillis_steele_warp_scan(
    mIn: cute.Tensor, mInc: cute.Tensor, mExc: cute.Tensor, n: cutlass.Int32
):
    block = 256
    grid = (n + block - 1) // block
    hillis_steele_warp_scan_kernel(mIn, mInc, mExc, n).launch(grid=(grid, 1, 1), block=(block, 1, 1))


@cute.kernel
def block_inclusive_scan_hs_kernel(gIn: cute.Tensor, gOut: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    smem = cmem.SmemAllocator()
    warp_sums = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK // 32,)), byte_alignment=16)
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    i = bidx * BLOCK + tidx
    lane = arch.lane_idx()
    wid = arch.warp_idx()
    v = gIn[i] if i < n else cutlass.Float32(0.0)
    for off in cutlass.range_constexpr(5):
        step = 1 << off
        prev = arch.shuffle_sync_up(v, step)
        if lane >= step:
            v = v + prev
    if lane == 31:
        warp_sums[wid] = v
    arch.sync_threads()
    if wid == 0:
        ws = warp_sums[lane] if lane < (BLOCK // 32) else cutlass.Float32(0.0)
        for off in cutlass.range_constexpr(3):  # 8 warps -> steps 1, 2, 4
            step = 1 << off
            prev = arch.shuffle_sync_up(ws, step)
            if lane >= step:
                ws = ws + prev
        if lane < (BLOCK // 32):
            warp_sums[lane] = ws
    arch.sync_threads()
    if wid > 0:
        v = v + warp_sums[wid - 1]
    if i < n:
        gOut[i] = v


@cute.jit
def launch_block_inclusive_scan_hs(mIn: cute.Tensor, mOut: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    grid = (n + BLOCK - 1) // BLOCK
    block_inclusive_scan_hs_kernel(mIn, mOut, n).launch(grid=(grid, 1, 1), block=(BLOCK, 1, 1))


@cute.kernel
def scan_blelloch_kernel(gIn: cute.Tensor, gOut: cute.Tensor, gBlockSum: cute.Tensor):
    BLOCK = 256
    N = 2 * BLOCK
    smem = cmem.SmemAllocator()
    s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((N,)), byte_alignment=16)

    tid, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    base = bidx * N
    s[2 * tid] = gIn[base + 2 * tid]
    s[2 * tid + 1] = gIn[base + 2 * tid + 1]

    offset = cutlass.Int32(1)
    d = cutlass.Int32(N >> 1)
    while d > 0:
        arch.sync_threads()
        if tid < d:
            ai = offset * (2 * tid + 1) - 1
            bi = offset * (2 * tid + 2) - 1
            s[bi] = s[bi] + s[ai]
        offset = offset << 1
        d = d >> 1

    if tid == 0:
        gBlockSum[bidx] = s[N - 1]
        s[N - 1] = cutlass.Float32(0.0)

    d = cutlass.Int32(1)
    while d < N:
        offset = offset >> 1
        arch.sync_threads()
        if tid < d:
            ai = offset * (2 * tid + 1) - 1
            bi = offset * (2 * tid + 2) - 1
            t = s[ai]
            s[ai] = s[bi]
            s[bi] = s[bi] + t
        d = d << 1

    arch.sync_threads()
    gOut[base + 2 * tid] = s[2 * tid]
    gOut[base + 2 * tid + 1] = s[2 * tid + 1]


@cute.jit
def launch_scan_blelloch(mIn: cute.Tensor, mOut: cute.Tensor, mBlockSum: cute.Tensor, n_blocks: cutlass.Int32):
    scan_blelloch_kernel(mIn, mOut, mBlockSum).launch(grid=(n_blocks, 1, 1), block=(256, 1, 1))


# ---------------------------------------------------------------------------
# 6. Atomics: per-CTA atomic_add & warp-aggregated filter_gt / emit_if (ch02 §6, Construct #8)
# ---------------------------------------------------------------------------
@cute.kernel
def atomic_block_reduce_kernel(gIn: cute.Tensor, gTotal: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    smem = cmem.SmemAllocator()
    warp_part = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK // 32,)), byte_alignment=16)

    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    i = bidx * (BLOCK * 2) + tidx
    v = cutlass.Float32(0.0)
    if i < n:
        v = v + gIn[i]
    if i + BLOCK < n:
        v = v + gIn[i + BLOCK]
    v = arch.warp_reduction_sum(v)
    lane = arch.lane_idx()
    wid = arch.warp_idx()
    if lane == 0:
        warp_part[wid] = v
    arch.sync_threads()
    if wid == 0:
        v = warp_part[lane] if lane < (BLOCK // 32) else cutlass.Float32(0.0)
        v = arch.warp_reduction_sum(v)
        if lane == 0:
            arch.atomic_add(gTotal.iterator, v)


@cute.jit
def launch_atomic_block_reduce(mIn: cute.Tensor, mTotal: cute.Tensor, n: cutlass.Int32):
    BLOCK = 256
    grid = (n + BLOCK * 2 - 1) // (BLOCK * 2)
    atomic_block_reduce_kernel(mIn, mTotal, n).launch(grid=(grid, 1, 1), block=(BLOCK, 1, 1))


@cute.kernel
def naive_atomic_int_kernel(gTotal: cute.Tensor, n: cutlass.Int64):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    i = cutlass.Int64(bidx) * cutlass.Int64(bdim) + cutlass.Int64(tidx)
    if i < n:
        arch.atomic_add(gTotal.iterator, cutlass.Int32(1))


@cute.jit
def launch_naive_atomic_int(mTotal: cute.Tensor, n: cutlass.Int64):
    THREADS = 256
    grid = (n + THREADS - 1) // THREADS
    naive_atomic_int_kernel(mTotal, n).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1))


@cute.kernel
def reduce_atomic_int_kernel(gTotal: cute.Tensor, n: cutlass.Int64):
    THREADS = 256
    VPT = 8
    smem = cmem.SmemAllocator()
    warp_sums = smem.allocate_tensor(cutlass.Int32, cute.make_layout((THREADS // 32,)), byte_alignment=16)
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    v = cutlass.Int32(0)
    base = cutlass.Int64(bidx) * cutlass.Int64(THREADS * VPT) + cutlass.Int64(tidx)
    for k in cutlass.range_constexpr(VPT):
        i = base + cutlass.Int64(k * THREADS)
        if i < n:
            v = v + cutlass.Int32(1)
    v = v + arch.shuffle_sync_down(v, 16)
    v = v + arch.shuffle_sync_down(v, 8)
    v = v + arch.shuffle_sync_down(v, 4)
    v = v + arch.shuffle_sync_down(v, 2)
    v = v + arch.shuffle_sync_down(v, 1)
    lane = arch.lane_idx()
    wid = arch.warp_idx()
    if lane == 0:
        warp_sums[wid] = v
    arch.sync_threads()
    if wid == 0:
        s = warp_sums[lane] if lane < (THREADS // 32) else cutlass.Int32(0)
        s = s + arch.shuffle_sync_down(s, 16)
        s = s + arch.shuffle_sync_down(s, 8)
        s = s + arch.shuffle_sync_down(s, 4)
        s = s + arch.shuffle_sync_down(s, 2)
        s = s + arch.shuffle_sync_down(s, 1)
        if lane == 0:
            arch.atomic_add(gTotal.iterator, s)


@cute.jit
def launch_reduce_atomic_int(mTotal: cute.Tensor, n: cutlass.Int64):
    THREADS = 256
    VPT = 8
    grid = n // (THREADS * VPT)
    reduce_atomic_int_kernel(mTotal, n).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1))


@cute.kernel
def filter_gt_kernel(
    gX: cute.Tensor,
    gOut: cute.Tensor,
    gCounter: cute.Tensor,
    thr: cutlass.Float32,
    n: cutlass.Int32,
):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    i = bidx * bdim + tidx
    pred = cutlass.Boolean(False)
    val = cutlass.Float32(0.0)
    if i < n:
        val = gX[i]
        pred = val > thr
    m = arch.vote_ballot_sync(pred)
    if m != 0:
        lane = arch.lane_idx()
        um = cutlass.Uint32(m)
        rank = cutlass.Int32(arch.popc(um & arch.lanemask_lt()))
        # Lowest set bit index via popc((um & -um) - 1) (unsigned, safe for lane 31)
        lowest_bit = um & (cutlass.Uint32(0) - um)
        leader = cutlass.Int32(arch.popc(lowest_bit - cutlass.Uint32(1)))
        base = cutlass.Int32(0)
        if lane == leader:
            base = arch.atomic_add(gCounter.iterator, cutlass.Int32(arch.popc(um)))
        base = arch.shuffle_sync(base, leader)
        if i < n and val > thr:
            gOut[base + rank] = val


@cute.jit
def launch_filter_gt(
    mX: cute.Tensor,
    mOut: cute.Tensor,
    mCounter: cute.Tensor,
    thr: cutlass.Float32,
    n: cutlass.Int32,
):
    block = 256
    grid = (n + block - 1) // block
    filter_gt_kernel(mX, mOut, mCounter, thr, n).launch(grid=(grid, 1, 1), block=(block, 1, 1))


# ---------------------------------------------------------------------------
# 7. Practice drill: sum_bug (early return before shuffle_sync_down)
# ---------------------------------------------------------------------------
@cute.kernel
def sum_bug_kernel(gX: cute.Tensor, gPartial: cute.Tensor, n: cutlass.Int32):
    smem = cmem.SmemAllocator()
    warp_part = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:  # Equivalent to `if i >= n: return` — out-of-range lanes skip shuffle & sync_threads!
        v = gX[i]
        v = v + arch.shuffle_sync_down(v, 16)
        v = v + arch.shuffle_sync_down(v, 8)
        v = v + arch.shuffle_sync_down(v, 4)
        v = v + arch.shuffle_sync_down(v, 2)
        v = v + arch.shuffle_sync_down(v, 1)
        lane = arch.lane_idx()
        wid = arch.warp_idx()
        if lane == 0:
            warp_part[wid] = v
        arch.sync_threads()
        if wid == 0:
            v = warp_part[lane] if lane < 8 else cutlass.Float32(0.0)
            v = arch.warp_reduction_sum(v)
            if lane == 0:
                gPartial[bidx] = v


@cute.jit
def launch_sum_bug(mX: cute.Tensor, mPartial: cute.Tensor, n: cutlass.Int32):
    block = 256
    grid = (n + block - 1) // block
    sum_bug_kernel(mX, mPartial, n).launch(grid=(grid, 1, 1), block=(block, 1, 1))


def main():
    print("=== ENVIRONMENT ===")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"GPU          : {torch.cuda.get_device_name(0)} (cc {torch.cuda.get_device_capability(0)})")
    print(f"cutlass.cute : {getattr(cutlass, '__version__', 'unknown')}")
    print("===================", flush=True)

    # 1. scale & scale_gs
    n_s = 1_000_000
    x = torch.randn(n_s, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    mx, my = from_dlpack(x), from_dlpack(y)
    fn_scale = cute.compile(launch_scale, mx, my, cutlass.Float32(2.0), cutlass.Int32(n_s))
    fn_scale(mx, my, cutlass.Float32(2.0), cutlass.Int32(n_s))
    torch.cuda.synchronize()
    err = (y - 2.0 * x).abs().max().item()
    assert err == 0.0
    print(f"[PASS] scale_kernel          n={n_s} max|err|={err}")

    y.zero_()
    fn_scale_gs = cute.compile(launch_scale_gs, mx, my, cutlass.Float32(2.0), cutlass.Int32(n_s))
    fn_scale_gs(mx, my, cutlass.Float32(2.0), cutlass.Int32(n_s))
    torch.cuda.synchronize()
    err = (y - 2.0 * x).abs().max().item()
    assert err == 0.0
    print(f"[PASS] scale_gs_kernel       n={n_s} max|err|={err}")

    # 2. extract_ch0
    npix = 16384
    x_ch = torch.randn(npix * 64, device="cuda", dtype=torch.float32)
    out_ch = torch.zeros(npix, device="cuda", dtype=torch.float32)
    mx_ch, mo_ch = from_dlpack(x_ch), from_dlpack(out_ch)
    fn_ext = cute.compile(launch_extract_ch0, mx_ch, mo_ch, cutlass.Int32(npix))
    fn_ext(mx_ch, mo_ch, cutlass.Int32(npix))
    torch.cuda.synchronize()
    err = (out_ch - x_ch[::64]).abs().max().item()
    assert err == 0.0
    print(f"[PASS] extract_ch0_kernel    npix={npix} max|err|={err}")

    # 3. copy_scalar & copy_vec128 (tail verification + B300 256 MiB benchmark)
    for n_tail in (1, 31, 33, 1000, 1_000_003):
        a = torch.randn(n_tail, device="cuda", dtype=torch.float32)
        b = torch.zeros_like(a)
        ma = from_dlpack(a, assumed_align=16).mark_layout_dynamic()
        mb = from_dlpack(b, assumed_align=16).mark_layout_dynamic()
        fn_v = cute.compile(launch_copy_vec128, ma, mb)
        fn_v(ma, mb)
        torch.cuda.synchronize()
        assert torch.equal(a, b), f"vec128 tail mismatch at n={n_tail}"
    print("[PASS] copy_vec128_kernel    tails (1, 31, 33, 1000, 1000003) bit-exact")

    # Alignment check + head-peel copy test (offset +1 on both tensors)
    n_peel = 1_000_003
    buf_in = torch.randn(n_peel + 4, device="cuda", dtype=torch.float32)
    buf_out = torch.zeros_like(buf_in)
    # Both shifted by +1 float (4 B): peel 3 floats, vec128 body on 16 B aligned slice
    s_in, s_out = buf_in[1 : 1 + n_peel], buf_out[1 : 1 + n_peel]
    a_ptr, b_ptr = s_in.data_ptr(), s_out.data_ptr()
    assert ((a_ptr - b_ptr) & 15) == 0 and (a_ptr & 3) == 0
    head = ((16 - (a_ptr & 15)) & 15) // 4
    assert head == 3
    s_out[:head].copy_(s_in[:head])
    m_in_body = from_dlpack(s_in[head:], assumed_align=16).mark_layout_dynamic()
    m_out_body = from_dlpack(s_out[head:], assumed_align=16).mark_layout_dynamic()
    fn_peel = cute.compile(launch_copy_vec128, m_in_body, m_out_body)
    fn_peel(m_in_body, m_out_body)
    torch.cuda.synchronize()
    assert torch.equal(s_in, s_out)
    print(f"[PASS] peel_copy (+1 offset) n={n_peel} head={head} bit-exact")

    # B300 benchmark at N = 67,108,864 floats (256.0 MiB, 512.0 MiB total R+W)
    N_BENCH = 67_108_864
    src_b = torch.randn(N_BENCH, device="cuda", dtype=torch.float32)
    dst_b = torch.zeros_like(src_b)
    msrc = from_dlpack(src_b, assumed_align=16)
    mdst = from_dlpack(dst_b, assumed_align=16)
    grid_sc = 148 * 8
    fn_sc_b = cute.compile(launch_copy_scalar, msrc, mdst, cutlass.Int32(N_BENCH), cutlass.Int32(grid_sc))
    ms_sc = bench_ms(lambda: fn_sc_b(msrc, mdst, cutlass.Int32(N_BENCH), cutlass.Int32(grid_sc)))
    assert torch.equal(src_b, dst_b)
    bw_sc = (2.0 * N_BENCH * 4) / (ms_sc * 1e6)

    dst_b.zero_()
    fn_v128_b = cute.compile(launch_copy_vec128, msrc, mdst)
    ms_v128 = bench_ms(lambda: fn_v128_b(msrc, mdst))
    assert torch.equal(src_b, dst_b)
    bw_v128 = (2.0 * N_BENCH * 4) / (ms_v128 * 1e6)
    print(f"[BENCH] copy_scalar (CuTe Py): {ms_sc:.3f} ms  {bw_sc:7.1f} GB/s  ok")
    print(f"[BENCH] copy_vec128 (CuTe Py): {ms_v128:.3f} ms  {bw_v128:7.1f} GB/s  ok")

    # 4. block_reduce (correctness + B300 256 MiB benchmark)
    n_red = 4_206_649
    x_red = torch.ones(n_red, device="cuda", dtype=torch.float32) * 0.25
    grid_r = (n_red + 511) // 512
    part = torch.zeros(grid_r, device="cuda", dtype=torch.float32)
    mx_r, mp_r = from_dlpack(x_red), from_dlpack(part)
    fn_red = cute.compile(launch_block_reduce, mx_r, mp_r, cutlass.Int32(n_red))
    fn_red(mx_r, mp_r, cutlass.Int32(n_red))
    torch.cuda.synchronize()
    got = part.sum().item()
    ref = n_red * 0.25
    assert abs(got - ref) == 0.0, f"got={got} ref={ref}"
    print(f"[PASS] block_reduce          n={n_red} sum={got:.2f} ref={ref:.2f} err=0.0")

    grid_rb = (N_BENCH + 511) // 512
    part_b = torch.zeros(grid_rb, device="cuda", dtype=torch.float32)
    mp_b = from_dlpack(part_b)
    fn_smem_red_b = cute.compile(launch_smem_tree_reduce, msrc, mp_b, cutlass.Int32(N_BENCH))
    ms_smem_red = bench_ms(lambda: fn_smem_red_b(msrc, mp_b, cutlass.Int32(N_BENCH)))
    bw_smem_red = (N_BENCH * 4) / (ms_smem_red * 1e6)
    ref_b = src_b.double().sum().item()
    got_smem_b = part_b.double().sum().item()
    rel_err_smem = abs(got_smem_b - ref_b) / max(abs(ref_b), 1.0)
    print(f"[BENCH] smem_tree_reduce(CuTe): {ms_smem_red:.3f} ms  {bw_smem_red:7.1f} GB/s  rel.err={rel_err_smem:.2e}")

    part_b.zero_()
    fn_red_b = cute.compile(launch_block_reduce, msrc, mp_b, cutlass.Int32(N_BENCH))
    ms_red = bench_ms(lambda: fn_red_b(msrc, mp_b, cutlass.Int32(N_BENCH)))
    bw_red = (N_BENCH * 4) / (ms_red * 1e6)
    got_b = part_b.double().sum().item()
    rel_err = abs(got_b - ref_b) / max(abs(ref_b), 1.0)
    print(f"[BENCH] block_reduce (CuTe Py): {ms_red:.3f} ms  {bw_red:7.1f} GB/s  rel.err={rel_err:.2e}")

    # 4b. Strided reads: L2-resident sweep (strides 1, 2, 4, 8, 32) & out-of-L2 paired stride 1 vs 8
    n_str_threads = 262_144  # 8 reads/thread -> 2,097,152 useful floats (8.0 MiB)
    buf_str = torch.zeros(n_str_threads * 8 * 32, device="cuda", dtype=torch.float32)
    sink_str = torch.zeros(1, device="cuda", dtype=torch.float32)
    m_buf_str, m_sink_str = from_dlpack(buf_str), from_dlpack(sink_str)
    fn_str8 = cute.compile(
        launch_read_stride_8, m_buf_str, m_sink_str, cutlass.Int32(n_str_threads), cutlass.Int32(1)
    )
    ms_s1_ref = None
    for s_val in (1, 2, 4, 8, 32):
        ms_s = bench_ms(
            lambda sv=s_val: fn_str8(m_buf_str, m_sink_str, cutlass.Int32(n_str_threads), cutlass.Int32(sv))
        )
        if ms_s1_ref is None:
            ms_s1_ref = ms_s
        useful_b = n_str_threads * 8 * 4
        eff_bw = useful_b / (ms_s * 1e6)
        fp_mib = (n_str_threads * 8 * s_val * 4) / (1024 * 1024)
        print(
            f"[BENCH] read_stride s={s_val:2d} (CuTe): {ms_s:.4f} ms  {eff_bw:7.1f} GB/s "
            f"(footprint {fp_mib:5.1f} MiB, x{ms_s / ms_s1_ref:.2f} vs s=1)"
        )
    del buf_str, m_buf_str

    # Out-of-L2 paired stride 1 (256 MiB) vs stride 8 (2048 MiB), both reading 2^26 useful floats
    useful_pair = 1 << 26
    for s_pair in (1, 8):
        x_pair = torch.zeros(useful_pair * s_pair, device="cuda", dtype=torch.float32)
        m_x_pair = from_dlpack(x_pair)
        fn_pair = cute.compile(
            launch_read_stride_pair, m_x_pair, m_sink_str, cutlass.Int64(useful_pair), cutlass.Int64(s_pair)
        )
        for _ in range(3):
            fn_pair(m_x_pair, m_sink_str, cutlass.Int64(useful_pair), cutlass.Int64(s_pair))
        torch.cuda.synchronize()
        pair_times = []
        for _ in range(11):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn_pair(m_x_pair, m_sink_str, cutlass.Int64(useful_pair), cutlass.Int64(s_pair))
            e1.record()
            torch.cuda.synchronize()
            pair_times.append(e0.elapsed_time(e1))
        med_p = statistics.median(pair_times)
        bw_p = (useful_pair * 4.0) / (med_p * 1e6)
        print(
            f"[BENCH] stride_pair s={s_pair} (CuTe): footprint={useful_pair * s_pair * 4 / 1048576:.1f} MiB  "
            f"median={med_p:.4f} ms [{min(pair_times):.4f}, {max(pair_times):.4f}]  useful={bw_p:.1f} GB/s"
        )
        del x_pair, m_x_pair

    # 5a. Hillis-Steele warp scan (§5.2 8-lane trace + 32-lane warp check + CTA scan bench)
    hs_in = torch.zeros(32, device="cuda", dtype=torch.float32)
    hs_in[:8] = torch.tensor([2.0, 5.0, 1.0, 4.0, 3.0, 6.0, 0.0, 2.0], device="cuda")
    hs_inc = torch.zeros_like(hs_in)
    hs_exc = torch.zeros_like(hs_in)
    m_hs_in, m_hs_inc, m_hs_exc = from_dlpack(hs_in), from_dlpack(hs_inc), from_dlpack(hs_exc)
    fn_hs = cute.compile(launch_hillis_steele_warp_scan, m_hs_in, m_hs_inc, m_hs_exc, cutlass.Int32(32))
    fn_hs(m_hs_in, m_hs_inc, m_hs_exc, cutlass.Int32(32))
    torch.cuda.synchronize()
    got_hs8 = [int(x) for x in hs_inc[:8].cpu().tolist()]
    got_hs8_exc = [int(x) for x in hs_exc[:8].cpu().tolist()]
    assert got_hs8 == [2, 7, 8, 12, 15, 21, 21, 23], f"got {got_hs8}"
    assert got_hs8_exc == [0, 2, 7, 8, 12, 15, 21, 21], f"got {got_hs8_exc}"
    print(f"[PASS] hillis_steele_warp    8-lane inc={got_hs8} exc={got_hs8_exc}")

    fn_bscan_hs = cute.compile(launch_block_inclusive_scan_hs, msrc, mdst, cutlass.Int32(N_BENCH))
    dst_b.zero_()
    ms_bscan_hs = bench_ms(lambda: fn_bscan_hs(msrc, mdst, cutlass.Int32(N_BENCH)))
    ref_bscan = torch.cumsum(src_b[:2048].view(8, 256), dim=1)
    err_bscan = (dst_b[:2048].view(8, 256) - ref_bscan).abs().max().item()
    assert err_bscan < 1e-3
    print(f"[BENCH] block_scan_hs (CuTe Py): {ms_bscan_hs:.3f} ms  max|err|={err_bscan:.2e}")

    # 5. scan_blelloch
    n_blk = 64
    n_scan = n_blk * 512
    x_sc = torch.randint(0, 5, (n_scan,), device="cuda", dtype=torch.int32).float()
    out_sc = torch.zeros_like(x_sc)
    bsum = torch.zeros(n_blk, device="cuda", dtype=torch.float32)
    mx_sc, mo_sc, mb_sc = from_dlpack(x_sc), from_dlpack(out_sc), from_dlpack(bsum)
    fn_scan = cute.compile(launch_scan_blelloch, mx_sc, mo_sc, mb_sc, cutlass.Int32(n_blk))
    fn_scan(mx_sc, mo_sc, mb_sc, cutlass.Int32(n_blk))
    torch.cuda.synchronize()
    x_2d = x_sc.view(n_blk, 512)
    ref_excl = torch.cumsum(x_2d, dim=1) - x_2d
    ref_bsum = x_2d.sum(dim=1)
    err_sc = (out_sc.view(n_blk, 512) - ref_excl).abs().max().item()
    err_bs = (bsum - ref_bsum).abs().max().item()
    assert err_sc == 0.0 and err_bs == 0.0
    print(f"[PASS] scan_blelloch         blocks={n_blk} max|err|={err_sc} bsum_err={err_bs}")

    # 6. atomic_block_reduce & filter_gt
    total_buf = torch.zeros(1, device="cuda", dtype=torch.float32)
    mt_buf = from_dlpack(total_buf)
    fn_ared = cute.compile(launch_atomic_block_reduce, mx_r, mt_buf, cutlass.Int32(n_red))
    fn_ared(mx_r, mt_buf, cutlass.Int32(n_red))
    torch.cuda.synchronize()
    assert abs(total_buf.item() - ref) == 0.0
    print(f"[PASS] atomic_block_reduce   n={n_red} sum={total_buf.item():.2f} ref={ref:.2f}")

    # 6b. Naive vs CTA-reduced Int32 atomic_add at N = 2^26 (matching ch02_atomics_b300.cu)
    n_atom = 1 << 26
    cnt_atom = torch.zeros(1, device="cuda", dtype=torch.int32)
    m_cnt_atom = from_dlpack(cnt_atom)
    fn_atom_naive = cute.compile(launch_naive_atomic_int, m_cnt_atom, cutlass.Int64(n_atom))
    fn_atom_red = cute.compile(launch_reduce_atomic_int, m_cnt_atom, cutlass.Int64(n_atom))

    def time_atomic_us(fn_run, label: str) -> float:
        for _ in range(2):
            cnt_atom.zero_()
            fn_run()
        torch.cuda.synchronize()
        means_us = []
        for _ in range(11):
            total_ms = 0.0
            for _ in range(5):
                cnt_atom.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn_run()
                e1.record()
                torch.cuda.synchronize()
                total_ms += e0.elapsed_time(e1)
            means_us.append((total_ms / 5.0) * 1000.0)
        cnt_atom.zero_()
        fn_run()
        torch.cuda.synchronize()
        got_total = int(cnt_atom.item())
        assert got_total == n_atom, f"{label}: got {got_total}, expected {n_atom}"
        med_us = statistics.median(means_us)
        print(
            f"[BENCH] {label}: median {med_us:.1f} us [{min(means_us):.1f}, {max(means_us):.1f}] "
            f"total={got_total} (exact)"
        )
        return med_us

    us_naive = time_atomic_us(lambda: fn_atom_naive(m_cnt_atom, cutlass.Int64(n_atom)), "atomic_naive (CuTe Py)")
    us_red = time_atomic_us(lambda: fn_atom_red(m_cnt_atom, cutlass.Int64(n_atom)), "atomic_reduce(CuTe Py)")
    print(f"[BENCH] atomic ratio naive/reduce (CuTe Py) = {us_naive / us_red:.1f}x")

    n_flt = 1_000_003
    torch.manual_seed(0)
    x_flt = torch.randn(n_flt, device="cuda", dtype=torch.float32)
    out_flt = torch.zeros_like(x_flt)
    cnt_flt = torch.zeros(1, device="cuda", dtype=torch.int32)
    mx_f, mo_f, mc_f = from_dlpack(x_flt), from_dlpack(out_flt), from_dlpack(cnt_flt)
    thr = 0.5
    fn_flt = cute.compile(launch_filter_gt, mx_f, mo_f, mc_f, cutlass.Float32(thr), cutlass.Int32(n_flt))
    fn_flt(mx_f, mo_f, mc_f, cutlass.Float32(thr), cutlass.Int32(n_flt))
    torch.cuda.synchronize()
    got_cnt = cnt_flt.item()
    ref_vals = x_flt[x_flt > thr].sort().values
    got_vals = out_flt[:got_cnt].sort().values
    if got_cnt != ref_vals.numel() or not torch.equal(got_vals, ref_vals):
        print(f"DEBUG filter_gt: got_cnt={got_cnt} want={ref_vals.numel()} got[:8]={got_vals[:8].tolist()} ref[:8]={ref_vals[:8].tolist()}")
        raise AssertionError("filter_gt mismatch")
    print(f"[PASS] filter_gt             n={n_flt} count={got_cnt} want={ref_vals.numel()} multiset-equal=1")

    # 7. sum_bug (verify clean case n=65536 works; note n=65436 is UB/broken by design)
    n_ok = 65536
    x_ok = torch.ones(n_ok, device="cuda", dtype=torch.float32)
    p_ok = torch.zeros(n_ok // 256, device="cuda", dtype=torch.float32)
    mx_o, mp_o = from_dlpack(x_ok), from_dlpack(p_ok)
    fn_bug = cute.compile(launch_sum_bug, mx_o, mp_o, cutlass.Int32(n_ok))
    fn_bug(mx_o, mp_o, cutlass.Int32(n_ok))
    torch.cuda.synchronize()
    assert p_ok.sum().item() == n_ok
    print(f"[PASS] sum_bug (aligned)     n={n_ok} sum={p_ok.sum().item():.0f}")

    # 8. filt_pitched (W=1000 floats = 4000 B -> pitched row stride 4096 B = 1024 floats)
    W_p, H_p, pitch_bytes = 1000, 512, 4096
    pitch_elems = pitch_bytes // 4  # pitch is in bytes; divide by sizeof(float)=4 for element stride
    backing = torch.randn(H_p * pitch_elems, device="cuda", dtype=torch.float32)
    img_pitched = torch.as_strided(backing, size=(H_p, W_p), stride=(pitch_elems, 1))
    out_pitched = torch.empty((H_p, W_p), device="cuda", dtype=torch.float32)
    m_img = from_dlpack(img_pitched, assumed_align=16)
    m_out = from_dlpack(out_pitched, assumed_align=16)
    fn_pitch = cute.compile(launch_filt_pitched, m_img, m_out, cutlass.Int32(W_p), cutlass.Int32(H_p))
    fn_pitch(m_img, m_out, cutlass.Int32(W_p), cutlass.Int32(H_p))
    torch.cuda.synchronize()
    err_pitch = (out_pitched - 0.5 * img_pitched).abs().max().item()
    assert err_pitch == 0.0
    print(f"[PASS] filt_pitched          shape=({H_p},{W_p}) pitch={pitch_bytes}B ({pitch_elems} floats) max|err|={err_pitch}")
    print("ALL CH02 CUTE PYTHON CHECKS PASSED")


if __name__ == "__main__":
    main()
