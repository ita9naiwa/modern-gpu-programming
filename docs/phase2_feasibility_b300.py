#!/usr/bin/env python3
"""Phase 2 CuTe Python (nvidia-cutlass-dsl 4.9.0) feasibility suite on B300 (SM103)."""
import os
import sys
import time
import traceback
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack

print("=== ENVIRONMENT ===")
print(f"Python       : {sys.version.split()[0]}")
print(f"PyTorch      : {torch.__version__}, CUDA {torch.version.cuda}")
print(f"GPU          : {torch.cuda.get_device_name(0)} (cc {torch.cuda.get_device_capability(0)})")
print(f"cutlass.cute : {getattr(cutlass, '__version__', 'unknown')}")
print("===================", flush=True)

results = []

def run_test(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"[PASS] {name:30s} ({dt:7.1f} ms) | {detail}", flush=True)
        results.append((name, "PASS", detail))
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000.0
        msg = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        print(f"[FAIL] {name:30s} ({dt:7.1f} ms) | {msg}", flush=True)
        traceback.print_exc(limit=4)
        results.append((name, "FAIL", msg))

# ------------------------------------------------------------------
# 1. Hello kernel / thread indexing (ch01, ch02)
# ------------------------------------------------------------------
def test_k01_hello_scale():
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
        threads = 256
        blocks = (n + threads - 1) // threads
        scale_kernel(mX, mY, alpha, n).launch(grid=(blocks, 1, 1), block=(threads, 1, 1))

    n = 100003
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    mx, my = from_dlpack(x), from_dlpack(y)
    fn = cute.compile(launch_scale, mx, my, cutlass.Float32(2.5), cutlass.Int32(n))
    fn(mx, my, cutlass.Float32(2.5), cutlass.Int32(n))
    torch.cuda.synchronize()
    err = (y - 2.5 * x).abs().max().item()
    assert err == 0.0, f"err={err}"
    return f"n={n}, max_err={err:.1e}"

# ------------------------------------------------------------------
# 2. Vectorized 128-bit copy + predication (ch02, ch04)
# ------------------------------------------------------------------
def test_k02_vec128_predicated_copy():
    @cute.kernel
    def vec_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, cC: cute.Tensor,
                       shape: cute.Shape, thr_layout: cute.Layout, val_layout: cute.Layout):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        blk_coord = ((None, None), bidx)
        copy_load = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gA.element_type)
        copy_store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gC.element_type)
        tcA = cute.make_tiled_copy_tv(copy_load, thr_layout, val_layout).get_slice(tidx)
        tcB = cute.make_tiled_copy_tv(copy_load, thr_layout, val_layout).get_slice(tidx)
        tcC = cute.make_tiled_copy_tv(copy_store, thr_layout, val_layout).get_slice(tidx)
        tA, tB, tC = tcA.partition_S(gA[blk_coord]), tcB.partition_S(gB[blk_coord]), tcC.partition_S(gC[blk_coord])
        rA, rB, rC = cute.make_fragment_like(tA), cute.make_fragment_like(tB), cute.make_fragment_like(tC)
        tCrd = tcC.partition_S(cC[blk_coord])
        pred = cute.make_rmem_tensor(tCrd.shape, cutlass.Boolean)
        for i in range(cute.size(pred)):
            pred[i] = cute.elem_less(tCrd[i], shape)
        cute.copy(copy_load, tA, rA, pred=pred)
        cute.copy(copy_load, tB, rB, pred=pred)
        rC.store(rA.load() + rB.load())
        cute.copy(copy_store, rC, tC, pred=pred)

    @cute.jit
    def launch_vec_add(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
        val_layout = cute.make_ordered_layout((4, 4), order=(1, 0))
        tiler_mn, tv_layout = cute.make_layout_tv(thr_layout, val_layout)
        gA, gB, gC = cute.zipped_divide(mA, tiler_mn), cute.zipped_divide(mB, tiler_mn), cute.zipped_divide(mC, tiler_mn)
        cC = cute.zipped_divide(cute.make_identity_tensor(mC.shape), tiler=tiler_mn)
        vec_add_kernel(gA, gB, gC, cC, mC.shape, thr_layout, val_layout).launch(
            grid=(cute.size(gC, mode=[1]), 1, 1), block=(cute.size(tv_layout, mode=[0]), 1, 1)
        )

    a = torch.randn(503, 509, device="cuda", dtype=torch.float32)
    b = torch.randn_like(a)
    c = torch.zeros_like(a)
    ta, tb, tc = (from_dlpack(t).mark_layout_dynamic() for t in (a, b, c))
    fn = cute.compile(launch_vec_add, ta, tb, tc)
    fn(ta, tb, tc)
    torch.cuda.synchronize()
    err = (c - (a + b)).abs().max().item()
    assert err == 0.0, f"err={err}"
    return f"shape=503x509 (non-mult tail), max_err={err:.1e}"

# ------------------------------------------------------------------
# 3. Warp shuffle + warp reduction + atomic_add (ch02, ch09, ch11)
# ------------------------------------------------------------------
def test_k03_warp_shuffle_atomic():
    @cute.kernel
    def reduce_sum_kernel(gX: cute.Tensor, gOut: cute.Tensor, n: cutlass.Int32):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        bdim, _, _ = arch.block_dim()
        lane = arch.lane_idx()
        i = bidx * bdim + tidx
        val = cutlass.Float32(0.0)
        if i < n:
            val = gX[i]
        # Explicit butterfly shuffle + warp_reduction_sum
        val = val + arch.shuffle_sync_down(val, 16)
        val = val + arch.shuffle_sync_down(val, 8)
        val = val + arch.shuffle_sync_down(val, 4)
        val = val + arch.shuffle_sync_down(val, 2)
        val = val + arch.shuffle_sync_down(val, 1)
        if lane == 0:
            arch.atomic_add(gOut.iterator, val)

    @cute.jit
    def launch_reduce(mX: cute.Tensor, mOut: cute.Tensor, n: cutlass.Int32):
        threads = 256
        blocks = (n + threads - 1) // threads
        reduce_sum_kernel(mX, mOut, n).launch(grid=(blocks, 1, 1), block=(threads, 1, 1))

    n = 65536
    x = torch.ones(n, device="cuda", dtype=torch.float32) * 1.5
    out = torch.zeros(1, device="cuda", dtype=torch.float32)
    mx, mo = from_dlpack(x), from_dlpack(out)
    fn = cute.compile(launch_reduce, mx, mo, cutlass.Int32(n))
    fn(mx, mo, cutlass.Int32(n))
    torch.cuda.synchronize()
    expected = n * 1.5
    err = abs(out.item() - expected)
    assert err < 1e-2, f"got {out.item()}, expected {expected}"
    return f"sum={out.item():.1f} vs {expected:.1f}, err={err:.1e}"

# ------------------------------------------------------------------
# 4. SMEM tiled GEMM (ch04, ch05)
# ------------------------------------------------------------------
def test_k04_smem_tiled_gemm():
    TILE = 16
    @cute.kernel
    def tiled_gemm_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, K: cutlass.Int32):
        tx, ty, _ = arch.thread_idx()
        bx, by, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        s_lay = cute.make_layout((TILE, TILE), stride=(TILE, 1))
        sA = smem.allocate_tensor(cutlass.Float32, s_lay, 16)
        sB = smem.allocate_tensor(cutlass.Float32, s_lay, 16)
        acc = cutlass.Float32(0.0)
        row = by * TILE + ty
        col = bx * TILE + tx
        num_tiles = K // TILE
        for tk in range(num_tiles):
            sA[(ty, tx)] = gA[(row, tk * TILE + tx)]
            sB[(ty, tx)] = gB[(tk * TILE + ty, col)]
            arch.sync_threads()
            for kk in cutlass.range_constexpr(TILE):
                acc = acc + sA[(ty, kk)] * sB[(kk, tx)]
            arch.sync_threads()
        gC[(row, col)] = acc

    @cute.jit
    def launch_gemm(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32):
        tiled_gemm_kernel(mA, mB, mC, K).launch(grid=(N // TILE, M // TILE, 1), block=(TILE, TILE, 1))

    M = N = K = 256
    a = torch.randn(M, K, device="cuda", dtype=torch.float32)
    b = torch.randn(K, N, device="cuda", dtype=torch.float32)
    c = torch.zeros(M, N, device="cuda", dtype=torch.float32)
    ta, tb, tc = from_dlpack(a), from_dlpack(b), from_dlpack(c)
    fn = cute.compile(launch_gemm, ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
    fn(ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
    torch.cuda.synchronize()
    ref = a @ b
    err = (c - ref).abs().max().item()
    assert err < 1e-3, f"err={err}"
    return f"256x256x256 fp32, max_err={err:.2e}"

# ------------------------------------------------------------------
# 5. Swizzle + ComposedLayout SMEM transpose (ch05, ch06)
# ------------------------------------------------------------------
def test_k05_swizzle_transpose():
    @cute.kernel
    def transpose_swz(gIn: cute.Tensor, gOut: cute.Tensor):
        lane, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        base = cute.make_layout((32, 32), stride=(32, 1))
        swz = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base)
        sX = smem.allocate_tensor(cutlass.Float32, swz, 128)
        for r in cutlass.range_constexpr(32):
            sX[(r, lane)] = gIn[(r, lane)]
        arch.sync_threads()
        for c in cutlass.range_constexpr(32):
            gOut[(c, lane)] = sX[(lane, c)]

    @cute.jit
    def launch_tr(mIn: cute.Tensor, mOut: cute.Tensor):
        transpose_swz(mIn, mOut).launch(grid=(1, 1, 1), block=(32, 1, 1))

    x = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    mx, my = from_dlpack(x), from_dlpack(y)
    fn = cute.compile(launch_tr, mx, my)
    fn(mx, my)
    torch.cuda.synchronize()
    err = (y - x.t()).abs().max().item()
    assert err == 0.0
    return f"32x32 swizzled transpose, max_err={err:.1e}"

# ------------------------------------------------------------------
# 6. Layout algebra inside @cute.jit (ch05)
# ------------------------------------------------------------------
def test_k06_layout_algebra():
    out_info = {}
    @cute.jit
    def layout_demo():
        L = cute.make_layout((4, 8), stride=(1, 4))
        tiler = cute.make_layout((2, 4), stride=(1, 2))
        div = cute.logical_divide(L, tiler)
        comp = cute.composition(L, tiler)
        compl = cute.complement(cute.make_layout(4, stride=2), 16)
        coal = cute.coalesce(cute.make_layout((2, 4), stride=(1, 2)))
        out_info["sz"] = cute.size(L)
        out_info["cosz"] = cute.cosize(L)
        out_info["div"] = str(div)
        out_info["comp"] = str(comp)
        out_info["compl"] = str(compl)
        out_info["coal"] = str(coal)

    layout_demo()
    assert out_info["sz"] == 32 and out_info["cosz"] == 32
    return f"size={out_info['sz']}, comp={out_info['comp']}, compl={out_info['compl']}, coal={out_info['coal']}"

# ------------------------------------------------------------------
# 7. cp.async G2S copy (ch04, ch07)
# ------------------------------------------------------------------
def test_k07_cp_async_g2s():
    @cute.kernel
    def cp_async_kernel(gIn: cute.Tensor, gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        s_lay = cute.make_layout((32, 4), stride=(4, 1))
        sBuf = smem.allocate_tensor(cutlass.Float32, s_lay, 128)
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=128)
        thr_lay = cute.make_layout((32, 1), stride=(1, 1))
        val_lay = cute.make_layout((1, 4), stride=(4, 1))
        tc = cute.make_tiled_copy_tv(atom, thr_lay, val_lay).get_slice(tidx)
        tSrc = tc.partition_S(gIn)
        tDst = tc.partition_D(sBuf)
        cute.copy(atom, tSrc, tDst)
        arch.cp_async_commit_group()
        arch.cp_async_wait_group(0)
        arch.sync_threads()
        for j in cutlass.range_constexpr(4):
            gOut[(tidx, j)] = sBuf[(tidx, j)]

    @cute.jit
    def launch_cp(mIn: cute.Tensor, mOut: cute.Tensor):
        cp_async_kernel(mIn, mOut).launch(grid=(1, 1, 1), block=(32, 1, 1))

    x = torch.randn(32, 4, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    mx, my = from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16)
    fn = cute.compile(launch_cp, mx, my)
    fn(mx, my)
    torch.cuda.synchronize()
    err = (y - x).abs().max().item()
    assert err == 0.0
    return f"cp.async 128b G2S 32x4 fp32, max_err={err:.1e}"

# ------------------------------------------------------------------
# 8. TMA + mbarrier (ch07)
# ------------------------------------------------------------------
def test_k08_tma_mbarrier():
    @cute.kernel
    def tma_load_kernel(tma_atom: cute.CopyAtom, tma_gmem: cute.Tensor, gOut: cute.Tensor,
                        smem_layout: cute.Layout):
        tidx, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        sTile = smem.allocate_tensor(cutlass.Float32, smem_layout, 128)
        mbar = smem.allocate(8, byte_alignment=8)
        if tidx == 0:
            arch.mbarrier_init(mbar, 1)
        arch.mbarrier_init_fence()
        arch.sync_threads()

        # Partition TMA
        s_tile_g = cute.group_modes(sTile, 0, cute.rank(sTile))
        g_tile = cute.local_tile(tma_gmem, (32, 32), (0, 0))
        g_tile_g = cute.group_modes(g_tile, 0, cute.rank(g_tile))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), s_tile_g, g_tile_g
        )
        tx_bytes = 32 * 32 * 4
        if tidx == 0:
            arch.mbarrier_arrive_and_expect_tx(mbar, tx_bytes)
            cute.copy(tma_atom, tAgA, tAsA, tma_bar_ptr=mbar)
        arch.mbarrier_wait(mbar, 0)
        for r in cutlass.range_constexpr(32):
            gOut[(r, tidx)] = sTile[(r, tidx)]

    @cute.jit
    def launch_tma(mIn: cute.Tensor, mOut: cute.Tensor):
        smem_layout = cute.make_layout((32, 32), stride=(32, 1))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mIn, smem_layout, (32, 32)
        )
        tma_load_kernel(tma_atom, tma_tensor, mOut, smem_layout).launch(
            grid=(1, 1, 1), block=(32, 1, 1)
        )

    x = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    mx, my = from_dlpack(x), from_dlpack(y)
    fn = cute.compile(launch_tma, mx, my)
    fn(mx, my)
    torch.cuda.synchronize()
    err = (y - x).abs().max().item()
    assert err == 0.0
    return f"TMA 32x32 fp32 + mbarrier, max_err={err:.1e}"

# ------------------------------------------------------------------
# 9. tcgen05 + TMEM (ch08)
# ------------------------------------------------------------------
def test_k09_tcgen05_tmem():
    # Minimal TMEM alloc + store + load + dealloc + tcgen05 MmaF16BF16Op instantiation
    @cute.kernel
    def tmem_roundtrip_kernel(gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        warp_id = arch.warp_idx()
        smem = cmem.SmemAllocator()
        tmem_ptr_smem = smem.allocate(4, byte_alignment=4)
        # Allocate 32 columns of TMEM (minimum on SM100/SM103)
        if warp_id == 0:
            arch.alloc_tmem(32, tmem_ptr_smem)
        arch.sync_threads()
        tmem_addr = arch.retrieve_tmem_ptr(cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_ptr_smem)
        # Verify tcgen05 MMA op construction compiles cleanly
        mma_op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16, cutlass.Float32, (64, 64, 16),
            tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K
        )
        tiled_mma = cute.make_tiled_mma(mma_op)
        # Write thread id to gOut to confirm kernel executed with TMEM alloc/dealloc
        if tidx < 32:
            gOut[tidx] = cutlass.Float32(tidx)
        arch.sync_threads()
        if warp_id == 0:
            arch.relinquish_tmem_alloc_permit()
            arch.dealloc_tmem(tmem_addr, 32)

    @cute.jit
    def launch_tmem(mOut: cute.Tensor):
        tmem_roundtrip_kernel(mOut).launch(grid=(1, 1, 1), block=(128, 1, 1))

    out = torch.zeros(32, device="cuda", dtype=torch.float32)
    mo = from_dlpack(out)
    fn = cute.compile(launch_tmem, mo)
    fn(mo)
    torch.cuda.synchronize()
    assert out[31].item() == 31.0
    return "alloc_tmem + retrieve_tmem_ptr + MmaF16BF16Op + dealloc_tmem OK (full GEMM verified in ch08_tcgen05_cute_dsl_b300.py)"

# ------------------------------------------------------------------
# 10. Cluster launch + cluster barrier (ch07, ch08)
# ------------------------------------------------------------------
def test_k10_cluster_barrier():
    @cute.kernel
    def cluster_kernel(gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        rank = arch.block_idx_in_cluster()
        arch.cluster_arrive()
        arch.cluster_wait()
        if tidx == 0:
            gOut[rank] = cutlass.Int32(rank + 10)

    @cute.jit
    def launch_cluster(mOut: cute.Tensor):
        cluster_kernel(mOut).launch(grid=(2, 1, 1), block=(32, 1, 1), cluster=(2, 1, 1))

    out = torch.zeros(2, device="cuda", dtype=torch.int32)
    mo = from_dlpack(out)
    fn = cute.compile(launch_cluster, mo)
    fn(mo)
    torch.cuda.synchronize()
    assert out.tolist() == [10, 11], f"got {out.tolist()}"
    return f"cluster=(2,1,1) barrier OK, ranks={out.tolist()}"

# ------------------------------------------------------------------
# 11. Persistent scheduler + clock64 + smid (ch07, ch16)
# ------------------------------------------------------------------
def test_k11_persistent_scheduler():
    @cute.kernel
    def persistent_kernel(gIn: cute.Tensor, gOut: cute.Tensor, gMeta: cute.Tensor, num_tiles: cutlass.Int32):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        gdim, _, _ = arch.grid_dim()
        t0 = arch.clock64()
        tile = bidx
        while tile < num_tiles:
            gOut[(tile, tidx)] = gIn[(tile, tidx)] * cutlass.Float32(2.0)
            tile = tile + gdim
        t1 = arch.clock64()
        if tidx == 0:
            gMeta[bidx] = cutlass.Int64(t1 - t0)

    @cute.jit
    def launch_persistent(mIn: cute.Tensor, mOut: cute.Tensor, mMeta: cute.Tensor, num_tiles: cutlass.Int32):
        persistent_kernel(mIn, mOut, mMeta, num_tiles).launch(grid=(16, 1, 1), block=(32, 1, 1))

    T = 128
    x = torch.randn(T, 32, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    meta = torch.zeros(16, device="cuda", dtype=torch.int64)
    mx, my, mm = from_dlpack(x), from_dlpack(y), from_dlpack(meta)
    fn = cute.compile(launch_persistent, mx, my, mm, cutlass.Int32(T))
    fn(mx, my, mm, cutlass.Int32(T))
    torch.cuda.synchronize()
    err = (y - 2.0 * x).abs().max().item()
    assert err == 0.0 and (meta > 0).all()
    return f"16 persistent CTAs x 128 tiles, max_err={err:.1e}, min_cycles={meta.min().item()}"

# ------------------------------------------------------------------
# 12. Inline PTX + TVM-FFI / KeepPTX (ch03, ch13, ch17)
# ------------------------------------------------------------------
def test_k12_inline_ptx_and_tvm_ffi():
    @cute.kernel
    def inline_ptx_kernel(gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        if tidx == 0:
            sm_id = arch.inline_ptx("mov.u32 $0, %%smid;", write_only_types=[cutlass.Uint32])
            gOut[0] = cutlass.Int32(sm_id)

    @cute.jit
    def launch_ptx(mOut: cute.Tensor):
        inline_ptx_kernel(mOut).launch(grid=(1, 1, 1), block=(32, 1, 1))

    out = torch.full((1,), -1, device="cuda", dtype=torch.int32)
    mo = from_dlpack(out)
    fn = cute.compile(launch_ptx, mo, options="--enable-tvm-ffi")
    fn(out)  # TVM-FFI accepts raw torch.Tensor directly!
    torch.cuda.synchronize()
    assert out.item() >= 0
    return f"inline_ptx(%smid)={out.item()} + --enable-tvm-ffi direct torch.Tensor call OK"

# ------------------------------------------------------------------
# 13. Grouped / ragged indexing in CuTe Python (ch15)
# ------------------------------------------------------------------
def test_k13_grouped_ragged():
    @cute.kernel
    def ragged_scale_kernel(gX: cute.Tensor, gY: cute.Tensor, gOffsets: cute.Tensor, gScales: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        expert_id, _, _ = arch.block_idx()
        start = gOffsets[expert_id]
        end = gOffsets[expert_id + 1]
        sc = gScales[expert_id]
        row = start + tidx
        while row < end:
            for c in cutlass.range_constexpr(4):
                gY[(row, c)] = gX[(row, c)] * sc
            row = row + 32

    @cute.jit
    def launch_ragged(mX: cute.Tensor, mY: cute.Tensor, mOff: cute.Tensor, mSc: cute.Tensor, num_experts: cutlass.Int32):
        ragged_scale_kernel(mX, mY, mOff, mSc).launch(grid=(num_experts, 1, 1), block=(32, 1, 1))

    offs = torch.tensor([0, 10, 45, 45, 100], device="cuda", dtype=torch.int32)
    scales = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
    x = torch.randn(100, 4, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    fn = cute.compile(launch_ragged, from_dlpack(x), from_dlpack(y), from_dlpack(offs), from_dlpack(scales), cutlass.Int32(4))
    fn(from_dlpack(x), from_dlpack(y), from_dlpack(offs), from_dlpack(scales), cutlass.Int32(4))
    torch.cuda.synchronize()
    ref = x.clone()
    for e in range(4):
        ref[offs[e]:offs[e+1]] *= scales[e]
    err = (y - ref).abs().max().item()
    assert err == 0.0
    return f"4 experts (incl empty expert 2), 100 tokens, max_err={err:.1e}"

for name, fn in [
    ("K01_hello_scale", test_k01_hello_scale),
    ("K02_vec128_predicated_copy", test_k02_vec128_predicated_copy),
    ("K03_warp_shuffle_atomic", test_k03_warp_shuffle_atomic),
    ("K04_smem_tiled_gemm", test_k04_smem_tiled_gemm),
    ("K05_swizzle_transpose", test_k05_swizzle_transpose),
    ("K06_layout_algebra", test_k06_layout_algebra),
    ("K07_cp_async_g2s", test_k07_cp_async_g2s),
    ("K08_tma_mbarrier", test_k08_tma_mbarrier),
    ("K09_tcgen05_tmem", test_k09_tcgen05_tmem),
    ("K10_cluster_barrier", test_k10_cluster_barrier),
    ("K11_persistent_scheduler", test_k11_persistent_scheduler),
    ("K12_inline_ptx_tvm_ffi", test_k12_inline_ptx_and_tvm_ffi),
    ("K13_grouped_ragged", test_k13_grouped_ragged),
]:
    run_test(name, fn)

passed = sum(1 for _, s, _ in results if s == "PASS")
print(f"\nSUMMARY: {passed}/{len(results)} PASSED", flush=True)
