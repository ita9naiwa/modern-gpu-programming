#!/usr/bin/env python3
"""Chapter 8 (New Ch 08, Asynchronous Pipelines in CuTe Python): B300 verification & benchmark suite.

Runs and verifies all CuTe Python listings for New Ch 08 (old ch07) on NVIDIA B300 (sm_103a):
  1. cp.async 2-stage double buffer (§2)
  2. TMA 3D box load + PipelineTmaAsync + elect_one (§4)
  3. TMA 2D single-stage CuTe Python pattern (§4)
  4. 2-CTA cluster barrier + remote mbarrier_arrive (peer_cta_rank_in_cluster=1) (§3.3 / §9)
  5. PipelineState Producer/Consumer advance() parity trace for S=4, k=0..9 (§5)
  6. Warp-specialized Producer/Consumer PipelineTmaAsync mainloop (§5 / §7)
  7. Persistent 148-CTA TMA G2S (SWIZZLE_128B) + PipelineTmaAsync STAGES sweep (8192x8192 BF16) (§6.3 & §13)
  8. Persistent 148-CTA TMA G2S + TMA S2G (CopyBulkTensorTileS2GOp) SWIZZLE_128B STAGES sweep (§4 / §13)

Environment: ~/.local/envs/carbon-b300 (nvidia-cutlass-dsl 4.9.0, PyTorch 2.13.0+cu130)
"""
import time
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.memory as cmem
import cutlass.pipeline as pipeline
from cutlass.cute.runtime import from_dlpack


# ---------------------------------------------------------------------------
# 1. Ampere cp.async 2-stage double buffer (§2)
# ---------------------------------------------------------------------------
def test_01_cp_async_double_buffer():
    TILE = 256
    NTILES = 8

    @cute.kernel
    def stream_tiles_kernel(gIn: cute.Tensor, gOut: cute.Tensor, ntiles: cutlass.Int32):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        # 2 stages x TILE x 4 floats (16 B per thread, 128 B aligned)
        sBuf = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((2, TILE, 4), stride=(TILE * 4, 4, 1)), 128
        )
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=128)
        thr_lay = cute.make_layout((TILE, 1), stride=(1, 1))
        val_lay = cute.make_layout((1, 4), stride=(4, 1))
        tc = cute.make_tiled_copy_tv(atom, thr_lay, val_lay).get_slice(tidx)

        # Prologue: issue tile 0 into stage 0 and commit group #1
        if ntiles > 0:
            cute.copy(atom, tc.partition_S(gIn[(0, None, None)]), tc.partition_D(sBuf[(0, None, None)]))
        arch.cp_async_commit_group()

        acc = cutlass.Float32(0.0)
        k = cutlass.Int32(0)
        while k < ntiles:
            nxt = k + 1
            if nxt < ntiles:
                cute.copy(
                    atom,
                    tc.partition_S(gIn[(nxt, None, None)]),
                    tc.partition_D(sBuf[(nxt & 1, None, None)]),
                )
            arch.cp_async_commit_group()   # commit even when nxt == ntiles (keeps group count)
            arch.cp_async_wait_group(1)    # at most 1 group in flight -> tile k has arrived
            arch.sync_threads()            # cross-thread visibility before reading peer data
            peer = (tidx * 7) % TILE
            stage = k & 1
            for j in cutlass.range_constexpr(4):
                acc = acc + sBuf[(stage, peer, j)]
            arch.sync_threads()            # all threads finish reading before stage is reused
            k = k + 1
        gOut[bidx * TILE + tidx] = acc

    @cute.jit
    def launch_stream(mIn: cute.Tensor, mOut: cute.Tensor, ntiles: cutlass.Int32):
        stream_tiles_kernel(mIn, mOut, ntiles).launch(grid=(1, 1, 1), block=(TILE, 1, 1))

    x = torch.randn(NTILES, TILE, 4, device="cuda", dtype=torch.float32)
    y = torch.zeros(TILE, device="cuda", dtype=torch.float32)
    mx = from_dlpack(x, assumed_align=16)
    my = from_dlpack(y, assumed_align=16)
    fn = cute.compile(launch_stream, mx, my, cutlass.Int32(NTILES))
    fn(mx, my, cutlass.Int32(NTILES))
    torch.cuda.synchronize()

    # Reference: thread t reads peer = (t * 7) % TILE across all NTILES
    peers = (torch.arange(TILE, device="cuda") * 7) % TILE
    ref = x[:, peers, :].sum(dim=(0, 2))
    err = (y - ref).abs().max().item()
    assert err < 1e-4, f"err={err}"
    return f"PASS: cp.async 2-stage double buffer, max_err={err:.2e} (of {TILE} threads)"


# ---------------------------------------------------------------------------
# 2. TMA 3D box load + PipelineTmaAsync + elect_one (§4, Construct C16)
# ---------------------------------------------------------------------------
def test_02_tma_load_3d():
    B, M, K = 8, 256, 256
    BOX_M, BOX_K = 128, 64
    b0, m_tile, k_tile = 3, 1, 2

    @cute.kernel
    def load_one_box_3d(
        tma_atom: cute.CopyAtom,
        tma_gmem: cute.Tensor,
        gOut: cute.Tensor,
        m_idx: cutlass.Int32,
        k_idx: cutlass.Int32,
        b_idx: cutlass.Int32,
    ):
        tidx, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        # 1-stage SMEM box: (1, 128, 64, 1) -> 16,384 B, 1024 B aligned
        sTile = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((1, BOX_M, BOX_K, 1), stride=(BOX_M * BOX_K, BOX_K, 1, BOX_M * BOX_K)),
            1024,
        )
        tx_bytes = BOX_M * BOX_K * 2  # 16,384 B
        tma_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),  # 4 consumer warps (1 signaling lane/warp)
            tx_count=tx_bytes,
        )
        prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        g_tiled = cute.zipped_divide(tma_gmem, (1, BOX_M, BOX_K))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1),
            cute.group_modes(sTile, 0, 3),
            g_tiled,
        )
        # Producer warp (all 32 lanes enter; producer_acquire & cute.copy elect 1 lane internally via elect.sync)
        if arch.warp_idx() == 0:
            tma_pipe.producer_acquire(prod_state)
            cute.copy(
                tma_atom,
                tAgA[(None, (b_idx, m_idx, k_idx))],
                tAsA[(None, 0)],
                tma_bar_ptr=tma_pipe.producer_get_barrier(prod_state),
            )
        # All 128 threads wait until full[0] phase 0 completes (all 16,384 B visible)
        tma_pipe.consumer_wait(cons_state)
        c = cutlass.Int32(0)
        while c < BOX_K:
            gOut[(tidx, c)] = sTile[(0, tidx, c, 0)]
            c = c + 1
        tma_pipe.consumer_release(cons_state)

    @cute.jit
    def launch_3d(mIn: cute.Tensor, mOut: cute.Tensor, m_idx: cutlass.Int32, k_idx: cutlass.Int32, b_idx: cutlass.Int32):
        smem_box_layout = cute.make_layout((1, BOX_M, BOX_K), stride=(BOX_M * BOX_K, BOX_K, 1))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mIn, smem_box_layout, (1, BOX_M, BOX_K)
        )
        load_one_box_3d(tma_atom, tma_tensor, mOut, m_idx, k_idx, b_idx).launch(
            grid=(1, 1, 1), block=(128, 1, 1)
        )

    x = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
    y = torch.zeros(BOX_M, BOX_K, device="cuda", dtype=torch.bfloat16)
    mx, my = from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16)
    fn = cute.compile(launch_3d, mx, my, cutlass.Int32(m_tile), cutlass.Int32(k_tile), cutlass.Int32(b0))
    fn(mx, my, cutlass.Int32(m_tile), cutlass.Int32(k_tile), cutlass.Int32(b0))
    torch.cuda.synchronize()

    ref = x[b0, m_tile * BOX_M:(m_tile + 1) * BOX_M, k_tile * BOX_K:(k_tile + 1) * BOX_K]
    mismatches = (y.view(torch.uint16) != ref.view(torch.uint16)).sum().item()
    assert mismatches == 0, f"mismatches={mismatches}"
    return f"PASS: TMA 3D box load + PipelineTmaAsync, mismatches={mismatches} (of {BOX_M * BOX_K})"


# ---------------------------------------------------------------------------
# 3. Clean 2D CuTe Python TMA single-stage pattern (§4, Construct C16)
# ---------------------------------------------------------------------------
def test_03_tma_cute_2d():
    CTA_M, CTA_N = 64, 64

    @cute.kernel
    def tma_2d_kernel(tma_atom: cute.CopyAtom, tma_gmem: cute.Tensor, gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        sA = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((CTA_M, CTA_N, 1), stride=(CTA_N, 1, CTA_M * CTA_N)),
            1024,
        )
        tma_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),  # 2 warps (64 threads)
            tx_count=CTA_M * CTA_N * 2,
        )
        prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        g_tiled = cute.zipped_divide(tma_gmem, (CTA_M, CTA_N))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            g_tiled,
        )
        if arch.warp_idx() == 0:
            tma_pipe.producer_acquire(prod_state)
            cute.copy(tma_atom, tAgA[(None, 0)], tAsA[(None, 0)],
                      tma_bar_ptr=tma_pipe.producer_get_barrier(prod_state))
        tma_pipe.consumer_wait(cons_state)
        c = cutlass.Int32(0)
        while c < CTA_N:
            gOut[(tidx, c)] = sA[(tidx, c, 0)]
            c = c + 1
        tma_pipe.consumer_release(cons_state)

    @cute.jit
    def launch_2d(mA: cute.Tensor, mOut: cute.Tensor):
        smem_layout = cute.make_layout((CTA_M, CTA_N), stride=(CTA_N, 1))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mA, smem_layout, (CTA_M, CTA_N)
        )
        tma_2d_kernel(tma_atom, tma_tensor, mOut).launch(grid=(1, 1, 1), block=(64, 1, 1))

    a = torch.randn(CTA_M, CTA_N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros_like(a)
    ma, mo = from_dlpack(a, assumed_align=16), from_dlpack(out, assumed_align=16)
    fn = cute.compile(launch_2d, ma, mo)
    fn(ma, mo)
    torch.cuda.synchronize()
    mismatches = (out.view(torch.uint16) != a.view(torch.uint16)).sum().item()
    assert mismatches == 0
    return f"PASS: TMA 2D CuTe Python single-stage, mismatches={mismatches} (of {CTA_M * CTA_N})"


# ---------------------------------------------------------------------------
# 4. 2-CTA Cluster Barrier + remote mbarrier_arrive (§3.3 / §9, Construct C18)
# ---------------------------------------------------------------------------
def test_04_cluster_barrier():
    @cute.kernel
    def cluster_barrier_kernel(gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        rank = arch.block_idx_in_cluster()
        arch.cluster_arrive()
        arch.cluster_wait()
        if tidx == 0:
            gOut[rank] = cutlass.Int32(rank + 100)

    @cute.jit
    def launch_cluster(mOut: cute.Tensor):
        cluster_barrier_kernel(mOut).launch(grid=(2, 1, 1), block=(32, 1, 1), cluster=(2, 1, 1))

    out = torch.zeros(2, device="cuda", dtype=torch.int32)
    mo = from_dlpack(out)
    fn = cute.compile(launch_cluster, mo)
    fn(mo)
    torch.cuda.synchronize()
    assert out.tolist() == [100, 101], f"got {out.tolist()}"
    return f"PASS: 2-CTA cluster=(2,1,1) arrive/wait, ranks={out.tolist()}"


def test_04b_cluster_remote_arrive():
    @cute.struct
    class BarStorage:
        mbar: cute.struct.MemRange[cutlass.Int64, 1]

    @cute.kernel
    def cluster_remote_arrive_kernel(gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        rank = arch.block_idx_in_cluster()
        smem = cmem.SmemAllocator()
        storage = smem.allocate(BarStorage)
        mbar = storage.mbar.data_ptr()

        # CTA 1 initializes its local mbarrier for 2 arrivals (1 local + 1 remote from CTA 0)
        if rank == 1 and tidx == 0:
            arch.mbarrier_init(mbar, 2)
            arch.mbarrier_init_fence()
        arch.cluster_arrive()
        arch.cluster_wait()

        # CTA 0 arrives remotely on CTA 1's mbarrier (mapa.shared::cluster + mbarrier.arrive.shared::cluster)
        if rank == 0 and tidx == 0:
            arch.mbarrier_arrive(mbar, peer_cta_rank_in_cluster=1)
        if rank == 1 and tidx == 0:
            arch.mbarrier_arrive(mbar)          # 2nd of 2 arrivals -> phase 0 completes
            arch.mbarrier_wait(mbar, 0)
            # Re-init for 1 arrival with expect_tx(0 B) to exercise the zero-byte transaction path
            arch.mbarrier_init(mbar, 1)
            arch.mbarrier_init_fence()
            arch.mbarrier_arrive_and_expect_tx(mbar, 0)
            arch.mbarrier_wait(mbar, 0)
            gOut[0] = cutlass.Int32(1)
        arch.cluster_arrive()
        arch.cluster_wait()

    @cute.jit
    def launch_remote(mOut: cute.Tensor):
        cluster_remote_arrive_kernel(mOut).launch(grid=(2, 1, 1), block=(32, 1, 1), cluster=(2, 1, 1))

    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    mo = from_dlpack(out)
    fn = cute.compile(launch_remote, mo)
    fn(mo)
    torch.cuda.synchronize()
    assert out.item() == 1, f"got {out.item()}"
    return f"PASS: 2-CTA remote mbarrier_arrive(peer=1) + local arrive + expect_tx(0 B), flag={out.item()}"


# ---------------------------------------------------------------------------
# 5. PipelineState Producer/Consumer advance() parity trace (§5, Construct C17)
# ---------------------------------------------------------------------------
def test_05_pipeline_state():
    STAGES = 4
    STEPS = 10

    @cute.kernel
    def trace_state_kernel(gIdx: cute.Tensor, gProdP: cute.Tensor, gConsP: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        if tidx == 0:
            prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
            cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
            for k in cutlass.range_constexpr(STEPS):
                gIdx[k] = prod.index
                gProdP[k] = prod.phase
                gConsP[k] = cons.phase
                prod.advance()
                cons.advance()

    @cute.jit
    def launch_trace(mIdx: cute.Tensor, mProdP: cute.Tensor, mConsP: cute.Tensor):
        trace_state_kernel(mIdx, mProdP, mConsP).launch(grid=(1, 1, 1), block=(32, 1, 1))

    idx = torch.zeros(STEPS, device="cuda", dtype=torch.int32)
    pp = torch.zeros(STEPS, device="cuda", dtype=torch.int32)
    cp = torch.zeros(STEPS, device="cuda", dtype=torch.int32)
    mi, mpp, mcp = from_dlpack(idx), from_dlpack(pp), from_dlpack(cp)
    fn = cute.compile(launch_trace, mi, mpp, mcp)
    fn(mi, mpp, mcp)
    torch.cuda.synchronize()

    assert idx.tolist() == [k % STAGES for k in range(STEPS)]
    assert cp.tolist() == [(k // STAGES) % 2 for k in range(STEPS)]
    assert pp.tolist() == [((k // STAGES) % 2) ^ 1 for k in range(STEPS)]
    return f"PASS: PipelineState S=4 k=0..9 idx={idx.tolist()} cons_p={cp.tolist()} prod_p={pp.tolist()}"


# ---------------------------------------------------------------------------
# 6. Warp-specialized Producer/Consumer PipelineTmaAsync mainloop (§5 / §7, Construct C17)
# ---------------------------------------------------------------------------
def test_06_ws_mainloop():
    STAGES = 3
    TILE_M, TILE_K = 64, 64
    KTILES = 8

    @cute.kernel
    def ws_mainloop_kernel(
        tma_atom: cute.CopyAtom,
        tma_gmem: cute.Tensor,
        gOut: cute.Tensor,
        k_tiles: cutlass.Int32,
    ):
        tidx, _, _ = arch.thread_idx()
        widx = arch.warp_idx()
        smem = cmem.SmemAllocator()
        sA = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((TILE_M, TILE_K, STAGES), stride=(TILE_K, 1, TILE_M * TILE_K)),
            1024,
        )
        tma_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),  # 2 consumer warps (warps 1..2)
            tx_count=TILE_M * TILE_K * 2,
        )
        g_tiled = cute.zipped_divide(tma_gmem, (TILE_M, TILE_K))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            g_tiled,
        )

        if widx == 0:
            # Producer warp: all 32 lanes enter; producer_acquire & cute.copy elect 1 lane via elect.sync
            prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
            k = cutlass.Int32(0)
            while k < k_tiles:
                tma_pipe.producer_acquire(prod_state)
                cute.copy(
                    tma_atom,
                    tAgA[(None, (0, k))],
                    tAsA[(None, prod_state.index)],
                    tma_bar_ptr=tma_pipe.producer_get_barrier(prod_state),
                )
                prod_state.advance()
                k = k + 1
            tma_pipe.producer_tail(prod_state)
        else:
            # Consumer warps (warps 1..2 = 64 threads): wait -> accumulate -> release
            cons_lane = tidx - 32
            cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
            acc = cutlass.Float32(0.0)
            k = cutlass.Int32(0)
            while k < k_tiles:
                tma_pipe.consumer_wait(cons_state)
                stage = cons_state.index
                c = cutlass.Int32(0)
                while c < TILE_K:
                    acc = acc + cutlass.Float32(sA[(cons_lane, c, stage)])
                    c = c + 1
                tma_pipe.consumer_release(cons_state)
                cons_state.advance()
                k = k + 1
            gOut[cons_lane] = acc

    @cute.jit
    def launch_ws(mA: cute.Tensor, mOut: cute.Tensor, k_tiles: cutlass.Int32):
        smem_layout = cute.make_layout((TILE_M, TILE_K), stride=(TILE_K, 1))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mA, smem_layout, (TILE_M, TILE_K)
        )
        # 96 threads = 1 producer warp (32) + 2 consumer warps (64)
        ws_mainloop_kernel(tma_atom, tma_tensor, mOut, k_tiles).launch(
            grid=(1, 1, 1), block=(96, 1, 1)
        )

    a = torch.randn(TILE_M, TILE_K * KTILES, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(TILE_M, device="cuda", dtype=torch.float32)
    ma, mo = from_dlpack(a, assumed_align=16), from_dlpack(out, assumed_align=16)
    fn = cute.compile(launch_ws, ma, mo, cutlass.Int32(KTILES))
    fn(ma, mo, cutlass.Int32(KTILES))
    torch.cuda.synchronize()
    ref = a.float().sum(dim=1)
    err = (out - ref).abs().max().item()
    assert err < 1e-2, f"err={err}"
    return f"PASS: Warp-specialized PipelineTmaAsync (S={STAGES}, K={KTILES}), max_err={err:.2e}"


# ---------------------------------------------------------------------------
# 7. Persistent 148-CTA TMA G2S (SWIZZLE_128B) + 128b thread stores STAGES sweep
# ---------------------------------------------------------------------------
def bench_07_persistent_stages_sweep():
    N = 8192
    TILE = 64
    TILES_PER_DIM = N // TILE  # 128
    NUM_TILES = TILES_PER_DIM * TILES_PER_DIM  # 16384
    NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count  # 148 on B300
    BYTES_RW = 2 * N * N * 2  # 268,435,456 B (read + write)

    src = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    msrc = from_dlpack(src, assumed_align=16)
    mdst = from_dlpack(dst, assumed_align=16)
    results = []

    for STAGES in (1, 2, 4, 8):
        @cute.kernel
        def persistent_tma_copy(
            tma_atom: cute.CopyAtom,
            tma_gmem: cute.Tensor,
            gDst: cute.Tensor,
            smem_staged_layout: cute.ComposedLayout,
            num_tiles: cutlass.Int32,
        ):
            tidx, _, _ = arch.thread_idx()
            widx = arch.warp_idx()
            bidx, _, _ = arch.block_idx()
            gdim, _, _ = arch.grid_dim()

            smem = cmem.SmemAllocator()
            sTile = smem.allocate_tensor(
                cutlass.BFloat16,
                smem_staged_layout.outer,
                1024,
                swizzle=smem_staged_layout.inner,
            )
            tma_pipe = pipeline.PipelineTmaAsync.create(
                num_stages=STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),  # 4 consumer warps (warps 1..4)
                tx_count=TILE * TILE * 2,
            )
            g_tiled = cute.zipped_divide(tma_gmem, (TILE, TILE))
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom, 0, cute.make_layout(1),
                cute.group_modes(sTile, 0, 2),
                g_tiled,
            )

            # PipelineState initialized ONCE per persistent CTA and carried across tiles
            if widx == 0:
                prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
                tile = bidx
                while tile < num_tiles:
                    tm = tile >> 7
                    tn = tile & 127
                    tma_pipe.producer_acquire(prod_state)
                    cute.copy(
                        tma_atom,
                        tAgA[(None, (tm, tn))],
                        tAsA[(None, prod_state.index)],
                        tma_bar_ptr=tma_pipe.producer_get_barrier(prod_state),
                    )
                    prod_state.advance()
                    tile = tile + gdim
                tma_pipe.producer_tail(prod_state)
            else:
                # 4 consumer warps (128 threads): vectorized 128-bit (8 BF16) SMEM->GMEM stores
                ctid = tidx - 32
                copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
                thr_lay = cute.make_layout((16, 8), stride=(8, 1))
                val_lay = cute.make_layout((4, 8), stride=(8, 1))
                tc = cute.make_tiled_copy_tv(copy_atom, thr_lay, val_lay).get_slice(ctid)
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
                tile = bidx
                while tile < num_tiles:
                    tm = tile >> 7
                    tn = tile & 127
                    tma_pipe.consumer_wait(cons_state)
                    stage = cons_state.index
                    tSrc = tc.partition_S(sTile[(None, None, stage)])
                    tDst = tc.partition_D(cute.local_tile(gDst, (TILE, TILE), (tm, tn)))
                    cute.copy(copy_atom, tSrc, tDst)
                    tma_pipe.consumer_release(cons_state)
                    cons_state.advance()
                    tile = tile + gdim

        @cute.jit
        def launch_persistent(mSrc: cute.Tensor, mDst: cute.Tensor, num_tiles: cutlass.Int32):
            sw128_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
            smem_staged = cute.tile_to_shape(sw128_atom, (TILE, TILE, STAGES), order=(0, 1, 2))
            smem_tile = cute.select(smem_staged, mode=[0, 1])
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mSrc, smem_tile, (TILE, TILE)
            )
            # 160 threads = 1 producer warp (32) + 4 consumer warps (128)
            persistent_tma_copy(tma_atom, tma_tensor, mDst, smem_staged, num_tiles).launch(
                grid=(NUM_SMS, 1, 1), block=(160, 1, 1)
            )

        fn = cute.compile(launch_persistent, msrc, mdst, cutlass.Int32(NUM_TILES))
        # Warm-up + correctness check
        dst.zero_()
        fn(msrc, mdst, cutlass.Int32(NUM_TILES))
        torch.cuda.synchronize()
        mismatches = (dst.view(torch.uint16) != src.view(torch.uint16)).sum().item()
        assert mismatches == 0, f"STAGES={STAGES}: mismatches={mismatches}"

        # 9 timed launches
        times_ms = []
        for _ in range(9):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn(msrc, mdst, cutlass.Int32(NUM_TILES))
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        bw_gbs = BYTES_RW / (med_ms * 1e-3) / 1e9
        results.append((STAGES, med_ms, times_ms[0], times_ms[-1], bw_gbs, mismatches))

    lines = [
        f"device: {torch.cuda.get_device_name(0)}, {NUM_SMS} SMs; matrix {N}x{N} bf16 (128.0 MiB), tile {TILE}x{TILE} (8192 B, SWIZZLE_128B), persistent grid = {NUM_SMS} CTAs"
    ]
    for s, med, mn, mx, bw, mm in results:
        lines.append(
            f"  STAGES={s}  median {med:7.4f} ms  min {mn:7.4f}  max {mx:7.4f}  {bw:7.1f} GB/s (read+write, median)  mismatches={mm}"
        )
    speedup = results[0][1] / results[2][1]
    lines.append(f"  speed-up of STAGES=4 over STAGES=1 (median): x{speedup:.2f}")

    # Reference D2D copy (PyTorch Tensor.copy_ -> cudaMemcpyAsync D2D)
    dst.copy_(src)
    torch.cuda.synchronize()
    d2d_ms = []
    for _ in range(9):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        dst.copy_(src)
        e1.record()
        torch.cuda.synchronize()
        d2d_ms.append(e0.elapsed_time(e1))
    d2d_ms.sort()
    d2d_med = d2d_ms[len(d2d_ms) // 2]
    d2d_bw = BYTES_RW / (d2d_med * 1e-3) / 1e9
    lines.append(
        f"  reference torch.copy_ D2D same bytes: median {d2d_med:7.4f} ms  min {d2d_ms[0]:7.4f}  max {d2d_ms[-1]:7.4f}  {d2d_bw:7.1f} GB/s (read+write, median)"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Persistent 148-CTA TMA G2S + TMA S2G (CopyBulkTensorTileS2GOp) SWIZZLE_128B
# ---------------------------------------------------------------------------
def bench_08_tma_g2s_s2g_store():
    N = 8192
    TILE = 64
    TILES_PER_DIM = N // TILE  # 128
    NUM_TILES = TILES_PER_DIM * TILES_PER_DIM  # 16384
    NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count
    BYTES_RW = 2 * N * N * 2

    src = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    msrc = from_dlpack(src, assumed_align=16)
    mdst = from_dlpack(dst, assumed_align=16)
    results = []

    for STAGES in (1, 2, 4, 8):
        @cute.kernel
        def persistent_tma_g2s_s2g(
            tma_atom_g2s: cute.CopyAtom,
            tma_gmem_src: cute.Tensor,
            tma_atom_s2g: cute.CopyAtom,
            tma_gmem_dst: cute.Tensor,
            smem_staged_layout: cute.ComposedLayout,
            num_tiles: cutlass.Int32,
        ):
            widx = arch.warp_idx()
            bidx, _, _ = arch.block_idx()
            gdim, _, _ = arch.grid_dim()

            smem = cmem.SmemAllocator()
            sTile = smem.allocate_tensor(
                cutlass.BFloat16,
                smem_staged_layout.outer,
                1024,
                swizzle=smem_staged_layout.inner,
            )
            tma_pipe = pipeline.PipelineTmaAsync.create(
                num_stages=STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),  # 1 consumer warp issues TMA S2G
                tx_count=TILE * TILE * 2,
            )
            gSrc_tiled = cute.zipped_divide(tma_gmem_src, (TILE, TILE))
            gDst_tiled = cute.zipped_divide(tma_gmem_dst, (TILE, TILE))
            tAsS_g2s, tAgSrc = cpasync.tma_partition(
                tma_atom_g2s, 0, cute.make_layout(1), cute.group_modes(sTile, 0, 2), gSrc_tiled
            )
            tBsS_s2g, tBgDst = cpasync.tma_partition(
                tma_atom_s2g, 0, cute.make_layout(1), cute.group_modes(sTile, 0, 2), gDst_tiled
            )

            if widx == 0:
                prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
                tile = bidx
                while tile < num_tiles:
                    tm = tile >> 7
                    tn = tile & 127
                    tma_pipe.producer_acquire(prod_state)
                    cute.copy(
                        tma_atom_g2s,
                        tAgSrc[(None, (tm, tn))],
                        tAsS_g2s[(None, prod_state.index)],
                        tma_bar_ptr=tma_pipe.producer_get_barrier(prod_state),
                    )
                    prod_state.advance()
                    tile = tile + gdim
                tma_pipe.producer_tail(prod_state)
            else:
                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
                tile = bidx
                while tile < num_tiles:
                    tm = tile >> 7
                    tn = tile & 127
                    tma_pipe.consumer_wait(cons_state)
                    stage = cons_state.index
                    cute.copy(tma_atom_s2g, tBsS_s2g[(None, stage)], tBgDst[(None, (tm, tn))])
                    arch.cp_async_bulk_commit_group()
                    arch.cp_async_bulk_wait_group(0, read=True)
                    tma_pipe.consumer_release(cons_state)
                    cons_state.advance()
                    tile = tile + gdim
                arch.cp_async_bulk_wait_group(0)

        @cute.jit
        def launch_g2s_s2g(mSrc: cute.Tensor, mDst: cute.Tensor, num_tiles: cutlass.Int32):
            sw128_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
            smem_staged = cute.tile_to_shape(sw128_atom, (TILE, TILE, STAGES), order=(0, 1, 2))
            smem_tile = cute.select(smem_staged, mode=[0, 1])
            tma_g2s, tma_src = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mSrc, smem_tile, (TILE, TILE)
            )
            tma_s2g, tma_dst = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mDst, smem_tile, (TILE, TILE)
            )
            # 64 threads = 1 producer warp (TMA G2S) + 1 consumer warp (TMA S2G)
            persistent_tma_g2s_s2g(tma_g2s, tma_src, tma_s2g, tma_dst, smem_staged, num_tiles).launch(
                grid=(NUM_SMS, 1, 1), block=(64, 1, 1)
            )

        fn = cute.compile(launch_g2s_s2g, msrc, mdst, cutlass.Int32(NUM_TILES))
        dst.zero_()
        fn(msrc, mdst, cutlass.Int32(NUM_TILES))
        torch.cuda.synchronize()
        mismatches = (dst.view(torch.uint16) != src.view(torch.uint16)).sum().item()
        assert mismatches == 0, f"TMA S2G STAGES={STAGES}: mismatches={mismatches}"

        times_ms = []
        for _ in range(9):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn(msrc, mdst, cutlass.Int32(NUM_TILES))
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        bw_gbs = BYTES_RW / (med_ms * 1e-3) / 1e9
        results.append((STAGES, med_ms, times_ms[0], times_ms[-1], bw_gbs, mismatches))

    lines = [
        f"device: {torch.cuda.get_device_name(0)}, {NUM_SMS} SMs; TMA G2S + TMA S2G (CopyBulkTensorTileS2GOp, SWIZZLE_128B, 64 threads/CTA)"
    ]
    for s, med, mn, mx, bw, mm in results:
        lines.append(
            f"  STAGES={s}  median {med:7.4f} ms  min {mn:7.4f}  max {mx:7.4f}  {bw:7.1f} GB/s (read+write, median)  mismatches={mm}"
        )
    speedup = results[0][1] / results[2][1]
    lines.append(f"  speed-up of STAGES=4 over STAGES=1 (median): x{speedup:.2f}")
    return "\n".join(lines)


def main():
    print(f"Python {torch.__version__} | nvidia-cutlass-dsl {cutlass.__version__} | GPU: {torch.cuda.get_device_name(0)}", flush=True)
    tests = [
        ("01_cp_async_double_buffer", test_01_cp_async_double_buffer),
        ("02_tma_load_3d", test_02_tma_load_3d),
        ("03_tma_cute_2d", test_03_tma_cute_2d),
        ("04_cluster_barrier", test_04_cluster_barrier),
        ("04b_cluster_remote_arrive", test_04b_cluster_remote_arrive),
        ("05_pipeline_state", test_05_pipeline_state),
        ("06_ws_mainloop", test_06_ws_mainloop),
        ("07_persistent_stages_sweep", bench_07_persistent_stages_sweep),
        ("08_tma_g2s_s2g_store", bench_08_tma_g2s_s2g_store),
    ]
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt = (time.perf_counter() - t0) * 1000
        print(f"\n[{name}] ({dt:.1f} ms)\n{res}", flush=True)
    print("\nALL CH07 CUTE PYTHON CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
