#!/usr/bin/env python3
"""Chapter 16 (Phase 2 CuTe Python): Blackwell Cluster Launch Control (CLC)
work-stealing scheduler with hardware telemetry on NVIDIA B300 (SM103).

Demonstrates Construct #20 from docs/PHASE2-PLAN.md:
  - cutlass.utils.ClcDynamicPersistentTileScheduler
  - cutlass.cute.arch.clock64()
  - cutlass.cute.arch.smid()

Runs a 512-tile ragged-work benchmark (80% short tiles, 20% 8x-long stragglers)
comparing static persistent grid-stride scheduling against Blackwell hardware CLC
work stealing in CuTe Python, verifying bit-exact output and every-tile-once
coverage while logging per-tile SM ID and cycle telemetry.
"""
import platform
import torch
import cutlass
import cutlass.cute as cute
import cutlass.memory as memory
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack


@cute.struct
class ClcSharedStorage:
    clc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
    # Reserve 120 KiB SMEM (typical persistent GEMM tile buffer) -> 1 resident CTA/SM (148 on B300)
    tile_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, 120 * 1024], 128]


@cute.kernel
def clc_dynamic_telemetry_kernel(
    g_out: cute.Tensor,
    g_iters: cute.Tensor,
    g_sm: cute.Tensor,
    g_cycles: cute.Tensor,
    g_steal: cute.Tensor,
    g_visit: cute.Tensor,
    sched_params: utils.ClcDynamicPersistentTileSchedulerParams,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, bidy, bidz = cute.arch.block_idx()
    gdim = cute.arch.grid_dim()

    smem = memory.SmemAllocator()
    storage = smem.allocate(ClcSharedStorage)
    resp_ptr = storage.clc_resp.data_ptr()

    clc_pipe = pipeline.PipelineClcFetchAsync.create(
        barrier_storage=storage.clc_mbar.data_ptr(),
        num_stages=1,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        tx_count=16,
        cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
    )
    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
    cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

    sched = utils.ClcDynamicPersistentTileScheduler.create(
        sched_params, (bidx, bidy, bidz), gdim, resp_ptr
    )
    work = sched.initial_work_tile_info()
    step = cutlass.Int32(0)

    while work.is_valid_tile:
        tile_id = work.tile_idx[0]
        t0 = cute.arch.clock64()
        sm = cute.arch.smid()

        n_iters = g_iters[tile_id]
        acc = cutlass.Float32(tile_id) * cutlass.Float32(0.01) + cutlass.Float32(tidx) * cutlass.Float32(0.001)
        k = cutlass.Int32(0)
        while k < n_iters:
            acc = acc * cutlass.Float32(1.0001) + cutlass.Float32(0.0002)
            k = k + cutlass.Int32(1)
        g_out[tile_id, tidx] = acc

        t1 = cute.arch.clock64()
        if tidx == 0:
            g_sm[tile_id] = sm
            g_cycles[tile_id] = t1 - t0
            g_steal[tile_id] = step
            g_visit[tile_id] = g_visit[tile_id] + cutlass.Int32(1)

        if warp_idx == 0:
            clc_pipe.producer_acquire(prod_state)
            sched.advance_to_next_work(clc_pipe.producer_get_barrier(prod_state))
        prod_state.advance()
        clc_pipe.consumer_wait(cons_state)
        work = sched.get_current_work()
        clc_pipe.consumer_release(cons_state)
        cons_state.advance()
        step = step + cutlass.Int32(1)


@cute.jit
def launch_clc_telemetry(
    out: cute.Tensor,
    iters: cute.Tensor,
    sm: cute.Tensor,
    cycles: cute.Tensor,
    steal: cute.Tensor,
    visit: cute.Tensor,
    num_tiles: cutlass.Constexpr[int],
):
    sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
        (num_tiles, 1, 1), (1, 1, 1)
    )
    grid = sched_params.get_grid_shape()
    clc_dynamic_telemetry_kernel(
        out, iters, sm, cycles, steal, visit, sched_params
    ).launch(grid=grid, block=(128, 1, 1), cluster=(1, 1, 1))


@cute.kernel
def static_persistent_telemetry_kernel(
    g_out: cute.Tensor,
    g_iters: cute.Tensor,
    g_sm: cute.Tensor,
    g_cycles: cute.Tensor,
    num_tiles: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim_x, _, _ = cute.arch.grid_dim()

    tile_id = bidx
    while tile_id < num_tiles:
        t0 = cute.arch.clock64()
        sm = cute.arch.smid()

        n_iters = g_iters[tile_id]
        acc = cutlass.Float32(tile_id) * cutlass.Float32(0.01) + cutlass.Float32(tidx) * cutlass.Float32(0.001)
        k = cutlass.Int32(0)
        while k < n_iters:
            acc = acc * cutlass.Float32(1.0001) + cutlass.Float32(0.0002)
            k = k + cutlass.Int32(1)
        g_out[tile_id, tidx] = acc

        t1 = cute.arch.clock64()
        if tidx == 0:
            g_sm[tile_id] = sm
            g_cycles[tile_id] = t1 - t0
        tile_id = tile_id + gdim_x


@cute.jit
def launch_static_persistent(
    out: cute.Tensor,
    iters: cute.Tensor,
    sm: cute.Tensor,
    cycles: cute.Tensor,
    num_tiles: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
):
    static_persistent_telemetry_kernel(
        out, iters, sm, cycles, num_tiles
    ).launch(grid=(num_sms, 1, 1), block=(128, 1, 1))


def bench_us(fn, warmup: int = 20, iters: int = 100) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev0[i].record()
        fn()
        ev1[i].record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1000.0 for a, b in zip(ev0, ev1))
    return ts[iters // 2], ts[min(iters - 1, int(0.99 * iters))]


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    print(f"GPU: {props.name} (cc {props.major}.{props.minor}, {num_sms} SMs)")
    print(f"Python: {platform.python_version()}, PyTorch: {torch.__version__}, cutlass: {cutlass.__version__}")

    NUM_TILES = 512
    # Clustered ragged workload: stragglers (8192 iters) land on SMs 0..23 under static stride
    iters_host = torch.where(
        (torch.arange(NUM_TILES) % num_sms) < 24, 8192, 512
    ).to(torch.int32)
    iters_gpu = iters_host.cuda()

    out_clc = torch.zeros((NUM_TILES, 128), dtype=torch.float32, device="cuda")
    sm_clc = torch.full((NUM_TILES,), -1, dtype=torch.int32, device="cuda")
    cyc_clc = torch.zeros((NUM_TILES,), dtype=torch.int64, device="cuda")
    steal_clc = torch.zeros((NUM_TILES,), dtype=torch.int32, device="cuda")
    visit_clc = torch.zeros((NUM_TILES,), dtype=torch.int32, device="cuda")

    out_sta = torch.zeros((NUM_TILES, 128), dtype=torch.float32, device="cuda")
    sm_sta = torch.full((NUM_TILES,), -1, dtype=torch.int32, device="cuda")
    cyc_sta = torch.zeros((NUM_TILES,), dtype=torch.int64, device="cuda")

    c_clc = cute.compile(
        launch_clc_telemetry,
        from_dlpack(out_clc, assumed_align=16),
        from_dlpack(iters_gpu, assumed_align=16),
        from_dlpack(sm_clc, assumed_align=16),
        from_dlpack(cyc_clc, assumed_align=16),
        from_dlpack(steal_clc, assumed_align=16),
        from_dlpack(visit_clc, assumed_align=16),
        NUM_TILES,
    )
    c_sta = cute.compile(
        launch_static_persistent,
        from_dlpack(out_sta, assumed_align=16),
        from_dlpack(iters_gpu, assumed_align=16),
        from_dlpack(sm_sta, assumed_align=16),
        from_dlpack(cyc_sta, assumed_align=16),
        NUM_TILES,
        num_sms,
    )

    # Single verification run
    visit_clc.zero_()
    c_clc(
        from_dlpack(out_clc, assumed_align=16),
        from_dlpack(iters_gpu, assumed_align=16),
        from_dlpack(sm_clc, assumed_align=16),
        from_dlpack(cyc_clc, assumed_align=16),
        from_dlpack(steal_clc, assumed_align=16),
        from_dlpack(visit_clc, assumed_align=16),
    )
    c_sta(
        from_dlpack(out_sta, assumed_align=16),
        from_dlpack(iters_gpu, assumed_align=16),
        from_dlpack(sm_sta, assumed_align=16),
        from_dlpack(cyc_sta, assumed_align=16),
    )
    torch.cuda.synchronize()

    max_diff = (out_clc - out_sta).abs().max().item()
    all_once = bool((visit_clc == 1).all().item())
    unique_sms = int(sm_clc.unique().numel())
    stolen_tiles = int((steal_clc > 0).sum().item())
    initial_tiles = int((steal_clc == 0).sum().item())
    short_cyc = int(cyc_clc[iters_gpu == 512].median().item())
    long_cyc = int(cyc_clc[iters_gpu == 8192].median().item())

    print(f"[VERIFY] max_abs_diff(CLC vs Static) = {max_diff:.6e}")
    print(f"[VERIFY] every_tile_visited_once     = {all_once} (min={visit_clc.min().item()}, max={visit_clc.max().item()})")
    print(f"[TELEM]  unique SMs (arch.smid)      = {unique_sms} / {num_sms}")
    print(f"[TELEM]  initial-wave tiles          = {initial_tiles}, CLC-stolen tiles = {stolen_tiles}")
    print(f"[TELEM]  median cycles (arch.clock64)= short(512)={short_cyc}, long(8192)={long_cyc}")

    assert max_diff == 0.0, f"Output mismatch: {max_diff}"
    assert all_once, "Not every tile executed exactly once!"
    assert stolen_tiles > 0, "Expected CLC to steal tiles!"

    # Timed benchmark
    def run_clc():
        c_clc(
            from_dlpack(out_clc, assumed_align=16),
            from_dlpack(iters_gpu, assumed_align=16),
            from_dlpack(sm_clc, assumed_align=16),
            from_dlpack(cyc_clc, assumed_align=16),
            from_dlpack(steal_clc, assumed_align=16),
            from_dlpack(visit_clc, assumed_align=16),
        )

    def run_sta():
        c_sta(
            from_dlpack(out_sta, assumed_align=16),
            from_dlpack(iters_gpu, assumed_align=16),
            from_dlpack(sm_sta, assumed_align=16),
            from_dlpack(cyc_sta, assumed_align=16),
        )

    clc_med, clc_p99 = bench_us(run_clc)
    sta_med, sta_p99 = bench_us(run_sta)
    speedup = sta_med / clc_med
    print(f"[BENCH]  Static-Persistent (CuTe Py) : med={sta_med:.2f} us, p99={sta_p99:.2f} us")
    print(f"[BENCH]  CLC-Dynamic       (CuTe Py) : med={clc_med:.2f} us, p99={clc_p99:.2f} us ({speedup:.2f}x vs Static)")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
