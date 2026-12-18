#!/usr/bin/env python3
"""Chapter 16. Five CuTe Python checks for B300 scheduling and synchronization."""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.memory as memory
from cutlass.cute.runtime import from_dlpack


# Multicast a single CLC response to both CTAs in a cluster.
@cute.struct
class LowLevelClcStorage:
    clc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
    clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
    pad_smem: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, 120 * 1024], 128]


@cute.kernel
def lowlevel_clc_2cta_kernel(
    g_in: cute.Tensor,
    g_out: cute.Tensor,
    g_visits: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    cta_rank = cute.arch.block_idx_in_cluster()

    smem = memory.SmemAllocator()
    storage = smem.allocate(LowLevelClcStorage)
    mbar_ptr = storage.clc_mbar.data_ptr()
    resp_ptr = storage.clc_resp.data_ptr()

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(mbar_ptr, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()

    cur_tile = bidx
    phase = cutlass.Int32(0)
    keep_going = cutlass.Int32(1)

    while keep_going != 0:
        # Compute assigned tile slice on this CTA
        val = g_in[cur_tile, tidx] * cutlass.Float32(2.0) + cutlass.Float32(1.0)
        g_out[cur_tile, tidx] = val
        if tidx == 0:
            cute.arch.atomic_add(
                (g_visits.iterator + cur_tile),
                cutlass.Int32(1),
                sem="relaxed",
                scope="gpu",
            )

        # Every CTA in the 2-CTA cluster arms its local mbarrier for the 16 B multicast.
        # Only cluster rank 0 issues multicast clusterlaunchcontrol.try_cancel.
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, 16)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if cta_rank == 0 and warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.issue_clc_query(mbar_ptr, resp_ptr, multicast=True)

        cute.arch.mbarrier_wait(mbar_ptr, phase)
        phase = phase ^ cutlass.Int32(1)

        m_idx, _, _, is_valid = cute.arch.clc_response(resp_ptr)
        # Mandatory generic->async proxy fence before recycling resp_ptr / mbar_ptr
        cute.arch.fence_view_async_shared()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        if is_valid != 0:
            cur_tile = m_idx + cta_rank
        keep_going = is_valid


@cute.jit
def launch_lowlevel_clc_2cta(
    g_in: cute.Tensor,
    g_out: cute.Tensor,
    g_visits: cute.Tensor,
    num_tiles: cutlass.Constexpr[int],
):
    lowlevel_clc_2cta_kernel(g_in, g_out, g_visits).launch(
        grid=(num_tiles, 1, 1),
        block=(128, 1, 1),
        cluster=(2, 1, 1),
    )


# Publish four rows per chunk, then let another CTA consume the rows.
@cute.kernel
def gpu_release_acquire_handoff_kernel(
    g_x: cute.Tensor,
    g_mid: cute.Tensor,
    g_y: cute.Tensor,
    g_chunk_ctr: cute.Tensor,
    num_chunks: cutlass.Constexpr[int],
    ctas_per_chunk: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim_x, _, _ = cute.arch.grid_dim()

    # Publish intermediate rows in global memory with GPU-scope release.
    c = bidx
    while c < num_chunks * ctas_per_chunk:
        chunk_id = c // ctas_per_chunk
        sub_id = c % ctas_per_chunk
        row = chunk_id * ctas_per_chunk + sub_id
        v = g_x[row, tidx] * cutlass.Float32(1.5) + cutlass.Float32(0.25)
        g_mid[row, tidx] = v

        # Drain pending stores and rendezvous before one lane publishes.
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()
        if tidx == 0:
            cute.arch.atomic_add(
                g_chunk_ctr.iterator + chunk_id,
                cutlass.Uint32(1),
                sem="release",
                scope="gpu",
            )
        c = c + gdim_x

    # Wait for all four rows before reading the chunk.
    q = bidx
    while q < num_chunks:
        if tidx == 0:
            ready = cute.arch.load(
                g_chunk_ctr.iterator + q,
                cutlass.Uint32,
                sem="acquire",
                scope="gpu",
            )
            while ready < cutlass.Uint32(ctas_per_chunk):
                cute.arch.nanosleep(sleep_time=20)
                ready = cute.arch.load(
                    g_chunk_ctr.iterator + q,
                    cutlass.Uint32,
                    sem="acquire",
                    scope="gpu",
                )
        cute.arch.sync_threads()

        acc = cutlass.Float32(0.0)
        s = cutlass.Int32(0)
        while s < ctas_per_chunk:
            acc = acc + g_mid[q * ctas_per_chunk + s, tidx]
            s = s + cutlass.Int32(1)
        g_y[q, tidx] = acc
        q = q + gdim_x


@cute.jit
def launch_handoff(
    g_x: cute.Tensor,
    g_mid: cute.Tensor,
    g_y: cute.Tensor,
    g_chunk_ctr: cute.Tensor,
    num_chunks: cutlass.Constexpr[int],
    ctas_per_chunk: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
):
    gpu_release_acquire_handoff_kernel(
        g_x, g_mid, g_y, g_chunk_ctr, num_chunks, ctas_per_chunk
    ).launch(grid=(num_sms, 1, 1), block=(128, 1, 1), cooperative=True)


# Share registers between four producer warps and sixteen consumer warps.
@cute.struct
class WarpSpecStorage:
    stage_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 1024], 128]


@cute.kernel
def warp_spec_setmaxnreg_kernel(
    g_in: cute.Tensor,
    g_w: cute.Tensor,
    g_out: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    smem = memory.SmemAllocator()
    storage = smem.allocate(WarpSpecStorage)
    s_buf = storage.stage_buf.get_tensor(cute.make_layout(1024))

    # 20 warps (640 threads): 4 system warps shed to 64 regs, 16 consumer warps claim 104 regs
    # Total CTA register budget: 128*64 + 512*104 = 8,192 + 53,248 = 61,440 <= 65,536 regs/SM
    if warp_idx >= 16:
        cute.arch.setmaxregister_decrease(64)
        sys_tid = tidx - cutlass.Int32(512)
        idx = sys_tid
        while idx < 1024:
            s_buf[idx] = g_in[bidx, idx]
            idx = idx + cutlass.Int32(128)
    else:
        cute.arch.setmaxregister_increase(104)
    cute.arch.sync_threads()
    if warp_idx < 16:
        # Each consumer lane keeps two partial sums.
        a0 = s_buf[tidx]
        a1 = s_buf[tidx + 512]
        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(16):
            w0 = g_w[k, tidx]
            w1 = g_w[k, tidx + 512]
            acc0 = acc0 + a0 * w0 + a1 * w1
            acc1 = acc1 + a0 * w1 - a1 * w0
        g_out[bidx, tidx] = acc0 + acc1 * cutlass.Float32(0.125)


@cute.jit
def launch_warp_spec(
    g_in: cute.Tensor,
    g_w: cute.Tensor,
    g_out: cute.Tensor,
    num_sms: cutlass.Constexpr[int],
):
    warp_spec_setmaxnreg_kernel(g_in, g_w, g_out).launch(
        grid=(num_sms, 1, 1), block=(640, 1, 1)
    )


# Produce one RMS-normalized vector, then distribute its projection over the grid.
@cute.struct
class FusedLayerStorage:
    warp_red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 32]
    x_norm: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2048], 128]


@cute.kernel
def persistent_rmsnorm_proj_megakernel(
    g_x: cute.Tensor,       # (D,)
    g_gamma: cute.Tensor,   # (D,)
    g_w1: cute.Tensor,      # (N_OUT, D)
    g_norm_buf: cute.Tensor,  # (D,) shared across CTAs in global memory
    g_bar: cute.Tensor,     # (1,) Uint32 counter
    g_out: cute.Tensor,     # (N_OUT,)
    d_model: cutlass.Constexpr[int],
    n_out: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim_x, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    smem = memory.SmemAllocator()
    storage = smem.allocate(FusedLayerStorage)
    s_red = storage.warp_red.get_tensor(cute.make_layout(8))
    s_xn = storage.x_norm.get_tensor(cute.make_layout(2048))

    # CTA 0 computes RMSNorm(x) * gamma and publishes the normalized vector.
    if bidx == 0:
        sq = cutlass.Float32(0.0)
        for u in cutlass.range_constexpr(8):
            col = tidx + u * 256
            xv = g_x[col]
            sq = sq + xv * xv
        w_sum = cute.arch.warp_reduction_sum(sq)
        if lane == 0:
            s_red[warp_idx] = w_sum
        cute.arch.sync_threads()
        if warp_idx == 0:
            v = s_red[lane] if lane < 8 else cutlass.Float32(0.0)
            tot = cute.arch.warp_reduction_sum(v)
            if lane == 0:
                s_red[0] = cute.math.rsqrt(tot * cutlass.Float32(1.0 / d_model) + cutlass.Float32(1e-5))
        cute.arch.sync_threads()
        rstd = s_red[0]
        for u in cutlass.range_constexpr(8):
            col = tidx + u * 256
            g_norm_buf[col] = g_x[col] * rstd * g_gamma[col]
        cute.arch.sync_threads()
        if tidx == 0:
            cute.arch.atomic_add(
                g_bar.iterator,
                cutlass.Uint32(1),
                sem="release",
                scope="gpu",
            )

    # Each CTA acquires completion, caches x_norm in SMEM and streams output rows.
    if tidx == 0:
        flag = cute.arch.load(g_bar.iterator, cutlass.Uint32, sem="acquire", scope="gpu")
        while flag < cutlass.Uint32(1):
            cute.arch.nanosleep(sleep_time=20)
            flag = cute.arch.load(g_bar.iterator, cutlass.Uint32, sem="acquire", scope="gpu")
    cute.arch.sync_threads()

    for u in cutlass.range_constexpr(8):
        col = tidx + u * 256
        s_xn[col] = g_norm_buf[col]
    cute.arch.sync_threads()

    row = bidx
    while row < n_out:
        dot = cutlass.Float32(0.0)
        for u in cutlass.range_constexpr(8):
            col = tidx + u * 256
            dot = dot + s_xn[col] * g_w1[row, col]
        w_dot = cute.arch.warp_reduction_sum(dot)
        if lane == 0:
            s_red[warp_idx] = w_dot
        cute.arch.sync_threads()
        if warp_idx == 0:
            pv = s_red[lane] if lane < 8 else cutlass.Float32(0.0)
            full_dot = cute.arch.warp_reduction_sum(pv)
            if lane == 0:
                g_out[row] = full_dot + g_x[row % d_model]
        cute.arch.sync_threads()
        row = row + gdim_x


@cute.jit
def launch_megakernel(
    g_x: cute.Tensor,
    g_gamma: cute.Tensor,
    g_w1: cute.Tensor,
    g_norm_buf: cute.Tensor,
    g_bar: cute.Tensor,
    g_out: cute.Tensor,
    d_model: cutlass.Constexpr[int],
    n_out: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
):
    persistent_rmsnorm_proj_megakernel(
        g_x, g_gamma, g_w1, g_norm_buf, g_bar, g_out, d_model, n_out
    ).launch(grid=(num_sms, 1, 1), block=(256, 1, 1), cooperative=True)


# Apply different L1 eviction hints to activations and weights.
@cute.kernel
def l1_eviction_kernel(
    g_act: cute.Tensor,     # activations reused five times per pass
    g_weights: cute.Tensor, # streaming weight buffer ('evict_first' vs default)
    g_out: cute.Tensor,
    n_act_vec: cutlass.Constexpr[int],
    n_w_vec: cutlass.Constexpr[int],
    steps: cutlass.Constexpr[int],
    use_hints: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim_x, _, _ = cute.arch.grid_dim()
    gtid = bidx * cutlass.Int32(256) + tidx
    stride = gdim_x * cutlass.Int32(256)

    acc = cutlass.Float32(0.0)
    s = cutlass.Int32(0)
    while s < steps:
        # Read hot activation + streaming weight slice
        idx = gtid
        while idx < n_w_vec:
            act_idx = idx % n_act_vec
            if cutlass.const_expr(use_hints):
                av = cute.arch.load(
                    g_act.iterator + act_idx,
                    cutlass.Float32,
                    level1_eviction_priority="evict_last",
                )
                wv = cute.arch.load(
                    g_weights.iterator + idx,
                    cutlass.Float32,
                    level1_eviction_priority="evict_first",
                )
            else:
                av = g_act[act_idx]
                wv = g_weights[idx]
            acc = acc + av * wv
            idx = idx + stride
        s = s + cutlass.Int32(1)
    g_out[gtid] = acc


@cute.jit
def launch_l1_eviction(
    g_act: cute.Tensor,
    g_weights: cute.Tensor,
    g_out: cute.Tensor,
    n_act_vec: cutlass.Constexpr[int],
    n_w_vec: cutlass.Constexpr[int],
    steps: cutlass.Constexpr[int],
    use_hints: cutlass.Constexpr[bool],
    num_sms: cutlass.Constexpr[int],
):
    l1_eviction_kernel(
        g_act, g_weights, g_out, n_act_vec, n_w_vec, steps, use_hints
    ).launch(grid=(num_sms, 1, 1), block=(256, 1, 1))


def run(launcher, tensors, *constants):
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    kernel = cute.compile(launcher, *args, *constants)
    kernel(*args)
    torch.cuda.synchronize()


def check_clc():
    tiles = 592
    x = torch.randn((tiles, 128), device="cuda")
    out = torch.empty_like(x)
    visits = torch.zeros(tiles, dtype=torch.int32, device="cuda")
    run(launch_lowlevel_clc_2cta, (x, out, visits), tiles)
    torch.testing.assert_close(out, 2 * x + 1, rtol=0, atol=0)
    assert (visits == 1).all().item()
    print(f"CLC: visited each of {tiles} tiles once")


def check_handoff(num_sms):
    chunks, rows = 74, 4
    x = torch.randn((chunks * rows, 128), device="cuda")
    mid = torch.empty_like(x)
    out = torch.empty((chunks, 128), device="cuda")
    counters = torch.zeros(chunks, dtype=torch.uint32, device="cuda")
    run(launch_handoff, (x, mid, out, counters), chunks, rows, num_sms)
    expected = (1.5 * x + 0.25).view(chunks, rows, 128).sum(dim=1)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-5)
    assert (counters.to(torch.int64) == rows).all().item()
    print(f"Handoff: {chunks} sums of {rows} rows")


def check_warp_roles(num_sms):
    x = torch.randn((num_sms, 1024), device="cuda")
    w = torch.randn((16, 1024), device="cuda")
    out = torch.empty((num_sms, 512), device="cuda")
    run(launch_warp_spec, (x, w, out), num_sms)
    a0, a1 = x[:, None, :].chunk(2, dim=-1)
    w0, w1 = w.chunk(2, dim=-1)
    acc0 = (a0 * w0 + a1 * w1).sum(dim=1)
    acc1 = (a0 * w1 - a1 * w0).sum(dim=1)
    torch.testing.assert_close(out, acc0 + 0.125 * acc1, rtol=0, atol=1e-3)
    print("Register redistribution: both partial sums combined correctly")


def check_layer(num_sms):
    d, n = 2048, 4096
    x = torch.randn(d, device="cuda")
    gamma = torch.randn_like(x)
    w = torch.randn((n, d), device="cuda") * 0.02
    norm = torch.empty_like(x)
    ready = torch.zeros(1, dtype=torch.uint32, device="cuda")
    out = torch.empty(n, device="cuda")
    run(launch_megakernel, (x, gamma, w, norm, ready, out), d, n, num_sms)
    xn = x * torch.rsqrt(x.square().mean() + 1e-5) * gamma
    expected = (w @ xn) + x[torch.arange(n, device="cuda") % d]
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-3)
    print(f"RMSNorm, projection and residual: all {n} rows agree")


def check_eviction(num_sms):
    n_act, n_weights = 4 * 1024**2, 20 * 1024**2
    act = torch.randn(n_act, device="cuda")
    weights = torch.randn(n_weights, device="cuda")
    default = torch.empty(num_sms * 256, device="cuda")
    hinted = torch.empty_like(default)
    for out, use_hints in ((default, False), (hinted, True)):
        run(launch_l1_eviction, (act, weights, out), n_act, n_weights, 4, use_hints, num_sms)
    torch.testing.assert_close(hinted, default, rtol=0, atol=0)
    print("L1 eviction hints: identical outputs after four passes")


if __name__ == "__main__":
    torch.manual_seed(16)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    check_clc()
    check_handoff(num_sms)
    check_warp_roles(num_sms)
    check_layer(num_sms)
    check_eviction(num_sms)
