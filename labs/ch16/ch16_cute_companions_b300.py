#!/usr/bin/env python3
"""Chapter 16 CuTe Python (@cute.kernel) B300 Companions (Exp 1..5).

Exercises nvidia-cutlass-dsl 4.9.0 Construct C25 + Part VIII megakernel primitives on NVIDIA B300 (SM103):
  - Exp 1: Low-level 2-CTA multicast CLC work-stealing (mbarrier_arrive_and_expect_tx, issue_clc_query,
           mbarrier_wait, clc_response, fence_view_async_shared)
  - Exp 2: Cross-CTA GPU-scope release/acquire handoff + nanosleep backoff
           (cp_async_bulk_wait_group(0), atomic_add(..., sem='release', scope='gpu'),
            load(..., sem='acquire', scope='gpu'), nanosleep(sleep_time=20))
  - Exp 3: 640-thread (20-warp) warp-specialized CTA register reallocation
           (setmaxregister_decrease(64) on 4 system warps, setmaxregister_increase(104) on 16 consumer warps)
  - Exp 4: Persistent 148-CTA fused RMSNorm + Projection + Residual megakernel step vs Eager & CUDAGraph
  - Exp 5: Persistent multi-step L2 cache eviction hints (level1_eviction_priority='evict_first' vs 'evict_last')
"""
import glob
import os
import platform
import subprocess
import tempfile
import torch
import cutlass
import cutlass.cute as cute
import cutlass.memory as memory
from cutlass.cute.runtime import from_dlpack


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


# ==============================================================================
# Exp 1: Low-level 2-CTA Cluster Launch Control (CLC) work-stealing loop (§2.2)
# ==============================================================================
@cute.struct
class LowLevelClcStorage:
    clc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
    clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
    pad_smem: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, 120 * 1024], 128]


@cute.kernel
def exp1_lowlevel_clc_2cta_kernel(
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

        # Every CTA in the 2-CTA cluster arms its local mbarrier for 16 B multicast;
        # only cluster rank 0 issues multicast clusterlaunchcontrol.try_cancel.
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

        cur_tile = m_idx + cta_rank
        keep_going = is_valid


@cute.jit
def launch_exp1_lowlevel_clc_2cta(
    g_in: cute.Tensor,
    g_out: cute.Tensor,
    g_visits: cute.Tensor,
    num_tiles: cutlass.Constexpr[int],
):
    exp1_lowlevel_clc_2cta_kernel(g_in, g_out, g_visits).launch(
        grid=(num_tiles, 1, 1),
        block=(128, 1, 1),
        cluster=(2, 1, 1),
    )


# ==============================================================================
# Exp 2: GPU-scope release/acquire cross-CTA chunk handoff + nanosleep (§4.3)
# ==============================================================================
@cute.kernel
def exp2_gpu_release_acquire_handoff_kernel(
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

    # Stage 1 (Producer): write intermediate activation chunks to L2 and publish with GPU release
    c = bidx
    while c < num_chunks * ctas_per_chunk:
        chunk_id = c // ctas_per_chunk
        sub_id = c % ctas_per_chunk
        row = chunk_id * ctas_per_chunk + sub_id
        v = g_x[row, tidx] * cutlass.Float32(1.5) + cutlass.Float32(0.25)
        g_mid[row, tidx] = v

        # Drain any async stores + CTA threads, then signal chunk counter in L2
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

    # Stage 2 (Consumer): spin-acquire on chunk_id with nanosleep backoff, then consume L2 activations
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
def launch_exp2_handoff(
    g_x: cute.Tensor,
    g_mid: cute.Tensor,
    g_y: cute.Tensor,
    g_chunk_ctr: cute.Tensor,
    num_chunks: cutlass.Constexpr[int],
    ctas_per_chunk: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
):
    exp2_gpu_release_acquire_handoff_kernel(
        g_x, g_mid, g_y, g_chunk_ctr, num_chunks, ctas_per_chunk
    ).launch(grid=(num_sms, 1, 1), block=(128, 1, 1), cooperative=True)


# ==============================================================================
# Exp 3: 640-thread warp-specialized setmaxregister_decrease/increase (§6.2)
# ==============================================================================
@cute.struct
class WarpSpecStorage:
    stage_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 1024], 128]


@cute.kernel
def exp3_warp_spec_setmaxnreg_kernel(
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
        cute.arch.sync_threads()
    else:
        cute.arch.setmaxregister_increase(104)
        cute.arch.sync_threads()
        # 16 consumer warps (512 threads) compute multi-accumulator dot product with 0 spills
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
def launch_exp3_warp_spec(
    g_in: cute.Tensor,
    g_w: cute.Tensor,
    g_out: cute.Tensor,
    num_sms: cutlass.Constexpr[int],
):
    exp3_warp_spec_setmaxnreg_kernel(g_in, g_w, g_out).launch(
        grid=(num_sms, 1, 1), block=(640, 1, 1)
    )


# ==============================================================================
# Exp 4: Persistent 148-CTA Fused RMSNorm + Projection + Residual Megakernel (§5)
# ==============================================================================
@cute.struct
class FusedLayerStorage:
    warp_red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 32]
    x_norm: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2048], 128]


@cute.kernel
def exp4_persistent_rmsnorm_proj_megakernel(
    g_x: cute.Tensor,       # (D,)
    g_gamma: cute.Tensor,   # (D,)
    g_w1: cute.Tensor,      # (N_OUT, D)
    g_norm_buf: cute.Tensor,# (D,) in L2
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

    # Phase 1: CTA 0 computes RMSNorm(x) * gamma into L2 and signals GPU-scope release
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

    # All 148 CTAs acquire RMSNorm completion in L2, cache x_norm in SMEM, and stream output rows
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
def launch_exp4_megakernel(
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
    exp4_persistent_rmsnorm_proj_megakernel(
        g_x, g_gamma, g_w1, g_norm_buf, g_bar, g_out, d_model, n_out
    ).launch(grid=(num_sms, 1, 1), block=(256, 1, 1), cooperative=True)


# ==============================================================================
# Exp 5: L2 Eviction Priority Hints in CuTe Python ('evict_first' vs 'evict_last')
# ==============================================================================
@cute.kernel
def exp5_l2_evict_hints_kernel(
    g_act: cute.Tensor,     # hot activation buffer kept in L2 ('evict_last')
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
def launch_exp5_evict_hints(
    g_act: cute.Tensor,
    g_weights: cute.Tensor,
    g_out: cute.Tensor,
    n_act_vec: cutlass.Constexpr[int],
    n_w_vec: cutlass.Constexpr[int],
    steps: cutlass.Constexpr[int],
    use_hints: cutlass.Constexpr[bool],
    num_sms: cutlass.Constexpr[int],
):
    exp5_l2_evict_hints_kernel(
        g_act, g_weights, g_out, n_act_vec, n_w_vec, steps, use_hints
    ).launch(grid=(num_sms, 1, 1), block=(256, 1, 1))


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    print(f"=== Chapter 16 CuTe Python (@cute.kernel) Companions on {props.name} ===")
    print(f"GPU: {props.name} (cc {props.major}.{props.minor}, {num_sms} SMs, L2={props.L2_cache_size / (1024*1024):.1f} MiB)")
    print(f"Python: {platform.python_version()}, PyTorch: {torch.__version__}, nvidia-cutlass-dsl: {cutlass.__version__}")

    # --- Exp 1 ---
    print("\n--- [Exp 1] Low-Level 2-CTA Multicast CLC Work-Stealing (@cute.kernel) ---")
    num_tiles = 592  # 4 waves of 148 SMs (divisible by 2-CTA cluster)
    x1 = torch.randn((num_tiles, 128), dtype=torch.float32, device="cuda")
    y1 = torch.zeros_like(x1)
    v1 = torch.zeros((num_tiles,), dtype=torch.int32, device="cuda")

    dump_dir = tempfile.mkdtemp(prefix="ch16_clc_dump_")
    c_exp1 = cute.compile(
        launch_exp1_lowlevel_clc_2cta,
        from_dlpack(x1, assumed_align=16),
        from_dlpack(y1, assumed_align=16),
        from_dlpack(v1, assumed_align=16),
        num_tiles,
        options=f"--keep-ptx --keep-cubin --dump-dir {dump_dir}",
    )

    v1.zero_()
    c_exp1(
        from_dlpack(x1, assumed_align=16),
        from_dlpack(y1, assumed_align=16),
        from_dlpack(v1, assumed_align=16),
    )
    torch.cuda.synchronize()
    err1 = (y1 - (x1 * 2.0 + 1.0)).abs().max().item()
    once1 = bool((v1 == 1).all().item())
    med1, p99_1 = bench_us(
        lambda: c_exp1(
            from_dlpack(x1, assumed_align=16),
            from_dlpack(y1, assumed_align=16),
            from_dlpack(v1, assumed_align=16),
        )
    )
    print(f"  [Exp 1 Verify] 2-CTA multicast CLC ({num_tiles} tiles): max_err={err1:.2e}, visited_once={once1}")
    print(f"  [Exp 1 Bench]  2-CTA Low-Level CLC (@cute.kernel): med={med1:.2f} us, p99={p99_1:.2f} us")
    cubins = glob.glob(os.path.join(dump_dir, "*.cubin"))
    if cubins:
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", cubins[0]], text=True, errors="replace")
        for kw in ("UGETNEXTWORKID", "FENCE.VIEW.ASYNC"):
            matches = [ln.strip() for ln in sass.splitlines() if kw in ln]
            if matches:
                print(f"  [Exp 1 SASS]   {matches[0]}")
    assert err1 == 0.0 and once1

    # --- Exp 2 ---
    print("\n--- [Exp 2] Cross-CTA GPU-Scope Release/Acquire + nanosleep (@cute.kernel) ---")
    num_chunks, ctas_per_chunk = 74, 4
    rows = num_chunks * ctas_per_chunk
    x2 = torch.randn((rows, 128), dtype=torch.float32, device="cuda")
    mid2 = torch.zeros_like(x2)
    y2 = torch.zeros((num_chunks, 128), dtype=torch.float32, device="cuda")
    ctr2 = torch.zeros((num_chunks,), dtype=torch.uint32, device="cuda")

    c_exp2 = cute.compile(
        launch_exp2_handoff,
        from_dlpack(x2, assumed_align=16),
        from_dlpack(mid2, assumed_align=16),
        from_dlpack(y2, assumed_align=16),
        from_dlpack(ctr2, assumed_align=16),
        num_chunks,
        ctas_per_chunk,
        num_sms,
    )
    ref2 = (x2 * 1.5 + 0.25).view(num_chunks, ctas_per_chunk, 128).sum(dim=1)
    for _ in range(50):
        ctr2.zero_()
        c_exp2(
            from_dlpack(x2, assumed_align=16),
            from_dlpack(mid2, assumed_align=16),
            from_dlpack(y2, assumed_align=16),
            from_dlpack(ctr2, assumed_align=16),
        )
    torch.cuda.synchronize()
    err2 = (y2 - ref2).abs().max().item()

    def run_exp2_megakernel():
        ctr2.zero_()
        c_exp2(
            from_dlpack(x2, assumed_align=16),
            from_dlpack(mid2, assumed_align=16),
            from_dlpack(y2, assumed_align=16),
            from_dlpack(ctr2, assumed_align=16),
        )

    mk2_med, mk2_p99 = bench_us(run_exp2_megakernel)
    eag2_med, _ = bench_us(lambda: (x2 * 1.5 + 0.25).view(num_chunks, ctas_per_chunk, 128).sum(dim=1))
    print(f"  [Exp 2 Verify] 50 back-to-back GPU release/acquire runs: max_err={err2:.2e}")
    print(f"  [Exp 2 Bench]  Persistent Release/Acquire (@cute.kernel, incl. zero_()): med={mk2_med:.2f} us (p99={mk2_p99:.2f} us) vs Eager 2-op: {eag2_med:.2f} us")
    assert err2 < 1e-5

    # --- Exp 3 ---
    print("\n--- [Exp 3] 640-Thread Warp-Specialized setmaxregister_decrease(64)/increase(104) ---")
    x3 = torch.randn((num_sms, 1024), dtype=torch.float32, device="cuda")
    w3 = torch.randn((16, 1024), dtype=torch.float32, device="cuda")
    y3 = torch.zeros((num_sms, 512), dtype=torch.float32, device="cuda")

    dump3 = tempfile.mkdtemp(prefix="ch16_reg_dump_")
    c_exp3 = cute.compile(
        launch_exp3_warp_spec,
        from_dlpack(x3, assumed_align=16),
        from_dlpack(w3, assumed_align=16),
        from_dlpack(y3, assumed_align=16),
        num_sms,
        options=f"--keep-cubin --dump-dir {dump3}",
    )

    c_exp3(
        from_dlpack(x3, assumed_align=16),
        from_dlpack(w3, assumed_align=16),
        from_dlpack(y3, assumed_align=16),
    )
    torch.cuda.synchronize()
    a0_ref, a1_ref = x3[:, :512], x3[:, 512:]
    w0_ref, w1_ref = w3[:, :512], w3[:, 512:]
    acc0_ref = (a0_ref[:, None, :] * w0_ref[None, :, :] + a1_ref[:, None, :] * w1_ref[None, :, :]).sum(dim=1)
    acc1_ref = (a0_ref[:, None, :] * w1_ref[None, :, :] - a1_ref[:, None, :] * w0_ref[None, :, :]).sum(dim=1)
    ref3 = acc0_ref + acc1_ref * 0.125
    err3 = (y3 - ref3).abs().max().item()
    med3, p99_3 = bench_us(
        lambda: c_exp3(
            from_dlpack(x3, assumed_align=16),
            from_dlpack(w3, assumed_align=16),
            from_dlpack(y3, assumed_align=16),
        )
    )
    print(f"  [Exp 3 Verify] 640-thread warp-spec CTA: max_err={err3:.2e}")
    print(f"  [Exp 3 Bench]  setmaxregister_decrease(64)/increase(104) (@cute.kernel): med={med3:.2f} us, p99={p99_3:.2f} us")
    cubins3 = glob.glob(os.path.join(dump3, "*.cubin"))
    if cubins3:
        sass3 = subprocess.check_output(["cuobjdump", "--dump-sass", cubins3[0]], text=True, errors="replace")
        for ln in [l.strip() for l in sass3.splitlines() if "SETMAXREG" in l][:2]:
            print(f"  [Exp 3 SASS]   {ln}")
    assert err3 < 1e-3

    # --- Exp 4 ---
    print("\n--- [Exp 4] Persistent 148-CTA Fused RMSNorm + Linear + Residual (@cute.kernel) ---")
    d_model, n_out = 2048, 4096
    x4 = torch.randn((d_model,), dtype=torch.float32, device="cuda")
    gamma4 = torch.randn((d_model,), dtype=torch.float32, device="cuda")
    w4 = torch.randn((n_out, d_model), dtype=torch.float32, device="cuda") * 0.02
    norm4 = torch.zeros((d_model,), dtype=torch.float32, device="cuda")
    bar4 = torch.zeros((1,), dtype=torch.uint32, device="cuda")
    out4 = torch.zeros((n_out,), dtype=torch.float32, device="cuda")

    c_exp4 = cute.compile(
        launch_exp4_megakernel,
        from_dlpack(x4, assumed_align=16),
        from_dlpack(gamma4, assumed_align=16),
        from_dlpack(w4, assumed_align=16),
        from_dlpack(norm4, assumed_align=16),
        from_dlpack(bar4, assumed_align=16),
        from_dlpack(out4, assumed_align=16),
        d_model,
        n_out,
        num_sms,
    )
    bar4.zero_()
    c_exp4(
        from_dlpack(x4, assumed_align=16),
        from_dlpack(gamma4, assumed_align=16),
        from_dlpack(w4, assumed_align=16),
        from_dlpack(norm4, assumed_align=16),
        from_dlpack(bar4, assumed_align=16),
        from_dlpack(out4, assumed_align=16),
    )
    torch.cuda.synchronize()
    xn_ref = x4 * torch.rsqrt((x4 * x4).mean() + 1e-5) * gamma4
    ref4 = (w4 @ xn_ref) + x4[torch.arange(n_out, device="cuda") % d_model]
    err4 = (out4 - ref4).abs().max().item()

    g4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g4):
        bar4.zero_()
        c_exp4(
            from_dlpack(x4, assumed_align=16),
            from_dlpack(gamma4, assumed_align=16),
            from_dlpack(w4, assumed_align=16),
            from_dlpack(norm4, assumed_align=16),
            from_dlpack(bar4, assumed_align=16),
            from_dlpack(out4, assumed_align=16),
        )
    mk4_med, _ = bench_us(lambda: g4.replay())
    eag4_med, _ = bench_us(
        lambda: (w4 @ (x4 * torch.rsqrt((x4 * x4).mean() + 1e-5) * gamma4)) + x4[torch.arange(n_out, device="cuda") % d_model]
    )
    print(f"  [Exp 4 Verify] Fused RMSNorm+Proj+Residual (D={d_model}, N={n_out}): max_err={err4:.2e}")
    print(f"  [Exp 4 Bench]  Persistent @cute.kernel (CUDAGraph): {mk4_med:.2f} us vs PyTorch Eager 4-op: {eag4_med:.2f} us ({eag4_med / mk4_med:.2f}x)")
    assert err4 < 1e-3

    # --- Exp 5 ---
    print("\n--- [Exp 5] Persistent Multi-Step L2 Eviction Hints (evict_last / evict_first) ---")
    n_act = 4 * 1024 * 1024    # 16 MiB hot activations
    n_w_fit = 20 * 1024 * 1024 # 80 MiB weights (96 MiB total < 126.5 MiB B300 L2)
    act5 = torch.randn((n_act,), dtype=torch.float32, device="cuda")
    w5 = torch.randn((n_w_fit,), dtype=torch.float32, device="cuda")
    out5_h = torch.zeros((num_sms * 256,), dtype=torch.float32, device="cuda")
    out5_n = torch.zeros((num_sms * 256,), dtype=torch.float32, device="cuda")

    c_exp5_h = cute.compile(
        launch_exp5_evict_hints,
        from_dlpack(act5, assumed_align=16),
        from_dlpack(w5, assumed_align=16),
        from_dlpack(out5_h, assumed_align=16),
        n_act,
        n_w_fit,
        4,
        True,
        num_sms,
    )
    c_exp5_n = cute.compile(
        launch_exp5_evict_hints,
        from_dlpack(act5, assumed_align=16),
        from_dlpack(w5, assumed_align=16),
        from_dlpack(out5_n, assumed_align=16),
        n_act,
        n_w_fit,
        4,
        False,
        num_sms,
    )
    c_exp5_h(from_dlpack(act5, assumed_align=16), from_dlpack(w5, assumed_align=16), from_dlpack(out5_h, assumed_align=16))
    c_exp5_n(from_dlpack(act5, assumed_align=16), from_dlpack(w5, assumed_align=16), from_dlpack(out5_n, assumed_align=16))
    torch.cuda.synchronize()
    err5 = (out5_h - out5_n).abs().max().item()
    med5_h, _ = bench_us(lambda: c_exp5_h(from_dlpack(act5, assumed_align=16), from_dlpack(w5, assumed_align=16), from_dlpack(out5_h, assumed_align=16)), warmup=10, iters=30)
    med5_n, _ = bench_us(lambda: c_exp5_n(from_dlpack(act5, assumed_align=16), from_dlpack(w5, assumed_align=16), from_dlpack(out5_n, assumed_align=16)), warmup=10, iters=30)
    bw5_h = (4 * n_w_fit * 4) / (med5_h * 1e-6) / 1e9
    print(f"  [Exp 5 Verify] evict_last/evict_first vs default (96 MiB working set, 4 steps): max_err={err5:.2e}")
    print(f"  [Exp 5 Bench]  evict_last+evict_first: {med5_h:.2f} us ({bw5_h:.1f} GB/s effective L2) vs default: {med5_n:.2f} us")
    assert err5 == 0.0

    print("\nALL CH16 CUTE PYTHON COMPANIONS PASSED")


if __name__ == "__main__":
    main()
