#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 14 (formerly Ch 12) B300 CuTe Python Companion Lab:
SM Contention, 0-SM Copy Engine Overlap, arch.smid() & arch.clock64() (Construct C23)
======================================================================================

CuTe Python (@cute.kernel / @cute.jit, nvidia-cutlass-dsl 4.9.0) companion to
labs/ch12_sm_contention_b300.cu. Directly measures on 1 NVIDIA B300 GPU (SM103, 148 SMs):
  - Standalone BF16 Tensor Core GEMM baseline (torch.mm, M=N=K in {4096, 8192})
  - Case A: 0-SM Hardware Copy Engine bidirectional pinned H2D + D2H (512 MiB each)
    using non_blocking=True copies on dedicated streams
  - Case B(i): Persistent CuTe Python SM-only ring-spin kernel on high-priority
    torch.cuda.Stream(priority=-1) occupying K in {8, 16, 24, 32} SMs (118.0 KiB SMEM/CTA
    -> 1 CTA/SM verified via cute.arch.smid(), residency cycles recorded via cute.arch.clock64())
  - Case B(ii): Persistent CuTe Python SM + 128 MiB HBM/L2 streaming ring-reduction kernel
    (384 MiB total working set > 126.5 MiB B300 L2) on K in {8, 16, 24, 32} SMs

Run:
  python3 labs/ch12_sm_contention_cute_b300.py
"""
import os

# Mandatory for multi-cubin persistent-kernel overlap: eager module loading prevents the CUDA
# driver from blocking on lazy cubin load while a persistent CTA is already resident on an SM.
os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")

import statistics
import time

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

THREADS_PER_CTA = 512
# 30,208 * 4 B = 120,832 B = 118.0 KiB (> 50% of B300's 228.0 KiB/SM -> strictly 1 CTA/SM)
SMEM_FLOATS = 30208
RING_FLOATS = 32 * 1024 * 1024  # 32M FP32 = 128 MiB per buffer (3 buffers = 384 MiB > L2)
WATCHDOG_CYCLES = 30_000_000_000  # ~15 s at 2.0 GHz safety bound


@cute.kernel
def wait_comm_ready_kernel(
    gReady: cute.Tensor,
    target_k: cutlass.Int32,
    gTimeout: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    smem = cutlass.memory.SmemAllocator()
    s_done = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
    if tidx == 0 and bidx == 0:
        s_done[0] = cutlass.Int32(0)
        cute.arch.fence_acq_rel_cta()
        t0 = cute.arch.clock64()
        while cute.arch.atomic_add(s_done.iterator, cutlass.Int32(0)) == 0:
            if cute.arch.atomic_add(gReady.iterator, cutlass.Int32(0)) >= target_k:
                cute.arch.atomic_add(s_done.iterator, cutlass.Int32(1))
            elif cute.arch.clock64() - t0 > cutlass.Int64(WATCHDOG_CYCLES):
                cute.arch.atomic_add(gTimeout.iterator, cutlass.Int32(1))
                cute.arch.atomic_add(s_done.iterator, cutlass.Int32(1))


@cute.jit
def launch_wait_ready(
    mReady: cute.Tensor,
    target_k: cutlass.Int32,
    mTimeout: cute.Tensor,
    stream: cuda_drv.CUstream,
):
    wait_comm_ready_kernel(mReady, target_k, mTimeout).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )


@cute.kernel
def set_stop_flag_kernel(gStop: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if tidx == 0 and bidx == 0:
        cute.arch.atomic_add(gStop.iterator, cutlass.Int32(1))


@cute.jit
def launch_stop_flag(mStop: cute.Tensor, stream: cuda_drv.CUstream):
    set_stop_flag_kernel(mStop).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


@cute.kernel
def persistent_comm_cute_kernel(
    gSrc0: cute.Tensor,
    gSrc1: cute.Tensor,
    gDst: cute.Tensor,
    ring_mask: cutlass.Int64,
    gReady: cute.Tensor,
    gStop: cute.Tensor,
    gTimeout: cute.Tensor,
    gSmid: cute.Tensor,
    gCycles: cute.Tensor,
    gBytes: cute.Tensor,
    gSink: cute.Tensor,
    hbm_mode: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    num_ctas, _, _ = cute.arch.grid_dim()

    smem = cutlass.memory.SmemAllocator()
    s_ring = smem.allocate_tensor(cutlass.Float32, cute.make_layout((SMEM_FLOATS,)), 16)
    s_ctrl = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 16)

    if tidx < THREADS_PER_CTA:
        s_ring[tidx] = cutlass.Float32(1.0001) * cutlass.Float32(tidx + 1)
    if tidx == 0:
        s_ctrl[0] = cutlass.Int32(0)
        gSmid[cta] = cute.arch.smid()
        cute.arch.fence_acq_rel_gpu()
        cute.arch.atomic_add(gReady.iterator, cutlass.Int32(1))
    cute.arch.sync_threads()

    t0 = cute.arch.clock64()
    r_acc = cute.make_rmem_tensor((2,), cutlass.Float32)
    r_cur = cute.make_rmem_tensor((2,), cutlass.Int64)
    r_acc[0] = cutlass.Float32(0.1) + cutlass.Float32(0.001) * cutlass.Float32(tidx)
    r_acc[1] = cutlass.Float32(0.2) + cutlass.Float32(0.001) * cutlass.Float32(cta)
    r_cur[0] = cutlass.Int64(cta) * cutlass.Int64(THREADS_PER_CTA * 4) + cutlass.Int64(tidx * 4)
    r_cur[1] = cutlass.Int64(0)
    stride = cutlass.Int64(num_ctas) * cutlass.Int64(THREADS_PER_CTA * 4)

    while cute.arch.atomic_add(s_ctrl.iterator, cutlass.Int32(0)) == 0:
        if cutlass.const_expr(hbm_mode == 0):
            a0 = r_acc[0]
            a1 = r_acc[1]
            for step in cutlass.range_constexpr(64):
                peer = (tidx + step * 17) & 511
                v = s_ring[peer]
                a0 = a0 * cutlass.Float32(0.99993) + v * cutlass.Float32(0.0001)
                a1 = a1 * cutlass.Float32(0.99991) + a0 * cutlass.Float32(0.0001)
                s_ring[tidx] = a0 + a1
            r_acc[0] = a0
            r_acc[1] = a1
        else:
            a0 = r_acc[0]
            a1 = r_acc[1]
            cur = r_cur[0]
            for step in cutlass.range_constexpr(16):
                base = (cur + cutlass.Int64(step) * stride) & ring_mask
                c0 = gSrc0[base + 0] + cutlass.Float32(0.5) * gSrc1[base + 0]
                c1 = gSrc0[base + 1] + cutlass.Float32(0.5) * gSrc1[base + 1]
                c2 = gSrc0[base + 2] + cutlass.Float32(0.5) * gSrc1[base + 2]
                c3 = gSrc0[base + 3] + cutlass.Float32(0.5) * gSrc1[base + 3]
                gDst[base + 0] = c0
                gDst[base + 1] = c1
                gDst[base + 2] = c2
                gDst[base + 3] = c3
                a0 = a0 + c0 * cutlass.Float32(1e-6)
                a1 = a1 + c1 * cutlass.Float32(1e-6)
            r_acc[0] = a0
            r_acc[1] = a1
            r_cur[0] = (cur + cutlass.Int64(16) * stride) & ring_mask
            r_cur[1] = r_cur[1] + cutlass.Int64(16)

        if tidx == 0:
            if cute.arch.atomic_add(gStop.iterator, cutlass.Int32(0)) != 0:
                cute.arch.atomic_add(s_ctrl.iterator, cutlass.Int32(1))
            elif cute.arch.clock64() - t0 > cutlass.Int64(WATCHDOG_CYCLES):
                cute.arch.atomic_add(gTimeout.iterator, cutlass.Int32(100))
                cute.arch.atomic_add(s_ctrl.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()

    t1 = cute.arch.clock64()
    if tidx == 0:
        gCycles[cta] = t1 - t0
        tot_acc = r_acc[0] + r_acc[1]
        if tot_acc == cutlass.Float32(-12345678.0):
            gSink[cta] = tot_acc
        if cutlass.const_expr(hbm_mode == 1):
            gBytes[cta] = r_cur[1] * cutlass.Int64(THREADS_PER_CTA * 48)
        else:
            gBytes[cta] = cutlass.Int64(0)


@cute.jit
def launch_persistent_comm_sm(
    mSrc0: cute.Tensor,
    mSrc1: cute.Tensor,
    mDst: cute.Tensor,
    ring_mask: cutlass.Int64,
    mReady: cute.Tensor,
    mStop: cute.Tensor,
    mTimeout: cute.Tensor,
    mSmid: cute.Tensor,
    mCycles: cute.Tensor,
    mBytes: cute.Tensor,
    mSink: cute.Tensor,
    k_ctas: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    persistent_comm_cute_kernel(
        mSrc0,
        mSrc1,
        mDst,
        ring_mask,
        mReady,
        mStop,
        mTimeout,
        mSmid,
        mCycles,
        mBytes,
        mSink,
        0,
    ).launch(
        grid=(k_ctas, 1, 1),
        block=(THREADS_PER_CTA, 1, 1),
        stream=stream,
    )


@cute.jit
def launch_persistent_comm_hbm(
    mSrc0: cute.Tensor,
    mSrc1: cute.Tensor,
    mDst: cute.Tensor,
    ring_mask: cutlass.Int64,
    mReady: cute.Tensor,
    mStop: cute.Tensor,
    mTimeout: cute.Tensor,
    mSmid: cute.Tensor,
    mCycles: cute.Tensor,
    mBytes: cute.Tensor,
    mSink: cute.Tensor,
    k_ctas: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    persistent_comm_cute_kernel(
        mSrc0,
        mSrc1,
        mDst,
        ring_mask,
        mReady,
        mStop,
        mTimeout,
        mSmid,
        mCycles,
        mBytes,
        mSink,
        1,
    ).launch(
        grid=(k_ctas, 1, 1),
        block=(THREADS_PER_CTA, 1, 1),
        stream=stream,
    )


def main() -> None:
    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    n_sms = props.multi_processor_count

    print("=" * 100)
    print("Chapter 14 (formerly Ch 12) B300 CuTe Python SM Contention & Copy Engine Overlap Companion")
    print(
        f"  GPU        : {props.name} (cc {props.major}.{props.minor}, {n_sms} SMs, "
        f"{props.total_memory / (1024**3):.1f} GiB)"
    )
    print(f"  Toolchain  : PyTorch {torch.__version__} | nvidia-cutlass-dsl {cutlass.__version__}")
    print(
        f"  CTA Config : {THREADS_PER_CTA} threads/CTA, {SMEM_FLOATS * 4 / 1024:.1f} KiB dynamic SMEM/CTA "
        f"(>50% of 228.0 KiB/SM -> 1 CTA/SM)"
    )
    print("=" * 100)

    s_comm = torch.cuda.Stream(device=dev, priority=-1)
    s_gemm = torch.cuda.Stream(device=dev, priority=0)
    s_h2d = torch.cuda.Stream(device=dev, priority=0)
    s_d2h = torch.cuda.Stream(device=dev, priority=0)
    cu_comm = cuda_drv.CUstream(s_comm.cuda_stream)
    cu_gemm = cuda_drv.CUstream(s_gemm.cuda_stream)

    # Ring & control buffers
    src0 = torch.randn(RING_FLOATS, dtype=torch.float32, device=dev)
    src1 = torch.randn(RING_FLOATS, dtype=torch.float32, device=dev)
    dst = torch.zeros(RING_FLOATS, dtype=torch.float32, device=dev)
    ring_mask = cutlass.Int64(RING_FLOATS - 4)

    max_k = 32
    ready = torch.zeros(1, dtype=torch.int32, device=dev)
    stop = torch.zeros(1, dtype=torch.int32, device=dev)
    timeout = torch.zeros(1, dtype=torch.int32, device=dev)
    smids = torch.full((max_k,), -1, dtype=torch.int32, device=dev)
    cycles = torch.zeros(max_k, dtype=torch.int64, device=dev)
    bytes_out = torch.zeros(max_k, dtype=torch.int64, device=dev)
    sink = torch.zeros(max_k, dtype=torch.float32, device=dev)

    m_src0 = from_dlpack(src0, assumed_align=16)
    m_src1 = from_dlpack(src1, assumed_align=16)
    m_dst = from_dlpack(dst, assumed_align=16)
    m_ready = from_dlpack(ready)
    m_stop = from_dlpack(stop)
    m_timeout = from_dlpack(timeout)
    m_smid = from_dlpack(smids)
    m_cycles = from_dlpack(cycles)
    m_bytes = from_dlpack(bytes_out)
    m_sink = from_dlpack(sink)

    fn_wait = cute.compile(launch_wait_ready, m_ready, cutlass.Int32(8), m_timeout, cu_gemm)
    fn_stop = cute.compile(launch_stop_flag, m_stop, cu_gemm)
    fn_comm_sm = cute.compile(
        launch_persistent_comm_sm,
        m_src0,
        m_src1,
        m_dst,
        ring_mask,
        m_ready,
        m_stop,
        m_timeout,
        m_smid,
        m_cycles,
        m_bytes,
        m_sink,
        cutlass.Int32(8),
        cu_comm,
    )
    fn_comm_hbm = cute.compile(
        launch_persistent_comm_hbm,
        m_src0,
        m_src1,
        m_dst,
        ring_mask,
        m_ready,
        m_stop,
        m_timeout,
        m_smid,
        m_cycles,
        m_bytes,
        m_sink,
        cutlass.Int32(8),
        cu_comm,
    )

    # Warm up all four separate JIT cubins (with stop=1 pre-armed) so every module is resident on
    # the GPU before any persistent kernel spins concurrently with s_gemm.
    stop.fill_(1)
    ready.fill_(8)
    fn_stop(m_stop, cu_gemm)
    fn_wait(m_ready, cutlass.Int32(8), m_timeout, cu_gemm)
    fn_comm_sm(
        m_src0, m_src1, m_dst, ring_mask, m_ready, m_stop, m_timeout,
        m_smid, m_cycles, m_bytes, m_sink, cutlass.Int32(8), cu_comm,
    )
    fn_comm_hbm(
        m_src0, m_src1, m_dst, ring_mask, m_ready, m_stop, m_timeout,
        m_smid, m_cycles, m_bytes, m_sink, cutlass.Int32(8), cu_comm,
    )
    torch.cuda.synchronize(dev)

    # Pinned 512 MiB buffers for Case A Copy Engine DMA
    ce_bytes = 512 * 1024 * 1024
    ce_elems = ce_bytes // 2
    h_src = torch.ones(ce_elems, dtype=torch.bfloat16, pin_memory=True)
    h_dst = torch.zeros(ce_elems, dtype=torch.bfloat16, pin_memory=True)
    d_h2d = torch.zeros(ce_elems, dtype=torch.bfloat16, device=dev)
    d_d2h = torch.ones(ce_elems, dtype=torch.bfloat16, device=dev)

    # Calibrate 1 Copy Engine bidirectional iteration
    torch.cuda.synchronize(dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(s_h2d)
    with torch.cuda.stream(s_h2d):
        d_h2d.copy_(h_src, non_blocking=True)
    with torch.cuda.stream(s_d2h):
        h_dst.copy_(d_d2h, non_blocking=True)
    s_h2d.wait_stream(s_d2h)
    ev1.record(s_h2d)
    ev1.synchronize()
    ce_iter_ms = ev0.elapsed_time(ev1)
    ce_cal_gbs = (2.0 * ce_bytes / (ce_iter_ms * 1e-3)) / 1e9
    print(f"  Copy Engine calibration (512 MiB H2D + 512 MiB D2H): {ce_iter_ms:.2f} ms/iter ({ce_cal_gbs:.1f} GB/s bidir)\n")

    gemms_per_trial = 20
    trials = 5

    for n_dim in (4096, 8192):
        gflop = 2.0 * (n_dim ** 3) * 1e-9
        print("-" * 100)
        print(f"BF16 Tensor Core GEMM Shape: M = N = K = {n_dim} ({gflop:.3f} GFLOP/GEMM, {gemms_per_trial} GEMMs x {trials} trials)")
        print("-" * 100)
        print(
            f"{'Concurrent Mode':<34} | {'K SMs':>6} | {'Uniq smid':>9} | "
            f"{'GEMM med ms':>11} | {'TFLOP/s':>9} | {'Slowdown':>9} | Notes / Check"
        )
        print("-" * 100)

        torch.manual_seed(123)
        a_mat = torch.randn((n_dim, n_dim), dtype=torch.bfloat16, device=dev) * (n_dim ** -0.5)
        b_mat = torch.randn((n_dim, n_dim), dtype=torch.bfloat16, device=dev) * (n_dim ** -0.5)
        c_mat = torch.empty((n_dim, n_dim), dtype=torch.bfloat16, device=dev)

        # Warmup
        with torch.cuda.stream(s_gemm):
            for _ in range(5):
                torch.mm(a_mat, b_mat, out=c_mat)
        torch.cuda.synchronize(dev)
        ref_c = c_mat.detach().clone()

        # 1. Standalone baseline
        base_ms_list = []
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(trials):
            torch.cuda.synchronize(dev)
            with torch.cuda.stream(s_gemm):
                s_ev.record(s_gemm)
                for _ in range(gemms_per_trial):
                    torch.mm(a_mat, b_mat, out=c_mat)
                e_ev.record(s_gemm)
            e_ev.synchronize()
            base_ms_list.append(s_ev.elapsed_time(e_ev) / gemms_per_trial)

        base_ms = statistics.median(base_ms_list)
        base_tflops = gflop / base_ms
        print(
            f"{'Standalone torch.mm (BF16)':<34} | {0:>6d} | {'0':>9} | "
            f"{base_ms:>11.4f} | {base_tflops:>9.1f} | {'0.00%':>9} | "
            f"[{min(base_ms_list):.4f}, {max(base_ms_list):.4f}] ms PASS"
        )

        # 2. Case A: 0-SM Copy Engine Overlap
        ce_reps = max(2, int((base_ms * gemms_per_trial * 2.5) / max(ce_iter_ms, 0.5)) + 2)
        ce_ms_list = []
        for _ in range(trials):
            c_mat.zero_()
            torch.cuda.synchronize(dev)
            with torch.cuda.stream(s_h2d):
                for _ in range(ce_reps):
                    d_h2d.copy_(h_src, non_blocking=True)
            with torch.cuda.stream(s_d2h):
                for _ in range(ce_reps):
                    h_dst.copy_(d_d2h, non_blocking=True)
            with torch.cuda.stream(s_gemm):
                s_ev.record(s_gemm)
                for _ in range(gemms_per_trial):
                    torch.mm(a_mat, b_mat, out=c_mat)
                e_ev.record(s_gemm)
            torch.cuda.synchronize(dev)
            diff = (c_mat.float() - ref_c.float()).abs().max().item()
            assert diff == 0.0
            ce_ms_list.append(s_ev.elapsed_time(e_ev) / gemms_per_trial)

        ce_ms = statistics.median(ce_ms_list)
        ce_tflops = gflop / ce_ms
        ce_slow = (ce_ms / base_ms - 1.0) * 100.0
        print(
            f"{'Case A: Copy Engine (H2D + D2H)':<34} | {0:>6d} | {'0 (DMA)':>9} | "
            f"{ce_ms:>11.4f} | {ce_tflops:>9.1f} | {ce_slow:>+8.2f}% | "
            f"|diff|=0.0e+00 PASS"
        )

        # 3. Case B(i) & B(ii): CuTe Python Persistent SM-Stealing Kernels
        for hbm_mode, label, fn_comm in (
            (0, "Case B(i):  CuTe SM-only spin", fn_comm_sm),
            (1, "Case B(ii): CuTe SM + 128 MiB HBM", fn_comm_hbm),
        ):
            for k_ctas in (8, 16, 24, 32):
                trial_ms = []
                ring_gbs_list = []
                uniq_smids = 0
                med_cyc = 0
                comm_s = torch.cuda.Event(enable_timing=True)
                comm_e = torch.cuda.Event(enable_timing=True)

                for _ in range(trials):
                    ready.zero_()
                    stop.zero_()
                    timeout.zero_()
                    smids.fill_(-1)
                    cycles.zero_()
                    bytes_out.zero_()
                    c_mat.zero_()
                    torch.cuda.synchronize(dev)

                    # Launch persistent comm CTAs on high-priority s_comm
                    with torch.cuda.stream(s_comm):
                        comm_s.record(s_comm)
                        fn_comm(
                            m_src0,
                            m_src1,
                            m_dst,
                            ring_mask,
                            m_ready,
                            m_stop,
                            m_timeout,
                            m_smid,
                            m_cycles,
                            m_bytes,
                            m_sink,
                            cutlass.Int32(k_ctas),
                            cu_comm,
                        )
                        comm_e.record(s_comm)

                    # Wait for all K CTAs to occupy their SMs, run 20 GEMMs, then signal stop
                    with torch.cuda.stream(s_gemm):
                        fn_wait(m_ready, cutlass.Int32(k_ctas), m_timeout, cu_gemm)
                        s_ev.record(s_gemm)
                        for _ in range(gemms_per_trial):
                            torch.mm(a_mat, b_mat, out=c_mat)
                        e_ev.record(s_gemm)
                        fn_stop(m_stop, cu_gemm)

                    torch.cuda.synchronize(dev)
                    assert timeout.item() == 0, (
                        f"Watchdog timeout={timeout.item()} ready={ready.item()} stop={stop.item()} "
                        f"smids={smids[:k_ctas].tolist()} (K={k_ctas}, mode={hbm_mode})"
                    )
                    diff = (c_mat.float() - ref_c.float()).abs().max().item()
                    assert diff == 0.0, f"GEMM mismatch: {diff}"

                    active_smids = smids[:k_ctas].tolist()
                    uniq_smids = len(set(active_smids))
                    assert uniq_smids == k_ctas, (
                        f"Expected {k_ctas} distinct SMs, got {uniq_smids}: {active_smids}"
                    )
                    med_cyc = int(cycles[:k_ctas].median().item())
                    trial_ms.append(s_ev.elapsed_time(e_ev) / gemms_per_trial)
                    if hbm_mode == 1:
                        comm_sec = comm_s.elapsed_time(comm_e) * 1e-3
                        tot_bytes = int(bytes_out[:k_ctas].sum().item())
                        ring_gbs_list.append((tot_bytes / max(comm_sec, 1e-9)) / 1e9)

                med_ms = statistics.median(trial_ms)
                tflops = gflop / med_ms
                slow = (med_ms / base_ms - 1.0) * 100.0
                sm_pct = 100.0 * k_ctas / n_sms
                if hbm_mode == 0:
                    note = f"SMs {sm_pct:4.1f}% | clk64~{med_cyc/1e6:.2f}M cyc | PASS"
                else:
                    med_ring_gbs = statistics.median(ring_gbs_list)
                    note = f"ring {med_ring_gbs:6.1f} GB/s | clk64~{med_cyc/1e6:.2f}M cyc | PASS"
                print(
                    f"{label:<34} | {k_ctas:>6d} | {f'{uniq_smids}/{k_ctas}':>9} | "
                    f"{med_ms:>11.4f} | {tflops:>9.1f} | {slow:>+8.2f}% | {note}"
                )
        print()

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
