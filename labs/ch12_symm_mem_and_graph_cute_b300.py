#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 14 (formerly Ch 12) B300 Lab: PyTorch Collectives, Symmetric-Memory CuTe Python
Ring-Put, and Multi-GPU CUDA Graph Decode Capture
========================================================================================

Verifies on NVIDIA B300 (SM103, sm_103a) with nvidia-cutlass-dsl 4.9.0 and PyTorch 2.13:
  1. Stream-ordered & coalesced collectives (torch.distributed + _coalescing_manager),
     replacing standalone C++ nccl_allreduce.cu.
  2. Device-initiated symmetric-memory ring_put in CuTe Python (@cute.kernel writing
     directly into peer symmetric memory exposed by torch.distributed._symmetric_memory,
     Construct C23), replacing standalone C++ nvshmem_ring_put.cu.
  3. Multi-GPU decode step captured into a torch.cuda.CUDAGraph wrapping a CuTe Python
     @cute.kernel + torch.matmul + dist.all_reduce on a non-default stream, replacing
     standalone C++ graph_decode.cu.

Run with one process per GPU, or use a single GPU for a local check:
  torchrun --standalone --nproc_per_node=4 labs/ch12_symm_mem_and_graph_cute_b300.py
  python3 labs/ch12_symm_mem_and_graph_cute_b300.py
"""
from __future__ import annotations

import os
import statistics
import time

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
from cuda.bindings import driver as cuda_drv
from cutlass.cute.runtime import from_dlpack


# -----------------------------------------------------------------------------
# 1. CuTe Python kernels for Symmetric-Memory Ring-Put & Graph-Captured Decode
# -----------------------------------------------------------------------------
@cute.kernel
def symm_ring_put_kernel(
    gLocalTx: cute.Tensor,
    gPeerRx: cute.Tensor,
    n: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    idx = bidx * bdim + tidx
    if idx < n:
        # Direct store into the right neighbor's NVLink-mapped symmetric buffer
        gPeerRx[idx] = gLocalTx[idx]


@cute.jit
def launch_symm_ring_put(
    mLocalTx: cute.Tensor,
    mPeerRx: cute.Tensor,
    n: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    symm_ring_put_kernel(mLocalTx, mPeerRx, n).launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        stream=stream,
    )


@cute.kernel
def decode_rmsnorm_scale_kernel(
    gX: cute.Tensor,
    gW: cute.Tensor,
    gY: cute.Tensor,
    cols: cutlass.Int32,
):
    """Lightweight decode token-norm kernel captured inside torch.cuda.CUDAGraph."""
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    smem = cutlass.memory.SmemAllocator()
    s_sum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), 16)

    acc = cutlass.Float32(0.0)
    c = tidx
    while c < cols:
        v = cutlass.Float32(gX[(row, c)])
        acc = acc + v * v
        c = c + 256

    warp_sum = cute.arch.warp_reduction_sum(acc)
    lane = cute.arch.lane_idx()
    wid = cute.arch.warp_idx()
    if lane == 0:
        s_sum[wid] = warp_sum
    cute.arch.sync_threads()

    if wid == 0:
        partial = s_sum[lane] if lane < 8 else cutlass.Float32(0.0)
        total = cute.arch.warp_reduction_sum(partial)
        if lane == 0:
            s_sum[0] = cute.math.rsqrt(total / cutlass.Float32(cols) + cutlass.Float32(1e-5))
    cute.arch.sync_threads()

    inv_rms = s_sum[0]
    c = tidx
    while c < cols:
        x_val = cutlass.Float32(gX[(row, c)])
        w_val = cutlass.Float32(gW[c])
        gY[(row, c)] = cutlass.BFloat16(x_val * inv_rms * w_val)
        c = c + 256


@cute.jit
def launch_decode_rmsnorm(
    mX: cute.Tensor,
    mW: cute.Tensor,
    mY: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    decode_rmsnorm_scale_kernel(mX, mW, mY, cols).launch(
        grid=(rows, 1, 1),
        block=(256, 1, 1),
        stream=stream,
    )


def _init_dist() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
        else:
            torch.cuda.set_device(0)
            store = dist.HashStore()
            dist.init_process_group(
                backend="nccl",
                store=store,
                rank=0,
                world_size=1,
                device_id=torch.device("cuda", 0),
            )
    rank = dist.get_rank()
    world = dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    return rank, world, dev


def run_part1_collectives(rank: int, world: int, dev: torch.device) -> None:
    print("\n=== [1] Stream-Ordered & Coalesced Collectives (torch.distributed, NCCL) ===")
    count = 64 * 1024 * 1024  # 64M FP32 = 256 MiB (matching ch12_nccl_allreduce_b300.cu)
    comm_stream = torch.cuda.Stream(device=dev)

    val = float(rank + 1)
    expected = float(world * (world + 1) // 2)
    buf = torch.full((count,), val, dtype=torch.float32, device=dev)
    g0 = torch.full((1024 * 1024,), val, dtype=torch.float32, device=dev)
    g1 = torch.full((2 * 1024 * 1024,), 2.0 * val, dtype=torch.float32, device=dev)

    comm_stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(comm_stream):
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        with dist._coalescing_manager(group=dist.group.WORLD, device=dev, async_ops=True) as cm:
            dist.all_reduce(g0, op=dist.ReduceOp.SUM)
            dist.all_reduce(g1, op=dist.ReduceOp.SUM)
        cm.wait()
    torch.cuda.current_stream(dev).wait_stream(comm_stream)
    torch.cuda.synchronize(dev)

    err_ar = (buf - expected).abs().max().item()
    err_grp = max(
        (g0 - expected).abs().max().item(),
        (g1 - 2.0 * expected).abs().max().item(),
    )
    assert err_ar == 0.0 and err_grp == 0.0

    # Warmup + timing on comm_stream
    for _ in range(5):
        with torch.cuda.stream(comm_stream):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(dev)

    times_ms = []
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(20):
        with torch.cuda.stream(comm_stream):
            s_ev.record(comm_stream)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            e_ev.record(comm_stream)
        e_ev.synchronize()
        times_ms.append(s_ev.elapsed_time(e_ev))

    med_ms = statistics.median(times_ms)
    size_bytes = count * 4
    algbw = (size_bytes / (med_ms * 1e-3)) / 1e9
    busbw = algbw * (2.0 * (world - 1) / world)
    print(
        f"  rank {rank}/{world}: all_reduce fp32 256 MiB max|err|={err_ar:.1e}; "
        f"coalesced group(2 collectives) max|err|={err_grp:.1e} -> PASS"
    )
    print(
        f"  rank {rank}/{world} timing: 256 MiB/rank x{world} ranks: "
        f"median {med_ms:.3f} ms [min {min(times_ms):.3f}, max {max(times_ms):.3f}] -> "
        f"algbw {algbw:.1f} GB/s, busbw {busbw:.1f} GB/s"
    )


def run_part2_symmetric_memory_cute(rank: int, world: int, dev: torch.device) -> None:
    print("\n=== [2] Symmetric-Memory Peer-Pointer @cute.kernel Ring-Put (Construct C23) ===")
    n = 1 << 20  # 1,048,576 FP32 elements = 4.0 MiB sent per rank
    peer = (rank + 1) % world
    prev = (rank - 1 + world) % world

    symm_mode = "torch.distributed._symmetric_memory"
    hdl = None
    try:
        symm_buf = symm.empty((2, n), dtype=torch.float32, device=dev)
        hdl = symm.rendezvous(symm_buf, dist.group.WORLD)
        local_tx = symm_buf[0]
        local_rx = symm_buf[1]
        peer_buf = hdl.get_buffer(peer, (2, n), torch.float32)
        peer_rx = peer_buf[1]
    except Exception as exc:
        if world > 1:
            raise
        symm_mode = f"local-loopback fallback ({type(exc).__name__}: {exc})"
        symm_buf = torch.empty((2, n), dtype=torch.float32, device=dev)
        local_tx = symm_buf[0]
        local_rx = symm_buf[1]
        peer_rx = symm_buf[1]

    idx_vec = torch.arange(n, dtype=torch.float32, device=dev)
    local_tx.copy_(float(rank + 1) * 100.0 + idx_vec * 1e-3)
    local_rx.zero_()
    expected_rx = float(prev + 1) * 100.0 + idx_vec * 1e-3

    stream = torch.cuda.Stream(device=dev)
    cu_stream = cuda_drv.CUstream(stream.cuda_stream)
    m_tx = from_dlpack(local_tx, assumed_align=16).mark_layout_dynamic()
    m_rx = from_dlpack(peer_rx, assumed_align=16).mark_layout_dynamic()
    compiled_put = cute.compile(
        launch_symm_ring_put, m_tx, m_rx, cutlass.Int32(n), cu_stream
    )

    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        if hdl is not None and world > 1:
            hdl.barrier(channel=0)
        compiled_put(m_tx, m_rx, cutlass.Int32(n), cu_stream)
        if hdl is not None and world > 1:
            hdl.put_signal(dst_rank=peer, channel=0)
            hdl.wait_signal(src_rank=prev, channel=0)
    torch.cuda.current_stream(dev).wait_stream(stream)
    torch.cuda.synchronize(dev)

    max_err = (local_rx - expected_rx).abs().max().item()
    assert max_err == 0.0, f"ring_put mismatch: max_err={max_err}"

    # Timing
    for _ in range(10):
        with torch.cuda.stream(stream):
            compiled_put(m_tx, m_rx, cutlass.Int32(n), cu_stream)
    torch.cuda.synchronize(dev)

    times_ms = []
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(50):
        with torch.cuda.stream(stream):
            s_ev.record(stream)
            compiled_put(m_tx, m_rx, cutlass.Int32(n), cu_stream)
            if hdl is not None and world > 1:
                hdl.barrier(channel=0)
            e_ev.record(stream)
        e_ev.synchronize()
        times_ms.append(s_ev.elapsed_time(e_ev))

    med_ms = statistics.median(times_ms)
    bw_gbs = (n * 4 / (med_ms * 1e-3)) / 1e9
    print(f"  mode: {symm_mode}")
    print(
        f"  rank {rank}/{world}: received from rank {prev}, max|err|={max_err:.3e} -> PASS | "
        f"n={n} floats (4.0 MiB): median {med_ms:.4f} ms [min {min(times_ms):.4f}, max {max(times_ms):.4f}] "
        f"-> {bw_gbs:.1f} GB/s"
    )


def run_part3_cuda_graph_decode_cute(rank: int, world: int, dev: torch.device) -> None:
    print("\n=== [3] Multi-GPU Decode Step Captured in torch.cuda.CUDAGraph (@cute.kernel + all_reduce) ===")
    batch, hidden = 8, 4096
    torch.manual_seed(42 + rank)
    static_x = torch.randn((batch, hidden), dtype=torch.bfloat16, device=dev)
    rms_w = torch.ones((hidden,), dtype=torch.bfloat16, device=dev)
    norm_y = torch.empty_like(static_x)
    proj_w = torch.randn((hidden, hidden), dtype=torch.bfloat16, device=dev) * (hidden ** -0.5)
    out_buf = torch.empty((batch, hidden), dtype=torch.bfloat16, device=dev)

    capture_stream = torch.cuda.Stream(device=dev)
    cu_cap_stream = cuda_drv.CUstream(capture_stream.cuda_stream)

    mx = from_dlpack(static_x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mw = from_dlpack(rms_w, assumed_align=16).mark_layout_dynamic()
    my = from_dlpack(norm_y, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    compiled_norm = cute.compile(
        launch_decode_rmsnorm,
        mx,
        mw,
        my,
        cutlass.Int32(batch),
        cutlass.Int32(hidden),
        cu_cap_stream,
    )

    def decode_step() -> None:
        compiled_norm(
            mx, mw, my, cutlass.Int32(batch), cutlass.Int32(hidden), cu_cap_stream
        )
        torch.mm(norm_y, proj_w, out=out_buf)
        dist.all_reduce(out_buf, op=dist.ReduceOp.SUM)

    # Warmup on capture_stream before CUDA Graph capture
    capture_stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            decode_step()
    torch.cuda.current_stream(dev).wait_stream(capture_stream)
    torch.cuda.synchronize(dev)
    eager_ref = out_buf.detach().clone()

    # Capture CuTe Python decode kernel + GEMM + NCCL all_reduce into one CUDAGraph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        decode_step()

    # Verify bit-exact match on original input and on mutated static buffer input
    out_buf.zero_()
    graph.replay()
    torch.cuda.synchronize(dev)
    err0 = (out_buf.float() - eager_ref.float()).abs().max().item()
    assert err0 == 0.0, f"graph replay mismatch on initial input: {err0}"

    new_tokens = torch.randn_like(static_x)
    static_x.copy_(new_tokens)
    capture_stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(capture_stream):
        decode_step()
    torch.cuda.synchronize(dev)
    eager_step2 = out_buf.detach().clone()

    out_buf.zero_()
    graph.replay()
    torch.cuda.synchronize(dev)
    err1 = (out_buf.float() - eager_step2.float()).abs().max().item()
    assert err1 == 0.0, f"graph replay mismatch after in-place static copy_: {err1}"

    # Benchmark Eager Async vs CUDAGraph Replay (100 steps x 5 trials)
    iters = 100
    eager_us_list, graph_us_list = [], []
    for _ in range(5):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.cuda.stream(capture_stream):
            for _ in range(iters):
                decode_step()
        capture_stream.synchronize()
        eager_us_list.append((time.perf_counter() - t0) * 1e6 / iters)

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            graph.replay()
        torch.cuda.synchronize(dev)
        graph_us_list.append((time.perf_counter() - t0) * 1e6 / iters)

    med_eager = statistics.median(eager_us_list)
    med_graph = statistics.median(graph_us_list)
    print(
        f"  B={batch}, H={hidden} (@cute.kernel RMSNorm + BF16 MM + dist.all_reduce): "
        f"max|diff|={max(err0, err1):.1e} -> PASS"
    )
    print(
        f"  Eager async: {med_eager:.2f} us/step [{min(eager_us_list):.2f}, {max(eager_us_list):.2f}] | "
        f"CUDAGraph replay: {med_graph:.2f} us/step [{min(graph_us_list):.2f}, {max(graph_us_list):.2f}] "
        f"({med_eager / med_graph:.2f}x speedup)"
    )


def main() -> None:
    rank, world, dev = _init_dist()
    props = torch.cuda.get_device_properties(dev)
    if rank == 0:
        print("=" * 92)
        print("Chapter 14 (formerly Ch 12) B300 CuTe Python Collectives, Symmetric Memory & CUDAGraph Lab")
        print(
            f"  GPU: {props.name} (cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, "
            f"{props.total_memory / (1024**3):.1f} GiB) | torch {torch.__version__} | cutlass-dsl {cutlass.__version__}"
        )
        print("=" * 92)
    run_part1_collectives(rank, world, dev)
    run_part2_symmetric_memory_cute(rank, world, dev)
    run_part3_cuda_graph_decode_cute(rank, world, dev)
    if rank == 0:
        print("\nALL CHECKS PASSED")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
