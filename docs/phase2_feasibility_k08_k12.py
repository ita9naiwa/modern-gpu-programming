#!/usr/bin/env python3
"""Verify K08 (TMA + PipelineTmaAsync) and K12 (--enable-tvm-ffi + arch.smid) on B300."""
import time, traceback, torch, cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.memory as cmem
import cutlass.pipeline as pipeline
from cutlass.cute.runtime import from_dlpack

def run(name, fn):
    t0 = time.perf_counter()
    try:
        d = fn()
        print(f"[PASS] {name:30s} ({(time.perf_counter()-t0)*1000:7.1f} ms) | {d}", flush=True)
    except Exception as e:
        print(f"[FAIL] {name:30s} ({(time.perf_counter()-t0)*1000:7.1f} ms) | {type(e).__name__}: {str(e).splitlines()[0]}", flush=True)
        traceback.print_exc(limit=4)

def test_k12_tvm_ffi_and_smid():
    @cute.kernel
    def smid_kernel(gOut: cute.Tensor):
        tidx, _, _ = arch.thread_idx()
        if tidx == 0:
            gOut[0] = cutlass.Int32(arch.smid())

    @cute.jit
    def launch_smid(mOut: cute.Tensor):
        smid_kernel(mOut).launch(grid=(1, 1, 1), block=(32, 1, 1))

    out = torch.full((1,), -1, device="cuda", dtype=torch.int32)
    mo = from_dlpack(out)
    fn = cute.compile(launch_smid, mo, options="--enable-tvm-ffi")
    fn(out)  # zero-overhead TVM-FFI call directly with torch.Tensor
    torch.cuda.synchronize()
    assert out.item() >= 0
    return f"arch.smid()={out.item()} + --enable-tvm-ffi direct torch.Tensor call OK"

def test_k08_tma_mbarrier():
    @cute.kernel
    def tma_load_kernel(tma_atom: cute.CopyAtom, tma_gmem: cute.Tensor, gOut: cute.Tensor,
                        smem_layout: cute.Layout):
        tidx, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        # 1-stage SMEM tile: (32, 32, 1)
        sTile = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32, 32, 1), stride=(32, 1, 1024)), 128)
        tx_bytes = 32 * 32 * 4
        tma_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            tx_count=tx_bytes,
        )
        prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        g_tile = cute.zipped_divide(tma_gmem, (32, 32))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1),
            cute.group_modes(sTile, 0, 2),
            g_tile,
        )
        if tidx == 0:
            tma_pipe.producer_acquire(prod_state)
            cute.copy(tma_atom, tAgA[(None, 0)], tAsA[(None, 0)],
                      tma_bar_ptr=tma_pipe.producer_get_barrier(prod_state))
        tma_pipe.consumer_wait(cons_state)
        for r in cutlass.range_constexpr(32):
            gOut[(r, tidx)] = sTile[(r, tidx, 0)]
        tma_pipe.consumer_release(cons_state)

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
    mx, my = from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16)
    fn = cute.compile(launch_tma, mx, my)
    fn(mx, my)
    torch.cuda.synchronize()
    err = (y - x).abs().max().item()
    assert err == 0.0, f"err={err}"
    return f"TMA 32x32 fp32 + PipelineTmaAsync, max_err={err:.1e}"

run("K12_tvm_ffi_and_smid", test_k12_tvm_ffi_and_smid)
run("K08_tma_mbarrier", test_k08_tma_mbarrier)
