#!/usr/bin/env python3
"""New Chapter 4 (old ch03) B300 verification: CuTe Python 5-stage compile pipeline
(@cute.kernel -> MLIR -> NVVM IR -> PTX -> SM103 SASS via CUTE_DSL_KEEP=ir,ptx,sass),
host-checked target compilation, and low-level Construct C11 primitives
(cp_async_commit_group/wait_group, mbarrier_init/arrive/wait, fence_view_async_shared).

Run on B300 (sm_103a):
    CUTE_DSL_KEEP=ir,ptx,cubin,sass CUTE_DSL_LINEINFO=1 CUTE_DSL_DUMP_DIR=./tmp_ch03_dump \
        python labs/ch03_vec_add_cute_b300.py
"""

import glob
import os
import tempfile
import torch
import cutlass
import cutlass.cute as cute
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


# --- Listing 1 companion: compile-time arch target + host capability check ---
@cute.kernel
def arch_guard_kernel(gOut: cute.Tensor, gRan: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    gOut[tid] = cutlass.Float32(1.0)
    if tid == 0:
        gRan[0] = cutlass.Int32(1)


@cute.jit
def launch_arch_guard(mOut: cute.Tensor, mRan: cute.Tensor):
    arch_guard_kernel(mOut, mRan).launch(grid=(1, 1, 1), block=(32, 1, 1))


# --- Listing 2 companion: vec_add in CuTe Python (lowers to PTX/SASS) ---
@cute.kernel
def vec_add_kernel(
    gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, n: cutlass.Int32
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        gC[i] = gA[i] + gB[i]


@cute.jit
def launch_vec_add(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, n: cutlass.Int32
):
    threads = 256
    blocks = (n + threads - 1) // threads
    vec_add_kernel(mA, mB, mC, n).launch(
        grid=(blocks, 1, 1), block=(threads, 1, 1)
    )


# --- Listing 3 companion: Construct C11 low-level mbarrier + proxy fence + cp.async group ---
@cute.kernel
def mbarrier_proxy_demo_kernel(gIn: cute.Tensor, gOut: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cmem.SmemAllocator()
    mbar = smem.allocate(cutlass.Int64, byte_alignment=8)
    sBuf = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(32), byte_alignment=16
    )
    if tidx == 0:
        cute.arch.mbarrier_init(mbar, 32)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    sBuf[tidx] = gIn[tidx] + cutlass.Float32(1.0)
    cute.arch.fence_view_async_shared()
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.mbarrier_arrive(mbar)
    cute.arch.mbarrier_wait(mbar, 0)
    gOut[tidx] = sBuf[(tidx + 1) % 32]


@cute.jit
def launch_mbarrier_proxy_demo(mIn: cute.Tensor, mOut: cute.Tensor):
    mbarrier_proxy_demo_kernel(mIn, mOut).launch(
        grid=(1, 1, 1), block=(32, 1, 1)
    )


def main():
    major, minor = torch.cuda.get_device_capability()
    dev_name = torch.cuda.get_device_name(0)
    print(f"device: {dev_name} (cc {major}.{minor})")
    print(f"cutlass-dsl: {cutlass.__version__}, torch: {torch.__version__}")

    # 1. Host capability check + explicit target compile (arch_guard companion)
    assert major >= 9, f"requires sm_90+, got cc {major}.{minor}"
    out = torch.zeros(32, device="cuda", dtype=torch.float32)
    ran = torch.zeros(1, device="cuda", dtype=torch.int32)
    arch_fn = cute.compile(
        launch_arch_guard,
        from_dlpack(out),
        from_dlpack(ran),
        options=f"--gpu-arch sm_{major}{minor}a",
    )
    arch_fn(from_dlpack(out), from_dlpack(ran))
    torch.cuda.synchronize()
    assert int(ran.item()) == 1 and float((out - 1.0).abs().max().item()) == 0.0
    print(f"[1] arch_guard_cute (sm_{major}{minor}a): ran={ran.item()} max|err|=0.0 PASS")

    # 2. vec_add + MLIR/PTX/SASS artifact dump via CUTE_DSL_KEEP=ir,ptx,sass / cute.compile
    n = 1 << 20
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    dump_dir = os.environ.get("CUTE_DSL_DUMP_DIR") or tempfile.mkdtemp(
        prefix="ch03_cute_dump_"
    )
    os.makedirs(dump_dir, exist_ok=True)

    compiled = cute.compile(
        launch_vec_add,
        from_dlpack(a),
        from_dlpack(b),
        from_dlpack(c),
        cutlass.Int32(n),
        options=f"--gpu-arch sm_{major}{minor}a --keep-ptx --keep-sass --dump-dir {dump_dir}",
    )
    compiled(from_dlpack(a), from_dlpack(b), from_dlpack(c), cutlass.Int32(n))
    torch.cuda.synchronize()

    max_err = float((c - (a + b)).abs().max().item())
    assert max_err == 0.0, f"vec_add mismatch: {max_err}"
    print(f"[2] vec_add_cute (N={n}): max|err|={max_err} PASS")

    # 3. C11 low-level mbarrier + proxy fence + cp.async group check
    x32 = torch.arange(32, device="cuda", dtype=torch.float32)
    y32 = torch.zeros_like(x32)
    mbar_fn = cute.compile(
        launch_mbarrier_proxy_demo,
        from_dlpack(x32, assumed_align=16),
        from_dlpack(y32, assumed_align=16),
        options=f"--gpu-arch sm_{major}{minor}a --keep-ptx --keep-sass --dump-dir {dump_dir}",
    )
    mbar_fn(from_dlpack(x32, assumed_align=16), from_dlpack(y32, assumed_align=16))
    torch.cuda.synchronize()
    ref32 = torch.roll(x32 + 1.0, shifts=-1)
    mbar_err = float((y32 - ref32).abs().max().item())
    assert mbar_err == 0.0, f"mbarrier_proxy_demo mismatch: {mbar_err}"
    print(f"[3] mbarrier_proxy_demo_cute (32 lanes): max|err|={mbar_err} PASS")

    mlir_files = sorted(glob.glob(os.path.join(dump_dir, "*.mlir")))
    ptx_files = sorted(glob.glob(os.path.join(dump_dir, "*.ptx")))
    sass_files = sorted(glob.glob(os.path.join(dump_dir, "*.sass")))
    print(
        f"[4] dumped artifacts in {dump_dir}: mlir={len(mlir_files)}, ptx={len(ptx_files)}, sass={len(sass_files)}"
    )
    assert ptx_files and sass_files, "expected both .ptx and .sass files"

    vec_ptx = [f for f in ptx_files if "vec_add" in os.path.basename(f)][-1]
    vec_sass = [f for f in sass_files if "vec_add" in os.path.basename(f)][-1]
    ptx_text = open(vec_ptx, encoding="utf-8").read()
    sass_text = open(vec_sass, encoding="utf-8").read()
    ptx_ops = [op for op in ("ld.global", "add.f32", "st.global") if op in ptx_text]
    sass_ops = [op for op in ("LDG", "FADD", "STG") if op in sass_text]
    print(f"    vec_add PTX:  {os.path.basename(vec_ptx)} ({len(ptx_text.splitlines())} lines), ops={ptx_ops}")
    print(f"    vec_add SASS: {os.path.basename(vec_sass)} ({len(sass_text.splitlines())} lines), ops={sass_ops}")
    assert len(ptx_ops) == 3 and len(sass_ops) == 3

    mbar_ptx = [f for f in ptx_files if "mbarrier_proxy" in os.path.basename(f)][-1]
    mbar_sass = [f for f in sass_files if "mbarrier_proxy" in os.path.basename(f)][-1]
    mptx = open(mbar_ptx, encoding="utf-8").read()
    msass = open(mbar_sass, encoding="utf-8").read()
    c11_ptx_ops = [
        op
        for op in (
            "mbarrier.init",
            "fence.proxy.async.shared::cta",
            "cp.async.commit_group",
            "cp.async.wait_group",
            "mbarrier.arrive",
            "mbarrier.try_wait.parity",
        )
        if op in mptx
    ]
    print(f"    c11 PTX:      {os.path.basename(mbar_ptx)} ({len(mptx.splitlines())} lines), ops={c11_ptx_ops}")
    print(f"    c11 SASS:     {os.path.basename(mbar_sass)} ({len(msass.splitlines())} lines)")
    assert len(c11_ptx_ops) == 6, f"missing C11 PTX ops: {c11_ptx_ops}"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
