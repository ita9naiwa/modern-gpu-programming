#!/usr/bin/env python3
"""Chapter 04 -> New Ch 07 B300 lab (CuTe Python):
  1. Practice ch04:p01 dynamic SMEM limit check on B300 using SmemAllocator
     (245,760 B 5-stage overflow vs 232,448 B opt-in max vs 196,608 B 4-stage).
  2. Practice ch04:p02 BF16-storage FP32-SIMT tile-shape proxy (T1..T4) in CuTe Python
     at M=N=K in {2048, 4096}, plus ptxas -v register count extraction.
"""

import glob
import os
import re
import statistics
import subprocess
import sys
import tempfile

_PTX_DUMP_DIR = os.environ.get("CUTE_DSL_DUMP_DIR") or tempfile.mkdtemp(prefix="ch04_tiles_ptx_")
os.environ.setdefault("CUTE_DSL_KEEP", "ptx")
os.environ.setdefault("CUTE_DSL_DUMP_DIR", _PTX_DUMP_DIR)

import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack


def make_smem_probe(nbytes: int):
    num_f32 = nbytes // 4

    @cute.kernel
    def probe_kernel(gOut: cute.Tensor):
        tid, _, _ = arch.thread_idx()
        smem = cmem.SmemAllocator()
        buf = smem.allocate_tensor(cutlass.Float32, cute.make_layout(num_f32), 128)
        if tid == 0:
            buf[0] = cutlass.Float32(1.0)
            buf[num_f32 - 1] = cutlass.Float32(2.0)
        arch.sync_threads()
        if tid == 0:
            gOut[0] = buf[0] + buf[num_f32 - 1]

    @cute.jit
    def launch(mOut: cute.Tensor):
        probe_kernel(mOut).launch(grid=(1, 1, 1), block=(128, 1, 1), smem=nbytes)

    return launch


def run_p01_smem_limit_check():
    props = torch.cuda.get_device_properties(0)
    smem_sm = props.shared_memory_per_multiprocessor
    smem_optin = props.shared_memory_per_block_optin
    print(f"[device] {props.name}  smem/SM = {smem_sm} B  smem/block (opt-in max) = {smem_optin} B")
    out = torch.zeros(4, dtype=torch.float32, device="cuda")
    m_out = from_dlpack(out)
    for req in (245760, 232448, 196608):
        try:
            fn = cute.compile(make_smem_probe(req), m_out)
            fn(m_out)
            torch.cuda.synchronize()
            print(f"[launch] SmemAllocator dynamic_smem = {req} B -> launch OK (out[0]={out[0].item():.1f})")
        except Exception as exc:
            msg = re.sub(r"\x1b\[[0-9;]*m", "", str(exc).splitlines()[0])
            print(f"[launch] SmemAllocator dynamic_smem = {req} B -> FAILED ({type(exc).__name__}: {msg})")


def make_bf16_tile_proxy(BM: int, BN: int, BK: int, TM: int, TN: int):
    TX = BN // TN
    TY = BM // TM
    NT = TX * TY

    @cute.kernel
    def gemm_tile_kernel(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, K: cutlass.Int32):
        tid, _, _ = arch.thread_idx()
        bx, by, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((BK, BM), order=(1, 0)), 16)
        sB = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((BK, BN), order=(1, 0)), 16)

        tx = tid % TX
        ty = tid // TX
        row0 = by * BM
        col0 = bx * BN

        acc = cute.make_rmem_tensor(cute.make_ordered_layout((TM, TN), order=(1, 0)), cutlass.Float32)
        rA = cute.make_rmem_tensor(cute.make_ordered_layout((TM,), order=(0,)), cutlass.Float32)
        rB = cute.make_rmem_tensor(cute.make_ordered_layout((TN,), order=(0,)), cutlass.Float32)
        acc.fill(0.0)

        for k0 in range(0, K, BK):
            for base in cutlass.range_constexpr(0, BM * BK, NT):
                idx = base + tid
                r = idx // BK
                c = idx % BK
                sA[c, r] = cutlass.Float32(mA[row0 + r, k0 + c])
            for base in cutlass.range_constexpr(0, BK * BN, NT):
                idx = base + tid
                r = idx // BN
                c = idx % BN
                sB[r, c] = cutlass.Float32(mB[k0 + r, col0 + c])
            arch.sync_threads()

            for k in cutlass.range_constexpr(BK):
                for i in cutlass.range_constexpr(TM):
                    rA[i] = sA[k, ty * TM + i]
                for j in cutlass.range_constexpr(TN):
                    rB[j] = sB[k, tx * TN + j]
                for i in cutlass.range_constexpr(TM):
                    for j in cutlass.range_constexpr(TN):
                        acc[i, j] = acc[i, j] + rA[i] * rB[j]
            arch.sync_threads()

        for i in cutlass.range_constexpr(TM):
            for j in cutlass.range_constexpr(TN):
                mC[row0 + ty * TM + i, col0 + tx * TN + j] = acc[i, j]

    @cute.jit
    def launch(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32):
        gemm_tile_kernel(mA, mB, mC, K).launch(grid=(N // BN, M // BM, 1), block=(NT, 1, 1))

    return launch, NT


def get_ptxas_regs(ptx_dir: str) -> str:
    ptx_files = sorted(glob.glob(os.path.join(ptx_dir, "*.ptx")), key=os.path.getmtime)
    if not ptx_files:
        return "?"
    r = subprocess.run(
        ["ptxas", "-v", "--gpu-name", "sm_103a", ptx_files[-1], "-o", os.devnull],
        capture_output=True, text=True,
    )
    m = re.search(r"Used (\d+) registers", (r.stdout or "") + (r.stderr or ""))
    return m.group(1) if m else "?"


def run_p02_tiles(M: int):
    N = K = M
    torch.manual_seed(12345)
    a = (torch.rand((M, K), device="cuda", dtype=torch.float32) - 0.5).to(torch.bfloat16)
    b = (torch.rand((K, N), device="cuda", dtype=torch.float32) - 0.5).to(torch.bfloat16)
    ref = a.float() @ b.float()
    c = torch.zeros((M, N), device="cuda", dtype=torch.float32)
    ta, tb, tc = from_dlpack(a, assumed_align=16), from_dlpack(b, assumed_align=16), from_dlpack(c, assumed_align=16)

    tiles = [
        ("T1 (128,128,16,8,8)", 128, 128, 16, 8, 8),
        ("T2 (64,256,16,8,8)",   64, 256, 16, 8, 8),
        ("T3 (128,64,16,8,8)",  128,  64, 16, 8, 8),
        ("T4 (64,64,16,4,4)",    64,  64, 16, 4, 4),
    ]
    print(f"\n=== CuTe Python BF16-Storage Tile Proxy (M=N=K={M}, 11 trials x 5 calls) ===")
    for name, BM, BN, BK, TM, TN in tiles:
        c.zero_()
        launch_fn, nt = make_bf16_tile_proxy(BM, BN, BK, TM, TN)
        for old_ptx in glob.glob(os.path.join(_PTX_DUMP_DIR, "*.ptx")):
            os.remove(old_ptx)
        fn = cute.compile(launch_fn, ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
        regs = get_ptxas_regs(_PTX_DUMP_DIR)

        for _ in range(2):
            fn(ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
        torch.cuda.synchronize()
        err = (c - ref).abs().max().item()
        assert err < 1e-2, f"{name} err={err}"

        means_us = []
        for _ in range(11):
            s_ms = 0.0
            for _ in range(5):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn(ta, tb, tc, cutlass.Int32(M), cutlass.Int32(N), cutlass.Int32(K))
                e1.record()
                torch.cuda.synchronize()
                s_ms += e0.elapsed_time(e1)
            means_us.append((s_ms / 5.0) * 1e3)
        med_us = statistics.median(means_us)
        mn_us, mx_us = min(means_us), max(means_us)
        tflops = (2.0 * M * N * K) / (med_us * 1e-6) / 1e12
        ctas = (N // BN) * (M // BM)
        print(
            f"  {name:22s}: numRegs={regs:>3s}, threads/CTA={nt:3d}, grid={ctas:4d} CTAs, "
            f"median={med_us:7.1f} us [{mn_us:7.1f}, {mx_us:7.1f}], {tflops:6.2f} TFLOP/s, max|err|={err:.2e} PASS"
        )


def main():
    print("=== Practice ch04:p01 Dynamic SMEM Limit Check (CuTe Python SmemAllocator) ===")
    run_p01_smem_limit_check()
    run_p02_tiles(2048)
    run_p02_tiles(4096)
    print("\nALL CH04 TILE & SMEM CHECKS PASSED")


if __name__ == "__main__":
    main()
