"""Run a chosen part of the GEMM chapter on one input, with one reference.

python3 labs/ch07/gemm.py --steps 1 2 3 --size 512
python3 labs/ch07/gemm.py --steps 7 9 10a 10b --probe
python3 labs/ch07/gemm.py --size 2048 --bench

Keep cute.py and cute_blackwell_dense_gemm.py in this directory.
"""

import argparse
import os
from statistics import median

# The original driver keeps PTX for its ptxas experiment. This lab times kernels.
os.environ.setdefault("CUTE_DSL_KEEP", "")
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack

import cute as ladder  # sibling cute.py, the book's original launchers


@cute.kernel
def warp_tile(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor, K: cutlass.Int32):
    tid, _, _ = arch.thread_idx()
    bx, by, _ = arch.block_idx()
    warp, lane = tid // 32, tid % 32
    # A warp owns a 64 x 64 quadrant. A lane has eight rows and four
    # consecutive columns in each of four 16-column strips.
    row = (warp // 2) * 64 + (lane // 4) * 8
    col = (warp % 2) * 64 + (lane % 4) * 4
    smem = utils.SmemAllocator()
    sa = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128, 8), stride=(8, 1)), 16)
    sb = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, 128), stride=(128, 1)), 16)
    acc = cute.make_rmem_tensor((8, 16), cutlass.Float32)
    # Initialize once. Both k=3 and k=67 must reach thread 8, acc[1,2].
    acc.fill(0.0)
    for k in range(0, K, 8):
        # 128 threads copy eight values each from both input tiles.
        for i in cutlass.range_constexpr(8):
            r = tid // 8 + 16 * i
            sa[r, tid % 8] = A[by * 128 + r, k + tid % 8]
            sb[i, tid] = B[k + i, bx * 128 + tid]
        # Thread 8 needs A from thread 11 and B from thread 2 at dot=3.
        arch.sync_threads()
        for dot in cutlass.range_constexpr(8):
            for j in cutlass.range_constexpr(16):
                b = sb[dot, col + 16 * (j // 4) + j % 4]
                for i in cutlass.range_constexpr(8):
                    acc[i, j] = acc[i, j] + sa[row + i, dot] * b
        # No thread can refill sa or sb until the last warp finishes reading.
        arch.sync_threads()
    # Reuse the same column map as the sb read. j=2 and 6 select 2 and 18
    # for thread 8 in the first block.
    for j in cutlass.range_constexpr(16):
        n = bx * 128 + col + 16 * (j // 4) + j % 4
        for i in cutlass.range_constexpr(8):
            C[by * 128 + row + i, n] = acc[i, j]


@cute.jit
def launch_warp_tile(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor,
                     M: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32):
    warp_tile(A, B, C, K).launch(grid=(N // 128, M // 128, 1), block=(128, 1, 1))


LAUNCH = {
    "1": ladder.launch_naive, "2": ladder.launch_coalesced,
    "3": ladder.launch_smem, "4": ladder.launch_1d, "5": ladder.launch_2d,
    "6": ladder.launch_vec4, "7": launch_warp_tile, "8": ladder.launch_dbuf,
    "9": ladder.launch_bf16_warp_mma,
}
STEPS = (*LAUNCH, "10a", "10b")


def compile_step(step, a, b, c):
    """Here B is already packed as (N,K) for the Tensor Core paths."""
    n = a.shape[0]
    if step in LAUNCH:
        op = LAUNCH[step]
        args = tuple(from_dlpack(t, assumed_align=16) for t in (a, b, c))
        args += (cutlass.Int32(n),) * 3
    else:
        from cuda.bindings import driver
        from cute_blackwell_dense_gemm import DenseGemmKernel

        # Pair two CTAs along M. Both variants store the full FP32 result.
        pair = step == "10b"
        op = DenseGemmKernel(cutlass.Float32, pair, (256 if pair else 128, 256),
                             (2 if pair else 1, 1), use_tma_store=True)
        # DenseGemmKernel takes (M,K,L), (N,K,L), (M,N,L). Here L = 1.
        args = tuple(from_dlpack(t.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
                     for t in (a, b, c))
        if not op.can_implement(*args):
            raise ValueError("Unsupported Blackwell GEMM tile or strides")
        args += (driver.CUstream(torch.cuda.current_stream().cuda_stream),)
    fn = cute.compile(op, *args)
    return lambda: fn(*args)


def measure(run):
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    samples = []
    for _ in range(9):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        run()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000)
    return median(samples)


def inputs(n, probe):
    if probe:
        a, b = (torch.zeros((n, n), device="cuda") for _ in range(2))
        a[17, 3], b[3, 2] = 6, 5
        a[17, 67], b[67, 2] = 2, 7
    else:
        torch.manual_seed(7)
        a, b = (torch.randn((n, n), device="cuda") * 0.1 for _ in range(2))
    # Round once. The FP32 and BF16 kernels now see the same input values.
    return a.bfloat16(), b.bfloat16()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="only C[17,2] should be 44")
    mode.add_argument("--bench", action="store_true", help="time the checked calls")
    args = p.parse_args()
    n = args.size
    if n < 256 or n % 256:
        p.error("use a positive multiple of 256 for the full-tile kernels")
    torch.set_float32_matmul_precision("highest")
    print(torch.cuda.get_device_name(), torch.__version__, cutlass.__version__,
          f"M=N=K={n}, FP32 output, probe={args.probe}")
    a, b = inputs(n, args.probe)
    # Prepare both views before timing. B[k,n] and bnk[n,k] agree.
    af, bf, bnk = a.float(), b.float(), b.T.contiguous()
    ref = af @ bf
    if args.probe:
        assert ref[17, 2].item() == 44 and torch.count_nonzero(ref).item() == 1
    c = torch.empty_like(ref)
    for step in args.steps:
        left, right = (a, bnk) if step in ("9", "10a", "10b") else (af, bf)
        run = compile_step(step, left, right, c)
        c.fill_(float("nan"))  # expose a missed store even on the sparse probe
        run()
        tol = 0 if args.probe else 1e-3
        torch.testing.assert_close(c, ref, atol=tol, rtol=0)
        report = (f"{step:>3}  C[17,2]={c[17,2].item():.6f}  "
                  f"max_abs={(c-ref).abs().max().item():.3e}  PASS")
        if args.bench:
            us = measure(run)
            report += f"  {us:.2f} us  {2*n**3/(us*1e6):.2f} TFLOP/s"
        print(report, flush=True)


if __name__ == "__main__":
    main()
