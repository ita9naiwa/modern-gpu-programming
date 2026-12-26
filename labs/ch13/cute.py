"""One thread per sum. Check a partial final block and a full one on B300."""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
from cutlass.cute.runtime import from_dlpack


@cute.kernel
def vector_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, n: cutlass.Int32):
    tx, _, _ = arch.thread_idx()
    bx, _, _ = arch.block_idx()
    bdx, _, _ = arch.block_dim()
    i = bx * bdx + tx
    if i < n:
        gC[i] = gA[i] + gB[i]


@cute.jit
def launch_vector_add(
    mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, n: cutlass.Int32
):
    block = 256
    vector_add_kernel(mA, mB, mC, n).launch(
        grid=((n + block - 1) // block, 1, 1), block=(block, 1, 1)
    )


def main():
    for n in (50_000, 1_048_576):
        a = torch.randn(n, device="cuda", dtype=torch.float32)
        b = torch.randn(n, device="cuda", dtype=torch.float32)
        c = torch.empty_like(a)
        ma, mb, mc = from_dlpack(a), from_dlpack(b), from_dlpack(c)
        fn = cute.compile(launch_vector_add, ma, mb, mc, cutlass.Int32(n))
        fn(ma, mb, mc, cutlass.Int32(n))
        torch.cuda.synchronize()
        err = (c - (a + b)).abs().max().item()
        assert err == 0.0
        print(f"[PASS] vector_add_cute n={n}: max|err|={err:.1e}")


if __name__ == "__main__":
    main()
