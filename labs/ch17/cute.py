#!/usr/bin/env python3
"""Chapter 17 · Change the CuTe copy width for BF16 residual add and RMSNorm.

Run python3 labs/ch17/cute.py on a B300. Both kernels use the same inputs
and the same BF16 rounding point before the FP32 row reduction.
"""

import operator

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import AddressSpace, BFloat16, Float32, Int32
from cutlass.cute.runtime import make_ptr
from cutlass.memory import SmemAllocator


def run_width(copy_bits, x, r, w, eps, dump_dir=None):
    """Compile and run one specialization on a complete row per CTA."""
    M, D = x.shape
    if copy_bits not in (16, 128) or M < 1 or D < 1 or D % (128 * (copy_bits // 16)):
        raise ValueError("Choose 16 or 128 bits and a whole number of copy groups")
    if r.shape != x.shape or w.shape != (D,):
        raise ValueError("Expected X and R of shape (M,D), weights of shape (D,)")
    for tensor in (x, r, w):
        if tensor.dtype != torch.bfloat16 or tensor.device != x.device or not tensor.is_cuda:
            raise ValueError("Use BF16 CUDA tensors on one device")
        if not tensor.is_contiguous() or tensor.data_ptr() % 16:
            raise ValueError("Expected contiguous tensors with 16-byte-aligned pointers")
    vec_size = copy_bits // 16
    num_threads = 128
    num_vec_blocks = D // (vec_size * num_threads)

    class CuteAddRMSNorm:
        @cute.jit
        def __call__(
            self,
            x_ptr: cute.Pointer,
            r_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            y_ptr: cute.Pointer,
            h_ptr: cute.Pointer,
            rstd_ptr: cute.Pointer,
            M_in: Int32,
            eps_in: Float32,
            stream: cuda.CUstream,
        ):
            mX = cute.make_tensor(x_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
            mR = cute.make_tensor(r_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
            mW = cute.make_tensor(w_ptr, cute.make_layout((1, D), stride=(0, 1)))
            mY = cute.make_tensor(y_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
            mH = cute.make_tensor(h_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
            mRSTD = cute.make_tensor(rstd_ptr, cute.make_layout((M_in,), stride=(1,)))
            tv = cute.make_layout(
                ((num_threads, 1), (vec_size, num_vec_blocks)),
                stride=((vec_size, 1), (1, vec_size * num_threads)),
            )
            self.kern(mX, mR, mW, mY, mH, mRSTD, eps_in, tv, (1, D)).launch(
                grid=[M_in, 1, 1], block=[num_threads, 1, 1], smem=64, stream=stream
            )

        @cute.kernel
        def kern(
            self,
            mX: cute.Tensor,
            mR: cute.Tensor,
            mW: cute.Tensor,
            mY: cute.Tensor,
            mH: cute.Tensor,
            mRSTD: cute.Tensor,
            eps_in: Float32,
            tv: cute.Layout,
            tiler: cute.Shape,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            red_buf = SmemAllocator().allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
            ca = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=copy_bits)
            tc = cute.make_tiled_copy(ca, tv, tiler).get_slice(tidx)
            tXgX = tc.partition_S(cute.local_tile(mX, tiler, (bidx, 0)))
            tRgR = tc.partition_S(cute.local_tile(mR, tiler, (bidx, 0)))
            tWgW = tc.partition_S(cute.local_tile(mW, tiler, (0, 0)))
            tYgY = tc.partition_D(cute.local_tile(mY, tiler, (bidx, 0)))
            tHgH = tc.partition_D(cute.local_tile(mH, tiler, (bidx, 0)))
            rX, rR, rW = cute.make_fragment_like(tXgX), cute.make_fragment_like(tRgR), cute.make_fragment_like(tWgW)
            rY, rH = cute.make_fragment_like(tYgY), cute.make_fragment_like(tHgH)
            cute.copy(ca, tXgX, rX)
            cute.copy(ca, tRgR, rR)
            cute.copy(ca, tWgW, rW)
            hb = (rX.load().to(Float32) + rR.load().to(Float32)).to(BFloat16)
            rH.store(hb)
            cute.copy(ca, rH, tHgH)
            hf = hb.to(Float32)
            ws = cute.arch.warp_reduction((hf * hf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0), operator.add)
            lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
            if lane == 0:
                red_buf[warp] = ws
            cute.arch.barrier()
            bv = red_buf[lane] if lane < 4 else Float32(0.0)
            rs = cute.math.rsqrt(cute.arch.warp_reduction(bv, operator.add) / Float32(D) + eps_in, fastmath=False)
            if tidx == 0:
                mRSTD[bidx] = rs
            rY.store((hf * rs * rW.load().to(Float32)).to(BFloat16))
            cute.copy(ca, rY, tYgY)

    y_o = torch.empty_like(x)
    h_o = torch.empty_like(x)
    s_o = torch.empty((M,), device=x.device, dtype=torch.float32)
    # The caller supplies contiguous, 16-byte-aligned allocations.
    xp = make_ptr(BFloat16, x.data_ptr(), AddressSpace.gmem, assumed_align=16)
    rp = make_ptr(BFloat16, r.data_ptr(), AddressSpace.gmem, assumed_align=16)
    wp = make_ptr(BFloat16, w.data_ptr(), AddressSpace.gmem, assumed_align=16)
    yp = make_ptr(BFloat16, y_o.data_ptr(), AddressSpace.gmem, assumed_align=16)
    hp = make_ptr(BFloat16, h_o.data_ptr(), AddressSpace.gmem, assumed_align=16)
    sp = make_ptr(Float32, s_o.data_ptr(), AddressSpace.gmem, assumed_align=16)
    st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (xp, rp, wp, yp, hp, sp, Int32(M), Float32(eps), st)
    if dump_dir is None:
        compiled = cute.compile(CuteAddRMSNorm(), *args)
    else:
        options = f"--keep-ptx --keep-sass --dump-dir {dump_dir}"
        compiled = cute.compile(CuteAddRMSNorm(), *args, options=options)
    compiled(*args)
    return y_o, h_o, s_o


def main():
    import argparse
    from pathlib import Path
    from tempfile import mkdtemp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Keep PTX and SASS for both kernels")
    inspect = parser.parse_args().inspect
    torch.manual_seed(17)
    device = torch.device("cuda:0")
    M, D = 4096, 4096
    eps = 1e-6
    x = torch.randn((M, D), device=device, dtype=torch.bfloat16)
    r = torch.randn((M, D), device=device, dtype=torch.bfloat16)
    w = torch.randn((D,), device=device, dtype=torch.bfloat16)

    # Round the residual once, then use FP64 for the reference reduction.
    h_ref = x + r
    hd = h_ref.double()
    rstd_ref = torch.rsqrt((hd * hd).mean(-1) + eps).float()
    y_ref = (hd * rstd_ref.double()[:, None] * w.double()).to(torch.bfloat16)

    for copy_bits in (128, 16):
        dump = Path(mkdtemp(prefix=f"cute_{copy_bits}_")) if inspect else None
        y, h, rstd = run_width(copy_bits, x, r, w, eps, dump)
        if dump:
            for ext in ("ptx", "sass"):
                if not list(dump.rglob(f"*.{ext}")):
                    raise RuntimeError(f"No {ext} produced in {dump}. Check CUDA tools and JIT cache.")
            print(f"{copy_bits}-bit PTX and SASS: {dump}")
        torch.testing.assert_close(h, h_ref, rtol=0, atol=0)
        torch.testing.assert_close(rstd, rstd_ref, rtol=2e-6, atol=1e-7)
        max_error = (y.float() - y_ref.float()).abs().max().item()
        if not max_error < 7e-2:
            raise AssertionError(f"{copy_bits}-bit copy: max output error {max_error}")
        width = copy_bits // 16
        groups = D // (128 * width)
        print(f"{copy_bits:3d}-bit copy, {groups} groups of {width} BF16 values per thread, "
              f"max output error {max_error:.3e}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
