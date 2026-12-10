"""New Chapter 02 (CuTe Layout Algebra & Tensor Views) B300 verification lab.

Executes and verifies every CuTe Python listing in New Ch 02 (old ch05) on NVIDIA B300
using nvidia-cutlass-dsl 4.9.0 and Constructs C01-C07 only:
  1. Listing #1  (partition_dsl.py): zipped_divide, inner/outer partition, TV composition
  2. Listing #3  (layout_algebra_dsl.py): composition, complement, logical_divide,
     logical_product, coalesce (flat & target_profile), zipped_divide, make_layout_tv
  3. Listing #5  (hand_vs_cute_dsl.py): hand-indexed vs CuTe local_tile + local_partition SMEM copy
  4. Listing #14 (epilogue_bug_dsl.py): Practice 3 broadcast vs row-major store layout
  5. Listing #17 (tv_bug_dsl.py): Practice 4 buggy, fixed, and vectorized TV layouts
"""

import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import cutlass.memory as cmem


# ---------------------------------------------------------------------------
# 1. Listing #3: layout_algebra_dsl.py (compile-time layout algebra)
# ---------------------------------------------------------------------------
@cute.jit
def inspect_algebra():
    A = cute.make_layout((6, 2), stride=(8, 2))
    B = cute.make_layout((4, 3), stride=(3, 1))
    print("composition(A, B)     =", cute.composition(A, B))

    C = cute.make_layout(20, stride=2)
    D = cute.make_layout((5, 4), stride=(4, 1))
    print("composition(20:2, D)  =", cute.composition(C, D))

    print("complement(4:2, 24)   =", cute.complement(cute.make_layout(4, stride=2), 24))

    L = cute.make_layout((4, 2, 3), stride=(2, 1, 8))
    print("logical_divide(L,4:2) =", cute.logical_divide(L, cute.make_layout(4, stride=2)))
    print(
        "logical_product       =",
        cute.logical_product(
            cute.make_layout((2, 2), stride=(4, 1)),
            cute.make_layout(6, stride=1),
        ),
    )
    print(
        "coalesce              =",
        cute.coalesce(cute.make_layout((2, (1, 6)), stride=(1, (6, 2)))),
    )
    print(
        "coalesce by-mode      =",
        cute.coalesce(
            cute.make_layout(((2, 4), (3, 2)), stride=((1, 2), (8, 24))),
            target_profile=(1, 1),
        ),
    )

    M = cute.make_layout((8, 24), stride=(1, 8))
    print("zipped_divide(M,(4,8))=", cute.zipped_divide(M, (4, 8)))
    print("size(A), cosize(A)    =", cute.size(A), cute.cosize(A))
    print("crd2idx((2, 1), A)    =", cute.crd2idx((2, 1), A))
    print("idx2crd(5, (2, 4))    =", cute.idx2crd(5, (2, 4)))
    tiler_tv, tv = cute.make_layout_tv(
        cute.make_layout((8, 4), stride=(1, 8)),
        cute.make_layout((1, 2), stride=(1, 1)),
    )
    print("make_layout_tv        = tiler", tiler_tv, "tv", tv)


@cute.kernel
def verify_algebra_kernel(gOut: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    if tid == 0:
        A = cute.make_layout((6, 2), stride=(8, 2))
        B = cute.make_layout((4, 3), stride=(3, 1))
        comp_ab = cute.composition(A, B)                     # ((2,2),3):((24,2),8)
        comp_1d = cute.composition(
            cute.make_layout(20, stride=2),
            cute.make_layout((5, 4), stride=(4, 1)),
        )                                                    # (5,4):(8,2)
        cmpl = cute.complement(cute.make_layout(4, stride=2), 24)  # (2,3):(1,8)
        L = cute.make_layout((4, 2, 3), stride=(2, 1, 8))
        ldiv = cute.logical_divide(L, cute.make_layout(4, stride=2))
        coal = cute.coalesce(cute.make_layout((2, (1, 6)), stride=(1, (6, 2))))  # 12:1
        gOut[0] = cute.crd2idx(((1, 1), 2), comp_ab)         # 24 + 2 + 16 = 42
        gOut[1] = cute.crd2idx((3, 2), comp_1d)              # 3*8 + 2*2 = 28
        gOut[2] = cute.crd2idx((1, 2), cmpl)                 # 1*1 + 2*8 = 17
        gOut[3] = cute.crd2idx(((1, 0), (1, 2)), ldiv)       # 1*4 + 0*1 + 1*2 + 2*8 = 22
        gOut[4] = cute.crd2idx(9, coal)                      # 9


@cute.jit
def run_verify_algebra(mOut: cute.Tensor):
    verify_algebra_kernel(mOut).launch(grid=(1, 1, 1), block=(32, 1, 1))


# ---------------------------------------------------------------------------
# 2. Listing #1: partition_dsl.py (zipped_divide, inner/outer/TV partition)
# ---------------------------------------------------------------------------
@cute.kernel
def partition_demo_kernel(mA: cute.Tensor, mOutTV: cute.Tensor, mOutThr: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    # Split an 8 x 24 column-major matrix into 4 x 8 tiles: ((4,8), (2,3))
    tiled_a = cute.zipped_divide(mA, (4, 8))

    # Inner partition: the single 4 x 8 tile this CTA owns
    cta_tile = tiled_a[(None, None), (bidx, bidy)]  # (4, 8)

    # TV partition: map 8 threads x 4 values onto the 4 x 8 tile
    tv_layout = cute.make_layout(((2, 4), (2, 2)), stride=((8, 1), (4, 16)))  # (8, 4)
    tv = cute.composition(cta_tile, tv_layout)  # (thread, value) -> data
    if tidx < 8:
        v = tv[tidx, None]  # the 4 values owned by this thread
        for j in cutlass.range_constexpr(4):
            mOutTV[bidx, bidy, tidx, j] = v[j]

    # Outer partition (demonstrated by CTA (0, 0)): element tidx of every tile -> (2, 3)
    if bidx == 0 and bidy == 0 and tidx < 32:
        thr_elems = tiled_a[tidx, (None, None)]  # (2, 3)
        for tm in cutlass.range_constexpr(2):
            for tn in cutlass.range_constexpr(3):
                mOutThr[tidx, tm, tn] = thr_elems[tm, tn]


@cute.jit
def run_partition_demo(mA: cute.Tensor, mOutTV: cute.Tensor, mOutThr: cute.Tensor):
    partition_demo_kernel(mA, mOutTV, mOutThr).launch(grid=(2, 3, 1), block=(32, 1, 1))


# ---------------------------------------------------------------------------
# 3. Listing #5: hand_vs_cute_dsl.py (hand-indexed vs CuTe SMEM tile copy)
# ---------------------------------------------------------------------------
@cute.kernel
def hand_tile_copy_kernel(
    mA: cute.Tensor, mOut: cute.Tensor, k0: cutlass.Int32
):
    tidx, _, _ = cute.arch.thread_idx()
    _, bidy, _ = cute.arch.block_idx()

    smem = cmem.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128, 8), stride=(8, 1)), 128)

    row = tidx // 8
    col = tidx % 8
    for r in cutlass.range_constexpr(0, 128, 32):
        sA[row + r, col] = mA[bidy * 128 + row + r, k0 + col]
    for r in cutlass.range_constexpr(0, 128, 32):
        mOut[bidy * 128 + row + r, col] = sA[row + r, col]


@cute.kernel
def cute_tile_copy_kernel(
    mA: cute.Tensor, mOut: cute.Tensor, k_tile: cutlass.Int32
):
    tidx, _, _ = cute.arch.thread_idx()
    _, bidy, _ = cute.arch.block_idx()

    # (b) CuTe Python: declare the arrangement as a Layout and leave arithmetic to algebra
    gA = cute.local_tile(mA, (128, 8), (bidy, k_tile))  # (128, 8)
    smem = cmem.SmemAllocator()
    sA = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((128, 8), stride=(8, 1)), 128
    )
    tA = cute.make_layout((32, 8), stride=(8, 1))  # 32x8 threads, row-major (LayoutRight)
    tAgA = cute.local_partition(gA, tA, tidx)      # (4, 1): this thread's GMEM elements
    tAsA = cute.local_partition(sA, tA, tidx)      # (4, 1): matching SMEM elements
    rTmp = cute.make_rmem_tensor(tAsA.shape, cutlass.Float32)
    copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32)
    cute.copy(copy_atom, tAgA, tAsA)
    cute.copy(copy_atom, tAsA, rTmp)

    gOut = cute.local_tile(mOut, (128, 8), (bidy, 0))
    tAgOut = cute.local_partition(gOut, tA, tidx)
    cute.copy(copy_atom, rTmp, tAgOut)


@cute.jit
def run_hand_vs_cute(
    mA: cute.Tensor, mOutHand: cute.Tensor, mOutCute: cute.Tensor, k_tile: cutlass.Int32
):
    grid_y = cute.size(mA, mode=[0]) // 128
    hand_tile_copy_kernel(mA, mOutHand, k_tile * 8).launch(
        grid=(1, grid_y, 1), block=(256, 1, 1)
    )
    cute_tile_copy_kernel(mA, mOutCute, k_tile).launch(
        grid=(1, grid_y, 1), block=(256, 1, 1)
    )


# ---------------------------------------------------------------------------
# 4. Listing #14 & #17: Practice 3 (epilogue) & Practice 4 (TV layout)
# ---------------------------------------------------------------------------
@cute.jit
def inspect_practice_layouts():
    # Practice 3 (ch05:p05): broadcast vs injective row-major store layout
    bias_layout = cute.make_layout((128, 256), stride=(0, 1))
    out_layout = cute.make_layout((128, 256), stride=(256, 1))
    print(
        "p05 bias_layout: size =",
        cute.size(bias_layout),
        "cosize =",
        cute.cosize(bias_layout),
    )
    print(
        "p05 out_layout:  size =",
        cute.size(out_layout),
        "cosize =",
        cute.cosize(out_layout),
    )

    # Practice 4 (ch05:p09): buggy, fixed, and vectorized TV layouts
    tv_bug = cute.make_layout(((8, 4), 4), stride=((1, 8), 24))
    tv_fixed = cute.make_layout(((8, 4), 4), stride=((1, 8), 32))
    tv_vec = cute.make_layout(((8, 4), 4), stride=((1, 32), 8))
    gmem_rm = cute.make_layout((8, 16), stride=(16, 1))
    gmem_cm = cute.make_layout((8, 16), stride=(1, 8))
    print("p09 tv_bug    =", tv_bug, "cosize =", cute.cosize(tv_bug))
    print("p09 tv_fixed  =", tv_fixed, "comp(rm) =", cute.composition(gmem_rm, tv_fixed))
    print("p09 tv_vec    =", tv_vec, "comp(rm) =", cute.composition(gmem_rm, tv_vec))
    print("p09 tv_vec cm =", cute.composition(gmem_cm, tv_vec))


def main():
    print("device:", torch.cuda.get_device_name(0), "cutlass:", cutlass.__version__)

    print("\n=== [1] Listing #3: layout_algebra_dsl.py ===")
    inspect_algebra()
    alg_out = torch.zeros(5, dtype=torch.int32, device="cuda")
    run_verify_algebra(from_dlpack(alg_out))
    torch.cuda.synchronize()
    got_alg = alg_out.cpu().tolist()
    assert got_alg == [42, 28, 17, 22, 9], f"got {got_alg}"
    print("verify_algebra_kernel =", got_alg, "PASS")

    print("\n=== [2] Listing #1: partition_dsl.py (8x24 col-major -> 4x8 tiles) ===")
    # Build an 8x24 column-major tensor where entry (m, n) holds its linear offset m + 8*n
    A_cm = torch.arange(8 * 24, dtype=torch.float32, device="cuda").view(24, 8).t()
    out_tv = torch.empty((2, 3, 8, 4), dtype=torch.float32, device="cuda")
    out_thr = torch.empty((32, 2, 3), dtype=torch.float32, device="cuda")
    run_partition_demo(from_dlpack(A_cm), from_dlpack(out_tv), from_dlpack(out_thr))
    torch.cuda.synchronize()
    # Verify CTA (1, 2) starts at offset 132 (m=4, n=16 -> 4 + 8*16 = 132)
    assert int(out_tv[1, 2, 0, 0].item()) == 132, f"got {out_tv[1, 2, 0, 0].item()}"
    # Verify outer partition for thread 5: offsets 9, 73, 137, 13, 77, 141
    got_t5 = [int(x) for x in out_thr[5].flatten().tolist()]
    assert got_t5 == [9, 73, 137, 13, 77, 141], f"got {got_t5}"
    print("partition_demo: CTA(1,2) base =", int(out_tv[1, 2, 0, 0].item()), "thr5 outer =", got_t5, "PASS")

    print("\n=== [3] Listing #5: hand_vs_cute_dsl.py (128x8 SMEM tile copy) ===")
    M, K = 512, 64
    A_rm = torch.randn((M, K), dtype=torch.float32, device="cuda")
    out_hand = torch.empty((M, 8), dtype=torch.float32, device="cuda")
    out_cute = torch.empty((M, 8), dtype=torch.float32, device="cuda")
    k_tile = 3
    run_hand_vs_cute(
        from_dlpack(A_rm),
        from_dlpack(out_hand),
        from_dlpack(out_cute),
        k_tile,
    )
    torch.cuda.synchronize()
    ref = A_rm[:, k_tile * 8 : (k_tile + 1) * 8]
    err_hand = (out_hand - ref).abs().max().item()
    err_cute = (out_cute - ref).abs().max().item()
    assert err_hand == 0.0 and err_cute == 0.0
    print(f"hand_vs_cute: max|err_hand|={err_hand}, max|err_cute|={err_cute} PASS")

    print("\n=== [4] Listings #14 & #17: Practice 3 & Practice 4 ===")
    inspect_practice_layouts()

    print("\nALL CH05 CUTE PYTHON CHECKS PASSED")


if __name__ == "__main__":
    main()
