"""One FA4-style causal forward on data-center Blackwell. One CTA, one query tile.
Both products use tcgen05 MMA. We serialize TMA, MMA and softmax for clarity.
Based on the Chapter 9 GEMM. See kernels/fa4/README.md for CUTLASS and FA4 references.
Run with --dump to keep the PTX and cubin used by the probe.
"""
import argparse
from pathlib import Path

import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100
from cutlass import Float16, Float32, Int32
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode as Major
from cutlass.cute.runtime import from_dlpack

TILE, D = 128, 64
QK = (TILE, TILE, D)
PV = (TILE, D, TILE)
SCALE, LOG2_E = 1 / 8, 1.4426950408889634


@cute.jit
def launch(Q: cute.Tensor, K: cute.Tensor, Vt: cute.Tensor,
           O: cute.Tensor, LSE: cute.Tensor, n: Int32):
    # Keep a full row pitch even if the token dimension has length one.
    rows = cute.make_layout((n, D), stride=(D, 1))
    Q = cute.make_tensor(Q.iterator, rows)
    K = cute.make_tensor(K.iterator, rows)
    Vt = cute.make_tensor(Vt.iterator, cute.make_layout((D, n), stride=(1, D)))
    group = tcgen05.CtaGroup.ONE
    qk = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
        Float16, Float32, (128, 128, 16), group, tcgen05.OperandSource.SMEM, Major.K, Major.K))
    pv = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
        Float16, Float32, (128, 64, 16), group, tcgen05.OperandSource.TMEM, Major.K, Major.MN))

    # The layouts match each MMA operand. Vt[d, key] is a view of V[key, d].
    q = sm100.make_smem_layout_a(qk, QK, Float16, 1)
    k = sm100.make_smem_layout_b(qk, QK, Float16, 1)
    v = sm100.make_smem_layout_b(pv, PV, Float16, 1)
    p = sm100.make_smem_layout_a(pv, PV, Float16, 1)
    copy = cpasync.CopyBulkTensorTileG2SOp(group)
    aq, gQ = cute.nvgpu.make_tiled_tma_atom_A(copy, Q, cute.select(q, [0, 1, 2]), QK, qk)
    ak, gK = cute.nvgpu.make_tiled_tma_atom_B(copy, K, cute.select(k, [0, 1, 2]), QK, qk)
    av, gV = cute.nvgpu.make_tiled_tma_atom_B(copy, Vt, cute.select(v, [0, 1, 2]), PV, pv)
    causal_fwd(qk, pv, q, k, v, p, aq, ak, av, gQ, gK, gV, O, LSE, n).launch(
        grid=((n + TILE - 1) // TILE, 1, 1), block=(TILE, 1, 1), cluster=(1, 1, 1))


@cute.jit
def fetch(atom, src, dst, ready):
    # The TMA descriptor already knows strides, extents and swizzle.
    sm, gm = cpasync.tma_partition(atom, 0, cute.make_layout(1),
                                  cute.group_modes(dst, 0, 3), cute.group_modes(src, 0, 3))
    cute.copy(atom, gm, sm[None, 0], tma_bar_ptr=ready)


@cute.jit
def multiply(mma, a, b, acc, keep, done, phase):
    # Only warp 0 issues instructions. Every warp waits for the last one.
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
    if cute.arch.warp_idx() == 0:
        for i in cutlass.range_constexpr(cute.size(a, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, keep or i != 0)
            cute.gemm(mma, acc, a[None, None, i], b[None, None, i], acc)
        with cute.arch.elect_one():
            tcgen05.commit(done, None, tcgen05.CtaGroup.ONE)
    cute.arch.mbarrier_wait(done, phase)
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)


@cute.jit
def read_rows(matrix, tid):
    # One thread receives one complete FP32 row in registers.
    op = tcgen05.Ld32x32bOp(tcgen05.Repetition.x16)
    copy = tcgen05.make_tmem_copy(cute.make_copy_atom(op, Float32), matrix)
    lane = copy.get_slice(tid)
    shape = lane.partition_D(cute.make_identity_tensor(matrix.shape)).shape
    row = cute.make_rmem_tensor(shape, Float32)
    cute.copy(copy, lane.partition_S(matrix), row)
    cute.arch.fence_view_async_tmem_load()
    return row


@cute.jit
def write_rows(matrix, row, tid):
    op = tcgen05.St32x32bOp(tcgen05.Repetition.x16)
    copy = tcgen05.make_tmem_copy(cute.make_copy_atom(op, Float32), matrix)
    lane = copy.get_slice(tid)
    shape = lane.partition_S(cute.make_identity_tensor(matrix.shape)).shape
    # Group 64 words as four x16 stores. The register bits stay in order.
    words = cute.make_tensor(row.iterator, cute.make_layout(shape))
    cute.copy(copy, words, lane.partition_D(matrix))
    cute.arch.fence_view_async_tmem_store()


@cute.kernel
def causal_fwd(qk, pv, q, k, v, p, aq, ak, av, gQ, gK, gV, O, LSE, n: Int32):
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    row = block * TILE + tid
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    sm = cutlass.memory.SmemAllocator()
    sQ = sm.allocate_tensor(Float16, q.outer, 1024, swizzle=q.inner)
    sK = sm.allocate_tensor(Float16, k.outer, 1024, swizzle=k.inner)
    sV = sm.allocate_tensor(Float16, v.outer, 1024, swizzle=v.inner)
    ready = sm.allocate(cutlass.Int64, byte_alignment=8)
    done = sm.allocate(cutlass.Int64, byte_alignment=8)
    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(ready, 1)
            cute.arch.mbarrier_init(done, 1)
    cute.arch.mbarrier_init_fence()

    # TMEM columns [0,128) scores, [128,192) packed weights, [192,256) numerator.
    bar = pipeline.NamedBarrier(barrier_id=1, num_threads=TILE)
    memory = cutlass.memory.TmemAllocator(barrier_for_retrieve=bar)
    memory.allocate(256)
    memory.wait_for_alloc()
    base = memory.retrieve_ptr(Float32)
    memory.relinquish_alloc_permit()
    S = cute.make_tensor(base, qk.make_fragment_C(qk.partition_shape_C(QK[:2])).layout)
    U = cute.make_tensor(base + 192, pv.make_fragment_C(pv.partition_shape_C(PV[:2])).layout)
    scores = S[(None, None), 0, 0]
    numerator = U[(None, None), 0, 0]
    packed = cute.make_tensor(base + 128, numerator.layout)
    # make_fragment_A supplies the layout. Bind it to the same address as packed.
    p_fragment = pv.make_fragment_A(cute.make_tensor(base, p.outer))[None, None, None, 0]
    P = cute.make_tensor(cute.recast_ptr(base + 128, dtype=Float16), p_fragment.layout)
    Q = qk.make_fragment_A(sQ)[None, None, None, 0]
    K = qk.make_fragment_B(sK)[None, None, None, 0]
    V = pv.make_fragment_B(sV)[None, None, None, 0]

    m, ell = Float32(-1.0e38), Float32(0)
    phase = Int32(0)
    left = block + 1
    while left > 0:
        left = left - 1
        first = left == block
        if warp == 0:
            tiles = 3 if first else 2
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, tiles * TILE * D * 2)
            if first:
                tile_q = cute.local_tile(gQ, (TILE, D), (block, 0))
                fetch(aq, qk.get_slice(0).partition_A(tile_q), sQ, ready)
            tile_k = cute.local_tile(gK, (TILE, D), (left, 0))
            tile_v = cute.local_tile(gV, (D, TILE), (0, left))
            fetch(ak, qk.get_slice(0).partition_B(tile_k), sK, ready)
            fetch(av, pv.get_slice(0).partition_B(tile_v), sV, ready)
        cute.arch.mbarrier_wait(ready, phase)
        phase = phase ^ 1

        # 1. Tensor Cores produce raw dot products. Mask before the maximum.
        multiply(qk, Q, K, S, False, done, 0)
        s = read_rows(scores, tid)
        peak = m
        for j in cutlass.range_constexpr(TILE):
            visible = left * TILE + j <= row and left * TILE + j < n
            s[j] = s[j] * SCALE if visible else Float32(-float("inf"))
            peak = cute.arch.fmax(peak, s[j])

        # 2. Keep the old scale until the increase exceeds eight doublings.
        alpha = Float32(1)
        if (peak - m) * LOG2_E > 8.0:
            alpha = cute.math.exp(m - peak)
            m = peak
            ell = alpha * ell
        if not first:
            if cute.arch.vote_any_sync(alpha != 1.0):
                old = read_rows(numerator, tid)
                old.store(old.load() * alpha)
                write_rows(numerator, old, tid)

        # 3. Accumulate FP32 weights in ell, round only the MMA input to FP16.
        weights = cute.make_rmem_tensor(s.shape, Float16)
        for j in cutlass.range_constexpr(TILE):
            w = cute.math.exp(s[j] - m)
            ell = ell + w
            weights[j] = Float16(w)
        words = cute.recast_tensor(weights, Float32)
        write_rows(packed, words, tid)
        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        cute.arch.sync_threads()

        # 4. Tensor Cores read P from TMEM and V from SMEM. Add to the corrected U.
        multiply(pv, P, V, U, not first, done, 1)
        cute.arch.sync_threads()

    u = read_rows(numerator, tid)
    if row < n:
        for d in cutlass.range_constexpr(D):
            O[row, d] = u[d] / ell
        LSE[row] = m + cute.math.log(ell)
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    cute.arch.sync_threads()
    memory.free(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", action="store_true", help="keep PTX and cubin in fa4-dump/")
    dump = parser.parse_args().dump
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        raise SystemExit("Use a data-center Blackwell GPU (SM100/SM103), or run trace.py on CPU.")
    torch.manual_seed(0)
    n = 131  # Last tile has three real keys. Query 129 may use only two.
    q, k, v = (torch.empty((n, D), device="cuda", dtype=torch.float16) for _ in range(3))
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty(n, device=q.device, dtype=torch.float32)
    args = [from_dlpack(x, assumed_align=16) for x in (q, k, v.T, out, lse)]
    if dump:
        Path("fa4-dump").mkdir(exist_ok=True)
    options = "--keep-ptx --keep-cubin --dump-dir fa4-dump" if dump else ""
    run = cute.compile(launch, *args, n, options=options)
    for score in (5, 9, None):
        if score is None:
            for x in (q, k, v):
                x.normal_()
        else:
            for x in (q, k, v):
                x.zero_()
            q[129, 0] = 8
            k[:, 0] = -64
            for j, s, value in [(128, 1, 2), (129, 3, -1), (0, 2, 4), (1, score, 0.5), (130, 32, 9)]:
                k[j, 0], v[j, 0] = s, value
        out.fill_(torch.nan)  # A missing store must fail even on a repeated run.
        lse.fill_(torch.nan)
        run(*args, n)
        raw = (q.double() @ k.double().T) * SCALE
        raw.masked_fill_(torch.ones_like(raw, dtype=torch.bool).triu(1), -torch.inf)
        ref = raw.softmax(dim=1) @ v.double()
        # Only the numerator consumes rounded FP16 weights in the second MMA.
        torch.testing.assert_close(out, ref.float(), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(lse, raw.logsumexp(dim=1).float(), atol=1e-5, rtol=1e-5)
        case = "random" if score is None else f"score={score}"
        print(f"{case}  O[129,0]={out[129, 0].item():.6f}  LSE={lse[129].item():.6f}  PASS")


if __name__ == "__main__":
    main()
