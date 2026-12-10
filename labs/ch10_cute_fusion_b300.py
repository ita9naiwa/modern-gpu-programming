#!/usr/bin/env python3
"""
Chapter 10 (Phase 2 — CuTe Python primary): B300 verification & timing for:
  1. Single-pass fused Add + RMSNorm (CuTe Python, Constructs #1-13)
  2. Fused RoPE Design B (CuTe Python, port of Listing #2)
  3. Two-pass store_h Add + RMSNorm for wide rows D=32768 (CuTe Python, port of Listing #21)
  4. torch.library.custom_op + autograd.Function + torch.compile(fullgraph=True) bridge
  5. Single-GPU torch.cuda.CUDAGraph capture on launch-bound M=1 decode (Construct C21)

Run on B300 with ~/.local/envs/carbon-b300:
    ~/.local/envs/carbon-b300/bin/python labs/ch10_cute_fusion_b300.py
"""
import statistics
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from torch.autograd.function import once_differentiable

BLOCK_THREADS = 256
NUM_WARPS = BLOCK_THREADS // 32
VEC = 8  # 8 x BF16 = 16 B (128-bit vectorized LDG.E.128 / STG.E.128)
TILE_COLS = BLOCK_THREADS * VEC  # 2048 elements per vectorized tile


# ---------------------------------------------------------------------------
# 1. Single-pass fused Add + RMSNorm (128-bit vectorized, BF16 register-resident h)
# ---------------------------------------------------------------------------
@cute.kernel
def _fused_add_rmsnorm_1pass_kernel(
    mX: cute.Tensor,
    mR: cute.Tensor,
    mW: cute.Tensor,
    mY: cute.Tensor,
    mH: cute.Tensor,
    mRstd: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    D: cutlass.Int32,
    eps: cutlass.Float32,
    NUM_TILES: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()

    smem = cutlass.memory.SmemAllocator()
    sWarp = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((NUM_WARPS,)), byte_alignment=16
    )
    thr_copy = tiled_copy.get_slice(tid)
    cId = cute.make_identity_tensor(mX.shape)

    # Register cache for rounded BF16 h across all tiles of this row
    rH_cache = cute.make_rmem_tensor(
        cute.make_layout((NUM_TILES, VEC)), cutlass.BFloat16
    )
    t0 = thr_copy.partition_S(cute.local_tile(mX, (1, TILE_COLS), (row, 0)))
    rX = cute.make_fragment_like(t0)
    rR = cute.make_fragment_like(t0)
    rW = cute.make_fragment_like(t0)
    rY = cute.make_fragment_like(t0)
    rH_tmp = cute.make_fragment_like(t0)
    pred = cute.make_rmem_tensor(t0.shape, cutlass.Boolean)

    local_sq = cutlass.Float32(0.0)
    for t in cutlass.range_constexpr(NUM_TILES):
        tXgX = thr_copy.partition_S(cute.local_tile(mX, (1, TILE_COLS), (row, t)))
        tRgR = thr_copy.partition_S(cute.local_tile(mR, (1, TILE_COLS), (row, t)))
        tHgH = thr_copy.partition_D(cute.local_tile(mH, (1, TILE_COLS), (row, t)))
        if (t + 1) * TILE_COLS <= D:
            cute.copy(tiled_copy, tXgX, rX)
            cute.copy(tiled_copy, tRgR, rR)
            for j in cutlass.range_constexpr(VEC):
                hq = cutlass.BFloat16(
                    cutlass.Float32(rX[j]) + cutlass.Float32(rR[j])
                )
                rH_tmp[j] = hq
                rH_cache[t, j] = hq
                hf = cutlass.Float32(hq)
                local_sq = local_sq + hf * hf
            cute.copy(tiled_copy, rH_tmp, tHgH)
        else:
            tCgC = thr_copy.partition_S(cute.local_tile(cId, (1, TILE_COLS), (row, t)))
            for j in cutlass.range_constexpr(VEC):
                pred[j] = cute.elem_less(tCgC[j], (row + 1, D))
            cute.copy(tiled_copy, tXgX, rX, pred=pred)
            cute.copy(tiled_copy, tRgR, rR, pred=pred)
            for j in cutlass.range_constexpr(VEC):
                if pred[j]:
                    hq = cutlass.BFloat16(
                        cutlass.Float32(rX[j]) + cutlass.Float32(rR[j])
                    )
                    rH_tmp[j] = hq
                    rH_cache[t, j] = hq
                    hf = cutlass.Float32(hq)
                    local_sq = local_sq + hf * hf
            cute.copy(tiled_copy, rH_tmp, tHgH, pred=pred)

    warp_sq = cute.arch.warp_reduction_sum(local_sq)
    if lane == 0:
        sWarp[warp] = warp_sq
    cute.arch.sync_threads()

    if warp == 0:
        v = sWarp[lane] if lane < NUM_WARPS else cutlass.Float32(0.0)
        row_sq = cute.arch.warp_reduction_sum(v)
        if lane == 0:
            rstd = cute.math.rsqrt(row_sq / cutlass.Float32(D) + eps)
            sWarp[0] = rstd
            mRstd[row] = rstd
    cute.arch.sync_threads()

    rstd = sWarp[0]
    for t in cutlass.range_constexpr(NUM_TILES):
        tWgW = thr_copy.partition_S(cute.local_tile(mW, (1, TILE_COLS), (0, t)))
        tYgY = thr_copy.partition_D(cute.local_tile(mY, (1, TILE_COLS), (row, t)))
        if (t + 1) * TILE_COLS <= D:
            cute.copy(tiled_copy, tWgW, rW)
            for j in cutlass.range_constexpr(VEC):
                hf = cutlass.Float32(rH_cache[t, j])
                wf = cutlass.Float32(rW[j])
                rY[j] = cutlass.BFloat16(hf * rstd * wf)
            cute.copy(tiled_copy, rY, tYgY)
        else:
            tCgC = thr_copy.partition_S(cute.local_tile(cId, (1, TILE_COLS), (row, t)))
            for j in cutlass.range_constexpr(VEC):
                pred[j] = cute.elem_less(tCgC[j], (row + 1, D))
            cute.copy(tiled_copy, tWgW, rW, pred=pred)
            for j in cutlass.range_constexpr(VEC):
                if pred[j]:
                    hf = cutlass.Float32(rH_cache[t, j])
                    wf = cutlass.Float32(rW[j])
                    rY[j] = cutlass.BFloat16(hf * rstd * wf)
            cute.copy(tiled_copy, rY, tYgY, pred=pred)


@cute.jit
def _fused_add_rmsnorm_1pass_jit(
    mX: cute.Tensor,
    mR: cute.Tensor,
    mW: cute.Tensor,
    mY: cute.Tensor,
    mH: cute.Tensor,
    mRstd: cute.Tensor,
    M: cutlass.Int32,
    D: cutlass.Int32,
    eps: cutlass.Float32,
    NUM_TILES: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16)
    thr_layout = cute.make_layout((1, BLOCK_THREADS), stride=(BLOCK_THREADS, 1))
    val_layout = cute.make_layout((1, VEC), stride=(VEC, 1))
    tiled_copy = cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)

    _fused_add_rmsnorm_1pass_kernel(
        mX, mR, mW, mY, mH, mRstd, tiled_copy, D, eps, NUM_TILES
    ).launch(grid=(M, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)


# ---------------------------------------------------------------------------
# 2. Fused RoPE Design B (CuTe Python, port of Listing #2)
# ---------------------------------------------------------------------------
@cute.kernel
def _rope_fused_kernel(
    mX: cute.Tensor,
    mCos: cute.Tensor,
    mSin: cute.Tensor,
    mOut: cute.Tensor,
    SEQ: cutlass.Int32,
    D: cutlass.Int32,
    HEAD_DIM: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    bdim, _, _ = cute.arch.block_dim()
    row, _, _ = cute.arch.block_idx()
    pos = row % SEQ
    half = HEAD_DIM // 2

    col = tid
    while col < D:
        d_in = col % HEAD_DIM
        partner = col - d_in + (d_in + half) % HEAD_DIM
        sign = cutlass.Float32(-1.0) if d_in < half else cutlass.Float32(1.0)
        x_val = cutlass.Float32(mX[row, col])
        xp_val = cutlass.Float32(mX[row, partner])
        c_val = cutlass.Float32(mCos[pos, d_in])
        s_val = cutlass.Float32(mSin[pos, d_in])
        mOut[row, col] = cutlass.BFloat16(x_val * c_val + sign * xp_val * s_val)
        col = col + bdim


@cute.jit
def _rope_fused_jit(
    mX: cute.Tensor,
    mCos: cute.Tensor,
    mSin: cute.Tensor,
    mOut: cute.Tensor,
    M: cutlass.Int32,
    SEQ: cutlass.Int32,
    D: cutlass.Int32,
    HEAD_DIM: cutlass.Constexpr[int],
):
    _rope_fused_kernel(mX, mCos, mSin, mOut, SEQ, D, HEAD_DIM).launch(
        grid=(M, 1, 1), block=(BLOCK_THREADS, 1, 1)
    )


# ---------------------------------------------------------------------------
# 3. Two-pass store_h Add + RMSNorm (CuTe Python, port of Listing #21)
# ---------------------------------------------------------------------------
@cute.kernel
def _add_rmsnorm_2pass_kernel(
    mX: cute.Tensor,
    mR: cute.Tensor,
    mW: cute.Tensor,
    mY: cute.Tensor,
    mH: cute.Tensor,
    mRstd: cute.Tensor,
    D: cutlass.Int32,
    eps: cutlass.Float32,
):
    tid, _, _ = cute.arch.thread_idx()
    bdim, _, _ = cute.arch.block_dim()
    row, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()

    smem = cutlass.memory.SmemAllocator()
    sWarp = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((NUM_WARPS,)), byte_alignment=16
    )

    # Pass 1: read x, r; round and store h; accumulate sum of h^2 in O(1) registers
    acc = cutlass.Float32(0.0)
    col = tid
    while col < D:
        hq = cutlass.BFloat16(cutlass.Float32(mX[row, col]) + cutlass.Float32(mR[row, col]))
        mH[row, col] = hq
        hf = cutlass.Float32(hq)
        acc = acc + hf * hf
        col = col + bdim

    warp_sq = cute.arch.warp_reduction_sum(acc)
    if lane == 0:
        sWarp[warp] = warp_sq
    cute.arch.sync_threads()

    if warp == 0:
        v = sWarp[lane] if lane < NUM_WARPS else cutlass.Float32(0.0)
        row_sq = cute.arch.warp_reduction_sum(v)
        if lane == 0:
            rstd = cute.math.rsqrt(row_sq / cutlass.Float32(D) + eps)
            sWarp[0] = rstd
            mRstd[row] = rstd
    cute.arch.sync_threads()

    # Pass 2: re-read stored h (store_h strategy), read w, write y
    rstd = sWarp[0]
    col = tid
    while col < D:
        hf = cutlass.Float32(mH[row, col])
        wf = cutlass.Float32(mW[col])
        mY[row, col] = cutlass.BFloat16(hf * rstd * wf)
        col = col + bdim


@cute.jit
def _add_rmsnorm_2pass_jit(
    mX: cute.Tensor,
    mR: cute.Tensor,
    mW: cute.Tensor,
    mY: cute.Tensor,
    mH: cute.Tensor,
    mRstd: cute.Tensor,
    M: cutlass.Int32,
    D: cutlass.Int32,
    eps: cutlass.Float32,
):
    _add_rmsnorm_2pass_kernel(mX, mR, mW, mY, mH, mRstd, D, eps).launch(
        grid=(M, 1, 1), block=(BLOCK_THREADS, 1, 1)
    )


# ---------------------------------------------------------------------------
# 4. Custom op + autograd bridge wrapping CuTe Python (for §4)
# ---------------------------------------------------------------------------
_CUTE_1PASS_CACHE = {}


def _get_1pass_compiled(x, r, w, y, h, rstd, eps):
    M, D = x.shape
    num_tiles = (D + TILE_COLS - 1) // TILE_COLS
    key = (M, D, num_tiles, x.dtype)
    if key not in _CUTE_1PASS_CACHE:
        w2 = w.detach().view(1, D)
        cur_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _CUTE_1PASS_CACHE[key] = cute.compile(
            _fused_add_rmsnorm_1pass_jit,
            from_dlpack(x.detach(), assumed_align=16),
            from_dlpack(r.detach(), assumed_align=16),
            from_dlpack(w2, assumed_align=16),
            from_dlpack(y.detach(), assumed_align=16),
            from_dlpack(h.detach(), assumed_align=16),
            from_dlpack(rstd.detach()),
            M,
            D,
            eps,
            num_tiles,
            cur_stream,
        )
    return _CUTE_1PASS_CACHE[key]


@torch.library.custom_op("bible::fused_add_rmsnorm_cute", mutates_args=())
def fused_add_rmsnorm_cute(
    x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.shape == r.shape and w.shape == (x.shape[1],)
    assert x.is_contiguous() and r.is_contiguous() and w.is_contiguous()
    assert x.device == r.device == w.device and x.dtype == r.dtype == w.dtype
    M, D = x.shape
    y, h = torch.empty_like(x), torch.empty_like(x)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    fn = _get_1pass_compiled(x, r, w, y, h, rstd, eps)
    w2 = w.detach().view(1, D)
    cur_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        from_dlpack(x.detach(), assumed_align=16),
        from_dlpack(r.detach(), assumed_align=16),
        from_dlpack(w2, assumed_align=16),
        from_dlpack(y.detach(), assumed_align=16),
        from_dlpack(h.detach(), assumed_align=16),
        from_dlpack(rstd.detach()),
        M,
        D,
        eps,
        cur_stream,
    )
    return y, h, rstd


@fused_add_rmsnorm_cute.register_fake
def _(x, r, w, eps):
    return (
        torch.empty_like(x),
        torch.empty_like(x),
        x.new_empty(x.shape[0], dtype=torch.float32),
    )


class FusedAddRMSNormCute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, w, eps=1e-6):
        y, h, rstd = fused_add_rmsnorm_cute(x, r, w, eps)
        ctx.save_for_backward(h, rstd, w)
        return y, h

    @staticmethod
    @once_differentiable
    def backward(ctx, gy, gh):
        h, rstd, w = ctx.saved_tensors
        D = h.shape[-1]
        hf, gyf = h.float(), gy.float()
        gw_ = gyf * w.float()
        dot = (gw_ * hf).sum(-1, keepdim=True)
        dh = rstd[:, None] * gw_ - rstd[:, None] ** 3 * hf * dot / D
        if gh is not None:
            dh = dh + gh.float()
        dw = (gyf * hf * rstd[:, None]).sum(0)
        return dh.to(h.dtype), dh.to(h.dtype), dw.to(w.dtype), None


# ---------------------------------------------------------------------------
# Reference & Benchmark Harness
# ---------------------------------------------------------------------------
def rmsnorm_ref64(x, r, w, eps=1e-6):
    h = x.double() + r.double()
    rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    y = h * rstd * w.double()
    return y, h, rstd.squeeze(-1)


def rope_ref64(x, cos, sin, seq, head_dim):
    M, D = x.shape
    B = M // seq
    n_heads = D // head_dim
    xh = x.double().view(B, seq, n_heads, head_dim)
    half = head_dim // 2
    rot = torch.cat([-xh[..., half:], xh[..., :half]], dim=-1)
    c = cos.double().view(1, seq, 1, head_dim)
    s = sin.double().view(1, seq, 1, head_dim)
    return (xh * c + rot * s).view(M, D)


def bench_us(fn, warmup=10, trials=11, reps=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    means = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        means.append(s.elapsed_time(e) * 1000.0 / reps)
    return statistics.median(means), min(means), max(means)


def main():
    props = torch.cuda.get_device_properties(0)
    print(f"# device: {props.name} cc ({props.major}, {props.minor})")
    print(f"# torch {torch.__version__} cuda {torch.version.cuda} cutlass {cutlass.__version__}")
    print("# timing: warmup=10 trials=11 reps/trial=20 (cuda events, synchronize before/after)")
    torch.manual_seed(0)
    eps = 1e-6

    print("\n== 1. CuTe Python single-pass fused_add_rmsnorm (BF16) ==")
    for M, D in [(4096, 4096), (8192, 8192), (7, 5000)]:
        x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        r = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        y, h = torch.empty_like(x), torch.empty_like(x)
        rstd = torch.empty(M, device="cuda", dtype=torch.float32)
        fn = _get_1pass_compiled(x, r, w, y, h, rstd, eps)
        w2 = w.view(1, D)
        cur_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        mx, mr, mw, my, mh, mrstd = (
            from_dlpack(x, assumed_align=16),
            from_dlpack(r, assumed_align=16),
            from_dlpack(w2, assumed_align=16),
            from_dlpack(y, assumed_align=16),
            from_dlpack(h, assumed_align=16),
            from_dlpack(rstd),
        )
        fn(mx, mr, mw, my, mh, mrstd, M, D, eps, cur_stream)
        torch.cuda.synchronize()
        ref_y, ref_h, _ = rmsnorm_ref64(x, r, w, eps)
        err_y = (y.double() - ref_y).abs().max().item()
        err_h = (h.double() - ref_h).abs().max().item()
        assert err_y < 1.5e-1 and err_h < 5e-2, f"1-pass accuracy failed: {err_y}, {err_h}"
        if M >= 4096:
            med, mn, mx_t = bench_us(lambda: fn(mx, mr, mw, my, mh, mrstd, M, D, eps, cur_stream))
            bytes_moved = (4 * M * D + D) * 2 + M * 4
            bw = bytes_moved / (med * 1e-6) / 1e9
            print(
                f"M={M} D={D}: max_abs_err y={err_y:.3e} h={err_h:.3e} | "
                f"median {med:7.2f} us [{mn:6.2f}, {mx_t:6.2f}] -> {bw:6.1f} GB/s ({bytes_moved/1e6:.1f} MB, {bytes_moved/(1024**2):.1f} MiB)"
            )
        else:
            print(f"[PASS] tail shape M={M} D={D}: max_abs_err y={err_y:.3e} h={err_h:.3e}")

    print("\n== 2. CuTe Python fused RoPE Design B (BF16) ==")
    B, SEQ, D, HEAD_DIM = 16, 512, 4096, 128
    M_rope = B * SEQ
    x_r = torch.randn(M_rope, D, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(SEQ, HEAD_DIM, device="cuda", dtype=torch.float32)
    cos_r = torch.cos(ang).to(torch.bfloat16).contiguous()
    sin_r = torch.sin(ang).to(torch.bfloat16).contiguous()
    out_r = torch.empty_like(x_r)
    rope_fn = cute.compile(
        _rope_fused_jit,
        from_dlpack(x_r),
        from_dlpack(cos_r),
        from_dlpack(sin_r),
        from_dlpack(out_r),
        M_rope,
        SEQ,
        D,
        HEAD_DIM,
    )
    mxr, mcos, msin, moutr = from_dlpack(x_r), from_dlpack(cos_r), from_dlpack(sin_r), from_dlpack(out_r)
    rope_fn(mxr, mcos, msin, moutr, M_rope, SEQ, D)
    torch.cuda.synchronize()
    ref_rope = rope_ref64(x_r, cos_r, sin_r, SEQ, HEAD_DIM)
    err_rope = (out_r.double() - ref_rope).abs().max().item()
    assert err_rope < 5e-2, f"RoPE accuracy failed: {err_rope}"
    med, mn, mx_t = bench_us(lambda: rope_fn(mxr, mcos, msin, moutr, M_rope, SEQ, D))
    bytes_rope = (2 * M_rope * D + 2 * SEQ * HEAD_DIM) * 2
    bw_rope = bytes_rope / (med * 1e-6) / 1e9
    print(
        f"B={B} SEQ={SEQ} D={D} HEAD_DIM={HEAD_DIM}: max_abs_err={err_rope:.3e} | "
        f"median {med:7.2f} us [{mn:6.2f}, {mx_t:6.2f}] -> {bw_rope:6.1f} GB/s ({bytes_rope/1e6:.1f} MB, {bytes_rope/(1024**2):.1f} MiB)"
    )

    print("\n== 3. CuTe Python two-pass store_h Add + RMSNorm (BF16, D=32768 & tail D=5000) ==")
    for M, D in [(8, 5000), (8192, 32768)]:
        x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        r = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        y, h = torch.empty_like(x), torch.empty_like(x)
        rstd = torch.empty(M, device="cuda", dtype=torch.float32)
        fn2 = cute.compile(
            _add_rmsnorm_2pass_jit,
            from_dlpack(x),
            from_dlpack(r),
            from_dlpack(w),
            from_dlpack(y),
            from_dlpack(h),
            from_dlpack(rstd),
            M,
            D,
            eps,
        )
        mx, mr, mw, my, mh, mrstd = (
            from_dlpack(x),
            from_dlpack(r),
            from_dlpack(w),
            from_dlpack(y),
            from_dlpack(h),
            from_dlpack(rstd),
        )
        fn2(mx, mr, mw, my, mh, mrstd, M, D, eps)
        torch.cuda.synchronize()
        ref_y, ref_h, _ = rmsnorm_ref64(x, r, w, eps)
        err_y = (y.double() - ref_y).abs().max().item()
        err_h = (h.double() - ref_h).abs().max().item()
        assert err_y < 1.5e-1 and err_h < 5e-2, f"2-pass accuracy failed: {err_y}, {err_h}"
        if M >= 4096:
            med, mn, mx_t = bench_us(lambda: fn2(mx, mr, mw, my, mh, mrstd, M, D, eps))
            bytes_2p = (5 * M * D + D) * 2 + M * 4
            bw_2p = bytes_2p / (med * 1e-6) / 1e9
            print(
                f"M={M} D={D}: max_abs_err y={err_y:.3e} h={err_h:.3e} | "
                f"median {med:7.2f} us [{mn:6.2f}, {mx_t:6.2f}] -> {bw_2p:6.1f} GB/s ({bytes_2p/1e6:.1f} MB, {bytes_2p/(1024**2):.1f} MiB)"
            )
        else:
            print(f"[PASS] 2-pass tail M={M} D={D}: max_abs_err y={err_y:.3e} h={err_h:.3e}")

    print("\n== 4. CuTe Python custom_op + autograd + torch.compile(fullgraph=True) ==")
    M, D = 256, 1024
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(M, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    @torch.compile(fullgraph=True)
    def compiled_fwd(x_, r_, w_):
        y_, h_, _ = fused_add_rmsnorm_cute(x_, r_, w_, eps)
        return y_, h_

    yc, hc = compiled_fwd(x.detach(), r.detach(), w.detach())
    ref_y, _, _ = rmsnorm_ref64(x.detach(), r.detach(), w.detach(), eps)
    err_c = (yc.double() - ref_y).abs().max().item()
    assert err_c < 1e-1
    print(f"[PASS] custom_op inside torch.compile(fullgraph=True) M={M} D={D}: max|y-ref64|={err_c:.3e}")

    # Backward check
    gy = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    gh = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    y_ag, h_ag = FusedAddRMSNormCute.apply(x, r, w, eps)
    (y_ag * gy + h_ag * gh).sum().backward()

    x64 = x.detach().double().requires_grad_(True)
    r64 = r.detach().double().requires_grad_(True)
    w64 = w.detach().double().requires_grad_(True)
    y64, h64, _ = rmsnorm_ref64(x64, r64, w64, eps)
    (y64 * gy.double() + h64 * gh.double()).sum().backward()
    for name, got, ref in [("dx", x.grad, x64.grad), ("dr", r.grad, r64.grad), ("dw", w.grad, w64.grad)]:
        rel = (got.double() - ref).norm() / ref.norm()
        assert rel.item() < 2e-2, f"{name} rel err too high: {rel.item()}"
        print(f"[PASS] autograd backward {name}: rel_err={rel.item():.3e}")

    print("\n== 5. Single-GPU torch.cuda.CUDAGraph capture on launch-bound decode (M=1, D=4096, 8 chains) ==")
    M_dec, D_dec, N_CHAINS = 1, 4096, 8
    xs_d = [torch.randn(M_dec, D_dec, device="cuda", dtype=torch.bfloat16) for _ in range(N_CHAINS)]
    rs_d = [torch.randn(M_dec, D_dec, device="cuda", dtype=torch.bfloat16) for _ in range(N_CHAINS)]
    ws_d = [torch.randn(D_dec, device="cuda", dtype=torch.bfloat16) for _ in range(N_CHAINS)]
    ys_d = [torch.empty_like(xs_d[0]) for _ in range(N_CHAINS)]
    hs_d = [torch.empty_like(xs_d[0]) for _ in range(N_CHAINS)]
    rstds_d = [torch.empty(M_dec, device="cuda", dtype=torch.float32) for _ in range(N_CHAINS)]
    fn_dec = _get_1pass_compiled(xs_d[0], rs_d[0], ws_d[0], ys_d[0], hs_d[0], rstds_d[0], eps)
    dl_args = [
        (
            from_dlpack(xs_d[i], assumed_align=16),
            from_dlpack(rs_d[i], assumed_align=16),
            from_dlpack(ws_d[i].view(1, D_dec), assumed_align=16),
            from_dlpack(ys_d[i], assumed_align=16),
            from_dlpack(hs_d[i], assumed_align=16),
            from_dlpack(rstds_d[i]),
        )
        for i in range(N_CHAINS)
    ]

    def run_eager_decode():
        for i in range(N_CHAINS):
            h_ = xs_d[i] + rs_d[i]
            ms_ = h_.float().pow(2).mean(dim=-1, keepdim=True)
            y_ = (h_.float() * torch.rsqrt(ms_ + eps) * ws_d[i].float()).to(torch.bfloat16)
            ys_d[i].copy_(y_)
            hs_d[i].copy_(h_)

    def run_cute_decode():
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        for mx_, mr_, mw_, my_, mh_, mrstd_ in dl_args:
            fn_dec(mx_, mr_, mw_, my_, mh_, mrstd_, M_dec, D_dec, eps, st)

    # Warm up on a side stream, then capture into a single-GPU CUDAGraph
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        for _ in range(5):
            run_cute_decode()
    torch.cuda.current_stream().wait_stream(s_cap)
    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        run_cute_decode()

    for i in range(N_CHAINS):
        ys_d[i].zero_()
        hs_d[i].zero_()
    g_dec.replay()
    torch.cuda.synchronize()
    for i in range(N_CHAINS):
        ref_yd, ref_hd, _ = rmsnorm_ref64(xs_d[i], rs_d[i], ws_d[i], eps)
        assert (ys_d[i].double() - ref_yd).abs().max().item() < 1e-1
        assert (hs_d[i].double() - ref_hd).abs().max().item() < 5e-2

    t_eager_d = bench_us(run_eager_decode)
    t_cute_d = bench_us(run_cute_decode)
    t_graph_d = bench_us(g_dec.replay)
    print(
        f"8x (M={M_dec}, D={D_dec}) decode chains: "
        f"unfused eager {t_eager_d[0]:6.2f} us [{t_eager_d[1]:5.2f}, {t_eager_d[2]:5.2f}] | "
        f"CuTe fused {t_cute_d[0]:5.2f} us [{t_cute_d[1]:5.2f}, {t_cute_d[2]:5.2f}] ({t_eager_d[0]/t_cute_d[0]:.2f}x) | "
        f"CuTe + CUDAGraph {t_graph_d[0]:5.2f} us [{t_graph_d[1]:5.2f}, {t_graph_d[2]:5.2f}] ({t_cute_d[0]/t_graph_d[0]:.2f}x vs fused, {t_eager_d[0]/t_graph_d[0]:.1f}x vs eager)"
    )

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
