"""Rotate pairs of features with one shared table of sine and cosine coefficients."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

BLOCK_THREADS = 256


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


def main():
    torch.manual_seed(0)
    B, SEQ, D, HEAD_DIM = 16, 512, 4096, 128
    M_rope = B * SEQ
    x_r = torch.randn(M_rope, D, device="cuda", dtype=torch.bfloat16)
    # The two coordinates of a pair rotate by the same angle.
    position = torch.arange(SEQ, device="cuda", dtype=torch.float32)
    pair = torch.arange(HEAD_DIM // 2, device="cuda", dtype=torch.float32)
    freq = 10000.0 ** (-2 * pair / HEAD_DIM)
    ang = torch.outer(position, freq).repeat(1, 2)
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
    print(f"RoPE for {M_rope} rows, maximum absolute error {err_rope:.5g}")


if __name__ == "__main__":
    main()
