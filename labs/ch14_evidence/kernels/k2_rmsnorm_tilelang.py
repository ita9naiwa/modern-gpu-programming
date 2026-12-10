# origin: written for this book, adapted from the official TileLang example examples/norm/rms_norm.py
#         (https://github.com/tile-ai/tilelang/blob/main/examples/norm/rms_norm.py) with a residual add, bf16 and a saved h
import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import torch, tilelang, tilelang.language as T
import b300lib as L

@tilelang.jit
def add_rmsnorm(X, R, W, blk_m, eps):
    M, N = T.const("M, N")
    dt = T.bfloat16
    X: T.Tensor((M, N), dt)
    R: T.Tensor((M, N), dt)
    W: T.Tensor((N,), dt)
    Y = T.empty((M, N), dt)
    H = T.empty((M, N), dt)
    with T.Kernel(T.ceildiv(M, blk_m), threads=256) as bx:
        h_frag = T.alloc_fragment((blk_m, N), dt)
        r_frag = T.alloc_fragment((blk_m, N), dt)
        sq = T.alloc_fragment((blk_m, N), T.float32)
        ssum = T.alloc_fragment((blk_m,), T.float32)
        T.copy(X[bx * blk_m : (bx + 1) * blk_m, :], h_frag)
        T.copy(R[bx * blk_m : (bx + 1) * blk_m, :], r_frag)
        for i, j in T.Parallel(blk_m, N):
            h_frag[i, j] = h_frag[i, j] + r_frag[i, j]            # h in bf16
            sq[i, j] = T.cast(h_frag[i, j], T.float32) * T.cast(h_frag[i, j], T.float32)
        T.reduce_sum(sq, ssum, dim=1)
        for i in T.Parallel(blk_m):
            ssum[i] = T.rsqrt(ssum[i] / N + eps)
        T.copy(h_frag, H[bx * blk_m : (bx + 1) * blk_m, :])
        for i, j in T.Parallel(blk_m, N):
            r_frag[i, j] = T.cast(T.cast(h_frag[i, j], T.float32) * ssum[i] * T.cast(W[j], T.float32), dt)
        T.copy(r_frag, Y[bx * blk_m : (bx + 1) * blk_m, :])
    return Y, H

def fused(x, r, w, eps=1e-6):
    return add_rmsnorm(x, r, w, 1, eps)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="full"); a = ap.parse_args()
    L.rmsnorm_report("k2_rmsnorm_tilelang", fused, 4096, 4096, ncu_once=(a.mode == "once"))
    # lowest levels TileLang gives: generated CUDA C++ source; PTX/cubin from the compiled kernel
    x, r, w = L.rmsnorm_inputs(4096, 4096)
    k = add_rmsnorm.compile(M=4096, N=4096, blk_m=1, eps=1e-6) if hasattr(add_rmsnorm, "compile") else None
    try:
        L.save_text("k2_rmsnorm_tilelang", "cu", k.get_kernel_source(), sub="ir")
    except Exception as e:
        print("get_kernel_source failed:", repr(e))
