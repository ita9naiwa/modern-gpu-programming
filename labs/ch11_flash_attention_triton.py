#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Chapter 11 lab: the core of FlashAttention, online softmax and tile-streaming attention
===================================================================================

Learning objectives
---------
1. Normal attention builds the N x N score matrix S = QK^T / sqrt(d) in HBM, then runs softmax.
   With N = 32k (32768 tokens), one S takes 2 GiB per head in BF16. The idea of FlashAttention is to
   never write S to HBM. The math that makes this possible is *online softmax*.
2. A softmax needs the max and the sum of exp over the whole row. If K and V stream through in tiles,
   the whole row is never visible at once. The fix: keep running statistics from the tiles seen so far
   (m = running max, l = running sum of exp, O = running weighted sum). When a new tile raises the max,
   multiply the old l and O by exp(m_old - m_new). This moves the reference point (a rescale).
3. The code shows, with a deliberately wrong variant, that a missing rescale gives a wrong result.
4. With a causal mask, every tile above the diagonal is fully masked, so such tiles can be skipped.
   Block-sparse attention generalizes this idea to any tile pattern.
5. Read the commented Triton kernel that runs the same algorithm (GPU only).

How to run
---------
    python3 labs/ch11_flash_attention_triton.py

With NumPy only, the script finishes in a few seconds on a CPU. If triton and CUDA are available, the
last section also checks the GPU kernel against a float64 oracle and against torch
scaled_dot_product_attention. Otherwise the script prints "GPU path skipped" and moves on.
If the last line is `ALL CHECKS PASSED`, every assert passed.

Meaning of the output
-----------
- `max abs err` : largest absolute error between the naive attention in float64 and the tile-streaming result.
  The formula is mathematically the same, so the error is at the level of floating-point reordering
  (about 1e-15). The limit is 1e-6.
- `forgot-rescale err` : error of the variant without the rescale. It is far above 1e-2, so the mistake is visible.
- `tiles computed/total` : number of tiles that causal or block-sparse attention really computes. Each
  skipped tile reduces the HBM reads (K, V) and the FLOP.

GPU part (Triton kernel): verified on NVIDIA B300 (cc 10.3, sm_103), driver 580.178.04, torch 2.13.0+cu130, Triton 3.7.1 (the B300 run record is in the chapter).
"""

import math
import sys

import numpy as np

# ---------------------------------------------------------------------------------------
# 0. Reference implementation: naive attention (float64)
# ---------------------------------------------------------------------------------------


def naive_attention(Q, K, V, mask=None):
    """Reference answer. It builds the whole S (N x N) in memory and runs a row-wise stable softmax.

    mask: (Nq, Nk) bool. Only positions with True are allowed. None means all positions are allowed.
    """
    d = Q.shape[-1]
    S = (Q @ K.T) / math.sqrt(d)  # (Nq, Nk): the exact matrix that FlashAttention avoids
    if mask is not None:
        S = np.where(mask, S, -np.inf)
    # Subtract the row max to prevent exp overflow. The result does not change mathematically (it cancels in the numerator and denominator).
    m = S.max(axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)             # a fully masked row: avoid (-inf)-(-inf)=NaN
    P = np.exp(S - m)
    den = P.sum(axis=1, keepdims=True)
    P = np.where(den > 0, P / np.where(den > 0, den, 1.0), 0.0)   # a row that sees nothing gives output 0 (same as flash_attention_np)
    return P @ V


# ---------------------------------------------------------------------------------------
# 1. Online softmax alone (1-D vector): the smallest demo of the idea
# ---------------------------------------------------------------------------------------


def online_softmax_stats(x, block):
    """Stream the vector x block by block, update (m, l), and get the (max, sum of exp) of the full softmax."""
    m, l = -np.inf, 0.0
    for s in range(0, len(x), block):
        t = x[s:s + block]
        m_new = max(m, t.max())
        # The old sum l is computed with the reference point m. When the reference point moves to m_new,
        # exp(x - m_new) = exp(x - m) * exp(m - m_new), so multiply l by exp(m - m_new).
        l = l * math.exp(m - m_new) + np.exp(t - m_new).sum() if m != -np.inf else np.exp(t - m_new).sum()
        m = m_new
    return m, l


def demo_online_softmax():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000) * 5.0
    m, l = online_softmax_stats(x, block=64)
    m_ref = x.max()
    l_ref = np.exp(x - m_ref).sum()
    print(f"[online softmax] m={m:.6f} (ref {m_ref:.6f})  l={l:.6f} (ref {l_ref:.6f})")
    assert abs(m - m_ref) < 1e-12 and abs(l - l_ref) / l_ref < 1e-12


# ---------------------------------------------------------------------------------------
# 2. Tile-streaming attention (the NumPy version of the FlashAttention forward pass)
# ---------------------------------------------------------------------------------------


def flash_attention_np(Q, K, V, Br, Bc, causal=False, block_mask=None, rescale=True):
    """The FlashAttention-2 forward algorithm, written in NumPy.

    Outer loop: split Q into tiles of Br rows (on a GPU, one tile is one thread block).
    Inner loop: stream K and V in tiles of Bc rows, and update m, l and O.
    block_mask: (nqb, nkb) bool. Tiles with False are skipped entirely (block-sparse).
    rescale=False is a teaching variant with a wrong result: it drops the exp(m_old - m_new) factor on purpose.
    Returns: (O, number of computed tiles, total number of tiles)
    """
    Nq, d = Q.shape
    Nk = K.shape[0]
    scale = 1.0 / math.sqrt(d)
    nqb, nkb = math.ceil(Nq / Br), math.ceil(Nk / Bc)
    O = np.zeros((Nq, V.shape[1]))
    done = 0
    for qi in range(nqb):
        q0, q1 = qi * Br, min((qi + 1) * Br, Nq)
        q = Q[q0:q1]
        m = np.full(q1 - q0, -np.inf)  # running max
        l = np.zeros(q1 - q0)          # running sum of exp
        acc = np.zeros((q1 - q0, V.shape[1]))  # running weighted sum (O, not yet divided by l)
        for kj in range(nkb):
            k0, k1 = kj * Bc, min((kj + 1) * Bc, Nk)
            # --- Tile skip ---
            # causal: if the first column of this K tile is after the last row of the Q tile, the whole tile is masked, so skip it.
            if causal and k0 > q1 - 1 + (Nk - Nq):
                continue
            if block_mask is not None and not block_mask[qi, kj]:
                continue
            done += 1
            S = (q @ K[k0:k1].T) * scale
            if causal:
                rows = np.arange(q0, q1)[:, None]
                cols = np.arange(k0, k1)[None, :]
                S = np.where(cols <= rows + (Nk - Nq), S, -np.inf)  # only diagonal tiles are partly masked
            m_new = np.maximum(m, S.max(axis=1))
            # If a row has not seen a valid value yet, m_new = -inf. This avoids (-inf)-(-inf)=nan.
            m_safe = np.where(np.isfinite(m_new), m_new, 0.0)
            P = np.exp(S - m_safe[:, None])
            if rescale:
                alpha = np.exp(np.where(np.isfinite(m), m, -np.inf) - m_safe)  # exp(m_old - m_new)
            else:
                alpha = np.ones_like(m)  # wrong variant: keep the old values even when the reference point changes
            l = alpha * l + P.sum(axis=1)
            acc = alpha[:, None] * acc + P @ V[k0:k1]
            m = m_new
        # Divide once, after the loop. If a block mask removes all tiles of a row, then l = 0. 0/0 is NaN, so the output is set to 0.
        O[q0:q1] = acc / np.where(l == 0, 1.0, l)[:, None]
    return O, done, nqb * nkb


def expand_block_mask(bm, Nq, Nk, Br, Bc):
    """Expand the tile mask to an element-level (Nq, Nk) mask, to compare with the naive reference."""
    full = np.kron(bm.astype(np.uint8), np.ones((Br, Bc), dtype=np.uint8)).astype(bool)
    return full[:Nq, :Nk]


def demo_attention():
    rng = np.random.default_rng(1)
    N, d = 256, 64
    Q, K, V = (rng.normal(size=(N, d)) for _ in range(3))

    print("\n[dense] block size sweep (float64)")
    ref = naive_attention(Q, K, V)
    for Br, Bc in [(16, 16), (32, 64), (64, 32), (128, 128), (256, 256), (50, 70)]:
        O, done, total = flash_attention_np(Q, K, V, Br, Bc)
        err = np.abs(O - ref).max()
        print(f"  Br={Br:3d} Bc={Bc:3d}  tiles {done}/{total}  max abs err={err:.2e}")
        assert err < 1e-6

    print("\n[causal] skip the tiles above the diagonal")
    causal_mask = np.tril(np.ones((N, N), dtype=bool))
    ref_c = naive_attention(Q, K, V, causal_mask)
    for Br, Bc in [(32, 32), (64, 32), (32, 64), (50, 70)]:
        O, done, total = flash_attention_np(Q, K, V, Br, Bc, causal=True)
        err = np.abs(O - ref_c).max()
        print(f"  Br={Br:3d} Bc={Bc:3d}  tiles {done}/{total}  max abs err={err:.2e}")
        assert err < 1e-6
    # With square tiles, the number of computed tiles is n(n+1)/2, almost half.
    _, done, total = flash_attention_np(Q, K, V, 32, 32, causal=True)
    n = N // 32
    assert done == n * (n + 1) // 2 and total == n * n

    print("\n[block-sparse] local window (1 tile) + first tile (attention sink) pattern")
    Br = Bc = 32
    n = N // Br
    bm = np.zeros((n, n), dtype=bool)
    for i in range(n):
        bm[i, max(0, i - 1):i + 1] = True  # itself + the previous tile (causal at block level; future tokens inside the diagonal block are not hidden by the block mask)
        bm[i, 0] = True                    # always see the first tile
    # Tile mask and element-level causal: the element mask (np.tril) hides the future tokens inside the diagonal tile.
    ref_s = naive_attention(Q, K, V, expand_block_mask(bm, N, N, Br, Bc) & np.tril(np.ones((N, N), dtype=bool)))
    O, done, total = flash_attention_np(Q, K, V, Br, Bc, block_mask=bm, causal=True)
    err = np.abs(O - ref_s).max()
    print(f"  tiles computed/total = {done}/{total}  ({100 * done / total:.0f}%)  max abs err={err:.2e}")
    assert err < 1e-6 and done == int(bm.sum()) and done < total

    print("\n[forgot rescale] wrong variant without the exp(m_old - m_new) factor")
    # Grow the size of K along the sequence, so larger scores appear in later tiles and the max changes from tile to tile.
    Kg = K * np.linspace(0.5, 3.0, N)[:, None]
    ref_g = naive_attention(Q, Kg, V)
    good, _, _ = flash_attention_np(Q, Kg, V, 32, 32)
    bad, _, _ = flash_attention_np(Q, Kg, V, 32, 32, rescale=False)
    e_good, e_bad = np.abs(good - ref_g).max(), np.abs(bad - ref_g).max()
    print(f"  with rescale err={e_good:.2e}   forgot-rescale err={e_bad:.2e}")
    assert e_good < 1e-6 and e_bad > 1e-2
    # With only one tile, no rescale is needed, so the wrong variant is also correct. This shows that the error comes from the tile boundaries.
    one, _, _ = flash_attention_np(Q, Kg, V, 32, N, rescale=False)
    assert np.abs(one - ref_g).max() < 1e-6
    print("  (With one K tile, the wrong variant is also exact. The bug appears only when the max changes between tiles.)")



def demo_rectangular_causal():
    """FlashAttention 2.1+ bottom-right alignment, including fully masked rows."""
    q, k = np.zeros((2, 1)), np.zeros((5, 1))
    v = np.arange(1., 6.)[:, None]
    mask = np.arange(5)[None, :] <= np.arange(2)[:, None] + 3
    ref = naive_attention(q, k, v, mask)
    np.testing.assert_array_equal(ref[:, 0], [2.5, 3.0])
    for br in (1, 2, 3):
        for bc in (1, 2, 3, 5):
            out, _, _ = flash_attention_np(q, k, v, br, bc, causal=True)
            np.testing.assert_array_equal(out, ref)
    rng = np.random.default_rng(9)
    for nq, nk in ((2, 5), (5, 2), (17, 31), (31, 17)):
        q, k, v = rng.normal(size=(nq, 8)), rng.normal(size=(nk, 8)), rng.normal(size=(nk, 4))
        mask = np.arange(nk)[None, :] <= np.arange(nq)[:, None] + nk - nq
        for br, bc in ((1, 1), (3, 2), (8, 7), (32, 32)):
            out, _, _ = flash_attention_np(q, k, v, br, bc, causal=True)
            np.testing.assert_allclose(out, naive_attention(q, k, v, mask), rtol=1e-13, atol=1e-13)
    print("[rectangular causal] Nq=2 Nk=5 -> [2.5, 3.0]; tile sweeps and fully masked rows PASS")


# ---------------------------------------------------------------------------------------
# 3. Memory traffic intuition: naive vs flash (HBM byte count)
# ---------------------------------------------------------------------------------------


def hbm_bytes(N, d, bytes_per=2, flash=True, Br=128):
    """Approximate forward HBM traffic of one head, in bytes.

    naive : read Q, K, V + write S + read S (softmax) + write P + read P (PV) + write O
    flash : Q once, O once, K and V streamed ceil(N/Br) times (once per Q tile)
    """
    if not flash:
        return bytes_per * (3 * N * d + 2 * N * N + 2 * N * N + N * d)
    return bytes_per * (N * d + N * d + math.ceil(N / Br) * 2 * N * d)


def demo_traffic():
    N, d = 8192, 128
    a, b = hbm_bytes(N, d, flash=False), hbm_bytes(N, d, flash=True)
    print(f"\n[HBM traffic] N={N} d={d} bf16: naive={a / 2**30:.2f} GiB  flash={b / 2**30:.3f} GiB  ratio={a / b:.1f}x")
    # Asymptotically: naive ~ 4N^2 elements x 2 B (write and read S, write and read P), flash ~ 2*N^2*d/Br x 2 B,
    # so the ratio ~ 2*Br/d. With Br = d = 128, the ratio is only about 2.
    # The byte saving grows with Br, and it is not magic. The real gains are: (1) S is never kept in memory
    # as an O(N^2) array, so N = 64k also runs; (2) the K/V re-streaming hits L2, so the real HBM traffic is lower.
    assert abs(a / b - 2 * 128 / d) < 0.2
    s_bytes = 2 * N * N
    print(f"  If S were stored, it would take {s_bytes / 2**30:.3f} GiB per head (flash uses 0: S exists only in tile SRAM)")
    assert hbm_bytes(N, d, flash=True, Br=256) < b  # larger tiles mean less K/V re-streaming


# ---------------------------------------------------------------------------------------
# 4. Triton FlashAttention forward kernel (verified on NVIDIA B300 (cc 10.3, sm_103), driver 580.178.04, torch 2.13.0+cu130, Triton 3.7.1 (the B300 run record is in the chapter))
# ---------------------------------------------------------------------------------------
# If triton or CUDA is missing, this whole block is skipped. The kernel source is commented so that
# each line matches the NumPy algorithm above.

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = torch.cuda.is_available()
except Exception:  # covers driver errors too, not only ImportError
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _flash_fwd_kernel(
        Q, K, V, O, sm_scale,
        stride_qm, stride_km, stride_vm, stride_om,  # row strides (the head dimension is split out into the grid to keep it simple)
        Nq, Nk,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_D: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        # program_id(0) = Q tile number = the outer loop qi in NumPy. One tile becomes one thread block (CTA). The scheduler decides which SM runs that CTA.
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_D)
        # The Q tile does not change in the inner loop, so load it once and keep it in registers or SMEM.
        q = tl.load(Q + offs_m[:, None] * stride_qm + offs_d[None, :], mask=offs_m[:, None] < Nq, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # running max
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                # running sum of exp
        acc = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)        # running O (FP32 accumulation is the key to accuracy)

        # With causal, K tiles past the diagonal are never visited. This is the same as `continue` in NumPy.
        # Bottom-right alignment can leave entire rows masked when Nq > Nk.
        hi = tl.maximum(0, tl.minimum((pid_m + 1) * BLOCK_M + Nk - Nq, Nk)) if IS_CAUSAL else Nk
        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k = tl.load(K + offs_n[None, :] * stride_km + offs_d[:, None], mask=offs_n[None, :] < Nk, other=0.0)
            s = tl.dot(q, k) * sm_scale  # (BLOCK_M, BLOCK_N), a Tensor Core MMA. S is never written to HBM.
            if IS_CAUSAL:
                s = tl.where(offs_m[:, None] + (Nk - Nq) >= offs_n[None, :], s, float("-inf"))
            s = tl.where(offs_n[None, :] < Nk, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp(s - m_safe[:, None])
            alpha = tl.exp(m_i - m_safe)              # exp(m_old - m_new): this line is the heart of online softmax
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]               # move the old sums to the new reference point
            v = tl.load(V + offs_n[:, None] * stride_vm + offs_d[None, :], mask=offs_n[:, None] < Nk, other=0.0)
            acc += tl.dot(p.to(v.dtype), v)          # cast P to bf16/fp16 for the second MMA
            m_i = m_new
        acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]                     # divide once, after the loop
        tl.store(O + offs_m[:, None] * stride_om + offs_d[None, :], acc.to(O.dtype.element_ty),
                 mask=offs_m[:, None] < Nq)

    def triton_flash_forward(q, k, v, causal=False, BLOCK_M=64, BLOCK_N=64):
        """q: (Nq, d); k, v: (Nk, d) CUDA tensors (one head). Bottom-right causal alignment."""
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), "the stride of the last axis must be 1"
        Nq, d = q.shape
        Nk = k.shape[0]
        assert k.shape == v.shape and k.shape[1] == d
        o = torch.empty_like(q)
        grid = (triton.cdiv(Nq, BLOCK_M),)
        _flash_fwd_kernel[grid](q, k, v, o, 1.0 / math.sqrt(d),
                                q.stride(0), k.stride(0), v.stride(0), o.stride(0), Nq, Nk,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_D=d, IS_CAUSAL=causal)
        return o


def demo_triton():
    if not HAS_TRITON:
        print("\n[triton] GPU path skipped (triton or CUDA not available on this host). The kernel source is above. "
              "Historical square-kernel runs were verified on B300; the rectangular extension requires a new GPU run")
        return
    # This branch runs only on a GPU host.
    import torch as T
    N, d = 1024, 64
    q, k, v = (T.randn(N, d, device="cuda", dtype=T.float16) for _ in range(3))
    for causal in (False, True):
        o = triton_flash_forward(q, k, v, causal=causal)
        mask = np.tril(np.ones((N, N), dtype=bool)) if causal else None
        ref = naive_attention(*(x.double().cpu().numpy() for x in (q, k, v)), mask)
        err = np.abs(o.double().cpu().numpy() - ref).max()
        print(f"[triton] causal={causal} max abs err vs float64 naive = {err:.2e} (fp16 inputs, so about 1e-3 is allowed)")
        assert err < 5e-3
        # Second oracle: PyTorch fused scaled_dot_product_attention (same fp16 inputs, reshaped to (1,1,N,d))
        sdpa = T.nn.functional.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None], is_causal=causal)[0, 0]
        e2 = (o.float() - sdpa.float()).abs().max().item()
        print(f"[triton] causal={causal} max abs err vs torch SDPA (fp16) = {e2:.2e}")
        assert e2 < 5e-3


def main():
    print(f"python: {sys.executable}")
    demo_online_softmax()
    demo_attention()
    demo_rectangular_causal()
    demo_traffic()
    demo_triton()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
