#!/usr/bin/env python3
"""Compare tiled attention with a full softmax in NumPy.

Run python3 exercises/models/ch11.py. Each new maximum rescales the running sum
and weighted values by exp(m_old - m_new). Watch the error when that step
is omitted. The rectangular causal checks align the last query with the
last key and expect zeros for fully masked rows.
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


def main():
    print(f"python: {sys.executable}")
    demo_online_softmax()
    demo_attention()
    demo_rectangular_causal()
    demo_traffic()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
