"""One causal query in NumPy. Compare immediate and delayed rescaling.

Run python3 kernels/fa4/reference.py, then try --score 9 or --width 256.
The calculation uses FP64. No GPU or FlashAttention package is needed.
"""

import argparse
from math import log, log2

import numpy as np


def probe(score=5):
    """Keep only the nonzero feature of head 0 in the GPU probe."""
    q = np.array([[8.]])
    k = np.full((131, 1), -64.)
    v = np.zeros_like(k)
    k[[128, 129, 0, 1, 130], 0] = [1, 3, 2, score, 32]
    v[[128, 129, 0, 1, 130], 0] = [2, -1, 4, 0.5, 9]
    return q, k, v


def tiles(q, k, row, scale, width):
    """Walk from the right edge of a causal row toward key zero."""
    # Skip whole future tiles. Only the first tile may straddle the diagonal.
    for start in range(row // width * width, -1, -width):
        stop = min(start + width, len(k))
        keys = slice(start, stop)
        scores = (q @ k[keys].T) * scale
        # Suppress key 130 before it can raise the reference or contribute to V.
        scores[:, np.arange(start, stop) > row] = -np.inf
        yield keys, scores


def forward(q, k, v, row, scale, width, threshold, verbose=False):
    """Keep the old reference while the gap fits in threshold base-two units."""
    m, ell = -np.inf, 0.
    u = np.zeros((1, v.shape[1]))
    for keys, scores in tiles(q, k, row, scale, width):
        peak = scores.max()
        # Keep scores in natural units. Convert only the gap for this test.
        new = peak if (peak - m) * log2(np.e) > threshold else m
        alpha = np.exp(m - new)
        weights = np.exp(scores - new)
        # Both old sums use m. Every incoming weight already uses new.
        ell = alpha * ell + weights.sum()
        u = alpha * u + weights @ v[keys]
        m = new
        if verbose:
            print(f"  keys {keys.start}..{keys.stop - 1}: peak={peak:g} ref={m:g} "
                  f"alpha={alpha:.6f} ell={ell:.6f} U[0]={u[0, 0]:.6f}")
    return u / ell, m + log(ell)


def backward(q, k, v, row, scale, width, out, lse, dout, verbose=False):
    """Compute this query's contributions, reconstructing one tile at a time."""
    delta = (out * dout).sum()
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    for keys, scores in tiles(q, k, row, scale, width):
        p = np.exp(scores - lse)  # Normalized over every eligible key.
        dp = dout @ v[keys].T
        ds = p * (dp - delta)
        # Each key appears once here. Both tiles contribute to the same query.
        dv[keys] = p.T @ dout
        dk[keys] = scale * (ds.T @ q)
        part = scale * (ds @ k[keys])
        dq += part
        if verbose:
            print(f"  keys {keys.start}..{keys.stop - 1}: "
                  f"add {part[0, 0]:.6f} to dQ[0] -> {dq[0, 0]:.6f}")
    return dq, dk, dv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=int, choices=[5, 9], default=5,
                        help="score at key 1 in the second tile")
    parser.add_argument("--width", type=int, choices=[1, 32, 64, 128, 256], default=128,
                        help="keys per tile in the CPU model")
    parser.add_argument("--check-arrays", action="store_true",
                        help="test a full query tile and the five backward products")
    args = parser.parse_args()
    if args.check_arrays:
        check_tile()
        check_gradients()
        return
    q, k, v = probe(args.score)
    row, scale, width = 129, 1 / 8, args.width
    scores = (q @ k[:row + 1].T) * scale
    lse_ref = np.logaddexp.reduce(scores[0])
    out_ref = np.exp(scores - lse_ref) @ v[:row + 1]
    print(f"Query {row} | Reference O[0]={out_ref[0, 0]:.6f} LSE={lse_ref:.6f}")
    print(f"  Key 1 has score {args.score}. Key 130 has score 32 but lies in the future.")
    print(f"  Use only keys 0..{row}. Compare two rescaling rules with {width} keys per tile.")
    for threshold in (0, 8):
        rule = "update at every new maximum" if threshold == 0 else "delay small updates"
        print(f"\nForward | threshold={threshold} (base two), {rule}")
        out, lse = forward(q, k, v, row, scale, width, threshold, verbose=True)
        print(f"  O[0]={out[0, 0]:.6f} LSE={lse:.6f}")
        np.testing.assert_allclose(out, out_ref, rtol=1e-12)
        np.testing.assert_allclose(lse, lse_ref, rtol=1e-12)

    dout = np.ones_like(out)
    print("\nBackward | threshold=8, unit output gradient")
    dq, dk, dv = backward(q, k, v, row, scale, width, out, lse, dout, verbose=True)
    print(f"dQ[0]={dq[0, 0]:.6f}  sum(dK)={dk.sum():.6f}  sum(dV)={dv.sum():.6f}")
    print("  dV is the attention weight. Check the last line for the masked key.")
    for j in (128, 129, 0, 1, 130):
        print(f"  key {j:3}  dK={dk[j, 0]:.6f}  dV={dv[j, 0]:.6f}")
    np.testing.assert_allclose(dk.sum(), 0, atol=1e-12)
    np.testing.assert_allclose(dv.sum(), 1, atol=1e-12)
    assert dk[130, 0] == dv[130, 0] == 0


def check_tile():
    """Compare all 128 rows with a dense causal product."""
    rows = np.arange(128, 256)[:, None]
    cols = np.arange(256)[None, :]
    Q = np.zeros((128, 128))
    K = np.zeros((256, 128))
    V = np.zeros_like(K)
    Q[1, 0] = 8
    K[:, 0] = -64
    ids = [128, 129, 130, 0, 1]
    K[ids, 0] = [1, 3, 32, 2, 5]
    V[ids, 0] = [2, -1, 9, 4, 0.5]

    S = (Q @ K.T) / 8
    S[cols > rows] = -np.inf
    L = np.logaddexp.reduce(S, axis=1, keepdims=True)
    ref = np.exp(S - L) @ V
    np.testing.assert_allclose(ref[:3, 0], [6.5/129, 0.498941, 14.5/131], atol=5e-7)

    m = np.full((128, 1), -np.inf)
    denom = np.zeros_like(m)
    U = np.zeros_like(Q)
    for start in (128, 0):
        j = slice(start, start + 128)
        s = (Q @ K[j].T) / 8
        s[cols[:, j] > rows] = -np.inf
        peak = np.maximum(m, s.max(axis=1, keepdims=True))
        assert peak[1, 0] == (3 if start == 128 else 5)
        carry = np.exp(m - peak)
        p = np.exp(s - peak)
        U = carry * U + p @ V[j]
        denom = carry * denom + p.sum(axis=1, keepdims=True)
        m = peak

    np.testing.assert_allclose(U / denom, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m + np.log(denom), L, rtol=1e-12, atol=1e-12)
    print("128 query rows and their log sums agree.")


def check_gradients():
    """Check one row by finite differences, then add a second query."""
    _, keys, values = probe()
    k, v = keys[:, 0], values[:, 0]
    marked = [128, 129, 0, 1, 130]

    def run(keys, values):
        s = keys.copy()  # query 8 and scale 1/8 cancel
        s[130:] = -np.inf
        lse = np.logaddexp.reduce(s)
        p = np.exp(s - lse)
        out = p @ values
        return out, p * (values - out), p   # out, dK, dV for this probe

    out, dk, dv = run(k, v)
    assert dk[129] < 0 and dk[130] == dv[130] == 0
    np.testing.assert_allclose([dk.sum(), dv.sum()], [0, 1], atol=1e-12)
    for j in marked:
        edit = np.zeros_like(k)
        edit[j] = 1e-5
        slope = (run(k + edit, v)[0] - run(k - edit, v)[0]) / 2e-5
        np.testing.assert_allclose(slope, dk[j], atol=1e-9)
    print("Key 128", round(dk[128], 6), round(dv[128], 6))

    Q = np.array([[8.], [0.]])      # queries 129 and 130
    K, V = k[:, None], v[:, None]
    dO = np.ones((2, 1))
    c = 1 / 8

    # Forward values saved for the two rows.
    S = c * (Q @ K.T)
    S[0, 130] = -np.inf
    L = np.logaddexp.reduce(S, axis=1, keepdims=True)
    O = np.exp(S - L) @ V
    delta = (O * dO).sum(axis=1, keepdims=True)

    # Backward uses keys as rows for the first two products.
    ST = c * (K @ Q.T)             # 1
    ST[130, 0] = -np.inf
    dPT = V @ dO.T                 # 2
    PT = np.exp(ST - L.T)
    dST = PT * (dPT - delta.T)
    dV = PT @ dO                   # 3
    dK = c * (dST @ Q)             # 4
    dQ = c * (dST.T @ K)           # 5
    np.testing.assert_allclose(dV[:, 0], dv + 1/131)
    np.testing.assert_allclose(dK[:, 0], dk, atol=1e-12)
    assert round(dQ[0, 0], 6) == -0.023596
    print("New dV at keys 128 and 130", dV[[128, 130], 0].round(6))


if __name__ == "__main__":
    main()
