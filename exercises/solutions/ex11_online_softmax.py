# -*- coding: utf-8 -*-
"""ex11: online softmax and FlashAttention (solution module, NumPy). Problem file: `exercises/problems/ex11_online_softmax.md`."""
import math

import numpy as np

# ---------------------------------------------------------------------------------------
# Problem 1. Hand calculation of (m, l) for each tile
# ---------------------------------------------------------------------------------------


def online_stats(scores, tile):
    """Feed the score vector in chunks of `tile` values. Return the list of (m, l) right after each chunk is processed.

    Solution (scores = [2, 5, 3, 7, 1, 4], tile = 3):
      Tile 1 [2, 5, 3]: m = 5. l = e^(2−5) + e^0 + e^(3−5) = e^-3 + 1 + e^-2.
      Tile 2 [7, 1, 4]: m_new = 7. To move the reference point of the old l from 5 to 7, multiply it by e^(5−7):
                     l = l1·e^-2 + e^0 + e^(1−7) + e^(4−7)
    """
    m, l, out = -math.inf, 0.0, []
    for s in range(0, len(scores), tile):
        t = np.asarray(scores[s:s + tile], dtype=np.float64)
        m_new = max(m, float(t.max()))
        l = (l * math.exp(m - m_new) if l else 0.0) + float(np.exp(t - m_new).sum())
        m = m_new
        out.append((m, l))
    return out


# ---------------------------------------------------------------------------------------
# Problems 2 and 4. Streaming attention (solution and buggy variants)
# ---------------------------------------------------------------------------------------


def naive_attention(Q, K, V, causal=False):
    S = Q @ K.T / math.sqrt(Q.shape[1])
    if causal:
        visible = np.tril(np.ones_like(S, dtype=bool), k=K.shape[0] - Q.shape[0])
        S = np.where(visible, S, -np.inf)
    row_max = S.max(axis=1, keepdims=True)
    P = np.exp(S - np.where(np.isfinite(row_max), row_max, 0.0))
    denom = P.sum(axis=1, keepdims=True)
    return (P / np.where(denom > 0, denom, 1.0)) @ V


def streaming_attention(Q, K, V, block=16, causal=False, bug=None, scale=None):
    """Online softmax attention that streams K and V in blocks of `block` rows. Q is used in full at once (simplified).

    Causal rows align at the bottom right. Empty rows have zero output.
    bug: None (correct), "no_rescale_O", "no_rescale_l", or "no_max".
      no_rescale_O: does not multiply the running O by exp(m_old − m_new). The reference point changes from tile to tile, so the values mix.
      no_rescale_l: skips rescaling l only. The denominator is wrong, so the row sums are not 1.
      no_max: does not subtract the max. With large scores, exp overflows (inf or nan).
    """
    Nq, d = Q.shape
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    m = np.full(Nq, -np.inf)
    l = np.zeros(Nq)
    O = np.zeros((Nq, V.shape[1]))
    for k0 in range(0, K.shape[0], block):
        S = (Q @ K[k0:k0 + block].T) * scale
        if causal:
            rows, cols = np.arange(Nq)[:, None], np.arange(k0, k0 + S.shape[1])[None, :]
            S = np.where(cols <= rows + (K.shape[0] - Nq), S, -np.inf)
        if bug == "no_max":
            with np.errstate(over="ignore", invalid="ignore"):
                P = np.exp(S)
                l = l + P.sum(axis=1)
                O = O + P @ V[k0:k0 + block]
            continue
        m_new = np.maximum(m, S.max(axis=1))
        m_safe = np.where(np.isfinite(m_new), m_new, 0.0)
        alpha = np.exp(m - m_safe)  # if m = -inf, alpha is 0
        P = np.exp(S - m_safe[:, None])
        l = (l if bug == "no_rescale_l" else alpha * l) + P.sum(axis=1)
        O = (O if bug == "no_rescale_O" else alpha[:, None] * O) + P @ V[k0:k0 + block]
        m = m_new
    with np.errstate(invalid="ignore", divide="ignore"):  # the no_max variant can give inf/inf = nan
        return O / np.where(l == 0, 1.0, l)[:, None]


# ---------------------------------------------------------------------------------------
# Problem 3. Hand calculation with two tiles (scalar V)
# ---------------------------------------------------------------------------------------


def hand_two_tile_output():
    """scores = [0, 2 | 4, 4], V = [1, 2 | 3, 4] (d = 1). The output computed by streaming (a scalar).

    Tile 1: m = 2, p = [e^-2, 1], l = e^-2 + 1, O = e^-2 · 1 + 1 · 2 = e^-2 + 2.
    Tile 2: m_new = 4, α = e^(2−4) = e^-2, p = [1, 1].
           l = α·l + 2 = e^-2(e^-2 + 1) + 2,   O = α·O + (1·3 + 1·4) = e^-2(e^-2 + 2) + 7.
    Output = O / l. This equals naive softmax([0, 2, 4, 4]) · [1, 2, 3, 4].
    """
    a = math.exp(-2.0)
    l = a * (a + 1.0) + 2.0
    O = a * (a + 2.0) + 7.0
    return O / l


# ---------------------------------------------------------------------------------------
# Problem 5. Number of causal tiles
# ---------------------------------------------------------------------------------------


def causal_tiles(n, br, bc):
    """Number of (Q tile, K tile) pairs that must be computed.

    Skip a K tile when its first column is after the last row of the Q tile.
    For a square tile grid with n / B = t, the count is t(t + 1) / 2.
    Example: n = 1024, B = 128 gives t = 8, so 36 pairs (56% of the full 64).
    """
    nq, nk = math.ceil(n / br), math.ceil(n / bc)
    count = 0
    for qi in range(nq):
        last_row = min((qi + 1) * br, n) - 1
        for kj in range(nk):
            if kj * bc <= last_row:
                count += 1
    return count


# ---------------------------------------------------------------------------------------
# Problem 6. Backward memory and FLOP
# ---------------------------------------------------------------------------------------


def backward_saved_bytes(n, d, heads, batch, bytes_per=2, flash=True):
    """Bytes that the forward pass must save for the backward pass.

    Common part: Q, K, V, and O, each batch · heads · n · d · bytes.
    naive: also P (n × n values), which is batch · heads · n² · bytes.
    flash: also the logsumexp L (n values in fp32), which is batch · heads · n · 4 B.
    Example: n = 16384, heads = 32, batch = 1, bf16.
      P = 32 · 16384² · 2 = 17,179,869,184 B = 16 GiB (about 17.2 × 10^9 B).
      L = 32 · 16384 · 4 = 2,097,152 B = 2 MiB.
      Q, K, V, and O (d = 128) = 4 · 32 · 16384 · 128 · 2 = 536,870,912 B = 512 MiB.
    """
    qkvo = 4 * batch * heads * n * d * bytes_per
    extra = batch * heads * n * 4 if flash else batch * heads * n * n * bytes_per
    return qkvo + extra


def attention_flops(n, d, causal=False, kind="fwd"):
    """Matmul FLOP for one head.

    Forward: QKᵀ and PV, two matmuls → 2 · (2n²d) = 4n²d.
    Flash backward: recompute QKᵀ, then dV, dP, dQ, and dK. That is 5 matmuls → 10n²d, which is 2.5 times the forward.
    Use half the dense count as a large-n estimate. Diagonal tiles can cost more.
    """
    base = {"fwd": 4, "bwd": 10}[kind] * n * n * d
    return base / 2 if causal else base


# ---------------------------------------------------------------------------------------
# Problem 7. Recompute P with logsumexp
# ---------------------------------------------------------------------------------------


def row_logsumexp(S):
    """L_i = m_i + log(l_i) = log Σ_j exp(S_ij). For each row, the forward pass saves only this one value."""
    m = S.max(axis=1)
    return m + np.log(np.exp(S - m[:, None]).sum(axis=1))


def recompute_P(S_tile, L):
    """In backward, recompute the tile's S, then compute P_ij = exp(S_ij − L_i). There is no need to find the max or the sum again."""
    return np.exp(S_tile - L[:, None])
