"""Two tokens through a scalar attention head. Run python3 one_head.py."""
from math import exp, sqrt


def one_head(x):
    z = [rmsnorm(row) for row in x]
    q, k, v = project(z)
    return causal_attention(q, k, v)


def causal_attention(q, k, v):
    out = []
    for i, query in enumerate(q):
        keys = k[:i + 1]
        values = v[:i + 1]
        out.append(attend(query, keys, values))
    return out


def rmsnorm(row):
    total = sum(a * a for a in row)
    mean_square = total / len(row)
    scale = 1 / sqrt(mean_square + 1e-6)
    return [a * scale for a in row]


def project(z):
    # Only rows 0 and 4 of the projection matrix are nonzero.
    q = [row[0] for row in z]
    k = [row[4] for row in z]
    v = [row[0] + row[4] for row in z]
    return q, k, v


def attend(query, keys, values):
    scores = [query * key for key in keys]  # Head width 1.
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)


if __name__ == "__main__":
    for last in (5, -5):
        x = [[3, 0, 0, 0, 4], [0, 0, 0, 0, last]]
        a, b = one_head(x)
        print(f"last = {last:+d}    output = [{a:.5f}, {b:.5f}]")
