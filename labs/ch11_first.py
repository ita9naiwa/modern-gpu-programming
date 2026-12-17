"""Can the answer change when we split four keys into smaller tiles?

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:by-hand-two-tiles
Run on any CPU with Python 3.9 or later.
For the CuTe GPU kernel, continue with labs/ch11_flash_fwd_cute_b300.py.
"""

import argparse
from math import exp, inf, isclose, log


SCORES = (1, 3, 2, 5)
VALUES = (2, -1, 4, 0.5)


def reference(scores, values):
    """Evaluate a whole row at once, with a single common maximum."""
    maximum = max(scores)
    weights = [exp(s - maximum) for s in scores]
    denominator = sum(weights)
    output = sum(w * v for w, v in zip(weights, values)) / denominator
    return output, maximum + log(denominator)


def online(tile_size):
    maximum = -inf
    denominator = numerator = 0.0
    # Keep a second pair of sums to see what happens if we omit rescaling.
    stale_denominator = stale_numerator = 0.0

    for start in range(0, len(SCORES), tile_size):
        stop = min(start + tile_size, len(SCORES))
        scores = SCORES[start:stop]
        values = VALUES[start:stop]
        new_max = max(maximum, max(scores))
        alpha = exp(maximum - new_max)

        # Convert both saved sums to the new maximum before adding this tile.
        denominator *= alpha
        numerator *= alpha
        print(f"Scores {scores}  max={new_max}  alpha={alpha:.6f}")
        print(f"  old sums rescaled  l={denominator:.6f}  U={numerator:.6f}")
        for score, value in zip(scores, values):
            weight = exp(score - new_max)
            denominator += weight
            numerator += weight * value
            stale_denominator += weight
            stale_numerator += weight * value
        maximum = new_max
        print(f"  after the tile     l={denominator:.6f}  U={numerator:.6f}")

        # Only the check rereads earlier scores. It catches the first bad update.
        expected, log_sum = reference(SCORES[:stop], VALUES[:stop])
        assert isclose(numerator / denominator, expected, abs_tol=1e-12)
        assert isclose(maximum + log(denominator), log_sum, abs_tol=1e-12)

    return numerator / denominator, stale_numerator / stale_denominator


def main():
    parser = argparse.ArgumentParser(description="Trace one online softmax row.")
    parser.add_argument("--tile", type=int, choices=range(1, 5), default=2,
                        help="keys per tile (default 2)")
    args = parser.parse_args()
    print(f"Scores {SCORES}, values {VALUES}")
    correct, stale = online(args.tile)
    expected, _ = reference(SCORES, VALUES)
    assert round(correct, 6) == 0.498941
    print(f"Whole row           {expected:.6f}")
    print(f"Online softmax      {correct:.6f}")
    print(f"Without rescaling   {stale:.6f}")
    if args.tile == len(SCORES):
        assert isclose(stale, correct)
        print("One tile uses the final maximum from the start. The bug stays hidden.")
    else:
        assert not isclose(stale, correct)
        print("The old weights still use a smaller maximum, giving them too much influence.")


if __name__ == "__main__":
    main()
