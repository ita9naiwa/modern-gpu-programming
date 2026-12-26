"""Query 129, four significant weights, one masked key. Only standard Python."""

import argparse
from math import exp, inf, log, log2
from struct import pack, unpack


def half(value):
    return unpack("e", pack("e", value))[0]


def attend(score=5, future=32, round_weights=False, verbose=False, width=128, threshold=8):
    """Visit the last tile first, just as the single-stage kernel does."""
    keys = {128: (1, 2), 129: (3, -1), 130: (future, 9), 0: (2, 4), 1: (score, 0.5)}
    m, mass, total = -inf, 0., 0.
    for start in reversed(range(0, 131, width)):
        # Key 130 never participates, even in the maximum.
        visible = range(start, min(start + width, 130))
        tile = [keys.get(j, (-64, 0)) for j in visible]
        peak = max(s for s, v in tile)
        new = peak if (peak - m) * log2(exp(1)) > threshold else m
        alpha = exp(m - new)
        mass *= alpha
        total *= alpha
        m = new
        for s, v in tile:
            weight = exp(s - m)
            mass += weight
            total += (half(weight) if round_weights else weight) * v
        if verbose:
            print(f"keys {start}..{visible.stop-1}  peak={peak}  ref={m}  "
                  f"alpha={alpha:.6f}  mass={mass:.6f}  U={total:.6f}")
    return total / mass, m + log(mass)


def rescale(tile_size):
    """Compare the correct sum with a stale one using only the four marked terms."""
    pairs = [(1, 2), (3, -1), (2, 4), (5, 0.5)]
    m = -inf
    total = mass = stale = stale_mass = 0.
    for i in range(0, 4, tile_size):
        tile = pairs[i:i + tile_size]
        new = max(m, max(s for s, v in tile))
        total *= exp(m - new)
        mass *= exp(m - new)
        m = new
        for s, v in tile:
            weight = exp(s - m)
            total += weight * v
            mass += weight
            stale += weight * v
            stale_mass += weight
    return total / mass, stale / stale_mass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=int, choices=[5, 9], default=5, help="score at key 1")
    parser.add_argument("--future", type=int, default=32, help="masked score at key 130")
    parser.add_argument("--width", type=int, choices=[128, 256], default=128, help="keys per tile")
    parser.add_argument("--compare", action="store_true", help="compare immediate and delayed updates")
    parser.add_argument("--tile", type=int, choices=[2, 4], help="run the four-term rescaling exercise")
    args = parser.parse_args()
    if args.tile:
        result, stale = rescale(args.tile)
        print(f"rescaled = {result:.6f}   stale = {stale:.6f}")
        return
    if args.compare:
        print("Threshold 0")
        attend(args.score, args.future, verbose=True, width=args.width, threshold=0)
        print("Threshold 8")
    out, lse = attend(args.score, args.future, verbose=True, width=args.width)
    rounded, _ = attend(args.score, args.future, round_weights=True, width=args.width)
    print(f"query 129   O[0]={out:.6f}   LSE={lse:.6f}   FP16 weights → {rounded:.6f}")


if __name__ == "__main__":
    main()
