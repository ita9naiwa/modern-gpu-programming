"""Fuse residual addition and RMSNorm on a CPU and inspect a masked tile.

Python 3.9+ with the standard library. Try --width 8 or --last 5.
Read https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:cute-fusion
For a second example of fusion, see the rotary embedding in cute.py.
"""

import argparse
import math


BLOCK = 8
EPS = 1e-6


def fused_row(x, r):
    """One eight-position program with unit weights and two outputs."""
    width = len(x)
    mask = [col < width for col in range(BLOCK)]
    # Masked loads supply zero without reading the next row.
    tile = [x[j] + r[j] if mask[j] else 0 for j in range(BLOCK)]
    sum_sq = sum(value * value for value in tile)
    scale = 1 / math.sqrt(sum_sq / width + EPS)
    # Both stores must skip the padded positions.
    h = [tile[j] for j in range(BLOCK) if mask[j]]
    y = [tile[j] * scale for j in range(BLOCK) if mask[j]]
    return h, y, tile, sum_sq


def traffic(width):
    """Count element transfers for one row, excluding a saved backward scale."""
    # Separate kernels produce h, the mean square, normalized h, then y.
    add = 3 * width                 # read x, r and write h
    mean_square = width + 1         # read h and write one scalar
    normalize = 2 * width + 1       # read h and the scalar, write n
    weight = 3 * width              # read n, w and write y
    separate = add + mean_square + normalize + weight
    fused = 3 * width + 2 * width   # read x, r, w and write h, y
    # Save two reads of h, a write and read of n, and the scalar round trip.
    assert separate - fused == 4 * width + 2
    return separate, fused


def main():
    parser = argparse.ArgumentParser(description="Which zeros count in RMSNorm?")
    parser.add_argument("--width", type=int, choices=(5, 8), default=5,
                        help="number of real columns in the eight-position tile")
    parser.add_argument("--last", type=int, choices=(0, 5), default=0,
                        help="residual sum in the last real column")
    args = parser.parse_args()
    width = args.width
    x = [1, 4] + [0] * (width - 2)
    r = [2] + [0] * (width - 1)
    r[-1] = args.last
    h, y, tile, sum_sq = fused_row(x, r)

    # Independent reference using only the real entries of the row.
    expected_h = [3, 4] + [0] * (width - 3) + [args.last]
    assert h == expected_h and len(y) == width
    assert sum_sq == 9 + 16 + args.last ** 2
    rms = math.sqrt(sum_sq / width + EPS)
    assert all(math.isclose(out, v / rms) for out, v in zip(y, expected_h))
    print(f"Tile = {tile}, real columns = {width}, padding = {BLOCK - width}")
    print(f"Mean square = {sum_sq} / {width} = {sum_sq / width:g}")

    by_block = tile[0] / math.sqrt(sum_sq / BLOCK + EPS)
    print(f"First output using width = {y[0]:.3f}, using BLOCK = {by_block:.3f}")
    if width < BLOCK:
        assert by_block > y[0]
        print("Counting padding lowers the mean square and inflates the output.")
    else:
        assert math.isclose(by_block, y[0])
        print("All eight columns are real, so both divisors agree.")

    separate, fused = traffic(width)
    print(f"Element transfers with both outputs: {separate} separate, {fused} fused.")


if __name__ == "__main__":
    main()
