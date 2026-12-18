"""Trace the ACCUMULATE flag for one Blackwell output cell on a CPU.

Python 3.9+ with the standard library. Try --k 64 or --tile-k 128.
Read https://ita9naiwa.github.io/gpu-bible/chapters/ch09.html#ch08:tcgen05
Check both flag settings on a B300 with python3 labs/ch09/cute.py.
"""

import argparse


MMA_K = 16  # One FP16 instruction consumes 16 products per output cell.


def inputs(k):
    """Keep the first k positions of row 70 of A and column 5 of B."""
    a = [1, 2] + [0] * 62 + [3, 4] + [0] * 62
    b = [5, 6] + [0] * 62 + [7, 8] + [0] * 62
    return a[:k], b[:k]


def trace(a, b, tile_k):
    """Run both flag choices on exactly the same sequence of products."""
    correct = reset = 0
    print("tile  kblk    positions  partial   correct   reset per tile")
    for tile_start in range(0, len(a), tile_k):
        k_tile = tile_start // tile_k
        for kblk in range(tile_k // MMA_K):
            start = tile_start + kblk * MMA_K
            stop = start + MMA_K
            partial = sum(a[i] * b[i] for i in range(start, stop))

            # kblk goes back to zero at the start of every input tile.
            accumulate = (k_tile != 0) or (kblk != 0)
            correct = correct + partial if accumulate else partial
            reset = reset + partial if kblk != 0 else partial

            # A correct accumulator includes every product seen so far.
            assert correct == sum(x * y for x, y in zip(a[:stop], b[:stop]))
            assert reset == sum(a[i] * b[i] for i in range(tile_start, stop))
            positions = f"{start}-{stop - 1}"
            print(f"{k_tile:4}  {kblk:4}  {positions:>11}  {partial:7}"
                  f"  {correct:8}  {reset:15}")
    return correct, reset


def main():
    parser = argparse.ArgumentParser(description="Trace the dot product C[70, 5].")
    parser.add_argument("--k", type=int, choices=(64, 128), default=128,
                        help="total number of products in the dot product")
    parser.add_argument("--tile-k", type=int, choices=(16, 32, 64, 128), default=64,
                        help="positions per input tile, at most K")
    args = parser.parse_args()
    if args.tile_k > args.k:
        parser.error("--tile-k must be at most --k")

    a, b = inputs(args.k)
    correct, reset = trace(a, b, args.tile_k)
    expected = 1 * 5 + 2 * 6
    if args.k == 128:
        expected += 3 * 7 + 4 * 8
    assert correct == expected
    print(f"C[70, 5] = {correct}. Resetting at every tile gives {reset}.")
    if args.tile_k == args.k:
        assert reset == correct
        print("Only one tile runs. Both rules start a new sum exactly once.")
    else:
        lost = correct - reset
        assert lost > 0
        print(f"The last reset at position {args.k - args.tile_k} discards {lost}.")
        print("Only the products from the last tile survive.")


if __name__ == "__main__":
    main()
