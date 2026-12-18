"""Chapter 6. Can padding fix a scalar load and break a vector load?

https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:vector-phases
Check the swizzled offsets on a B300 with python3 labs/ch06/cute.py.

Run on a CPU with Python 3.9 or later:
    python3 labs/ch06/lab.py
    python3 labs/ch06/lab.py --pitch 132
    python3 labs/ch06/lab.py --pitch 144
    python3 labs/ch06/lab.py --xor
"""

import argparse
import math


def wavefronts(words):
    """One pass serves one distinct 4 B word per bank. Repeats broadcast."""
    banks = [set() for _ in range(32)]
    for word in words:
        banks[word % 32].add(word)
    return max(len(bank) for bank in banks)


def main():
    parser = argparse.ArgumentParser(description="Count shared-memory wavefronts.")
    parser.add_argument("--pitch", type=int, default=128,
                        help="bytes between row starts (default 128)")
    parser.add_argument("--xor", action="store_true",
                        help="reorder 16 B chunks within each 128 B row")
    args = parser.parse_args()
    if args.pitch < 16 or args.pitch % 4:
        parser.error("--pitch must hold four whole words and be a multiple of 4")
    if args.xor and args.pitch != 128:
        parser.error("this XOR layout needs exactly eight 16 B chunks per row")

    # Lane r reads logical chunk 0 of row r. The tile starts at byte 0.
    stride = args.pitch // 4
    starts = []
    for row in range(32):
        slot = 0 ^ (row % 8) if args.xor else 0
        starts.append(row * stride + slot * 4)
    print(f"Row pitch = {args.pitch} B, XOR = {args.xor}")
    print("First bank of rows 0..7:", [w % 32 for w in starts[:8]])

    # Four instructions. Each gathers one word from all 32 lanes.
    scalar = [wavefronts(w + v for w in starts) for v in range(4)]
    print(f"Scalar wavefronts per instruction = {scalar}, total = {sum(scalar)}")
    if not args.xor:
        assert scalar == [math.gcd(stride, 32)] * 4

    for row, word in enumerate(starts):
        if word * 4 % 16:
            print(f"Vector load invalid. Row {row} starts at byte {word * 4}.")
            print("Every lane needs a 16 B aligned address. Try --pitch 144.")
            return

    # One instruction. Each 128 B phase gathers four words from eight lanes.
    vector = []
    for lane in range(0, 32, 8):
        group = starts[lane:lane + 8]
        vector.append(wavefronts(w + v for w in group for v in range(4)))
    print(f"Vector wavefronts per phase = {vector}, total = {sum(vector)}")
    print(f"Four phases are necessary for 512 B. Excess = {sum(vector) - 4}.")
    if sum(vector) > 4:
        print("Rows in the same phase need different words from the same bank.")
    else:
        print("Each phase uses every bank once. Later phases can reuse them.")

    if args.xor:
        assert scalar == [4] * 4 and vector == [1] * 4
    else:
        # A 16 B chunk occupies one of eight groups of four adjacent banks.
        assert vector == [math.gcd(args.pitch // 16, 8)] * 4


if __name__ == "__main__":
    main()
