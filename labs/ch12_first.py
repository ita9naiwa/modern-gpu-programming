"""Which shared memory word holds cell (5, 7) in the K7 transpose?

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:swizzle
Run on any CPU with Python 3.9 or later.
For the CuTe GPU kernels, continue with Part 2 of labs/ch12_cute_dsl_python.py.
"""

import argparse


SIDE = 32
WORD_BYTES = 4  # Each FP32 value takes one word.


def swizzle(word, shift):
    """Model cute.make_swizzle(5, 0, shift) on a word offset."""
    # Select five source bits, then XOR them into the five column bits.
    mask = (word >> shift) & 31
    return word ^ mask


def passes(words):
    """Count passes for one scalar warp load, one distinct word per bank per pass."""
    banks = [set() for _ in range(32)]
    for word in words:
        banks[word % 32].add(word)  # Repeated reads of one word can broadcast.
    return max(len(bank) for bank in banks)


def main():
    parser = argparse.ArgumentParser(description="Trace a K7 store and column load.")
    parser.add_argument("--row", type=int, default=5, help="row from 0 to 31")
    parser.add_argument("--col", type=int, default=7, help="column from 0 to 31")
    parser.add_argument("--shift", type=int, choices=(5, 6), default=5,
                        help="first source bit for the XOR (default 5)")
    args = parser.parse_args()
    row, col, shift = args.row, args.col, args.shift
    if not (0 <= row < SIDE and 0 <= col < SIDE):
        parser.error("row and column must both be in 0..31")

    # Store a coordinate label in each slot so we can identify a wrong read.
    shared = [None] * (SIDE * SIDE)
    for r in range(SIDE):
        for c in range(SIDE):
            slot = swizzle(SIDE * r + c, shift)
            assert shared[slot] is None
            shared[slot] = (r, c)

    plain = SIDE * row + col
    mapped = swizzle(plain, shift)
    assert shared[mapped] == (row, col)
    assert mapped == SIDE * row + (col ^ (row >> (shift - 5)))
    print(f"Cell ({row}, {col}) in a 32 x 32 FP32 tile")
    for name, word in [("Plain", plain), (f"S<5,0,{shift}>", mapped)]:
        print(f"{name:10} word {word}, byte {WORD_BYTES * word}, bank {word % 32}")

    print(f"Swizzled store and matching load recover {shared[mapped]}.")
    if plain != mapped:
        print(f"A plain load after that store reads {shared[plain]} instead.")
        print("The writer moved the value, but the reader used the original column.")
    else:
        print("The XOR mask is zero in this row. Try row 5 to expose a mismatched load.")

    # A transpose reads a fixed column with one lane per row.
    column = [SIDE * lane + col for lane in range(SIDE)]
    swizzled = [swizzle(word, shift) for word in column]
    assert [shared[w] for w in swizzled] == [(r, col) for r in range(SIDE)]
    before, after = passes(column), passes(swizzled)
    assert before == 32
    assert after == (1 if shift == 5 else 2)
    print(f"Scalar warp load of column {col}: {before} -> {after} bank passes")
    if shift == 5:
        print("All five row bits affect the bank. Each lane gets a different bank.")
    else:
        print("Bit 5 is skipped. Each pair of adjacent rows shares one bank.")


if __name__ == "__main__":
    main()
