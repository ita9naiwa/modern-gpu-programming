"""Chapter 5. Can every atomic update succeed and still give two sums?

https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:determinism
Next GPU lab: labs/ch05_cute_python_b300.py

Run on a CPU with Python 3.9 or later:
    python3 ch05_first.py
    python3 ch05_first.py --ones 16
"""

import argparse
import struct

BIG = 2**24


def add_fp32(x, y):
    # Python can add these small integers exactly. Round after EVERY addition.
    return struct.unpack(">f", struct.pack(">f", x + y))[0]


def atomic_sum(values):
    """Each update sees the rounded result of the preceding update."""
    total = 0.0
    for value in values:
        total = add_fp32(total, value)
    return total


def fixed_tree(values):
    """Pair neighbors. Carry an unpaired value to the next level."""
    while len(values) > 1:
        pairs = [add_fp32(values[i], values[i + 1])
                 for i in range(0, len(values) - 1, 2)]
        if len(values) % 2:
            pairs.append(values[-1])
        values = pairs
    return values[0]


def main():
    parser = argparse.ArgumentParser(description="Change the FP32 addition order.")
    parser.add_argument("--ones", type=int, default=2,
                        help="number of unit updates, from 1 to 32 (default 2)")
    n = parser.parse_args().ones
    if not 1 <= n <= 32:
        parser.error("--ones must be between 1 and 32")

    exact = BIG + n
    print(f"Exact sum = {BIG} + {n} = {exact}")
    print("k counts the ones that arrive before the large update.")
    print(" k    FP32 sum    bits         error")
    results = set()
    # Swapping two ones changes nothing. Only the position of BIG matters.
    for k in range(n + 1):
        order = [1] * k + [BIG] + [1] * (n - k)
        total = atomic_sum(order)
        bits = struct.pack(">f", total).hex()
        print(f"{k:2}    {total:.0f}    0x{bits}    {total - exact:+.0f}")
        results.add(total)
        assert sum(order) == exact
        assert total >= BIG and int(total) % 2 == 0
        if k == 0:
            assert total == BIG

    tree = fixed_tree([BIG] + [1] * n)
    print(f"Distinct atomic sums = {len(results)}")
    print(f"Fixed tree, large term first = {tree:.0f} (error {tree - exact:+.0f})")
    print("FP32 values here are two apart. Adding one lands on a tie.")
    print("Ties round to the neighbor whose last significand bit is even.")
    if tree != exact:
        print("The same pairs repeat the same rounding error on every run.")

    assert add_fp32(BIG, 1) == BIG
    assert add_fp32(BIG + 2, 1) == BIG + 4
    if n == 2:
        assert results == {BIG, BIG + 2} and tree == BIG
    if n == 16:
        assert results == set(range(BIG, BIG + 17, 4)) and tree == exact


if __name__ == "__main__":
    main()
