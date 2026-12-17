"""Which four values does a thread own, and what does one load fetch?

Run python3 ch02_first.py, then try --stride 1 or --pitch 5.
This CPU model counts addresses for a specific tile and aligned FP32 rows.
https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:complement
https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:tv
Compare the general CPU implementation in labs/ch02_cute_layout_cpu.py
and the CuTe DSL version in labs/ch02_cute_layout_dsl_b300.py.
"""

import argparse
from collections import Counter
from math import gcd


def tile(stride):
    # One thread takes four values. Interleaving 'stride' threads fills a run.
    offsets = [j * stride for j in range(4)]
    width = 4 * stride
    starts = [base + lane for base in range(0, 24, width) for lane in range(stride)]
    print(f"One thread visits {offsets}. Complement starts: {starts}")
    rows = [[start + offset for offset in offsets] for start in starts]
    for t, row in enumerate(rows):
        print(f"  thread {t} starts at {starts[t]:2d} and reads {row}")
    assert sorted(x for row in rows for x in row) == list(range(24))
    assert rows[3][2] == starts[3] + 2 * stride
    if stride == 2:
        assert rows[3][2] == 13
    print(f"Thread 3, position 2: {starts[3]} + {offsets[2]} = {rows[3][2]}")
    # A vector starting at slot zero always fetches four neighbors.
    print("One 16-byte load gets [0, 1, 2, 3]. Thread 0 still needs:",
          sorted(set(rows[0]) - set(range(4))))


def sectors(rows, width):
    # Each inner set covers one warp instruction. The next can touch it again.
    counts = []
    for v in range(0, 4, width):
        touched = {i // 8 for row in rows for i in row[v:v + width]}
        counts.append(len(touched))
    return counts


def warp():
    print("New example: 32 lanes, 128 FP32 values, 32-byte aligned base.")
    striped = [[t + 32 * v for v in range(4)] for t in range(32)]
    packed = [[4 * t + v for v in range(4)] for t in range(32)]
    for rows, width, expected in [(striped, 1, 16), (packed, 1, 64), (packed, 4, 16)]:
        assert sorted(i for row in rows for i in row) == list(range(128))
        counts = sectors(rows, width)
        assert sum(counts) == expected
        print(f"  lane 0 gets {rows[0]}, {4 * width} B/lane per instruction")
        print(f"  sectors per instruction {counts}, total {sum(counts)}")
    print("A repeated sector can hit in cache. These counts stop before HBM.")


def shared(pitch):
    # Store four FP32 words per lane in shared memory, leaving pitch - 4 spare.
    starts = [pitch * t for t in range(32)]
    banks = Counter(word % 32 for word in starts)
    passes = max(banks.values())  # All first words are distinct.
    assert passes == gcd(pitch, 32)
    print(f"Shared row pitch {pitch} words. Scalar read of the first column:")
    print("  lanes using bank 0:", [t for t in range(32) if starts[t] % 32 == 0])
    print(f"  {passes} pass(es). Lane 1 starts at byte {4 * pitch}.")
    if any(word % 4 for word in starts):
        print("Some lanes lost 16-byte alignment. Skip the wide load.")
        return

    # A 16-byte shared load serves eight lanes per 128-byte phase.
    phases = []
    for lane in range(0, 32, 8):
        words = [w + j for w in starts[lane:lane + 8] for j in range(4)]
        phases.append(max(Counter(w % 32 for w in words).values()))
    assert sum(phases) == 4 * gcd(pitch // 4, 8)
    print(f"  Wide read of all four columns: {phases} passes by phase.")
    print(f"  {sum(phases)} passes total, {sum(phases) - 4} above the minimum.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, choices=[1, 2, 3, 6], default=2,
                        help="step within a thread in the 24-element example")
    parser.add_argument("--pitch", type=int, default=4,
                        help="shared row spacing in FP32 words in the warp example")
    args = parser.parse_args()
    if args.pitch < 4:
        parser.error("each row must have room for four words")
    tile(args.stride)
    warp()
    shared(args.pitch)


if __name__ == "__main__":
    main()
