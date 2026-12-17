"""Trace a row of RMSNorm on the CPU with Python 3.9 or later.

https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:map
Next GPU lab: labs/ch13_cute_twins_b300.py (add_rmsnorm_cute_kernel).

python3 ch13_first.py
python3 ch13_first.py --layout contiguous
python3 ch13_first.py --layout contiguous --other-column 2048
"""

import argparse
import math


WIDTH = 4096
THREADS = 256
WARP = 32
PASSES = WIDTH // THREADS
TARGET = 257


def column_for(thread, step, layout):
    """Map one thread visit to a column of the row."""
    if layout == "interleaved":
        return step * THREADS + thread
    return thread * PASSES + step


def main():
    parser = argparse.ArgumentParser(description="Can one warp normalize column 257?")
    parser.add_argument("--layout", choices=("interleaved", "contiguous"),
                        default="interleaved", help="assign columns to threads")
    parser.add_argument("--other-column", type=int, default=32,
                        help="put the 4 here (0 through 4095, except 257)")
    args = parser.parse_args()
    other = args.other_column
    if not 0 <= other < WIDTH or other == TARGET:
        parser.error("the 4 needs a separate column from 0 through 4095")

    # The residual has already been added. Use unit weights and zero epsilon.
    row = [0.0] * WIDTH
    row[TARGET], row[other] = 3.0, 4.0
    partial = [0.0] * THREADS
    owners = {}
    for step in range(PASSES):
        for thread in range(THREADS):
            col = column_for(thread, step, args.layout)
            assert col not in owners
            owners[col] = (thread, step)
            partial[thread] += row[col] ** 2
    assert set(owners) == set(range(WIDTH))

    for col in (TARGET, other):
        thread, step = owners[col]
        warp, lane = divmod(thread, WARP)
        print(f"Column {col} holds {row[col]:g} on pass {step}, "
              f"thread {thread}, warp {warp}, lane {lane}.")

    # One shuffle reduction per warp, then a sum across the shared slots.
    slots = [sum(partial[t:t + WARP]) for t in range(0, THREADS, WARP)]
    target_warp = owners[TARGET][0] // WARP
    local = slots[target_warp]
    total = sum(slots)
    assert total == sum(x * x for x in row) == 25
    correct = row[TARGET] / math.sqrt(total / WIDTH)
    incomplete = row[TARGET] / math.sqrt(local / WIDTH)
    assert math.isclose(correct, 38.4)
    same_warp = target_warp == owners[other][0] // WARP
    assert math.isclose(correct, incomplete) == same_warp

    print("Sum of squares per warp:", slots)
    print(f"Column {TARGET} before BF16 rounding: "
          f"warp alone {incomplete:g}, whole block {correct:g}.")
    if same_warp:
        print("Both nonzero values landed in one warp. Move the 4 to another warp.")
    else:
        print("The target warp sees 9 and misses the other warp's 16.")

    # Count 32-byte sectors touched by one scalar BF16 load per lane.
    # Assume an aligned row and look only at warp 0 on its first pass.
    sectors = {2 * column_for(t, 0, args.layout) // 32 for t in range(WARP)}
    assert len(sectors) == (2 if args.layout == "interleaved" else 32)
    print(f"Warp 0 touches {len(sectors)} sectors on pass 0.")


if __name__ == "__main__":
    main()
