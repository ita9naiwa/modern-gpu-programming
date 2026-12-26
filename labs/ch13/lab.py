"""Find which warps contribute to a sum of squares with standard Python.

https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:map
The companion cute.py checks thread indices on a partial vector block.

python3 labs/ch13/lab.py
python3 labs/ch13/lab.py --layout contiguous
python3 labs/ch13/lab.py --layout contiguous --other-column 2048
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
    if layout == "vector":
        # Visit positions 0..7 of tile 0, then positions 0..7 of tile 1.
        tile, j = divmod(step, 8)
        return (tile * THREADS + thread) * 8 + j
    return thread * PASSES + step


def first_sectors(layout):
    """32-byte sectors touched by warp 0's first copy from an aligned BF16 row."""
    values = 8 if layout == "vector" else 1
    return {2 * column_for(t, j, layout) // 32
            for t in range(WARP) for j in range(values)}


def main():
    parser = argparse.ArgumentParser(description="Can one warp normalize column 257?")
    parser.add_argument("--layout", choices=("interleaved", "contiguous", "vector"),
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
        place = f"tile {step // 8}, j={step % 8}" if args.layout == "vector" else f"pass {step}"
        print(f"Column {col} holds {row[col]:g} on {place}, "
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

    sectors = first_sectors(args.layout)
    assert len(sectors) == {"interleaved": 2, "contiguous": 32, "vector": 16}[args.layout]
    first = "tile 0" if args.layout == "vector" else "pass 0"
    print(f"Warp 0 touches {len(sectors)} sectors on {first}.")


if __name__ == "__main__":
    main()
