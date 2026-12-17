"""Chapter 3. How many sectors do two warp loads request?

https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:transactions
Next GPU lab: labs/ch03_cute_dsl_b300.py

Run on a CPU with Python 3.9 or later:
    python3 ch03_first.py
    python3 ch03_first.py --offset 1
    python3 ch03_first.py --offset 8 --count 33
    python3 ch03_first.py --stride 8
"""

import argparse

WARP = 32
FP32 = 4
SECTOR = 32
LINE = 128


def warp_load(first, count, offset, stride):
    """One FP32 load per active lane. Byte zero is 128 B aligned."""
    starts = [FP32 * (offset + i * stride) for i in range(first, first + count)]
    # Aligned 4 B words never cross a sector boundary.
    sectors = {addr // SECTOR for addr in starts}
    lines = {addr // LINE for addr in starts}

    # Cross-check using only the span and the step between lanes.
    # Small steps visit every sector. Large steps touch one per lane.
    span = starts[-1] // SECTOR - starts[0] // SECTOR + 1
    assert len(sectors) == min(count, span)
    return starts, sectors, lines


def analyze(offset, stride, count):
    seen = set()
    requests = []
    for first in range(0, count, WARP):
        active = min(WARP, count - first)
        starts, sectors, lines = warp_load(first, active, offset, stride)
        shared = seen & sectors
        requests.append((active, starts, sectors, lines, shared))
        seen.update(sectors)

    total = sum(len(row[2]) for row in requests)
    assert total == len(seen) + sum(len(row[4]) for row in requests)
    return requests, total, len(seen)


def main():
    parser = argparse.ArgumentParser(description="Trace one or two FP32 warp loads.")
    parser.add_argument("--offset", type=int, default=0, help="First index in floats")
    parser.add_argument("--stride", type=int, default=1, help="Step in floats")
    parser.add_argument("--count", type=int, default=64, help="Active threads (1 to 64)")
    args = parser.parse_args()
    if args.offset < 0 or args.stride < 1 or not 1 <= args.count <= 64:
        parser.error("Use offset >= 0, stride >= 1 and 1 <= count <= 64.")

    # Check the aligned, shifted and eight-channel examples in the chapter.
    assert analyze(0, 1, 64)[1:] == (8, 8)
    assert analyze(1, 1, 64)[1:] == (10, 9)
    assert analyze(0, 8, 64)[1:] == (64, 64)

    rows, total, distinct = analyze(args.offset, args.stride, args.count)
    for warp, (active, starts, sectors, lines, shared) in enumerate(rows):
        print(f"Warp {warp}: active lanes {active}, first byte {starts[0]}, "
              f"last byte {starts[-1] + FP32 - 1}")
        print(f"  Sectors: {len(sectors)}, cache lines: {len(lines)}")
        if shared:
            print(f"  Both warp requests count sector {min(shared)}.")

    useful = args.count * FP32
    requested = total * SECTOR
    print(f"Sectors requested: {total}, distinct sectors: {distinct}")
    print(f"{useful} useful B / {requested} requested B = {useful / requested:.1%}")
    if args.stride * FP32 >= SECTOR:
        print("The step puts each lane in a separate sector.")
    if total > distinct:
        print("A shared sector counts twice here. A cache hit may save a fetch.")


if __name__ == "__main__":
    main()
