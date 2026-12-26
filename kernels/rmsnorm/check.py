"""Three tests for a row reduction. Run with python3 check.py."""
from math import isclose, sqrt
from trace import EPS, bf16, fused_bf16, split_bf16, trace


def check():
    # Keep the row fixed. Only the warp that owns the 4 changes.
    for column, expected in [(31, [25, 0]), (32, [9, 16])]:
        row = [0] * 33
        row[0], row[column] = 3, 4
        owners, slots, scale = trace(row, "block")
        assert slots[:2] == expected and sum(slots) == 25
        assert isclose(scale, 1 / sqrt(25 / 33 + EPS))
        print(f"column {column}: thread {owners[column][1]}, warp subtotals {slots[:2]}")

    # Three different ways to split the same 4,096 columns.
    for pack, expected in [(1, (1, 32)), (16, (16, 34)), (8, (32, 68))]:
        pair = tuple((col // pack) % 256 for col in (257, 544))
        assert pair == expected and pair[0] // 32 != pair[1] // 32
        print(f"{pack} values per visit: threads {pair}, warps {pair[0] // 32} and {pair[1] // 32}")

    # The residual sum lands exactly halfway between consecutive BF16 values.
    for width in (5, 2048, 2051):
        x, r, w = [0.] * width, [0.] * width, [1.] * width
        x[0], r[0], x[-1] = 1, 1 / 256, 1
        h, scale, y = fused_bf16(x, r, w)
        assert (h, scale, y) == split_bf16(x, r, w)
        assert h[0] == 1 and isclose(scale, 1 / sqrt(2 / width + EPS))
        assert y[-1] == y[0] == bf16(scale)
        print(f"width {width}: stored sum {h[0]}, first and last output {y[0]}")


if __name__ == "__main__":
    check()
