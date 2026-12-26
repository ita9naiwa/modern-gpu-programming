"""Keep the dot product constant while moving a factor across a K tile."""
from trace import copy_row, probe, shared_offset, updates, warp_operands


def check():
    for second in (63, 64, 67, 68):
        a, b = probe(128, second)
        *_, last = updates(a, b)
        result, reset = last[-2:]
        assert result == sum(x * y for x, y in zip(a, b)) == 44
        assert reset == (0 if second < 64 else 14)
        print(f"k={second}: kept {result}, reset {reset}, lanes and slot {warp_operands(17, 2, second)}")

    # The reader and writer have to use the same permutation.
    for row in range(128):
        values = list(range(64))
        assert list(copy_row(row, values)) == values
        assert {shared_offset(row, j) for j in values} == set(range(64 * row, 64 * (row + 1)))
    assert shared_offset(17, 3) == 1099
    assert warp_operands(17, 2, 3) == (5, 9, 5, 0)
    print("All 128 rows recovered. Element (17, 3) starts at byte 2198.")


if __name__ == "__main__":
    check()
