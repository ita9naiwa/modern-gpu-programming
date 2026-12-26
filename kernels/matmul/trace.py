"""Follow C[17,2] from scalar GEMM to Tensor Cores with standard Python.

python3 kernels/matmul/trace.py
python3 kernels/matmul/trace.py --k 128
python3 kernels/matmul/trace.py --k 128 --second 63

The default matches gemm.py --probe. Shorter dot products are CPU experiments.
Offsets are relative to one operand in one stage, starting at bank zero.
"""

import argparse


ROW, COL = 17, 2


def simt_owner(step, row, col):
    """Invert the first CTA's store. Return thread and local accumulator indices."""
    if step == 1:
        return 32 * col + row, 0, 0
    if step in (2, 3):
        return 32 * row + col, 0, 0
    if step == 4:
        return 64 * (row // 8) + col, row % 8, 0
    if step in (5, 6, 8):
        return 16 * (row // 8) + col // 8, row % 8, col % 8
    if step == 7:
        warp = 2 * (row // 64) + col // 64
        lane = 4 * ((row % 64) // 8) + (col % 16) // 4
        j = 4 * ((col % 64) // 16) + col % 4
        return 32 * warp + lane, row % 8, j
    raise ValueError("SIMT steps run from 1 through 8")


def shared_offset(row, col, element_bytes=2):
    """A 128-byte row with eight 16-byte chunks, addressed in elements."""
    pack = 16 // element_bytes
    chunk, inside = divmod(col, pack)
    return (8 * row + (chunk ^ (row % 8))) * pack + inside


def warp_operands(row, col, k):
    """Return the A lane, B lane, C lane and FP32 register in one m16n8k16."""
    pair = (k % 8) // 2
    a_lane = 4 * (row % 8) + pair
    b_lane = 4 * (col % 8) + pair
    c_lane = 4 * (row % 8) + (col % 8) // 2
    register = 2 * ((row % 16) // 8) + col % 2
    return a_lane, b_lane, c_lane, register


def double_buffer(count):
    """Steps 8 and 9. Model the ordering, without assigning times to copies."""
    slots = [0, None]  # prologue commits group 0
    for tile in range(count):
        slot = tile & 1
        prefetch = tile + 1 if tile + 1 < count else None
        if prefetch is not None:
            assert slots[slot ^ 1] is None  # all previous readers finished
            slots[slot ^ 1] = prefetch
        wait = 1 if prefetch is not None else 0
        assert slots[slot] == tile
        yield tile, slot, prefetch, wait  # after wait_group and the CTA barrier
        slots[slot] = None              # second CTA barrier, safe to overwrite


def copy_row(row, values):
    """Step 9. Write 16 B at a time, then gather that row in logical order."""
    storage = {}
    for col in range(0, 64, 8):
        start = shared_offset(row, col)
        for i in range(8):
            storage[start + i] = values[col + i]
    # ldmatrix reads the same chunks. Here we decode the whole row on the CPU.
    return [storage[shared_offset(row, col)] for col in range(64)]


def probe(length, second):
    """Keep just row 17 of A and row 2 of the packed B."""
    a, b = [0] * length, [0] * length
    a[3], b[3] = 6, 5
    a[second], b[second] = 2, 7
    return a, b


def updates(a, b):
    """Compare step 9's register sum with two choices of tcgen05 flag."""
    reg = 0
    tmem = reset = None
    for tile, slot, prefetch, wait in double_buffer(len(a) // 64):
        start = 64 * tile
        left = copy_row(ROW, a[start:start + 64])
        right = copy_row(COL, b[start:start + 64])
        for kb in range(4):
            first = 16 * kb
            partial = sum(left[i] * right[i] for i in range(first, first + 16))
            reg += partial
            # Step 10 has its own TMA pipeline. Only the K grouping is shared.
            accumulate = tile != 0 or kb != 0
            tmem = tmem + partial if accumulate else partial
            reset = reset + partial if kb != 0 else partial
            assert tmem == reg
            yield tile, kb, slot, prefetch, wait, partial, tmem, reset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=512, help="dot length, multiple of 64")
    parser.add_argument("--second", type=int, default=67, help="position of 2 * 7")
    args = parser.parse_args()
    if args.k % 64 or not 3 < args.second < args.k:
        parser.error("use a multiple of 64 with 3 < second < k")
    a, b = probe(args.k, args.second)
    expected = sum(x * y for x, y in zip(a, b))
    print(f"C[17,2] = 6*5 + 2*7 = {expected} at k=3 and {args.second}")
    for step in range(1, 9):
        tid, i, j = simt_owner(step, ROW, COL)
        print(f"step {step}: thread {tid:3}, warp {tid // 32:2}, lane {tid % 32:2}, "
              f"local ({i},{j})")
    print("\nStep 8 | Which tiles contain the two products?")
    for k in (3, args.second):
        tile, dot = divmod(k, 8)
        print(f"  k={k}: tile {tile}, offset {dot} -> {a[k]} * {b[k]} = {a[k] * b[k]}")
    print(f"  C[17,2] = 30 + 14 = {expected}")
    print("\nStep 9 | Where does the copy put each BF16 value?")
    print("  (row,col): writer, logical -> physical element, byte offset, bank")
    for row, col in ((5, 18), (ROW, 3), (COL, 3)):
        off = shared_offset(row, col)
        writer = (row % 32) * 8 + col // 8
        print(f"  ({row},{col}): thread {writer}, {64 * row + col} -> {off}, "
              f"byte {2 * off}, bank {off // 2 % 32}")
    print("\nStep 9 | Which lanes multiply the copied values?")
    for k in (3, args.second):
        print(f"  k={k}: (A lane, B lane, C lane, register) = {warp_operands(ROW, COL, k)}")
    # In the first group of 16x8 MMA tiles, the four warp rows vary fastest.
    warp = ROW // 16 + 4 * (COL // 8)
    a_lane, b_lane, c_lane, reg = warp_operands(ROW, COL, 3)
    print(f"  k=3: warp {warp}, A thread {32 * warp + a_lane}, B thread {32 * warp + b_lane}, "
          f"C thread {32 * warp + c_lane} c{reg}")
    print("\nSteps 9 and 10 | What if we reset the sum after every 64 products?")
    print("  Each tile has four 16-product groups. Show its first group and every nonzero update.")
    print("tile group  slot prefetch wait   add   sum   reset per tile")
    for tile, kb, slot, nxt, wait, part, total, reset in updates(a, b):
        if kb == 0 or part:
            future = "-" if nxt is None else str(nxt)
            print(f"{tile:4} {kb:5}  {slot:4} {future:>8} {wait:4}  {part:4} "
                  f"{total:5} {reset:16}")
    assert total == expected == 44
    print(f"Final sum {total}. Resetting at each tile gives {reset}.")


if __name__ == "__main__":
    main()
