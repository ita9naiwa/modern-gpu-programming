"""Count 32-byte sectors for two GEMM thread assignments on the CPU.

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:step1-2
Check the two thread mappings on a B300 with python3 labs/ch07/cute.py.
"""

import argparse


SIDE = 32
ROW, COL, K = 17, 2, 3
WORDS_PER_SECTOR = 32 // 4  # 32 bytes, four bytes per FP32 word


def output(warp, lane, coalesced):
    # In a 32 x 32 block, tx is the lane and ty is the warp.
    return (warp, lane) if coalesced else (lane, warp)


def sectors(words):
    # The base of each matrix is sector-aligned. Count one instruction at a time.
    return len({word // WORDS_PER_SECTOR for word in words})


def trace(pitch, coalesced):
    warp, lane = (ROW, COL) if coalesced else (COL, ROW)
    cells = [output(warp, i, coalesced) for i in range(SIDE)]
    assert cells[lane] == (ROW, COL)

    # Word offsets from each matrix's base. C is stored after the dot product.
    a = [r * pitch + K for r, c in cells]
    b = [K * pitch + c for r, c in cells]
    c_out = [r * pitch + c for r, c in cells]
    assert a[lane] == ROW * pitch + K and b[lane] == K * pitch + COL
    counts = (sectors(a), sectors(b), sectors(c_out))

    label = "coalesced" if coalesced else "naive"
    print(f"{label:10} {warp:4} {lane:4} {counts[0]:6} {counts[1]:6} {counts[2]:7}")
    varying = b if coalesced else a
    print(f"  First four {'B' if coalesced else 'A'} word offsets: {varying[:4]}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pitch", type=int, default=4096,
                        help="FP32 words between row starts, including padding")
    args = parser.parse_args()
    if args.pitch < 4096:
        parser.error("Each matrix has 4096 columns. Use a pitch of at least 4096.")

    # Verify that both assignments cover exactly the same output tile.
    indices = range(SIDE)
    expected = {(r, c) for r in indices for c in indices}
    for coalesced in (False, True):
        actual = {output(w, i, coalesced) for w in indices for i in indices}
        assert actual == expected

    print(f"C[17, 2] at k = 3, row pitch = {args.pitch} FP32 words")
    print("Sectors requested per warp instruction")
    print("Mapping    warp lane A load B load C store")
    naive = trace(args.pitch, False)
    packed = trace(args.pitch, True)
    assert naive == (32, 1, 32)
    # A run of 32 consecutive words spans four sectors only if aligned.
    b_shift = (K * args.pitch) % WORDS_PER_SECTOR
    c_shift = (ROW * args.pitch) % WORDS_PER_SECTOR
    assert packed == (1, 4 + bool(b_shift), 4 + bool(c_shift))
    print("One sector holds eight floats. All lanes can also share one word.")
    print(f"Row starts within a sector (in words): B[3] = {b_shift}, C[17] = {c_shift}")
    if b_shift or c_shift:
        print("An unaligned run of 32 floats crosses into a fifth sector.")
    print("These counts describe warp requests. Cache hits can reduce HBM traffic.")


if __name__ == "__main__":
    main()
