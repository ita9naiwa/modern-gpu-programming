# Chapter 6 extra practice solutions

Worked solutions for the four extra practice problems in Chapter 6 (`chapters/ch06.md`: Practice 1, 2, 3, and 11). Run `python -m pytest -q exercises/test_practice_ch06_extra.py` from the book root to check every answer.

## Worked example: one swizzled offset by hand

In CuTe Python (`cutlass.cute`), `make_swizzle(3, 3, 3)` permutes an offset by XORing bits [8:6] into bits [5:3] while keeping bits [2:0] unchanged. Take byte address `0x1A8` = 424 B = `1 1010 1000` in binary.

- Bits [5:3] of 424: `424 ÷ 8 = 53`, and `53 mod 8 = 5` (binary `101`).
- Bits [8:6] of 424: `424 ÷ 64 = 6`, and `6 mod 8 = 6` (binary `110`).
- XOR bits [8:6] into bits [5:3]: `5 XOR 6 = 3` (binary `101 XOR 110 = 011`).
- Shift the source value 6 left by 3 bits to build the XOR mask: `6 × 8 = 48`. The swizzled byte address is `424 XOR 48 = 408 B = 0x198` (binary `1 1001 1000`).

For byte address `0x0C0` = 192 B = `0 1100 0000` in binary, bits [8:6] are `011` (decimal 3) and bits [5:3] are `000` (decimal 0). XORing gives `000 XOR 011 = 011` (decimal 3).

Shift 3 left by 3 bits to get the XOR mask `3 × 8 = 24`. The swizzled byte address is `192 XOR 24 = 216 B = 0x0D8` (binary `0 1101 1000`).

For byte address `0x2F8` = 760 B = `10 1111 1000` in binary, `760 ÷ 64 = 11` and `11 mod 8 = 3` (binary `011`), so bits [8:6] are 3. Bits [5:3] are `111` (decimal 7), so XORing gives `111 XOR 011 = 100` (decimal 4).

Shift 3 left by 3 bits to get the XOR mask `3 × 8 = 24`. The swizzled byte address is `760 XOR 24 = 736 B = 0x2E0` (binary `10 1110 0000`).

## Practice 1: Read the bank of each address from its bits

**(a)** Shared memory has 32 banks, each 4 B wide. To find the bank of a byte address, divide the address by 4 B per word to get the word index, then take that word index modulo 32 banks.

| address (B) | word index | word mod 32 = bank |
|---|---|---|
| 0 | 0 | 0 |
| 4 | 1 | 1 |
| 36 | 9 | 9 |
| 128 | 32 | 0 |
| 300 | 75 | 75 − 64 = 11 |
| 516 | 129 | 129 − 128 = 1 |

**(b)** The conflict degree is the largest number of distinct words that hit the same bank in one request. Count how many distinct words land in each bank from the table in (a).

Bank 0 holds word 0 (0 B) and word 32 (128 B), and bank 1 holds word 1 (4 B) and word 129 (516 B), so each holds 2 distinct words. Banks 9 and 11 hold 1 word each.

The largest count is 2, so the conflict degree is 2. The request takes 2 wavefronts.

**(c)** Dividing by 4 B per word drops bits [1:0], and taking modulo 32 keeps the next 5 bits, so bits [6:2] hold the bank index directly in binary.

Write 300 B as `256 + 32 + 8 + 4 = 1 0010 1100` in binary. Bits [6:2] form the 5-bit value `01011`, which is 8 + 2 + 1 = 11. This matches bank 11 from (a).

Common wrong answer: some readers take the bank from bits 1 and 0. Those bits give the byte inside one word, not the bank.

## Practice 2: A 4-bank toy tile: which row pitch removes the column conflict?

Lane r reads word P × r + 1. Its bank is that word mod 4.

**(a)** For row pitch `P = 4` words per row, compute `4 × r + 1` for lanes `r = 0, 1, 2, 3` to get words 1, 5, 9, and 13. Taking each word modulo 4 banks gives banks 1, 1, 1, and 1.

All 4 lanes hit bank 1 with 4 distinct words, so the conflict degree is **4**.

**(b)** For row pitch `P = 5` words per row, `5 × r + 1` gives words 1, 6, 11, and 16. Taking each word modulo 4 banks gives banks 1, 2, 3, and 0.

Every lane hits a different bank, so the conflict degree is **1**.

**(c)** For row pitch `P = 6` words per row, `6 × r + 1` gives words 1, 7, 13, and 19. Taking each word modulo 4 banks gives banks 1, 3, 1, and 3.

Banks 1 and 3 each receive 2 distinct words, so the conflict degree is **2**.

Rule: for this toy, the conflict degree of a column read is gcd(P, 4), the greatest common divisor of P and 4. The values are gcd(4, 4) = 4, gcd(5, 4) = 1, and gcd(6, 4) = 2. They match (a) to (c).

## Practice 3: Paper swizzle: make_swizzle(1, 1, 2) on a 2 × 4 chunk tile

The offset is o = 8r + 2k + e. The bank group is (o ÷ 2) mod 4. `make_swizzle(1, 1, 2)` XORs bit 3 into bit 1 and keeps bit 0.

**(a)** For column k = 0, evaluate rows 0 and 1 with e = 0.

- Row 0: o = 0 = 0000. Bit 3 is 0, so nothing changes. The group is 0 before and 0 after.
- Row 1: o = 8 = 1000. Bit 3 is 1, so bit 1 flips: 1000 XOR 0010 = 1010 = 10. The group before is (8 ÷ 2) mod 4 = 0. The group after is (10 ÷ 2) mod 4 = 5 mod 4 = 1.

Before the swizzle, both rows hit group 0, so the conflict degree is **2**. After the swizzle, the rows hit groups 0 and 1, so the conflict degree is **1** (no conflict).

**(b)** Row 1 has offsets `o = 8 × 1 + 2k + 0 = 8 + 2k` for k = 0, 1, 2, 3. These are 8, 10, 12, and 14, which are 1000, 1010, 1100, and 1110 in binary. Each has bit 3 = 1, so bit 1 flips: 8 goes to 10, 10 goes to 8, 12 goes to 14, and 14 goes to 12.

The groups after the swizzle are (10 ÷ 2) mod 4 = 1, (8 ÷ 2) mod 4 = 0, (14 ÷ 2) mod 4 = 3, and (12 ÷ 2) mod 4 = 2. All four differ, so the row read is conflict-free. The swizzle only moves chunks inside the same row.

**(c)** For column k = 1, evaluate rows 0 and 1 with e = 0.

- Row 0: offset 2 = 0010. Bit 3 is 0, so it stays 2. The group is (2 ÷ 2) mod 4 = 1.
- Row 1: offset 10 = 1010 before the swizzle. Its group is 1. After the swizzle it becomes 1000 = 8, with group 0.

Before the swizzle, both rows hit group 1, so the conflict degree is **2**. After the swizzle, the rows hit groups 1 and 0, so the conflict degree is **1** (no conflict). After the swizzle, columns k = 2 and k = 3 also give conflict degree 1.

## Practice 11: Compose a layout with a swizzle: one swizzle, two layouts, two offsets

In CuTe Python, `cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, outer)` evaluates the outer layout first to get an element offset (`cute.crd2idx((r, c), outer)`), then applies `make_swizzle(3, 3, 3)` by XORing bits [8:6] into bits [5:3] (Chapter 2 covers layout evaluation and composition). Shifting the 3-bit value of bits [8:6] left by 3 bits gives the XOR mask (bits [8:6] × 8).

**(a) Row-major, (8, 64):(64, 1), offset = 64r + c.**

| coordinate | offset before (9-bit binary) | bits 8 to 6 | XOR mask (× 8) | offset after |
|---|---|---|---|---|
| (1, 0) | 64 = 001000000 | 001 = 1 | 8 | 64 XOR 8 = **72** |
| (3, 2) | 194 = 011000010 | 011 = 3 | 24 | 194 XOR 24 = **218** |
| (5, 18) | 338 = 101010010 | 101 = 5 | 40 | 338 XOR 40 = **378** |
| (7, 63) | 511 = 111111111 | 111 = 7 | 56 | 511 XOR 56 = **455** |

Row-major offsets before the swizzle: 64, 194, 338, and 511. After the swizzle: 72, 218, 378, and 455.

**(b) Column-major, (8, 64):(1, 8), offset = r + 8c.**

| coordinate | offset before (9-bit binary) | bits 8 to 6 | XOR mask (× 8) | offset after |
|---|---|---|---|---|
| (1, 0) | 1 = 000000001 | 000 = 0 | 0 | **1** |
| (3, 2) | 3 + 16 = 19 = 000010011 | 000 = 0 | 0 | **19** |
| (5, 18) | 5 + 144 = 149 = 010010101 | 010 = 2 | 16 | 149 XOR 16 = **133** |
| (7, 63) | 7 + 504 = 511 = 111111111 | 111 = 7 | 56 | 511 XOR 56 = **455** |

Column-major offsets before the swizzle: 1, 19, 149, and 511. After the swizzle: 1, 19, 133, and 455.

**(c)** In row-major, the row sits in bits 6 to 8, because the row pitch is 64. So the XOR mask comes from the row number mod 8. In column-major, the row sits in bits 0 to 2, and the column sits in bits 3 and up. Then bits 6 to 8 hold column bits, so the XOR mask comes from the column. The same swizzle gives different results because the layout put the row in different bits.

Check the two orders in Python, then compare the composed layouts with [the CuTe Python lab](../../labs/ch06/cute.py).

```python
from exercises.solutions.practice_ch06 import (
    row_major_offset, col_major_offset, compose_swizzle,
)

coords = ((1, 0), (3, 2), (5, 18), (7, 63))
for layout in (row_major_offset, col_major_offset):
    print([compose_swizzle(layout(r, c)) for r, c in coords])
```

**Common mistake.** A swizzle takes a one-dimensional offset. In `cute.make_composed_layout(sw, 0, layout)`, the inner layout maps the coordinate to an offset first. Then `sw = cute.make_swizzle(3, 3, 3)` maps that offset to the physical location.
