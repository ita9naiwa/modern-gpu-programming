# Chapter 2 (`ch05` semantic ID) extra practice solutions

Worked solutions for the six new practice problems. The tests in `exercises/test_practice_ch05_extra.py` verify each number.

## Solution: Practice 1 · ★ Drill: holes in a 2x4 layout

Start with a table of all offsets. A 2x4 table is small enough to write by hand. Each column `n` holds two coordinates `(0,n)` and `(1,n)`.

| n (column) | offset of (0,n) | offset of (1,n) |
|---|---|---|
| 0 | 0 = 0·1 + 0·4 | 1 = 1·1 + 0·4 |
| 1 | 4 = 0·1 + 1·4 | 5 = 1·1 + 1·4 |
| 2 | 8 = 0·1 + 2·4 | 9 = 1·1 + 2·4 |
| 3 | 12 = 0·1 + 3·4 | 13 = 1·1 + 3·4 |

**(a)** `size` counts the coordinates. It is 2 × 4 = 8 coordinates, so **size = 8**.

`cosize` counts the offsets from 0 up to the largest offset, plus one. The formula is 1 + (2−1)·1 + (4−1)·4 = 1 + 1 + 12 = 14, so **cosize = 14**. The memory range is 14 cells, but only 8 of them hold data.

**(b)** The table already gives the answer. Use the formula offset = 1·m + 4·n with m = 1 and n = 2. That is 1 + 8 = 9. So **the offset of (1,2) is 9**. You can check this in the table, row n = 2, second entry.

**(c)** In colex order, the first coordinate is the remainder of `i` divided by the first size, and the second coordinate is the quotient. Here 5 mod 2 = 1 and 5 ÷ 2 = 2 with remainder 1. So the coordinate is `(1,2)`. Check: 2 × 2 + 1 = 5. The offset is 9, the same as part (b). So **i = 5 gives (1,2) and offset 9**.

**(d)** The used offsets are 0, 1, 4, 5, 8, 9, 12, 13. The range is 0 to 13, which has 14 cells. The cells that no coordinate uses are 2, 3, 6, 7, 10, and 11. That is 14 − 8 = 6 holes. The first three columns each leave two empty cells after their two data cells, because the column stride is 4 and a column has only 2 data cells. The empty cells of the last column lie past offset 13, so they are not counted.

**Check.** The size is 8, the cosize is 14, and the holes are 6. Also, 8 + 6 = 14.

**Common mistake.** Some readers use `size` as the memory size. The memory needed is the cosize, here 14 cells, not 8.

## Solution: Practice 2 · ★ Drill: merge the modes of a column-major 2x4 layout

**(a)** Two neighboring modes can merge when the first mode's size times its stride equals the next mode's stride. That equality means the first mode ends right where the second mode starts.

Here the first mode has size 2 and stride 1, so its span is 2 × 1 = 2 elements. The second mode has stride 2, which matches that span. The two modes merge into one mode of size 2 × 4 = 8 elements with stride 1, giving the coalesced layout **8:1**.

Check that it is the same function. The offset of coordinate `(m,n)` in `L` is m + 2n. The colex index is i = m + 2n. So the offset equals i for every index from 0 to 7. The layout 8:1 also gives offset i. The function is the same.

**(b)** `size` = 2 × 4 = 8 coordinates. `cosize` = 1 + (2−1)·1 + (4−1)·2 = 1 + 1 + 6 = 8. The cosize equals the size, so this layout has no holes.

**(c)** Index 6 gives 6 mod 2 = 0 and 6 ÷ 2 = 3. The coordinate is `(0,3)`. The offset is 0·1 + 3·2 = 6. This matches the rule that the offset equals the index.

**Check.** The coalesced layout is 8:1 and the cosize is 8. The index 6 gives offset 6.

**Common mistake.** Some readers merge modes just because the shape looks neat, without checking the strides. Always test whether the first size times the first stride equals the second stride. In `(2,4):(1,2)`, 2 × 1 = 2 matches the second stride, so the modes merge. In `(2,4):(1,4)`, 2 × 1 = 2 does not equal 4, so they cannot merge.

## Solution: Practice 3 · ★★ Mixed: coalesce, composition, complement, and divide on a 4x2 tile

**(a)** The first mode has size 4 and stride 1. Its span is 4 × 1 = 4. The second stride is 4, so the two modes merge. The merged mode has size 4 × 2 = 8 and stride 1. The coalesced layout is **8:1**. The tile is one contiguous run of 8 offsets.

**(b)** Composition means `A(B(i))`. First find `B(i)`, then find `A` at that index. `B = 2:4` gives `B(0) = 0` and `B(1) = 4`.

For i = 0: `A(0) = 0`. For i = 1: `A(4)`. The index 4 in colex order has 4 mod 4 = 0 and 4 ÷ 4 = 1, so the coordinate is `(0,1)`. The offset is 0·1 + 1·4 = 4. So `A(B(1)) = 4`. The composed layout is **2:4**, with offsets 0 and 4.

**(c)** The complement of `T = 4:1` in size 8 lists where copies of the tile can start. The copies must not overlap and must fill the range [0, 8). The tile covers offsets 0 to 3. The next copy must start at offset 4. The complement is **2:4**, with starts 0 and 4. Together the two copies cover 0 to 7.

**(d)** Logical divide splits the vector into one tile mode and one rest mode. The tile is `4:1`, which is the first mode. The rest is the list of tile starts, which is `2:4`, the second mode. So `8:1` divided by `4:1` gives **(4,2):(1,4)**. This is the same layout as `A`. So `A` is the divided form of the vector `8:1`.

**Check.** Part (a) gives 8:1, which is the vector in part (d). Part (b) gives offsets 0 and 4, which are the starts in part (c). Part (d) gives back `A`.

**Common mistake.** In part (c), some readers write the complement as `4:1`. That is the tile itself. The complement is the list of starts, here `2:4`.

## Solution: Practice 6 · ★★★ Find the bug: a row-major tile in a copy that expects column-major

A vector store needs the values to be next to each other in memory. So the first step is to see whether the four values of one column are next to each other.

**(a)** The offset of `(m,n)` in `(4,8):(8,1)` is 8m + n. This layout is row-major. For column 0 (indices 0 to 3), the coordinates are (0,0), (1,0), (2,0), and (3,0). Their offsets are 0, 8, 16, and 24. For column 1 (indices 4 to 7), the offsets are 1, 9, 17, and 25.

The values of one column are 8 elements apart, which is 8 elements × 2 B/element = 16 B apart. They are not contiguous.

**(b)** `size` = 4 × 8 = 32. `cosize` = 1 + (4−1)·8 + (8−1)·1 = 1 + 24 + 7 = 32. The cosize equals the size, so there are no holes and no wasted cells.

Coalesce checks whether the first mode size times its stride equals the next stride. Here 4 × 8 = 32, but the next stride is 1. So the modes do not merge, and the layout stays **(4,8):(8,1)**.

**(c)** The first mode has stride 8 elements, not 1 element. Because the four values in one column are not contiguous, each value needs its own store. The vector width is **1 FP16 value (2 B/store)**, which explains why the profiler reports one value per store.

**(d)** Use the column-major layout `(4,8):(1,4)`. Its offsets for column 0 are 0, 1, 2, and 3. For column 1, they are 4, 5, 6, and 7. The cosize is 1 + 3·1 + 7·4 = 1 + 3 + 28 = 32, so again there are no holes.

Coalesce now gives `32:1`, because 4 × 1 = 4 matches the next stride. The whole tile is one contiguous run of 32 elements × 2 B/element = 64 B/tile. Each thread stores its 4 values in one 4 × 2 B/element = 8 B/store operation, so the vector width is **4 FP16 values (8 B/store)**.

**Check.** The bad layout has size 32, cosize 32, and vector width 1. The fixed layout has size 32, cosize 32, coalesced form 32:1, and vector width 4.

**Common mistake.** Some readers look at the cosize first and conclude that the layout is fine because it has no holes. A layout can have no holes and still be slow. The problem here is the order of the values, not the amount of memory.

## Solution: Practice 8 · ★★★ Read a TV layout: which lane holds C[5][3]?

A TV layout answers the question "which lane and value hold this cell?" Read the layout one mode at a time. Then convert each offset into a row and a column.

**(a)** Lane 0 has lane mod 4 = 0 and lane ÷ 4 = 0. So its offset from the thread mode is 0. The value mode adds 16·v0 + 8·v1. The four values are:

| value index v | v0, v1 | cell offset | (m, n) |
|---|---|---|---|
| 0 | 0, 0 | 0 | (0, 0) |
| 1 | 1, 0 | 16 | (0, 1) |
| 2 | 0, 1 | 8 | (8, 0) |
| 3 | 1, 1 | 24 | (8, 1) |

To convert, use m = offset mod 16 and n = offset ÷ 16. For offset 24, 24 mod 16 = 8 and 24 ÷ 16 = 1. So lane 0 holds **(0,0), (0,1), (8,0), and (8,1)**.

**(b)** Separate the offset into its row and column parts first. The thread part is `32·(lane mod 4) + ⌊lane / 4⌋`, and the value part is `16·v0 + 8·v1`.

In column-major order with 16 rows, every multiple of 16 changes only the column. Because `⌊lane / 4⌋` ranges from 0 to 7 and `8·v1` adds 0 or 8, the row is `m = ⌊lane / 4⌋ + 8·v1`. The remaining multiples of 16 give the column `n = 2·(lane mod 4) + v0`.

For `C[m=5][n=3]`, the column-major cell offset is `5 + 16 × 3 = 53`. We solve `⌊lane / 4⌋ + 8·v1 = 5` and `2·(lane mod 4) + v0 = 3`.

From the column equation, `v0 = 1` and `lane mod 4 = 1`. From the row equation, `v1 = 0` and `⌊lane / 4⌋ = 5`, which gives `lane = 4 × 5 + 1 = 21` and value index `v = v0 + 2·v1 = 1`. So **lane 21 and value index 1 hold `C[5][3]`** (cell offset 53).

Check: the offset of lane 21 with value 1 is 32·1 + 5 + 16 = 53.

**(c)** Show that the map from `(lane, value)` to `(m, n)` is one-to-one. In the row formula `⌊lane / 4⌋ + 8·v1`, the lane term covers 0 to 7 and `8·v1` adds 0 or 8, so the row covers 0 to 15. In the column formula `2·(lane mod 4) + v0`, the lane term covers the even columns 0, 2, 4, and 6 and `v0` adds 0 or 1, so the column covers 0 to 7.

A warp has 32 lanes/warp and each lane holds 4 values/lane, giving `32 × 4 = 128` pairs. Given any cell `(m, n)`, the pair is forced: `v1 = 1` when `m ≥ 8`, `⌊lane / 4⌋ = m mod 8`, `v0 = n mod 2`, and `lane mod 4 = ⌊n / 2⌋`. So the 128 pairs cover every cell of the 16 × 8 tile (128 cells/tile) exactly once.

**(d)** For lane 21, lane mod 4 = 1 and ⌊21 / 4⌋ = 5. The four values give these cells:

| value index v | cell offset | (m, n) |
|---|---|---|
| 0 | 37 | (5, 2) |
| 1 | 53 | (5, 3) |
| 2 | 45 | (13, 2) |
| 3 | 61 | (13, 3) |

The thread part is 32 × 1 + 5 = 37. The value offsets add 0, 16, 8, and 24. So lane 21 holds rows 5 and 13, and columns 2 and 3.

**Check.** Lane 21, value 1 gives cell 53, which is `C[5][3]`. The 128 cells are each used once.

**Common mistake.** Some readers read the mode shapes as a plain row-major layout. The first mode of the thread part is `(4,8)`, so the first index is the fastest in colex order. Read it that way.

## Solution: Practice 13 · ★★★★★ Design: choose the leading dimension of a shared memory tile

The design has two goals. Each step must avoid bank conflicts. The memory waste must stay small. The steps below compare three choices with the same arithmetic.

**(a)** Thread k reads column k, starting at row 0. The element offset is `ld·k`, because the column stride is `ld`. Each element is 2 B, so the byte address is 2·ld·k. The bank group is `(2·ld·k ÷ 16) mod 8`.

| ld (elements) | Byte address of thread k (B) | Bank group for k = 0 to 7 | Conflict degree (threads/group) |
|---|---|---|---|
| 64 | 128·k B | 0, 0, 0, 0, 0, 0, 0, 0 | **8** |
| 72 | 144·k B | 0, 1, 2, 3, 4, 5, 6, 7 | **1** (no conflict) |
| 80 | 160·k B | 0, 2, 4, 6, 0, 2, 4, 6 | **2** |

For `ld = 64` elements, `(2 B/element × 64k elements) ÷ 16 B/group = 8k`, and `8k mod 8 = 0`. All 8 threads hit group 0, so the conflict degree is **8**.

For `ld = 72` elements, `(2 B/element × 72k elements) ÷ 16 B/group = 9k`, and `9k mod 8 = k`. The 8 threads hit 8 different groups, so the conflict degree is **1** (no conflict).

For `ld = 80` elements, `(2 B/element × 80k elements) ÷ 16 B/group = 10k`, and `10k mod 8 = 2k mod 8`, which gives 0, 2, 4, 6, 0, 2, 4, 6. Two threads share each used group, so the conflict degree is **2**.

**(b)** The cosize of `(64,32):(1,ld)` is 1 + (64−1)·1 + (32−1)·ld = 64 + 31·ld.

For `ld = 64` elements: cosize is `64 + 31 × 64 = 2,048 elements/tile`, which is `2,048 elements/tile × 2 B/element = 4,096 B/tile`. The logical size is `64 × 32 = 2,048 elements/tile`, so there are 0 holes and 0% waste.

For `ld = 72` elements: cosize is `64 + 31 × 72 = 2,296 elements/tile`, which is `2,296 elements/tile × 2 B/element =` **4,592 B/tile**. That leaves `2,296 − 2,048 = 248 holes/tile` (`248 elements × 2 B/element = 496 B/tile`), or `(496 B ÷ 4,096 B) × 100% = 12.11%` overhead over the ideal tile.

For `ld = 80` elements: cosize is `64 + 31 × 80 = 2,544 elements/tile`, which is `2,544 elements/tile × 2 B/element = 5,088 B/tile`. That leaves `2,544 − 2,048 = 496 holes/tile` (`496 elements × 2 B/element = 992 B/tile`), or `(992 B ÷ 4,096 B) × 100% = 24.22%` overhead over the ideal tile.

**(c)** Choose **ld = 72 elements**. It achieves a conflict degree of 1 (no bank conflict) with 12.11% padding overhead. By contrast, `ld = 64` has conflict degree 8, and `ld = 80` has conflict degree 2 with twice the padding overhead of `ld = 72`.

Each pipeline stage holds one tile of A (`4,592 B/stage`), so a 4-stage pipeline uses `4 stages × 4,592 B/stage =` **18,368 B/CTA**. On B300 (SM103), each SM provides `228 KiB/SM` (`228 KiB/SM × 1,024 B/KiB = 233,472 B/SM`) of shared memory. The 4-stage pipeline uses `(18,368 B/CTA ÷ 233,472 B/SM) × 100% =` **7.87%** of one SM's capacity, leaving plenty of room.

All three values of `ld` are multiples of 8, so each column start is a multiple of 16 B. The 16 B loads are aligned in all three cases.

**Check.** `ld = 72` gives groups 0 to 7 (no conflict), cosize 2,296, one tile of 4,592 B, and four stages of 18,368 B, which is 7.87% of 233,472 B/SM.

**Common mistakes.**

(1) Some readers pick the smallest waste, which is `ld = 64`. They forget that it has conflict degree 8.

(2) Some readers use 228 KiB as 228,000 B. A KiB is 1,024 B, so 228 KiB is 233,472 B.

(3) Some readers take the bank group from the byte address itself, not from the address divided by 16. The group must come from the 16 B chunk.

