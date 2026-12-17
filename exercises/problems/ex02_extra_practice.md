# Chapter 2 · Extra practice

These six layout exercises revisit problems 1, 2, 3, 6, 8 and 13 in Chapter 2.

Work through the [chapter](../../chapters/ch02.md) example first, then try the problems below. Compare your reasoning with the [worked solutions](../solutions/ex02_extra_solutions.md). From the repository root, run `python3 -m pytest -q exercises/test_practice_ch02_extra.py` to check the reference calculations.

Write a layout as `Shape:Stride`. Rank is the number of top-level modes, so `2:4` has rank 1 and `(2,3):(1,2)` has rank 2.

## Practice 1 · ★ Drill: holes in a 2x4 layout

Take the layout `L = (2,4):(1,4)`. The shape `(2,4)` has 2 rows and 4 columns. The stride `(1,4)` means that the first coordinate moves the offset by 1 element, and the second coordinate moves it by 4 elements. The colex order (the leftmost coordinate changes fastest) turns an index into a coordinate.

Here `size` is the total number of logical elements, and `cosize` is the memory span in elements (one past the largest offset).

(a) Find `size` and `cosize` of `L`.

(b) Find the offset of the coordinate `(1,2)`.

(c) Turn the index `i = 5` into a coordinate in colex order, then find its offset.

(d) List the holes (offsets in the memory range that no coordinate uses).

## Practice 2 · ★ Drill: merge the modes of a column-major 2x4 layout

Take the layout `L = (2,4):(1,2)`. This is a column-major 2x4 tile with no padding. Coalesce means: write the same function with fewer modes.

(a) Coalesce `L`. Is the new layout the same function as `L`?

(b) Find `size` and `cosize` of `L`.

(c) Find the coordinate and the offset of the index `i = 6`.

## Practice 3 · ★★ Mixed: coalesce, composition, complement, and divide on a 4x2 tile

Take the tile `A = (4,2):(1,4)`. Each column has 4 contiguous elements, and the next column starts at offset 4. This is a packed column-major 4x2 tile.

Composition `A ∘ B` evaluates `A(B(i))`, and the complement of a tile fills the holes it leaves up to a target size.

(a) Coalesce `A`.

(b) Compose `A` with `B = 2:4`, and check the first two values of `A(B(i))`.

(c) Find the complement of the tile `T = 4:1` inside a target size of 8 elements.

(d) Divide the vector `V = 8:1` by the tile `4:1`, and compare the result with `A`.

## Practice 6 · ★★★ Find the bug: a row-major tile in a copy that expects column-major

A copy routine stores a 4-row by 8-column FP16 tile (2 B per element) in shared memory. Each thread copies the 4 rows of one column with one 8 B store holding 4 FP16 values.

The routine indexes cells with `i = m + 4n` in colex order, and a teammate wrote the storage layout as `(4,8):(8,1)`. The copy works, but the stores run slowly and the profiler reports one value per store.

(a) Find the offsets of the indices `i = 0` to `7` in the teammate layout.

(b) Find `size` and `cosize`, and say whether coalesce changes the layout.

(c) Find the vector width, which is the number of FP16 values that one thread can load or store as one contiguous piece.

(d) Write the fixed layout. Check the same values for it.

## Practice 8 · ★★★ Read a TV layout: which lane holds C[5][3]?

A warp has 32 lanes (threads) that hold a 16-row by 8-column FP32 accumulator tile (partial sums of a matrix product). Each lane holds 4 values indexed by `v = v0 + 2·v1` for `v0, v1` in {0, 1}.

The tile is column-major, so cell `(m, n)` has offset `c = m + 16n`. The thread-value (TV) layout `((4,8),(2,2)):((32,1),(16,8))` takes `(lane, value)` combined as `lane + 32·v` and outputs that cell offset.

(a) Find the four cells that lane 0 holds, and write each one as `(m,n)`.

(b) Find the lane and the value index that hold `C[m=5][n=3]`.

(c) Show that the layout uses each of the 128 cells exactly once.

(d) Find the cells that lane 21 holds.

## Practice 13 · ★★★★★ Design: choose the leading dimension of a shared memory tile

A warp copies a 64-row by 32-column FP16 tile (2 B per element) into shared memory. The tile is column-major with layout `(64,32):(1,ld)`, where `ld` is the leading dimension (second-mode stride in elements).

In one step, thread `k` (`k = 0` to `7`) reads 8 FP16 values (16 B) from column `k`, rows 0 to 7, using one 16 B load. Two chunks conflict when they share the same 16 B bank group, given by `(byte address ÷ 16) mod 8`.

Choose `ld` from 64, 72, or 80 elements on a B300 (SM103) GPU. Each SM provides 228 KiB/SM (233,472 B/SM) of shared memory.

(a) For each `ld`, find the bank group of each thread `k` and the largest number of threads that share one group (the conflict degree).

(b) For each `ld`, find the cosize in elements, the size of one tile in bytes (B/tile), and the number of holes.

(c) Choose `ld`. For a 4-stage pipeline, compute the total bytes required and its percentage of the 228 KiB/SM capacity.
