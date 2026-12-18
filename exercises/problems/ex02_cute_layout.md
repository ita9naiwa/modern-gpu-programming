# ex02 · Chapter 2 · CuTe layout algebra

Draw four rows and three columns. Number the cells down the first column before moving to the next. Keep the cell numbers separate from the memory offsets.

> [Chapter 2 · Four layout operations on a 4×2 tile](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p03)

[Chapter 2](../../chapters/ch02.md) · [Lab](../../labs/ch02/) · [Core solutions](../solutions/ex02_cute_layout.py) · [Practice solutions](../solutions/practice_ch02.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part1.py -k ex02`.

The core solutions use only the Python standard library.

> The definition of each operation follows `cute.coalesce`, `cute.composition`, `cute.complement`, `cute.logical_divide`, and `cute.logical_product` in CuTe Python (`cutlass.cute`).
> Write a layout as `Shape:Stride`, for example `(4,2):(2,8)`. Each item in a pair of parentheses is a **mode**, which is one axis of the layout. An integer index turns into coordinates in **colex** order (the column-major order, generalized). In colex order, the leftmost mode changes fastest.
> You must be able to check every answer yourself by substituting every index `i` into the mapping. A formula that looks right is not the same as the mapping function itself.

---

## Problem 1: Hand calculation of colex index to coordinates (★)

(a) Find the coordinate of index 11 for shape `(4,3)`. (b) Find the hierarchical coordinate (a nested tuple of coordinates) of index 11 for shape `((2,2),3)`.

Hint: Unpack the index in the order `(idx % s0, (idx // s0) % s1, …)`. For a hierarchical mode, unpack the inner part once more in the same way.

Answer format: `answer = ((3,2), ((1,1),2))`. Implementation: `idx2crd(idx, shape)`.

## Problem 2: Hand calculation of layout evaluation (★★)

For each of the three layouts, find the table of element offsets for each index: `(4,2):(2,8)`, the row-major layout `(2,3):(3,1)`, and `((2,2),3):((1,6),2)`.

Also find the `size` of each layout, which is the total number of logical elements. Find the `cosize` too. The cosize is the length of the memory span that holds all the mapped offsets, in elements.

Hint: `offset = Σ coord_k · stride_k`. If all strides are 0 or more, then `cosize = (offset of the last index) + 1`, in elements.

Answer format: The offset lists of length 8, 6, and 12, and `(size, cosize)`. Implementation: `layout_table`, `layout_eval`, and `cosize`.

## Problem 3: Hand calculation of coalesce (★★)

The operation `coalesce` rewrites a layout in its simplest form, and it keeps the same mapping. Coalesce these layouts: `(2,(1,6)):(1,(6,2))`, `(4,2):(1,4)`, `(4,2):(2,8)`, and `(4,2):(1,8)`.

Hint: First flatten the nested tuples into one level. Remove the modes of size 1. Then, for two neighboring modes, if `s_left · d_left == d_right`, merge them into one mode.

Answer format: `answer = ["12:1", "8:1", "8:2", "(4,2):(1,8)"]`. Implementation: `coalesce(layout)`.

## Problem 4: Coding composition (★★★★)

Implement `composition(A, B)`, where `(A∘B)(i) = A(B(i))`. For `A = (6,2):(8,2)` and `B = (4,3):(3,1)`, the result is `((2,2),3):((24,2),8)`.

Also find the composition of `A = (4,2):(1,4)` and `B = 4:2`. Then compare the result with `A(B(i))` that you compute by hand.

Hint: If the right operand B is a tuple, compose each mode separately. If B is a single layout `s:d`, walk through the modes of A from the left. Use the ceiling division (`ceil_div`) to skip ahead by the stride `d`, and consume the size `s`.

Two conditions must hold for the composition to be defined. (1) The remaining stride must divide evenly by the size of the current mode of A, or be smaller than it (`rest_stride % curr_shape == 0` or `rest_stride < curr_shape`). (2) The remaining size must divide evenly by the size of the new mode (`rest_shape % new_shape == 0`). If either condition fails, the composition is not defined.

Passing this check does not guarantee a correct result. Check the result by comparing `A(B(i))` with the composition for every `i` ([the divisibility problem in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p12)).

Answer format: The layout string and `all(A(B(i)) == (A∘B)(i))`. Implementation: `composition` and `same_function`. Example: the composition of `A = (4,2):(1,4)` and `B = 4:2` is `4:2`, with offsets 0, 2, 4, and 6.

## Problem 5: Hand calculation and coding of complement (★★★★)

`complement(L, M)` fills the holes (offsets that no index uses) that layout L leaves. It builds a complement that covers the range `[0, M)` with no holes.

(a) Find `complement(4:1, 24)`. (b) Find `complement(6:4, 24)`. (c) Find `complement(6:4, 48)`. (d) Find `complement((2,2):(1,4), 16)`.

For each case, check whether `(L, complement(L, M))` points to every integer in `[0, M)` exactly once. This property is called a bijection.

Hint: Sort the modes by stride in ascending order. Insert each hole factor (`current stride ÷ range covered so far`) as a new mode. At the end, append the remaining factor, `ceil(M / range covered)`.

Answer format: `answer = ["6:4", "4:1", "(4,2):(1,24)", "(2,2):(2,8)"]`. Implementation: `complement` and `is_bijection_onto`.

## Problem 6: Coding logical_divide and logical_product (★★★★)

`logical_divide` splits a layout into a tile (the first mode) and the repetitions of the tile (the second mode). `logical_product` repeats a base tile in the shape of another layout.

(a) Find `logical_divide((4,2,3):(2,1,8), 4:2)`. (b) Find `logical_product(2:1, 3:1)`. (c) Find `logical_product((2,2):(1,2), 3:1)`. For each, explain in one sentence what the first mode and the second mode mean.

Hint: `logical_divide(L,T) = L ∘ (T, complement(T, size(L)))`, and `logical_product(B,T) = (B, complement(B, size(B)·cosize(T)) ∘ T)`.

Answer format: `answer = ["((2,2),(2,3)):((4,1),(2,8))", "(2,3):(1,2)", "((2,2),3):((1,2),4)"]`. Implementation: `logical_divide` and `logical_product`.

## Problem 7: Find the bug in an index that uses row-major order (★★★)

The function below takes shape `(4,3)` and index 5. It returns `(1,2)`. But the correct colex coordinate in CuTe is `(1,1)`. What is wrong?

```python
def idx2crd(idx, shape):
    out = []
    for s in reversed(shape):           # ← ?
        out.append(idx % s)
        idx //= s
    return tuple(reversed(out))

print(idx2crd(5, (4, 3)))
```

Hint: Check which mode changes fastest. This function follows the row-major order of a C array, where the rightmost mode changes first.

Answer format: One sentence, plus an example where `buggy_idx2crd_rowmajor((…)) != idx2crd(…)`. The comparison implementation is in the solution module.

---

## Practice problems

> [Chapter 2](../../chapters/ch02.md) contains the same problems with step-by-step solutions.
> The seven practice problems below correspond to Chapter 2 problems 4, 5, 7, 9, 10, 11 and 12. The [extra set](ex02_extra_practice.md) covers the other six. Check the standard-library calculations with `python3 -m pytest -q exercises/test_practice_ch02.py` from the repository root.

### Practice 1 (★★): How much memory does a padded tile really use?

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p04)

Allocate a shared memory tile `(128,32):(1,136)`. Each FP16 element takes 2 B, and each column has 8 elements of padding.

The pipeline has 3 stages. Compare 8,192 B of data with the 8,688 B footprint per stage. Check your arithmetic with `padded_tile_report((128, 32), (1, 136), 2)`.

(a) Find the size and the cosize. Explain where 8,688 B per stage comes from.

(b) How many holes are there, and where are they?

(c) What is the extra number of bytes (B) for all 3 stages together?

(d) Find the offset of coordinate (100,5). Also find the coordinate and the offset of index 700.

(e) If the leading dimension (`ld`, the element stride between two neighboring columns) is 128 elements, what is the result of `coalesce`?

### Practice 2 (★★★): An epilogue that writes to only 256 addresses: a store through an overlapping layout

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p05)

In the epilogue (the final stage that writes accumulated results to memory), a bias broadcast layout `(128,256):(0,1)` applies the same bias value to every row. A developer also used this layout by mistake for the output tensor.

(a) How many distinct offsets are there, and how many times is each address written?

(b) Why does the result change from run to run (nondeterminism)?

(c) A typo in the tile layout gives `(4,8):(1,3)`. Find the first pair of colliding coordinates and the number of distinct offsets.

(d) If cosize is less than size, why is the mapping not injective (two different coordinates share one offset)? Find one counterexample to the converse: a case where cosize is at least size but the mapping is still not injective.

(e) Write a function that checks for collisions.

### Practice 3 (★★★): Why does the compiler emit LDG.E.64? Choose the vector load width for K = 4100

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p07)

A copy of the layout `((8,16),64):((1,8),lda)` for an A tile compiles to `LDG.E.64`, a 64-bit (8 B) load instruction. This is 4 FP16 elements. The element type is FP16, so each element is 2 B. Here, `lda` is the leading dimension of matrix A, which is the element stride between two neighboring columns.

(a) What is the result when you coalesce this layout?

(b) When `lda` is 4,096, 4,100, 4,104, or 4,101 elements, what is the largest vector width, in elements and in bytes?

(c) Why is the vector width 4 elements per load when `lda = 4,100` elements?

(d) What is the fix, and what does it cost?

(e) For FP32 (4 B per element), what is the largest vector width, in elements and in bytes?

### Practice 4 (★★★★): Design and check a TV layout by hand: overlap, holes, and contiguity

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p09)

A TV layout (thread-value layout) maps each thread to the value positions it owns in a tile. The layout `((8,4),4):((1,8),24)` splits an 8 × 16 element tile (cell number `m + 8n`) across 32 threads, with 4 values per thread.

This layout visits 24 cells twice and misses 24 cells. An **exact cover** visits every tile cell once, with no duplicates and no misses. An **exact-cover check** tests whether a layout achieves an exact cover.

(a) Use the exact-cover check to reproduce the number of duplicates and the number of misses.

(b) Which stride is wrong, and what is the correct value?

(c) Compose the correct TV layout with the row-major global memory layout `(8,16):(16,1)`. What is the result, and what are the offsets of thread 0?

(d) Redesign the TV layout so that the 4 values of a thread are contiguous. Find the composed result, and the offsets of threads 0 and 9.

(e) If global memory is column-major, how does the result change?

### Practice 5 (★★★★): A 1000 × 500 matrix in 128 × 64 tiles: edge tiles and waste

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p10)

Divide a 1000 × 500 element output matrix into 128 × 64 element tiles, one tile per CTA (cooperative thread array, the CUDA name for a thread block). A predicate is a condition mask that blocks memory accesses outside the boundary.

(a) What is the grid size (number of CTAs), and what is the valid size of the last tile?

(b) How many cells are wasted, and what percent of the total is wasted?

(c) What are the result and the size of `logical_divide(1000:1,128:1)`? How many cells go beyond 1000?

(d) Which CTA has the lowest percent of valid elements? Check the result by adding up the valid cells of all CTAs to get the total.

(e) How do you write a predicate that makes the boundary safe?

### Practice 6 (★★★★): Store an SM80 C fragment in row-major order: why the sector efficiency is 40%

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p11)

Store the output C fragment (FP16, 2 B per element) of the `SM80_16x8x16` MMA atom directly in row-major order. This MMA atom is the 16 × 8 × 16 matrix multiply instruction of the Ampere Tensor Core. Global memory moves data in 32 B sectors.

Inside one warp (32 lanes, or threads), the output TV layout `LayoutC_TV` is `((4,8),(2,2)):((32,1),(16,8))`. Here, `ldc` is the stride in elements between consecutive rows of output matrix C.

(a) What is the lane-to-(m,n) formula?

(b) For the first store instruction, how many 32 B sectors per warp does the store touch, and what is the bandwidth efficiency (%)? Compute both values for `ldc` = 8, 4,096, and 4,100 elements.

(c) Why is `ldc = 4100` worse than `ldc = 4096`?

(d) If the output is FP32 (4 B per element), what is the bandwidth efficiency (%) for `ldc = 4,096` elements?

(e) What are the limits of this model, and how can you improve it?

### Practice 7 (★★★★★): A composition that is wrong only for some tile sizes: a full scan to find the scope of the problem

[Worked solution in Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:p12)

Examine `cute.composition(A, (s:3))` on the row-major layout `A = (4,6):(6,1)`, where `s` is a compile-time `cutlass.Constexpr` integer.

Classify each case into three outcomes. **raised** means the check reports an error, **ok** means the composed result matches the hand calculation, and **silent** means the check passes with a wrong value.

With `s = 3`, the compile-time divisibility check raises an error. With `s = 4`, the check passes, but the result is silently wrong. If `s` is a dynamic runtime integer (`cutlass.Int32`), the static divisibility check is skipped, so both cases can be silently wrong.

(a) Compare the result that your implementation gives for `A ∘ (4:3)` with the hand-calculated `A(B(i))`.

(b) Write a function that classifies every `(s,d)` pair, with `d` in {1, 2, 3, 4, 6}, as raised, ok, or silent.

(c) What is the list of silent cases?

(d) Why is 3:3 rejected but 4:3 accepted?

(e) What defensive rule must the team set?
