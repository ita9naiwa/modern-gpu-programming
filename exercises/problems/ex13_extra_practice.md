# Chapter 12 extra practice problems: CuTe DSL in Python (`ch13` semantic ID)

These sixteen problems accompany Chapter 12 (`chapters/ch12.tex`, `ch13` semantic ID). They progress from small drills on a 2x4 tile to repair and design problems for B300 kernels.

Work each problem on paper first. The step-by-step solutions are in `solutions/ex13_extra_solutions.md`. Run the checks from the book root with `python3 -m pytest -q exercises/test_practice_ch13_extra.py`.

Shorthand: `B` is one byte. `KiB` is 1,024 B. A layout `shape:stride` maps a coordinate to an offset with the inner product of the coordinate and the stride. Colex order means the first coordinate changes fastest.

## Extra 1 · ★ Drill: make_layout, size, and cosize on a 2x4 tile

Take the layout `A = cute.make_layout((2, 4), stride=(4, 1))`. It is a row-major 2x4 tile. Each row has 4 contiguous elements, and the next row starts 4 elements later. Here `size` is the number of logical elements, and `cosize` is one past the largest offset.

(a) Find `size(A)` and `cosize(A)`. Does A have holes?
(b) Find the offset of the coordinate (1, 2).
(c) Turn the index 3 into a coordinate in colex order, then find its offset.

## Extra 2 · ★ Drill: coalesce a 2x4 layout with a gap

Take `B = cute.make_layout((2, 4), stride=(2, 4))`. Mode 0 has shape 2 and stride 2. Its span is 4, which equals the stride of mode 1. Coalesce means: write the same function with fewer modes.

(a) Write `cute.coalesce(B)`. Is it the same function as B? Check all 8 indices.
(b) Find `size` and `cosize` of the coalesced layout. Does it still have holes?
(c) Find the offset of the index 6.

## Extra 3 · ★ Drill: composition with a tiler

Take the column-major 2x4 tile `A = cute.make_layout((2, 4), stride=(1, 2))`. Take the tiler `T = cute.make_layout(4, stride=2)`, which has shape 4 and stride 2. The composition `R = cute.composition(A, T)` gives `R(c) = A(T(c))` for each index c.

(a) Compute `T(c)` and `A(T(c))` for c = 0, 1, 2, 3. List the four offsets of R.
(b) Write R as `shape:stride`. What is `size(R)`?
(c) Index 3 of R gives an offset. Which coordinate of A does the index 6 have in colex order?

## Extra 4 · ★ Drill: local_tile on a 4x8 row-major tensor

A global tensor `G = cute.make_layout((4, 8), stride=(8, 1))` holds FP16 values in row-major order. Call `cute.local_tile(G, (2, 4), (1, 1))`. The tile coordinate (1, 1) picks the tile in row block 1 and column block 1.

(a) Find the start offset of the tile in G.
(b) Write the tile layout as `shape:stride`. List its 8 offsets, in index order, relative to G.
(c) How many tiles does G hold with this tile shape? Write the strides of the tile-count modes in `cute.zipped_divide(G, (2, 4))`.

## Extra 5 · ★ Drill: make_swizzle on eight offsets

Take `S = cute.make_swizzle(1, 0, 2)` (MLIR `S<1,0,2>`). The mask is `((1 << 1) - 1) << (0 + 2) = 4`. The rule is `x XOR ((x AND 4) >> 2)`. In words, bit 2 of x flips bit 0.

Apply S to the eight offsets 0 through 7 of a 2x4 tile.

(a) Write the eight swizzled offsets in index order.
(b) Which offsets move, and which stay?
(c) Apply S a second time to the same eight offsets. What do you get, and why?

## Extra 6 · ★★ Mixed: layout plus swizzle on an 8x8 FP32 tile

Take the row-major layout `L = cute.make_layout((8, 8), stride=(8, 1))`. It describes an 8x8 FP32 tile using word offsets (one word is 4 B). Compose it with `S = cute.make_swizzle(3, 0, 3)` through `cute.make_composed_layout(S, 0, L)`.

A composed layout first computes `L(c)`, then applies `S` to that offset. A bank is the word offset modulo 32. Eight threads read column 0 together, with thread r reading row r.

(a) List the 8 word offsets of the column read without the swizzle. How many wavefronts does the read need? A wavefront count is the largest number of different words that land in one bank.
(b) List the 8 word offsets of the column read with the swizzle. How many wavefronts does the read need now?
(c) Find the composed offset of the coordinate (3, 0).

## Extra 7 · ★★ TV layout: which thread holds a tile element

A 4x4 FP32 tile is stored in column-major order, so the tile index of `(row r, column c)` is `r + 4c`. Four threads each hold four values.

Their TV layout (thread-value layout) is `((2, 2), (2, 2)):((1, 8), (4, 2))`, where mode 0 is the thread and mode 1 is the value. Thread t has coordinate `(t mod 2, t div 2)`, and value v has coordinate `(v mod 2, v div 2)`. The TV layout maps each `(thread, value)` pair to a tile index.

(a) Which thread and which value hold the tile element (row 1, column 2)?
(b) Which four tile elements, as (row, column) pairs, does thread 0 hold? List them in value order 0 to 3.
(c) Do the 16 (thread, value) pairs cover every tile element exactly once?

## Extra 8 · ★★ Budget: stages and SMEM for a 128x256x64 BF16 tile

A B300 (SM103) CTA computes a tile with 128 rows, 256 columns, and K = 64 from BF16 inputs (2 B/element). Each pipeline stage loads a 128x64 A tile and a 256x64 B tile. The epilogue stages C in two 128x32 FP16 buffers (2 B/element) for a TMA (Tensor Memory Accelerator) store.

Use these B300 limits: 232,448 B/CTA (227 KiB/CTA), 233,472 B/SM (228 KiB/SM), 1,024 B/CTA (1 KiB/CTA) of driver reserve, and 512 TMEM (Tensor Memory) columns/SM. Use one accumulator buffer of 256 FP32 columns.

The stage count is `(232,448 - 2 x (1,024 + C bytes)) // bytes per stage`. The barrier region holds 16 B per stage, 16 B per accumulator buffer, and 16 B for the TMEM handle, rounded up to a multiple of 128 B.

(a) Find the bytes per stage for A, for B, and in total.

(b) Find the number of stages and the total SMEM of the CTA.

(c) How many CTAs fit on one SM by SMEM? How many fit by TMEM? What is the limit on one SM?

## Extra 9 · ★★ Budget: TMEM columns for a double-buffered accumulator

Each accumulator buffer holds one FP32 value per row and per column of N. With 128 rows, one buffer needs N TMEM columns. Use two accumulator buffers, so a CTA needs 2 x N columns.

The allocation rule is a power of 2 from 32 to 512. The SM has 512 columns in total. Take M = 128, K = 64, and N = 64, 96, 160, 224, and 320.

(a) For N = 64 and N = 96, find the columns needed, the columns allocated, and how many CTAs fit on one SM by TMEM alone.
(b) Do the same for N = 160 and N = 224.
(c) Explain what happens for N = 320.

## Extra 10 · ★★★ Compile-time vs runtime: which numbers are Constexpr

A kernel uses FP16 tiles of 128x64 for A and 128x64 for B in each stage. The epilogue has no C staging.

The stage count sets the size of the SMEM array, so the code needs it at compile time, as a `cutlass.Constexpr` value. The K extent is a runtime value. Use the same budget formula as Extra 8, with C bytes equal to 0.

(a) Find the stage count. Why must this value be `Constexpr`?
(b) The K loop runs `ceil_div(K, 64)` iterations. Find this count for K = 4096, 1000, and 64.
(c) A host calls the kernel with K = 4096, 1000, 4096, and 64. When the loop count is `Constexpr`, how many compiled variants does the host need? How many would it need if the loop count were a runtime value?

## Extra 11 · ★★★ Repair: a wrong stride in a 64x8 tile

A kernel stages a 64x8 FP16 tile in SMEM. The intended row-major layout is `cute.make_layout((64, 8), stride=(8, 1))`. A later edit changed it to `cute.make_layout((64, 8), stride=(64, 1))`. The tests pass on small inputs, but the kernel writes past the SMEM allocation for the tile.

(a) Find `size` and `cosize` of the intended layout, in elements and in bytes.
(b) Find `size` and `cosize` of the edited layout, in elements and in bytes. What is the offset of its last element?
(c) Write the one-line fix for the layout in the buggy sketch below.

*Buggy sketch (fragment only)*

```
tile = cute.make_layout((64, 8), stride=(64, 1))         # wrong row stride
sTile = smem.allocate_tensor(cutlass.Float16, tile, 128)
```

## Extra 12 · ★★★ Repair: a static tile count that drops the last tile

A kernel is compiled for row tiles of 64 rows. The host passes a tensor with M = 100 rows. The code computes the number of row tiles as `M // 64`.

(a) How many row tiles does the code launch? How many rows does it process?
(b) How many row tiles does the data need? How many rows are in the last tile?
(c) Tile the shape (100, 64) with the tile (64, 64). How many row tiles do you get, and which rows does the last tile hold? Fix the buggy line below with `ceil_div`, and explain how to mask rows past the end.

*Buggy sketch (fragment only)*

```
num_row_tiles = M // 64                                   # drops the last partial tile
```

## Extra 13 · ★★★ Repair: an expect_tx byte count for an A and B stage

A producer loads one stage of a 128x192x64 BF16 tile with TMA. The A tile is 128x64 and the B tile is 192x64, both in BF16 (2 B per element). The code sets the transaction byte count of the stage to the A bytes only.

(a) Find the bytes of the A tile, the B tile, and the whole stage.
(b) The barrier completes a phase when all expected bytes have arrived. What happens when the expected count is smaller than the bytes that arrive? Explain in two sentences.
(c) Fix the buggy byte count in the sketch below for one CTA (`atom_thr_size = 1`).

*Buggy sketch (fragment only)*

```
a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
self.num_tma_load_bytes = a_copy_size * atom_thr_size     # misses B bytes
```

## Extra 14 · ★★★ Repair: a missing fence before a TMA store

The C epilogue writes FP16 values from registers into an SMEM staging buffer. Then one warp starts a TMA store from that buffer. The sketch is this:

*Illustrative sketch (fragment only)*

```
cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
pipeline.sync(barrier_id=1)
if warp_idx == 0:
    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
```

The output tile is 128 rows by 256 columns in FP16. Each subtile is 32 columns wide. The staging area has two C buffers.

(a) How many subtiles does one tile have? How many bytes are in one subtile, and in the whole tile?
(b) How many bytes do the two C staging buffers hold?
(c) Name the proxy that writes the staging buffer and the proxy that reads it. Which fence is missing, and where must it go? Why does the bug show up only sometimes?

## Extra 15 · ★★★ Find the bank conflict in a 16x16 FP32 tile

A 16x16 FP32 tile is row-major with a row pitch of 16 words: `cute.make_layout((16, 16), stride=(16, 1))`. Sixteen threads read column 0 together, with thread r reading row r. A bank is the word offset modulo 32.

(a) List the 16 word offsets and their banks. How many wavefronts does one read need?
(b) Change the row pitch to 17: `cute.make_layout((16, 16), stride=(17, 1))`. List the banks again. How many wavefronts does one read need now?
(c) What does the padding cost in words and in bytes? Use the cosize of each layout.

## Extra 16 · ★★★ Design: choose the swizzle for an 8x64 FP16 tile

An FP16 tile has 8 rows and 64 columns. One row is 128 B, which is 8 chunks of 16 B, and each chunk holds 8 FP16 values.

Eight threads read chunk 0 from the 8 rows at once, with one 16 B chunk per thread. The element offset of (row r, column c) is `64r + c`.

Compare three layouts: no swizzle, `cute.make_swizzle(2, 3, 3)`, and `cute.make_swizzle(3, 3, 3)`. Each swizzle applies to the element offset, and a bank is the 4 B word offset modulo 32.

(a) With no swizzle, how many wavefronts does the 8-thread read need?
(b) With `cute.make_swizzle(2, 3, 3)` (`S<2,3,3>`), how many wavefronts does the read need?
(c) With `cute.make_swizzle(3, 3, 3)` (`S<3,3,3>`), how many wavefronts does the read need? Which layout do you choose for this tile?
