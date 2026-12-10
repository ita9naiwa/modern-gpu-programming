# Chapter 12 extra practice: worked solutions (`ch13` semantic ID)

Each solution starts with the reason for the step. Then it writes every intermediate value. The problems are in `problems/ex13_extra_practice.md`. The parts (a), (b), and (c) follow the parts of each problem.

Constants used in the budget problems:

- **232,448 B/CTA (227 KiB/CTA):** the largest shared memory (SMEM) that one cooperative thread array (CTA) can request on B300 (SM103). The chapter's B300 tables give this limit.
- **233,472 B/SM (228 KiB/SM):** the SMEM capacity of one SM on B300 (SM103). The ncu report line "Shared Memory Configuration Size" shows 233.47 Kbyte for this value. ncu prints decimal kilobytes here (1 Kbyte = 1,000 B).
- **1,024 B/CTA (1 KiB/CTA):** the driver SMEM reserve for each CTA. The ncu report line "Driver Shared Memory Per Block" shows 1.02 Kbyte for this value (decimal, as above).
- The official dense GEMM example also uses 1,024 B/CTA for its pipeline barriers. The chapter cites that example. The budget formulas below use only the driver reserve of 1,024 B/CTA.
- **512 columns/SM:** the Tensor Memory (TMEM) column count of one SM. One column holds one 32-bit value for each of the 128 lanes, so one column is 128 lanes x 4 B/lane = 512 B. The total TMEM is 512 columns/SM x 512 B/column = 262,144 B/SM (256 KiB/SM). The Chapter 9 TMEM section gives the column count.

## Extra 1 solution: make_layout, size, and cosize on a 2x4 tile

*Why:* `size` counts the logical elements. `cosize` is the offset of the last element plus one. If `cosize` is larger than `size`, the layout has holes.

*Work:* The shape is (2, 4), so `size = 2 x 4 = 8`. The stride is (4, 1). The last coordinate is (1, 3), and its offset is `1 x 4 + 3 x 1 = 7`. So `cosize = 7 + 1 = 8`.

(a) `size(A) = 8` and `cosize(A) = 8`. The two numbers are equal, so there are no holes. Each offset from 0 to 7 is used once.

(b) The coordinate (1, 2) gives the offset `1 x 4 + 2 x 1 = 6`.

(c) In colex order the first coordinate changes fastest. For index 3, the first coordinate is `3 mod 2 = 1`, and the quotient is `3 // 2 = 1`. So the coordinate is (1, 1). Its offset is `1 x 4 + 1 x 1 = 5`.

## Extra 2 solution: coalesce a 2x4 layout with a gap

*Why:* Coalesce merges two modes when one mode's span equals the stride of the next mode. This keeps the same function but uses fewer modes.

*Work:* Mode 0 has shape 2 and stride 2, so its span is `2 x 2 = 4`. Mode 1 has stride 4. Since 4 equals 4, the modes merge. The merged mode has shape `2 x 4 = 8` and stride 2. So `B` coalesces to `8:2`.

(a) `cute.coalesce(B) = 8:2`. Check the 8 indices. In colex order, indices 0 to 7 map to coordinates (0,0), (1,0), (0,1), (1,1), (0,2), (1,2), (0,3), (1,3). Applying stride (2, 4) gives offsets 0, 2, 4, 6, 8, 10, 12, 14.

The coalesced layout `8:2` maps each index i from 0 to 7 to 2 x i, which is the same list. So both layouts are the same function.

(b) Both layouts have `size = 8`. The coalesced `cosize` is `2 x 7 + 1 = 15`, the same as `cosize(B)`. So the layout still has holes. Coalesce removes modes but not gaps.

(c) The index 6 in the coalesced layout gives the offset `6 x 2 = 12`. In the original layout, the colex coordinate of 6 is (0, 3), and its offset is `0 x 2 + 3 x 4 = 12`. The two values match.

## Extra 3 solution: composition with a tiler

*Why:* Composition chains two functions. The tiler T picks indices of A. Here R(c) = A(T(c)).

*Work:* The tiler T = 4:2 gives T(c) = 2c. So T(0..3) = 0, 2, 4, 6. The layout A = (2, 4):(1, 2) is column-major, so colex index i gives offset i for every i from 0 to 7. So `A(T(c)) = T(c)`. We check each one:

- A(0): coordinate (0, 0), offset 0.
- A(2): coordinate (0, 1), offset `0 x 1 + 1 x 2 = 2`.
- A(4): coordinate (0, 2), offset `0 x 1 + 2 x 2 = 4`.
- A(6): coordinate (0, 3), offset `0 x 1 + 3 x 2 = 6`.

(a) The composition offsets are A(T(c)) = 0, 2, 4, 6 for c = 0, 1, 2, 3.

(b) The offsets increase by 2, so R = `4:2`. The size is 4.

(c) Index 6 in colex order of A is coordinate (0, 3), which is the fourth column of the first row. R(3) = 6, and the coordinate (0, 3) is the one that gives offset 6.

## Extra 4 solution: local_tile on a 4x8 row-major tensor

*Why:* `local_tile` picks one tile from a larger tensor. The start offset of a tile is the offset of its first element. Each tile coordinate is multiplied by the tile shape. Here the tile shape is (2, 4).

*Work:* The tile coordinate is (1, 1). The first element of this tile is at the row `1 x 2 = 2` and the column `1 x 4 = 4`.

(a) The start offset is `2 x 8 + 4 x 1 = 20`.

(b) The tile layout is (2, 4):(8, 1). In colex order, indices 0 to 7 map to coordinates (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3). These give local offsets 0, 8, 1, 9, 2, 10, 3, 11. Adding the tile start offset of 20 elements gives the global offsets 20, 28, 21, 29, 22, 30, 23, 31.

(c) The tensor has `4 / 2 = 2` row blocks and `8 / 4 = 2` column blocks, so there are `2 x 2 = 4` tiles. Moving one row block jumps 2 rows at stride 8, which is `2 x 8 = 16`. Moving one column block jumps 4 columns at stride 1, which is `4 x 1 = 4`. So the result of `zipped_divide` is `((2, 4), (2, 2)):((8, 1), (16, 4))`, and the strides of the tile-count modes are (16, 4).

## Extra 5 solution: make_swizzle on eight offsets

*Why:* `cute.make_swizzle(b, m, s)` (`S<b,m,s>`) is an XOR. It takes `b` bits from position `m + s` and XORs them into position `m`. An XOR is its own inverse, so applying it twice gives the input back.

*Work:* With B = 1, M = 0, S = 2, the mask is `((1 << 1) - 1) << (0 + 2) = 1 << 2 = 4`. For x, the bit at position 2 is shifted down by 2 and XORed into bit 0.

(a) For x = 0 to 3, bit 2 is 0, so the offset stays the same.

For x = 4 to 7, bit 2 is 1, so bit 0 flips. The results are `4 XOR 1 = 5`, `5 XOR 1 = 4`, `6 XOR 1 = 7`, and `7 XOR 1 = 6`.

The list is 0, 1, 2, 3, 5, 4, 7, 6.

(b) The offsets 4, 5, 6, and 7 move. The offsets 0, 1, 2, and 3 stay. They are the first row of the 2x4 tile.

(c) The second application gives `5 XOR 1 = 4`, `4 XOR 1 = 5`, and so on. The list is 0 through 7 again. The reason is that the XOR of bit 0 with the same bit 2 cancels out. The swizzle has no information loss.

## Extra 6 solution: layout plus swizzle on an 8x8 FP32 tile

*Why:* With a row pitch of 8 words, rows 0 and 4 start in the same bank, and rows 1 and 5 do too. The swizzle moves each row to a different bank group. A wavefront count is the largest number of different words in one bank.

*Work:* The layout (8, 8):(8, 1) gives the word offset `8r + c`. For column 0, the offset is `8r`. So the 8 offsets are 0, 8, 16, 24, 32, 40, 48, 56.

The banks are the word offset modulo 32: 0, 8, 16, 24, 0, 8, 16, 24. Bank 0 gets the words 0 and 32, so two different words land in each of the four banks 0, 8, 16, and 24. The maximum is 2.

With `cute.make_swizzle(3, 0, 3)` (`S<3,0,3>`), the mask is `7 << 3 = 56`. The bits 3 to 5 of the offset are shifted down by 3 and XORed into bits 0 to 2. The offset `8r` has bits 3 to 5 equal to r, so the result is `8r XOR r`.

(a) The eight word offsets are 0, 8, 16, 24, 32, 40, 48, 56. The banks are 0, 8, 16, 24, 0, 8, 16, 24. The largest number of different words in one bank is 2. So the read needs 2 wavefronts.

(b) With the swizzle, the offsets are `8r XOR r`: 0, 9, 18, 27, 36, 45, 54, 63. Their banks are 0, 9, 18, 27, 4, 13, 22, 31. All 8 banks are different, so the read needs 1 wavefront.

(c) The coordinate (3, 0) has the layout offset `8 x 3 + 0 = 24`. The swizzle gives `24 XOR ((24 AND 56) >> 3) = 24 XOR 3 = 27`. The composed offset is 27.

## Extra 7 solution: TV layout, which thread holds a tile element

*Why:* A TV layout maps a pair (thread, value) to a tile index. To find the owner of an element, invert the map by checking each pair.

*Work:* The thread index is t = t0 + 2 x t1, where (t0, t1) = (t mod 2, t // 2). The value index is v = v0 + 2 x v1. The TV layout gives offset `t0 x 1 + t1 x 8 + v0 x 4 + v1 x 2`. The tile index of (row r, column c) is `r + 4c`, so the offset is the tile index.

(a) The tile element (row 1, column 2) has tile index `1 + 4 x 2 = 9`. We solve `t0 + 8 t1 + 4 v0 + 2 v1 = 9`, where each bit is 0 or 1. The term `8 t1` must be 8, so t1 = 1. The rest is `t0 + 4 v0 + 2 v1 = 1`, which forces t0 = 1, v0 = 0, and v1 = 0. Recombining gives thread `t = 1 + 2 x 1 = 3` and value `v = 0 + 2 x 0 = 0`. So **thread 3, value 0** holds this element.

(b) Thread 0 has t0 = 0 and t1 = 0, so its tile index depends only on `4 v0 + 2 v1`. Evaluating v = 0 to 3 gives these offsets. For v = 0 (v0 = 0, v1 = 0) the offset is 0. For v = 1 (v0 = 1, v1 = 0) the offset is 4. For v = 2 (v0 = 0, v1 = 1) the offset is 2. For v = 3 (v0 = 1, v1 = 1) the offset is 4 + 2 = 6.

The offsets are 0, 4, 2, 6. Each tile index `i` gives row `i mod 4` and column `i // 4`. So the elements are (0, 0), (0, 1), (2, 0), and (2, 1).

(c) The 16 pairs give the offsets `t0 + 8 t1 + 4 v0 + 2 v1` for all bits. Each bit pattern gives a different number from 0 to 15. So the 16 pairs cover every tile element exactly once.

## Extra 8 solution: stages and SMEM for a 128x256x64 BF16 tile

*Why:* The SMEM of one stage is the sum of all the A and B tiles. The stage count is the number of full stages that fit after the epilogue and the reserves. TMEM is a separate budget and must also hold the accumulator.

*Work:*

- A tile: `128 x 64 elements x 2 B/element = 16,384 B/stage`.
- B tile: `256 x 64 elements x 2 B/element = 32,768 B/stage`.
- Stage total: `16,384 B/stage + 32,768 B/stage = 49,152 B/stage`.
- C staging: two buffers of `128 x 32 elements x 2 B/element = 8,192 B/buffer`, or `16,384 B/CTA` in total.

(a) The A tile is 16,384 B/stage, the B tile is 32,768 B/stage, and one stage is 49,152 B/stage.

(b) The SMEM left after the reserves is `232,448 B/CTA - 2 x (1,024 B/CTA + 16,384 B/CTA) = 232,448 - 34,816 = 197,632 B/CTA`. The stage count is `197,632 // 49,152 = 4`, because `4 x 49,152 B = 196,608 B` fits and `5 x 49,152 B = 245,760 B` does not.

The barrier region is `16 B x 4 + 16 B x 1 + 16 B = 96 B/CTA`. This rounds up to 128 B/CTA. The total SMEM is `128 B + 16,384 B + 4 x 49,152 B = 213,120 B/CTA` (208.125 KiB/CTA).

(c) By SMEM, one CTA needs `213,120 B/CTA + 1,024 B/CTA = 214,144 B/CTA`. One B300 SM provides 233,472 B/SM (228 KiB/SM), and `233,472 // 214,144 = 1`. So one CTA fits by SMEM.

By TMEM, one accumulator buffer of N = 256 columns/CTA is already a power of 2, so the CTA allocates 256 columns/CTA. With 512 columns/SM, `512 // 256 = 2` CTAs fit by TMEM.

The smaller limit sets the count, so the limit on one SM is 1 CTA/SM.

## Extra 9 solution: TMEM columns for a double-buffered accumulator

*Why:* TMEM is a 512-column budget per SM. The allocation must be a power of 2 from 32 to 512. So a need of 129 columns allocates 256 columns.

*Work:* For each N, the columns needed are `2 x N`. The allocated count is the next power of 2, with a floor of 32. The CTAs by TMEM are `512 // allocated`, or 0 if the allocation is above 512.

(a) For `N = 64`, a CTA needs `2 x 64 = 128 columns/CTA` and allocates 128 columns/CTA. So `512 columns/SM // 128 columns/CTA = 4 CTAs/SM` fit.

For `N = 96`, a CTA needs `2 x 96 = 192 columns/CTA` and allocates 256 columns/CTA. So `512 columns/SM // 256 columns/CTA = 2 CTAs/SM` fit.

(b) For `N = 160`, a CTA needs `2 x 160 = 320 columns/CTA` and allocates 512 columns/CTA. So `512 columns/SM // 512 columns/CTA = 1 CTA/SM` fits.

For `N = 224`, a CTA needs `2 x 224 = 448 columns/CTA` and allocates 512 columns/CTA. So **1 CTA/SM** fits.

(c) For `N = 320`, a CTA needs `2 x 320 = 640 columns/CTA`. The next power of 2 is 1,024 columns/CTA. One SM has only 512 columns/SM, so the tile does not fit in TMEM at all (**0 CTAs/SM**). Fix this by splitting N, or by using one accumulator buffer.

## Extra 10 solution: compile-time vs runtime, which numbers are Constexpr

*Why:* A `Constexpr` value is known when the kernel is compiled. The compiler needs the SMEM array size, so the stage count must be known then. A loop bound can be a runtime value, because it only changes how many times the loop runs.

*Work:* For one stage, the A tile is `128 x 64 elements x 2 B/element = 16,384 B/stage`, and the B tile is also `16,384 B/stage`. One stage is `32,768 B/stage` in total. The C staging size is 0 B/CTA.

(a) The stage count is `(232,448 - 2 x (1,024 + 0)) // 32,768 = 230,400 // 32,768 = 7` stages. We check: `7 x 32,768 B/stage = 229,376 B` fits, and `8 x 32,768 B/stage = 262,144 B` does not. The count sets the size of the SMEM array, so it must be `Constexpr`.

(b) `ceil_div(K, 64)` rounds K up to a multiple of 64 and divides by 64.

- K = 4096: `4096 / 64 = 64`, so 64 iterations.
- K = 1000: `1000 / 64 = 15.6`, which rounds up to 16 iterations.
- K = 64: `64 / 64 = 1`, so 1 iteration.

(c) The calls use K = 4096, 1000, 4096, and 64. Their loop counts are 64, 16, 64, and 1. The distinct values are 64, 16, and 1.

With a `Constexpr` loop count, the host compiles 3 variants, one for each distinct value. With a runtime loop count, one compiled kernel serves all four calls.

## Extra 11 solution: a wrong stride in a 64x8 tile

*Why:* A layout's `cosize` tells you how far the offsets reach. An allocation must cover the cosize, not only the size.

*Work:* The intended layout is (64, 8):(8, 1). Its size is `64 x 8 = 512` elements. Its last coordinate is (63, 7), with offset `63 x 8 + 7 = 511`. So `cosize = 512`. In FP16 that is `512 elements x 2 B/element = 1,024 B`.

The edited layout is (64, 8):(64, 1). Its last coordinate (63, 7) has offset `63 x 64 + 7 = 4,039`. So `cosize = 4,040`.

(a) The intended layout has size 512 elements (1,024 B) and cosize 512 elements (1,024 B).

(b) The edited layout has size 512 elements (1,024 B) and cosize 4,040 elements (8,080 B). Its last element is at offset 4,039, which is byte 8,078. The allocation is only 1,024 B, so the writes go far past it.

(c) The fix is to set the row stride back to 8, which is the number of FP16 elements in one row. The layout becomes `cute.make_layout((64, 8), stride=(8, 1))`, which is the intended (64, 8):(8, 1). Its cosize returns to 512 elements/tile (1,024 B/tile), which matches the allocation.

## Extra 12 solution: a static tile count that drops the last tile

*Why:* Integer division by 64 rounds down. If M is not a multiple of 64, the last partial tile is lost. CuTe tiling rounds the tile count up instead. The out-of-bounds elements of the last tile are then masked with a predicate, so no data is lost and no access goes past the end.

*Work:* For M = 100 and a tile of 64 rows, the division gives `100 // 64 = 1`. The tiles cover rows 0 to 63. The data needs rows 64 to 99 too.

(a) The code launches 1 row tile. It processes 64 rows. The other `100 - 64 = 36` rows are never written.

(b) The data needs `ceil_div(100, 64) = 2` row tiles, because `100 / 64 = 1.56` rounds up to 2. The last tile holds `100 - 64 = 36` rows. The rest of the tile is past the end of the data and must be masked.

(c) Tiling (100, 64) by (64, 64) is valid in CuTe. It gives `ceil_div(100, 64) = 2` row tiles. The second tile holds the 36 valid rows 64 to 99.

The fix is to use `cute.ceil_div(M, 64)` for the tile count. Then guard the loads and stores of the last tile with the predicate `row < M`.

## Extra 13 solution: an expect_tx byte count for an A and B stage

*Why:* The barrier waits for a number of bytes. That number must match all the bytes that the TMA (Tensor Memory Accelerator) loads. If it is too small, the barrier can finish before the B tile arrives.

*Work:*

- A tile: `128 x 64 elements x 2 B/element = 16,384 B/stage`.
- B tile: `192 x 64 elements x 2 B/element = 24,576 B/stage`.
- Stage: `16,384 B/stage + 24,576 B/stage = 40,960 B/stage`.

(a) The A tile is 16,384 B/stage, the B tile is 24,576 B/stage, and one stage is 40,960 B/stage.

(b) When the expected count is smaller than the bytes that arrive, the phase can complete early. The consumers then read the B tile before it has arrived, so the results are wrong only on some runs.

(c) The corrected count is `(a_copy_size + b_copy_size) x atom_thr_size`, which is `(16,384 + 24,576) B/stage x 1 = 40,960 B/stage`. With one CTA, `atom_thr_size` is 1.

## Extra 14 solution: a missing fence before a TMA store

*Why:* The register-to-SMEM writes go through the generic proxy. The TMA store reads SMEM through the async proxy. A `fence.proxy.async` makes the generic writes visible to the async proxy before the store starts.

*Work:*

- One tile is 128 x 256 FP16 values. Each FP16 value is 2 B. The tile is `128 x 256 elements x 2 B/element = 65,536 B/tile`.
- The subtiles are 32 columns wide. The count is `ceil_div(256, 32) = 8` subtiles/tile.
- One subtile is `128 x 32 elements x 2 B/element = 8,192 B/subtile`.
- The two C staging buffers hold `2 buffers x 8,192 B/buffer = 16,384 B/CTA`.

(a) One tile has 8 subtiles/tile. One subtile is 8,192 B/subtile. The whole tile is 65,536 B/tile.

(b) The two staging buffers hold 16,384 B/CTA.

(c) The writes use the generic proxy, and the TMA store reads with the async proxy. The missing line is `cute.arch.fence_proxy("async.shared", space="cta")`. It goes after the register-to-SMEM copy and before `pipeline.sync(barrier_id=1)`.

Without it, the TMA store can read some SMEM values before they are visible. The timing decides which subtile is affected, so the bug shows up only sometimes, mainly on large matrices.

## Extra 15 solution: the bank conflict in a 16x16 FP32 tile

*Why:* A bank is the word offset modulo 32. Threads that hit different words in the same bank must run one after another. The padding changes the bank of each row.

*Work:* With pitch 16, row r has word offset `16r`. Its bank is `16r mod 32`, which is 0 for even r and 16 for odd r.

(a) The word offsets are 0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, and 240. Their banks are 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, and 16. Bank 0 gets the eight words 0, 32, 64, 96, 128, 160, 192, and 224. Bank 16 gets the eight odd rows. The largest number of different words in one bank is 8, so the read needs 8 wavefronts.

(b) With pitch 17, the word offset is `17r`. The banks for r = 0 to 15 are 0, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, and 31. All 16 banks are different. So the read needs 1 wavefront.

(c) The unpadded layout `(16, 16):(16, 1)` has cosize `15 x 16 + 15 + 1 = 256 words/tile`. The padded layout `(16, 16):(17, 1)` has cosize `15 x 17 + 15 + 1 = 271 words/tile`. Padding adds **15 words/tile**, which costs `15 words/tile x 4 B/word = 60 B/tile`.

## Extra 16 solution: choose the swizzle for an 8x64 FP16 tile

*Why:* The 8 threads read 16 B each, so one read phase covers 128 B. The conflict count depends on the bank of each row's chunk. A swizzle moves the chunk of row r by an amount that depends on r.

*Work:* Element (row r, column 0) has element offset `64r` and byte address `64r elements x 2 B/element = 128r B`. Dividing by 4 B/word gives word index `32r`, so `32r mod 32 = 0` puts every row in bank 0.

(a) With no swizzle, all 8 rows start in bank 0. Each thread reads 4 words, so the 8 threads hit banks 0 to 3. Each of these banks gets 8 different words, one from each row. The read needs 8 wavefronts.

(b) `cute.make_swizzle(2, 3, 3)` (`S<2,3,3>`) XORs the row bits 0 and 1 (bits 6 and 7 of the element offset) into the chunk bits 3 and 4. The chunk becomes `0 XOR (r mod 4)`. So rows r and r + 4 get the same chunk, and their banks collide. The read needs 2 wavefronts.

(c) `cute.make_swizzle(3, 3, 3)` (`S<3,3,3>`) XORs all three row bits into the chunk bits, so row r moves to chunk r. Its byte address becomes `128r + 16r` B, and dividing by 4 B/word puts its first bank at `4r mod 32`.

For r = 0 to 7, the starting banks are 0, 4, 8, 12, 16, 20, 24, and 28. Each 16 B chunk spans 4 banks, so all 32 banks are used once. The read needs 1 wavefront, so choose `cute.make_swizzle(3, 3, 3)` for this tile.
