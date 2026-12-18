# ex12 · Chapter 12 · CuTe Python layouts, memory budgets and profiler reports

Split the index into coordinates first. Then apply the strides to those coordinates. Check one case by drawing the tile and labeling each slot.

> [Chapter 12 · Counting TMEM columns](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p08)

[Chapter 12](../../chapters/ch12.md) · [Lab](../../labs/ch12/) · [Core solutions](../solutions/ex12_cute_dsl_python.py) · [Practice solutions](../solutions/practice_ch12.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex12`.

Use the Python models to work out the layouts, resource limits and throughput of seven example kernels. K1 adds vectors, K2a and K2b multiply matrices, K4 uses a persistent GEMM schedule, K5b uses block-scaled FP4, K6 computes attention, and K7 tests a swizzle. All times and utilization percentages are hypothetical inputs.

---

## Problem 1 (easy): Index to offset in a layout

A CuTe layout splits a 1-D index into coordinates in colex order, where the first coordinate changes fastest. Then it takes the inner product of the coordinates with the strides.

(a) For `(4,8):(8,1)`, find the coordinate and the offset of index 13. (b) For `((2,2),8):((1,16),2)`, find the offset of index 5. (c) If you leave out the strides, what are the strides of `cute.make_layout((4, 8))`? (d) For K7's `(32,32):(32,1)`, find the offset of index 229.

- Hint: The remainder after dividing by a mode's size is that mode's coordinate. The quotient moves on to the next mode. For a nested mode, apply the same rule again inside it.
- Implementation: `idx2off(idx, shape, stride)` and `compact_colex_stride(shape)`.
- Self-check format: (a) an integer, (b) an integer, (c) a tuple, (d) an integer.

## Problem 2 (easy): make_swizzle(b, m, s) and banks

`cute.make_swizzle(b, m, s)` (MLIR `S<b,m,s>`) maps `x` to `x XOR ((x & mask) >> s)`, where `mask = ((1<<b)−1) << (m+s)`. A bank is the word address modulo 32.

(a) Apply `S<5,0,5>` to the coordinate (5, 7) of K7, which is word 167. What is the resulting word? (b) 32 threads read column 0 of a 32 × 32 FP32 tile, with thread r reading row r. What is the largest number of words that land in one bank, with no swizzle, with `S<5,0,5>`, and with `S<5,0,6>`?

- Hint: `S<5,0,6>` XORs bits 6 to 10 of the word into bits 0 to 4. For row r, the word is 32r. Its bits 6 to 10 equal `r >> 1`.
- Implementation: `swizzle(b, m, s, x)` and `column_read_ways(b, m, s)`.
- Self-check format: (a) an integer, (b) three integers.

## Problem 3 (medium): local_tile, zipped_divide, and composition

Let `base` and `mIn` have layout `(32,32):(32,1)`. Take `local_tile(mIn, (16,16), (1,0))`. Separately, compose `base` with `(8,4):(4,1)` and test whether the result equals `(8,4):(128,32)`.

(a) Find the start offset of this `local_tile` and the layout of the `zipped_divide` result. (b) Compute the composition result directly as R(c) = A(B(c)), and check it at all 32 coordinates.

- Implementation: `local_tile_2d(shape, stride, tile, coord)`, `compose_offsets(...)`, and `layout_offsets(...)`.
- Self-check format: (a) a tuple with the tile layout, an integer, and the zipped layout, (b) a boolean.

## Problem 4 (medium): GEMM SMEM budget and stage count

Use `num_ab_stage = (cap − (occupancy+1)·(1,024 + c_bytes)) // ab_bytes` with `cap = 232,448 B/CTA` (227 KiB/CTA) and `occupancy = 1`.

(a) For K2a (a 128 × 128 × 64 FP16 tile with a C buffer of 2 × 8,192 B and a 128 B barrier region), find the bytes per stage, the number of stages, and the total SMEM per CTA.

(b) How many CTAs fit on one SM with 233,472 B/SM (228 KiB/SM), given 1,024 B/CTA of driver reserve?

(c) For K4 (no TMA store, 256 B barrier region), use `persistent_stages`. With one CTA per SM, subtract the 1,024 B helper allowance once. Find the number of stages and the total SMEM per CTA.

(d) Find the SMEM arithmetic intensity (FLOP/B) per K tile.

- Implementation: `stage_bytes`, `auto_stages`, `smem_total`, `ctas_per_sm_smem`, and `smem_flop_per_byte`.
- Self-check format: integers, and FLOP/B as a real number.

## Problem 5 (medium): TMEM allocated columns

Tensor Memory (TMEM) is Blackwell's on-chip accumulator memory. The number of TMEM columns for `tcgen05.alloc` must be a power of 2, from 32 to 512.

(a) Find the allocated value for each required column count: 1, 32, 33, 128, 192, 256, and 512. (b) What must happen if you request 513 columns?

- Implementation: `tmem_alloc_columns(cols)`. It raises `ValueError` for 513 or more columns.
- Self-check format: seven integers and an exception.

## Problem 6 (hard): Place example kernels on the roofline

Assume sustained rates of 6,400 GB/s and 1,800 TFLOP/s for dense FP16/BF16. Use nominal peaks of 2,250 TFLOP/s for dense FP16/BF16 and 13,500 TFLOP/s for dense FP4.

(a) Suppose K1 adds two `4096²` FP32 arrays and writes the result in 40 µs. Find the arithmetic intensity (FLOP/B), bandwidth (GB/s), fraction of sustained bandwidth and memory time lower bound.

(b) K2a and K2b each compute a `4096³` FP16 GEMM, reading two inputs and writing one output. Assume times of 120 and 100 µs, respectively. Find the arithmetic intensity, rate in TFLOP/s and fraction of both compute ceilings. Repeat for K4 at 200 µs.

(c) K5b computes the same GEMM in 32 µs with block-scaled FP4 and E8M0 scales. Assume 8 + 8 + 32 + 2 MiB of traffic. K6 takes 64 µs and moves 16 MiB for fused multi-head attention with `(B,H,S,D) = (4,8,1024,64)` and `4·B·H·S²·D` FLOP. Find the arithmetic intensity and throughput of each kernel.

- Implementation: `kernel_table()` and `pct(x, roof)`.
- Self-check format: one table.

## Problem 7 (hard): Coding: a static layout bug model and the cost of conversion

(a) Call `compile_static_add_one(3)` on `[10, 11, 12, 13, 14]` and compare the result with the dynamic version. Explain the last two elements.

(b) Assume `from_dlpack` costs 2 to 3 µs per tensor. What fraction of K1’s 40 µs does converting three tensors cost?

- Implementation: `compile_static_add_one`, `compile_dynamic_add_one`, and `dlpack_overhead_pct`.
- Self-check format: two lists, and two real numbers.

## Problem 8 (hard): Classify a kernel from its resource usage

Implement `triage(report)`, a simplified version of the four steps from Chapter 5.

1. If the duration is under 5 µs, classify the kernel as `"launch"`.
2. If the grid has fewer than 148 CTAs (the SM count of a B300 GPU) and both SM and memory SOL (Speed of Light: the share of theoretical peak reached) are under 40%, classify it as `"underfilled"`.
3. If memory SOL minus SM SOL exceeds 5 percentage points, classify it as `"dram"` or `"l1tex"`, whichever is higher.
4. Otherwise, classify it as `"compute"`.

Apply the function to the three hypothetical inputs for K2a, K4 and K6 in [the core solutions](../solutions/ex12_cute_dsl_python.py). What changes if you set `duration_us` to 3 for K2a?

- Implementation: `triage(r)`, `CASE_K2A`, `CASE_K4` and `CASE_K6`.
- Self-check format: three strings.

---

## Practice problems

> Work through each problem before opening its [Chapter 12 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:practice).

Run `python3 -m pytest -q exercises/test_practice_ch12.py` from the book root.

### Practice 1 (★★): Count scalar and vector loads

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p01)

Assume each thread in K1 loads 16 FP32 elements in four groups of four consecutive addresses. Each group starts at a 16-byte boundary. Compare scalar and vector loads with `p1_k1_loads()`.

(a) How many elements does one thread read from consecutive addresses, and how many bytes (B) is that? (b) For one A tensor, how many `ld.global.b32` instructions does each thread issue? If the code switches to 128-bit (`.v4`) loads, how many does it issue? (c) How many bytes does one warp read with one instruction, with scalar loads and with `.v4` loads?

### Practice 2 (★★): Identify the right kernel by its launch shape

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p02)

K1 adds two `4096 × 4096` matrices with a `16 × 128` tile and four warps per CTA. A filter for `elementwise` selects the first matching kernel. Suppose the first name is `distribution_elementwise_grid_stride_kernel` with 256 threads per block and 1,024 blocks. The add kernel’s name includes `elementwise_add_kernel`.

(a) Derive the expected block and grid sizes. Does the first match have the right shape?
(b) Why did the filter select that kernel?
(c) Use `p2_is_same_kernel` and `p2_filter_matches` to test a narrower filter.

### Practice 3 (★★★): Reconstruct the shared-memory map

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p03)

For K2a, assume a barrier expects 32,768 bytes per stage. The stage index wraps at six. The A buffers start at byte 16,512 and advance by `1 << 14` bytes per stage. All A buffers precede the B buffers, with no gap.

(a) Find the bytes per A and B stage. (b) Compute the first B address and the exclusive end address in bytes and decimal kB. (c) Which capacities yield six stages under `(cap − 2 × (1,024 + 16,384)) // 32,768`? Check `cap = 232,448` B with `p3_smem_map()`.

### Practice 4 (★★): Find the missing proxy fence (debugging)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p04)

A K2a epilogue writes C from registers to shared memory. The CTA synchronizes and one warp issues a TMA store. Suppose some results are stale. Test the ordering with the Python model in [practice_ch12.py](../solutions/practice_ch12.py).

```python
from exercises.solutions.practice_ch12 import p4_order_ok

print(p4_order_ok(["sts", "bar", "tma_store"]))
```

(a) Which proxy writes to shared memory and which proxy reads it?
(b) Insert `"fence"` before or after `"bar"` and test both orders. Which CuTe Python operation supplies the fence?
(c) Why can the original sequence sometimes produce correct results?

### Practice 5 (★★★): Count bytes and stages for a pair of CTAs

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p05)

K2b uses a `256 × 128 × 64` FP16 tile shared by two CTAs. Each CTA loads half of A and half of B. The barrier counts the bytes supplied by both CTAs. Each CTA reserves a 16,384-byte C buffer and a 256-byte barrier region.

(a) Compute the A and B bytes per CTA per stage and the combined `expect_tx`. (b) Apply the stage formula in Problem 4 to each CTA. (c) Find the total shared memory per CTA. Compare FLOP per shared-memory byte with K2a.

### Practice 6 (★★★): Find the limiting memory level in K4

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p06)

Start with `CASE_K4` in Problem 8. Assume L2 utilization of 45% and tensor utilization of 30%. Out of 50 warp cycles per issued instruction, 40 are L1TEX scoreboard stalls. Each thread issues 128 scalar 16-bit stores.

(a) Use the four steps in Problem 8 to identify the busiest memory level. (b) What fraction of cycles are L1TEX stalls? Explain why the stores are worth investigating. (c) Model a TMA store with a 16,384-byte C buffer. How does the number of A/B stages change? Use `p6_k4()` to check your answer. Which metrics would support the store hypothesis?

### Practice 7 (★★): Why the attention grid leaves SMs idle

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p07)

K6 uses `(B,S,H,D) = (4,1024,8,64)` and processes 256 query rows per CTA. Assume 512 threads per CTA, 128 registers per thread, 65,536 registers and 64 warp slots per SM, and 148 SMs. A persistent grid launches at most one CTA per SM.

(a) Calculate the number of work tiles from the shape, and show that it is 128. (b) Explain with registers why there is only one CTA per SM, and check the 25% occupancy against the number of warps. (c) Keep B, H, and D as they are, and increase only S in multiples of 256. Find the smallest S that gives work to every SM, the number of tiles at that S, and the average number of rounds.

### Practice 8 (★★): Count TMEM allocation columns

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p08)

All accumulators are FP32, and each CTA has M = 128 rows (128 TMEM lanes). The allocation rule is "a power of 2, from 32 to 512."

(a) For N = 192 with one accumulator stage, how many columns are needed and how many are allocated? (b) Repeat for N = 128 with two accumulator stages, as in K4. Check your answers with `p8_tmem()`. (c) For N = 256 with two stages, how many columns are allocated? Considering TMEM alone, how many CTAs fit on one SM?

### Practice 9 (★★): Follow the K7 swizzle with numbers

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p09)

K7 writes a 32 × 32 FP32 tile to SMEM with the layout `(32,32):(32,1)`. Then 32 threads read one column together, with thread r reading row r. The swizzled version uses `S<5,0,5> ∘ (32,32):(32,1)`. A bank is the word address modulo 32.

(a) Find the word offset of coordinate (5, 7), without a swizzle and with `S<5,0,5>`. (b) When reading column 0, how many banks does the warp touch in each version? (c) Model eight unswizzled 16-byte loads per lane with 32 wavefronts per instruction and a minimum of four. Compare 32 swizzled scalar loads with one wavefront each. How many total and excess wavefronts does each case need? Check `p9_k7()`.

### Practice 10 (★★): A static layout bug and the cost of conversion

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p10)

A piece of code builds `compiled = cute.compile(foo, from_dlpack(a3))` once, with a tensor of shape 3. Later it calls `compiled` with a tensor of shape 5. Each call converts three tensors with `from_dlpack`.

(a) Use the static layout model in Problem 7 to predict the result on a length-5 tensor. (b) Describe two fixes and their costs. (c) Assume conversion costs 2 to 3 µs per tensor. Use `p10_overhead` to compare the overhead for K1 (40 µs) and K4 (200 µs).
