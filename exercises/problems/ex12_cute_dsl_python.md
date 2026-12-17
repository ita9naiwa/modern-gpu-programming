# ex12 · Chapter 12 · CuTe Python layouts, memory budgets and profiler reports

Split the index into coordinates first. Then apply the strides to those coordinates. Check one case by drawing the tile and labeling each slot.

> [Chapter 12 · Counting TMEM columns](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p08)

[Chapter 12](../../chapters/ch12.md) · [Core solutions](../solutions/ex12_cute_dsl_python.py) · [Practice solutions](../solutions/practice_ch12.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex12`.

This is a CPU exercise that covers only the numeric rules. The PTX lines, ncu values, and timings in these problems come from the B300 measurement files of this chapter.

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

The K7 log printed `local_tile(mIn, (16,16), (1,0))` → `(16,16):(32,1)`, and `composition(base, (8,4):(4,1))` → `(8,4):(128,32)`.

(a) Find the start offset of this `local_tile` and the layout of the `zipped_divide` result. (b) Compute the composition result directly as R(c) = A(B(c)), and check it at all 32 coordinates.

- Implementation: `local_tile_2d(shape, stride, tile, coord)`, `compose_offsets(...)`, and `layout_offsets(...)`.
- Self-check format: (a) a tuple with the tile layout, an integer, and the zipped layout, (b) a boolean.

## Problem 4 (medium): GEMM SMEM budget and stage count

The formula in the official dense_gemm.py example is `num_ab_stage = (cap − (occupancy+1)·(1,024 + c_bytes)) // ab_bytes`. Here `cap = 232,448 B/CTA` (227 KiB/CTA), and `occupancy = 1`.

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

## Problem 6 (hard): B300 measured points on the roofline

The measured B300 (SM103) roof is 6,720.7 GB/s per GPU of bandwidth and 1,770.6 TFLOP/s per GPU of BF16 compute (Chapter 1). The official NVIDIA HGX specification lists 2,250 TFLOP/s per GPU for dense FP16/BF16 and 13,500 TFLOP/s per GPU for dense FP4 Tensor Core compute (also reported: 15,000 TFLOP/s per GPU in the Blackwell Ultra blog).

(a) For K1 (FP32 add on 4096², 37.20 µs), find the arithmetic intensity (AI, in FLOP/B), the achieved bandwidth (GB/s per GPU), the percent of the measured roof, and the time lower bound.

(b) For K2a (a 4096 × 4096 × 4096 FP16 GEMM, 115.36 µs) and K2b (the same shape, 94.25 µs), find the AI (FLOP/B), the achieved rate (TFLOP/s per GPU), and the percent of both the measured and official roofs.

(c) For K5b (block-scaled FP4 with E8M0 scales, 32.80 µs, 8 + 8 + 32 + 2 MiB of traffic) and K6 (FMHA, fused multi-head attention, 67.38 µs, FLOP = 4·B·H·S²·D, 16 MiB of traffic), find the AI (FLOP/B) and the achieved rate (TFLOP/s per GPU).

- Implementation: `kernel_table()` and `pct(x, roof)`.
- Self-check format: one table.

## Problem 7 (hard): Coding: a static layout bug model and the cost of conversion

(a) Build the model `compile_static_add_one(3)`. It is a function that is compiled for length 3, and it processes only the first 3 items of a length-5 input. Compare its result on `[10, 11, 12, 13, 14]` with the dynamic version. (b) Using the cost of `from_dlpack` from the documentation (2 to 3 µs per call), find what share of the K1 kernel time of 37.20 µs the conversion of three tensors costs (%).

- Implementation: `compile_static_add_one`, `compile_dynamic_add_one`, and `dlpack_overhead_pct`.
- Self-check format: two lists, and two real numbers.

## Problem 8 (hard): An ncu classification function

Implement `triage(report)`, a simplified version of the four steps from Chapter 5.

1. If the duration is under 5 µs, classify the kernel as `"launch"`.
2. If the grid has fewer than 148 CTAs (the SM count of a B300 GPU) and both SM and memory SOL (Speed of Light: the share of theoretical peak reached) are under 40%, classify it as `"underfilled"`.
3. If memory SOL minus SM SOL exceeds 5 percentage points, classify it as `"dram"` or `"l1tex"`, whichever is higher.
4. Otherwise, classify it as `"compute"`.

Apply it to the real ncu values of K2a, K4, and K6.

- Implementation: `triage(r)`, and the constants `NCU_K2A`, `NCU_K4`, and `NCU_K6`.
- Self-check format: three strings.

---

## Practice problems

> Work through each problem before opening its [Chapter 12 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:practice).

```
# Run from the book root
python3 -m pytest -q exercises/test_practice_ch12.py
```

### Practice 1 (★★): How many PTX lines does one K1 load line become? (Python to PTX)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p01)

Line 207 of K1, `cute.copy(copy_atom_load, thrA, frgA, pred=frgPred)`, reads 16 FP32 values in each thread. The layout of `thrA` is `((1,(4,4)),1,1):((0,(1,?)),0,0)`. The PTX for this line contains `ld.global.b32 %r60, [%rd2];`, then `[%rd2+4]`, `[%rd2+8]`, and so on.

(a) How many elements does one thread read from consecutive addresses, and how many bytes (B) is that? (b) For one A tensor, how many `ld.global.b32` instructions does each thread issue? If the code switches to 128-bit (`.v4`) loads, how many does it issue? (c) How many bytes does one warp read with one instruction, with scalar loads and with `.v4` loads?

**Check your answer:** the step-by-step solution is in "Show solution" in Quick Drill 1 of the chapter.

### Practice 2 (★★): Which kernel is this ncu report from? (Reading ncu)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p02)

Here is the start of the ncu report `ncu/k1_elementwise_add.txt` for K1 profiling.

*B300 measurement · excerpt from lines 1, 7, 61, 122, 126, and 128 of ncu/k1_elementwise_add.txt*

```
$ ncu ... -k regex:elementwise -c 1 .../elementwise_add.py --M 4096 --N 4096 ...
==PROF== Profiling "distribution_elementwise_grid_stride_kernel": 0%....50%....100% - 20 passes
Duration                         us        64.51
Block Size                                                   256
Grid Size                                                   1184
Registers Per Thread             register/thread              56
```

(a) Is this report a measurement of the CuTe DSL elementwise add kernel? Answer with two numbers that you can compare with the Python settings. (b) Why did this happen? (c) To capture only the correct kernel, how do you change the command?

**Check your answer:** the step-by-step solution is in "Show solution" in Practice 6 of the chapter.

### Practice 3 (★★★): Redraw the SMEM map from PTX constants (Python to PTX)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p03)

In the PTX of K2a, you find these lines: `mov.b32 %r70, 32768;` (line 214), `setp.eq.b32 %p23, %r71, 6;` (line 218), `shl.b32 %r73, %r579, 14;` (line 223), the TMA destination of A `[%r14+16512]` (line 231), and the destination of B `[…+114816]` (line 239).

(a) What are the A bytes per stage, and the number of stages? State the line where you read each number. (b) What is the end address of the dynamic SMEM of one CTA? Does it match the 213.12 Kbyte reported by ncu? (ncu uses 1,000 B per Kbyte. In KiB, 213,120 B is 208.1 KiB.) (c) Using the example formula `(cap − 2 × (1,024 + 16,384)) // 32,768`, find the range of cap values that gives 6. Check whether B300's 232,448 B is in that range.

**Check your answer:** the step-by-step solution is in "Show solution" in Practice 7 of the chapter.

### Practice 4 (★★): Find the missing proxy fence (debugging)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p04)

Someone changed the epilogue of K2a as shown below. Most tests pass, but occasionally some rows of the C tile are wrong on large matrices.

*Buggy epilogue (an example from this book)*

```
cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])  # register to SMEM
pipeline.sync(barrier_id=1)
if warp_idx == 0:
cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])  # TMA store
```

(a) Which proxy does the write to SMEM use, and which proxy does the read use? (b) Write the missing Python line. Then write the PTX and SASS instructions that this line became in the original K2a. (c) Why does the result fail only "sometimes"?

**Check your answer:** the step-by-step solution is in "Show solution" in Quick Drill 3 of the chapter.

### Practice 5 (★★★): The expect_tx and the stage count for 2 CTAs (Python to PTX)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p05)

K2b uses the same Python source, compiled with `--mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --use_2cta_instrs`. Its PTX shows `mov.b32 %r83, 49152;` (line 257) and `setp.eq.b32 %p26, %r84, 8;` (line 261). ncu reports 213.25 Kbyte per CTA (1,000 B per Kbyte, which is 208.25 KiB/CTA).

(a) Find the stage bytes of one CTA (for A and for B separately), and explain how they relate to 49,152. (b) Use the example formula to find the stage count again, which is 8. (c) With a barrier region of 256 B, find the total SMEM per CTA. Compare the SMEM arithmetic intensity (FLOP/B) of one CTA with the 1-CTA case (K2a).

**Check your answer:** the step-by-step solution is in "Show solution" in Practice 8 of the chapter.

### Practice 6 (★★★): Form a bottleneck hypothesis from the K4 report and design an experiment

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p06)

Here are excerpts from the ncu report for K4 (persistent, no TMA store): duration 371.46 µs, SM frequency 1.07 GHz, Compute (SM) 34.40%, Memory 85.17%, DRAM 2.93%, L2 44.57%, L1/TEX 89.13%, and tensor pipe 28.4%. Warp cycles per issued instruction are 54.78 cycles/instruction, and the L1TEX scoreboard stall is 44.1 cycles/instruction. The benchmark time is 207.81 µs (661.4 TFLOP/s per GPU).

(a) Follow the four steps from the Chapter 5 classification to find the bottleneck layer. (b) Find the share of the L1TEX scoreboard stall (44.1 cycles per issued instruction) in the warp cycles per issued instruction (54.78 cycles). Name one likely culprit in the PTX of K4. (c) Design an A/B experiment that tests the hypothesis. What do you change, and which number must change in which direction for the hypothesis to be right?

**Check your answer:** the step-by-step solution is in "Show solution" in Practice 9 of the chapter.

### Practice 7 (★★): Why the attention grid does not fill the SMs (Reading ncu)

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p07)

Here are excerpts from the ncu report for K6 (FMHA, with (B, S, H, D) = (4, 1024, 8, 64), persistent): block size 512 (512 threads/CTA), grid size 128 (128 CTAs/grid), 128 registers per thread, 0.86 waves per SM, theoretical occupancy 25%, and the message "grid for this launch is configured to execute only 128 blocks, which is less than the GPU's 148 multiprocessors." The CTA tile in the source is (2 × 128, 128, 64).

(a) Calculate the number of work tiles from the shape, and show that it is 128. (b) Explain with registers why there is only one CTA per SM, and check the 25% occupancy against the number of warps. (c) Keep B, H, and D as they are, and increase only S in multiples of 256. Find the smallest S that gives work to every SM, the number of tiles at that S, and the average number of rounds.

**Check your answer:** the step-by-step solution is in "Show solution" in Practice 10 of the chapter.

### Practice 8 (★★): Count TMEM allocation columns

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p08)

All accumulators are FP32, and each CTA has M = 128 rows (128 TMEM lanes). The allocation rule is "a power of 2, from 32 to 512."

(a) For N = 192 with one accumulator stage, how many columns are needed, and how many are allocated? (b) For N = 128 with two accumulator stages, as in K4, what is the answer? What do you check in the PTX to confirm it? (c) For N = 256 with two stages, how many columns are allocated? If you look only at TMEM, how many CTAs fit on one SM?

**Check your answer:** the step-by-step solution is in "Show solution" in Quick Drill 4 of the chapter.

### Practice 9 (★★): Follow the K7 swizzle with numbers

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p09)

K7 writes a 32 × 32 FP32 tile to SMEM with the layout `(32,32):(32,1)`. Then 32 threads read one column together, with thread r reading row r. The swizzled version uses `S<5,0,5> ∘ (32,32):(32,1)`. A bank is the word address modulo 32.

(a) Find the word offset of coordinate (5, 7), without a swizzle and with `S<5,0,5>`. (b) When you read column c = 0, how many different banks does the warp touch in each version? (c) ncu reported, for the no-swizzle version, 8 shared load instructions (SASS `LDS.128`), 256 wavefronts, and 224 bank conflicts. For the swizzled version, it reported 32 load instructions (SASS `LDS`), 32 wavefronts, and 0 conflicts. Explain these six numbers.

**Check your answer:** the step-by-step solution is in "Show solution" in Quick Drill 2 of the chapter.

### Practice 10 (★★): A static layout bug and the cost of conversion

[Worked solution in Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:p10)

A piece of code builds `compiled = cute.compile(foo, from_dlpack(a3))` once, with a tensor of shape 3. Later it calls `compiled` with a tensor of shape 5. Each call converts three tensors with `from_dlpack`.

(a) What happens when you call it with the shape-5 tensor? (b) Write two ways to fix it, and the cost of each. (c) Using the documented "2 to 3 µs per call," find the conversion cost of three tensors. Then calculate what percent of the K1 kernel time of 37.20 µs that is.

**Check your answer:** the step-by-step solution is in "Show solution" in Quick Drill 5 of the chapter.
