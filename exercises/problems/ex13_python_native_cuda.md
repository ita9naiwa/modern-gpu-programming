# ex13 · Chapter 13 · Comparing GPU programming models in Python

For one element of fused add and RMSNorm, write down every input read and output write. Keep that byte count when you compare the measured rates.

> [Chapter 13 · Counting bytes per row of a fused kernel](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p01)

[Chapter 13](../../chapters/ch13.md) · [Core solutions](../solutions/ex13_python_native_cuda.py) · [Practice solutions](../solutions/practice_ch13.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_practice_ch13.py`.

These problems are analytical checks over the B300 measurements in Chapter 13 (`labs/ch13_evidence/` and `labs/ch13_cute_twins_b300.log`).

Solve each problem on paper first. Then run the tests to compare your answer with the reference values.

Units: bytes are B, and FLOP is one floating-point operation. Capacities use KiB, MiB, and GiB (powers of 1024). Rates use GB/s and TFLOP/s (powers of 10).

---

## Problem 1 (easy): Bytes and FLOP/B per element of fused add + RMSNorm

The fused add + RMSNorm kernel reads `x` and `r` for each element, and it writes `h` and `y` for each element. Each BF16 value takes 2 B, and the kernel performs 6 FLOP/element.

(a) Find the bytes that the kernel moves per element. (b) Find the FLOP/B of the kernel.

- Hint: Add the two reads and the two writes. Then divide the FLOP per element by the bytes per element.
- Implementation: `b1_fused_traffic()`.
- Self-check format: (a) an integer, (b) a number.

## Problem 2 (easy): Shared memory (SMEM) bytes of the GEMM stages

A BF16 GEMM tile has bm = 128, bn = 256, and bk = 64. The kernel uses 3 stages. Each stage holds one A tile (bm × bk) and one B tile (bk × bn).

(a) Find the bytes in one stage. (b) Find the bytes in the three stages, in B and in KiB. (c) The compiler reports 147,472 B. Compare your total with this value.

- Hint: Count the elements in both tiles. Then multiply by 2 B for each element. One KiB is 1024 B.
- Implementation: `b2_stage_bytes()`.
- Self-check format: (a) an integer, (b) an integer and a number, (c) the difference as an integer.

## Problem 3 (medium): A load without a mask (debugging)

A Triton kernel loads one row of a contiguous matrix with `tl.load(X + row * D + cols)`. The mask argument is missing. The row length is D = 4000, BLOCK = 4096, there are M = 4096 rows, and the data type is BF16.

(a) Find the number of elements per row that the load reads outside D. (b) Find the number of elements and the bytes that one call reads outside D. (c) Which reads land in the next row and which go past the allocation? Why can the reduction be wrong even without a runtime error?

- Hint: One row reads BLOCK columns. Only D columns are real.
- Implementation: `b3_out_of_range()`.
- Self-check format: (a) an integer, (b) two integers, (c) distinguish the last row from earlier rows.

## Problem 4 (medium): Coding: the number of blocks

A vector add runs on N = 50,000 elements. Each CTA (thread block) has 256 threads. Write a function that returns the number of CTAs. If the division leaves a remainder, the function adds one more CTA.

- Hint: Use integer math for the ceiling of N / 256. The form (n + block - 1) // block gives the ceiling.
- Implementation: `b4_blocks(n, block)`.
- Self-check format: an integer.

## Problem 5 (medium): Coding: tile sizes are powers of 2

A cuTile tile dimension must be a power of 2. For a row length D, the tile holds the smallest power of 2 that is at least D. The tile columns past D are padding columns.

(a) For D = 4000, find the tile size and the number of padding columns. (b) For D = 5000, find the same two values.

- Hint: Find the smallest power of 2 that is greater than or equal to D.
- Implementation: `b5_next_pow2(d)` and `b5_padding(d)`.
- Self-check format: (a) two integers, (b) two integers.

## Problem 6 (hard): Arithmetic intensity of one tile

One k step reads and computes a BF16 tile with bm = 128, bn = 256, and bk = 64. The FLOP count is 2 × bm × bn × bk. The bytes read are (bm + bn) × bk × 2.

(a) Write the FLOP/B of one k step as a formula, and find its value. (b) Explain why bk cancels out of the formula.

- Hint: bk appears in both the numerator and the denominator.
- Implementation: `b6_tile_ai(bm, bn)`.
- Self-check format: (a) a formula and a number, (b) one sentence.

---

## Practice problems

Try the thirteen Chapter 13 problems on paper. Follow each link to compare your reasoning, then check the reference calculations from the repository root.

```bash
python3 -m pytest -q -p no:cacheprovider exercises/test_practice_ch13.py
```

### Practice 1 (★): How many bytes does one row of the fused kernel move?

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p01)

The fused add + RMSNorm kernel reads x and r. It writes h and y. Each of the four arrays holds one row of 4096 BF16 values.

(a) Find the bytes that one row moves across HBM (high-bandwidth memory). (b) Find the same number in KiB.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 1 of the chapter.

### Practice 2 (★★): Two ncu reports of the same kernel: which version moves bytes faster, and what limits the slower one?

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p02)

Two Nsight Compute (`ncu`) reports profile the fused add + RMSNorm kernel at D = 4096 (ncu reports decimal MB, where 1 MB = 10^6 B). Each SM has 65,536 registers/SM and 2,048 resident threads/SM. For this problem and Practice 4, round each warp’s allocation up to a multiple of 256 registers.

The Triton report shows 67.13 MB (64.02 MiB) read and 20.94 MB (19.97 MiB) written at DRAM, with a duration of 28.67 µs. It uses 77 registers/thread and 128 threads/block.

The cuTile report shows 67.15 MB (64.04 MiB) read and 24.84 MB (23.69 MiB) written, with a duration of 112.67 µs. It uses 255 registers/thread and 256 threads/block.

(a) For each report, add the two DRAM byte counts and divide by the duration. Give the rate in GB/s per GPU. (b) Find the ratio of the two durations. (c) Find the theoretical occupancy of each kernel from the register count and the block size. Then name the difference that the reports show.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 2 of the chapter.

### Practice 3 (★★): Count the 16-byte loads: map three Python load lines to SASS

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p03)

The Triton kernel loads x, r, and w with three `tl.load` calls. The block covers BLOCK = 4096 columns, and it has 128 threads. One LDG.E.128 instruction loads 16 B, which is 8 BF16 values.

(a) How many elements does one thread load for one tensor? (b) How many LDG.E.128 instructions does one thread issue for one tensor, and for all three tensors? (c) The SASS dump has 12 LDG.E.128 lines. How many of them belong to x, to r, and to w?

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 3 of the chapter.

### Practice 4 (★★★): A register change that does not double the occupancy

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p04)

A teammate says that lowering the Triton kernel from 77 to 64 registers per thread doubles the occupancy at D = 4096. The block size stays at 128 threads. The D = 5000 Triton report uses 203 registers per thread, and its block size is also 128 threads.

(a) Find the blocks per SM and the theoretical occupancy at 77 registers. (b) Find the same two values at 64 registers. Decide whether the teammate is correct. (c) Find the blocks per SM and the theoretical occupancy at 203 registers.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 4 of the chapter.

### Practice 5 (★★): The byte model: 4 B or 8 B per element?

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p05)

A review comment claims that the fused kernel moves 4 B/element, so its effective bandwidth is half of the table value. The Triton median at D = 4096 is 24.016 µs, and the Chapter 13 table reports 5,590 GB/s per GPU for this row length.

(a) Count the bytes per element from the code lines. (b) Find the bytes moved in one call, including the weight vector `w` and the reciprocal standard deviation vector `rstd`. Then find the effective bandwidth in GB/s per GPU and compare it with the table value. (c) The ncu report shows 4.00 B per element as DRAM reads. Explain why this does not change the model.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 5 of the chapter.

### Practice 6 (★★★): A bug that a test at D = 4096 cannot catch

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p06)

A cuTile port computes the RMSNorm scale with the tile width in the mean, not the row length. The line is `rstd = 1.0 / ct.sqrt(ct.sum(hf * hf, axis=1) / TILE_N + eps)`. The kernel runs at D = 4000, and TILE_N = 4096. Its unit test at D = 4096 passes.

(a) Find the ratio of the wrong mean to the correct mean. (b) Find the factor by which rstd is wrong. (c) Find the relative error in y. Explain why the test at D = 4096 passes.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 6 of the chapter.

### Practice 7 (★★★): A product uses D = 5000: which tool, and how much padding?

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p07)

A product normalizes rows of D = 5000 BF16 values. Both tools pad each row to the next power of 2, which is 8192 columns. The measured medians at M = 4096 are 70.547 µs for Triton and 96.926 µs for cuTile.

(a) Find the share of the tile that holds padding. (b) Find the time ratio of cuTile to Triton. (c) Choose a tool for this product, and give the measured reason for your choice.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 7 of the chapter.

### Practice 8 (★★): The copy gap in bytes and in GB/s

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p08)

The K1 kernel copies n = 2^26 FP32 values. The coalesced copy takes 0.1964 ms. The stride-33 copy takes 2.2694 ms. One copy reads each value once and writes each value once.

(a) Find the bytes that one copy moves, in MiB and in MB (10^6 B). (b) Find the rate of each copy in GB/s per GPU. (c) Find the ratio of the two times.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 8 of the chapter.

### Practice 9 (★★): A GEMM number to compute and compare

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p09)

The Triton BF16 GEMM at M = N = K = 4096 takes 124.408 µs. The torch.matmul call takes 78.904 µs in the same process. A GEMM does 2 × M × N × K FLOP.

(a) Find the FLOP count. (b) Find the throughput of both calls in TFLOP/s per GPU. (c) Find what percent of the `torch.matmul` rate the Triton kernel reaches.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 9 of the chapter.

### Practice 10 (★★★): Attention FLOP and the SDPA gap

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p10)

The Triton tutorial attention runs with Z = 4 batches, H = 32 heads, N = 4096 tokens, and head dimension d = 64. It takes 788.435 µs, while PyTorch SDPA (scaled dot-product attention) takes 519.901 µs on the same shape. The attention FLOP count is `4 × Z × H × N² × d`.

(a) Find the FLOP count in GFLOP. (b) Find the throughput of both calls in TFLOP/s per GPU. (c) Find the share of the SDPA rate that the Triton kernel reaches.

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 10 of the chapter.

### Practice 11 (★★): Translate a CUDA C++ warp sum: count the shuffles

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p11)

The CUDA C++ warp sum uses this loop: `for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);`

(a) List the offsets, and count the shuffle steps. (b) Find the five shuffle instructions in the PTX dump and in the SASS dump of the same kernel. (c) A block has 256 threads. Each warp adds one value with atomicAdd. How many atomicAdd calls does one block make?

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 11 of the chapter.

### Practice 12 (★★★): Map a cuTile load to the SASS wait and read

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p12)

The cuTile load `x = ct.load(X, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)` is line 41 of `kernels/k2p_add_rmsnorm_pair.py`. In the D = 4000 cuTile kernel, SASS lines 84 and 88 of `sass/k2p_add_rmsnorm_cutile_D4000_0.sass` show what it becomes.

(a) What does the SYNCS.PHASECHK on line 84 wait for? (b) How many bytes does the LDS.128 on line 88 move, and in which direction? (c) TILE_N is 4096, because the tile width must be a power of two and D = 4000 rounds up. How many bytes does one BF16 tile hold, and how many LDS.128 passes do 256 threads need when each thread reads 16 B per pass?

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 12 of the chapter.

### Practice 13 (★★★): Design: which tool must a Hopper team pick?

[Worked solution in Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p13)

A team writes a TMA GEMM on Hopper GPUs. The engineers know CUDA C++ and want to choose the Tensor Core instructions themselves. They need PyTorch integration, they do not need built-in autotuning, and they do not need a mature API. Use Panel A (Table 11.1) to answer.

(a) Which tool ranks first, and what is its score out of the maximum? (b) cuTile ranks last. Name the two criteria where it loses the most points to the top-ranked tool, and state the points lost on each. (c) Does ranking first mean that this tool is the fastest?

**Compare your answer:** the step-by-step solution is in "Show solution" in Practice 13 of the chapter.
