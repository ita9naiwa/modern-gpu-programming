# ex13 · Chapter 13 · Modeling GPU kernels in Python

For one element of fused add and RMSNorm, write down every input read and output write. Keep that byte count as you vary the row width and work out the effective bandwidth.

> [Chapter 13 · Counting bytes per row of a fused kernel](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:p01)

[Chapter 13](../../chapters/ch13.md) · [Lab](../../labs/ch13/) · [Core solutions](../solutions/ex13_python_native_cuda.py) · [Practice solutions](../solutions/practice_ch13.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_practice_ch13.py`.

Treat the timings, memory traffic and register counts as hypothetical inputs. Predict the answer on paper, then check it with Python.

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

(a) Find the bytes in one stage. (b) Find the bytes in the three stages, in B and in KiB. (c) Suppose the compiler reserves 147,472 B. How many bytes are left for barriers and other state?

- Hint: Count the elements in both tiles. Then multiply by 2 B for each element. One KiB is 1024 B.
- Implementation: `b2_stage_bytes()`.
- Self-check format: (a) an integer, (b) an integer and a number, (c) the difference as an integer.

## Problem 3 (medium): A load without a mask (debugging)

A BF16 matrix has M = 4096 contiguous rows, each with D = 4000 elements. The kernel reads the flat index `row * D + col` for every `col` in `range(4096)`. It never checks whether `col < D`.

(a) Find the number of elements per row that the load reads outside D. (b) Find the number of elements and the bytes that one call reads outside D. (c) Which reads land in the next row and which go past the allocation? Why can the reduction be wrong even without a runtime error?

- Hint: One block reads 4096 columns. Only D columns are real.
- Implementation: `b3_out_of_range()`.
- Self-check format: (a) an integer, (b) two integers, (c) distinguish the last row from earlier rows.

## Problem 4 (medium): Coding: the number of blocks

A vector add runs on N = 50,000 elements. Each CTA (thread block) has 256 threads. Write a function that returns the number of CTAs. If the division leaves a remainder, the function adds one more CTA.

- Hint: Use integer math for the ceiling of N / 256. The form (n + block - 1) // block gives the ceiling.
- Implementation: `b4_blocks(n, block)`.
- Self-check format: an integer.

## Problem 5 (medium): Coding: tile sizes are powers of 2

Suppose the kernel uses the smallest power of two that covers a row of D elements. Fill the remaining columns with zeros.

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

Each problem uses the correspondingly numbered functions in [practice_ch13.py](../solutions/practice_ch13.py). Use the same test command as for the core problems.

### Practice 1 (★) · Bytes per row

The fused kernel reads `x` and `r` and writes `h` and `y`. Each array holds one row of 4096 BF16 values. Count the bytes per row, then convert to KiB.

### Practice 2 (★★) · Bandwidth and occupancy

Suppose two designs for a fused residual RMSNorm kernel at D = 4096 have these costs.

| Input | A | B |
|---|---:|---:|
| DRAM read (MB) | 64 | 64 |
| DRAM written (MB) | 32 | 36 |
| Duration (µs) | 32 | 100 |
| Registers per thread | 77 | 255 |
| Threads per block | 128 | 256 |

(a) Find the DRAM rate in GB/s for each design. (b) Divide B’s duration by A’s. Could the extra bytes alone explain the difference at equal bandwidth? (c) Estimate the theoretical occupancy of each kernel. Each SM has 65,536 registers and 2,048 resident thread slots. Round each warp’s allocation up to a multiple of 256 registers.

### Practice 3 (★★) · Counting 16-byte loads

One block of 128 threads reads 4096 BF16 values apiece from `x`, `r` and `w`. Split each tensor evenly across threads. Each `LDG.E.128` instruction loads 16 B per thread.

(a) How many elements does each thread load per tensor? (b) How many instructions does that take per tensor and across all three? (c) Would splitting each load into two 8-byte instructions change the useful bytes?

### Practice 4 (★★★) · Register allocation

A teammate claims that reducing register use from 77 to 64 registers per thread doubles occupancy. Use the SM limits from Practice 2 and 128 threads per block.

Compute the number of resident blocks per SM and the theoretical occupancy for 77, 64 and 203 registers per thread. Check the claim using your results.

### Practice 5 (★★) · The byte model

Consider a training variant of the [CuTe kernel](../../kernels/rmsnorm/interleaved.py) that also saves one FP32 reciprocal RMS per row for backward. It processes 4096 rows of 4096 BF16 elements in 32 µs. Count `x`, `r`, `h` and `y` as in Practice 1, plus one BF16 weight per column and the saved vector.

(a) What is the byte count per matrix element before adding the two vectors? (b) Compute the total bytes and effective bandwidth in GB/s. (c) Suppose you count only the 4 B per element read from `x` and `r`. Which transfers would you miss by using that number alone?

### Practice 6 (★★★) · A bug hidden by full tiles

A row has D = 4000 elements. A kernel pads it with zeros to 4096 and computes `rstd = (sum(v * v for v in row) / 4096 + eps) ** -0.5` using the padded length. Assume a nonzero mean square and `eps = 0` first.

(a) Divide the incorrect mean by the correct mean. (b) Find the corresponding factor for `rstd`. (c) Find the relative error for a nonzero output and explain why a test with D = 4096 passes. How does a positive `eps` change the error?

### Practice 7 (★★★) · Padding at D = 5000

Designs A and B both pad 5000 BF16 values to a power-of-two width. At 4096 rows, assume costs of 64 µs for A and 96 µs for B.

(a) Find the percentage of the tile occupied by padding. (b) Find B’s duration relative to A’s. (c) Can the padding fraction account for this difference?

### Practice 8 (★★) · Copy bandwidth

Copy `2**26` FP32 values, reading and writing each value once. Budget 0.25 ms for a coalesced copy and 2 ms for a stride-33 copy.

(a) Find the bytes moved in MiB and decimal MB. (b) Compute the effective GB/s of each copy. (c) Find the ratio of the two times.

### Practice 9 (★★) · GEMM throughput

For a BF16 GEMM with M = N = K = 4096, assume A takes 128 µs and B takes 80 µs. Count two FLOPs per multiply-add.

(a) Find the FLOP count. (b) Compute TFLOP/s for each design. (c) Express A’s rate as a percentage of B’s rate.

### Practice 10 (★★★) · Attention throughput

Use Z = 4 batches, H = 32 heads, N = 4096 tokens, and head dimension d = 64. Assume A takes 800 µs and B takes 500 µs. Count the two dense matrix products as `4 * Z * H * N**2 * d` FLOPs.

(a) Find the GFLOP count. (b) Compute TFLOP/s for each design. (c) Express A’s rate as a percentage of B’s rate.

### Practice 11 (★★) · Warp reductions

A 32-lane warp starts with a shuffle distance of half its width. Each step halves the distance until it reaches zero. At each step add the value from the partner lane if that lane is in the warp.

(a) List the nonzero distances. (b) In Python, start the lanes with values 1 through 32 and trace lane 0 after each shuffle. Read every partner from the previous step. (c) Each warp issues one atomic add. How many atomic adds does a 256-thread block issue?

### Practice 12 (★★★) · Waiting for a tile

An asynchronous copy stages a row of 4000 BF16 values in a 4096-element shared-memory tile. Assume all padding is zero. A consumer waits for the corresponding barrier phase before issuing `LDS.128` reads.

(a) What must finish before the consumer reads? (b) How many bytes does one lane transfer per instruction, and from where to where? (c) Calculate the tile size in bytes and the number of passes for 256 threads at 16 B per thread per pass.

### Practice 13 (★★★) · Finding a missing warp reduction

A block of 256 threads processes 4096 columns. In an interleaved layout, thread `c % 256` owns column `c`. In a contiguous layout, thread `c // 16` owns it. A bug makes the final row sum include only the first warp’s partial sum.

(a) Put a single 4 in an otherwise zero row. For which columns does each layout still give the correct sum? (b) Test columns 511, 512 and 513. Which cases expose the bug in each layout? (c) Sweep the full row with `p13_first_warp_includes(c)` and count how many positions hide the bug.
