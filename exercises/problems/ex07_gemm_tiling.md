# ex07 · Chapter 7 · GEMM tiles, shared memory and registers

Sketch one step of the multiplication. Label the shared tile for each input and count the bytes in each before adding another stage.

> [Chapter 7 · How many pipeline stages fit in SMEM?](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p01)

[Chapter 7](../../chapters/ch07.md) · [Lab](../../labs/ch07/) · [Core solutions](../solutions/ex07_gemm_tiling.py) · [Practice solutions](../solutions/practice_ch07.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex07`.

The core solutions run on the CPU with NumPy.

> Hardware for these problems is the B300 (SM103), the reference GPU of this book. It has 148 SMs/GPU, 228 KiB/SM of SMEM (`1 KiB = 1,024 B`), and 65,536 registers/SM. Each block (CTA, Cooperative Thread Array) can opt in to 227 KiB/CTA (232,448 B/CTA) of SMEM.
>
> The vendor peaks are 8 TB/s per GPU of HBM bandwidth (`1 TB/s = 10^12 B/s`), 75 TFLOP/s per GPU of FP32 CUDA-core compute, and 2,250 TFLOP/s per GPU of dense BF16 Tensor Core compute.
> All problems, including the Practice section, use these same constants.

---

## Problem 1: Hand calculation of the SMEM footprint (★)

(a) The block tile is `BM = BN = 128` and `BK = 32`. The data is FP32 (4 B per element), and the pipeline allocates 1 stage with `SmemAllocator`. How many bytes of SMEM does one block use (B/CTA)?

(b) The block tile is `BM = 128`, `BN = 256`, and `BK = 64`. The data is FP16 (2 B per element), and the pipeline has 4 stages. How many bytes of SMEM does one block use (B/CTA)? Does a 5-stage pipeline fit in the limit of 227 KiB/CTA (232,448 B/CTA)?

Hint: One stage holds an A tile (`BM × BK`) and a B tile (`BK × BN`).

Answer format: `answer = (a_bytes, b_bytes, fits5)`. Implementation: `smem_bytes` and `max_stages`.

## Problem 2: Hand calculation of tile AI (★★)

When a block tile `BM × BN` moves along the K axis, its AI depends on the requests to GMEM (global memory). This assumes no reuse from the L2 cache. The formula is `2·BM·BN / ((BM+BN)·b)` FLOP/B, where `b` is the bytes per element.

For FP32 (4 B per element), find the AI (FLOP/B) of tiles that are 1×1, 32×32, 64×64, and 128×128. Find the first tile that exceeds the peak FP32 ridge point of 75 ÷ 8 = 9.375 FLOP/B. For a BF16 tile of 256×256 (2 B per element), what is the AI (FLOP/B)?

Hint: FLOP = `2·BM·BN·K`, and bytes = `(BM+BN)·K·b`.

Answer format: `answer = [0.25, 8.0, 16.0, 32.0]` (in FLOP/B), `64×64`, and `128.0 FLOP/B`. Implementation: `tile_ai` and `ladder_ai`.

## Problem 3: Hand calculation of register pressure (★★)

A `BM = BN = 128` block is split into output pieces of `TM×TN = 8×8` for each thread. Find the number of threads per CTA (threads/CTA), the number of accumulator registers per thread (registers/thread), and the minimum number of registers per thread that one K step needs (registers/thread).

What happens to these values if you change to `TM = TN = 4`? In one sentence, explain how the change in register use affects the occupancy from ex01.

Hint: The number of threads per CTA is `(BM × BN) ÷ (TM × TN)` threads/CTA. For FP32 (4 B per element), one value takes one register. So, in addition to the `TM × TN` output accumulators (allocated via `cute.make_rmem_tensor`), the thread must also hold `TM` values of the A piece and `TN` values of the B piece in registers.

Answer format: `answer = {"threads":…, "acc_regs":…, "min_regs":…}`, for both settings. Implementation: `blocktile_config`.

## Problem 4: Hand calculation of the traffic that reuse reduces (★★)

Compute the FP32 (4 B per element) matrix product with `M = N = K = 4096`, using 128 × 128 tiles, assuming every request reaches DRAM. What is the total GMEM request traffic for A and B (in B per GEMM)?

Compare that figure with the traffic of a naive kernel that has no reuse at all. How many times larger is the naive total?

Hint: The total number of blocks is `(M/BM) × (N/BN)`. The bytes that one block requests are `(BM + BN) × K × b` (B/CTA).

Answer format: `answer = (tiled_bytes, naive_bytes, ratio)`. Implementation: `gmem_traffic_bytes` and `naive_traffic_bytes`.

## Problem 5: Hand calculation of wave quantization (★★★)

Wave quantization happens when the number of blocks does not divide evenly by the number of SMs. Then some SMs sit idle during the last wave.

If you divide a 4096 × 4096 output into 128 × 128 tiles, how many blocks do you get? If each SM takes one block at a time, and there are 148 SMs, how many waves does the work take? What is the SM utilization efficiency (%)?

If you make the tile 128 × 256, how does the efficiency change?

Hint: `waves = ceil(tiles/SMs)`, and efficiency = tiles/(waves·SMs).

Answer format: `answer = [(tiles, waves, efficiency), …]`. Implementation: `num_waves`.

## Problem 6: Find the bug and code a tiled GEMM (★★★★)

(a) Multiply two matrices of ones with `M = 70`, `K = 70`, `N = 45`, and `BM = BN = BK = 32`. What should each entry be? Inspect the K loop in [`buggy_tiled_gemm`](../solutions/ex07_gemm_tiling.py). Which terms are missing?

```python
import numpy as np
from exercises.solutions.ex07_gemm_tiling import buggy_tiled_gemm

A, B = np.ones((70, 70)), np.ones((70, 45))
C = buggy_tiled_gemm(A, B, 32, 32, 32)
print(C[0, 0], (A @ B)[0, 0])
```

(b) Implement `tiled_gemm(A, B, BM, BN, BK)`. It must handle the edge tiles (the partial tiles at the end) correctly. The check `np.allclose(tiled_gemm(A, B, …), A @ B)` must return True.

Hint: `K // BK` drops the remainder `K % BK`. NumPy slices are cut automatically when they go past the edge. The loop count, however, must round up (`ceil`).

Answer format: (a) one sentence. (b) The function. Implementation: `tiled_gemm`. The buggy version for comparison is `buggy_tiled_gemm`.

## Problem 7: Hand calculation of time lower bounds (★★★)

(a) For a `4096³` GEMM in FP16 (2 B per element), find the compute lower bound and the memory lower bound, in µs, using `max(FLOP/peak, bytes/BW)` where `BW` is memory bandwidth. Use a peak of 2,250 TFLOP/s per GPU and a bandwidth of 8 TB/s per GPU, assuming you touch A, B, and C once each.

Which one is the bottleneck?

(b) Now assume sustained rates of 1,800 TFLOP/s and 6,400 GB/s per GPU. Recalculate both lower bounds and the ridge point in FLOP/B. Does the bottleneck change?

Hint: The total computation is 2·4096³ ≈ 1.374 × 10^11 FLOP. The total traffic is 3·4096² × 2 B ≈ 1.007 × 10^8 B.

Answer format: `answer = (compute_us, memory_us, limiter)` for the vendor values. For part (b), `answer_sustained = (compute_us, memory_us, ridge_flop_per_b, limiter)`. Implementation: `gemm_time_lower_bound_us`, which returns the ridge point as `ridge_flop_per_b`.

---

## Practice problems

> These seven problems match the practice problems in [Chapter 7](../../chapters/ch07.md). The step-by-step solutions ("Show solution") are in Chapter 7.
> Calculation functions: `exercises/solutions/practice_ch07.py` (standard library only). Tests: from the book root, `python3 -m pytest -q exercises/test_practice_ch07.py`.
> The hardware constants are the B300 values: 148 SMs/GPU, 8 TB/s per GPU of HBM bandwidth (vendor), 2,250 TFLOP/s per GPU of dense BF16 compute, and 75 TFLOP/s per GPU of FP32 compute. Each SM has 228 KiB/SM (233,472 B/SM) of SMEM, 227 KiB/CTA (232,448 B/CTA) of opt-in SMEM, and 65,536 registers/SM. Use the times and counter values below as inputs to the model.

### Practice 1 (★★): How many pipeline stages fit in shared memory?

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p01)

A team builds a CuTe Python (`cutlass.cute`) BF16 GEMM kernel on the B300 (SM103) with tile sizes `BM = 128`, `BN = 256`, and `BK = 64`, where `BM` and `BN` set the output tile and `BK` sets the step along `K`.

The kernel allocates 5 pipeline stages in shared memory with `SmemAllocator`, and each stage holds one A tile and one B tile. The designer argues that more stages hide load latency better.

Use `check_pipeline_smem` from [the Python model](../solutions/practice_ch07.py) to check your arithmetic. Compare the total allocation against the per-CTA limit of 232,448 B before estimating how many blocks can share an SM.

(a) Explain in bytes why 5 stages fail.

(b) What is the largest number of stages that fits under the limit for one CTA?

(c) Suppose you cut the stages to 4, and then to 2. How many CTAs fit on one SM?

(d) Choose a setting, and state how you will check it.

### Practice 2 (★★★): Filter 81 tuning candidates with rules

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p02)

A new CuTe Python kernel needs a tile, and this problem picks one from 81 candidates. Each candidate sets `BM` and `BN` from {64, 128, 256}, `BK` from {16, 32, 64}, and `(TM, TN)` from {(4,4), (8,4), (8,8)}. Here `(TM, TN)` is the block of output cells that one thread computes in `make_rmem_tensor` fragments. Each element is BF16, and the pipeline uses 2 `SmemAllocator` stages.

A candidate must pass five rules. The rules run from top to bottom, and a candidate fails at the first rule it breaks.

1. Shape: `BM % TM = 0` and `BN % TN = 0`.
2. Threads: `(BM/TM) × (BN/TN)` is at most 1,024 and a multiple of 32.
3. Registers per thread: the estimate `TM·TN + TM + TN + 24` is at most 255. The estimate includes registers for the output, both inputs and loop state.
4. Registers per CTA: threads × registers per thread is at most 65,536 registers/SM.
5. Shared memory and occupancy: the 2-stage SMEM is at most 232,448 B/CTA, and the registers allow at least 2 CTAs per SM. The second part is a search rule for this problem only.

(a) How many candidates fail for each reason, and how many survive?

(b) Which candidates would you try first? Compare their arithmetic intensities. For a separate `4096³` GEMM, assume three candidates T1, T2 and T3 take 4,500, 4,600 and 5,100 µs. Calculate each rate with `tile_rate_tflops` and each time relative to T1 with `time_vs_base`.

(c) The large 128 × 256 tile is rejected, even though its arithmetic intensity (AI, FLOP per byte moved from memory) is high. Why?

(d) Write the rules as a function.

### Practice 3 (★★★): Choose a ladder step from four rows of an ncu table

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p03)

Consider four ways to compute the same `4096³` FP32 matrix product. Use these hypothetical profiler inputs to choose the next change for each kernel. Check your choices with `classify_kernels()` and your rates with `p3_report()`.

| Kernel | DRAM Throughput % | Compute (SM) % | Tensor pipe % | Top stall | Time (ms) |
|---|---|---|---|---|---|
| A_smem_tiled_fp32 | 35 | 25 | 0 | MIO Throttle | 13.0 |
| B_blocktile_fp32 | 20 | 62 | 0 | Barrier | 3.7 |
| C_coalesced_no_smem | 75 | 12 | 0 | Long Scoreboard | 19.0 |
| D_blocktile_fp32_v2 | 18 | 88 | 0 | Math Pipe Throttle | 2.60 |

Long Scoreboard means the warp waits for a global memory result. MIO (memory input/output) Throttle means the queue for shared memory and other MIO instructions is full. A Barrier stall means the warp waits at `arch.sync_threads()`. Math Pipe Throttle means the math unit that the next instruction needs is full.

(a) Use the duration in each row to calculate TFLOP/s.

(b) For each kernel, pick its rung on the ladder, and name the next rung to climb.

(c) Multiply Compute (SM) % by the B300 FP32 CUDA core peak of 75 TFLOP/s per GPU, then compare the product with your answer from (a). Explain why that product is only an estimate.

### Practice 4 (★★★): Find the output mapping bug in a 2D CTA tile

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p04)

An engineer copied a square-tile CuTe Python kernel and changed it to a rectangular tile with `BM = 64`, `BN = 128`, `TM = 8`, `TN = 4`, and 256 threads/CTA. Tensor `mC` has 64 rows, 128 columns, and a row pitch (the stride between consecutive rows) of `N = 128` elements.

After the change, every cell in columns 32 to 127 stays 0. Trace the destination indices in Python before issuing any stores on a GPU.

```python
from exercises.solutions.practice_ch07 import coverage_counts

BM, BN, TM, TN = 64, 128, 8, 4
for tid in (0, 7, 8, 63, 64, 255):
    thread_row, thread_col = divmod(tid, BM // TM)
    print(tid, thread_row * TM, thread_col * TN)
print(coverage_counts(BM, BN, TM, TN, 256, buggy=True))
```

(a) Find the bug and write the correct formula.

(b) Count the writes. Give four numbers: cells written once, cells written two or more times, cells that no thread writes, and writes outside the range.

(c) Explain how the symptoms and the counts match.

### Practice 5 (★★★★): The 3-stage cp.async kernel with a wrong wait_group N

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p05)

This CuTe Python kernel is a 3-stage pipeline that uses `cpasync.CopyG2SOp` (`cp.async`), which copies data from global memory to shared memory (`SmemAllocator`) without passing it through registers. The tile sizes are `BM = BN = 128` and `BK = 32`, and the data is BF16. With K = 256, the tile count is `T = 256 ÷ 32 = 8`. The kernel commits tiles 0 and 1 before the loop. At iteration `k` it issues and commits tile `k + 2` if that tile exists, calls `cute.arch.cp_async_wait_group(2)`, then synchronizes, computes on slot `k % 3` and synchronizes again. Which iteration first loses the guarantee that its input has arrived?

```python
from exercises.solutions.practice_ch07 import wait_table

for k, wait_n, safe in wait_table(lambda k: 2, stages=3, T=8):
    print(k, wait_n, safe)
```

(a) Use a table to show whether iteration k makes sure that tile k is done. Then find the risky iterations.

(b) Find the largest safe N for each iteration. Write a function of `k` and check it with `wait_table`. Compare the two-stage drain in [`sgemm_2d_dbuf_kernel`](../../kernels/matmul/ladder.py).

(c) Find the stage size, the total shared memory for 3 stages, and the number of CTAs per SM. Count shared memory only.

### Practice 6 (★★★★): Row start addresses and the tail tile: a K = 4100 BF16 GEMM

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p06)

One model layer runs a GEMM on a row-major BF16 matrix `A` with `M = 4100` and `K = 4100`. The CuTe Python kernel uses 16 B (128-bit) vectorized `cpasync.CopyG2SOp` (`cp.async`) loads with `BM = 128` and `BK = 32`, and the tensor's base address aligns to 16 B (`from_dlpack(..., assumed_align=16)`).

Some CTAs crash with a misaligned address. Remember that the last tile along a dimension can be only partly filled. That partial block is the tail tile.

(a) Which rows break the alignment, and how many are there?

(b) How many K tiles are there, and how many valid K columns does the last tile have?

(c) Find the tail in M.

(d) Choose the K padding, and write the planning function.

### Practice 7 (★★★★): What can five samples tell you about two GEMMs?

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p07)

Use the following sample times for two implementations of the same `4096³` BF16 GEMM. Check your conclusions with the functions in [practice_ch07.py](../solutions/practice_ch07.py).

| Run | Our kernel (ms) | cuBLAS (ms) |
|---|---|---|
| 1 | 0.092 | 0.090 |
| 2 | 0.090 | 0.092 |
| 3 | 0.093 | 0.090 |
| 4 | 0.091 | 0.089 |
| 5 | 0.094 | 0.091 |

A review document claims that our kernel beat cuBLAS.

(a) What is the median TFLOP/s of each kernel?

(b) What is the ratio of our kernel to cuBLAS?

(c) Do the sample ranges overlap?

(d) What can the document say honestly?
