# ex07 · Chapter 7 · GEMM tiles, shared memory and registers

Sketch one step of the multiplication. Label the shared tile for each input and count the bytes in each before adding another stage.

> [Chapter 7 · How many pipeline stages fit in SMEM?](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p01)

[Chapter 7](../../chapters/ch07.md) · [Core solutions](../solutions/ex07_gemm_tiling.py) · [Practice solutions](../solutions/practice_ch07.py)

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

For FP32 (4 B per element), find the AI (FLOP/B) of tiles that are 1×1, 32×32, 64×64, and 128×128. Find the first tile that passes the B300 FP32 ridge point (75 ÷ 8 = 9.375 ≈ 9.4 FLOP/B vendor; 10.1 FLOP/B measured). For a BF16 tile of 256×256 (2 B per element), what is the AI (FLOP/B)?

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

(a) In the code below, the result is wrong when `M = 70`, `K = 70`, `N = 45`, and `BM = BN = BK = 32`. Why is the result wrong?

```python
for kt in range(K // BK):                      # ← ?
    k0 = kt * BK
    acc += A[m0:m0+BM, k0:k0+BK] @ B[k0:k0+BK, n0:n0+BN]
```

(b) Implement `tiled_gemm(A, B, BM, BN, BK)`. It must handle the edge tiles (the partial tiles at the end) correctly. The check `np.allclose(tiled_gemm(A, B, …), A @ B)` must return True.

Hint: `K // BK` drops the remainder `K % BK`. NumPy slices are cut automatically when they go past the edge. The loop count, however, must round up (`ceil`).

Answer format: (a) one sentence. (b) The function. Implementation: `tiled_gemm`. The buggy version for comparison is `buggy_tiled_gemm`.

## Problem 7: Hand calculation of time lower bounds (★★★)

(a) For a `4096³` GEMM in FP16 (2 B per element), find the compute lower bound and the memory lower bound, in µs, using `max(FLOP/peak, bytes/BW)` where `BW` is memory bandwidth. Use a peak of 2,250 TFLOP/s per GPU and a bandwidth of 8 TB/s per GPU, assuming you touch A, B, and C once each.

Which one is the bottleneck?

(b) Repeat the calculation with the measured values from Chapter 1: 1,770.6 TFLOP/s per GPU and 6,720.7 GB/s per GPU. Show both lower bounds with the arithmetic, find the measured ridge point in FLOP/B, and say whether the bottleneck changes.

Hint: The total computation is 2·4096³ ≈ 1.374 × 10^11 FLOP. The total traffic is 3·4096² × 2 B ≈ 1.007 × 10^8 B.

Answer format: `answer = (compute_us, memory_us, limiter)` for the vendor values. For part (b), `answer_measured = (compute_us, memory_us, ridge_flop_per_b, limiter)`. Implementation: `gemm_time_lower_bound_us`, which returns the ridge point as `ridge_flop_per_b`.

---

## Practice problems

> These seven problems match the practice problems in [Chapter 7](../../chapters/ch07.md). The step-by-step solutions ("Show solution") are in Chapter 7.
> Calculation functions: `exercises/solutions/practice_ch07.py` (standard library only). Tests: from the book root, `python3 -m pytest -q exercises/test_practice_ch07.py`.
> The hardware constants are the B300 values: 148 SMs/GPU, 8 TB/s per GPU of HBM bandwidth (vendor), 2,250 TFLOP/s per GPU of dense BF16 compute, and 75 TFLOP/s per GPU of FP32 compute. Each SM has 228 KiB/SM (233,472 B/SM) of SMEM, 227 KiB/CTA (232,448 B/CTA) of opt-in SMEM, and 65,536 registers/SM. The logs and tables are teaching data unless a row says it is measured.

### Practice 1 (★★): What does one log line show? The pipeline stage count and the SMEM limit

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p01)

A team builds a CuTe Python (`cutlass.cute`) BF16 GEMM kernel on the B300 (SM103) with tile sizes `BM = 128`, `BN = 256`, and `BK = 64`, where `BM` and `BN` set the output tile and `BK` sets the step along `K`.

The kernel allocates 5 pipeline stages in shared memory with `SmemAllocator`, and each stage holds one A tile and one B tile. The designer argues that more stages hide load latency better.

The log below comes from a B300 CuTe Python run (`labs/ch07_tiles_bf16_cute_b300.py`, passing `smem = nbytes` to `.launch(...)`). It requests 245,760 B/CTA (the 5-stage size of this problem), 232,448 B/CTA (the per-CTA opt-in ceiling), and 196,608 B/CTA (4 stages).

```
$ python3 labs/ch07_tiles_bf16_cute_b300.py
[device] NVIDIA B300 SXM6 PC  smem/SM = 233472 B  smem/block (opt-in max) = 232448 B
[launch] SmemAllocator dynamic_smem = 245760 B -> FAILED (CompilerDiagnosticError: error: compiler pass failed)
[launch] SmemAllocator dynamic_smem = 232448 B -> launch OK (out[0]=3.0)
[launch] SmemAllocator dynamic_smem = 196608 B -> launch OK (out[0]=3.0)
```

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
3. Registers per thread: the estimate `TM·TN + TM + TN + 24` is at most 255. Check the real count by dumping PTX (`CUTE_DSL_KEEP=ptx`) and running `ptxas -v` (a hardware-level compiler check on the emitted PTX).
4. Registers per CTA: threads × registers per thread is at most 65,536 registers/SM.
5. Shared memory and occupancy: the 2-stage SMEM is at most 232,448 B/CTA, and the registers allow at least 2 CTAs per SM. The second part is a search rule for this problem only.

(a) How many candidates fail for each reason, and how many survive?

(b) Which candidate is best, and why?

(c) The large 128 × 256 tile is rejected, even though its arithmetic intensity (AI, FLOP per byte moved from memory) is high. Why?

(d) Write the rules as a function.

### Practice 3 (★★★): Choose a ladder step from four rows of an ncu table

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p03)

Four kernels compute the same `4096³` FP32 matrix multiply, and Nsight Compute (`ncu`) profiled each one. The table lists DRAM throughput, Compute (SM) %, Tensor pipe %, the top stall, and runtime.

The times for kernels A, B, and C are the B300 values at `N = 4096` from [the B300 logs in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:b300-measured). The DRAM and Compute percentages come from a teaching log, and kernel D is an invented example.

| Kernel | DRAM Throughput % | Compute (SM) % | Tensor pipe % | Top stall | Time (ms) |
|---|---|---|---|---|---|
| A_smem_tiled_fp32 | 35 | 25 | 0 | MIO Throttle | 12.76 |
| B_blocktile_fp32 | 20 | 62 | 0 | Barrier | 3.65 |
| C_coalesced_no_smem | 75 | 12 | 0 | Long Scoreboard | 19.10 |
| D_blocktile_fp32_v2 | 18 | 88 | 0 | Math Pipe Throttle | 2.60 |

Long Scoreboard means the warp waits for a global memory result. MIO (memory input/output) Throttle means the queue for shared memory and other MIO instructions is full. A Barrier stall means the warp waits at `arch.sync_threads()`. Math Pipe Throttle means the math unit that the next instruction needs is full.

(a) Use the measured time to find each kernel's achieved TFLOP/s.

(b) For each kernel, pick its rung on the ladder, and name the next rung to climb.

(c) Multiply Compute (SM) % by the B300 FP32 CUDA core peak of 75 TFLOP/s per GPU, then compare the product with your answer from (a). Explain why that product is only an estimate.

### Practice 4 (★★★): Find the output mapping bug in a 2D CTA tile

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p04)

An engineer copied a square-tile CuTe Python kernel and changed it to a rectangular tile with `BM = 64`, `BN = 128`, `TM = 8`, `TN = 4`, and 256 threads/CTA. Tensor `mC` has 64 rows, 128 columns, and a row pitch (the stride between consecutive rows) of `N = 128` elements.

After the change, every cell in columns 32 to 127 stays 0. The NVIDIA memory checker, `compute-sanitizer`, also reports global memory writes outside the array.

```python
tid, _, _ = cute.arch.thread_idx()
thread_row = tid // (BM // TM)
thread_col = tid % (BM // TM)
for i in cutlass.range_constexpr(TM):
    for j in cutlass.range_constexpr(TN):
        mC[thread_row * TM + i, thread_col * TN + j] = acc[i, j]   # N = 128
```

(a) Find the bug and write the correct formula.

(b) Count the writes. Give four numbers: cells written once, cells written two or more times, cells that no thread writes, and writes outside the range.

(c) Explain how the symptoms and the counts match.

### Practice 5 (★★★★): The 3-stage cp.async kernel with a wrong wait_group N

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p05)

This CuTe Python kernel is a 3-stage pipeline that uses `cpasync.CopyG2SOp` (`cp.async`), which copies data from global memory to shared memory (`SmemAllocator`) without passing it through registers. The tile sizes are `BM = BN = 128` and `BK = 32`, and the data is BF16. With K = 256, the tile count is `T = 256 ÷ 32 = 8`. Some runs give wrong values, most often in the last two iterations.

```python
load_tile(0); cute.arch.cp_async_commit_group()   # group 0: tile 0
load_tile(1); cute.arch.cp_async_commit_group()   # group 1: tile 1
for k in range(T):
    if k + 2 < T:
        load_tile(k + 2)
        cute.arch.cp_async_commit_group()         # commit only when the tile exists
    cute.arch.cp_async_wait_group(2)              # always 2  <- suspect line
    cute.arch.sync_threads()
    compute(k % 3)
    cute.arch.sync_threads()
```

(a) Use a table to show whether iteration k makes sure that tile k is done. Then find the risky iterations.

(b) Find the correct N, and fix the code.

(c) Find the stage size, the total shared memory for 3 stages, and the number of CTAs per SM. Count shared memory only.

### Practice 6 (★★★★): Row start addresses and the tail tile: a K = 4100 BF16 GEMM

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p06)

One model layer runs a GEMM on a row-major BF16 matrix `A` with `M = 4100` and `K = 4100`. The CuTe Python kernel uses 16 B (128-bit) vectorized `cpasync.CopyG2SOp` (`cp.async`) loads with `BM = 128` and `BK = 32`, and the tensor's base address aligns to 16 B (`from_dlpack(..., assumed_align=16)`).

Some CTAs crash with a misaligned address. Remember that the last tile along a dimension can be only partly filled. That partial block is the tail tile.

(a) Which rows break the alignment, and how many are there?

(b) How many K tiles are there, and how many valid K columns does the last tile have?

(c) Find the tail in M.

(d) Choose the K padding, and write the planning function.

### Practice 7 (★★★★): Is the claim "we beat cuBLAS" honest?

[Worked solution in Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:p07)

The team timed our CuTe Python kernel and cuBLAS on the same `4096³` BF16 GEMM using `torch.cuda.Event(enable_timing=True)` timers (in ms). Each kernel ran 5 times after one warm-up run.

The table below is a teaching log whose cuBLAS median matches a B300 run of this shape.

| Run | Our kernel (ms) | cuBLAS (ms) |
|---|---|---|
| 1 | 0.0912 | 0.0900 |
| 2 | 0.0904 | 0.0923 |
| 3 | 0.0918 | 0.0902 |
| 4 | 0.0907 | 0.0897 |
| 5 | 0.0935 | 0.0917 |

A review document claims that our kernel beat cuBLAS.

(a) What is the median TFLOP/s of each kernel?

(b) What is the ratio of our kernel to cuBLAS?

(c) Is there overlap between the two measurement ranges?

(d) What can the document say honestly?
