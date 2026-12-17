# ex01 · Chapter 1 · Roofline, arithmetic intensity and occupancy

Count the reads and writes for one FP32 sum. Then replace the sum with a multiply and an add and see which counts change.

> [Chapter 1 · Overlapping loads at 25% occupancy](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p03)

[Chapter 1](../../chapters/ch01.md) · [Core solutions](../solutions/ex01_roofline_occupancy.py) · [Practice solutions](../solutions/practice_ch01.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part1.py -k ex01`.

> Assumed hardware for these problems is the B300 SXM6, the primary GPU of this book. Its vendor limits are **8 TB/s per GPU** of HBM3e bandwidth, **75 TFLOP/s per GPU** of non-tensor FP32 compute, **2,250 TFLOP/s per GPU** of dense BF16 Tensor Core compute, and **148 SMs/GPU** (Streaming Multiprocessors).
>
> Each SM holds **65,536 registers/SM**, **2,048 resident threads/SM**, **32 resident blocks/SM**, and **228 KiB/SM** (233,472 B/SM) of shared memory (SMEM). A warp has **32 threads/warp**.
>
> The maximum SM clock is **2.032 GHz** (measured on the B300), so 1 cycle at 2.032 GHz takes `1 / (2.032 × 10^9 cycle/s) ≈ 0.492 ns`. Chapter 1 also measured **6,720.7 GB/s per GPU** of bandwidth and **1,770.6 TFLOP/s per GPU** of BF16 GEMM on this device.
>
> Units: FLOP is a count of floating-point operations, and FLOP/s is a rate (`1 TFLOP/s = 10^12 FLOP/s`). AI is arithmetic intensity in FLOP/B. Bandwidth uses SI decimal rates in TB/s (`1 TB/s = 10^12 B/s`).
>
> Answer format: Write numbers with four significant digits, or in the unit that the problem gives. Use the `answer =` format at the end of each problem to check your work quickly.

---

## Problem 1: Hand calculation of arithmetic intensity (★)

Find the arithmetic intensity (AI, in FLOP/B) of two kernels. AI is the number of FLOP that a kernel does for each byte it moves to or from memory. The first kernel is FP32 vector addition, `c[i] = a[i] + b[i]`, with 4 B for each element. The second kernel is SAXPY (a scalar times a vector, plus a vector), `y[i] = a*x[i] + y[i]`, also with FP32 data.

Count the fused multiply-add (FMA, one instruction that does a multiply and an add) in SAXPY as 2 FLOP. The kernel reads `y` from memory, then writes the result back.

Hint: For each element, write down the FLOP and the bytes moved to and from DRAM (reads plus writes) as two separate numbers.

Answer format: `answer = (vec_add_ai, saxpy_ai)`, as a fraction or a decimal with four digits. Implementation: `arithmetic_intensity(flops, nbytes)`.

## Problem 2: Hand calculation of the ridge point (★)

The ridge point is the AI where the memory limit and the compute limit meet. Find the ridge point, in FLOP/B, for two rooflines. The first roofline has the FP32 ceiling of 75 TFLOP/s. The second roofline has the BF16 Tensor Core ceiling of 2,250 TFLOP/s.

A kernel has an AI of 8 FLOP/B. Is it memory-bound or compute-bound under each roofline? A memory-bound kernel is limited by the bytes it moves. A compute-bound kernel is limited by its FLOP/s.

Hint: The units work out as (TFLOP/s) / (TB/s) = FLOP/B.

Repeat the BF16 ridge calculation with the measured values from chapter 1: 1,770.6 TFLOP/s per GPU and 6,720.7 GB/s per GPU (6.7207 TB/s per GPU). Compare both ridge points: 281.25 FLOP/B from the vendor peaks, and `1,770.6 TFLOP/s ÷ 6.7207 TB/s ≈ 263.5 FLOP/B` (263.45 FLOP/B before rounding) from the measured values. Say which ridge point you would use for a kernel you measure on this GPU.

Answer format: `answer = (ridge_fp32, ridge_bf16, bound_fp32, bound_bf16)`. Implementation: `ridge_point` and `classify`.

## Problem 3: Hand calculation of attainable performance (★★)

Attainable performance is the highest FLOP/s that a kernel can reach for its AI. What is the highest performance, in TFLOP/s, that the vector addition from Problem 1 can reach? What percent of the FP32 peak of 75 TFLOP/s is that value?

Hint: Use `P = min(peak, AI × BW)`.

Answer format: `answer = (tflop_per_s, percent_of_fp32_peak)`. Implementation: `attainable_tflops`.

## Problem 4: GEMM and GEMV (★★)

(a) Find the ideal AI, in FLOP/B, of a GEMM (general matrix-matrix multiply) with M = N = K = 4096 in FP16 (2 B per element).

(b) Find the AI, in FLOP/B, of an FP16 GEMV (matrix-vector multiply) with M = 1 and N = K = 8192. This is one LLM decode layer. The total bytes include all three matrices, A, B, and C. Then find the memory lower bound for the time, in µs. Most of the traffic is the read of the weights, `K×N`.

(c) For both cases, find which region of the roofline each kernel falls in. Use the BF16 ridge point (`2,250 TFLOP/s ÷ 8 TB/s = 281.25 FLOP/B`) as the boundary.

Hint: `FLOP = 2MNK` and `bytes = (MK + KN + MN) · b`, where b is the bytes per element.

Answer format: `answer = (ai_gemm, ai_gemv, time_us)`. Implementation: `gemm_ai` and `memory_time_us`.

## Problem 5: Hand calculation of occupancy (★★★)

Occupancy is the share of the warp slots on an SM that hold resident warps. Find the following values for a kernel with 256 threads per block, 128 registers per thread, and 48 KiB of SMEM per block. Give the resident blocks per SM (blocks/SM), the resident warps per SM (warps/SM), the occupancy in percent, and the limiting resource. Then do the same for a kernel with 128 threads per block, 64 registers per thread, and 0 B of SMEM per block.

Hint: Find the block limit for each resource by dividing the SM total by what one block uses, then take the smallest result. The thread limit is `2,048 threads/SM ÷ 256 threads/block`, and the register limit is `65,536 registers/SM ÷ (256 threads/block × 128 registers/thread)`. The SMEM limit is `228 KiB/SM ÷ 48 KiB/block`.

This hint uses a simple formula. Real hardware reserves an extra 1 KiB/block (1,024 B/block) of SMEM and rounds each block's SMEM total up to a multiple of 128 B.

The hardware also rounds register use up in chunks of 256 registers/warp (see section 5 of chapter 1 and Practice 2). For the two settings in this problem, the simple formula and the real formula give the same answer.

Additional question (when the simple formula is wrong): With 228 KiB/SM (233,472 B/SM), a block asks for 57 KiB/block (58,368 B/block). The simple formula gives `⌊228 KiB/SM ÷ 57 KiB/block⌋ = 4 blocks/SM`.

The real formula gives `⌊233,472 B/SM ÷ (58,368 B/block + 1,024 B/block)⌋ = ⌊233,472 B/SM ÷ 59,392 B/block⌋ = 3 blocks/SM`. Explain why the real answer is one block lower, using the total number of bytes.

<details><summary>Show solution</summary>

The hardware reserves an extra 1 KiB of SMEM (1,024 B) for each block. One block then really uses `58,368 B/block + 1,024 B/block = 59,392 B/block`. Four blocks need `4 blocks × 59,392 B/block = 237,568 B`. The SM limit is 233,472 B/SM, so four blocks do not fit. The maximum is **3 blocks/SM**.

</details>

Answer format: `answer = {"blocks":…, "warps":…, "occupancy":…, "limiter":…}`. Implementation: `occupancy` (simple formula). The real calculation, with the hardware rounding rules, is in section 5 of chapter 1 and in Practice 2.

## Problem 6: Latency hiding and Little's law (★★★)

DRAM latency is 600 cycles, and the clock is the maximum SM clock of 2.032 GHz. So the latency is 600 cycles ÷ (2.032 × 10^9 cycle/s) ≈ 295.3 ns. This uses the same assumption as section 3 of chapter 1.

Little's law says that the work in flight equals the throughput times the latency. Work in flight is the data that has been requested from memory but has not yet returned. Use Little's law to find how many bytes must be in flight across the whole GPU to fill the 8 TB/s bandwidth.

Convert this value to bytes per SM (B/SM) across the 148 SMs. If one warp issues one 128-bit vector load (`16 B = 4×Float32` per thread), how many warps does each SM need? What percent of the 64 warps per SM is that?

Hint: When you compute `bytes = BW × latency`, match the units. Use `TB/s = 10^12 B/s` and `ns = 10^-9 s`, so `1 TB/s × 1 ns = 1,000 B`. Find the latency with `latency[ns] = cycles ÷ clock[GHz]`. If one warp reads one 128-bit vector (`16 B`) per thread, the warp reads `32 threads/warp × 16 B/thread = 512 B/warp`.

Answer format: `answer = (total_bytes, warps_per_sm, percent_of_64)`, where percent = 100 · warps / 64. The answer is (2,362,205 B/GPU, 32 warps/SM, 50.0 %). Implementation: `cycles_to_ns`, `bytes_in_flight`, and `warps_to_saturate`.

## Problem 7: Find the bug in an occupancy calculator (★★★)

A teammate wrote the occupancy calculator below. For the first setting in Problem 5, it returns 50% instead of 25%. Which part is missing?

```python
def buggy_occupancy(threads, regs_per_thread, smem, L):
    warps_per_block = ceil(threads / 32)
    blocks = min(L["max_threads"] // threads,
                 L["smem"] // smem if smem else L["max_blocks"],
                 L["max_blocks"])
    return blocks * warps_per_block / L["max_warps"]
```

Hint: How many kinds of resource limits are there? Which limit is missing from the list?

Answer format: One sentence. Name the missing resource limit and give the correct value. The solution module contains `buggy_occupancy` for comparison.

## Problem 8: Coding a roofline table (★★★)

Implement the function `roofline_table(kernels, peak_tflops, bw_tbs)`. The input is `kernels = [(name, flops, bytes), …]`. The function returns `[(name, ai, "memory-bound" or "compute-bound", attainable_tflops), …]` in the same order as the input.

Example: `[("vec_add", 1, 12), ("gemm4096_fp16", 2*4096**3, 3*4096**2*2)]` with `peak=2250` and `bw=8`.

Hint: Combine the functions from Problems 1 to 3. The code takes four lines.

Answer format: The list described above. Implementation location: `exercises/solutions/ex01_roofline_occupancy.py::roofline_table`.

---

## Practice problems

> Work through each problem before opening its [Chapter 1 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:practice).
> Calculation functions: `exercises/solutions/practice_ch01.py`. Tests: `python3 -m pytest -q exercises/test_practice_ch01.py` from the book root (16 tests).
> The constants are the B300 values above. Practice 7 uses the A100 values: 108 SMs, bandwidth 2.039 TB/s, a 1.41 GHz clock, and 164 KiB (167,936 B) of SMEM per SM. Its other per-SM limits equal the B300 limits.
> Practice 1 numbers are illustrative, except where a problem marks a value as measured on the B300.

### Practice 1 (★): Is this vector add slow?

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p01)

A teammate shows one line of an `nsys` (Nsight Systems) summary: `vec_add_f32` takes 130.0 µs on average. The kernel computes `c[i] = a[i] + b[i]` for N = 2^26 float values. The colleague says the kernel uses only 0.69 % of the FP32 peak of 75 TFLOP/s, so the kernel is broken.

(a) Find the bytes the kernel moves, the bandwidth it reaches, and its share of the 8 TB/s vendor bandwidth (%).
(b) Use the time floor T ≥ max(F/Π, Q/β), where F is the FLOP count, Π is the peak FLOP/s, Q is the bytes moved, and β is the bandwidth, to find the lower bound for the time (µs). Then find how many percent slower the 130.0 µs kernel runs than that bound.
(c) A large copy kernel on the same B300 reaches 6.22 TB/s (B300 measured). How does that change your verdict?
(d) Explain in one sentence why the 0.69 % figure asks the wrong question.

### Practice 2 (★★): Read the occupancy steps from the register count in a ptxas log

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p02)

On the B300, you dump the PTX of an aggressively unrolled CuTe Python `@cute.kernel` with 256 threads per CTA and no shared memory (`CUTE_DSL_KEEP=ptx`) and run `ptxas -arch=sm_103a -v`. The log prints `Used 168 registers, 0 bytes spill stores`.

(a) Use the occupancy formulas of section 5. Find the resident blocks per SM, the resident warps, the occupancy (%), and the limiting resource.
(b) Which register count per thread gives 25 % occupancy, and which gives 50 %?
(c) You lower the unroll factor `UNROLL` (or cap `ptxas --maxrregcount`) to fit 2 CTAs per SM. What register limit per thread does 2 CTAs/SM allow, and what risk does forcing a tighter register cap create?

### Practice 3 (★★): 25 % occupancy because of registers: how many loads must a copy kernel overlap?

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p03)

A copy kernel uses 128 registers per thread. Two blocks of 256 threads fit on each SM, so 512 threads are resident (25 % occupancy). Assume a memory latency of 600 cycles, the maximum SM clock of 2.032 GHz, and 8 TB/s of bandwidth.

(a) Find the bytes in flight per SM that saturate the bandwidth.
(b) If each thread issues one 4 B `Float32` load, what share of the bandwidth can the SM use?
(c) How many loads per thread fill the bandwidth, for scalar `Float32` (4 B) and for a 128-bit vector (`4×Float32`, 16 B)?
(d) Write a CuTe Python `@cute.kernel` that meets the answer to (c).

### Practice 4 (★★★): The in-house roofline calculator says that RMSNorm is compute-bound

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p04)

A teammate's script (shown in Chapter 1, Practice 4) prints a time floor for RMSNorm (Root Mean Square Normalization) on a B300. The input is BF16, with 4,096 tokens and a hidden size of 8,192.

The script wrongly labels the kernel compute-bound with a floor of 5.97 × 10^10 µs (about 16.6 hours). The buggy lines are marked (a), (b), and (c) in that listing.

(a) Find and fix the unit bug in the ridge line.
(b) Find and fix the byte count bug in the AI line.
(c) Find and fix the unit bug in the time line.
(d) Fix only one bug. Show what the output becomes.
(e) RMSNorm does not use Tensor Cores. Recompute the roof with the FP32 peak of 75 TFLOP/s. Explain why both roofs still say memory-bound.

### Practice 5 (★★★): How many extra bytes does eager PyTorch move for RMSNorm?

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p05)

Eager mode runs one GPU kernel for each operation. This problem uses BF16 RMSNorm with a shape of 4096 × 8192. Each intermediate tensor goes to HBM and is read back.

(a) Count the passes through HBM and the bytes they move.
(b) Find the time floor for the eager code, for a two-kernel version, and for a fully fused kernel. Compare them.
(c) On the B300, the same code on a 4096 × 4096 BF16 input measured a median of 97.9 µs (B300 measured). What does the byte model explain, and what does it leave out?

### Practice 6 (★★★★): Batch size and quantization on a decode server

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p06)

One layer computes Y = X·W, with W of shape 8192 × 8192 in BF16. X and Y have shape M × 8192. The math runs on BF16 Tensor Cores at 2,250 TFLOP/s.

(a) For M = 1, find the AI (FLOP/B) and the time floor (µs).
(b) For M = 128, find the AI.
(c) Find the smallest M that makes the layer compute-bound. How much does the time floor grow compared with M = 1, and how much less time does each token take?
(d) The weight is stored as FP8 (1 B per element) or as 4-bit values (0.5 B per element), and the math stays BF16. For each format, find the smallest M that makes the layer compute-bound, and the time floor at M = 1.

### Practice 7 (★★★★): A kernel tuned on the B300 becomes slow on an A100

[Worked solution in Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:p07)

A streaming kernel uses 256 threads/block, 64 registers/thread, and 56 KiB/block (57,344 B/block) of SMEM, and each thread issues one 4 B/thread load. Both GPUs have a memory latency of 600 cycles, with clocks of 2.032 GHz (B300 maximum) and 1.41 GHz (A100).

The B300 has 148 SMs/GPU, 8 TB/s per GPU of bandwidth, and 228 KiB/SM of SMEM. The A100 has 108 SMs/GPU, 2.039 TB/s per GPU of bandwidth, and 164 KiB/SM of SMEM.

(a) On each GPU, find the resident blocks per SM, the occupancy (%), and the limiting resource.
(b) Find the bytes in flight per SM that each GPU needs, and the bandwidth ceiling with one 4 B load per thread.
(c) To get 3 blocks back on the A100, what is the largest SMEM request per block (in bytes)? How many loads per thread does the kernel then need?
(d) What happens if each thread issues a 16 B 128-bit (`4×Float32`) vector load instead?

Compare your numbers with the [worked problems](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:practice) and run `python3 -m pytest -q exercises/test_practice_ch01.py` from the repository root.
