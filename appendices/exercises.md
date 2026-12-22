# Exercises and Practice Sets {#app:exercises}

::: chapterlead
A kernel returns 44 as expected. Can you change one input to expose an indexing error?
:::

Try [one new case per kernel](#kernel-exercises) after the walkthrough. When you come back, [mix three problems](#return-practice) before reopening the chapter. For a particular topic, use the [map of problem sets](#map-of-the-sets).

## Three tests that cross a tile boundary {#kernel-exercises .unnumbered}

Each of the [three kernels](#kernel-guide) must preserve its mathematical result when you change how the work is divided. Allow for rounding when the order of addition changes. Pick one output and predict which intermediate values can change. The traces below run on a CPU.

:::: {#path-rmsnorm-test .practiceletter letter="A" stars="2"}
RMSNorm · Move just the 4

Normalize a row of 2,051 numbers. Put a 3 at column 0, a 4 at column 2050 and zeros everywhere else. With unit weights and $\epsilon=10^{-6}$, the first result is $3/\sqrt{25/2051+\epsilon}$, or 27.125 rounded to BF16. Now move the 4 to column 2047. Which thread owns it? Which two warp sums change? Does the first output change?

``` {.bash}
python3 labs/ch10/trace.py --stage vector --width 2051
python3 labs/ch10/trace.py --stage vector --width 2051 --other 2047
```

::: solution
A tile contains $256\times8=2048$ elements. Column 2050 is in tile 1, thread 0, position 2 of a short pack. Column 2047 is in tile 0, thread 255, position 7 of a full pack. The last warp now contributes 16 instead of zero, and the first warp contributes 9 instead of 25. The denominator still uses 2,051 real columns. The sum of squares stays 25, so the first BF16 output stays 27.125. Check [the guard on the final pack](#rmsnorm-vector).
:::
::::

:::: {#path-gemm-test .practiceletter letter="B" stars="3"}
GEMM · Change which lanes supply the 14

Compute `C[17,2]` as the dot product of row 17 of A and column 2 of B. Of the 128 products, only $6\times5$ at $k=3$ and $2\times7$ at $k=67$ are nonzero. All other inputs in this row and column are zero. Move the 2 and the 7 to $k=68$. Would the final 44 reveal that shift?

Predict the shared-memory slot, the two input lanes, the accumulator and the result of resetting the accumulator at each tile. Check with `python3 labs/ch07/trace.py --k 128 --second 68`.

::: solution
Position 68 is tile 1, local position 4 in slot 1 of [step 9](#gemm-mma). Pair 2 takes the place of pair 1. The A and B lanes move from 5 and 9 to **6 and 10**. The C cell is unchanged, so lane 5 keeps `c0`. Correct accumulation gives 44 and resetting gives 14. Moving both factors together leaves the dot product invariant. To catch an indexing error, move only one factor. Its partner will be zero and the expected result will fall to 30.
:::
::::

:::: {#path-attention-test .practiceletter letter="C" stars="3"}
FlashAttention-4 · Make a missing correction hard to see

Query 129 takes a weighted average of values at keys 0 through 129. For keys 0, 1, 128 and 129 the (score, value) pairs are (2, 4), (9, 0.5), (1, 2) and (3, −1). Other eligible keys have score −64 and value zero. Future key 130 has (32, 9). Exclude it, exponentiate each remaining score, multiply by its value, sum and divide by the sum of the weights. Expect a result close to 0.5.

Read from the right in tiles of 128 keys, then try 256. Which run tests the rescaling of old sums? Does a single tile still test the causal mask?

``` {.bash}
python3 labs/ch11/trace.py --score 9
python3 labs/ch11/trace.py --score 9 --width 256
```

::: solution
With 128 keys per tile, the reference rises from 3 to 9. The gap in base-two units is $6\log_2 e\approx8.66$, so even the delayed rule multiplies both old sums by $e^{-6}\approx0.002479$. With width 256 there are no earlier sums to correct. Both runs must still reject the score of 32 at key 130. Check for `O[0]=0.499977` and zero [key and value gradients](#fa4-backward) there.
:::
::::

Do the reference tests catch the wrong warp sum, a lost partial product and a future key? With NumPy and pytest installed as in the [exercise setup](#how-to-work-through-a-set), check the three CPU models.

``` {.bash}
python3 -m pytest -q exercises/test_rmsnorm_path.py
python3 -m pytest -q exercises/test_gemm_path.py
python3 -m pytest -q exercises/test_fa4_path.py
```

## Return without the worked example {#return-practice .unnumbered}

Pick a row on a later visit. Sketch an answer to each question **before** opening its solution. If you miss one, use the link in the explanation to find the first step that differed. Come back on another day with a different row.

| Visit | First problem | Second problem | Third problem |
|:---|:---|:---|:---|
| After the first session | [A sign flip](#recall-01) | [Element sizes](#recall-02) | [A missing warp](#recall-03) |
| After the first GEMM | [A short load](#recall-04) | [Two reads of bank 2](#recall-06) | [Two ways to get 14](#recall-07) |
| After measuring | [Traffic and time](#recall-05) | [One outstanding copy](#recall-08) | [Ten input tiles](#recall-09) |
| After attention | [A saved row](#recall-10) | [Two averages](#recall-11) | [A shifted pointer](#recall-12) |
| After distributing work | [A changed sign](#recall-13) | [A duplicated bias](#recall-14) | [Two weighted experts](#recall-15) |
| A week later | [Partial squares](#recall-16) | [A final kernel test](#recall-17) | [Rebuild one warp tile](#try-lane-grid) |

**One last comparison.** In all three calculations, two workers have numbers 3 and 4. In RMSNorm they own different features. In GEMM they have partial sums for one cell. In attention they have local averages with weight sums 1 and 3 at a common reference. What should the workers send, and what should the receiver compute?

::: solution
For RMSNorm they send 9 and 16 for a sum of squares of 25. The divisor is the full number of features. For GEMM they send 3 and 4 and the receiver stores 7. For attention they send numerator and denominator pairs (3, 1) and (12, 3). The receiver divides 15 by 4 to get 3.75. If the references differ, send the reference too and rescale before adding. The word *reduction* alone does not tell us what to add.
:::

## How to work through a set {#how-to-work-through-a-set .unnumbered}

In Chapter 2, six threads copy 24 floats. When you change the stride from two to one, does thread 3 still start at the same slot? Predict its four reads before the second run.

Start in the [chapter labs](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs). Run `lab.py` with Python 3.9 or later on a CPU. Each chapter also has a `cute.py` kernel and [GPU instructions](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs#gpu-setup).

``` {.bash title="From the repository root"}
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
```

The four reads change from `[9,11,13,15]` to `[12,13,14,15]`. Holding the starting slot at 9 and changing just the stride would give `[9,10,11,12]`. That would overlap another thread’s work. Use the [complement](#ch05:complement) to explain why. Then open the [Chapter 2 problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex02_cute_layout.md) and work out the six starting offsets by hand.

Implement `complement` in your copy of the [solution file](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex02_cute_layout.py#L175). Keep the signature. The tests check the supplied answer until you replace it. In a Python 3.10 or later environment, install NumPy and pytest once. Check your function, then the rest of the core set.

``` {.bash title="Check one problem and the core set"}
python3 -m pip install 'numpy>=2,<3' 'pytest>=8,<10'
python3 -m pytest -q exercises/test_part1.py::test_ex02_complement
python3 -m pytest -q exercises/test_part1.py -k ex02
```

Run the remaining examples and tests from the same repository root. For each `buggy_*` implementation, find the smallest input that exposes the error.

::: callout
Which numbers to use

Use the [B300 resource limits](#app:cheatsheet) unless a problem gives a different budget. The examples use 148 SMs, 65,536 registers per SM and a clock of 2.032 GHz. The peak rates are 8 TB/s for HBM, 75 TFLOP/s for FP32 and 2,250 TFLOP/s for dense BF16.

The lower rates, launch times and profiler counters in the exercises are inputs to a model. Replace them with values from your own kernel when you test a prediction.
:::

## Map of the sets {#map-of-the-sets .unnumbered}

- [ex01 · Roofline, arithmetic intensity and occupancy](#ex01-roofline-arithmetic-intensity-occupancy) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch01) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex01_roofline_occupancy.md)

- [ex02 · CuTe layout algebra](#ex05-cute-layout-algebra) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch02) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex02_cute_layout.md)

- [ex03 · Coalescing, vector copies and warp collectives](#ex02-coalescing-shuffle-reduction-scan) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch03) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex03_coalescing_reduction.md)

- [ex04 · PTX state spaces, machine code and proxy fences](#ex03-ptx-state-spaces-reading-sass-proxy-fence) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch04) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex04_ptx_proxy.md)

- [ex05 · Profiling kernels and checking repeatability](#ex11-ncu-metric-triage-and-a-determinism-audit) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch05) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex05_ncu_triage.md)

- [ex06 · Shared memory banks, padding and swizzles](#ex06-smem-bank-conflicts-padding-vs-swizzle) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch06) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex06_swizzle_banks.md)

- [ex07 · GEMM tiles, shared memory and registers](#ex04-gemm-tiling-smem-registers-ai) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch07) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex07_gemm_tiling.md)

- [ex08 · Pipeline stages, barrier phases and deadlocks](#ex07-mbarrier-pipelines-stage-phase-deadlock) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch08) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex08_mbarrier_pipeline.md)

- [ex09 · Blackwell Tensor Cores, quantization and tensor memory](#ex08-mxfp8-and-nvfp4-quantization-tmem-size-wgmma-vs-tcgen05) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch09) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex09_nvfp4_tmem.md)

- [ex10 · What fusion saves in memory traffic](#ex10-hbm-traffic-of-kernel-fusion) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch10) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex10_fusion_traffic.md)

- [ex11 · Online softmax and FlashAttention](#ex09-online-softmax-and-flashattention) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch11) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex11_online_softmax.md)

- [ex12 · CuTe Python layouts, memory budgets and profiler reports](#ex13-cute-dsl-in-python-layouts-swizzle-banks-and-smem-budget) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch12) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex12_cute_dsl_python.md)

- [ex13 · Modeling GPU kernels in Python](#ex14-python-native-cuda-cutile-cuda.core-helion-and-tilelang) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch13) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex13_python_native_cuda.md)

- [ex14 · Multi-GPU memory, communication and overlap](#ex12-memory-and-communication-sizing-for-tp-pp-and-fsdp-and-overlap) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch14) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex14_parallelism_sizing.md)

- [ex15 · Routing and grouped GEMM for mixture-of-experts models](#ex15-mixture-of-experts-dual-level-nvfp4-sm103-grouped-gemm) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch15) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex15_moe_nvfp4_grouped_gemm.md)

- [ex16 · Persistent scheduling, Stream-K and megakernels](#ex16-megakernels-blackwell-clc-stream-k-l2-release-acquire) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch16) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex16_megakernels_persistent_scheduling.md)

- [ex17 · Inside GPU compilers](#ex17-gpu-compiler-internals-gf2-layouts-nvptx-sass-scoreboards) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch17) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex17_gpu_compiler_internals.md)

## Key problems and solutions, set by set {#key-problems-and-solutions-set-by-set .unnumbered}

The worked examples show how to check intermediate results. Stars mark difficulty. The practice links take you to the problems in each chapter. Their numbers can differ from those in the separate problem file.

## ex01 · Roofline, arithmetic intensity and occupancy {#ex01-roofline-arithmetic-intensity-occupancy}

::: mininote
[Chapter 1](#ch01) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch01) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex01_roofline_occupancy.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex01_roofline_occupancy.py)
:::

:::: practicelabel
Worked example 1 · Why SAXPY is memory-bound

SAXPY updates a vector in place. With `a = 2`, `x[i] = 3` and `y[i] = 5`, the assignment `y[i] = a*x[i] + y[i]` stores 11. Use FP32 and assume `a` stays in a register. What arithmetic intensity does SAXPY have? What fraction of the B300's FP32 peak could it reach at 8 TB/s?

::: solution
One fused multiply-add does two FLOP. Reading `x` and `y` and writing `y` moves 12 bytes. The intensity is $2/12=1/6$ FLOP/B, well below the FP32 ridge of $75/8=9.375$ FLOP/B.

Multiplying the intensity by 8 TB/s gives **1.333 TFLOP/s**, or **1.78%** of the 75 TFLOP/s compute peak. The percentage compares two rates. It does not tell us how many execution units were idle. At 80% of peak bandwidth, the kernel gets 6.4 TB/s and the estimate falls to 1.067 TFLOP/s.
:::
::::

:::: practicelabel
Worked example 2 · Which resource limits occupancy?

Each block uses 256 threads, 128 registers per thread and 48 KiB of shared memory. How many blocks can reside on one SM? Find the occupancy and the limiting resource.

::: solution
Threads allow $2{,}048/256=8$ blocks. The simple shared-memory model allows $\lfloor228/48\rfloor=4$. Adding the 1 KiB per-block reservation used in `ex05` gives the same count.

Each block needs $256\times128=32{,}768$ registers. Only **two blocks** fit. With eight warps apiece, they occupy $16/64=$ **25%** of the warp slots.

Would 96 registers per thread help? Three blocks would still need 73,728 registers. To fit three blocks, each thread gets at most $65{,}536/(3\times256)=85.33$ registers before rounding. Allocation in steps of eight lowers the practical threshold to 80. [Chapter 1’s load-overlap example](#ch01:p03) shows how two blocks can keep many loads in flight.
:::
::::

:::: practicelabel
Worked example 3 · How many outstanding loads?

Assume a 600-cycle DRAM latency at 2.032 GHz. How many bytes must be in flight to sustain 8 TB/s? Divide the work evenly across 148 SMs. Each warp issues one load of 16 bytes per lane.

::: solution
The wait lasts $600/2.032\approx295.28$ ns. By [Little's law](#ch01:latency-hiding), the GPU needs $8\times10^{12}\times600/(2.032\times10^9)\approx2{,}362{,}205$ bytes outstanding. That is 15,961 bytes per SM.

A warp requests $32\times16=512$ bytes. Divide 15,961 by 512 and round **up** to get 32 outstanding warp loads per SM. At one load per warp that takes 50% occupancy. With two independent loads per warp, 16 warps could supply the same traffic at 25% occupancy.

If the kernel sustains 6,400 GB/s, the corresponding figures are 1,889,764 bytes across the GPU and 25 warp loads per SM.
:::
::::

::: callout
Coding lab · `roofline_table(kernels, peak_tflops, bw_tbs)`

Start with a single row for SAXPY. Keep the work and byte counts per element so you can check both against the first example.

``` {.python}
from exercises.solutions.ex01_roofline_occupancy import roofline_table

row, = roofline_table([("SAXPY", 2, 12)], 75, 8)
print(row[2], round(row[3], 3))
```

You should see `memory-bound 1.333`. Change 8 to 6.4. Which entries in the row should stay the same? Use the functions from Problems 1–3 to build the full table in Problem 8. For an extension, add shared-memory allocation rounding to `occupancy()` and find a case where it changes the answer.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part1.py -k ex01
```

::: mininote
Worked example · [Overlapping loads at 25% occupancy](#ch01:p03){.withpage}

Use the [hardware table](#app:cheatsheet) for peak rates. For a second model, assume 6,400 GB/s and 1,800 TFLOP/s. Keep rates in decimal units. One TB/s is $10^{12}$ B/s.

Give four significant digits in the requested units. Use the `answer =` examples to check the format.
:::

### Problem 1 · Arithmetic intensity (★) {#problem-1-hand-calculation-of-arithmetic-intensity .unnumbered}

Compare FP32 vector addition, `c[i] = a[i] + b[i]`, with SAXPY, `y[i] = a*x[i] + y[i]`. For each output count the operations and the bytes read and written. Count the multiply-add as two FLOP and assume the scalar stays in a register. Divide to get FLOP/B.

Answer format: `answer = (vec_add_ai, saxpy_ai)`. Use fractions or decimals with four significant digits.
Implementation: `arithmetic_intensity(flops, nbytes)`.

### Problem 2 · The ridge point (★) {#problem-2-hand-calculation-of-the-ridge-point .unnumbered}

Find the ridge point at 8 TB/s for FP32 (75 TFLOP/s) and dense BF16 (2,250 TFLOP/s). Classify a kernel with an intensity of 8 FLOP/B under each roofline.

For a kernel at 270 FLOP/B, compare the two BF16 rooflines. At 80% of both peaks, why does the attainable performance change while the ridge stays fixed? Now reduce just the bandwidth and check a kernel at 300 FLOP/B.

Answer format: `answer = (ridge_fp32, ridge_bf16, bound_fp32, bound_bf16)`.
Implementation: `ridge_point` and `classify`.

### Problem 3 · Attainable performance (★★) {#problem-3-hand-calculation-of-attainable-performance .unnumbered}

Use $P=\min(P_{\mathrm{peak}},\mathrm{AI}\times\mathrm{BW})$ for the vector addition in Problem 1. Give the result in TFLOP/s and as a percentage of the FP32 peak.

Answer format: `answer = (tflop_per_s, percent_of_fp32_peak)`.
Implementation: `attainable_tflops`.

### Problem 4 · GEMM and GEMV (★★) {#problem-4-gemm-and-gemv .unnumbered}

\(a\) Find the ideal AI, in FLOP/B, of a GEMM (general matrix-matrix multiply) with $M = N = K = 4096$ in FP16 (2 B per element).

\(b\) Repeat for an FP16 matrix-vector product with $M=1$ and $N=K=8192$, as in one projection during decode. Count both inputs and the output. Find the minimum transfer time in µs at 8 TB/s.

\(c\) For both cases, find which region of the roofline each kernel falls in.
Use the BF16 ridge point ($2{,}250\ \text{TFLOP/s} \div 8\ \text{TB/s} = 281.25\ \text{FLOP/B}$) as the boundary.

Hint: $\text{FLOP} = 2MNK$ and $\text{bytes} = (MK + KN + MN) \cdot b$, where $b$ is the bytes per element.

Answer format: `answer = (ai_gemm, ai_gemv, time_us)`.
Implementation: `gemm_ai` and `memory_time_us`.

### Problem 5 · Occupancy (★★★) {#problem-5-hand-calculation-of-occupancy .unnumbered}

Occupancy is the fraction of warp slots on an SM occupied by resident warps. For each kernel, find the resident blocks and warps per SM, the occupancy in percent and the limiting resource.

| Kernel | Threads per block | Registers per thread | SMEM per block |
|:-------|------------------:|---------------------:|---------------:|
| A      | 256               | 128                  | 48 KiB         |
| B      | 128               | 64                   | 0 B            |

Divide each resource by the cost per block and round down. An unused resource places no limit. Apply the 32-block limit as well.

The hardware reserves another 1 KiB per block and rounds each block’s SMEM allocation up to a multiple of 128 B. It also rounds each warp’s register allocation up to a multiple of 256 registers. Neither adjustment changes the result for A or B.

Now consider shared memory alone. At 57 KiB per block, four blocks fit if you ignore the reservation. Do they still fit once you include it?

::: solution
Each block needs $58{,}368+1{,}024=59{,}392$ B. Four exceed the SM budget by 4,096 B. Shared memory permits three blocks, though kernel A would still be limited to two by registers.
:::

Answer format: `answer = {"blocks":…, "warps":…, "occupancy":…, "limiter":…}`.
Implementation: `occupancy` (simple formula).
See the [occupancy calculation](#ch01:occupancy) and the [register-count exercise](#ch01:p02) for the rounding rules.

### Problem 6 · Latency hiding and Little’s law (★★★) {#problem-6-latency-hiding-and-littles-law .unnumbered}

Use [Little's law](#ch01:latency-hiding) with 600 cycles at 2.032 GHz and a bandwidth of 8 TB/s. Find the total outstanding bytes and divide by 148 SMs. Each warp can keep one 16-byte load per lane outstanding. How many warps does each SM need, and what fraction of its 64 slots do they occupy?

Use $1~\mathrm{TB/s}\times1~\mathrm{ns}=1{,}000$ B. Return `answer = (total_bytes, warps_per_sm, percent_of_64)`.
Implementation: `cycles_to_ns`, `bytes_in_flight`, and `warps_to_saturate`.

### Problem 7 · Find the bug in an occupancy calculator (★★★) {#problem-7-find-the-bug-in-an-occupancy-calculator .unnumbered}

For kernel A in Problem 5 this calculator returns 50%. Which resource does it omit?

``` python
from math import ceil
from exercises.solutions.ex01_roofline_occupancy import B300_SM

def buggy_occupancy(threads, regs_per_thread, smem, L):
    warps_per_block = ceil(threads / 32)
    blocks = min(L["max_threads"] // threads,
                 L["smem"] // smem if smem else L["max_blocks"],
                 L["max_blocks"])
    return blocks * warps_per_block / L["max_warps"]

print(buggy_occupancy(256, 128, 48 * 1024, B300_SM))
```

Give the corrected occupancy and explain the change in one sentence. The solution module includes `buggy_occupancy` for comparison.

### Problem 8 · Build a roofline table (★★★) {#problem-8-coding-a-roofline-table .unnumbered}

Implement the function `roofline_table(kernels, peak_tflops, bw_tbs)`.
The input is `kernels = [(name, flops, bytes), …]`.
The function returns `[(name, ai, "memory-bound" or "compute-bound", attainable_tflops), …]` in the same order as the input.

Try `[("vec_add", 1, 12), ("gemm4096_fp16", 2*4096**3, 3*4096**2*2)]` with `peak_tflops=2250` and `bw_tbs=8`. This call uses the same compute ceiling for both rows. To model FP32 addition separately, use `peak_tflops=75` for that row.

Combine the functions from Problems 1–3. Compare your result with `roofline_table` in [`exercises/solutions/ex01_roofline_occupancy.py`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex01_roofline_occupancy.py).

### Practice problems {#practice-problems .unnumbered}

The vector add uses an illustrative timing. For the last problem use the A100 limits stated in the question.

1.  [Judge a vector add by its bandwidth](#ch01:p01){.withpage} ★
2.  [Find the register count at which occupancy drops](#ch01:p02){.withpage} ★★
3.  [Size the overlap for a copy at 25% occupancy](#ch01:p03){.withpage} ★★
4.  [Check the arithmetic intensity of RMSNorm](#ch01:p04){.withpage} ★★★
5.  [Count the extra bytes in eager RMSNorm](#ch01:p05){.withpage} ★★★
6.  [Find the decode batch size at the ridge point](#ch01:p06){.withpage} ★★★★
7.  [Retune a B300 copy for an A100](#ch01:p07){.withpage} ★★★★

## ex02 · CuTe layout algebra {#ex05-cute-layout-algebra}

::: mininote
[Chapter 2](#ch05) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch02) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex02_cute_layout.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex02_cute_layout.py)
:::

:::: practicelabel
Worked example 1 · A colex index

Decode index 11 in the shapes `(4,3)` and `((2,2),3)`. In colex order the leftmost mode changes fastest.

::: solution
Divide by the first extent. In $11=4\times2+3$, the remainder 3 selects the position inside a group of four and the quotient 2 selects the group. The coordinate is **(3, 2)**.

In the nested shape, the group still contains four elements. Decode its local index 3 using $3=2\times1+1$. The result is **((1, 1), 2)**. Recombining the modes gives $1+2\times1+4\times2=11$.

Index 11 happens to be the last element in either traversal order. Use index 5 to expose an order bug. For shape `(4,3)`, the colex coordinate is `(1,1)` and a rightmost-first traversal gives `(1,2)`.
:::
::::

:::: practicelabel
Worked example 2 · Offsets and storage span

List the offsets in elements for `((2,2),3):((1,6),2)`. What is its `cosize`?

::: solution
Decode index $i$ as `((i % 2, (i // 2) % 2), i // 4)`. For coordinate $((a,b),c)$ the offset is $a+6b+2c$.

| Index | 0 | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 | 10 | 11 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Offset | 0 | 1 | 6 | 7 | 2 | 3 | **8** | 9 | 4 | 5 | 10 | 11 |

Index 6 gives `((0,1),1)` and offset $6+2=8$. In a BF16 buffer starting at byte 256, read bytes $256+2\times8=272$ and 273. Multiplying the original index 6 by two would fetch bytes 268 and 269. The [lower grid in Chapter 2](#worked-example-a-nested-layout-with-holes) shows why each offset from 0 to 11 occurs once. Both size and cosize are 12.

For `(4,2):(2,8)`, only the even offsets from 0 to 14 occur. The eight elements span 15 positions. A buffer of eight elements would be too short.
:::
::::

:::: practicelabel
Worked example 3 · Coalescing, complement and composition

A layout takes a coordinate and returns a number. Here the number is an **element offset**. In `6:4`, six coordinates $0,\ldots,5$ produce the offsets $0,4,\ldots,20$. Read the three questions as three different jobs.

1. Can we write `(2,(1,6)):(1,(6,2))` more simply without changing the offset sequence?
2. Which starting positions let copies of `6:4` fill 24 consecutive slots?
3. What happens if `B = (4,3):(3,1)` supplies the indices to `A = (6,2):(8,2)`? Compute $A(B(i))$. Try $i=1$ and $i=2$ first.

::: solution
**1. Coalesce the walk.** Flatten to `(2,1,6):(1,6,2)`. The middle coordinate has only one choice, 0, so it always contributes $0 × 6$. The other coordinates give $r+2c$. Run $r$ from 0 to 1 before advancing $c$.

```text
c           0     1     2     3     4     5
offsets    0 1   2 3   4 5   6 7   8 9  10 11
```

The next pair starts exactly where two unit steps take us. That is the test $2 × 1=2$. One walk of twelve unit steps describes the same sequence, so the result is **`12:1`**.

**2. Fill the gaps.** A thread takes every fourth slot. Give the next thread the same walk starting one slot later. Read across to see one thread’s work. Read down to see all the slots between consecutive visits of thread 0.

| Start | Visit 0 | 1 | 2 | 3 | 4 | 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 4 | 8 | 12 | 16 | 20 |
| 1 | 1 | 5 | 9 | 13 | 17 | 21 |
| 2 | 2 | 6 | 10 | 14 | 18 | 22 |
| 3 | 3 | 7 | 11 | 15 | 19 | 23 |

The left column is the answer. Four starts one apart give **`complement(6:4, 24) = 4:1`**. The body of the table is the outer sum of starts and offsets. It visits 0 through 23 exactly once. Test [another tiling](#ch05:complement) by drawing only the first two columns.

**3. Feed one result into another.** Write $i=u+4v$. The first coordinate of B varies fastest, so B returns $j=3u+v$. Split that number using **A’s** first dimension, 6. A returns $8(j\bmod 6)+2\lfloor j/6\rfloor$.

| $i$ | $(u,v)$ in B | $j$ | Coordinate in A | $A(j)$ |
|---:|:---|---:|:---|---:|
| 0 | (0, 0) | 0 | (0, 0) | 0 |
| 1 | (1, 0) | 3 | (3, 0) | 24 |
| 2 | (2, 0) | 6 | (0, 1) | 2 |
| 3 | (3, 0) | 9 | (3, 1) | 26 |
| 4 | (0, 1) | 1 | (1, 0) | 8 |

The jump from 24 to 2 is the clue. Index 6 starts A’s second column. Read the first four results as two pairs, `(0, 24)` and `(2, 26)`. Moving within a pair adds 24. Moving to the next pair adds 2. Advancing $v$ adds 8 to all four results. That gives **`((2,2),3):((24,2),8)`**.

Check the claim for **every** index with plain Python. A common mistake is to feed the original index straight to A. At 11 both routes give 42. At 1 the mistake gives 8 instead of 24.

```python
def A(j):
    return 8 * (j % 6) + 2 * (j // 6)

def B(i):
    return 3 * (i % 4) + i // 4

for i in range(12):
    v, u = divmod(i, 4)
    pair, pos = divmod(u, 2)
    assert A(B(i)) == 24 * pos + 2 * pair + 8 * v
```
:::
::::

::: callout
Coding lab · `composition(A, B)`, `complement(L, M)`, `logical_divide(L, T)`

Implement the three operations in Python. Use the twelve outputs above to test composition. For the complement, sort the outer sum and compare it with `list(range(24))`.

``` {.python}
from exercises.solutions.ex02_cute_layout import composition, layout_eval

A, B = ((6, 2), (8, 2)), ((4, 3), (3, 1))
C = composition(A, B)
for i in range(12):
    j = layout_eval(*B, i)
    assert layout_eval(*C, i) == layout_eval(*A, j), (i, j)
```

If the check fails, the pair in the error gives the original index and the intermediate index. For the exact tilings below, check that the original layout paired with its complement covers each position once.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part1.py -k ex02
```

::: mininote
**Extra practice set:** problem file [`exercises/problems/ex02_extra_practice.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex02_extra_practice.md), worked solutions [`exercises/solutions/ex02_extra_solutions.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex02_extra_solutions.md), and tests `python3 -m pytest -q exercises/test_practice_ch02_extra.py`.
:::

::: mininote
Worked example · [Four layout operations on a 4×2 tile](#ch05:p03){.withpage}

The exercises use only the Python standard library. The operations follow `include/cute/layout.hpp`. Write layouts as `Shape:Stride` and verify the mapping at every scalar index. Two layouts can have different shapes and still give the same sequence of offsets.
:::

### Problem 1 · From a colex index to coordinates (★) {#problem-1-hand-calculation-of-colex-index-to-coordinates .unnumbered}

Decode index 11 for `(4,3)` and `((2,2),3)`. Return the two coordinates as a pair. Repeat for index 5, which distinguishes the two traversal orders.
Implementation: `idx2crd(idx, shape)`.

### Problem 2 · Evaluating a layout (★★) {#problem-2-hand-calculation-of-layout-evaluation .unnumbered}

For `(4,2):(2,8)`, `(2,3):(3,1)` and `((2,2),3):((1,6),2)`, list the offsets in scalar index order. Return `(size, cosize)` with each list. All strides here are nonnegative, so the last index gives the maximum offset.
Implementation: `layout_table`, `layout_eval`, and `cosize`.

### Problem 3 · Coalescing modes (★★) {#problem-3-hand-calculation-of-coalesce .unnumbered}

Coalesce `(2,(1,6)):(1,(6,2))`, `(4,2):(1,4)`, `(4,2):(2,8)` and `(4,2):(1,8)`. Return four layout strings. Drop unit extents first. For each remaining pair of adjacent modes, compare the second stride with the first extent times the first stride.
Implementation: `coalesce(layout)`.

### Problem 4 · Implement composition (★★★★) {#problem-4-coding-composition .unnumbered}

Implement `composition(A, B)`. Test the nested result in Worked example 3, then try `A = (4,2):(1,4)` and `B = 4:2`. The second case selects offsets 0, 2, 4 and 6.

Compose each mode of B separately. For a scalar mode `s:d`, walk the modes of A from the left. Use ceiling division to update the remaining stride and size. In the exercise implementation check both conditions at each split.

- `rest_stride % curr_shape == 0` or `rest_stride < curr_shape`
- `rest_shape % new_shape == 0`

These local checks can miss a carry across a mode boundary. Verify `all(C(i) == A(B(i)) for i in range(size(B)))` for the candidate layout C. See the [counterexample](#ch05:p12). Return the layout string and the result of the comparison. The solution module provides `composition` and `same_function`.

### Problem 5 · Derive and implement complement (★★★★) {#problem-5-hand-calculation-and-coding-of-complement .unnumbered}

A complement gives the starting offsets for translated copies of L. For these examples the copies should tile $[0,M)$ exactly.

\(a\) Find `complement(4:1, 24)`. (b) Find `complement(6:4, 24)`. (c) Find `complement(6:4, 48)`. (d) Find `complement((2,2):(1,4), 16)`.

Sort the modes by increasing stride. At each gap, divide the next stride by the span already covered. Append the final factor $\lceil M/\mathrm{span}\rceil$ if it exceeds one. Return the four layout strings and check that each combined mapping is a bijection.
Implementation: `complement` and `is_bijection_onto`.

### Problem 6 · Implement logical_divide and logical_product (★★★★) {#problem-6-coding-logical_divide-and-logical_product .unnumbered}

`logical_divide` splits a layout into a tile (the first mode) and the repetitions of the tile (the second mode). `logical_product` repeats a base tile in the shape of another layout.

\(a\) Find `logical_divide((4,2,3):(2,1,8), 4:2)`. (b) Find `logical_product(2:1, 3:1)`. (c) Find `logical_product((2,2):(1,2), 3:1)`.
For each, explain in one sentence what the first mode and the second mode mean.

To check (b), start with the six storage positions you want to fill. Copies of `[0,1]` must start at 0, 2 and 4. Element $i$ of copy $j$ lands at $i+2j$. Try $i=1$, $j=2$ and verify that the offset is 5. In (c) a single copy fills four positions. What happens to the distance between starts?

Hint: $\text{logical\_divide}(L,T) = L \circ (T, \text{complement}(T, \text{size}(L)))$, and $\text{logical\_product}(B,T) = (B, \text{complement}(B, \text{size}(B) \cdot \text{cosize}(T)) \circ T)$.

Return one layout string per case.
Implementation: `logical_divide` and `logical_product`.

### Problem 7 · Find the bug in an index that uses row-major order (★★★) {#problem-7-find-the-bug-in-an-index-that-uses-row-major-order .unnumbered}

The following function returns `(1,2)` for index 5 in shape `(4,3)`. Which line changes the order?

``` python
def idx2crd(idx, shape):
    out = []
    for s in reversed(shape):           # ← ?
        out.append(idx % s)
        idx //= s
    return tuple(reversed(out))

print(idx2crd(5, (4, 3)))
```

Give the correct coordinate and one more index where `buggy_idx2crd_rowmajor` and `idx2crd` disagree.

### Practice problems {#practice-problems-1 .unnumbered}

1.  [Account for an 8,688 B padded tile](#ch05:p04){.withpage} ★★
2.  [Find the overlapping stores in a broadcast layout](#ch05:p05){.withpage} ★★★
3.  [Choose a vector width for K = 4100](#ch05:p07){.withpage} ★★★
4.  [Check a thread–value layout for gaps and overlap](#ch05:p09){.withpage} ★★★★
5.  [Count wasted work on the edges of a 1000 × 500 matrix](#ch05:p10){.withpage} ★★★★
6.  [Explain 40% sector efficiency in an SM80 epilogue](#ch05:p11){.withpage} ★★★★
7.  [Find tile sizes for which a composition silently fails](#ch05:p12){.withpage} ★★★★★

### Chapter 2 extra practice problems {#chapter-2-extra-practice-problems .unnumbered}
You allocate eight slots for eight values. The last write goes to slot 13. Reconstruct the addresses before you change the allocation. These six exercises use `Shape:Stride`. Rank counts top-level modes. For example, `2:4` has rank 1 and `(2,3):(1,2)` has rank 2.

::::: {.practice stars="1" number="1"}
Holes in a 2 × 4 layout

Let $L$ be `(2,4):(1,4)`. The two rows within a column are adjacent and successive columns begin four elements apart.

\(a\) Find `size` and `cosize` of $L$.

\(b\) Find the offset of the coordinate `(1,2)`.

\(c\) Turn the index $i = 5$ into a coordinate in colex order, then find its offset.

\(d\) List the holes (offsets in the memory range that no coordinate uses).

:::: solution
The offset of $(m,n)$ is $m+4n$. Write the two offsets in each column side by side.

::: tablewrap
| n (column) | offset of $(0,n)$ | offset of $(1,n)$ |
|:---|---:|---:|
| 0 | 0 | 1 |
| 1 | 4 | 5 |
| 2 | 8 | 9 |
| 3 | 12 | 13 |
:::

**(a)** Eight coordinates reach as far as offset 13. Thus `size = 8` and `cosize = 14`.

**(b–c)** Coordinate `(1,2)` gives $1+4\times2=9$. Index 5 decodes to the same coordinate because $5=1+2\times2$.

**(d)** The holes are 2, 3, 6, 7, 10 and 11. There are three gaps between four columns. Trailing padding beyond offset 13 does not contribute to `cosize`.
::::
:::::

:::: {.practice stars="1" number="2"}
Merging the two modes

Change the column stride from 4 to 2. Use $L=$ `(2,4):(1,2)` for this problem.

\(a\) Coalesce $L$. Is the new layout the same function as $L$?

\(b\) Find `size` and `cosize` of $L$.

\(c\) Find the coordinate and the offset of the index $i = 6$.

::: solution
**(a)** Since $2\times1=2$, the modes merge into **`8:1`**. For every coordinate $(m,n)$, the scalar index and offset both equal $m+2n$. This proves the two layouts give the same function.

**(b)** All offsets from 0 through 7 occur once, so both size and cosize are 8.

**(c)** Index 6 gives coordinate `(0,3)` and offset 6. With the padded layout in the preceding problem the same coordinate had offset 12.
:::
::::

:::: {.practice stars="2" number="3"}
Four operations on a 4 × 2 tile

The packed tile `A = (4,2):(1,4)` has four consecutive elements in each column.

\(a\) Coalesce $A$.

\(b\) Compose $A$ with $B =$ `2:4`, and check the first two values of $A(B(i))$.

\(c\) Find the complement of the tile $T =$ `4:1` inside a target size of 8 elements.

\(d\) Divide the vector $V =$ `8:1` by the tile `4:1`, and compare the result with $A$.

::: solution
**(a)** The second stride equals $4\times1$, so coalescing gives `8:1`.

**(b)** B selects indices 0 and 4. A sends them to coordinates `(0,0)` and `(0,1)`, with offsets 0 and 4. The composition is `2:4`.

**(c)** Copies of `4:1` start at 0 and 4 to cover $[0,8)$. The complement is also `2:4`.

**(d)** Pairing positions within each copy with the two starting offsets gives `(4,2):(1,4)`, the original A.
:::
::::

:::: {.practice stars="3" number="6"}
Why a column copy became four stores

Each thread owns a column of a $4\times8$ FP16 tile. The routine should store the four values together in eight bytes. Its scalar index is $i=m+4n$, the shared layout is `(4,8):(8,1)` and the profiler reports one value per store. Assume the base is eight-byte aligned.

\(a\) In the current shared-memory layout, what offsets do indices $i=0$ through $7$ reach?

\(b\) Find `size` and `cosize`, and say whether coalesce changes the layout.

\(c\) Find the vector width, which is the number of FP16 values that one thread can load or store as one contiguous piece.

\(d\) Choose a layout that allows one eight-byte store per column. Recalculate the offsets, size, cosize, coalesced layout and vector width.

::: solution
**(a)** The offset is $8m+n$. The first column occupies 0, 8, 16 and 24. The second occupies 1, 9, 17 and 25.

**(b)** Size and cosize are both 32. The modes cannot merge because $4\times8\ne1$.

**(c)** A thread's values are 16 bytes apart. Its contiguous width is **one FP16 value**.

**(d)** Choose `(4,8):(1,4)`. The first two columns now occupy offsets 0–3 and 4–7. Size and cosize stay at 32, and the layout coalesces to `32:1`. Every column starts on an eight-byte boundary, so one store can carry **four FP16 values**. The change is entirely in which elements are adjacent.
:::
::::

::::: {.practice stars="3" number="8"}
Which lane owns `C[5][3]`?

A warp has 32 lanes (threads) that hold a 16-row by 8-column FP32 accumulator tile (partial sums of a matrix product).
Each lane holds 4 values indexed by $v = v_0 + 2 \cdot v_1$ for $v_0, v_1$ in {0, 1}.

The tile is column-major, so cell $(m,n)$ has offset $c=m+16n$. To find the cell for lane $\ell$ and value $v$, form the scalar index $\ell+32v$. Evaluating the thread-value (TV) layout `((4,8),(2,2)):((32,1),(16,8))` at this index gives $c$.

\(a\) Find the four cells that lane 0 holds, and write each one as $(m,n)$.

\(b\) Find the lane and the value index that hold $C[m=5][n=3]$.

\(c\) Show that the layout uses each of the 128 cells exactly once.

\(d\) Find the cells that lane 21 holds.

::::: solution
**(a)** Let $\ell$ denote the lane. The offset contributed by its thread mode is $32(\ell\bmod4)+\lfloor\ell/4\rfloor$. This vanishes for lane 0, leaving only $16v_0+8v_1$.

::: tablewrap
| value index $v$ | $v_0, v_1$ | cell offset | $(m, n)$ |
|:---:|:---:|:---:|:---:|
| 0 | 0, 0 | 0 | (0, 0) |
| 1 | 1, 0 | 16 | (0, 1) |
| 2 | 0, 1 | 8 | (8, 0) |
| 3 | 1, 1 | 24 | (8, 1) |
:::

**(b)** Write the offset as $m+16n$. The part smaller than 16 gives $m=\lfloor\ell/4\rfloor+8v_1$. The multiples of 16 give $n=2(\ell\bmod4)+v_0$.

Row 5 requires $v_1=0$ and $\lfloor\ell/4\rfloor=5$. Column 3 requires $v_0=1$ and $\ell\bmod4=1$. Thus **lane 21, value 1** owns the cell. Its offset is $32+5+16=53$.

**(c)** Invert the formulas for any cell. The row gives $v_1=\lfloor m/8\rfloor$ and the column gives $v_0=n\bmod2$. Then $\ell=4(m\bmod8)+\lfloor n/2\rfloor$. This assigns exactly one of the 128 lane–value pairs to each cell.

**(d)** Add 0, 16, 8 and 24 to lane 21's starting offset of 37.

::: tablewrap
| value index $v$ | cell offset | $(m, n)$ |
|:---:|:---:|:---:|
| 0 | 37 | (5, 2) |
| 1 | 53 | (5, 3) |
| 2 | 45 | (13, 2) |
| 3 | 61 | (13, 3) |
:::

The second row of the table checks the result in part (b). To test the same map on the [GEMM probe](#gemm-mma), take the fragment starting at row 16 and column 0. Global `C[17,2]` becomes local `(1,2)`, so the lane is $4\times1+1=5$ and both value bits are zero. Changing the tile origin matters.
:::::
:::::

::::: {.practice stars="5" number="13"}
Choosing the leading dimension in shared memory

A warp copies a 64-row by 32-column FP16 tile (2 B per element) into shared memory.
The tile is column-major with layout `(64,32):(1,ld)`, where `ld` is the leading dimension (second-mode stride in elements).

In one wavefront, lanes $k=0,\ldots,7$ each read a 16-byte chunk from rows 0–7 of column $k$. Take the base as bank group zero. A chunk starts in group `(byte_offset // 16) % 8`.

Choose `ld` from 64, 72 or 80 elements to minimize bank conflicts on a B300 (SM103). Each SM provides 228 KiB (233,472 B) of shared memory.

\(a\) For each `ld`, find the bank group of each thread $k$ and the largest number of threads that share one group (the conflict degree).

\(b\) For each `ld`, find the cosize in elements, the size of one tile in bytes (B/tile), and the number of holes.

\(c\) Choose `ld`.
For a 4-stage pipeline, compute the total bytes required and its percentage of the 228 KiB/SM capacity.

:::: solution
**(a)** Column $k$ starts at byte offset $2\times\text{ld}\times k$. Each 16-byte chunk covers four banks. Divide its byte offset by 16 and take the remainder modulo 8. The group is $(\text{ld}\times k/8)\bmod8$.

::: tablewrap
| ld (elements) | Byte address of thread $k$ (B) | Bank group for $k = 0$ to 7 | Conflict degree (threads/group) |
|---:|:---|:---|---:|
| 64 | $128 k$ B | 0, 0, 0, 0, 0, 0, 0, 0 | **8** |
| 72 | $144 k$ B | 0, 1, 2, 3, 4, 5, 6, 7 | **1** (no conflict) |
| 80 | $160 k$ B | 0, 2, 4, 6, 0, 2, 4, 6 | **2** |
:::

A pitch of 64, 72 or 80 elements advances by 8, 9 or 10 groups respectively. Modulo eight, these steps become 0, 1 and 2.

**(b)** The last column starts at offset $31\times\text{ld}$ and contains 64 elements. Count only the 31 gaps between columns.

| `ld` | Cosize | Bytes | Holes | Overhead relative to 4,096 B |
|--:|--:|--:|--:|--:|
| 64 | 2,048 | 4,096 | 0 | 0% |
| 72 | 2,296 | 4,592 | 248 | 12.11% |
| 80 | 2,544 | 5,088 | 496 | 24.22% |

**(c)** Choose **72**. It is the only conflict-free choice for this wavefront. Four tightly packed stages use $4\times4{,}592=18{,}368$ B, or **7.87%** of 233,472 B. All three pitches preserve 16-byte alignment. Include any stricter stage alignment and barrier storage separately.
::::
:::::

### Chapter 2 extra practice solutions {#chapter-2-extra-practice-solutions .unnumbered}

Each solution follows its problem above. Check the six results with `python3 -m pytest -q exercises/test_practice_ch02_extra.py`.

## ex03 · Coalescing, vector copies and warp collectives {#ex02-coalescing-shuffle-reduction-scan}

::: mininote
[Chapter 3](#ch02) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch03) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex03_coalescing_reduction.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex03_coalescing_reduction.py)
:::

::::: practicelabel
Worked example 1 · Sectors and cache lines

From a 128-byte-aligned base, lane $t$ reads the FP32 value `a[t*stride]`. Count sectors and cache lines for strides 1, 2 and 32. Repeat stride 1 with a 16-byte offset.

:::: solution
Divide each byte address by 32 for the sector number or 128 for the line number. Round down and count distinct results. These counts describe the warp's requests. Cache hits can reduce the bytes fetched from DRAM.

::: {.tablewrap widths="19,19,19,19,19"}
| **Access** | **Bytes addressed** | **Sectors** | **Lines** | **Useful fraction** |
|:---|:---|:---|:---|:---|
| stride 1 | 0 to 127 | 4 | 1 | 100 % |
| stride 2 | 0–3, 8–11, …, 248–251 | 8 | 2 | 50% |
| stride 32 | 0, 128, 256, … 3968 (4 B for each lane) | 32 | 32 | 12.5 % |
| stride 1, start +16 B | 16 to 143 | 5 (sectors 0 to 4) | 2 | 80 % |
:::

At stride 2, four lanes use half of each sector. At stride 32, every lane reaches a different line. With the shifted base the warp still reads contiguous values, but its last 16 bytes cross into a fifth sector. A slice starting at `a[4]` can do this even when the allocation itself is aligned.
::::
:::::

::::: practicelabel
Worked example 2 · Following a shuffle reduction

A warp should sum 32 ones. The store from lane 31 gives 32. Is that enough to trust it? Each lane starts with 1 and adds the value returned by `cute.arch.shuffle_sync_down` at distances 16, 8, 4, 2 and 1. Trace lane 0. What changes if lane $t$ starts with $t+1$?

:::: solution
At distance 16, lane 0 adds lane 16. At distance 8, it adds lane 8's **updated** value, which already includes lane 24. Each step doubles the number of inputs represented in lane 0. With a full mask and width 32, a source past lane 31 returns the caller's own value.

::: {.tablewrap widths="10,10,10,10,10,10,10,10,10,10"}
| **Step** | **Offset** | **All ones: lane 0** | **lane 8** | **lane 16** | **lane 31** | **Inputs 1 to 32: lane 0** | **lane 8** | **lane 16** | **lane 31** |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Start | – | 1 | 1 | 1 | 1 | 1 | 9 | 17 | 32 |
| 1 | 16 | 2 | 2 | 2 | 2 | 18 | 34 | 34 | 64 |
| 2 | 8 | 4 | 4 | 4 | 4 | 52 | 68 | 84 | 128 |
| 3 | 4 | 8 | 8 | 8 | 8 | 120 | 152 | 184 | 256 |
| 4 | 2 | 16 | 16 | 16 | 16 | 256 | 320 | 384 | 512 |
| 5 | 1 | 32 | 32 | 32 | 32 | 528 | 656 | 784 | 1,024 |
:::

Testing only with ones would let you return the wrong lane and still pass. Every lane finishes with 32, even lane 31, which has simply doubled its own value five times. With inputs 1 through 32, lane 31 reaches 1,024. Only lane 0 gives the full sum $32\times33/2=528$.
::::
:::::

:::: practicelabel
Worked example 3 · Reading one field

Lane $t$ reads `p[t].x` from an array of 12-byte structures `struct P { float x, y, z; };`. Compare the sectors and useful bytes with a separate array of `x` values. Assume sector-aligned bases.

::: solution
In the array of structures, lane $t$ starts at byte $12t$. Lane 31 reads bytes 372–375. The warp touches sectors 0–11, so the useful fraction is $128/(12\times32)=$ **33.3%**.

In the separate array the same 128 useful bytes fill four sectors, giving **100%**. If later instructions read `y` and `z`, they may hit sectors already in cache. The threefold ratio applies to the requests for `x`.
:::
::::

::: callout
Coding lab · `shfl_down_trace(vals), block_reduce(vals), warp_inclusive_scan(vals)`

Trace all 32 lanes after each shuffle. Keep the input to each step intact until every lane has read its partner. This matters when you switch to an inclusive Hillis–Steele scan. If you update lanes in increasing order in place, lane 2 can read a value that lane 1 just updated in the same step. With inputs `[1,2,3]` in the first three lanes, the first step should give `[1,3,5]`. An in-place loop can give `[1,3,6]`, counting lane 0 a step too early.

For a 256-thread reduction, save the eight warp sums in shared memory, synchronize the CTA and let warp 0 finish. Check `block_reduce(range(256)) == 32640`.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part1.py -k ex03
```

::: mininote
Worked example · [Reading one channel of an NHWC tensor](#ch02:p01){.withpage}

For each warp instruction, count 32-byte sectors and 128-byte cache lines touched by 32 lanes reading four bytes each. Use integers for counts and three decimal places for ratios. See [Chapter 5](#ch11) for the profiler counters.
:::

### Problem 1 · Counting sectors (★) {#problem-1-hand-calculation-of-sectors .unnumbered}

Lane `t` reads `a[base + t*stride]` from an FP32 array. The address of `a[base]` is 128-byte aligned. Find the sector and line counts for (a) stride 1, (b) stride 2 and (c) stride 32. In (d), add four elements to `base` and repeat stride 1.

Answer format: `answer = [(sectors, lines), …]` for cases a to d, in order.
Implementation: `sectors_touched`, `lines_touched`, and `warp_addresses`.

### Problem 2 · Transfer efficiency (★) {#problem-2-hand-calculation-of-efficiency .unnumbered}

For cases (a)–(c), divide the warp's 128 useful bytes by the requested sector bytes. Report ratios between 0 and 1.

Answer format: `answer = (eff_a, eff_b, eff_c)`.
Implementation: `efficiency`.

### Problem 3 · Reading a single field in an AoS (★★) {#problem-3-hand-calculation-of-the-aos-trap .unnumbered}

For `struct P { float x, y, z; };`, how many sectors does a warp touch when each lane reads `p[t].x`? Find the useful percentage. Repeat for `float x[N]`. Assume each array starts at a sector boundary.

For each layout, report `answer = (sectors, eff)`.
Implementation: `aos_field_addresses` plus the functions from Problems 1 and 2.

### Problem 4 · Transpose stores (★★) {#problem-4-hand-calculation-of-a-transpose-write .unnumbered}

A warp transposes part of an FP32 matrix with $N=1024$. Lane $x$ reads `in[y*N + x]` and writes `out[x*N + y]`. Count the sectors touched by one warp’s stores. Then stage a $32\times32$ tile in shared memory and let each warp write one aligned, contiguous output row. Repeat the count for one warp.

Answer format: `answer = (naive_sectors, tiled_sectors)`.
Implementation: `transpose_sector_counts(n_cols)`.

### Problem 5 · Trace a shuffle reduction (★★★) {#problem-5-coding-a-shuffle-reduction-trace .unnumbered}

Implement `shfl_down_trace(vals)` for a full warp. At offsets 16, 8, 4, 2 and 1, read from a snapshot of the previous state. A lane whose source would be out of range adds its own value. Return all six states, including the initial one.

For `shfl_xor_reduce(vals)`, use `lane ^ offset` as the partner. Test with the integers 1 through 32. Which lanes now hold 528?

Answer format: A state list and a list of length 32.
Implementation: `shfl_down_trace`, `warp_reduce_sum`, and `shfl_xor_reduce`.

### Problem 6 · Find the bug and code a block reduction (★★★) {#problem-6-find-the-bug-and-code-a-block-reduction .unnumbered}

A warp reduces the integers 1 through 32 with `shuffle_sync_down`. Lane 31 writes its result to memory. The expected sum is 528. Trace the reduction in Python.

``` python
from exercises.solutions.ex03_coalescing_reduction import shfl_down_trace

states = shfl_down_trace(list(range(1, 33)))
for row in states:
    print(row[0], row[31])
```

\(a\) Explain why the two columns diverge. Which lane should write the result? Compare `buggy_warp_result` with `warp_reduce_sum` and find the corresponding store in [`block_reduce_kernel`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/labs/ch03/cute.py).

\(b\) Implement `block_reduce(vals)` for 256 threads. Each warp writes one partial sum to shared memory. After a CTA barrier, warp 0 reduces the eight partial sums. What should the other 24 lanes of warp 0 contribute? Check `block_reduce(list(range(256))) == 32640`.

### Problem 7 · Implement a warp scan (★★★★) {#problem-7-coding-a-warp-scan .unnumbered}

Implement `warp_inclusive_scan(vals)` with Hillis–Steele steps at offsets 1, 2, 4, 8 and 16. All participating lanes call `cute.arch.shuffle_sync_up`. Only those with `lane >= off` add the returned value. What would happen to lane 0 if every lane added it?

For `warp_exclusive_scan(vals)`, omit the current element and give lane 0 the value zero. On 32 ones, the inclusive result ranges from 1 to 32 and the exclusive result from 0 to 31.

Implement `hillis_steele_adds` by summing $32-\mathrm{off}$ over the five steps. Compare the 129 additions with the 31 in a sequential scan.

### Problem 8 · A memory-bound reduction (★★) {#problem-8-hand-calculation-of-a-memory-bound-reduction .unnumbered}

Sum $2^{30}$ FP32 values. Assuming one read per input and neglecting partial results, what time does the 8 TB/s memory bound give? Implement `reduction_time_ms`. Check that 4 GiB gives **0.537 ms** to three decimal places.

### Practice problems {#practice-problems-2 .unnumbered}

Treat the profiler excerpts as examples. Derive the sector counts before reading the counters.

1.  [Count sectors for one channel of an NHWC tensor](#ch02:p01){.withpage} ★★
2.  [Pad a 1,001-pixel row](#ch02:p02){.withpage} ★★
3.  [Repair the last warp of a 1,000-element reduction](#ch02:p03){.withpage} ★★★
4.  [Copy three billion floats without overflowing the index](#ch02:p04){.withpage} ★★★
5.  [Choose a layout for 28 B particles](#ch02:p05){.withpage} ★★★★
6.  [Compact selected elements with one atomic per warp](#ch02:p06){.withpage} ★★★★
7.  [Explain why three sums differ by 15%](#ch02:p07){.withpage} ★★★★

## ex04 · PTX state spaces, machine code and proxy fences {#ex03-ptx-state-spaces-reading-sass-proxy-fence}

::: mininote
[Chapter 4](#ch03) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch04) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex04_ptx_proxy.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex04_ptx_proxy.py)
:::

:::: practicelabel
Worked example 1 · PTX state spaces

One warp copies 128 floats. In the load you find `ld.global.nc.v4.f32`. Is that enough for the whole input in one warp instruction? Identify the address space of `ld.global.nc.v4.f32`, `st.shared.u32`, `ld.param.u64`, `ld.f32`, `ld.local.f32` and `ld.const.f32`. How many bytes does the first instruction request per thread and per full warp?

::: solution
The spaces are global, shared, parameter, generic, local and constant. The unqualified `ld.f32` takes a generic address.

The `.v4.f32` suffix gives four floats per thread, or 16 bytes. A full warp requests 512 bytes. Those bytes fit in four 128-byte lines if the lanes take consecutive vectors starting at a line boundary.
:::
::::

:::: practicelabel
Worked example 2 · Publishing a shared buffer

A block computes 44 in shared memory and asks the Tensor Memory Accelerator (TMA) to copy the result to global memory. Could the copy see the previous value, 30? Threads write the buffer with `st.shared` and meet at `bar.sync`. One thread then issues a TMA store from that buffer. What is missing?

::: solution
Each writer needs `fence.proxy.async.shared::cta` after its store and before `bar.sync`. The fence orders the writer's generic access with the async proxy. The barrier ensures the issuer waits for all the writers to execute their fences.

After issuing and committing the store group, the issuer can wait with `cp.async.bulk.wait_group.read 0`. Synchronize the other writers with that thread before they reuse the buffer. This wait covers the source reads. A consumer of the global destination needs the appropriate write completion as well.

For a TMA load into shared memory, read the tile only after the transaction barrier confirms completion. In this direction, completion of the asynchronous write supplies the proxy ordering.
:::
::::

:::: practicelabel
Worked example 3 · Expected bytes and parity

A BF16 A tile of 128 × 64 and a BF16 B tile of 128 × 64 load into one stage with TMA. How many bytes must `mbarrier.arrive.expect_tx` register for the stage?
Then find the parity for waiting on phase 2 of this mbarrier, where phases are counted from 0.
The parity is the lowest bit of the phase number.

::: solution
Each tile contributes $128\times64\times2=16{,}384$ bytes. Register **32,768 bytes** for both transfers together. The parity sequence starts 0, 1, 0, so the third wait uses **0**. Keep a phase count for each barrier in the ring.
:::
::::

::: callout
Coding lab · `find_races(seq), insert_missing_syncs(seq)`

Label each access from the point of view of the shared buffer. A TMA store reads that buffer, so its token is `A_LD`. A TMA load writes it and gets `A_ST`. Find conflicting accesses, then insert the missing waits, fences and synchronizations in order. Check that `find_races(seq) == []` on the repaired sequence.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part1.py -k ex04
```

::: mininote
Worked example · [Reading vectorized SAXPY in PTX](#ch03:p02){.withpage}

In the `REQUIRED` table, `ST` and `LD` describe what happens to a single shared buffer. A TMA load brings data **into** that buffer. A TMA store sends data **out** of it.

- `G_ST` and `G_LD`: `st.shared` and `ld.shared` through the generic proxy.

- `A_ST`: a TMA load writes SMEM (async proxy).

- `A_LD`: a TMA store reads SMEM (async proxy).

- `SYNC` represents synchronization between threads through `bar.sync` or a barrier arrival and wait.

- `FENCE_PA`: `fence.proxy.async.shared::cta`.

- `MBAR_TX`: a successful `try_wait` on the TMA mbarrier.

- `WAIT_READ`: `cp.async.bulk.wait_group.read`.

For a read, the checker looks back to the previous write. For a write, it looks at the most recent access. It models only the pairs in `REQUIRED` and assumes the waits refer to the correct transaction or store group. It cannot establish race freedom for an arbitrary CUDA program.
:::

### Problem 1 · State spaces by hand (★) {#problem-1-state-spaces-by-hand .unnumbered}

Identify the state space of each PTX instruction.

`ld.global.nc.v4.f32 {…}, [%rd1]`, `st.shared.u32 [%r2], %r3`, `ld.param.u64 %rd4, [p0]`, `ld.f32 %f1, [%rd5]`, `ld.local.f32`, and `ld.const.f32`.

Return six names in order. An unqualified load uses generic addressing.
Implementation: `state_space(instr)`.

### Problem 2 · Reading byte counts (★) {#problem-2-reading-byte-counts .unnumbered}

Count bytes per thread and per full warp for `ld.global.nc.v4.f32`. Then count bytes per thread for `st.shared.b16` and `ld.global.u64`. Give the four byte counts in order.

For each of `LDG.E.128`, `LDS.U8` and `LDGSTS.E.BYPASS.128`, name the memory operation, the address spaces involved and the number of bytes per thread.
Implementation: `bytes_per_thread` and `sass_mem_op`.

### Problem 3 · Does a data race occur in this order? (★★★) {#problem-3-does-a-data-race-occur-in-this-order .unnumbered}

For each event sequence on one shared buffer, decide whether the `REQUIRED` model detects a hazard.
If the order is unsafe, name the synchronization token that is missing.

1.  `[A_ST, MBAR_TX, G_LD]` (TMA load, then wait, then thread read)

2.  `[G_ST, SYNC, A_LD]` (thread write, then `bar.sync`, then TMA store)

3.  `[G_ST, FENCE_PA, SYNC, A_LD]`

4.  `[A_LD, SYNC, G_ST]` (the kernel issues a TMA store, then threads overwrite the same buffer at once)

5.  `[A_LD, WAIT_READ, SYNC, G_ST]`

6.  `[G_ST, G_LD]`

Return six booleans, with `True` for a hazard under `REQUIRED`. Check the order of the tokens as well as their presence.
Implementation: `find_races(seq)`.

### Problem 4 · Code the missing synchronization (★★★★) {#problem-4-code-the-missing-synchronization .unnumbered}

Implement `insert_missing_syncs(seq)` without moving or deleting existing tokens. For `[G_ST, SYNC, A_LD]`, insert `FENCE_PA` before `SYNC`. A fence after the barrier would leave the issuing thread free to start too early.

For `[A_ST, G_LD]`, insert `MBAR_TX` before the read. This case needs no `SYNC` token. Test that the new list has no reported hazards and that applying the repair a second time leaves it unchanged.

### Problem 5 · Find the bug in an epilogue (★★★★) {#problem-5-find-the-bug-in-an-epilogue .unnumbered}

Trace `BUGGY_EPILOGUE = [A_ST, MBAR_TX, G_LD, G_ST, SYNC, A_LD, G_ST, SYNC, A_LD]`. Each thread reads and rewrites its own element after the TMA load. The second result reuses the same buffer as the first.

\(a\) Number the tokens from zero. Which pairs of indices are unsafe, and which tokens are missing between them?

\(b\) Where do you put each fence or wait instruction, and each thread synchronization (`bar.sync`)?
The instructions are `fence.proxy.async.shared::cta`, `cp.async.bulk.wait_group.read`, and `bar.sync`.

Check both transfers out of the shared buffer and the overwrite between them. For example, the reported pair `(5,6)` is a read followed by an overwrite. The checker lists the missing tokens alphabetically. In the repair, the issuer must finish waiting for the read **before** the other writers pass the barrier.

Answer format: `answer = [(i, j, missing), …]`.
Implementation: `find_races(BUGGY_EPILOGUE)`.

### Problem 6 · Expected bytes and barrier parity (★★★) {#problem-6-hand-calculation-of-expect_tx-and-the-parity .unnumbered}

Two $128\times64$ BF16 tiles share a TMA barrier. How many bytes should `mbarrier.arrive.expect_tx` register? Which parity should the reader wait on for phase 2 (the third phase)? Return the pair using `expect_tx_bytes` and `mbarrier_parity`.

### Problem 7 · How does a TMA load publish its result? (★★★) {#problem-7-theory-why-does-the-tma-load-side-need-no-fence .unnumbered}

Explain in two sentences why `REQUIRED[(A_ST, G_LD)] == {MBAR_TX}`. What makes the async write visible, and how does the reader know the transfer has completed?

### Practice problems {#practice-problems-3 .unnumbered}

1.  [Find why a binary fails on A100](#ch03:p01){.withpage} ★★
2.  [Read a vectorized SAXPY in PTX](#ch03:p02){.withpage} ★★
3.  [Locate eleven inline PTX errors](#ch03:p03){.withpage} ★★★
4.  [Fix a four-stage `cp.async` pipeline](#ch03:p04){.withpage} ★★★
5.  [Find the misaligned copy at K = 1004](#ch03:p05){.withpage} ★★★★
6.  [Trace a stalled TMA transfer at M = 1000](#ch03:p06){.withpage} ★★★★
7.  [Size a double-buffered epilogue](#ch03:p07){.withpage} ★★★★★

## ex05 · Profiling kernels and checking repeatability {#ex11-ncu-metric-triage-and-a-determinism-audit}

::: mininote
[Chapter 5](#ch11) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch05) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex05_ncu_triage.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex05_ncu_triage.py)
:::

:::: practicelabel
Worked example 1 · Reading two throughput counters

A copy uses 87% of peak DRAM bandwidth but only 12% of peak SM throughput. Should you try to issue more arithmetic? For each pair of SM and DRAM throughput percentages, which resource would you investigate first? Use the exercise classifier to label (12, 87), (85, 30), (18, 22), (75, 80) and (50, 50).

::: solution
This exercise assigns labels with four rules. The percentages are relative to each resource's own peak.

1. If both readings are below 40%, use `latency-bound` as a hypothesis.
2. If DRAM reaches 60% and exceeds SM throughput, use `memory-bound`.
3. If SM throughput reaches 60% and equals or exceeds DRAM, use `compute-bound`.
4. Use `balanced` for the remaining cases.

The five labels are **memory, compute, latency, memory, balanced**. At (75, 80) both readings are high, so swapping the numbers changes the label. A five-point difference alone is weak evidence.

For (18, 22), check whether the grid can occupy all 148 SMs. If it can, inspect eligible warps, dependency stalls and L1 and L2 throughput. These observations distinguish too little work from a long dependency chain or a saturated cache.
:::
::::

:::: practicelabel
Worked example 2 · Occupancy with the driver reservation

Revisit the 256-thread block in `ex01` with 128 registers per thread and 48 KiB of shared memory. Does reserving another 1 KiB per block change the answer?

::: solution
Shared memory allows $\lfloor228/(48+1)\rfloor=4$ blocks. Threads allow eight. The register budget allows only $65{,}536/(256\times128)=2$. The reservation therefore leaves occupancy at **25%**, or 16 of 64 warp slots.
:::
::::

:::: practicelabel
Worked example 3 · Sectors and banks

A full warp reads one FP32 value per lane at `tid * stride`. For a sector-aligned global array, count sectors for strides 1, 2, 4 and 32. For shared memory, find the conflict degree for strides 1, 2, 3, 4 and 32.

::: solution
**(a)** The last lane starts at byte $124s$ for stride $s$. Through stride eight, the lanes touch every sector up to that byte. At larger strides each lane reaches a separate sector. The four counts are **4, 8, 16 and 32**.

**(b)** Lane $t$ reads bank $(t\times\text{stride})\bmod32$. For each positive stride here, $\gcd(\text{stride},32)$ lanes request different words from each bank they reach.
The conflict degrees are **1-way, 2-way, 1-way, 4-way, and 32-way**.
An odd stride shares no factor with 32, which is why padding a column to 33 words removes the conflict.
:::
::::

::: callout
Coding lab · `triage(t), occupancy_limiter(...), float_sum_distinct_results(...)`

Classify each kernel and choose the next check. Then hold the FP32 inputs fixed and change only the order of addition. Count the distinct results. A second result demonstrates sensitivity to order. Getting just one result in thirty trials still leaves other orders untested.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part1.py -k ex05
```

::: mininote
Worked example · [What 83% DRAM throughput can hide](#ch11:p03){.withpage}
:::

::: mininote
The profiler values in this set are synthetic. Use the thresholds in Worked example 1 to implement the [Chapter 5](#ch11) decision rules in Python.
:::

### Problem 1 (easy) · Classify each case in one line {#problem-1-easy-classify-each-case-in-one-line .unnumbered}

Classify each pair of SM and DRAM throughput percentages with the four rules above.

\(a\) (12, 87) (b) (85, 30) (c) (18, 22) (d) (75, 80) (e) (50, 50)

Return five strings from `classify_bound(sm_pct, dram_pct)`. Which other measurement would you request for case (c)?

### Problem 2 (medium) · What limits occupancy? {#problem-2-medium-what-limits-occupancy .unnumbered}

A CTA uses 256 threads, 128 registers per thread and 48 KiB of shared memory. Include a 1 KiB reservation per CTA. Use the [B300 limits](#app:cheatsheet) and a maximum of 32 CTAs per SM.

Compute the CTA limit for each resource, then implement `occupancy_limiter(threads, regs_per_thread, smem_per_block)`. Return `(blocks, limiter, occupancy)`, with occupancy as a ratio. Join tied resource names with `+`. The simple model ignores register allocation rounding.

### Problem 3 (medium) · Choosing a stall to investigate {#problem-3-medium-from-the-reason-for-a-warp-stall-to-a-fix .unnumbered}

For each distribution, choose the leading stall to investigate and a change you could test.

- `{"long_scoreboard": 55, "barrier": 20, "short_scoreboard": 10, "not_selected": 12, "wait": 3}`
- `{"math_pipe_throttle": 62, "not_selected": 25, "wait": 13}`

Implement `top_stall_fix(stalls)` and return `(reason, fix_key)`. Explain why the classifier excludes `not_selected`. Was the sampled warp itself eligible?

### Problem 4 (medium) · Coalescing and bank conflict numbers {#problem-4-medium-coalescing-and-bank-conflict-numbers .unnumbered}

For `a[tid * stride]` in a sector-aligned FP32 array, return the sector counts at strides 1, 2, 4 and 32. For the same access in shared memory, count the largest number of distinct words requested from any one bank at strides 1, 2, 3, 4 and 32.

Implement `sectors_per_request(stride_elems, elem_bytes=4)` and `bank_conflict_ways(stride_words)`. Test an odd stride other than 1. What does its greatest common divisor with 32 tell you?

### Problem 5 (hard) · A combined triage of five cases {#problem-5-hard-a-combined-triage-of-five-cases .unnumbered}

Implement `triage(t)` for one row at a time. Return a classification and the corresponding action for each kernel.

::: tablewrap
| **Kernel** | **SM (% of peak)** | **DRAM (% of peak)** | **Duration (µs)** | **Sectors/request** | **Top stall** |
|:---|---:|---:|---:|---:|:---|
| A elementwise copy | 8 | 91 | 420 | 4.0 | `long_scoreboard` |
| B latency-bound candidate | 35 | 30 | 900 | 4.0 | `long_scoreboard` |
| C very small kernel | 12 | 18 | 3.2 | 4.0 | `wait` |
| D uncoalesced access | 20 | 78 | 600 | 16 | `long_scoreboard` |
| E compute-bound candidate | 88 | 25 | 1500 | 4.0 | `math_pipe_throttle` |
:::

Use the following order to reproduce the exercise code.

1. For a duration below 10 µs with both throughputs below 40%, flag possible launch overhead. Check that hypothesis on a host timeline.
2. Otherwise apply `classify_bound`. For the memory case, inspect coalescing if sectors per request exceed 4.5. With well-packed requests, look for bytes you could eliminate.
3. For the remaining cases, use the leading stall from Problem 3.

Pass `sm_pct`, `dram_pct`, `duration_us`, `sectors_per_request` and a `stalls` dictionary. Return `(class, fix_key)`.

### Problem 6 (hard) · Auditing determinism {#problem-6-hard-find-the-bug-a-determinism-audit .unnumbered}

Which settings or operations could make results vary across runs? Inspect the following source string with the Python audit function.

``` python
from exercises.solutions.ex05_ncu_triage import determinism_audit

source = """
torch.backends.cudnn.benchmark = True
y = x @ w
out.index_add_(0, idx, vals)
"""
print(determinism_audit(source))
```

Look for `scatter_add` in the printed list. This checker groups `index_add_` under that name. The other warnings are clues about the snippet, which may omit initialization elsewhere.

Why might an FP32 atomic sum vary between runs even though each addition is atomic? Try $2^{24}$, 1 and $-2^{24}$ with round-to-nearest-even. Adding 1 first to $2^{24}$ rounds back to $2^{24}$, so cancellation leaves zero. Canceling the large pair first leaves 1. Permute the additions, count the distinct results and compare with a fixed pairwise tree on the same inputs and device.

Use `determinism_audit(source)`, `float_sum_distinct_results(n, trials, seed)` and `fixed_tree_sum(x)`. Report risk IDs, the number of distinct sums and whether two calls to the tree agree. Explain which risks a fixed seed addresses and which require control of algorithm selection or reduction order.

### Practice problems {#practice-problems-4 .unnumbered}

The launch costs in the timing problems are assumptions.

1.  [Check a reported 0.07 ms runtime](#ch11:p01){.withpage} ★★
2.  [Reduce launch overhead for 300 short kernels](#ch11:p02){.withpage} ★★
3.  [Estimate the headroom at 83% DRAM throughput](#ch11:p03){.withpage} ★★★
4.  [Decide whether higher occupancy would help](#ch11:p04){.withpage} ★★★
5.  [Set a tolerance for BF16 GEMM](#ch11:p05){.withpage} ★★★
6.  [Reproduce a change in loss with a fixed seed](#ch11:practice-p6){.withpage} ★★★★
7.  [Find the error a passing CI run missed](#ch11:p07){.withpage} ★★★★

## ex06 · Shared memory banks, padding and swizzles {#ex06-smem-bank-conflicts-padding-vs-swizzle}

::: mininote
[Chapter 6](#ch06) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch06) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex06_swizzle_banks.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex06_swizzle_banks.py)
:::

:::: practicelabel
Worked example 1 · Padding a column read

Lane $r$ reads `tile[r][c]` for a fixed column in a row-major FP32 `tile[32][32]`. Find the conflict degree and the smallest padding that eliminates the conflict.

::: solution
With a pitch of 32 words, the bank is $(32r+c)\bmod32=c$ for a base in bank zero. The lanes read different words, so this is a **32-way conflict**. One extra word per row gives $(r+c)\bmod32$ and all 32 banks participate.

One extra word per 32 costs **3.125%**. The new pitch is 132 bytes, so each row starts four bytes farther into a 16-byte alignment interval than the previous row, wrapping every four rows. Even with an aligned base, only one row in four starts on a 16-byte boundary. Check this before replacing scalar reads with vector loads.
:::
::::

::::: practicelabel
Worked example 2 · Swizzling FP16 offsets

You store a 7 at `tile[1][0]`. Later, `ldmatrix` must read that same 7 even if you rearrange the tile to spread the reads across banks. Assume the tile starts at byte zero in shared memory. Each row holds 64 FP16 values. A 16-byte chunk holds eight values. Apply `cute.make_swizzle(3, 3, 3)` to element offsets 64, 192 and 448.

::::: solution
Bits 0–2 select an element within a chunk. Bits 3–5 select the chunk and bits 6–8 give the low three row bits. XOR the row bits into the chunk bits with `offset ^ ((offset & 0x1C0) >> 3)`.

::: {.tablewrap widths="24,24,24,24"}
| **Offset (elements)** | **offset & 0x1C0** | **\>\> 3** | **Swizzled offset (elements)** |
|:---|:---|:---|:---|
| 64 | 64 | 8 | **72** |
| 192 | 192 | 24 | **216** |
| 448 | 448 | 56 | **504** |
:::

At offset 448, the row bits are `111` and the chunk bits are `000`. Shifting the masked bits gives 56. The XOR moves chunk 0 of row 7 to chunk 7, at offset 504.

The store of 7 moves from element 64 to element 72. Its two bytes are 144 and 145 in bank $(144/4)\bmod32=4$. Feed the reader the same row address, 144. A reader still using byte 128 would pick up the value from column 8 instead, even though the store wrote the right number.

For the first chunk of each of eight rows, the unswizzled addresses all use banks 0–3. After swizzling, the eight chunks occupy disjoint groups of four banks.

::: {.tablewrap widths="14,14,14,14,14,14,14"}
| **Row** | **Offset (elements)** | **Byte address before** | **Banks before** | **Swizzled offset** | **Byte address after** | **Banks after** |
|:---|:---|:---|:---|:---|:---|:---|
| 0 | 0 | 0 | 0 to 3 | 0 | 0 | 0 to 3 |
| 1 | 64 | 128 | 0 to 3 | 72 | 144 | 4 to 7 |
| 2 | 128 | 256 | 0 to 3 | 144 | 288 | 8 to 11 |
| 3 | 192 | 384 | 0 to 3 | 216 | 432 | 12 to 15 |
| 4 | 256 | 512 | 0 to 3 | 288 | 576 | 16 to 19 |
| 5 | 320 | 640 | 0 to 3 | 360 | 720 | 20 to 23 |
| 6 | 384 | 768 | 0 to 3 | 432 | 864 | 24 to 27 |
| 7 | 448 | 896 | 0 to 3 | 504 | 1008 | 28 to 31 |
:::

:::::
:::::

:::: practicelabel
Worked example 3 · Doubling the row pitch

Keep `make_swizzle(3,3,3)` and widen each FP16 row from 64 to 128 elements. In one `ldmatrix` phase, eight rows supply one 16-byte chunk each at the same logical column. Which rows now collide?

::: solution
Row $r$ begins at element $128r$. Multiplying by 128 shifts the low three bits of $r$ into bits 7–9 of the element offset. The old mask covers bits 6–8. It misses bit 9, which distinguishes rows $r$ and $r+4$ in this eight-row phase. The two rows therefore choose the same bank group, a **two-way conflict**.

Use `cute.make_swizzle(3, 3, 4)` for this software mapping. It keeps the three low element bits intact and reads bits 7–9 with `0x380`. Row 4 starts at 512. The old mask left that offset unchanged, but the new mask gives `512 ^ 32 = 544`. At two bytes per element the first bank is now 16. All eight rows use different bank groups.
:::
::::

::: callout
Coding lab · `make_swizzle(B,M,S)` and ldmatrix phases

Implement the `apply` rule from `include/cute/swizzle.hpp` in `swizzle_offset`. Keep the offset in FP16 elements through the XOR. For example, element 64 moves to element 72, so `bank_of` must receive byte address 144. For **64 FP16 elements per row**, verify degree 8 before swizzling and degree 1 with `make_swizzle(3,3,3)` for each chunk position.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part1.py -k ex06
```

::: mininote
**Extra practice set:** problem file [`exercises/problems/ex06_extra_practice.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex06_extra_practice.md), worked solutions [`exercises/solutions/ex06_extra_solutions.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex06_extra_solutions.md), and tests `python3 -m pytest -q exercises/test_practice_ch06_extra.py`.
:::

::: mininote
Worked example · [Finding the bank index in an address](#ch06:p01){.withpage}

Count distinct four-byte words per bank in one access phase. Several lanes can read one word by broadcast. Different words in the same bank require additional wavefronts.

For positive `S`, use `mask = ((1 << B) - 1) << (M + S)` and `offset ^ ((offset & mask) >> S)`. The lowest `M` bits stay unchanged. Check whether each problem measures offsets in bytes or elements.
:::

### Problem 1 · Bank indices (★) {#problem-1-hand-calculation-of-bank-numbers .unnumbered}

Implement `bank_of` and return the bank numbers of byte offsets 0, 4, 128 and 132. Explain why one word of padding changes the bank at the start of the second row.

### Problem 2 · Conflict degree for a column read (★★) {#problem-2-hand-calculation-of-the-conflict-degree-for-a-column-read .unnumbered}

A `tile[32][32]` array of float values (4 B per element) sits in shared memory, and lane `r` reads `tile[r][c]` for a fixed column `c`.

Compare the conflict degree with the row read `tile[c][r]`. Use `conflict_degree` and `column_read_addrs` to verify your two counts.

### Problem 3 · Compute and implement padding (★★★) {#problem-3-hand-calculation-and-coding-of-padding .unnumbered}

Find the smallest padding that eliminates column conflicts in a $32\times32$ FP32 tile. Implement `padded_row_stride` and report the new pitch in elements and the percentage overhead. Can every row still begin with an aligned 16-byte load? Explain the corresponding constraint for `ldmatrix.m8n8.b16` row addresses.

### Problem 4 · Tracing make_swizzle(B,M,S) (★★★) {#problem-4-hand-calculation-of-make_swizzlebms .unnumbered}

An FP16 tile stores two bytes per element.
Apply `make_swizzle(3,3,3)` to offsets 64, 192 and 448.
Use element offsets throughout, without converting them to bytes.
Write the source mask `yyy_msk` in hexadecimal.

Implement `swizzle_offset(B, M, S, offset)`. Return the mask and three offsets. As a check, the first offset should move from 64 to 72.

### Problem 5 · Test a swizzle for conflicts (★★★★) {#problem-5-coding-whether-a-swizzle-removes-conflicts .unnumbered}

(a) Apply `cute.make_swizzle(5, 0, 5)` to element offsets in a $32\times32$ row-major FP32 tile. Use `swizzle_conflict_degree` to test all 32 columns.

(b) In an eight-row FP16 tile with 64 elements per row, use `ldmatrix_phase_degree` to test chunks 0 through 7. For each chunk, count the banks used by eight 16-byte reads, one per row. Compare the degrees with and without `make_swizzle(3,3,3)`.

### Problem 6 · Test the properties of a swizzle (★★★★) {#problem-6-coding-the-properties-of-a-swizzle .unnumbered}

Implement `swizzle_is_bijection` and `is_involution` for `make_swizzle(3,3,3)` on offsets 0–511. Verify that the outputs are a permutation and that applying the map twice restores every input. Why does the second XOR use the same source bits as the first?

### Problem 7 · A wider tile with the old swizzle (★★★★) {#problem-7-find-the-bug-the-tile-changed-but-the-swizzle-did-not .unnumbered}

A kernel doubles its FP16 pitch from 64 to 128 elements but keeps `make_swizzle(3,3,3)`. Use `ldmatrix_phase_degree` to find the conflict degree. Which row bit does the old mask miss? Change only `S` and verify that every chunk position now has degree one.

### Practice problems {#practice-problems-5 .unnumbered}

1.  [Read the bank index from an address](#ch06:p01){.withpage} ★
2.  [Choose a row pitch for four banks](#ch06:p02){.withpage} ★
3.  [Trace `make_swizzle(1, 1, 2)` by hand](#ch06:p03){.withpage} ★★
4.  [Infer the conflict degree from Nsight Compute](#ch06:p04){.withpage} ★★
5.  [Trade padding against stage count](#ch06:p05){.withpage} ★★★
6.  [Check the alignment of a 128 B TMA swizzle](#ch06:p06){.withpage} ★★★
7.  [Bound the time for an 8192 × 8192 transpose](#ch06:p07){.withpage} ★★★★
8.  [Debug three swizzle implementations](#ch06:p08){.withpage} ★★★★
9.  [Adapt a swizzle to FP16, FP32 and INT8](#ch06:p09){.withpage} ★★★★
10.  [Count wavefronts for `ldmatrix.x4`](#ch06:p10){.withpage} ★★★★★
11.  [Apply one swizzle to two layouts](#ch06:p11){.withpage} ★★★★★

### Chapter 6 extra practice problems {#chapter-6-extra-practice-problems .unnumbered}

Which bank receives the first word of each chunk, and what changes when you count bytes instead of elements? The next four examples work through the addresses in detail.

In the 32-bank model, divide a byte address by four and discard the remainder. Take that word number modulo 32. Count repeated reads of the same word once.

### Worked example · A swizzle in byte units {#worked-example-one-swizzled-offset-by-hand .unnumbered}

Here `make_swizzle(3,3,3)` acts on a **byte** offset. Its low three bits keep eight bytes together. In [the two-layout exercise](#ch06:p11), the same swizzle acts on an FP16 **element** offset, so it keeps eight elements (16 bytes) together.

Split `0x1A8` into three fields, `110 101 000`. XOR the high field into the middle one. The middle becomes `101 ^ 110 = 011`. The result is `110 011 000`, or **`0x198`**.

Try `0x0C0` and `0x2F8`. Write out the bits before checking the [two conversions](#solution-worked-example-one-swizzled-offset-by-hand).

::::: {.practice stars="1" number="1"}
Read the bank of each address from its bits

For byte addresses 0, 4, 36, 128, 300 and 516, find (a) each bank and (b) the conflict degree if six active lanes request those words together. (c) Read bits 6–2 of 300 directly. Do they match your bank calculation?

:::: solution
**(a)** Apply `(address // 4) % 32` to each address.

::: tablewrap
| address (B) | word index | word mod 32 = bank |
|---:|---:|---:|
| 0 | 0 | 0 |
| 4 | 1 | 1 |
| 36 | 9 | 9 |
| 128 | 32 | 0 |
| 300 | 75 | $75 - 64 = 11$ |
| 516 | 129 | $129 - 128 = 1$ |
:::

**(b)** Bank 0 receives requests for words 0 and 32. Bank 1 receives requests for words 1 and 129. Banks 9 and 11 receive one request each. The maximum is **two distinct words**, so two wavefronts suffice.

**(c)** Write 300 as `10 01011 00`. The final two bits select the byte in the word. The preceding five bits give `01011`, or bank 11.
::::
:::::

:::: {.practice stars="1" number="2"}
Which pitch works with four banks?

Suppose word $w$ maps to bank $w\bmod4$. Lane $r$ reads column 1 of row $r$ in a four-row tile. The row pitch $P$ counts words. List the banks and conflict degree at pitches (a) 4, (b) 5 and (c) 6.

::: solution
Lane $r$ reads word $Pr+1$. Reducing each word number modulo four gives the following pattern.

| Pitch | Words | Banks | Degree |
|--:|:--|:--|--:|
| 4 | 1, 5, 9, 13 | 1, 1, 1, 1 | 4 |
| 5 | 1, 6, 11, 16 | 1, 2, 3, 0 | 1 |
| 6 | 1, 7, 13, 19 | 1, 3, 1, 3 | 2 |

Pitch 5 visits all four banks. For a full column in this model the degree is $\gcd(P,4)$.
:::
::::

:::: {.practice stars="2" number="3"}
Tracing `make_swizzle(1,1,2)` on two rows

Take a tile with 2 rows and 4 chunks per row, where each chunk holds 2 elements.
The element offset is $o = 8r + 2k + e$, with row $r$ in {0, 1}, chunk $k$ in {0, 1, 2, 3}, and element $e$ in {0, 1}.

Use four bank groups, with `group = (o // 2) % 4`. The swizzle `o ^ ((o & 8) >> 2)` XORs the row bit into the low bit of the chunk index. It leaves the element bit unchanged.

\(a\) For chunk $k=0$, take the first element ($e=0$) in rows 0 and 1.
Write each offset in four bits. Show the XOR and the bank group before and after the swizzle.

\(b\) For row 1, list the groups of all four chunks, $k=0$ to $3$.
Does each chunk still use a different bank group after the swizzle?

\(c\) Compare chunk $k=1$ in rows 0 and 1.
What is the conflict degree before and after the swizzle?

::: solution
**(a)** At $k=0$, row 0 keeps `0000`. Row 1 becomes `1000 ^ 0010 = 1010`. Before the change both rows use group 0. Afterward they use groups 0 and 1, reducing the conflict degree from two to one.

**(b)** Row 1 starts its four chunks at offsets 8, 10, 12 and 14. Flipping bit 1 gives 10, 8, 14 and 12. The resulting group order is 1, 0, 3, 2. Each group still appears once.

**(c)** At $k=1$, row 0 keeps offset 2, while row 1 moves from 10 to 8. The groups change from (1, 1) to (1, 0). The degree again drops from two to one.
:::
::::

::::: {.practice stars="5" number="11"}
Applying one swizzle to two layouts

Store an $8\times64$ FP16 tile in row-major `(8,64):(64,1)` or column-major `(8,64):(1,8)` order. Apply `make_swizzle(3,3,3)` to the element offset returned by the layout. Compare cells (1, 0), (3, 2), (5, 18) and (7, 63).

\(a\) For row-major, find the offset before the swizzle and the physical offset after it.

\(b\) Do the same for column-major.

\(c\) Which bits of the offset hold the row number in each layout?
Use this to explain the different results.

::::: solution
For element offset `o`, the mask is `((o >> 6) & 7) << 3`. XOR that mask with `o`.

**(a) Row-major, (8, 64):(64, 1), offset = 64r + c.**

::: tablewrap
| coordinate | offset before (9-bit binary) | bits 8 to 6 | XOR mask ($\times$ 8) | offset after |
|:--:|:---|:--:|:--:|:--:|
| (1, 0) | 64 = 001000000 | 001 = 1 | 8 | 64 XOR 8 = **72** |
| (3, 2) | 194 = 011000010 | 011 = 3 | 24 | 194 XOR 24 = **218** |
| (5, 18) | 338 = 101010010 | 101 = 5 | 40 | 338 XOR 40 = **378** |
| (7, 63) | 511 = 111111111 | 111 = 7 | 56 | 511 XOR 56 = **455** |
:::

**(b) Column-major, (8, 64):(1, 8), offset = r + 8c.**

::: tablewrap
| coordinate | offset before (9-bit binary) | bits 8 to 6 | XOR mask ($\times$ 8) | offset after |
|:--:|:---|:--:|:--:|:--:|
| (1, 0) | 1 = 000000001 | 000 = 0 | 0 | **1** |
| (3, 2) | 3 + 16 = 19 = 000010011 | 000 = 0 | 0 | **19** |
| (5, 18) | 5 + 144 = 149 = 010010101 | 010 = 2 | 16 | 149 XOR 16 = **133** |
| (7, 63) | 7 + 504 = 511 = 111111111 | 111 = 7 | 56 | 511 XOR 56 = **455** |
:::

**(c)** In row-major order, $64r+c$ puts the row in bits 6–8, so the row supplies the mask. In column-major order, $r+8c$ puts the row in bits 0–2. The mask now comes from the column. Both layouts map the last cell to 511 before the swizzle, which explains the shared result 455.
:::::
:::::

### Checking the two byte offsets {#solution-worked-example-one-swizzled-offset-by-hand .unnumbered}

::: solution
The [worked example](#worked-example-one-swizzled-offset-by-hand) used `0x1A8`. For both new inputs, bits 8–6 are `011`. Shifting this field into position gives the same XOR mask, `0x018`.

- `0x0C0` has middle field `000`. XOR gives `011`, so the result is **`0x0D8`**.
- `0x2F8` has middle field `111`. XOR gives `100`, so the result is **`0x2E0`**. Bit 9 lies outside both fields and stays set.
:::

### Chapter 6 extra practice solutions {#chapter-6-extra-practice-solutions .unnumbered}

Check your bank lists and conflict counts with `python3 -m pytest -q exercises/test_practice_ch06_extra.py`. If the last cell matches but the middle ones differ, compare your intermediate offsets with [`exercises/solutions/ex06_extra_solutions.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex06_extra_solutions.md).

## ex07 · GEMM tiles, shared memory and registers {#ex04-gemm-tiling-smem-registers-ai}

::: mininote
[Chapter 7](#ch04) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch07) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex07_gemm_tiling.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex07_gemm_tiling.py)
:::

::: callout
Coding lab · `tiled_gemm(A, B, BM, BN, BK)`

The product `A @ B` of a $1\times3$ row and a $3\times1$ column should return `[[7.]]`. Only the last term contributes. Will the result survive changing the tile depth from three to two?

``` {.python}
import numpy as np
from exercises.solutions.ex07_gemm_tiling import buggy_tiled_gemm

A = np.array([[0., 0., 7.]])
B = np.ones((3, 1))
for bk in (3, 2):
    print(bk, buggy_tiled_gemm(A, B, 1, 1, bk).item())
```

The printout changes from `3 7.0` to `2 0.0`. With depth two the buggy loop visits indices 0 and 1, then stops before index 2. To recover the 7, accumulate the product of **every** slice, including a short final slice, into the same output. Once that works, compare against `A @ B` with tails in all three dimensions.
:::

:::: practicelabel
Worked example 1 · How many stages fit?

Now scale the same computation to a full output tile. A CTA computes $128\times256$ dot products together, taking steps of 64 along K. Each stage holds both FP16 input tiles. How much shared memory do four stages need? Can a fifth fit under the 227 KiB opt-in limit?

::: solution
The A tile holds $128\times64$ elements and B holds $64\times256$. At two bytes per element, a stage uses **49,152 B** (48 KiB).

Four stages use **196,608 B** (192 KiB), leaving 35 KiB for barriers, alignment and any separate epilogue storage. A fifth stage would bring the inputs alone to 240 KiB. The 227 KiB limit already accounts for the driver's 1 KiB reservation.
:::
::::

::::: practicelabel
Worked example 2 · Reuse and intensity

Compare square FP32 tiles with side lengths 1, 32, 64 and 128. Counting only the two inputs, which of these tiles first crosses the 9.375 FLOP/B ridge?

:::: solution
Each step does $2B_M B_N B_K$ FLOP and reads $(B_M+B_N)B_K b$ bytes, where $b$ is the element size. The depth $B_K$ cancels. For a square FP32 tile of width $d$, the ratio simplifies to $d/4$ FLOP/B.

::: {.tablewrap widths="32,32,32"}
| **Tile (BM × BN)** | **Formula (FLOP ÷ B)** | **AI (FLOP/B)** |
|:---|:---|:---|
| 1×1 | 2 FLOP ÷ (2 × 4 B) | 0.25 |
| 32×32 | 2,048 FLOP ÷ (64 × 4 B) | 8 |
| 64×64 | 8,192 FLOP ÷ (128 × 4 B) | 16 |
| 128×128 | 32,768 FLOP ÷ (256 × 4 B) | 32 |
:::

The first FP32 tile above the ridge is **64 × 64**. For BF16 a $256\times256$ tile gives 128 FLOP/B, below the 281.25 FLOP/B ridge. This estimate assumes every input request reaches HBM. Reuse across CTAs through L2 or multicast can change the comparison.
::::
:::::

:::: practicelabel
Worked example 3 · Traffic and partial waves

For $4096^3$ FP32 GEMM, compare A and B read requests with $128\times128$ tiles and without reuse. Estimate wave efficiency on 148 SMs with one resident block per SM and equal block times.

::: solution
The grid has $32^2=1{,}024$ blocks. Each requests $(128+128)\times4096\times4$ bytes, or 4 MiB of inputs. That gives **4 GiB** in total. Reading a full row and column for every output takes $2\times4096^3\times4$ bytes, or **512 GiB**. Tiling reduces the requested bytes by a factor of 128.

Six full waves place 888 blocks. That leaves 136 for the seventh, so the grid uses $1{,}024/(7\times148)=$ **98.84%** of the available slots.

Keep the tile height at 128 and double the width to 256. The grid now has 512 blocks. Only 68 enter the fourth wave, dropping the fraction to **86.49%**. To predict which kernel finishes first, you also need the duration of a wave.
:::
::::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part2.py -k ex07
```

::: mininote
Worked example · [How many pipeline stages fit in SMEM?](#ch04:p01){.withpage}

Use NumPy on the CPU and the [B300 limits](#app:cheatsheet) for the estimates. The shared-memory budget per CTA is 232,448 bytes with opt-in.
:::

### Problem 1 · Shared memory per tile (★) {#problem-1-hand-calculation-of-the-smem-footprint .unnumbered}

Compute the shared memory needed per block for both input tiles in each case.

- (a) FP32, $(B_M,B_N,B_K)=(128,128,32)$, one stage.
- (b) FP16, $(128,256,64)$, four stages. Would five fit?

Answer format: `answer = (a_bytes, b_bytes, fits5)`.
Implementation: `smem_bytes` and `max_stages`.

### Problem 2 · Arithmetic intensity of a tile (★★) {#problem-2-hand-calculation-of-tile-ai .unnumbered}

Count the work and input bytes for one K step. Assume no L2 hits and ignore the output store. For square FP32 tiles of width 1, 32, 64 and 128, find the intensities and the first width above the 9.375 FLOP/B ridge. Repeat the intensity calculation for a square BF16 tile of width 256.

Use `tile_ai` and `ladder_ai`. Explain why the step depth cancels even though it affects shared-memory use.

### Problem 3 · Register pressure (★★) {#problem-3-hand-calculation-of-register-pressure .unnumbered}

Divide a $128\times128$ FP32 output among threads computing $8\times8$ subtiles. Assume a thread holds its entire accumulator and both input vectors for one outer product at the same time. Find the number of threads per block. For one thread, count registers for the accumulator alone and for all three fragments together. Ignore addresses and control state.

Repeat with $4\times4$ subtiles. Does a smaller register count per thread imply that more blocks can reside on an SM? Check the total register count and the thread limit.

Answer format: `answer = {"threads":…, "acc_regs":…, "min_regs":…}`, for both settings.
Implementation: `blocktile_config`.

### Problem 4 · Bytes saved by tile reuse (★★) {#problem-4-hand-calculation-of-the-traffic-that-reuse-reduces .unnumbered}

For $4096^3$ FP32 GEMM, calculate the requested A and B bytes with $128\times128$ output tiles and with one pair of input loads per FMA. Give the ratio. Ignore cache hits.

Answer format: `answer = (tiled_bytes, naive_bytes, ratio)`.
Implementation: `gmem_traffic_bytes` and `naive_traffic_bytes`.

### Problem 5 · Wave quantization (★★★) {#problem-5-hand-calculation-of-wave-quantization .unnumbered}

Divide a $4096\times4096$ output into $128\times128$ tiles. With one block per tile and 148 slots per wave, find the block count, the number of waves and the percentage of occupied slots across all waves. Repeat with $128\times256$ tiles.

Answer format: `answer = [(tiles, waves, efficiency), …]`.
Implementation: `num_waves`.

### Problem 6 · Find the bug and code a tiled GEMM (★★★★) {#problem-6-find-the-bug-and-code-a-tiled-gemm .unnumbered}

\(a\) For $M=70$, $K=70$, $N=45$ and $B_M=B_N=B_K=32$, which terms does the loop below omit?

``` python
import numpy as np

M, K, N, BK = 70, 70, 45, 32
A = np.ones((M, K), dtype=np.int32)
B = np.ones((K, N), dtype=np.int32)
acc = np.zeros((M, N), dtype=np.int32)
for kt in range(K // BK):
    k0 = kt * BK
    acc += A[:, k0:k0+BK] @ B[k0:k0+BK, :]
print(acc[0, 0], (A @ B)[0, 0])
```

The integer inputs make every product exactly 1. A printout of `64 70` means that each output is missing six products, even though the loop filled the entire output array.

\(b\) Implement `tiled_gemm(A, B, BM, BN, BK)`. NumPy clips slices at the array boundary. Your loop must still visit the last slice. Compare with `buggy_tiled_gemm` and verify the corrected result with `np.allclose` against `A @ B`.

### Problem 7 · Lower bounds on runtime (★★★) {#problem-7-hand-calculation-of-time-lower-bounds .unnumbered}

(a) For $4096^3$ FP16 GEMM, assume 2,250 TFLOP/s and 8 TB/s. Read each input once and write the output once. Find both time bounds in µs and identify the larger one.

(b) Now assume the kernel can sustain 1,800 TFLOP/s and 6,400 GB/s. Find the new ridge and explain whether the limiting resource changes.

Answer format: `answer = (compute_us, memory_us, limiter)` for the vendor values.
For part (b), `answer_sustained = (compute_us, memory_us, ridge_flop_per_b, limiter)`.
Implementation: `gemm_time_lower_bound_us`, which returns the ridge point as `ridge_flop_per_b`.

### Practice problems {#practice-problems-6 .unnumbered}

1.  [Infer the number of stages from the shared-memory budget](#ch04:p01){.withpage} ★★
2.  [Narrow a search over 81 configurations](#ch04:p02){.withpage} ★★★
3.  [Identify a kernel from four profiler rows](#ch04:p03){.withpage} ★★★
4.  [Repair a two-dimensional output mapping](#ch04:p04){.withpage} ★★★
5.  [Fix the wait count in a three-stage pipeline](#ch04:p05){.withpage} ★★★★
6.  [Check alignment and the tail for K = 4100](#ch04:p06){.withpage} ★★★★
7.  [Audit a comparison with cuBLAS](#ch04:p07){.withpage} ★★★★

## ex08 · Pipeline stages, barrier phases and deadlocks {#ex07-mbarrier-pipelines-stage-phase-deadlock}

::: mininote
[Chapter 8](#ch07) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch08) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex08_mbarrier_pipeline.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex08_mbarrier_pipeline.py)
:::

:::: practicelabel
Worked example 1 · Slot and parity

The first four input tiles reach the matrix multiply. The fifth never arrives. Before changing the math, identify which buffer the fifth load needs. A four-stage ring has a separate full barrier for each slot. The first transfer in every slot uses phase zero. Find the slot and wait parity for iterations 11, 13 and 4.

::: solution
The remainder `k % 4` selects the slot. The quotient `k // 4` counts earlier uses of that slot. Take its low bit to get the wait parity.

- $11=4\times2+3$ gives **(3, 0)**.
- $13=4\times3+1$ gives **(1, 1)**.
- $4=4\times1+0$ gives **(0, 1)**.

The fifth tile is iteration 4. It reuses slot 0 after iteration 0, and needs a **new** completion. Slot 3 illustrates why a slot index alone is insufficient. Iterations 3, 7 and 11 wait on that slot with parities 0, 1 and 0.
:::
::::

:::: practicelabel
Worked example 2 · When does a full barrier open?

A full barrier starts in phase 0 and expects one arrival. The producer arrives and registers 16,384 bytes. Two transfers complete with 8,192 bytes each. Find the phase bit after each event.

::: solution
The producer's arrival brings the pending count to zero, but all 16,384 bytes are still outstanding. The first completion leaves 8,192 bytes. Only the second takes both counters to zero. The phase bits are therefore **[0, 0, 1]**.

A fresh empty barrier starts at parity 0. The producer waits for a parity **different from** 1 on its first visit. Zero already satisfies that test, so it can fill the unused slot immediately. On its next visit the producer waits for the consumers to finish phase 0.
:::
::::

:::: practicelabel
Worked example 3 · The cost of a shallow pipeline

A load takes eight time units and an MMA takes two. Loads can overlap without limit, but MMAs run in order, one at a time. A slot remains occupied until its MMA ends. When do six tiles finish with eight slots? With two? For 100 tiles, how many slots keep the MMA unit busy after startup?

::: solution
With eight slots all six loads start at time zero. The last MMA finishes at $8+6\times2=$ **20**.

With two slots, tile 2 cannot start loading until tile 0 releases its slot at time 10. The load takes eight units, so tile 2 first reaches the MMA unit at time 18.

![Slots 0 and 1 each hold a tile until its multiply ends. With two slots, the multiplier runs out of work from 12 to 18 and from 22 to 28.](figures/c00-loading-schedule.png)

The MMA unit has to wait six time units for tile 2 and another six for tile 4. The last multiply finishes at $20+6+6=$ **32**.

To finish a tile every two units, keep four loads in flight during the eight-unit wait and one tile in the MMA. That takes **five slots**. With 100 tiles the last MMA finishes at $8+100\times2=$ **208**.
:::
::::

::: callout
Coding lab · mbarrier rules and a producer-consumer ring

Track pending arrivals, outstanding bytes and parity for each barrier. Compare the default ring with a wrong producer parity, too few consumer arrivals and a wrong consumer parity. With four slots, run `simulate_pipeline(4, 4)` and then `simulate_pipeline(5, 4)` before trying the longer trace. Both runs should finish. Now pass `empty_count=2` to both calls, keeping one consumer arrival. Four tiles still finish. With five, the trace stops at `producer_k = consumer_k = 4`. Slot 0 still expects one more arrival before the producer can overwrite it.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part2.py -k ex08
```

::: mininote
Worked example · [Tracing missing bytes in an mbarrier wait](#ch07:p03){.withpage}
:::

The CPU simulator advances a barrier when both its pending arrival count and its outstanding byte count reach zero. Trace those counts before running each test.

### Problem 1 (easy) · Stage number and phase bit {#problem-1-easy-stage-number-and-phase-bit .unnumbered}

Implement `stage_and_phase(k, stages)`. For a four-stage ring starting at iteration zero, return `(slot, parity)` for iterations 11, 13 and 4. Explain why iterations 3 and 11 can use the same parity safely in a correctly synchronized ring.

### Problem 2 (easy) · How many stages fit in SMEM? {#problem-2-easy-how-many-stages-fit-in-smem .unnumbered}

A stage holds $128\times64$ and $256\times64$ BF16 input tiles. Both transfers signal one barrier. How many transaction bytes must it expect? After reserving 32,768 bytes for the epilogue, how many stages fit in 232,448 bytes?

Check with `max_stages(a_tile_bytes, b_tile_bytes, smem_limit=232448, reserve=32768)`.

### Problem 3 (medium) · Pending arrival count and tx-count of a full barrier {#problem-3-medium-pending-arrival-count-and-tx-count-of-a-full-barrier .unnumbered}

Start at phase 0 with one expected arrival. Process `arrive_expect_tx(16384)` followed by two calls to `complete_tx(8192)`. Record the phase bit after each event.

Implement `simulate_full_barrier(init_count, events)` using tokens `("arrive_expect_tx", n)`, `("complete_tx", n)` and `("arrive",)`.

### Problem 4 (medium) · When does `try_wait.parity` succeed? {#problem-4-medium-when-does-try_wait.parity-succeed .unnumbered}

Implement `wait_succeeds(current_phase, wait_parity)` for the current or immediately preceding phase. On a fresh barrier, test (a) parity 0 and (b) parity 1. After the first completion, test (c) parity 0 again. Give the three booleans and explain the producer's choice for an initially empty slot.

### Problem 5 (hard) · A deadlock or a premature read? {#problem-5-hard-find-the-bug-deadlock-and-race .unnumbered}

The function `simulate_pipeline(num_iters, stages, empty_count, consumer_arrivals, producer_parity_fix, consumer_parity_fix)` models one producer and one consumer sharing a circular buffer.
It returns `{"status": "ok" | "deadlock" | "race", ...}`.
For each of the four settings below, write the result and the **cause**.
Use $\text{num\_iters} = 16$, $\text{stages} = 4$.

1.  All defaults.

2.  The producer waits on the empty barrier with `parity = round & 1` (`producer_parity_fix=False`).

3.  `empty_count=2`, but each consumer arrives only once per slot (`consumer_arrivals=1`).

4.  The consumer waits on the full barrier with the opposite parity (`consumer_parity_fix=False`).

For each call predict `(status, producer_k, consumer_k)` and identify the first wait that blocks progress or admits a premature read. Compare your trace with the simulator.

### Problem 6 (hard) · Sizing the ring {#problem-6-hard-how-much-slower-is-the-pipeline-when-there-are-too-few-stages .unnumbered}

Loads take eight units and may run concurrently. MMAs take two units and run in sequence. A load can start as soon as its slot is free, after the previous tile in that slot finishes its MMA.

For six tiles, calculate the end time with two stages and with eight. For 100 tiles, find the smallest stage count that leaves no gaps between MMAs. Compare your prediction with `pipeline_total_time(num_tiles, stages, t_load, t_mma)` and `min_stages_to_hide_latency(t_load, t_mma)`.

### Practice problems {#practice-problems-7 .unnumbered}

1.  [Check the wait count for a four-stage pipeline](#ch07:p01){.withpage} ★★
2.  [Debug a tensor map at K = 4100](#ch07:p02){.withpage} ★★★
3.  [Account for the bytes missing from a barrier](#ch07:p03){.withpage} ★★★
4.  [Follow a parity error through two buffer rotations](#ch07:p04){.withpage} ★★★★
5.  [Choose a tile that leaves room for enough stages](#ch07:p05){.withpage} ★★★★
6.  [Allocate registers after a spill](#ch07:p06){.withpage} ★★★★
7.  [Size a persistent grid and its clusters](#ch07:p07){.withpage} ★★★★★
8.  [Convert copy throughput to bytes per SM](#ch07:p08){.withpage} ★★★

## ex09 · Blackwell Tensor Cores, quantization and tensor memory {#ex08-mxfp8-and-nvfp4-quantization-tmem-size-wgmma-vs-tcgen05}

::: mininote
[Chapter 9](#ch08) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch09) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex09_nvfp4_tmem.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex09_nvfp4_tmem.py)
:::

:::: practicelabel
Worked example 1 · E2M1 ties

You compress a weight of 10 with a shared scale of 2. Divide, round to a four-bit value and multiply back by 2. The restored weight is **8**. Why did the intermediate 5 round down? E2M1 has one sign bit, two exponent bits and one fraction bit. List its nonnegative values and round 2.4, 2.5, 5.0, 7.3, −0.2 and 0.75 to the nearest value. Break ties toward the code ending in zero.

::: solution
With the sign bit clear, the three remaining bits give eight codes. Exponent 00 gives zero and the subnormal 0.5. The other three exponents give the pairs (1, 1.5), (2, 3) and (4, 6).

| Input | Result | Reason |
|--:|--:|:--|
| 2.4 | 2 | Below the midpoint 2.5 |
| 2.5 | 2 | Code 100 wins the tie with 101 |
| 5.0 | 4 | Code 110 wins the tie with 111 |
| 7.3 | 6 | Saturation |
| −0.2 | −0 | Magnitude below 0.25, sign preserved |
| 0.75 | 1 | Code 010 wins the tie with 001 |

The last row is a tie that rounds **up**. Rounding toward zero would give 0.5.
:::
::::

:::: practicelabel
Worked example 2 · Two ways to store the block scale

Both blocks have maximum magnitude 10. Compare how closely MXFP4 and NVFP4 reproduce that value. Set the NVFP4 tensor scale to one. How many bits per element do MXFP8, MXFP4 and NVFP4 need, counting block scales?

::: solution
**MXFP4.** The largest E2M1 value is $6=1.5\times2^2$, so its exponent is 2. The UE8M0 scale is $2^{\lfloor\log_2 10\rfloor-2}=2$. Dividing 10 by 2 gives 5, which rounds to 4 in the first example. Multiplying by the scale gives **8**, an error of 2 (20%).

**NVFP4.** The ideal scale $10/6$ falls between 1 and 2, where UE4M3 values are spaced $1/8$ apart. The nearest is 1.625. Now $10/1.625$ exceeds 6, so the element saturates at 6. Multiplying by 1.625 gives **9.75**, an error of 0.25 (2.5%).

Each block stores one byte of scale. Sharing it among 32 elements adds 0.25 bits per element, giving **8.25** for MXFP8 and **4.25** for MXFP4. Sharing it among 16 gives **4.5** for NVFP4. These counts omit padding and the tensor scale.
:::
::::

:::: practicelabel
Worked example 3 · Allocating TMEM

A Blackwell SM has 128 TMEM lanes and 512 columns of four-byte cells. Find its capacity and the allocation for a $128\times192$ FP32 accumulator. How many buffers fit at widths 128 and 256 if the accumulators have all of TMEM?

::: solution
A column holds 128 FP32 values, or 512 bytes. The 512 columns give **262,144 bytes (256 KiB)** per SM.

The accumulator fills 192 columns. A non-exclusive `tcgen05.alloc` takes a power of two from 32 through 512, so it reserves **256 columns**. With `.exclusive`, multiples of 32 are legal and 192 fits exactly.

At width 128, **four** buffers fit. At width 256, **two** fit. The epilogue can drain one while the next MMA writes the other. If the kernel also keeps scales in TMEM, [budget for them first](#ch08:p01).
:::
::::

::: callout
Coding lab · E2M1, E4M3, and NVFP4 quantization

Implement nearest-even rounding and block quantization for groups of 16. Fix the tensor scale at one. Start with one 6 and fifteen zeros. Double every input and compare both outputs of `nvfp4_quantize_block`, the scale and the decoded array. Does the four-bit code for the largest value have to change?

For 6 and 12 the scale changes from 1 to 2. Both store the code for 6. Repeat with a maximum magnitude of 2,688. The scale already equals 448, so doubling the inputs leaves the decoded maximum at 2,688.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part2.py -k ex09
```

::: mininote
Worked example · [Fitting NVFP4 scales and accumulators into TMEM](#ch08:p01){.withpage}
:::

Use the CPU for all seven problems. Set the NVFP4 tensor scale to one throughout.

### Problem 1 (easy) · The E2M1 value grid and rounding {#problem-1-easy-the-e2m1-value-grid-and-rounding .unnumbered}

Implement `e2m1_grid()` and `quantize_e2m1(x)`. Generate the eight nonnegative values from exponent $e$ and fraction bit $m$. Use $m/2$ for $e=0$ and $(1+m/2)2^{e-1}$ otherwise.

Check the six inputs from the first example. Try the floating-point neighbors on either side of 2.5 too. Only the exact midpoint needs the tie rule.

### Problem 2 (easy) · The MXFP4 block scale factor (UE8M0) {#problem-2-easy-the-mxfp4-block-scale-factor-ue8m0 .unnumbered}

An MXFP4 block has 32 elements and one unsigned exponent byte (UE8M0). For a nonzero block the exponent is $\lfloor\log_2\mathrm{amax}\rfloor-2$, where `amax` is the largest magnitude. Use exponent zero for an all-zero block.

Implement `mx_scale_exponent(amax)` and `mxfp4_quantize_block(block)`. For a block with `amax = 10`, report the exponent, scale, restored maximum and absolute error.

### Problem 3 (medium) · NVFP4 with a UE4M3 scale factor and blocks of 16 {#problem-3-medium-nvfp4-with-a-ue4m3-scale-factor-and-blocks-of-16 .unnumbered}

For a block of 16 elements, round `amax / 6` to [UE4M3](#ch08:rules-for-choosing-a-scale) (bias 7, three fraction bits, maximum 448). What happens if the rounded scale is zero? Handle this case before dividing.

Implement `round_e4m3`, `nvfp4_block_scale`, `nvfp4_quantize_block` and `compare_mx_nvfp4`. Use the same values with maximum magnitude 10 for both quantizers to isolate the effect of the scale. Report the NVFP4 scale and restored maximum, then compare the two `amax_err` values.

### Problem 4 (medium) · Bits per element {#problem-4-medium-bits-per-element .unnumbered}

Implement `bits_per_element(elem_bits, block, scale_bits=8)`. Compare MXFP8 and MXFP4 (32 elements per scale) with NVFP4 (16). How much of the difference between the two FP4 formats comes from the element representation?

### Problem 5 (hard) · TMEM capacity {#problem-5-hard-size-the-tmem .unnumbered}

Implement `tmem_total_bytes()`, `tmem_alloc_columns(n)` and `max_acc_stages(n_tile)`. Use the non-exclusive allocation rule from the third example. Give the capacity per SM, the allocation for a $128\times192$ FP32 tile and the buffer counts for widths 128 and 256.

Why can the epilogue overlap with the next MMA when two buffers fit? Identify the dependency that would remain with a single buffer.

### Problem 6 (hard) · Accumulator registers {#problem-6-hard-wgmma-versus-tcgen05-concepts-and-register-pressure .unnumbered}

A Hopper warpgroup splits a $64\times256$ FP32 accumulator across 128 threads. Each element occupies one register. How many accumulator registers does each thread hold during the reduction? Where does a Blackwell `tcgen05` MMA keep that state? Exclude the registers used later by the epilogue.

Implement `accumulator_regs_per_thread_wgmma(m, n)`. In `wgmma_vs_tcgen05_facts()`, compare issuer, accumulator location, completion signal, A operand location, support for paired CTAs and maximum M per instruction.

### Problem 7 (hard) · When does doubling commute with quantization? {#problem-7-hard-coding-tensor-wide-nvfp4-quantization-and-error-properties .unnumbered}

Implement `quantize_nvfp4_tensor(x, block=16)` for a vector of complete blocks. Check that the length stays fixed, each restored value lies on its block’s scaled E2M1 grid and all-zero blocks stay zero.

For each nonzero block choose $6\times2^{-6}\le\mathrm{amax}\le1{,}344$. Verify that doubling the input doubles every restored value. Explain why the rounded scale doubles and the E2M1 codes stay fixed. Then find two counterexamples, one with a subnormal scale and one where the doubled scale saturates. For a small test, the first positive scale is $2^{-9}$. Try a block whose ideal scale is halfway between zero and this value. What does the tie rule do before doubling?

### Practice problems {#practice-problems-8 .unnumbered}

1.  [Fit NVFP4 accumulators and scales in TMEM](#ch08:p01){.withpage} ★★
2.  [Recover the rows missing after an epilogue change](#ch08:p02){.withpage} ★★★
3.  [Trace the accumulate flag for a long reduction](#ch08:p03){.withpage} ★★★
4.  [Compute multicast masks and arrival counts](#ch08:p04){.withpage} ★★★★
5.  [Locate the blocks that quantize to zero](#ch08:p05){.withpage} ★★★★
6.  [Choose compilation targets for B200 and B300](#ch08:p06){.withpage} ★★★★
7.  [Compare shared memory and barrier counts for one and two CTAs](#ch08:p07){.withpage} ★★★★★

## ex10 · What fusion saves in memory traffic {#ex10-hbm-traffic-of-kernel-fusion}

::: mininote
[Chapter 10](#ch10) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch10) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex10_fusion_traffic.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex10_fusion_traffic.py)
:::

:::: practicelabel
Worked example 1 · Keeping the residual

Start with the two results the caller needs. In this FP32 check, the two inputs supply different parts of the [five-number row](#rmsnorm-start). The next layer needs the sum `h` even after this layer has used it to compute `y`.

``` {.python}
import numpy as np
from exercises.solutions.ex10_fusion_traffic import (
    rmsnorm_residual_eager, rmsnorm_residual_fused,
)

x = np.array([[3, 0, 0, 0, 0]], dtype=np.float32)
r = np.array([[0, 0, 0, 0, 4]], dtype=np.float32)
w = np.ones(5, dtype=np.float32)
for run in (rmsnorm_residual_eager, rmsnorm_residual_fused):
    y, h, nbytes = run(x, r, w)
    print(y, h, nbytes)
```

Both calls give `h = [[3,0,0,0,4]]`. Divide by $\sqrt{25/5+10^{-6}}$ and multiply by the unit weights to get `y` close to `[[1.34164,0,0,0,1.78885]]`. The byte counter drops from 188 to 100. Which reads and writes disappeared?

For $M=D=8{,}192$ in BF16, form the residual sum $h=x+r$, find the mean square of each row, normalize the row and multiply by the weights. Return both $h$ and the weighted output $y$. Compare four kernels with one fused kernel at an assumed copy rate of 6.4 TB/s.

::: solution
Count each tensor once per read or write, including the $M$ row statistics and $D$ weights. Treat all transfers as BF16 and ignore cache hits between kernels.

| Kernel | Reads | Writes | Elements |
|:--|:--|:--|--:|
| Add | $x,r$ | $h$ | $3MD$ |
| Mean square | $h$ | $ms$ | $MD+M$ |
| Normalize | $h,ms$ | $n$ | $2MD+M$ |
| Scale | $n,w$ | $y$ | $2MD+D$ |

For the FP32 check, substitute $M=1$, $D=5$. The four rows of the table cost 15, 6, 11 and 15 transfers. That makes $47\times4=188$ bytes. The fused call reads three five-element arrays and writes two, or $25\times4=100$ bytes. Dropping the store of `h` would save 20 more bytes and break the caller.

At two bytes per element, $8MD+2M+D$ elements cost **1,073,790,976 bytes**. Fusion keeps the row statistics and normalized values on chip. The kernel still writes $h$ for the next residual connection. Reading $x,r,w$ and writing $y,h$ costs **536,887,296 bytes** ($4MD+D$ elements).

Dividing by the copy rate gives **167.8 µs** and **83.9 µs**. The predicted **2.00×** assumes both versions sustain that rate. It counts one read of each input in the fused version. [Problem 6](#problem-6-hard-find-the-bug-when-a-row-does-not-fit-in-registers) repeats the calculation for a kernel that must reread the sum. For a version that materializes FP32 casts, [count those separately](#ch10:p01).
:::
::::

:::: practicelabel
Worked example 2 · Fusing a bias into GEMM

An $8192^3$ BF16 GEMM writes its output, then a second kernel adds a bias. Estimate the time saved by folding the addition into the GEMM epilogue. Assume 2,250 TFLOP/s, a copy rate of 6.4 TB/s and negligible bias-vector traffic.

::: solution
The GEMM does $2\times8192^3$ FLOP and moves three BF16 matrices. Its intensity is $8192/3\approx2{,}731$ FLOP/B, well above the vendor ridge of $2{,}250/8=281.25$ FLOP/B. At peak compute it takes **488.7 µs**.

The separate kernel reads and rewrites one matrix, moving $2\times8192^2\times2$ bytes in **41.9 µs**. If the GEMM takes the same time after fusion, we save 41.9 µs out of $488.7+41.9=530.6$ µs, or **7.9%**.

The same byte saving matters less for a slower GEMM. If the kernel sustains 1,800 TFLOP/s, the multiply takes 610.8 µs and fusion saves **6.4%**. At the full 2,250 TFLOP/s and 8 TB/s, the add takes 33.6 µs. The percentage stays at 6.4% because both rates scaled by the same factor.
:::
::::

:::: practicelabel
Worked example 3 · One token at a time

Repeat the residual RMSNorm estimate with $M=1$, $D=4{,}096$ and 5 µs of exposed overhead per launch.

::: solution
The four kernels move 73,732 bytes and the fused kernel moves 40,960. At 6.4 TB/s the difference accounts for just **0.005 µs**. Skipping three launches saves **15 µs**.

The estimate drops from about **20 µs** to **5 µs**. A single row is unlikely to saturate HBM. Time the two versions again under CUDA Graph replay to see how much of the gap survives when host submission costs fall.
:::
::::

::: callout
Coding lab · Instrumenting RMSNorm

Compare both arrays returned by `rmsnorm_residual_eager` and `rmsnorm_residual_fused`, including the residual sum `h`. Then compare the byte counts. The `Hbm` counter charges each array’s `nbytes`. A length-$D$ weight vector loaded once costs $D$ elements even if NumPy broadcasts it across every row. Materializing the broadcast before the load changes that count.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part2.py -k ex10
```

::: mininote
Worked example · [Counting the traffic from a single cast in RMSNorm](#ch10:p01){.withpage}
:::

Count logical tensor transfers. Use BF16 (2 bytes) unless specified. For large copies, assume 80% of the 8 TB/s peak, or 6.4 TB/s. Use decimal TB/s throughout.

### Problem 1 (easy) · Bytes moved by RMSNorm with a residual {#problem-1-easy-bytes-moved-by-rmsnorm-with-a-residual .unnumbered}

Compute `h = x + r`, `ms = mean(h * h, axis=1, keepdims=True)`, `n = h * rsqrt(ms + eps)` and `y = n * w`. Return both `y` and `h`. Treat the square and mean as one operation.

Implement `chain_elems` and `chain_bytes` for `"rmsnorm"`. At $M=D=8192$, give the elements transferred, bytes and byte ratio for the four-kernel and fused versions. Count the weight vector once per invocation.

### Problem 2 (easy) · Expected time and speedup {#problem-2-easy-expected-time-and-speedup .unnumbered}

Use `predicted_time_us` and `predicted_speedup` to compare the two versions at 80% and 100% of the 8 TB/s peak. Verify that `bw_tbps=8, eff=0.8` matches `bw_tbps=6.4, eff=1.0`. Which results depend on the rate?

### Problem 3 (medium) · Three other chains {#problem-3-medium-three-other-chains .unnumbered}

Extend `chain_elems` to the three chains below. Derive the unfused and fused counts, then compute the large-tensor speedups at equal bandwidth.

- **RoPE.** Compute `xr = rotate_half(x)`, `a = x * cos`, `b = xr * sin` and `a + b` in separate kernels. Both coefficient tables have shape $M\times D$.
- **SwiGLU.** Compute `sigmoid(g)`, multiply by `g`, then multiply by `u`. Both inputs have shape $M\times D$. Here $D$ denotes the feed-forward width called $F$ in Chapter 10.
- **AdaLN.** Compute two LayerNorm statistics per row, normalize, then apply `n * (1 + scale) + shift` in one more kernel. Each conditioning vector has length $D$.

For RoPE, trace both reads of `x` and the write and read of each intermediate. The count should fall from $11MD$ to $4MD$.

### Problem 4 (medium) · A compute-bound GEMM {#problem-4-medium-when-fusion-does-not-help-a-compute-bound-gemm .unnumbered}

For $M=N=K=8192$, count $2MNK$ FLOP and $2(MK+KN+MN)$ bytes. Use `roofline_bound`, `kernel_time` and `epilogue_fusion_gain`.

(a) Find the intensity and ridge using 2,250 TFLOP/s and 8 TB/s. Which resource limits the GEMM?

(b) A separate bias add reads and writes $MN$ BF16 elements at 6.4 TB/s. Estimate the percentage of total time saved if the fused epilogue leaves GEMM time unchanged.

(c) Repeat the roofline calculation with 1,800 TFLOP/s and 6.4 TB/s. Explain why the ridge stays fixed even though both times change.

### Problem 5 (hard) · Launch costs in decode {#problem-5-hard-launch-bound-a-small-tensor .unnumbered}

Use `chain_time_us` for residual RMSNorm on one row of 4,096 elements. Add 5 µs per launch to the transfer time at 6.4 TB/s (`bw_tbps=8, eff=0.8`). Compare four launches with one. Why is the predicted speedup close to four when the large-tensor estimate is two?

### Problem 6 (hard) · A row that spills out of the register budget {#problem-6-hard-find-the-bug-when-a-row-does-not-fit-in-registers .unnumbered}

Reserve 64 KiB per CTA exclusively for one FP32 row. Use `row_fits_in_regs(d)` to find the largest $D$ that fits.

For $M=8192$ and $D=32768$, suppose the kernel writes the residual sum $h$ in BF16 and rereads it after the reduction. Implement `rmsnorm_fused_elems(m, d, row_fits)`. Which term changes in $4MD+D$? Compare the revised transfer count with the four-kernel baseline.

### Problem 7 (hard) · Instrument the kernel to count bytes {#problem-7-hard-coding-count-the-traffic-with-a-counter .unnumbered}

Implement `rmsnorm_residual_eager(x, r, w)` and `rmsnorm_residual_fused(x, r, w)` with `Hbm.load` and `Hbm.store`. Return `(y, h, bytes)`. Count only transfers through these calls.

Use FP32 and compare both arrays against a NumPy reference. Verify the counts $4(8MD+2M+D)$ and $4(4MD+D)$ in bytes.

### Practice problems {#practice-problems-9 .unnumbered}

Use the stated launch overhead and efficiency for these estimates. The profiler excerpts are illustrative.

1.  [Account for a cast in RMSNorm](#ch10:p01){.withpage} ★★
2.  [Choose between expanding and looking up RoPE coefficients](#ch10:p02){.withpage} ★★
3.  [Find when launch time stops dominating decode](#ch10:p03){.withpage} ★★★
4.  [Catch two bugs in a row reduction](#ch10:p04){.withpage} ★★★
5.  [Fit shape buckets under an eight-compile limit](#ch10:p05){.withpage} ★★★
6.  [Catch two backward errors with `gradcheck`](#ch10:p06){.withpage} ★★★★
7.  [Write a two-pass kernel for a 32,768-element row](#ch10:p07){.withpage} ★★★★

## ex11 · Online softmax and FlashAttention {#ex09-online-softmax-and-flashattention}

::: mininote
[Chapter 11](#ch09) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch11) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex11_online_softmax.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex11_online_softmax.py)
:::

::: callout
Coding lab · `streaming_attention(Q, K, V, block, causal)`

One query gives an output of about 3.3845. How can you get the same value without storing the probabilities? Use a single feature, so the scale is one. Multiply the query by each key, mask future positions if causal, take a softmax across the visible keys and weight the values by those probabilities.

For this first call all four keys are visible. Subtract the largest score, 4, before exponentiating. The weights are $[e^{-4},e^{-2},1,1]$ before division by their sum. The last two values, 3 and 4, carry most of the weight.

``` {.python}
import numpy as np
from exercises.solutions.ex11_online_softmax import streaming_attention

Q = np.array([[1.]])
K = np.array([[0.], [2.], [4.], [4.]])
V = np.array([[1.], [2.], [3.], [4.]])
for block in (4, 2, 3):
    print(block, streaming_attention(Q, K, V, block).item())
```

All three give about 3.3845. A block of four checks a single tile. Two forces a change of maximum between tiles, and three leaves just one key for the last tile. The CPU exercise reads keys from left to right and updates the maximum immediately. The [Chapter 11 trace](#path-attention-test) also tests a delayed update and walks from the causal edge toward key zero.

To see the mask do work, keep K and V and call `streaming_attention(np.ones((2, 1)), K, V, 2, causal=True)`. Align the two queries with keys 2 and 3. The first loses the final value 4 and gives 2.85094. The second still gives 3.38448.
:::

:::: practicelabel
Worked example 1 · Updating the softmax denominator

Read `[2, 5, 3, 7, 1, 4]` three scores at a time. After each tile, give the maximum $m$ so far and the sum $\ell=\sum e^{x-m}$ over all scores seen.

::: solution
The first tile gives $m=5$ and $\ell=e^{-3}+1+e^{-2}\approx$ **1.18512**. Subtracting the maximum keeps every exponential at or below one.

The next score raises the maximum from 5 to 7. For every earlier score $x$, we now need $e^{x-7}=e^{x-5}e^{-2}$. Multiply the old sum by $e^{-2}$ once, then add the new tile’s three terms.

$$\ell=e^{-2}(e^{-3}+1+e^{-2})+1+e^{-6}+e^{-3}\approx1.21265.$$

Expand the parentheses to recover the six terms you would get by subtracting 7 from every score at the outset.
:::
::::

:::: practicelabel
Worked example 2 · Updating the weighted sum

Take scores `[0, 2 | 4, 4]` and scalar values `[1, 2 | 3, 4]`. The bar separates tiles. Track $(m,\ell,O)$ with $O$ the unnormalized weighted sum (called $U$ in the Chapter 11 trace). What is the final output?

::: solution
After the first tile, $m=2$, $\ell=e^{-2}+1$ and $O=e^{-2}+2$. The second tile raises $m$ to 4. Each old weight appears in both sums, so multiply both by $\alpha=e^{-2}$.

$$\ell=\alpha(e^{-2}+1)+2,\qquad O=\alpha(e^{-2}+2)+3+4.$$

Both new scores equal the maximum. Each contributes 1 to the denominator and its full value (3 or 4) to the numerator. Divide once at the end to get $O/\ell=7.288986/2.153651\approx$ **3.3845**.
:::
::::

:::: practicelabel
Worked example 3 · Skipping entire tiles

With 1,024 tokens and $128\times128$ tiles, what fraction of the score grid must a causal kernel visit?

::: solution
There are eight tiles per axis. The first query tile sees only the first key tile. Each subsequent query tile sees one more, giving $1+2+\cdots+8=$ **36 of 64 tiles (56.25%)**.

The 28 tiles strictly above the diagonal can be skipped. The eight diagonal tiles still need a mask within the tile. With $t$ tiles per axis the fraction visited is $(t+1)/(2t)$, which approaches one half.
:::
::::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part2.py -k ex11
```

::: mininote
Worked example · [Finding a log-base error in split-KV attention](#ch09:p04){.withpage}
:::

Use NumPy on the CPU. The dense reference materializes the score and probability matrices. Your streaming version should keep only the current tile and the running state for each query.

### Problem 1 (easy) · Running maximum and sum for each tile {#problem-1-easy-hand-calculation-of-m-l-for-each-tile .unnumbered}

Implement `online_stats(scores, tile)`. Return one $(m,\ell)$ pair per tile. Use the first example to check both pairs, then recompute the final pair from the entire vector. Does changing the tile size change the final pair beyond rounding error?

### Problem 2 (medium) · Implement streaming attention {#problem-2-medium-implement-streaming-attention .unnumbered}

Implement `streaming_attention(Q, K, V, block=16, causal=False)`. Support a causal mask and a short final tile. For rectangular attention align the final query with the final key. Return zero for rows that can see no keys. Compare with `naive_attention` in FP64 and require maximum absolute error below `1e-9`.

An empty prefix has $m=-\infty$. Avoid subtracting two negative infinities. Keep masked weights at zero and divide only after processing the last tile.

### Problem 3 (medium) · Two tiles with scalar values {#problem-3-medium-hand-calculation-over-two-tiles-with-scalar-v .unnumbered}

Implement `hand_two_tile_output()` for the second example. Write both triples in powers of $e$, then compare $O/\ell$ with a dot product of the four softmax probabilities and `[1, 2, 3, 4]`.

### Problem 4 (hard) · Three ways to break the update {#problem-4-hard-find-the-bug-three-wrong-versions .unnumbered}

Run `streaming_attention` with `bug` set to `"no_rescale_O"`, `"no_rescale_l"` and `"no_max"`. Identify the missing operation in each. Record whether all outputs are finite and whether the maximum absolute error exceeds `1e-3`.

Start with one tile. Then use `[0, 2 | 4, 4]` and `[1, 2 | 3, 4]` with `block=2`. A result of 4.24179 exceeds every value in the input. Which old sum stayed too large? The other rescaling bug gives 2.32479, inside the allowed range. Compare with the dense answer to catch it. Finally scale Q by 30 and K by 20 and choose a positive score large enough to overflow the unshifted exponential. Explain why the correct implementation stays finite.

### Problem 5 (medium) · Tiles that a causal mask skips {#problem-5-medium-tiles-that-a-causal-mask-skips .unnumbered}

Implement `causal_tiles(n, br, bc)`. A key tile contributes if its first column is at or before the query tile’s last row. Derive the count for a $t\times t$ grid.

Check the third example, then keep $n=1024$ and use 64 rows by 32 columns. Now the first query tile reaches two key tiles and the last reaches 32. The sum $2+4+\cdots+32$ gives **272 tiles**.

### Problem 6 (hard) · Storage and recomputation in backward {#problem-6-hard-memory-and-flop-that-the-backward-pass-saves .unnumbered}

Use a batch of size one with 32 heads, $n=16{,}384$ and $d=128$. Both methods save Q, K, V and O in BF16. Dense attention also saves the BF16 probability matrix. FlashAttention saves one FP32 logsumexp per query row per head in its place.

Use `backward_saved_bytes` to compare totals in bytes and GiB. Then use `attention_flops` to count matmul work per head. Backward recomputes $QK^\mathsf{T}$ before evaluating four gradient products. What is the backward/forward ratio? For causal attention use half the dense FLOPs as a large-$n$ estimate. Why can a tiled kernel do more work?

### Problem 7 (hard) · Recompute P from the logsumexp {#problem-7-hard-recompute-p-from-the-logsumexp .unnumbered}

For a score matrix with at least one finite score per row, save $L=m+\log\ell$ for each row with `row_logsumexp(S)`. Recompute one score tile and use `recompute_P(S_tile, L)` to recover $\exp(S-L)$. Check against the corresponding slice of dense softmax in FP64 to within `1e-12`. Why would using the logsumexp of just that tile give a different answer?

For the four scores in Worked example 2, $L\approx4.767165$. Each of the last two keys gets $e^{4-L}\approx0.464328$. With an upstream derivative of 1, each corresponding value gradient is also 0.464328. Using only that tile would give each 0.5, leaving no probability for the earlier keys.

### Practice problems {#practice-problems-10 .unnumbered}

These profiles and bug reports are teaching examples. You can work through them on paper.

1.  [Interpret 93% DRAM and 21% SM throughput](#ch09:p01){.withpage} ★★
2.  [Find the missing rescale on long sequences](#ch09:p02){.withpage} ★★★
3.  [Count tiles for a sliding window with a sink](#ch09:p03){.withpage} ★★★
4.  [Match the logarithm bases in split-KV](#ch09:p04){.withpage} ★★★
5.  [Estimate the cost of exponentials at head dimension 64](#ch09:p05){.withpage} ★★★★
6.  [Handle empty rows in a causal mask](#ch09:p06){.withpage} ★★★★
7.  [Budget one training layer at 32k context](#ch09:p07){.withpage} ★★★★★

## ex12 · CuTe Python layouts, memory budgets and profiler reports {#ex13-cute-dsl-in-python-layouts-swizzle-banks-and-smem-budget}

::: mininote
[Chapter 12](#ch13) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch12) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex12_cute_dsl_python.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex12_cute_dsl_python.py)
:::

:::: practicelabel
Worked example 1 · From a linear index to an offset

You want `out[13]` to receive the value read from a $4\times8$ input tile by thread 13. Each thread evaluates its ID in the input layout, reads one FP32 word and stores it at its own index in a flat output. If the input holds `0,1,…,31` in physical order, should thread 13 write 13? Find the offset of index 13 in `(4,8):(8,1)`, index 5 in `((2,2),8):((1,16),2)` and index 229 in `(32,32):(32,1)`. What strides does `make_layout((4, 8))` supply by default?

::: solution
In [colex order](#ch05) the first coordinate changes fastest. Divide by the size of each mode, keep the remainder as its coordinate and pass the quotient to the next mode. Then apply the strides.

- $13=1+4\times3$ gives $(1,3)$ and offset $1\times8+3=$ **11**.
- The first mode of `((2,2),8)` has size four. Splitting 5 gives remainder 1 and quotient 1. Split the remainder again to get `((1,0),1)` and offset $1+0\times16+1\times2=$ **3**.
- $229=5+32\times7$ gives $(5,7)$ and offset $5\times32+7=$ **167**.

The first layout therefore makes thread 13 write 11, from byte offset 44. The default compact strides are **(1, 4)**. With these strides, index 13 would map to offset 13.
:::
::::

:::: practicelabel
Worked example 2 · Swizzling a column read

Apply `S<5,0,5>` to FP32 word 167. Then let lane $r$ read word $32r$ in column zero. Compare the largest number of distinct words per bank with no swizzle, `S<5,0,5>` and `S<5,0,6>`.

::: solution
Word 167 has 5 in bits 5–9. XOR that field into bits 0–4 to get `167 ^ 5 = 162`.

Bank selection uses the low five bits of the word index. For $32r$ they start at zero, so all **32** distinct words land in bank zero. With `S<5,0,5>`, those bits become $r$ and each bank gets **one** word. With `S<5,0,6>`, the source starts one bit higher. Lanes 0 and 1 both select bank 0, lanes 2 and 3 select bank 1, and so on. The bank index is `r >> 1`, giving **two** words per occupied bank.
:::
::::

:::: practicelabel
Worked example 3 · Why K4 fits one more stage

Compare K2a and K4 with a $128\times128\times64$ FP16 tile. Both target one CTA per SM. K2a stages 16 KiB of output and uses 128 barrier bytes. K4 has no TMA store and uses 256 barrier bytes. Use each kernel’s stage selection rule to find how many input stages fit. Then count the shared memory each kernel actually allocates and the FLOP per byte of input.

::: solution
One stage holds two $128\times64$ FP16 tiles, or **32,768 bytes**. The two kernels use different [stage rules](#ch13:gemm-stages) under the same 232,448-byte limit.

**K2a** sets aside $2(1{,}024+16{,}384)$ bytes when choosing the depth. The remaining 197,632 bytes fit **six stages**. The actual allocation is $128+16{,}384+6\times32{,}768=$ **213,120 bytes**. Include the driver’s 1,024 bytes per CTA when comparing against 233,472 bytes per SM. Only one CTA fits.

**K4** sets aside 1,024 helper bytes once. The remaining 231,424 bytes fit **seven stages**. The actual allocation is $256+7\times32{,}768=$ **229,632 bytes**. Both kernels do 2,097,152 FLOP per 32,768 bytes of input, or **64 FLOP/B**.
:::
::::

::: callout
Coding lab · Reproducing the layout and stage counts

For K2a, use `stage_cap_range(6, 32768, 16384)` to find the smallest capacity that permits six stages. Pass the lower endpoint to `auto_stages(32768, 16384, cap=231424)`, then reduce it by one byte. The helper allowance plus six stages costs exactly $34{,}816+196{,}608=231{,}424$ bytes. If both runs still give six, check whether you used the actual barrier allocation where the stage selection rule sets aside helper space.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_part2.py -k ex12
python3 -m pytest -q exercises/test_practice_ch12.py
```

::: mininote
For more problems, see [`exercises/problems/ex12_extra_practice.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex12_extra_practice.md) and [`exercises/solutions/ex12_extra_solutions.md`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex12_extra_solutions.md). Run `python3 -m pytest -q exercises/test_practice_ch12_extra.py`.
:::

::: mininote
Worked example · [Counting TMEM columns](#ch13:p08){.withpage}
:::

Run the layout and timing models on a CPU. The linked practice problems use [`exercises/solutions/practice_ch12.py`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/practice_ch12.py).

### Problem 1 (easy) · Index to offset in a layout {#problem-1-easy-index-to-offset-in-a-layout .unnumbered}

Implement `idx2off(idx, shape, stride)` and `compact_colex_stride(shape)`. Reproduce the three offsets and the default strides from the first example. Verify that the two layouts of shape `(4,8)` assign different offsets to the same coordinate.

### Problem 2 (easy) · make_swizzle(B,M,S) and banks {#problem-2-easy-make_swizzlebms-and-banks .unnumbered}

For $S\ge0$, form `mask = ((1 << B) - 1) << (M + S)` and return `x ^ ((x & mask) >> S)`. Implement `swizzle(b, m, s, x)` and `column_read_ways(b, m, s)`. Reproduce the result for word 167 and all three bank counts from the second example.

### Problem 3 (medium) · local_tile, zipped_divide, and composition {#problem-3-medium-local_tile-zipped_divide-and-composition .unnumbered}

Start with `(32,32):(32,1)`. For `local_tile(mIn, (16,16), (1,0))`, find the starting offset, tile layout and corresponding `zipped_divide` layout. Use `local_tile_2d`.

For K7, compose the base layout with `(8,4):(4,1)`. Does `(8,4):(128,32)` give the same offsets? Verify $A(B(c))$ at all 32 coordinates with `compose_offsets` and `layout_offsets`.

### Problem 4 (medium) · GEMM SMEM budget and stage count {#problem-4-medium-gemm-smem-budget-and-stage-count .unnumbered}

Use the tile and buffers from the third example. Implement both stage counts under a 232,448-byte per-CTA limit.

- For K2a, subtract twice the sum of 1,024 helper bytes and the output storage.
- For K4, divide capacity by target occupancy first. At one CTA per SM with no TMA store, subtract 1,024 helper bytes once.

Report the bytes the CTA actually allocates, including barriers. Then add the driver’s 1,024 bytes per CTA and find how many CTAs fit in the SM’s 233,472 bytes. Finally, compute the FLOP per byte of input for one K tile.

Use `stage_bytes`, `auto_stages`, `persistent_stages`, `smem_total`, `ctas_per_sm_smem` and `smem_flop_per_byte`.

### Problem 5 (medium) · TMEM allocated columns {#problem-5-medium-tmem-allocated-columns .unnumbered}

Implement `tmem_alloc_columns(cols)` for non-exclusive allocations. Round up to a power of two from 32 through 512. Test 1, 32, 33, 128, 192, 256 and 512. Reject 513 with `ValueError`.

### Problem 6 (hard) · Placing kernels on a roofline {#problem-6-hard-b300-measured-points-on-the-roofline .unnumbered}

Build `kernel_table()` with the following example durations. Give the arithmetic intensity and throughput for each row, using `pct(x, roof)` for percentages. Then halve K1’s duration. Does the implied bandwidth still fit under the HBM peak?

- **K1.** Add two $4096^2$ FP32 arrays in 40 µs. Count both inputs and one output. What fraction of 6,400 GB/s does this reach? What time would that rate predict?
- **K2a, K2b and K4.** Three implementations of the same $4096^3$ FP16 GEMM take 120, 100 and 200 µs respectively. Count both inputs and one output. Compare with the dense peak of 2,250 TFLOP/s and with an assumed sustained rate of 1,800 TFLOP/s.
- **K5b.** The same dimensions take 32 µs with FP4 inputs and E8M0 scales. Count 8 MiB for each input, 32 MiB for the output and 2 MiB for the scales. Compare with 13,500 TFLOP/s.
- **K6.** For attention with $(B,H,S,D)=(4,8,1024,64)$, use $4BHS^2D$ FLOP, 16 MiB and 64 µs.

### Problem 7 (hard) · Reusing a static layout {#problem-7-hard-coding-a-static-layout-bug-model-and-the-cost-of-conversion .unnumbered}

Set `xs = [10, 11, 12, 13, 14]`. Compare `compile_static_add_one(3)(xs)` with `compile_dynamic_add_one()(xs)`. The first call builds the function and the second supplies its data. The static result ends in `[13, 14]` where the dynamic result ends in `[14, 15]`. Which assumption made at compile time no longer holds?

If `from_dlpack` takes 2–3 µs per tensor, use `dlpack_overhead_pct` to express three conversions as a percentage of K1’s 40 µs. Under what conditions can you reuse the converted views?

### Problem 8 (hard) · Classifying profiler reports {#problem-8-hard-an-ncu-classification-function .unnumbered}

Implement `triage(report)`. Apply the first rule that matches.

1. Below 5 µs, return `"launch"`.
2. For fewer than 148 CTAs with both SM and memory throughput below 40% of peak, return `"underfilled"`.
3. If memory exceeds SM throughput by more than five percentage points, return `"dram"` when DRAM is at least as busy as L1, otherwise `"l1tex"`.
4. Return `"compute"` for the remaining cases.

Classify `CASE_K2A`, `CASE_K4` and `CASE_K6`. Change K2a’s `duration_us` to 3 and check the order of the rules. Treat each label as a hypothesis. Which additional measurement would you use to test it?

### Practice problems {#practice-problems-11 .unnumbered}

1.  [Trace a K1 load into PTX](#ch13:p01){.withpage} ★★
2.  [Match a profiler report to a kernel](#ch13:p02){.withpage} ★★
3.  [Recover a shared memory layout from PTX](#ch13:p03){.withpage} ★★★
4.  [Find the missing proxy fence](#ch13:p04){.withpage} ★★
5.  [Count stages and expected bytes for two CTAs](#ch13:p05){.withpage} ★★★
6.  [Test a bottleneck hypothesis for K4](#ch13:p06){.withpage} ★★★
7.  [Explain why an attention grid leaves SMs idle](#ch13:p07){.withpage} ★★
8.  [Count TMEM columns](#ch13:p08){.withpage} ★★
9.  [Trace the K7 swizzle](#ch13:p09){.withpage} ★★
10.  [Estimate the cost of converting a static layout](#ch13:p10){.withpage} ★★

**Sixteen more layout and pipeline problems**

The [solutions](#solution-extra-1) follow Extra 16. Run `python3 -m pytest -q exercises/test_practice_ch12_extra.py` to check your calculations.

### Extra 1 · ★ Size and cosize {#extra-1-drill-make_layout-size-and-cosize-on-a-2x4-tile .unnumbered}

For `A = cute.make_layout((2, 4), stride=(4, 1))`, find `size(A)` and `cosize(A)`. Are any offsets unused? Find the offset of coordinate (1, 2), then the colex coordinate and offset of linear index 3.

### Extra 2 · ★ Coalescing a layout with gaps {#extra-2-drill-coalesce-a-2x4-layout-with-a-gap .unnumbered}

Coalesce `B = cute.make_layout((2, 4), stride=(2, 4))`. Compare the original and coalesced offsets for all eight indices. Give the new `size` and `cosize`. Do the gaps disappear? Show both calculations for index 6.

### Extra 3 · ★ Composing with a tiler {#extra-3-drill-composition-with-a-tiler .unnumbered}

Let `A = (2,4):(1,2)` and `T = 4:2`. For $c=0,1,2,3$, list $T(c)$ and $R(c)=A(T(c))$. Give R’s shape, stride and size. Which coordinate of A does the last index of R select?

### Extra 4 · ★ Selecting a local tile {#extra-4-drill-local_tile-on-a-4x8-row-major-tensor .unnumbered}

An FP16 tensor G has layout `(4,8):(8,1)`. Call `cute.local_tile(G, (2, 4), (1, 1))`. Give its starting offset, layout and eight offsets relative to G in colex order. How many tiles fit? Find the strides of the tile-count modes in `cute.zipped_divide(G, (2, 4))`.

### Extra 5 · ★ Swizzling eight offsets {#extra-5-drill-make_swizzle-on-eight-offsets .unnumbered}

Apply `cute.make_swizzle(1, 0, 2)` to offsets 0 through 7. The rule `x ^ ((x & 4) >> 2)` flips bit 0 when bit 2 is set. List the results. Which offsets stay fixed? Apply the same swizzle again and explain what happens.

### Extra 6 · ★★ Swizzling an FP32 column {#extra-6-mixed-layout-plus-swizzle-on-an-8x8-fp32-tile .unnumbered}

Eight threads read column zero of `L = (8,8):(8,1)`, one row per thread. Compare L with `cute.make_composed_layout(S, 0, L)` for `S = cute.make_swizzle(3, 0, 3)`.

For each layout, list the word offsets and map each word to `word % 32`. Count distinct words in each bank. Use the largest count as your estimate of the number of wavefronts. Show how the composed layout maps (3, 0).

### Extra 7 · ★★ Which thread owns an element? {#extra-7-tv-layout-which-thread-holds-a-tile-element .unnumbered}

A column-major $4\times4$ tile has index $r+4c$. Its thread-value layout is `((2,2),(2,2)):((1,8),(4,2))`. Split both thread and value indices into two coordinates using remainder and quotient by two.

Which thread and value own (1, 2)? List thread 0’s four coordinates in value order. Do the 16 pairs cover every tile element exactly once?

### Extra 8 · ★★ Shared memory for a BF16 GEMM {#extra-8-budget-stages-and-smem-for-a-128x256x64-bf16-tile .unnumbered}

A CTA computes a $128\times256\times64$ BF16 tile. Each stage holds A and B. The epilogue uses two $128\times32$ FP16 buffers for TMA stores. One FP32 accumulator occupies 256 TMEM columns.

Use the K2a stage rule from the third example. For the actual allocation, count 16 bytes per stage, 16 per accumulator buffer and 16 for the TMEM handle, then round that combined region up to 128 bytes.

Find the A and B bytes per stage, stage count and total shared memory. How many CTAs fit if you consider shared memory alone (233,472 bytes per SM, including 1,024 driver bytes per CTA)? Repeat for TMEM alone (512 columns per SM).

### Extra 9 · ★★ Double-buffered accumulators {#extra-9-budget-tmem-columns-for-a-double-buffered-accumulator .unnumbered}

Allocate both $128\times N$ FP32 buffers in one non-exclusive TMEM request. For $N=64,96,160,224,320$, give the columns required, columns allocated and CTAs per SM from TMEM alone. Which request exceeds the 512-column limit?

### Extra 10 · ★★★ Which counts belong at compile time? {#extra-10-compile-time-vs-runtime-which-numbers-are-constexpr .unnumbered}

Each stage holds two $128\times64$ FP16 inputs. Use the Extra 8 stage rule with no C buffer. The kernel uses the stage count as a `cutlass.Constexpr` to size a shared array.

Find the stage count. Why must the kernel know it when compiling? The host now calls the kernel with K equal to 4,096, 1,000, 4,096 and 64 in that order. Give `ceil_div(K, 64)` for each call. Compare the number of compiled variants with a compile-time loop count and a runtime count, keeping all other specialization keys fixed.

### Extra 11 · ★★★ A wrong row stride {#extra-11-repair-a-wrong-stride-in-a-64x8-tile .unnumbered}

The intended budget is 1,024 bytes for a compact $64\times8$ FP16 tile. The allocator below sizes its buffer from the supplied layout. Compare `size` and `cosize` in elements and bytes for the intended stride `(8,1)` and the stride below. Which offset does the last element use? Fix the layout.

``` text
tile = cute.make_layout((64, 8), stride=(64, 1))         # wrong row stride
sTile = smem.allocate_tensor(cutlass.Float16, tile, 128)
```

### Extra 12 · ★★★ A missing partial tile {#extra-12-repair-a-static-tile-count-that-drops-the-last-tile .unnumbered}

A tensor has 100 rows and 64 columns. The kernel handles $64\times64$ tiles. How many rows does this launch cover? Give the correct tile count and the valid rows in the last tile. Fix the launch with `ceil_div` and explain how to guard the last tile’s accesses.

``` text
num_row_tiles = M // 64  # drops the last partial tile
```

### Extra 13 · ★★★ A short transaction count {#extra-13-repair-an-expect_tx-byte-count-for-an-a-and-b-stage .unnumbered}

One CTA loads BF16 tiles A ($128\times64$) and B ($192\times64$) with TMA. They share a barrier. Calculate the bytes for each tile and the whole stage. What can happen if A completes first under the count below? Correct the count for `atom_thr_size = 1`.

``` text
a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
self.num_tma_load_bytes = a_copy_size * atom_thr_size     # misses B bytes
```

### Extra 14 · ★★★ Publishing a buffer to TMA {#extra-14-repair-a-missing-fence-before-a-tma-store .unnumbered}

The epilogue writes FP16 values into shared memory. Warp zero then issues a TMA store.

``` text
cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
pipeline.sync(barrier_id=1)
if warp_idx == 0:
    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
```

A $128\times256$ output is split into subtiles 32 columns wide. How many subtiles are there? Give the bytes per subtile, per output tile and for two staging buffers. Identify the two memory proxies. Where must the missing fence go, and why might some runs pass without it?

### Extra 15 · ★★★ Padding a column read {#extra-15-find-the-bank-conflict-in-a-16x16-fp32-tile .unnumbered}

Sixteen threads read column zero of a row-major $16\times16$ FP32 tile, one row per thread. List the word offsets and banks for pitches of 16 and 17 words. Compare the wavefront counts. Use `cosize` to find the extra words and bytes needed.

### Extra 16 · ★★★ Choosing a swizzle {#extra-16-design-choose-the-swizzle-for-an-8x64-fp16-tile .unnumbered}

Each row of an $8\times64$ FP16 tile holds eight 16-byte chunks. Eight threads read the first chunk of their respective rows. Compare no swizzle, `cute.make_swizzle(2, 3, 3)` and `cute.make_swizzle(3, 3, 3)`.

Apply each swizzle to **element** offsets $64r+c$, then convert to four-byte words to find banks. How many wavefronts does each layout require? Which would you use?

**Solutions to the extra problems**

For the budget calculations, distinguish the driver reservation from the stage heuristic. The B300 allows 232,448 shared bytes per CTA and 233,472 per SM. The driver takes 1,024 bytes per resident CTA. The K2a heuristic separately budgets 1,024 bytes for helpers. [TMEM](#ch08) has its own limit of 512 columns.

### Solution 1 · Size and cosize {#solution-extra-1 .unnumbered}

::: solution

The two rows cover offsets 0–3 and 4–7. There are **eight** logical elements and the last offset is 7, so `cosize` is also **eight**. All offsets are used.

Coordinate (1, 2) maps to $4+2=$ **6**. Linear index 3 splits into (1, 1) because $3=1+2\times1$. Its offset is $4+1=$ **5**.
:::

### Solution 2 · Coalescing a layout with gaps {#solution-extra-2 .unnumbered}

::: solution

The first mode’s size times its stride is $2\times2=4$, the stride of the next mode. The modes therefore merge into **`8:2`**.

Both layouts produce offsets `0, 2, 4, 6, 8, 10, 12, 14`. The eight logical entries still span 15 slots. Coalescing leaves all seven gaps in place.

For example, index 6 gives $6\times2=12$. In B the same index has coordinate (0, 3), hence offset $0\times2+3\times4=12$.
:::

### Solution 3 · Composing with a tiler {#solution-extra-3 .unnumbered}

::: solution

T selects indices 0, 2, 4 and 6. A has compact colex strides, so each linear index equals its offset. The composition is **`4:2`**, four elements at stride two.

These are the elements of row zero. The final index $c=3$ selects $T(3)=6$, coordinate **(0, 3)** of A.
:::

### Solution 4 · Selecting a local tile {#solution-extra-4 .unnumbered}

::: solution

Tile (1, 1) starts at element (2, 4), offset $2\times8+4=$ **20**. It inherits the parent strides, giving `(2,4):(8,1)`. In colex order, alternate between the rows to get `20, 28, 21, 29, 22, 30, 23, 31`.

There are two tiles along each axis. Moving down one tile advances two rows (16 elements), and moving right advances four columns. Thus `zipped_divide` gives `((2,4),(2,2)):((8,1),(16,4))`.
:::

### Solution 5 · Swizzling eight offsets {#solution-extra-5 .unnumbered}

::: solution

The result is **`0, 1, 2, 3, 5, 4, 7, 6`**. Bit 2 is clear for the first four offsets and set for the last four. Only the last four flip bit 0.

Bit 2 itself stays unchanged, so the second application flips exactly the same bits and restores the original order.
:::

### Solution 6 · Swizzling an FP32 column {#solution-extra-6 .unnumbered}

::: solution

Without the swizzle, column zero starts at words `0, 8, 16, 24, 32, 40, 48, 56`. Banks 0, 8, 16 and 24 each serve two distinct words, giving **two wavefronts**.

In $8r$, bits 3–5 contain $r$. XOR them into bits 0–2 to get `0, 9, 18, 27, 36, 45, 54, 63`. The banks are `0, 9, 18, 27, 4, 13, 22, 31`. All eight are distinct, so **one wavefront** suffices.

For (3, 0), the layout gives 24 and the swizzle gives `24 ^ 3 = 27`.
:::

### Solution 7 · Which thread owns an element? {#solution-extra-7 .unnumbered}

::: solution

Write $t=t_0+2t_1$ and $v=v_0+2v_1$. The layout puts those four bits in the order $t_0+2v_1+4v_0+8t_1$. Each has a distinct place, so the 16 pairs cover indices 0–15 exactly once.

Element (1, 2) has index $1+4\times2=9$. Since $9=1+8$, both thread bits are set and both value bits are clear. That gives **thread 3, value 0**.

Thread 0’s values map to indices 0, 4, 2 and 6. Take the remainder and quotient by four to get **(0, 0), (0, 1), (2, 0), (2, 1)**.
:::

### Solution 8 · Shared memory for a BF16 GEMM {#solution-extra-8 .unnumbered}

::: solution

The A tile needs 16,384 bytes and B needs 32,768, giving **49,152 bytes per stage**. The two output buffers need $2\times128\times32\times2=16{,}384$ bytes.

The heuristic leaves $232{,}448-2(1{,}024+16{,}384)=197{,}632$ bytes, enough for **four stages**. The barrier region uses $16(4+1+1)=96$ bytes, rounded to 128. The actual allocation is $128+16{,}384+4\times49{,}152=$ **213,120 bytes**.

With the driver reservation, each CTA costs 214,144 bytes of the SM’s 233,472. TMEM could hold two 256-column accumulators, but shared memory limits residency to **one CTA per SM**.
:::

### Solution 9 · Double-buffered accumulators {#solution-extra-9 .unnumbered}

::: solution

Round the combined request $2N$ up to a power of two. Divide 512 by the allocation to get the TMEM limit.

| $N$ | Required | Allocated | CTAs per SM |
|--:|--:|--:|--:|
| 64 | 128 | 128 | 4 |
| 96 | 192 | 256 | 2 |
| 160 | 320 | 512 | 1 |
| 224 | 448 | 512 | 1 |
| 320 | 640 | Too large | 0 |

For $N=320$, split the tile along N or keep a single accumulator. A single buffer would need all 512 columns after rounding.
:::

### Solution 10 · Which counts belong at compile time? {#solution-extra-10 .unnumbered}

::: solution

The two inputs need 32,768 bytes per stage. The Extra 8 rule leaves $232{,}448-2\times1{,}024=230{,}400$ bytes, enough for **seven stages**. This kernel needs that count at compile time because it sets the shared array size.

For K values 4,096, 1,000, 4,096 and 64, the iteration counts are **64, 16, 64 and 1**. Specializing on the count produces three variants. A runtime bound lets one kernel handle all four calls.
:::

### Solution 11 · A wrong row stride {#solution-extra-11 .unnumbered}

::: solution

Both layouts have 512 logical FP16 values (1,024 bytes). The compact layout ends at $63\times8+7=511$, so its `cosize` is 512.

With stride `(64,1)`, the last element is at offset $63\times64+7=4{,}039$. The `cosize` is now 4,040 elements, or **8,080 bytes**. The last store starts at byte 8,078, but the first out-of-bounds row comes much earlier. Row 8 starts at offset 512, one element past the intended budget. An allocator that uses the larger `cosize` can accommodate those stores, at the cost of 7,056 extra bytes.

Restore `tile = cute.make_layout((64, 8), stride=(8, 1))`.
:::

### Solution 12 · A missing partial tile {#solution-extra-12 .unnumbered}

::: solution

`100 // 64` launches just one tile, covering rows 0–63. Use `num_row_tiles = cute.ceil_div(M, 64)` to launch **two**.

The second `local_tile` spans logical rows 64–127. Only rows 64–99 contain data. Predicate loads and stores on `row < M`, and supply a neutral value for masked lanes if they participate in a reduction. Forming the tile view does not guard its accesses.
:::

### Solution 13 · A short transaction count {#solution-extra-13 .unnumbered}

::: solution

A contributes $128\times64\times2=16{,}384$ bytes and B contributes $192\times64\times2=24{,}576$. Set `self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size`. For one CTA the total is **40,960 bytes**.

With only A’s bytes registered, A can bring the transaction count to zero while B is still in flight. If all arrivals are in, the phase can end and consumers can read incomplete data.
:::

### Solution 14 · Publishing a buffer to TMA {#solution-extra-14 .unnumbered}

::: solution

The output has $256/32=$ **eight subtiles**. Each holds $128\times32\times2=8{,}192$ bytes, so the full output is 65,536 bytes and two staging buffers occupy 16,384 bytes.

The writers use the generic proxy and TMA reads through the async proxy. Each writer must issue `cute.arch.fence_proxy("async.shared", space="cta")` after its copy and before `pipeline.sync(barrier_id=1)`. The barrier lets the issuing warp wait for every writer’s fence. Without those fences, the async copy may see stale values. Passing a test once cannot establish that the data was visible. Before reusing a buffer for subtile 2, also check that TMA has finished reading subtile 0 from it.
:::

### Solution 15 · Padding a column read {#solution-extra-15 .unnumbered}

::: solution

At pitch 16 the offsets are $0,16,32,\ldots,240$. Even rows hit bank 0 and odd rows hit bank 16. Each bank serves eight distinct words, giving **eight wavefronts**.

At pitch 17 the offsets are $0,17,34,\ldots,255$. Taking each offset modulo 32 gives banks `0, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, 31`. All are distinct, so the read takes **one wavefront**.

The last row starts at $15\times17=255$ and uses 16 words. The span grows from 256 to 271 words, a cost of **60 bytes**. Allocating 17 words for every row would also pay for padding after the last row.
:::

### Solution 16 · Choosing a swizzle {#solution-extra-16 .unnumbered}

::: solution

Each 16-byte chunk spans four banks. Without a swizzle the rows start at word $32r$, so all eight threads use banks 0–3 and need **eight wavefronts**.

`S<2,3,3>` puts the low two bits of $r$ into the chunk index. Rows $r$ and $r+4$ still share a group of banks, giving **two wavefronts**.

Choose **`S<3,3,3>`**. All three row bits now select the chunk. The first banks are 0, 4, 8, 12, 16, 20, 24 and 28. Each thread uses four consecutive banks, so **one wavefront** serves all 128 bytes.
:::

## ex13 · Modeling GPU kernels in Python {#ex14-python-native-cuda-cutile-cuda.core-helion-and-tilelang}

::: mininote
[Chapter 13](#ch14) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch13) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex13_python_native_cuda.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex13_python_native_cuda.py)
:::

Two implementations add a residual, normalize each row and return both arrays. The outputs agree, but one takes 100 µs where the other takes 32 µs in this exercise. Could four extra megabytes account for the gap? These examples follow Problems 2–4 of the [chapter’s thirteen practice problems](#ch14:practice). Compare your answers with `practice_ch13.py`. The separate problem file starts with the byte count for one element.

:::: {.practiceletter letter="2" stars="2"}
How much can extra traffic explain?

Use these two hypothetical profiles for a fused residual RMSNorm kernel at $D=4096$.

| Model input | A | B |
|:--|--:|--:|
| DRAM read (MB) | 64 | 64 |
| DRAM written (MB) | 32 | 36 |
| Duration (µs) | 32 | 100 |
| Registers per thread | 77 | 255 |
| Threads per block | 128 | 256 |

Calculate each kernel’s bandwidth. If both moved bytes at the same rate, how long would B take? Estimate occupancy with 65,536 registers and 2,048 resident threads per SM. Round each warp’s allocation up to a multiple of 256 registers.

::: solution
One decimal MB per µs equals one TB/s. A moves 96 MB in 32 µs at **3 TB/s**. B moves 100 MB in 100 µs at **1 TB/s**. At A’s rate, B would finish in **33.33 µs**. The extra bytes explain only 1.33 µs of the 68 µs gap.

- A requests $77\times32=2{,}464$ registers per warp, rounded to 2,560. Four warps take 10,240 registers. Six blocks fit, or 768 of 2,048 threads (**37.5%**).
- B requests $255\times32=8{,}160$ per warp, rounded to 8,192. Eight warps use all 65,536 registers. One block fits (**12.5%**).

The occupancy gap suggests a latency-hiding problem. Check the estimates with `p2_rate_gbs` and `occupancy_percent`. The rate function reports GB/s, so `p2_rate_gbs(64, 32, 32)` should return 3,000. Change the register count and see which part of the calculation changes.
:::
::::

:::: {.practiceletter letter="3" stars="2"}
From three input tensors to vector loads

One block of 128 threads reads 4,096 BF16 values from each of `x`, `r` and `w`. Each lane loads 16 contiguous bytes at a time. The next group begins after every lane in the block has read its first vector.

How many values and load instructions does each thread need per input? For thread 3, predict the byte offsets of all the loads from `x`. Verify your answer with Python.

``` {.python}
columns, threads, vector_bytes = 4096, 128, 16
for start in range(3 * vector_bytes, columns * 2, threads * vector_bytes):
    print(hex(start))
```

::: solution
Each thread loads $4096/128=$ **32 values per tensor**. Eight BF16 values fit in 16 bytes, giving **four instructions per tensor** and **twelve** in all.

Thread 3 starts at $3\times16=48$ bytes. Each group advances by $128\times16=2{,}048$ bytes. The offsets are `0x30`, `0x830`, `0x1030` and `0x1830`. Change the width to eight bytes and explain why the byte count stays fixed as the instruction count doubles.
:::
::::

:::: {.practiceletter letter="4" stars="2"}
Can 64 registers double occupancy?

At 128 threads per block, compare a budget of 77 registers per thread for $D=4096$ with a proposed limit of 64. Would occupancy double? Repeat the calculation with a starting budget of 203 registers for $D=5000$. Assume registers and threads are the only limits.

::: solution
Round each warp up to a multiple of 256 registers, then multiply by four warps. Divide 65,536 by the block allocation and discard any fraction of a block.

| Per thread | Per warp | Per block | Blocks per SM | Occupancy |
|--:|--:|--:|--:|--:|
| 77 | 2,560 | 10,240 | 6 | 37.5% |
| 64 | 2,048 | 8,192 | 8 | 50% |
| 203 | 6,656 | 26,624 | 2 | 12.5% |

At $D=4096$, reducing the count from 77 to 64 adds two blocks, a **one-third increase**. At $D=5000$, going from 203 to 64 would raise the limit from two blocks to eight. Check for spills before expecting a speedup, especially with such a large reduction in registers.
:::
::::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_practice_ch13.py
```

::: mininote
Worked example · [Counting bytes per row of a fused kernel](#ch14:p01){.withpage}
:::

For the six problems below, compare your calculations with the functions numbered b1 through b6 in [`exercises/solutions/ex13_python_native_cuda.py`](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex13_python_native_cuda.py). Report capacity in binary units and throughput in decimal units.

### Problem 1 (easy) · Fused RMSNorm traffic {#problem-1-easy-bytes-and-flopb-per-element-of-fused-add-rmsnorm .unnumbered}

Count two BF16 reads (`x` and `r`) and two BF16 writes (`h` and `y`) per element. Ignore the weight vector in this estimate. With six FLOP per element, what are the bytes and FLOP/B? Implement `b1_fused_traffic()`.

### Problem 2 (easy) · GEMM stage storage {#problem-2-easy-shared-memory-smem-bytes-of-the-gemm-stages .unnumbered}

Each stage holds both BF16 inputs for a $128\times256\times64$ tile. Implement `b2_stage_bytes()`. Find the bytes per stage and the total for three stages in bytes and KiB. How many bytes of a 147,472-byte allocation remain unaccounted for?

### Problem 3 (medium) · A load without a mask {#problem-3-medium-a-load-without-a-mask-debugging .unnumbered}

A contiguous BF16 matrix has 4,096 rows of 4,000 elements each. Each block reads 4,096 consecutive values starting at `row * 4000`.

First set row 0 to zeros and row 1 to ones. A sum of squares of 96 for row 0 tells you exactly which values leaked in. Use `b3_out_of_range()` to count the excess reads per row and the total excess elements and bytes. Which reads land in the next row? Which go beyond the allocation? Explain how an incorrect reduction can occur even when the kernel reports no error. In Python, guard the load with `x[row * d + col] if col < d else 0.0` and check the final row.

### Problem 4 (medium) · Compute the block count {#problem-4-medium-coding-the-number-of-blocks .unnumbered}

Implement `b4_blocks(n, block)` using integer arithmetic. For 50,000 elements at one element per thread and 256 threads per block, how many blocks do you launch? How many threads in the last block have work?

### Problem 5 (medium) · Check for power-of-two tile sizes {#problem-5-medium-coding-tile-sizes-are-powers-of-2 .unnumbered}

Choose the smallest power-of-two tile width that covers a row. Implement `b5_next_pow2(d)` and `b5_padding(d)`. Compare the tile widths and padding counts for $D=4000$ and $D=5000$.

### Problem 6 (hard) · Arithmetic intensity of one tile {#problem-6-hard-arithmetic-intensity-of-one-tile .unnumbered}

For the tile in Problem 2, divide $2B_MB_NB_K$ FLOP by the BF16 input bytes per step. Why does $B_K$ cancel here even though it affects the number of stages that fit? Implement `b6_tile_ai(bm, bn)`.

### Practice problems {#practice-problems-12 .unnumbered}

1.  [Count bytes per fused row](#ch14:p01){.withpage} ★
2.  [Compare two profiler reports](#ch14:p02){.withpage} ★★
3.  [Count 16-byte loads per tensor](#ch14:p03){.withpage} ★★
4.  [Explain a change in occupancy after reducing registers](#ch14:p04){.withpage} ★★★
5.  [Choose between 4 B and 8 B per element](#ch14:p05){.withpage} ★★
6.  [Find a bug hidden at D = 4096](#ch14:p06){.withpage} ★★★
7.  [Choose padding for D = 5000](#ch14:p07){.withpage} ★★★
8.  [Express a copy gap in bytes and GB/s](#ch14:p08){.withpage} ★★
9.  [Check a reported GEMM rate](#ch14:p09){.withpage} ★★
10.  [Compare two attention implementations](#ch14:p10){.withpage} ★★★
11.  [Count warp shuffles in a tree reduction](#ch14:p11){.withpage} ★★
12.  [Find the wait and read for an asynchronous load](#ch14:p12){.withpage} ★★★
13.  [Trace columns across a warp boundary](#ch14:p13){.withpage} ★★★

## ex14 · Multi-GPU memory, communication and overlap {#ex12-memory-and-communication-sizing-for-tp-pp-and-fsdp-and-overlap}

::: mininote
[Chapter 14](#ch12) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch14) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex14_parallelism_sizing.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex14_parallelism_sizing.py)
:::

:::: practicelabel
Worked example 1 · Sharding a 7B model

You have eight GPUs. Does adding the eighth cut a 112 GB training state to 14 GB per GPU? For a model with seven billion parameters, compare the persistent state per GPU for DDP, ZeRO-1 and ZeRO-3. Leave out activations and temporary buffers.

::: solution
Each parameter needs two bytes for the BF16 weight and two for its BF16 gradient. The FP32 master weight and two FP32 Adam moments add 12 bytes. Across the whole model that gives 14 GB of weights, 14 GB of gradients and 84 GB of optimizer state.

| Scheme | GB per GPU | GiB per GPU |
|:--|--:|--:|
| DDP | $14+14+84=112$ | 104.3 |
| ZeRO-1 | $14+14+84/8=38.5$ | 35.9 |
| ZeRO-3 | $(14+14+84)/8=14$ | 13.0 |

ZeRO-1 divides only the 84 GB of optimizer state across the eight GPUs. ZeRO-3 also divides the weights and gradients. All three schemes fit within 268.6 GiB before activations. With full sharding, leave room to gather each layer’s weights while it runs.
:::
::::

:::: practicelabel
Worked example 2 · Timing a ring all-reduce

Eight GPUs all-reduce a 2 GB gradient. How many bytes does each send? Estimate the time at 720 GB/s over NVLink and 40 GB/s over InfiniBand, ignoring startup latency.

::: solution
Each position in the result must contain a sum over the eight ranks. If ranks contribute 1 through 8 at one position, all must finish with 36. Reduce-scatter puts that 36 on one owner, then all-gather distributes the finished value.

During reduce-scatter, each GPU sends seven chunks of $2/8$ GB. All-gather repeats that volume. Each GPU therefore sends **3.5 GB**. Use one-way bandwidth because the receive path can run concurrently.

At 720 GB/s the transfer takes **4.86 ms**. At 40 GB/s it takes **87.5 ms**. Both rates assume 80% efficiency, starting from 900 and 50 GB/s respectively.

For $N$ GPUs the bytes sent approach twice the message size, but the ring still takes $2(N-1)$ steps. A nonzero latency per step can dominate at large $N$.
:::
::::

:::: practicelabel
Worked example 3 · Pipeline bubbles and a communication queue

An eight-stage 1F1B schedule processes 32 microbatches. What fraction of the time is idle? How many microbatches bring it down to 5%?

Now suppose backward produces one gradient bucket every 10 ms for four buckets. One communication stream sends them in order. When does the last transfer finish if each takes 12 ms? What if each takes 6 ms?

::: solution
For balanced stages, filling and draining cost seven slots against 32 useful slots. The idle fraction is $7/39=$ **17.9%**. Solving $7/(m+7)\le0.05$ gives **at least 133 microbatches**.

In the [transfer schedule](#ch12:the-fifo-model), a transfer needs both its data and a free stream. For example, bucket two is ready at 20 ms. If bucket one finishes at 22 ms, bucket two must wait until then. If bucket one finishes at 16 ms, the stream waits for the data instead.

| Bucket ready (ms) | Finish at 12 ms each | Finish at 6 ms each |
|--:|--:|--:|
| 10 | 22 | 16 |
| 20 | 34 | 26 |
| 30 | 46 | 36 |
| 40 | 58 | 46 |

At 12 ms per transfer a queue builds up. The last bucket waits until 46 ms and finishes at **58 ms**, compared with 88 ms in series. At 6 ms the stream is free when each bucket arrives. Only the last transfer extends the step, to **46 ms** instead of 64 ms.
:::
::::

::: callout
Coding lab · Choosing a parallel configuration

Implement the ZeRO budget and simulate the communication queue. Pass `[10] * 4` as the compute times to `overlap_times`. If your last bucket becomes ready at 100 ms, you have added up the timestamps in the table. The function takes the duration of each compute interval. Once the queue agrees with the table, enumerate the layouts that fit a 70B model on 64 GPUs.
:::

``` {.bash title="Check the reference solutions"}
python3 -m pytest -q exercises/test_practice_ch14.py -k ex14
```

::: mininote
Worked example · [Choosing a ZeRO stage for a 60B model](#ch12:p02){.withpage}
:::

Use the 16-byte Adam model above and 268.6 GiB per B300. Report capacity in GiB ($2^{30}$ bytes), traffic in decimal GB ($10^9$ bytes) and one-way rates in GB/s.

Assume 720 GB/s for NVLink and 40 GB/s for InfiniBand per GPU. The latter assumes a dedicated port. If $k$ equally busy GPUs share one port, divide its bandwidth by $k$.

### Problem 1 (easy) · 16 bytes per parameter and ZeRO {#problem-1-easy-16-bytes-per-parameter-and-zero .unnumbered}

Implement `adam_bytes_per_gpu(params, dp, zero)`. Return weight, gradient and optimizer bytes per GPU. For seven billion parameters and eight GPUs, reproduce the first example and add ZeRO-2, which shards gradients as well as optimizer state. For ZeRO-2 the three parts should sum to 26.25 GB (24.4 GiB).

### Problem 2 (easy) · Time for a ring all-reduce {#problem-2-easy-time-for-a-ring-all-reduce .unnumbered}

Implement `ring_allreduce_bytes` and `ring_allreduce_time_s` for the BF16 gradients of one billion parameters on eight GPUs. Check both link times against the second example. Add a latency $\alpha$ per ring step. Which term grows without bound as the number of ranks increases?

### Problem 3 (medium) · The cost of crossing a node boundary {#problem-3-medium-why-tp-must-stay-inside-one-node .unnumbered}

Eight tensor-parallel ranks process one sequence of 4,096 tokens with hidden width 8,192. Each layer runs two all-reduces in forward and two in backward. Each operates on a full BF16 activation tensor.

Use `tp_comm_bytes_per_layer(s, b, h, tp, bpe=2)` to find the bytes sent per GPU per layer. With no overlap, compare the two link times for one layer and for an 80-layer step. Check that the difference for the step is about 0.89 seconds.

### Problem 4 (medium) · The pipeline bubble {#problem-4-medium-the-pipeline-bubble .unnumbered}

Implement `pp_bubble_fraction(p, m)` and `pp_min_microbatches(p, target)`. Reproduce the third example. Then compare the idle fraction $(p-1)/(m+p-1)$ with the overhead relative to ideal time $(p-1)/m$ used in [the 70B training example](#ch12:p07). Explain the different denominators.

### Problem 5 (hard) · The gain from overlap {#problem-5-hard-the-gain-from-overlap .unnumbered}

Implement `overlap_times(compute, comm)` for four buckets produced 10 ms apart. Use `ready += compute[i]` and `finish = max(ready, finish) + comm[i]`, starting both clocks at zero. Return serial and overlapped time for both transfer durations from the third example. How much time did overlap save? How much communication remains exposed after 40 ms of compute?

### Problem 6 (hard) · Communication volume of EP all-to-all and CP ring {#problem-6-hard-communication-volume-of-ep-all-to-all-and-cp-ring .unnumbered}

Count BF16 bytes sent per GPU in each case.

(a) **Expert parallelism.** Each GPU starts with 8,192 tokens of width 4,096. Route each to two experts, evenly distributed over eight GPUs. Each assignment sends one vector unless it stays local. Use `ep_alltoall_bytes` to calculate one dispatch, then include combine and the two backward exchanges.

(b) **Context parallelism.** Split one sequence of 32,768 tokens evenly across four ranks. K and V each have width 1,024. Use `cp_ring_kv_bytes_fwd` to count both tensors over three ring steps in one layer’s forward pass.

### Problem 7 (hard) · Which layouts fit? {#problem-7-hard-search-the-parallel-configurations .unnumbered}

Train a 70B model on 64 B300s. Reserve $20\times10^9$ bytes per GPU for activations. Under ZeRO-1, the BF16 weight and gradient share the tensor and pipeline partitioning, so their cost per GPU is four bytes per parameter divided by $tp\times pp$. The twelve bytes of optimizer state are also sharded across the data-parallel ranks. Divide those by $tp\times pp\times dp$.

Implement `config_memory_gib` and `feasible_configs`. List the triples with $tp\times pp\times dp=64$, $tp\le8$ and $pp\in\{1,2,4,8\}$ that fit in 268.6 GiB. Convert the activation budget to GiB before passing it to the functions.

Check two cases by hand. Why does `(8,1,8)` fit at 63.4 GiB while `(1,1,64)` needs 291.6 GiB even though the optimizer shard is the same size?

### Practice problems {#practice-problems-13 .unnumbered}

1.  [Explain a 12.5× slowdown in an NCCL test](#ch12:p01){.withpage} ★★
2.  [Fit a 60B model on eight B300s with ZeRO](#ch12:p02){.withpage} ★★
3.  [Find why 1 MiB DDP buckets can cost more](#ch12:p03){.withpage} ★★★
4.  [Price a cross-node expert exchange](#ch12:p04){.withpage} ★★★
5.  [Estimate the KV cache saved by GQA](#ch12:p05){.withpage} ★★★
6.  [Find where a training job stopped](#ch12:p06){.withpage} ★★★★
7.  [Budget one step of a 70B model on 64 GPUs](#ch12:p07){.withpage} ★★★★

## ex15 · Routing and grouped GEMM for mixture-of-experts models {#ex15-mixture-of-experts-dual-level-nvfp4-sm103-grouped-gemm}

::: mininote
[Chapter 15](#ch15) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch15) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex15_moe_nvfp4_grouped_gemm.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex15_moe_nvfp4_grouped_gemm.py)
:::

:::: practicelabel
Worked example 1 · What fits after the routed weights?

A token uses just two experts, so why might you still need room for 128? The next token could pick a different pair. Assume all routed weights stay resident. A 48-layer MoE has 128 routed SwiGLU experts per layer, hidden width 4,096 and intermediate width 1,536. Size the routed weights in BF16 and NVFP4. How much of a B300’s 268.6 GiB remains for everything else? Ignore tensor scales and padding.

::: solution
The gate, up and down projections each contain $4096\times1536$ weights. Multiplying by three projections, 128 experts and 48 layers gives **115,964,116,992 parameters**.

- At two bytes per weight, BF16 needs **216 GiB**, leaving 52.6 GiB.
- NVFP4 uses half a byte per weight plus one scale byte per 16 weights. At 0.5625 bytes per weight it needs **60.75 GiB**, leaving 207.85 GiB.

The saving is **155.25 GiB**. The remaining memory must also cover shared weights, activations and workspace before you size the KV cache. Check with `moe_weight_footprint`.
:::
::::

:::: practicelabel
Worked example 2 · Assignments, padded rows and reserved rows

Route 512 tokens to two experts each. The eight counts are `[310, 0, 45, 128, 19, 512, 3, 7]`. Compare a row tile of 128 with one of 16 in the Swap-AB decode kernel. For each, find the padding cost, tile count and CUDA Graph capacity.

::: solution
There are $R=512\times2=$ **1,024 assignments**. Round each expert’s count separately to a multiple of the tile height $M$. The graph must reserve space before the routing counts are known. Each expert can waste up to $M-1$ rows, giving a safe bound of $R+8(M-1)$.

- **128 rows.** `[384, 0, 128, 128, 128, 512, 128, 128]` totals **1,536 rows** in 12 tiles. Padding adds 50%. Reserve 2,040 rows.
- **16 rows.** `[320, 0, 48, 128, 32, 512, 16, 16]` totals **1,072 rows** in 67 tiles. Padding adds 4.69%. Reserve 1,144 rows.

The smaller tile does less padded work but creates more tiles. Compare both counts with `moe_padding_bounds`.
:::
::::

:::: practicelabel
Worked example 3 · A 48-byte read across a buffer boundary

For one row of a logical $K=768$ tile, eight SM103 MMA instructions each consume 96 FP4 elements (48 bytes). Three successive 128-byte regions hold the row. Which instructions need circular addressing?

::: solution
Instruction $i$ reads bytes $[48i,48i+48)$. Compare each interval with the boundaries at 128 and 256.

- **MMA2** reads $[96,144)$, taking 32 bytes from buffer 0 and 16 from buffer 1.
- **MMA5** reads $[240,288)$, taking 16 bytes from buffer 1 and 32 from buffer 2.

Suppose the dot product has just one nonzero term at $k=256$. The two operands each need the first byte of buffer 1. Fetching the next physical byte after buffer 0 can silently lose the term if the buffers are far apart. Only these two crossing steps set `lbo_mode = 1` in this example. Use `sm103_circular_smem_trace` to check the [full sequence](#ch15:circular-smem).
:::
::::

For Problem 4 in the [MoE problem file](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex15_moe_nvfp4_grouped_gemm.md), try moving one assignment from the busiest expert to the idle one. The same 1,024 assignments now occupy eight experts. Will this change the padded row count, the graph reservation or both?

``` {.python}
from exercises.solutions.ex15_moe_nvfp4_grouped_gemm import moe_padding_bounds

for moved in (0, 1):
    counts = [310, moved, 45, 128, 19, 512 - moved, 3, 7]
    rows = moe_padding_bounds(counts, 512, 2, tile_m=128)
    print(rows["m_post_pad"], rows["m_alloc"])
```

The pairs are `1536 2040` and `1664 2040`. The busy expert still needs four tiles. The newly active expert needs its first tile, so the padded count grows by 128. The graph reservation stays fixed because it already allows for any routing of the batch. Run `python3 -m pytest -q exercises/test_practice_ch15.py` to check this set.

## ex16 · Persistent scheduling, Stream-K and megakernels {#ex16-megakernels-blackwell-clc-stream-k-l2-release-acquire}

::: mininote
[Chapter 16](#ch16) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch16) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex16_megakernels_persistent_scheduling.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex16_megakernels_persistent_scheduling.py)
:::

:::: practicelabel
Worked example 1 · The last wave and delayed SMs

A GEMM with 160 output tiles stalls near the end. Only 12 SMs are still working. Can you shorten that interval while keeping every dot product intact? One tile takes 128 K iterations. On 148 SMs, compare whole tiles and two-phase Stream-K for 160 tiles. Ignore reduction and scheduling costs.

Now consider 592 tiles. A high-priority stream occupies 28 SMs for two tile times. Compare four fixed tiles per worker with whole-tile CLC and with CLC followed by a final Stream-K split.

::: solution
With **160 tiles**, the first wave fills all 148 SMs but only 12 have work in the second. Two whole waves take 256 iterations, giving $160/296=$ **54.05%** utilization.

Stream-K divides the last $12\times128=1{,}536$ iterations among all 148 workers. Ten extra iterations each account for 1,480. Give one more iteration to each of 56 workers. They finish at $128+10+1=139$, while the other 92 finish at 138. Utilization reaches $20{,}480/(148\times139)=$ **99.55%** and the ideal speedup is $256/139=$ **1.84×**. To check the arithmetic, put the products 30 and 14 on opposite sides of a worker boundary. The [split cell](#ch16) must still sum to 44 before the epilogue.

With **592 tiles**, the delayed workers finish their fixed assignments at time **6**. Under CLC the other 120 workers finish 240 tiles by time two. The remaining 352 tiles take three whole waves, finishing at **5**.

If we can repartition those 352 tiles at time two, the longest share is $\lceil352\times128/148\rceil=305$ iterations. The ideal finish is $2+305/128\approx$ **4.38 tile times**. Compare these estimates with `busy_sm_skew_completion`.
:::
::::

:::: practicelabel
Worked example 2 · Decoding a cancellation response

In the Python decoder’s input, registers `R4` through `R7` hold `0x0000001c`, `0x0003000a`, `0x00000001` and `0x00000000`. Decode the work claimed by a $2\times2\times1$ cluster. What must change after a failed cancellation?

::: solution
Bit 0 of `R6` is set, so the query succeeded. In this lowering, `R4` gives $x=28$ and the low and high halves of `R5` give $y=10$ and $z=3$. Adding each CTA’s local coordinate gives **(28, 10, 3), (29, 10, 3), (28, 11, 3) and (29, 11, 3)**.

After observing failure, skip `query_cancel.get_first_ctaid` for that response and issue no new `try_cancel` requests. Drain any requests already in flight and process successful claims. Separately, finish all reads and fence before reusing response storage. Use the query instructions in application code. `decode_clc_response_b128` models this particular register layout.
:::
::::

:::: practicelabel
Worked example 3 · Can the weights stay in L2?

Compare one decoder layer with 32 query heads and eight KV heads in two shapes. Use $(D,d_h,I)=(2048,64,8192)$ for Llama 3.2 1B and $(4096,128,14336)$ for Llama 3.1 8B. Budget 126 MiB of L2 and 6,400 GB/s for a cold read. Compare BF16 for both and NVFP4 for the larger layer.

Can a 640-thread CTA use thirteen 16 KiB pages, 19 KiB of static state and 64 registers for each of 128 system threads plus 104 for each of 512 consumers?

::: solution
The [projection count](#ch16:l2-residency) is 60,817,408 for the smaller layer and 218,103,808 for the larger one.

| Layer | Weight storage | Cold read |
|:--|--:|--:|
| 1B, BF16 | 116 MiB | 19.01 µs |
| 8B, BF16 | 416 MiB | 68.16 µs |
| 8B, NVFP4 | 117 MiB | 19.17 µs |

The 1B layer in BF16 and the 8B layer in NVFP4 both fit within 126 MiB. Whether those weights survive until reuse depends on intervening traffic.

The CTA uses $13\times16+19=$ **227 KiB**, the full opt-in allowance. The threads use $128\times64+512\times104=$ **61,440 registers**, exactly the CTA budget at 96 per thread. The SM has 4,096 more registers outside that allocation. Check the compiler report for spills.
:::
::::

For the cancellation decoder in [Problem 2 of the scheduling set](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex16_megakernels_persistent_scheduling.md), leave the coordinate bits intact and clear only the success bit. What work can the cluster claim now?

``` {.python}
from exercises.solutions import ex16_megakernels_persistent_scheduling as sched

for flag in (1, 0):
    words = [0x1c, 0x0003000a, flag, 0]
    reply = sched.decode_clc_response_b128(words, (2, 2, 1))
    print(reply["first_ctaid"], len(reply["cluster_ctaids"]))
```

The second response must give `None` and zero CTAs. A decoder that returns the previous coordinates on failure could schedule the same tile twice. Run `python3 -m pytest -q exercises/test_practice_ch16.py` to check the decoder and scheduling models.

## ex17 · Inside GPU compilers {#ex17-gpu-compiler-internals-gf2-layouts-nvptx-sass-scoreboards}

::: mininote
[Chapter 17](#ch17) · [Lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch17) · [Problems](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex17_gpu_compiler_internals.md) · [Solutions](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/solutions/ex17_gpu_compiler_internals.py)
:::

:::: practicelabel
Worked example 1 · Packing live TMEM buffers

An attention kernel must preserve an output accumulator while it converts scores to probabilities. Can the two temporary buffers share storage on the conversion step? For `!cute.memref<f32, tmem, "(128,256):(65536,1)">`, find the offset of lane 95, column 192. Then pack three buffers into 512 columns. `O_acc` needs 256 columns at steps 0–10, `S_acc` needs 128 at steps 1–4 and `P_tmem` needs 128 at steps 4–7. Both endpoints of a lifetime count.

::: solution
The offset is $95\times65{,}536+192=$ **6,226,112**, or `0x005f00c0`. The high half encodes lane 95 and the low half encodes column 192. This number is a TMEM address. The buffer itself holds just $128\times256\times4=131{,}072$ bytes.

Place `O_acc` in $[0,256)$ and `S_acc` in $[256,384)$. At step 4, `S_acc` is still live as `P_tmem` begins, so they cannot share columns. Give `P_tmem` the range $[384,512)$. All 512 columns are live at that step. Check with `p5_cute_tmem_address` and `p8_2d_smem_tmem_packing` in `practice_ch17.py`.
:::
::::

:::: practicelabel
Worked example 2 · Three blocks per SM

Find the largest register budget per thread that allows three 256-thread blocks on an SM with 65,536 registers. Round allocations to 256 registers per warp. Use Python to check the budgets immediately above and below the boundary.

::: solution
Three blocks require 768 threads, so dividing evenly gives $65{,}536/768\approx85.33$ registers per thread. A 256-register allocation step across 32 threads adds eight registers per thread at a time. A request for 85 would round up to 88. Only two blocks would fit (25% occupancy).

The largest budget is **80 registers per thread**. Each block needs $256\times80=20{,}480$ registers, so three blocks fit (37.5% occupancy). Other resources can still limit residency. Check with `p4_maxnreg_for_3_ctas_per_sm`. Then compare the rounded allocations at 79, 80 and 81.
:::
::::

:::: practicelabel
Worked example 3 · Reading a scoreboard dependency

Decode `word1 = 0x000e6e0000002100` for the `S2R` at `0x0010` and `0x002fda0003f26070` for the `ISETP` at `0x0050`. Which scoreboard slot connects them?

::: solution
The chapter’s SM103 decoder extracts bits 41 through 61 of `word1` with `(word1 >> 41) & 0x1fffff`. A value of 7 in either `wrtdb` or `readb` means no slot. Read `watdb` as a bit mask instead.

| Instruction | `stall` | `!yield` | `wrtdb` | `readb` | `watdb` |
|:--|--:|--:|--:|--:|--:|
| `S2R` | 7 | 1 | 1 | 7 | `0x00` |
| `ISETP` | 13 | 0 | 7 | 7 | `0x02` |

`S2R` writes `R0` and assigns **SB1**. Bit 1 of the consumer’s wait mask tells `ISETP` to wait if the write is still pending. If it has already finished, the dependency costs no extra cycles. Use `parse_and_lint_sass_scoreboards` to check the fields.
:::
::::

Before writing the linter in Problem 11 of the [compiler problem file](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/exercises/problems/ex17_gpu_compiler_internals.md), check the dependency in Worked example 3. The file introduces the same control fields in Problem 2.

``` {.python}
from exercises.solutions.ex17_gpu_compiler_internals import decode_sm103_word1

producer = decode_sm103_word1(0x000e6e0000002100)
consumer = decode_sm103_word1(0x002fda0003f26070)
assert producer.wrtdb != 7
assert consumer.watdb & (1 << producer.wrtdb)
```

The first check rules out the special value for an unassigned slot. The second still succeeds if the instruction waits on other slots too. Try a mask of `0x03` by hand. An equality check against `0x02` would miss the dependency. Run `python3 -m pytest -q exercises/test_practice_ch17.py` to check the full set.

## Self-assessment rubric {#self-assessment-rubric .unnumbered}

After a set, score each row from 1 to 4. Use a result you can show, such as a test case or a trace, to choose the column.

::: {.tablewrap widths="19,19,19,19,19"}
| Area | 1 · Starting | 2 · Understanding | 3 · Fluent | 4 · Independent |
|:---|:---|:---|:---|:---|
| Calculation | Formula or units missing | Correct formula, unit or rounding error | Result checked in code | Independent estimate catches mistakes |
| Hardware | Limit unknown | Suspected bottleneck | Numbers support the diagnosis | Predicts when the limit will change |
| Labs | Fewer than half the tests pass | Edge cases fail | All tests pass and you can explain the fix | New tests cover boundaries and invariants |
| Debugging | Symptom recorded | Faulty line located | Reproduction and fix | Regression test catches related failures |
| Reporting | Numbers only | Labeled table or figure | Setup, assumptions and limits clear | A reader can reproduce the result with one command |
:::

::: callout
Reading your score

If you scored 1 in any area, redo an example that uses that skill. Then use your total to decide what to tackle next.

- **5–9 points.** Revisit the chapter and repeat the calculations.
- **10–15 points.** Try one of the capstone projects below.
- **16–20 points.** Adapt a project to a workload you care about.
:::

## Three capstone projects {#three-capstone-projects .unnumbered}

The first project must preserve a dot product across a tile boundary. The second must ignore a future token with an enormous score. The third must explain why a training step lasts longer than its last backward kernel. Choose one project. Allow about five weeks for the first or three to four weeks for either of the others.

Label estimates and measurements separately. For measurements, record the GPU, driver, CUDA version and command. Without a GPU, submit the design, calculations and CPU reference. Mark the GPU experiments as unrun.

### Capstone 1 · A BF16 GEMM on B300 {#capstone-1-a-b300-sm103-gemm-kernel-with-cute-swizzled-smem-and-a-tma-pipeline .unnumbered}

Start with `C = A @ B`. Give one cell a 30 from the first K tile and a 14 from the next. A result of 14 points to an accumulator reset, and 30 suggests a missing tile. Carry this [test](#path-gemm-test) through each change of layout and buffer depth.

Adapt the [Chapter 7 CuTe Python kernel](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/labs/ch07/cute.py) for `sm_103a` using TMA, `mbarrier` and `tcgen05`. Target 80% of cuBLAS throughput on the same B300 at $8192^3$.

Start with [GEMM tiling](#ch04), [thread layouts](#ch05) and [swizzles](#ch06). Use the [pipeline](#ch07) and [TMEM](#ch08) chapters to decide when each input and accumulator buffer can be reused.

#### Milestones {#milestones .unnumbered}

1. **Design, one week.** Choose $B_M,B_N,B_K$ and pipeline depth. Estimate shared memory, registers, arithmetic intensity, last-wave utilization and the roofline bound.
2. **CPU reference, one week.** Use ex02 and ex06 to map A and B into shared memory. Enumerate bank accesses for each phase of your chosen copy instructions. If you use `ldmatrix`, verify that each phase is conflict-free.
3. **Kernel, two weeks.** Load through TMA, track full and empty slots, accumulate into TMEM and write the epilogue. Publish shared stores before TMA reads them. Compare small cases with PyTorch `A @ B`.
4. **Tuning, one week.** Sweep stage counts and try warp specialization. Optionally test cluster multicast. Profile bank conflicts, TMA waits and Tensor Core utilization.

#### What to hand in {#what-to-hand-in .unnumbered}

- The `@cute.jit` and `@cute.kernel` source and one command to run and verify it.
- `design.md` with your estimates, tile choices and reasons.
- Maximum absolute and relative errors over the shape and dtype sweep.
- Throughput by shape in TFLOP/s and as a percentage of cuBLAS, plus a profiler screenshot or CSV.
- The three main bottlenecks you found and the evidence for each.

#### Pass criteria {#pass-criteria .unnumbered}

- Compare against cuBLAS at the same shape, precision and accumulation mode. If you miss 80% at $8192^3$, use [profiler evidence](#ch11) to explain the largest gap.
- Aim for near-zero excessive shared wavefronts after swizzling. On the Nsight Compute Source page inspect *L1 Wavefronts Shared Excessive*. Compare the counters for your swizzled and unswizzled kernels.
- Use a fixed seed and test eight shapes, including partial tiles. Reject any NaN or infinity. For BF16 inputs with FP32 accumulation, require $|C-C_{\mathrm{ref}}|\le10^{-3}+10^{-2}|C_{\mathrm{ref}}|$ elementwise. The absolute term covers values near zero.

### Capstone 2 · Fused attention and a profiling report {#capstone-2-a-flashattention-style-fused-attention-kernel-and-a-profiling-report .unnumbered}

Take [query 129](#path-attention-test) with the score of 9 at key 1. The output should be about 0.499977 in the CPU reference. Change the future value at key 130 from 9 to −9. If the output moves, inspect where the mask is applied relative to the maximum and the weighted sum.

Write an attention forward kernel in CuTe Python. Start with the [Chapter 11 kernel](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/labs/ch11/cute.py). Predict its running time using [online softmax](#ch09:online-softmax), the [traffic model](#ch10) and the [roofline](#ch01:roofline). Then [profile it](#ch11:tools) and explain the gap.

#### Milestones {#milestones-1 .unnumbered}

1. **Reference, three days.** Extend `streaming_attention` from ex11 to grouped-query attention, causal masking and variable lengths. Test each case.
2. **Forward pass, one week.** Tune the query and key tile sizes. For causal attention, skip fully masked tiles. Inside tiles that cross the diagonal, mask only the scores for future keys. Save the logsumexp for each row.
3. **Model, one week.** Count FLOPs and HBM transfers for Q, K, V, O and the logsumexp. Compare the larger of the compute and transfer time bounds with measured time.
4. **Profiling, one week.** Check tensor utilization, stalls and spills. Make at least two changes, timing each separately.
5. **Optional backward pass.** Reconstruct probabilities from the logsumexp and check the gradients of Q, K and V.

#### What to hand in {#what-to-hand-in-1 .unnumbered}

- Kernel source and unit tests reporting maximum absolute error against dense attention.
- `profile_report.md` with the roofline estimate, stall analysis and before-and-after timings.
- A bitwise comparison of 100 runs on identical inputs. Explain any variation and propose a remedy.
- GPU and software versions and a one-line reproduction command.

#### Pass criteria {#pass-criteria-1 .unnumbered}

- Target at least 60% of PyTorch SDPA’s flash backend throughput for BF16, head dimension 128 and sequence lengths from 4,096 to 16,384. Explain any shortfall.
- Compare with the FP32 reference. Keep the maximum absolute error at or below `1e-2` for BF16 output and `1e-5` for an FP32 implementation.
- On a square $t\times t$ causal grid of square tiles, verify that only $t(t+1)/2$ tiles need computation. For rectangular tiles, use [ex11](#problem-5-medium-tiles-that-a-causal-mask-skips).
- Measure peak extra activation memory as sequence length grows. With other dimensions fixed, it should grow linearly. Check that the kernel never materializes the full probability matrix.

### Capstone 3 · Multi-GPU training and serving {#capstone-3-a-multi-gpu-training-and-serving-study-overlap-of-traffic-and-compute .unnumbered}

Four gradient buckets are ready at 10, 20, 30 and 40 ms. With one communication stream and 12 ms per transfer, the step ends at 58 ms. Recover those 18 ms of exposed communication in your model before adding more ranks.

Use [the parallelism model](#ch12) and the [Chapter 14 Python lab](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/labs/ch14/lab.py) to size a cluster for a 70B model. Then study communication overlap on two to eight GPUs. A CPU Gloo experiment and simulation can stand in for the GPU study if you label the results accordingly.

Use [timelines](#ch11:tools) to see which transfers delay a step. Revisit [fusion and graphs](#ch10) when estimating decode latency.

#### Milestones {#milestones-2 .unnumbered}

1. **Budget, three days.** State link rates and efficiencies. Tabulate per-GPU memory at each ZeRO stage, TP all-reduce bytes per layer, the pipeline bubble and expert all-to-all bytes.
2. **Search, one week.** Extend `feasible_configs` from ex14 to include context and expert parallelism. Explain which groups share ranks. Filter candidates by memory and rank the survivors by predicted step time.
3. **Overlap, one week.** Vary DDP bucket size or FSDP wrapping granularity. Use Nsight Systems or CUDA events to measure communication exposed after backward. For the CPU study, time Gloo collectives and simulate the schedule.
4. **Inference, one week.** Locate decode on the [roofline](#ch01:roofline) at several batch sizes. Compare throughput and latency for tensor-parallel and replicated serving where both fit.

#### What to hand in {#what-to-hand-in-2 .unnumbered}

- `system_study.md` with the candidate table and reasons for accepting or rejecting each configuration.
- Estimator source and tests against at least three hand calculations.
- A timeline or log showing how you computed exposed communication time.
- The effects omitted from the model, including topology, collective algorithm and per-step latency.

#### Pass criteria {#pass-criteria-2 .unnumbered}

- Break down the difference between predicted and measured step time. Aim for an error within 30%. Explain larger misses.
- Compare the exposed communication time with and without overlap. Did overlap reduce it by at least 30% relative to the serial run? If it fell short, locate the delay on the timeline.
- Cite each external specification. For assumed effective rates, give both nominal bandwidth and efficiency.
- Supply one reproduction command with the required environment variables.

::: callout
Choosing a project

Choose GEMM to work on memory layout and pipelines, attention to connect an algorithm to its profile, or the cluster study to weigh memory cost against communication time.
:::
