# Exercises and Practice Sets {#app:exercises}

::: chapterlead
Start with a calculation you can check by hand. Then change one input and predict where the result will change. For example, how much padding can a tile absorb before you lose a pipeline stage?
:::

::: objectives
**In this workbook**

- Calculate memory traffic, occupancy and throughput bounds.
- Trace addresses and barrier events to find races and deadlocks.
- Test a prediction against a measurement and document the discrepancy.
:::

::: callout
Which numbers to use

Unless a problem specifies otherwise, use the [B300 figures from Chapter 1](#ch01:b300-measured). Peak HBM bandwidth is 8 TB/s. The benchmark sustained 6.72 TB/s. Use the former for a theoretical bound and the latter to estimate the time for a similar transfer.

The arithmetic exercises use 75 TFLOP/s for FP32 and 2,250 TFLOP/s for dense BF16. The GPU has 148 SMs with 65,536 registers each and a maximum SM clock of 2.032 GHz. Treat 80% link efficiency, a 5 µs launch and profiler thresholds as assumptions unless the exercise supplies measurements.
:::

**Companion notebooks in Google Colab**

[Foundations & GEMM (Ch01, 03, 04, 07)](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/01_foundations_cuda_gemm.ipynb) · [CuTe Layouts & Swizzle (Ch02, 06)](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/02_cute_layout_swizzle.ipynb) · [Async TMA & Blackwell tcgen05 (Ch08–09)](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/03_hopper_blackwell_async.ipynb) · [Fusion, Triton & FlashAttention (Ch10–11)](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/04_flash_attention_triton.ipynb) · [CuTe DSL & Python Compilers (Ch12–13)](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/06_python_native_cute_dsl_cutile.ipynb) · [Profiling & Multi-GPU (Ch05, 14)](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/05_profiling_distributed.ipynb)

## How to work through a set {#how-to-work-through-a-set .unnumbered}

1. Open the set in `exercises/problems/`. Work out the answer before reading the solution. Keep the units in each step.
2. Compare your result with the corresponding function in `exercises/solutions/`. To try your own implementation, keep the function signature and run its tests.
3. When a set includes a `buggy_*` implementation, find the smallest input that exposes the error.

The calculation tests run on a CPU. Install NumPy and pytest, then run the commands from the repository root.

``` {.bash title="Core & full-book sets · ex01–ex17 · from the book root"}
python -m pytest -q exercises/test_part1.py             # ex01–ex06 core problems (55 tests)
python -m pytest -q exercises/test_part2.py             # ex07–ex12 core problems (39 tests)
python -m pytest -q exercises/test_practice_ch15.py exercises/test_practice_ch16.py exercises/test_practice_ch17.py
python -m pytest -q exercises                           # full 17-chapter suite (550+ tests)
```

For a single practice set, run `python -m pytest -q exercises/test_practice_ch01.py`, replacing `01` with the **set number**. For example, Chapter 2 uses set `ex05` and test file `test_practice_ch05.py`.

## Map of the sets {#map-of-the-sets .unnumbered}

- [ex01 · Roofline, arithmetic intensity, occupancy](#ex01-roofline-arithmetic-intensity-occupancy) (Chapter 1)

- [ex05 · CuTe layout algebra](#ex05-cute-layout-algebra) (Chapter 2)

- [ex02 · Coalescing, shuffle reduction, scan](#ex02-coalescing-shuffle-reduction-scan) (Chapter 3)

- [ex03 · PTX state spaces, reading SASS, proxy fence](#ex03-ptx-state-spaces-reading-sass-proxy-fence) (Chapter 4)

- [ex11 · ncu metric triage and determinism audit](#ex11-ncu-metric-triage-and-a-determinism-audit) (Chapter 5)

- [ex06 · SMEM bank conflicts, padding vs swizzle](#ex06-smem-bank-conflicts-padding-vs-swizzle) (Chapter 6)

- [ex04 · GEMM tiling: SMEM, registers, intensity](#ex04-gemm-tiling-smem-registers-ai) (Chapter 7)

- [ex07 · mbarrier pipelines: stage, phase, deadlock](#ex07-mbarrier-pipelines-stage-phase-deadlock) (Chapter 8)

- [ex08 · MXFP8 and NVFP4 quantization, TMEM size, WGMMA vs tcgen05](#ex08-mxfp8-and-nvfp4-quantization-tmem-size-wgmma-vs-tcgen05) (Chapter 9)

- [ex10 · HBM traffic of kernel fusion](#ex10-hbm-traffic-of-kernel-fusion) (Chapter 10)

- [ex09 · Online softmax and FlashAttention](#ex09-online-softmax-and-flashattention) (Chapter 11)

- [ex13 · CuTe DSL in Python](#ex13-cute-dsl-in-python-layouts-swizzle-banks-and-smem-budget) (Chapter 12)

- [ex14 · Python-native CUDA and cuTile](#ex14-python-native-cuda-cutile-cuda.core-helion-and-tilelang) (Chapter 13)

- [ex12 · TP, PP, FSDP memory and traffic sizing, overlap](#ex12-memory-and-communication-sizing-for-tp-pp-and-fsdp-and-overlap) (Chapter 14)

- [ex15 · MoE routing, padding bounds, dual-level NVFP4, SM103 grouped GEMM](#ex15-mixture-of-experts-dual-level-nvfp4-sm103-grouped-gemm) (Chapter 15)

- [ex16 · Blackwell CLC work stealing, Stream-K, L2 release-acquire, megakernels](#ex16-megakernels-blackwell-clc-stream-k-l2-release-acquire) (Chapter 16)

- [ex17 · MLIR/TTGIR GF(2) layouts, NVPTX address spaces, ptxas spills, SASS scoreboards](#ex17-gpu-compiler-internals-gf2-layouts-nvptx-sass-scoreboards) (Chapter 17)

## Key problems and solutions, set by set {#key-problems-and-solutions-set-by-set .unnumbered}

Each set gives a worked example before the problems. Stars mark difficulty. The practice links follow the numbering in the problem files, which can differ from the order in the chapters.

## ex01 · Roofline · Arithmetic Intensity · Occupancy {#ex01-roofline-arithmetic-intensity-occupancy}

::: mininote
[Chapter 1](#ch01) · `exercises/problems/ex01_roofline_occupancy.md` · `exercises/solutions/ex01_roofline_occupancy.py`
:::

:::: practicelabel
Worked example 1 · Why SAXPY is memory-bound

For FP32 `y[i] = a*x[i] + y[i]`, assume `a` stays in a register. What arithmetic intensity does SAXPY have? What fraction of the B300's FP32 peak could it reach at 8 TB/s?

::: solution
One fused multiply-add does two FLOP. Reading `x` and `y` and writing `y` moves 12 bytes. The intensity is $2/12=1/6$ FLOP/B, well below the FP32 ridge of $75/8=9.375$ FLOP/B.

The bandwidth bound is therefore $8/6=$ **1.333 TFLOP/s**, or **1.78%** of the 75 TFLOP/s compute peak. If SAXPY matched the 6.72 TB/s measured for vector addition, the estimate would be 1.12 TFLOP/s. That fraction compares rates. It cannot tell us how many execution units were idle.
:::
::::

:::: practicelabel
Worked example 2 · Which resource limits occupancy?

Each block uses 256 threads, 128 registers per thread and 48 KiB of shared memory. How many blocks can reside on one SM? Find the occupancy and the limiting resource.

::: solution
Threads allow $2{,}048/256=8$ blocks. The simple shared-memory model allows $\lfloor228/48\rfloor=4$. Adding the 1 KiB per-block reservation used in `ex11` gives the same count.

Each block needs $256\times128=32{,}768$ registers. Only **two blocks** fit. With eight warps apiece, they occupy $16/64=$ **25%** of the warp slots.

Would 96 registers per thread help? Three blocks would still need 73,728 registers. The raw budget is $65{,}536/(3\times256)=85.33$ registers per thread. Allocation in steps of eight lowers the practical threshold to 80. The [next example](#ch01:p03) shows how two blocks can keep many loads in flight.
:::
::::

:::: practicelabel
Worked example 3 · How many outstanding loads?

Assume a 600-cycle DRAM latency at 2.032 GHz. How many bytes must be in flight to sustain 8 TB/s? Divide the work evenly across 148 SMs. Each warp issues one load of 16 bytes per lane.

::: solution
The wait lasts $600/2.032\approx295.28$ ns. By [Little's law](#ch01:latency-hiding), the GPU needs $8\times10^{12}\times600/(2.032\times10^9)\approx2{,}362{,}205$ bytes outstanding. That is 15,961 bytes per SM.

A warp requests $32\times16=512$ bytes. Divide 15,961 by 512 and round **up** to get 32 outstanding warp loads per SM. At one load per warp that takes 50% occupancy. With two independent loads per warp, 16 warps could supply the same traffic at 25% occupancy.

At 6,720.7 GB/s the corresponding figures are 1,984,459 bytes across the GPU and 27 warp loads per SM.
:::
::::

::: callout
Coding lab · `roofline_table(kernels, peak_tflops, bw_tbs)`

Combine the first three problems in the table requested in Problem 8. For an extension, add shared-memory allocation rounding to `occupancy()` and find a case where it changes the answer.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part1.py -k ex01
```

::: mininote
Worked example · [Overlapping loads at 25% occupancy](#ch01:p03){.withpage}

Tests: `exercises/test_part1.py` (`python -m pytest -q exercises/test_part1.py`).

Use the [hardware table](#app:cheatsheet) for peak rates. To estimate a measured ridge, use Chapter 1's 6,720.7 GB/s and 1,770.6 TFLOP/s. Keep rates in decimal units. One TB/s is $10^{12}$ B/s.

Give four significant digits in the requested units. Use the `answer =` examples to check the format.
:::

### Problem 1 · Arithmetic intensity (★) {#problem-1-hand-calculation-of-arithmetic-intensity .unnumbered}

Compare FP32 vector addition, `c[i] = a[i] + b[i]`, with SAXPY, `y[i] = a*x[i] + y[i]`. For each output count the operations and the bytes read and written. Count the multiply-add as two FLOP and assume the scalar stays in a register. Divide to get FLOP/B.

Answer format: `answer = (vec_add_ai, saxpy_ai)`, as a fraction or a decimal with four digits.
Implementation: `arithmetic_intensity(flops, nbytes)`.

### Problem 2 · The ridge point (★) {#problem-2-hand-calculation-of-the-ridge-point .unnumbered}

Find the ridge point at 8 TB/s for FP32 (75 TFLOP/s) and dense BF16 (2,250 TFLOP/s). Classify a kernel with an intensity of 8 FLOP/B under each roofline.

Repeat the BF16 calculation using the measured rates given above. Why might you use the measured ridge to diagnose a run on this GPU?

Answer format: `answer = (ridge_fp32, ridge_bf16, bound_fp32, bound_bf16)`.
Implementation: `ridge_point` and `classify`.

### Problem 3 · Attainable performance (★★) {#problem-3-hand-calculation-of-attainable-performance .unnumbered}

Use $P=\min(P_{\rm peak},\mathrm{AI}\times\mathrm{BW})$ for the vector addition in Problem 1. Give the result in TFLOP/s and as a percentage of the FP32 peak.

Answer format: `answer = (tflop_per_s, percent_of_fp32_peak)`.
Implementation: `attainable_tflops`.

### Problem 4 · GEMM and GEMV (★★) {#problem-4-gemm-and-gemv .unnumbered}

\(a\) Find the ideal AI, in FLOP/B, of a GEMM (general matrix-matrix multiply) with $M = N = K = 4096$ in FP16 (2 B per element).

(b) Repeat for an FP16 matrix-vector product with $M=1$ and $N=K=8192$, as in one projection during decode. Count both inputs and the output. Find the memory time bound in µs.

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

The hardware reserves another 1 KiB per block and rounds each block’s SMEM allocation up to the next multiple of 128 B. It also rounds register allocations up to 256 registers per warp. Neither adjustment changes the result for A or B.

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
def buggy_occupancy(threads, regs_per_thread, smem, L):
    warps_per_block = ceil(threads / 32)
    blocks = min(L["max_threads"] // threads,
                 L["smem"] // smem if smem else L["max_blocks"],
                 L["max_blocks"])
    return blocks * warps_per_block / L["max_warps"]
```

Give the corrected occupancy and explain the change in one sentence. The solution module includes `buggy_occupancy` for comparison.

### Problem 8 · Build a roofline table (★★★) {#problem-8-coding-a-roofline-table .unnumbered}

Implement the function `roofline_table(kernels, peak_tflops, bw_tbs)`.
The input is `kernels = [(name, flops, bytes), …]`.
The function returns `[(name, ai, "memory-bound" or "compute-bound", attainable_tflops), …]` in the same order as the input.

Example: `[("vec_add", 1, 12), ("gemm4096_fp16", 2*4096**3, 3*4096**2*2)]` with `peak=2250` and `bw=8`.

Combine the functions from Problems 1–3. Compare your result with `roofline_table` in `exercises/solutions/ex01_roofline_occupancy.py`.

### Practice problems {#practice-problems .unnumbered}

The vector add uses an illustrative timing. For the last problem use the A100 limits stated in the question.

1.  [Judge a vector add by its bandwidth](#ch01:p01){.withpage} ★
2.  [Find the register count at which occupancy drops](#ch01:p02){.withpage} ★★
3.  [Size the overlap for a copy at 25% occupancy](#ch01:p03){.withpage} ★★
4.  [Check the arithmetic intensity of RMSNorm](#ch01:p04){.withpage} ★★★
5.  [Count the extra bytes in eager RMSNorm](#ch01:p05){.withpage} ★★★
6.  [Find the decode batch size at the ridge point](#ch01:p06){.withpage} ★★★★
7.  [Retune a B300 copy for an A100](#ch01:p07){.withpage} ★★★★

## ex05 · CuTe layout algebra {#ex05-cute-layout-algebra}

::: mininote
[Chapter 2](#ch05) · `exercises/problems/ex05_cute_layout.md` · `exercises/solutions/ex05_cute_layout.py`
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

``` text
idx : 0 1 2 3 4 5 6 7 8 9 10 11
off : 0 1 6 7 2 3 8 9 4 5 10 11
```

Index 6 gives `((0,1),1)` and offset $6+2=8$. The table visits every offset from 0 to 11 once. Both size and cosize are 12.

For `(4,2):(2,8)`, only the even offsets from 0 to 14 occur. The eight elements span 15 positions. A buffer of eight elements would be too short.
:::
::::

:::: practicelabel
Worked example 3 · Coalescing, complement and composition

(a) Coalesce `(2,(1,6)):(1,(6,2))`. (b) Find `complement(6:4, 24)`. (c) Compose `A = (6,2):(8,2)` with `B = (4,3):(3,1)` in the order $A(B(i))$.

::: solution
**(a)** Flatten to `(2,1,6):(1,6,2)`. Dropping the unit mode gives `(2,6):(1,2)`. Since $2\times1=2$ matches the next stride, the modes merge into **`12:1`**.

**(b)** `6:4` visits 0, 4, 8, 12, 16 and 20. Add 0, 1, 2 or 3 to each of these offsets to cover the 24 positions. The complement is **`4:1`**.

**(c)** Follow each mode of B through A. The mode `4:3` selects indices 0, 3, 6 and 9, giving offsets 0, 24, 2 and 26. That requires two modes, `(2,2):(24,2)`. The mode `3:1` gives 0, 8 and 16, or `3:8`. Together they give **`((2,2),3):((24,2),8)`**. At index 11 both evaluations give $24+2+16=42$.
:::
::::

::: callout
Coding lab · `composition(A, B)`, `complement(L, M)`, `logical_divide(L, T)`

Implement the three operations in Python. Compare each output offset with direct evaluation. For the exact tilings below, check that the original layout paired with its complement covers each position once.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part1.py -k ex05
```

::: mininote
**Extra practice set:** problem file `exercises/problems/ex05_extra_practice.md`, worked solutions `exercises/solutions/ex05_extra_solutions.md`, and tests `python -m pytest -q exercises/test_practice_ch05_extra.py`.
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

Coalesce `(2,(1,6)):(1,(6,2))`, `(4,2):(1,4)`, `(4,2):(2,8)` and `(4,2):(1,8)`. Return four layout strings. Drop unit extents before testing whether each stride equals the preceding extent times its stride.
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

Hint: $\text{logical\_divide}(L,T) = L \circ (T, \text{complement}(T, \text{size}(L)))$, and $\text{logical\_product}(B,T) = (B, \text{complement}(B, \text{size}(B) \cdot \text{cosize}(T)) \circ T)$.

Return one layout string per case.
Implementation: `logical_divide` and `logical_product`.

### Problem 7 · Find the bug in an index that uses row-major order (★★★) {#problem-7-find-the-bug-in-an-index-that-uses-row-major-order .unnumbered}

The following function returns `(1,2)` for index 5 in shape `(4,3)`. Which line changes the order?

``` python
def idx2crd(idx, shape):
    out = []
    for s in reversed(shape):           # ← ?
        out.append(idx % s); idx //= s
    return tuple(reversed(out))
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
These six exercises use `Shape:Stride`. Rank counts top-level modes. For example, `2:4` has rank 1 and `(2,3):(1,2)` has rank 2.

::::: {.practice stars="1" number="1"}
Holes in a 2 × 4 layout

In `(2,4):(1,4)` the two rows within a column are adjacent and successive columns begin four elements apart.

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

Change the column stride from 4 to 2. The layout is now `(2,4):(1,2)`.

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

\(a\) Find the offsets of the indices $i = 0$ to $7$ in the teammate layout.

\(b\) Find `size` and `cosize`, and say whether coalesce changes the layout.

\(c\) Find the vector width, which is the number of FP16 values that one thread can load or store as one contiguous piece.

\(d\) Write the fixed layout. Check the same values for it.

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

The tile is column-major, so cell $(m, n)$ has offset $c = m + 16n$. The thread-value (TV) layout `((4,8),(2,2)):((32,1),(16,8))` takes $(\text{lane}, \text{value})$ combined as $\text{lane} + 32 \cdot v$ and outputs that cell offset.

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

The second row of the table checks the result in part (b).
:::::
:::::

::::: {.practice stars="5" number="13"}
Choosing the leading dimension in shared memory

A warp copies a 64-row by 32-column FP16 tile (2 B per element) into shared memory.
The tile is column-major with layout `(64,32):(1,ld)`, where `ld` is the leading dimension (second-mode stride in elements).

In one wavefront, lanes $k=0,\ldots,7$ each read a 16-byte chunk from rows 0–7 of column $k$. Take the base as bank group zero. A chunk starts in group `(byte_offset // 16) % 8`.

Choose `ld` from 64, 72, or 80 elements on a B300 (SM103) GPU. Each SM provides 228 KiB/SM (233,472 B/SM) of shared memory.

\(a\) For each `ld`, find the bank group of each thread $k$ and the largest number of threads that share one group (the conflict degree).

\(b\) For each `ld`, find the cosize in elements, the size of one tile in bytes (B/tile), and the number of holes.

\(c\) Choose `ld`.
For a 4-stage pipeline, compute the total bytes required and its percentage of the 228 KiB/SM capacity.

:::: solution
**(a)** Column $k$ starts at byte offset $2\,ld\,k$. Each 16-byte chunk covers four banks. For these aligned pitches, the group is $(ld\,k/8)\bmod8$.

::: tablewrap
| ld (elements) | Byte address of thread $k$ (B) | Bank group for $k = 0$ to 7 | Conflict degree (threads/group) |
|---:|:---|:---|---:|
| 64 | $128 k$ B | 0, 0, 0, 0, 0, 0, 0, 0 | **8** |
| 72 | $144 k$ B | 0, 1, 2, 3, 4, 5, 6, 7 | **1** (no conflict) |
| 80 | $160 k$ B | 0, 2, 4, 6, 0, 2, 4, 6 | **2** |
:::

A pitch of 64, 72 or 80 elements advances by 8, 9 or 10 groups respectively. Modulo eight, these steps become 0, 1 and 2.

**(b)** The last column starts at $31\,ld$ and contains 64 elements. Count only the 31 gaps between columns.

| `ld` | Cosize | Bytes | Holes | Overhead relative to 4,096 B |
|--:|--:|--:|--:|--:|
| 64 | 2,048 | 4,096 | 0 | 0% |
| 72 | 2,296 | 4,592 | 248 | 12.11% |
| 80 | 2,544 | 5,088 | 496 | 24.22% |

**(c)** Choose **72**. It is the only conflict-free choice for this wavefront. Four tightly packed stages use $4\times4{,}592=18{,}368$ B, or **7.87%** of 233,472 B. All three pitches preserve 16-byte alignment. Include any stricter stage alignment and barrier storage separately.
::::
:::::

### Chapter 2 extra practice solutions {#chapter-2-extra-practice-solutions .unnumbered}

Each solution follows its problem above. Check the six results with `python -m pytest -q exercises/test_practice_ch05_extra.py`.

## ex02 · Coalescing · Shuffle Reduction · Scan {#ex02-coalescing-shuffle-reduction-scan}

::: mininote
[Chapter 3](#ch02) · `exercises/problems/ex02_coalescing_reduction.md` · `exercises/solutions/ex02_coalescing_reduction.py`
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

Each lane starts with 1 and adds the value returned by `__shfl_down_sync` at distances 16, 8, 4, 2 and 1. Trace lane 0. What changes if lane $t$ starts with $t+1$?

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

The all-ones input hides a bug. Every lane finishes with 32, even lane 31, which has simply doubled its own value five times. With inputs 1 through 32, lane 31 reaches 1,024. Only lane 0 gives the full sum $32\times33/2=528$.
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

Trace all 32 lanes after each shuffle. For 256 threads, save the eight warp sums in shared memory, synchronize the CTA and let warp 0 finish. Check `block_reduce(range(256)) == 32640`. Then implement an inclusive Hillis–Steele scan.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part1.py -k ex02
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

Answer format: `answer = (sectors, eff)`.
Implementation: `aos_field_addresses` plus the functions from Problems 1 and 2.

### Problem 4 · Transpose stores (★★) {#problem-4-hand-calculation-of-a-transpose-write .unnumbered}

A warp transposes part of an FP32 matrix with $N=1024$. Lane $x$ reads `in[y*N + x]` and writes `out[x*N + y]`. Count the sectors touched by the stores. Then stage a $32\times32$ tile in shared memory and let each warp write one aligned, contiguous output row. How many sectors does that take?

Answer format: `answer = (naive_sectors, tiled_sectors)`.
Implementation: `transpose_sector_counts(n_cols)`.

### Problem 5 · Trace a shuffle reduction (★★★) {#problem-5-coding-a-shuffle-reduction-trace .unnumbered}

Implement `shfl_down_trace(vals)` for a full warp. At offsets 16, 8, 4, 2 and 1, read from a snapshot of the previous state. A lane whose source would be out of range adds its own value. Return all six states, including the initial one.

For `shfl_xor_reduce(vals)`, use `lane ^ offset` as the partner. Test with the integers 1 through 32. Which lanes now hold 528?

Answer format: A state list and a list of length 32.
Implementation: `shfl_down_trace`, `warp_reduce_sum`, and `shfl_xor_reduce`.

### Problem 6 · Find the bug and code a block reduction (★★★) {#problem-6-find-the-bug-and-code-a-block-reduction .unnumbered}

One warp runs this code with inputs 1 through 32. It should write 528.

``` python
tidx, _, _ = cute.arch.thread_idx()
v = gX[tidx]
for off in (16, 8, 4, 2, 1):
    v = v + cute.arch.shuffle_sync_down(v, offset=off, mask=-1, mask_and_clamp=31)
if tidx == 31:
    gOut[0] = v                         # <- ???
```

\(a\) Find the error.
Compare the value from `buggy_warp_result` with the value from `warp_reduce_sum`.

(b) Implement `block_reduce(vals)` for 256 threads. Each warp writes one partial to shared memory. After a CTA barrier, warp 0 reduces the eight partials. What should the other 24 lanes contribute? Check `block_reduce(list(range(256))) == 32640`.

### Problem 7 · Implement a warp scan (★★★★) {#problem-7-coding-a-warp-scan .unnumbered}

Implement `warp_inclusive_scan(vals)` with Hillis–Steele steps at offsets 1, 2, 4, 8 and 16. All participating lanes call `__shfl_up_sync`. Only those with `lane >= off` add the returned value. What would happen to lane 0 if every lane added it?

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

## ex03 · PTX State Spaces · Reading SASS · Proxy Fence {#ex03-ptx-state-spaces-reading-sass-proxy-fence}

::: mininote
[Chapter 4](#ch03) · `exercises/problems/ex03_ptx_proxy.md` · `exercises/solutions/ex03_ptx_proxy.py`
:::

:::: practicelabel
Worked example 1 · PTX state spaces

Identify the address space of `ld.global.nc.v4.f32`, `st.shared.u32`, `ld.param.u64`, `ld.f32`, `ld.local.f32` and `ld.const.f32`. How many bytes does the first instruction request per thread and per full warp?

::: solution
The spaces are global, shared, parameter, generic, local and constant. The unqualified `ld.f32` takes a generic address.

The `.v4.f32` suffix gives four floats per thread, or 16 bytes. A full warp requests 512 bytes. Those bytes fit in four 128-byte lines if the lanes take consecutive vectors starting at a line boundary.
:::
::::

:::: practicelabel
Worked example 2 · Publishing a shared buffer

Threads write a buffer with `st.shared` and meet at `bar.sync`. One thread then issues a TMA store from that buffer. What is missing?

::: solution
Each writer needs `fence.proxy.async.shared::cta` after its store and before `bar.sync`. The fence orders the writer's generic access with the async proxy. The barrier ensures the issuer waits for all the writers to execute their fences.

After issuing and committing the store group, the issuer can wait with `cp.async.bulk.wait_group.read 0`. Synchronize the other writers with that thread before they reuse the buffer. This wait covers the source reads. A consumer of the global destination needs the appropriate write completion as well.

For a TMA load into shared memory, wait successfully on the transaction barrier before reading. The completion of the async write supplies the proxy ordering in that direction.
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

Find conflicting accesses to one shared buffer. Insert the missing waits, fences and synchronizations in the required order. The corrected sequence should give `find_races(seq) == []`.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part1.py -k ex03
```

::: mininote
Worked example · [Reading vectorized SAXPY in PTX](#ch03:p02){.withpage}

The `REQUIRED` table models one shared buffer. Read `ST` and `LD` from that buffer's point of view. A TMA **load** writes shared memory, so its token is `A_ST`. A TMA **store** reads shared memory, so its token is `A_LD`.

- `G_ST` and `G_LD`: `st.shared` and `ld.shared` through the generic proxy.

- `A_ST`: a TMA load writes SMEM (async proxy).

- `A_LD`: a TMA store reads SMEM (async proxy).

- `SYNC`: `bar.sync` or an mbarrier puts the threads in order.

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

For each event order below on one SMEM buffer, decide whether a data race occurs.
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

\(a\) What are the indexes of the unsafe pairs, and what token is missing from each?

\(b\) Where do you put each fence or wait instruction, and each thread synchronization (`bar.sync`)?
The instructions are `fence.proxy.async.shared::cta`, `cp.async.bulk.wait_group.read`, and `bar.sync`.

Check both transfers out of the shared buffer and the overwrite between them.

Answer format: `answer = [(i, j, missing), …]`.
Implementation: `find_races(BUGGY_EPILOGUE)`.

### Problem 6 · Expected bytes and barrier parity (★★★) {#problem-6-hand-calculation-of-expect_tx-and-the-parity .unnumbered}

Two $128\times64$ BF16 tiles share a TMA barrier. Find the value to register with `mbarrier.arrive.expect_tx` and the parity to wait on in the third phase, counting from zero. Return the pair using `expect_tx_bytes` and `mbarrier_parity`.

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

## ex11 · ncu metric triage and a determinism audit {#ex11-ncu-metric-triage-and-a-determinism-audit}

::: mininote
[Chapter 5](#ch11) · `exercises/problems/ex11_ncu_triage.md` · `exercises/solutions/ex11_ncu_triage.py`
:::

:::: practicelabel
Worked example 1 · Reading two throughput counters

Given five pairs of SM and DRAM throughput percentages, which resource would you investigate first? Use the exercise classifier to label (12, 87), (85, 30), (18, 22), (75, 80) and (50, 50).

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

**(b)** Thread tid reads bank (tid · stride) mod 32, so each hit bank receives gcd(stride, 32) threads/bank.
The conflict degrees are **1-way, 2-way, 1-way, 4-way, and 32-way**.
An odd stride shares no factor with 32, which is why padding a column to 33 words removes the conflict.
:::
::::

::: callout
Coding lab · `triage(t), occupancy_limiter(...), float_sum_distinct_results(...)`

Classify each kernel and choose the next check. Then permute an FP32 sum and count the distinct result bits.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part2.py -k ex11
```

::: mininote
Worked example · [What 83% DRAM throughput can hide](#ch11:p03){.withpage}
:::

::: mininote
The profiler values in this set are synthetic. The thresholds belong to the exercises. To apply the method to a real kernel, check the available counters with `ncu --query-metrics` and compare with [Chapter 5](#ch11).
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

Find all the sources of nondeterminism risk in this training script fragment.

``` python
torch.backends.cudnn.benchmark = True
y = x @ w
out.index_add_(0, idx, vals)
```

Why might an FP32 atomic sum vary between runs even though each addition is atomic? Permute the additions, count the distinct results and compare with a fixed pairwise tree on the same inputs and device.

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

## ex06 · SMEM bank conflicts, padding vs swizzle {#ex06-smem-bank-conflicts-padding-vs-swizzle}

::: mininote
[Chapter 6](#ch06) · `exercises/problems/ex06_swizzle_banks.md` · `exercises/solutions/ex06_swizzle_banks.py`
:::

:::: practicelabel
Worked example 1 · Padding a column read

Lane $r$ reads `tile[r][c]` for a fixed column in a row-major FP32 `tile[32][32]`. Find the conflict degree and the smallest padding that eliminates the conflict.

::: solution
With a pitch of 32 words, the bank is $(32r+c)\bmod32=c$ for a base in bank zero. The lanes read different words, so this is a **32-way conflict**. One extra word per row gives $(r+c)\bmod32$ and all 32 banks participate.

The extra storage costs $1/32=$ **3.125%**. The new pitch is 132 bytes. Even with an aligned base, only one row in four starts on a 16-byte boundary. Check this before replacing scalar reads with vector loads.
:::
::::

::::: practicelabel
Worked example 2 · Swizzling FP16 offsets

Each row holds 64 FP16 values. A 16-byte chunk holds eight values. Apply `cute.make_swizzle(3, 3, 3)` to element offsets 64, 192 and 448.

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
Row $r$ begins at element $128r$, so its low three bits start at bit 7. The old mask covers bits 6–8. It misses bit 9, which distinguishes rows $r$ and $r+4$. The two rows therefore choose the same bank group, a **two-way conflict**.

Use `cute.make_swizzle(3, 3, 4)` for this software mapping. It keeps the three low element bits intact and reads bits 7–9 with `0x380`. Row 4 starts at 512. The old mask left that offset unchanged, but the new mask gives `512 ^ 32 = 544`. At two bytes per element the first bank is now 16. All eight rows use different bank groups.
:::
::::

::: callout
Coding lab · `make_swizzle(B,M,S)` and ldmatrix phases

Implement the `apply` rule from `include/cute/swizzle.hpp`. For **64 FP16 elements per row**, verify degree 8 before swizzling and degree 1 with `make_swizzle(3,3,3)` for each chunk position.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part1.py -k ex06
```

::: mininote
**Extra practice set:** problem file `exercises/problems/ex06_extra_practice.md`, worked solutions `exercises/solutions/ex06_extra_solutions.md`, and tests `python -m pytest -q exercises/test_practice_ch06_extra.py`.
:::

::: mininote
Worked example · [Finding the bank index in an address](#ch06:p01){.withpage}

Count distinct four-byte words per bank in one access phase. Several lanes can read one word by broadcast. Different words in the same bank require additional wavefronts.

For positive `S`, use `mask = ((1 << B) - 1) << (M + S)` and `offset ^ ((offset & mask) >> S)`. The lowest `M` bits stay together. The following checks use address arithmetic.
:::

### Problem 1 · Bank indices (★) {#problem-1-hand-calculation-of-bank-numbers .unnumbered}

Implement `bank_of` and return the bank numbers of byte offsets 0, 4, 128 and 132. Explain why one word of padding changes the bank at the start of the second row.

### Problem 2 · Conflict degree for a column read (★★) {#problem-2-hand-calculation-of-the-conflict-degree-for-a-column-read .unnumbered}

A `tile[32][32]` array of float values (4 B per element) sits in shared memory, and lane `r` reads `tile[r][c]` for a fixed column `c`.

Compare the conflict degree with the row read `tile[c][r]`. Use `conflict_degree` and `column_read_addrs` to verify your two counts.

### Problem 3 · Compute and implement padding (★★★) {#problem-3-hand-calculation-and-coding-of-padding .unnumbered}

Find the smallest padding that eliminates column conflicts in a $32\times32$ FP32 tile. Implement `padded_row_stride` and report the new pitch in elements and the percentage overhead. Can every row still begin with an aligned 16-byte load? Explain the corresponding constraint for `ldmatrix.m8n8.b16` row addresses.

### Problem 4 · Tracing make_swizzle(B,M,S) (★★★) {#problem-4-hand-calculation-of-make_swizzlebms .unnumbered}

An FP16 (2 B per element) tile uses element offsets.
Apply `make_swizzle(3,3,3)` to the element offsets 64, 192, and 448.
What is the swizzled result of each?
Also write `yyy_msk` in hexadecimal.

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

The next four examples work through the addresses in detail. Check your results with `python -m pytest -q exercises/test_practice_ch06_extra.py`.

In the 32-bank model, divide a byte address by four and discard the remainder. Take that word number modulo 32. Count repeated reads of the same word once.

### Worked example · A swizzle in byte units {#worked-example-one-swizzled-offset-by-hand .unnumbered}

Here `make_swizzle(3,3,3)` acts on a **byte** offset. In Practice 11 it acts on an FP16 **element** offset. The distinction changes the size of the group preserved by the low three bits.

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

\(a\) Column $k = 0$. Take the offsets of rows 0 and 1 ($e = 0$).
Write the 4 bits, the XOR, and the bank group before and after the swizzle.

\(b\) Row 1, all four chunks ($k = 0$ to $3$).
Are the bank groups still different after the swizzle?

\(c\) Column $k = 1$, rows 0 and 1.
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

The solutions above trace each address. Compare your intermediate offsets with `exercises/solutions/ex06_extra_solutions.md`.

## ex04 · GEMM tiles, shared memory and registers {#ex04-gemm-tiling-smem-registers-ai}

::: mininote
[Chapter 7](#ch04) · `exercises/problems/ex04_gemm_tiling.md` · `exercises/solutions/ex04_gemm_tiling.py`
:::

:::: practicelabel
Worked example 1 · How many stages fit?

A CTA computes a $128\times256$ output tile in steps of 64 along K. Each stage holds both FP16 input tiles. How much shared memory do four stages need? Can a fifth fit under the 227 KiB opt-in limit?

::: solution
The A tile holds $128\times64$ elements and B holds $64\times256$. At two bytes per element, a stage uses **49,152 B** (48 KiB).

Four stages use **196,608 B** (192 KiB), leaving 35 KiB for barriers, alignment and any separate epilogue storage. A fifth stage would bring the inputs alone to 240 KiB. The 227 KiB limit already accounts for the driver's 1 KiB reservation.
:::
::::

::::: practicelabel
Worked example 2 · Reuse and intensity

Compare FP32 output tiles of width 1, 32, 64 and 128, each as high as it is wide. Counting only the two inputs, which tile first crosses the 9.375 FLOP/B ridge?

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
The grid has $32^2=1{,}024$ blocks. Each requests $(128+128)\times4096\times4=4$ MiB of inputs, for **4 GiB** in total. Reading a full row and column for every output takes $2\times4096^3\times4=$ **512 GiB**. Tiling reduces the requested bytes by a factor of 128.

Six full waves place 888 blocks. That leaves 136 for the seventh, so the grid uses $1{,}024/(7\times148)=$ **98.84%** of the available slots.

Doubling the tile width to 256 cuts the grid to 512 blocks. Only 68 enter the fourth wave, dropping the fraction to **86.49%**. To predict which kernel finishes first, you also need the duration of a wave.
:::
::::

::: callout
Coding lab · `tiled_gemm(A, B, BM, BN, BK)`

Match `A @ B` even when all three dimensions have tails. Compare against `buggy_tiled_gemm` and identify the missing products.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part1.py -k ex04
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

Divide a $128\times128$ FP32 output among threads computing $8\times8$ subtiles. Assume all accumulators and both input vectors for one outer product are live together. Count threads, accumulator registers and registers for all three fragments. Ignore addresses and control state.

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

\(a\) In the code below, the result is wrong when $M = 70$, $K = 70$, $N = 45$, and $BM = BN = BK = 32$. Why is the result wrong?

``` python
for kt in range(K // BK):                      # ← ?
    k0 = kt * BK
    acc += A[m0:m0+BM, k0:k0+BK] @ B[k0:k0+BK, n0:n0+BN]
```

(b) Implement `tiled_gemm(A, B, BM, BN, BK)`. NumPy clips slices at the array boundary. Your loop must still visit the last slice. Compare with `buggy_tiled_gemm` and verify the corrected result with `np.allclose` against `A @ B`.

### Problem 7 · Lower bounds on runtime (★★★) {#problem-7-hand-calculation-of-time-lower-bounds .unnumbered}

(a) For $4096^3$ FP16 GEMM, assume 2,250 TFLOP/s and 8 TB/s. Read each input once and write the output once. Find both time bounds in µs and identify the larger one.

(b) Substitute the [Chapter 1](#ch01:b300-measured) rates of 1,770.6 TFLOP/s and 6,720.7 GB/s. Use that BF16 measurement as a proxy for this exercise. Find the new ridge and explain whether the limiting resource changes.

Answer format: `answer = (compute_us, memory_us, limiter)` for the vendor values.
For part (b), `answer_measured = (compute_us, memory_us, ridge_flop_per_b, limiter)`.
Implementation: `gemm_time_lower_bound_us`, which returns the ridge point as `ridge_flop_per_b`.

### Practice problems {#practice-problems-6 .unnumbered}

1.  [Infer the number of stages from a build log](#ch04:p01){.withpage} ★★
2.  [Narrow a search over 81 configurations](#ch04:p02){.withpage} ★★★
3.  [Identify a kernel from four profiler rows](#ch04:p03){.withpage} ★★★
4.  [Repair a two-dimensional output mapping](#ch04:p04){.withpage} ★★★
5.  [Fix the wait count in a three-stage pipeline](#ch04:p05){.withpage} ★★★★
6.  [Check alignment and the tail for K = 4100](#ch04:p06){.withpage} ★★★★
7.  [Audit a comparison with cuBLAS](#ch04:p07){.withpage} ★★★★

## ex07 · Pipeline stages and barrier phases {#ex07-mbarrier-pipelines-stage-phase-deadlock}

::: mininote
[Chapter 8](#ch07) · `exercises/problems/ex07_mbarrier_pipeline.md` · `exercises/solutions/ex07_mbarrier_pipeline.py`
:::

:::: practicelabel
Worked example 1 · Slot and parity

A four-stage ring has a separate full barrier for each slot. The first transfer in every slot uses phase zero. Find the slot and wait parity for iterations 11, 13 and 4.

::: solution
The remainder `k % 4` selects the slot. The quotient `k // 4` counts earlier uses of that slot. Take its low bit to get the wait parity.

- $11=4\times2+3$ gives **(3, 0)**.
- $13=4\times3+1$ gives **(1, 1)**.
- $4=4\times1+0$ gives **(0, 1)**.

Slot 3 illustrates why a slot index alone is insufficient. Iterations 3, 7 and 11 wait on that slot with parities 0, 1 and 0.
:::
::::

:::: practicelabel
Worked example 2 · When does a full barrier open?

A full barrier expects one arrival. The producer arrives and registers 16,384 bytes. Two transfers complete with 8,192 bytes each. Find the phase bit after each event.

::: solution
The producer's arrival brings the pending count to zero, but all 16,384 bytes are still outstanding. The first completion leaves 8,192 bytes. Only the second takes both counters to zero. The phase bits are therefore **[0, 0, 1]**.

A fresh empty barrier starts at parity 0. The producer tests parity 1 on its first visit, so it can fill the unused slot immediately. On its next visit it must wait for the consumers to finish phase 0.
:::
::::

:::: practicelabel
Worked example 3 · The cost of a shallow pipeline

A load takes eight time units and an MMA takes two. Loads can overlap without limit, but MMAs run in order, one at a time. A slot remains occupied until its MMA ends. When do six tiles finish with eight slots? With two? For 100 tiles, how many slots keep the MMA unit busy after startup?

::: solution
With eight slots all six loads start at time zero. The last MMA finishes at $8+6\times2=$ **20**.

With two slots, tile 2 cannot start loading until tile 0 releases its slot at time 10. Follow the two slots down the table.

| Tile | Slot | Load | MMA |
|--:|--:|:--|:--|
| 0 | 0 | 0–8 | 8–10 |
| 1 | 1 | 0–8 | 10–12 |
| 2 | 0 | 10–18 | 18–20 |
| 3 | 1 | 12–20 | 20–22 |
| 4 | 0 | 20–28 | 28–30 |
| 5 | 1 | 22–30 | 30–32 |

The two six-unit gaps between pairs of MMAs push completion to **32**.

To finish a tile every two units, keep four loads in flight during the eight-unit wait and one tile in the MMA. That takes **five slots**. With 100 tiles the last MMA finishes at $8+100\times2=$ **208**.
:::
::::

::: callout
Coding lab · mbarrier rules and a producer-consumer ring

Track pending arrivals, outstanding bytes and parity for each barrier. Compare the default ring with a wrong producer parity, too few consumer arrivals and a wrong consumer parity.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part2.py -k ex07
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

The function `simulate_pipeline(num_iters, stages, empty_count, consumer_arrivals, producer_parity_fix, consumer_parity_fix)` runs a producer and consumer circular buffer.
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

## ex08 · MXFP8 and NVFP4 quantization, TMEM size, WGMMA vs tcgen05 {#ex08-mxfp8-and-nvfp4-quantization-tmem-size-wgmma-vs-tcgen05}

::: mininote
[Chapter 9](#ch08) · `exercises/problems/ex08_nvfp4_tmem.md` · `exercises/solutions/ex08_nvfp4_tmem.py`
:::

:::: practicelabel
Hand calc 1 · E2M1 rounding to nearest even

E2M1 is a 4-bit float with 1 sign bit, 2 exponent bits, and 1 mantissa bit.
List the positive grid of E2M1 values.
Then quantize 2.4, 2.5, 5.0, 7.3, −0.2, and 0.75.
On an exact tie, round to the neighbor whose code ends in 0 (the even code).

::: solution
**Why are there only 8 grid values?** The positive codes use 3 bits.
Exponent 00 gives the subnormal values 0 and 0.5.
Exponents 01, 10, and 11 give the normal values 1, 1.5, 2, 3, 4, and 6.
So the positive grid is 0, 0.5, 1, 1.5, 2, 3, 4, and 6.

A tie happens when the input sits exactly at the midpoint between two grid values.
Then the even code wins.
The results are:

- 2.4 gives 2, because 2.4 is below the midpoint 2.5.

- 2.5 gives 2, because the tie picks code 100 (even) over code 101 (odd).

- 5.0 gives 4, because the tie picks code 110 (even) over code 111.

- 7.3 gives 6, because values above 6 saturate to the maximum, 6.

- −0.2 gives −0, because \|−0.2\| = 0.2 is below the midpoint 0.25 between 0 and 0.5.

- 0.75 gives 1, because the tie picks code 010 (even) over code 001.

Check: 2.5 is the midpoint of 2 and 3, and the even code 100 is the value 2.
:::
::::

:::: practicelabel
Hand calc 2 · MXFP4 and NVFP4 block scales

A block has amax = 10, where amax is the largest absolute value in the block.
MXFP4 uses blocks of 32 elements and an E8M0 scale.
E8M0 is an 8-bit scale that holds only a power of 2.
NVFP4 uses blocks of 16 elements and an E4M3 scale, which is an 8-bit float with 3 mantissa bits and a maximum of 448.
Find the restored value of 10 and its error for each format.
Then find the average bits per element for MXFP8, MXFP4, and NVFP4.

::: solution
**MXFP4.** The scale is a power of 2.
The largest power of 2 in E2M1 is 4 = 2², so the exponent is reduced by 2: scale = $2^{\mathrm{floor}(\log_{2} 10) - 2} = 2^{3 - 2} = 2$. Then 10 ÷ 2 = 5, which sits exactly between 4 and 6.
The even code wins, so 5 rounds to 4.
The restored value is 4 × 2 = **8**, and the error is **2 (20%)**.

**NVFP4.** The ideal scale is amax ÷ 6 = 10 ÷ 6 = 1.6667, because 6 is the largest E2M1 value.
In E4M3, numbers from 1 to 2 are spaced 1/8 = 0.125 apart.
The nearest value to 1.6667 is **1.625**.
Then 10 ÷ 1.625 ≈ 6.15 saturates to 6, so the restored value is 6 × 1.625 = **9.75**, and the error is **0.25 (2.5%)**.

**Bits per element.** Add the element bits and the scale bits per block divided by the block size.
MXFP8 gives 8 + 8/32 = **8.25 bit/element**.
MXFP4 gives 4 + 8/32 = **4.25 bit/element**.
NVFP4 gives 4 + 8/16 = **4.5 bit/element**.

Check: 8 is 2 away from 10, and 9.75 is 0.25 away from 10.
So NVFP4 has the smaller error.
:::
::::

:::: practicelabel
Hand calc 3 · TMEM size

TMEM (Tensor Memory) is the on-chip memory of one SM. It holds matrix accumulators, and it can also hold some MMA operands and scales.
This exercise counts only the accumulators.
Each SM has 128 lanes, 512 columns, and 4 B per cell.
Find the total capacity in B/SM and KiB/SM. Then find the number of columns that tcgen05.alloc reserves for a 128 × 192 FP32 accumulator.
Then find how many accumulators fit at once for N = 128 and for N = 256.

::: solution
**Total size.** The capacity is 128 lanes × 512 columns × 4 B/(lane·column) = 262,144 B/SM. That is **256 KiB/SM**.

**Allocated columns.** The accumulator needs 192 columns, one for each of its N values.
By default, tcgen05.alloc takes a power of 2 from 32 to 512 columns.
The smallest power of 2 that holds 192 is 256.
So the allocation is **256 columns**.
With the `.exclusive` qualifier, any multiple of 32 is allowed, so 192 columns fit exactly.

**Accumulators at once.** Each FP32 value takes one column.
For N = 128, one accumulator takes 128 columns, so 512 ÷ 128 = **4 accumulators per SM**.
For N = 256, one accumulator takes 256 columns, so 512 ÷ 256 = **2 accumulators per SM**.

Two accumulator buffers let the epilogue (the final step that writes results out) overlap with the MMA of the next tile.

Check: 4 × 128 = 512 and 2 × 256 = 512, so both cases use all 512 columns.
:::
::::

::: callout
Coding lab · E2M1, E4M3, and NVFP4 quantization

Implement E2M1 rounding to nearest even, the E4M3 block scale, and NVFP4 block quantization with blocks of 16.
Then check the scale rule.
If amax is at most 1,344, doubling every input doubles every restored value.
If amax is above 2,688, the scale stops at the E4M3 maximum of 448.
Then amax 2,688 and amax 5,376 both restore to 2,688.
If amax is below about 0.094, the scale falls into the subnormal range of E4M3, so the doubling rule can fail.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part2.py -k ex08
```

::: mininote
Worked example · [Fitting NVFP4 scales and accumulators into TMEM](#ch08:p01){.withpage}
:::

This is a CPU exercise.
It covers only the numeric rules: formats, rounding, and size calculations.

### Problem 1 (easy) · The E2M1 value grid and rounding {#problem-1-easy-the-e2m1-value-grid-and-rounding .unnumbered}

E2M1 is a 4-bit floating-point format.
It has 1 sign bit, 2 exponent bits, and 1 mantissa bit.
The exponent bias is 1.

\(a\) List the 8 non-negative values that E2M1 can represent. (b) Quantize the values 2.4, 2.5, 5.0, 7.3, $-0.2$, and 0.75 with round-to-nearest-even.
This rule rounds to the nearest representable value, and on an exact midpoint tie it picks the neighbor whose code is even.

Hint: For a positive 3-bit code `(e, m)`, where the exponent $e$ is in $\{0, 1, 2, 3\}$ and the mantissa bit $m$ is in $\{0, 1\}$, the rule is as follows.
If $e = 0$, the value is a subnormal number (a very small number near 0) equal to $m \times 0.5$. If $e \ge 1$, the value is $(1 + m/2) \times 2^{e-1}$. A tie happens at the midpoint between two neighboring values.
A value above 6 saturates to the maximum value, 6.
Implementation: `e2m1_grid()` and `quantize_e2m1(x)`.
Self-check format: (a) a list of 8 values. (b) 6 numbers.

### Problem 2 (easy) · The MXFP4 block scale factor (UE8M0) {#problem-2-easy-the-mxfp4-block-scale-factor-ue8m0 .unnumbered}

The OCP MX format (the open microscaling standard) groups 32 elements into one block.
It uses a **UE8M0** scale factor (8 unsigned exponent bits and 0 mantissa bits), so the scale factor is always a power of 2.

Let `amax` be the largest absolute value in the block.
Then $\mathrm{scale} = 2^{\lfloor \log_2 \mathrm{amax} \rfloor - 2}$, where $2$ is $\lfloor \log_2 6 \rfloor$, the exponent of the largest E2M1 value ($6$).

When the block’s `amax` is 10, find (a) the scale exponent and the scale.
Then find (b) the value that you get when you quantize 10 and then restore it, and the absolute error, $|\mathrm{restored\ value} - 10|$.

Hint: Divide 10 by the scale, round the result to E2M1, and then multiply by the scale again.
Implementation: `mx_scale_exponent(amax)` and `mxfp4_quantize_block(block)`.
Self-check format: (exponent, restored value, error).

### Problem 3 (medium) · NVFP4 with a UE4M3 scale factor and blocks of 16 {#problem-3-medium-nvfp4-with-a-ue4m3-scale-factor-and-blocks-of-16 .unnumbered}

NVFP4 uses blocks of 16 elements with a **UE4M3** scale factor (unsigned FP8 E4M3, bias 7, 3 mantissa bits, maximum value 448).
The block scale factor is $\mathrm{scale} = \mathrm{UE4M3}(\mathrm{amax}/6)$.

The real NVFP4 format also applies one FP32 tensor scale across the whole tensor (section 7.2 of chapter 9).
This problem uses only the block scale factor, with the tensor scale set to 1.

\(a\) Find the scale when amax = 10. (b) Compare the restored value of 10 and its absolute error with the results of Problem 2. (c) How do you handle a block of all zeros so that it does not produce NaN (not a number)?

Hint: $10/6 = 1.6667$ lies in the exponent-0 range, where the mantissa spacing is $1/8$. Then $1.6667 / 0.125 = 13.33$, which rounds to 13, so the UE4M3 scale factor is $13 \times 0.125 = 1.625$.
Implementation: `round_e4m3(v)`, `nvfp4_block_scale(amax)`, `nvfp4_quantize_block(block)`, and `compare_mx_nvfp4(block)`.
Self-check format: (scale, restored value, error), and the two `amax_err` values from `compare_mx_nvfp4`.

### Problem 4 (medium) · Bits per element {#problem-4-medium-bits-per-element .unnumbered}

Find the average number of bits per element, including the scale, for each of the following formats.

- MXFP8: E4M3 with 8 bits per element, blocks of 32 elements, and an 8-bit scale per block.

- MXFP4: E2M1 with 4 bits per element, blocks of 32 elements, and an 8-bit scale per block.

- NVFP4: E2M1 with 4 bits per element, blocks of 16 elements, and an 8-bit scale per block.

Hint: Calculate `element bits (bit/element)` $+$ `scale bits (bit/block)` $\div$ `block size (elements/block)`.
Implementation: `bits_per_element(elem_bits, block, scale_bits=8)`.
Self-check format: Three averages of bits per element (bit/element).

### Problem 5 (hard) · Size the TMEM {#problem-5-hard-size-the-tmem .unnumbered}

TMEM (Tensor Memory) is a memory that Blackwell SMs use only for matrix accumulators.
Each SM has 128 lanes, 512 columns, and 4 B per cell.

\(a\) What is the total TMEM capacity per SM, in B/SM and in KiB/SM? (b) For a 128 × 192 FP32 accumulator, how many columns/CTA must you allocate with `tcgen05.alloc`?
The count must be a power of 2, with a minimum of 32 columns/CTA. (c) How many accumulator buffers fit in TMEM at the same time for N = 128 and for N = 256? (d) Explain why two buffers matter for overlapping the epilogue (the final step that writes outputs out).

Hint: An M × N FP32 accumulator uses M TMEM lanes and N TMEM columns.
Here $M = 128$.
Implementation: `tmem_total_bytes()`, `tmem_alloc_columns(n)`, and `max_acc_stages(n_tile)`.
Self-check format: (a) an integer, (b) an integer, (c) two integers.

### Problem 6 (hard) · WGMMA versus tcgen05: concepts and register pressure {#problem-6-hard-wgmma-versus-tcgen05-concepts-and-register-pressure .unnumbered}

\(a\) WGMMA is the Hopper matrix multiply instruction that works on a warpgroup (4 consecutive warps, or 128 threads).
Each element of a 64 × 256 FP32 accumulator (4 B per element) takes one 32-bit register.
How many registers/thread does this accumulator use with WGMMA, and how many registers/thread does it use with `tcgen05`, the Blackwell matrix instruction that one thread issues?

\(b\) Fill in a comparison table of the two instructions.
Compare where the accumulator lives, who issues the instruction, how completion is signaled, where the A operand lives, and the width of M.

Hint: With WGMMA, the 128 threads of the warpgroup share the accumulator in their registers.
With tcgen05, one thread issues the instruction, and the result goes to TMEM.
Implementation: `accumulator_regs_per_thread_wgmma(m, n)` and `wgmma_vs_tcgen05_facts()`.
Self-check format: (a) an integer, (b) a nested dictionary.

### Problem 7 (hard) · Coding tensor-wide NVFP4 quantization and error properties {#problem-7-hard-coding-tensor-wide-nvfp4-quantization-and-error-properties .unnumbered}

Use `quantize_nvfp4_tensor(x)` to quantize and restore a 1-D tensor whose length is a multiple of 16.
Check the following.

\(a\) The output has the same length as the input, and every block lies on the grid `scale × E2M1 grid`. (b) A block of zeros restores to zeros. (c) When you double the whole input, the restored values double exactly.
This is scale proportionality.

Scale proportionality holds only when the maximum value of x is at most 2688, and you exclude the subnormal range.
If amax is above 2688, the block scale saturates at 448, the maximum E4M3 value, and proportionality breaks.
For (c), choose an input whose maximum is at most 1344.

Hint: (c) holds because the UE4M3 scale factor also doubles (its exponent goes up by 1).
This holds when you exclude the subnormal range and the maximum is at most 2688.
Implementation: `quantize_nvfp4_tensor(x, block=16)`.
Self-check format: Three boolean values.

### Practice problems {#practice-problems-8 .unnumbered}

1.  [Fit NVFP4 accumulators and scales in TMEM](#ch08:p01){.withpage} ★★
2.  [Recover the rows missing after an epilogue change](#ch08:p02){.withpage} ★★★
3.  [Trace the accumulate flag for a long reduction](#ch08:p03){.withpage} ★★★
4.  [Compute multicast masks and arrival counts](#ch08:p04){.withpage} ★★★★
5.  [Locate the blocks that quantize to zero](#ch08:p05){.withpage} ★★★★
6.  [Choose compilation targets for B200 and B300](#ch08:p06){.withpage} ★★★★
7.  [Compare shared memory and barrier counts for one and two CTAs](#ch08:p07){.withpage} ★★★★★

## ex10 · HBM traffic of kernel fusion {#ex10-hbm-traffic-of-kernel-fusion}

::: mininote
[Chapter 10](#ch10) · `exercises/problems/ex10_fusion_traffic.md` · `exercises/solutions/ex10_fusion_traffic.py`
:::

:::: practicelabel
Hand calc 1 · HBM bytes of RMSNorm with a residual

RMSNorm (a layer that divides each row by its root mean square) runs after a residual add.
Run the four steps (add, mean square, normalize, scale) as four separate kernels (unfused), and then as one fused kernel.
For M = D = 8,192 in BF16, what are the HBM bytes moved and the expected run time at the measured B300 copy bandwidth of 6.22 TB/s per GPU (chapter 1)?

::: solution
The unfused version writes each intermediate tensor to HBM and reads it back.
We count the elements that each kernel moves, and then multiply by 2 B per element.
M is the number of rows, and D is the row length.

1.  Residual add: read x and r (2MD), write h (MD).
    Total **3MD** elements.

2.  Mean square: read h (MD), write one value per row (M).
    Total **MD + M** elements.

3.  Normalize: read h and the row values (MD + M), write the normalized result (MD).
    Total **2MD + M** elements.

4.  Scale: read the normalized result and w (MD + D), write y (MD).
    Total **2MD + D** elements.

- Unfused: 8MD + 2M + D = 536,895,488 elements.
  At 2 B/element, the traffic is 536,895,488 elements × 2 B/element = **1,073,790,976 B**.

- Fused: read x and r (2MD), read w (D), and write y and h (2MD).
  That totals 4MD + D = 268,443,648 elements, so the traffic is 268,443,648 elements × 2 B/element = **536,887,296 B**.

- Time = bytes ÷ 6.22 TB/s per GPU. Unfused: **172.6 µs**.
  Fused: **86.3 µs**.
  The speedup is **2.00×**.

Measured on B300: a large copy kernel reaches 6.22 TB/s (chapter 1).
The times above are a model of this kernel built on that measured rate.

The gain comes from the removed writes and reads of the intermediate tensors.
It does not come from fewer arithmetic operations.

Check: 536,895,488 elements × 2 B/element = 1,073,790,976 B.
:::
::::

:::: practicelabel
Hand calc 2 · When fusion does not help: a compute-bound GEMM

A GEMM (general matrix-matrix multiply) with M = N = K = 8192 in BF16 is followed by a bias add.
Fusion puts the bias add into the epilogue, which is the last stage of the GEMM kernel.
How much does the total time drop?
Use the vendor BF16 peak of 2,250 TFLOP/s per GPU and the measured HBM copy bandwidth of 6.22 TB/s per GPU.

::: solution
1.  Arithmetic intensity (AI) is FLOP per byte of HBM traffic.
    AI = 2 · 8192³ FLOP ÷ (3 · 8192² · 2 B) = 8192 / 3 ≈ **2,731 FLOP/B**.
    The ridge point of BF16 is 2,250 TFLOP/s ÷ 8 TB/s = 281.3 FLOP/B, from the vendor peaks.
    The GEMM is far above the ridge point, so it is compute-bound.

2.  GEMM time = 2 · 8192³ FLOP ÷ 2,250 TFLOP/s = **488.7 µs**.
    The bias add reads and writes M · N elements, which is 2 × 8192² × 2 B = 268,435,456 B. At 6.22 TB/s, that takes **43.2 µs**.

3.  The saving is 43.2 µs ÷ (488.7 µs + 43.2 µs) = **8.1%**, not 2 times.
    Fusion removes only the HBM round trip of the separate elementwise kernel.

With the vendor peak of 8 TB/s instead, the bias add takes 33.6 µs, and the saving is 6.4%.
The GEMM is still compute-bound.

Measured on B300: a BF16 GEMM with M = N = K = 8,192 reaches 1,770.6 TFLOP/s per GPU at its best run, which is 79% of the vendor peak (chapter 1).
At that rate the GEMM takes 2 · 8192³ FLOP ÷ 1,770.6 TFLOP/s = 621.0 µs, and the saving falls to 43.2 µs ÷ 664.2 µs = 6.5%.

Check: 43.2 µs ÷ 531.9 µs gives the 8.1% saving.
:::
::::

:::: practicelabel
Hand calc 3 · Fusion removes launch overhead at decode

A decode step (the step that makes one new token) has M = 1 and D = 4096.
Assume that each kernel launch costs 5 µs.
A kernel launch is the fixed time to start one kernel on the GPU. What are the times of the unfused version with 4 kernels and of the fused version with 1 kernel?

::: solution
**Why does launch time dominate here?** The data is tiny.
With M = 1 and D = 4,096, the unfused kernels move 8MD + 2M + D = 36,866 elements (73,732 B/step), which takes 0.0119 µs/step at 6.22 TB/s per GPU.

The fused kernel moves 4MD + D = 20,480 elements (40,960 B/step), which takes 0.0066 µs/step.
Fusion saves only about 0.005 µs/step of memory time, so launch overhead dominates.

- Unfused: 4 kernels/step × 5 µs/kernel = **20 µs/step**.

- Fused: 1 kernel/step × 5 µs/kernel = **5 µs/step**.

The speedup is 4 times.
It comes from fewer kernel launches.
The byte saving is only about 0.005 µs, so it does not matter at this size.
A CUDA graph (a recorded set of kernel launches that replays with one call) removes most of this launch time for small kernels.

Check: 20 µs ÷ 5 µs = 4, which is the number of kernels in the unfused version.
:::
::::

::: callout
Coding lab · `rmsnorm_residual_eager(x, r, w), rmsnorm_residual_fused(x, r, w)`

Use the HBM traffic counter to confirm that both versions give the same result.
The counted bytes must match the hand formula exactly.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part2.py -k ex10
```

::: mininote
Worked example · [Counting the traffic from a single cast in RMSNorm](#ch10:p01){.withpage}
:::

This exercise covers fusion, which combines several operations into one kernel so intermediate results skip round trips to HBM (high-bandwidth memory, the GPU’s main memory).

Default assumptions: BF16 data (2 B per element) on the reference B300 (SM103).
Its vendor HBM bandwidth is 8 TB/s per GPU (SI decimal: 1 TB/s = $10^{12}$ B/s, 1 GB/s = $10^{9}$ B/s).

The measured copy rate of this B300 is 6.2217 TB/s per GPU (6221.7 GB/s per GPU), which Problems 2 and 4 use for hand calculations.
Problem 5 uses an achieved efficiency of 0.8, giving 6.4 TB/s per GPU (**achieved efficiency is an adjustable assumption**).

### Problem 1 (easy) · Bytes moved by RMSNorm with a residual {#problem-1-easy-bytes-moved-by-rmsnorm-with-a-residual .unnumbered}

Run `h = x + r; ms = mean(h)`$^{2}$`; n = h·rsqrt(ms+eps); y = n·w` as four separate operations, keeping `y` and `h` (for the next residual connection) as outputs.
When $M = D = 8192$, find (a) the elements and bytes (B) that the unfused version reads and writes in HBM, (b) the same for the fused version, and (c) the ratio of the two byte totals (as a multiplier, such as 2.0×).

Hint: For each operation, count both the input reads and the output writes.
The fused version reads the external inputs (x, r, w) and writes only the final outputs (y, h). `ms` is a vector of M elements, and `w` is a vector of D elements.
Implementation: `chain_elems("rmsnorm", m, d)` and `chain_bytes(chain, m, d, bpe=2)`.
Self-check format: `(unfused_bytes, fused_bytes)`, which is about 1.00 GiB (1.074 × $10^{9}$ B) and 0.50 GiB (0.537 × $10^{9}$ B).

### Problem 2 (easy) · Expected time and speedup {#problem-2-easy-expected-time-and-speedup .unnumbered}

Use the two byte totals from Problem 1 to find the expected memory-bound time (µs) and the speedup (×) on the B300 at the measured copy rate of 6.2217 TB/s per GPU (achieved efficiency 1.0).
Then find the same values at the vendor bandwidth of 8 TB/s per GPU with an achieved efficiency of 0.8.

Hint: $\text{time} = \text{bytes} / (\text{eff} \cdot \text{BW})$. When the bandwidth and efficiency are the same, the speedup equals the ratio of the bytes.
Implementation: `predicted_time_us(nbytes, bw_tbps, eff=0.8)` and `predicted_speedup(chain, m, d)`.
Self-check format: On B300 at 6.2217 TB/s per GPU, unfused ≈ 172.6 µs and speedup ≈ 2.0×.

### Problem 3 (medium) · Three other chains {#problem-3-medium-three-other-chains .unnumbered}

Write the element counts of the unfused and fused versions as formulas, and find the speedup (×) for these three chains:

- RoPE (rotary position embedding).
  It uses the Hugging Face `rotate_half` style.
  The cos and sin tables are expanded to $M \times D$.

- SwiGLU, a gated activation.
  It has three operations, because silu is written as a sigmoid and a multiply.

- AdaLN (adaptive LayerNorm).
  It applies a conditional scale and shift.
  The steps are LayerNorm statistics, then normalization, then `·(1+scale)+shift`.

Hint: RoPE reads `x` twice.
It writes and then reads the intermediate `xr`, `a`, and `b`.
Each intermediate tensor costs one write and one read.
Implementation: `chain_elems("rope"|"swiglu"|"adaln", m, d)`.
Self-check format: Ratios of about 2.75, 2.67, and 2.5.

### Problem 4 (medium) · When fusion does not help: a compute-bound GEMM {#problem-4-medium-when-fusion-does-not-help-a-compute-bound-gemm .unnumbered}

A BF16 (2 B per element) GEMM with $M = N = K = 8{,}192$ does $2MNK$ FLOP and moves $(MK + KN + MN) \times 2$ B of data.
The B300 dense BF16 peak is 2250 TFLOP/s per GPU (vendor value).

\(a\) Find the arithmetic intensity (FLOP/B) and the ridge point (FLOP/B).
Decide whether the GEMM is compute-bound or memory-bound.

\(b\) After the GEMM, a separate bias-add kernel reads and writes $MN$ elements.
Use the measured copy rate of 6.2217 TB/s per GPU for the bias add.
If you fuse this bias-add into the epilogue (the final stage of the GEMM), find the percent by which the total time drops.

\(c\) (measured roof) Repeat part (a) using the measured compute roof of chapter 1, 1,770.6 TFLOP/s per GPU, and the measured copy rate of 6,221.7 GB/s per GPU as the bandwidth.
Using the same copy rate keeps the bandwidth basis consistent across parts (b) and (c).
Find the new ridge point (in FLOP/B) and say whether the GEMM is still compute-bound.

Hint: Fusion removes only the time of the separate pointwise kernel.
The GEMM itself is compute-bound, so its time stays the same.
Implementation: `roofline_bound(flops, nbytes, peak_flops, bw)`, `kernel_time(...)`, and `epilogue_fusion_gain(m, n, k)`.
Self-check format: (“compute”, arithmetic intensity ≈ 2731 FLOP/B, ridge ≈ 281 FLOP/B), and a saving of ≈ 8.1%.
For part (c), the measured ridge is ≈ 284.6 FLOP/B, and the GEMM is still compute-bound.

### Problem 5 (hard) · Launch-bound: a small tensor {#problem-5-hard-launch-bound-a-small-tensor .unnumbered}

This is a decode step with $M = 1$ and $D = 4096$ for RMSNorm with a residual connection.
Assume a launch overhead of 5 µs per kernel (**an assumption**).
Find the expected time (µs) and the speedup (×) for the unfused version (4 kernels) and the fused version (1 kernel), and explain why this speedup differs from the 2× in Problem 2.

Hint: The bytes are so few that `bytes/BW` is only about 0.01 µs (0.0115 µs unfused and 0.0064 µs fused at 6.4 TB/s per GPU).
The total time depends on `number of kernels × launch overhead`.
This is also why CUDA Graph, which records a sequence of kernel launches and replays it in one call, has a big effect in the decode step.
Implementation: `chain_time_us(nbytes, n_kernels, bw_tbps=8.0, launch_us=5.0, eff=0.8)`.
Self-check format: (unfused µs, fused µs, ratio) ≈ (20.01, 5.01, 4.0).

### Problem 6 (hard) · Find the bug: when a row does not fit in registers {#problem-6-hard-find-the-bug-when-a-row-does-not-fit-in-registers .unnumbered}

Find a counterexample to the claim that a fused version always moves $4MD$ elements ($8MD$ B in BF16).
One CTA holds one row in registers in FP32 (4 B per element), and the register budget is 64 KiB/CTA (65,536 B/CTA).

\(a\) Find the largest row length D (in elements) that fits this budget. (b) When $D = 32768$ ($M = 8192$), the second pass must read `h` again.
Find how the element count and the speedup of the fused version change.

Hint: The normalization cannot start until the sum reduction finishes.
So if the row does not fit, you must read it one more time.
Implementation: `row_fits_in_regs(d)` and `rmsnorm_fused_elems(m, d, row_fits)`.
Self-check format: (the largest D = 16384), the element count `5MD + D`, and a speedup of about 1.6.

### Problem 7 (hard) · Instrument the kernel to count bytes {#problem-7-hard-coding-count-the-traffic-with-a-counter .unnumbered}

Use only the HBM traffic counters that the solution module defines (`Hbm.load` and `Hbm.store`).
Build an eager implementation, which runs one operation at a time, and a fused implementation, which combines them all.
Check that (a) the numeric results match, and (b) the recorded bytes match the formulas in Problem 1 exactly.
Use 4 B per element for float32.

Hint: The fused implementation reads three inputs and stores two outputs.
The intermediate values are local variables.
Implementation: `rmsnorm_residual_eager(x, r, w)` and `rmsnorm_residual_fused(x, r, w)`, which both return `(y, h, bytes)`.
Self-check format: Check that the two byte values equal `4·(8MD+2M+D)` and `4·(4MD+D)`.

### Practice problems {#practice-problems-9 .unnumbered}

Use the stated launch overhead and efficiency for these estimates. The profiler excerpts are illustrative.

1.  [Account for a cast in RMSNorm](#ch10:p01){.withpage} ★★
2.  [Choose between expanding and looking up RoPE coefficients](#ch10:p02){.withpage} ★★
3.  [Find when launch time stops dominating decode](#ch10:p03){.withpage} ★★★
4.  [Check the autotuner’s fastest kernel](#ch10:p04){.withpage} ★★★
5.  [Fit shape buckets under an eight-compile limit](#ch10:p05){.withpage} ★★★
6.  [Catch two backward errors with `gradcheck`](#ch10:p06){.withpage} ★★★★
7.  [Write a two-pass kernel for a 32,768-element row](#ch10:p07){.withpage} ★★★★

## ex09 · Online softmax and FlashAttention {#ex09-online-softmax-and-flashattention}

::: mininote
[Chapter 11](#ch09) · `exercises/problems/ex09_online_softmax.md` · `exercises/solutions/ex09_online_softmax.py`
:::

:::: practicelabel
Hand calc 1 · Online softmax: (m, l) for each tile

Online softmax is a softmax that reads the scores one tile at a time.
A tile is a group of consecutive values.
It keeps a running maximum m and a running sum l.
For the scores \[2, 5, 3, 7, 1, 4\] and a tile size of 3, what are (m, l) after tile 1 and after tile 2?

::: solution
**Why do we subtract the maximum?** The exponential (exp) of a large score overflows.
So the sum uses exp(x − m), where m is the largest score seen so far.
When a new tile has a larger maximum, the old sum used the old maximum.
We multiply it by e$^{\mathrm{m\_old - m\_new}}$ to move it to the new maximum, and then we add the new tile.

1.  Tile 1, \[2, 5, 3\]: the maximum is m = 5.
    The sum is l = e$^{-3}$ + e$^{0}$ + e$^{-2}$ = 0.04979 + 1 + 0.13534 = **1.18512**.

2.  Tile 2, \[7, 1, 4\]: the new maximum is m = 7.
    The factor for the old sum is e$^{5-7}$ = e$^{-2}$ = 0.13534, so the old sum becomes 1.18512 × 0.13534 = 0.16039.
    The new tile adds 1 + e$^{-6}$ + e$^{-3}$ = 1 + 0.00248 + 0.04979 = 1.05227.
    The new sum is l = 0.16039 + 1.05227 = 1.21266 with these rounded terms, and 1.21265 with the unrounded terms.
    So l = **1.21265**.

Check: with the global maximum m = 7, the one-pass sum of exp(x − 7) over all six scores is also 1.21265.
:::
::::

:::: practicelabel
Hand calc 2 · Two tiles by hand with a scalar V

Take scores = \[0, 2 \| 4, 4\] and V = \[1, 2 \| 3, 4\], with head dimension 1 and tile size 2.
The bar marks the tile boundary.
The output O is the running weighted sum of V before the division by l.
After tiles 1 and 2, what are (m, l, O), and what is the final output O / l?

::: solution
**Why do we divide only once, at the end?** While the tiles run, the full sum l is not known yet.
So we add up the numerator O only.
When a new maximum appears, l and O both get the same factor $\alpha$ = e$^{\mathrm{m\_old - m\_new}}$. After the last tile, we divide O by l one time.

1.  Tile 1: m = 2, l = e$^{-2}$ + 1, and O = e$^{-2}$ · 1 + 1 · 2 = e$^{-2}$ + 2.

2.  Tile 2: the new maximum is m = 4, so $\alpha$ = e$^{2-4}$ = e$^{-2}$. Then l = $\alpha$(e$^{-2}$ + 1) + 2 = e$^{-4}$ + e$^{-2}$ + 2, and O = $\alpha$(e$^{-2}$ + 2) + 1 · 3 + 1 · 4 = e$^{-4}$ + 2e$^{-2}$ + 7.

3.  Output: O / l = (0.018316 + 0.270671 + 7) / (0.018316 + 0.135335 + 2) = 7.288987 / 2.153651 = **3.3845**.

The direct softmax of \[0, 2, 4, 4\], multiplied by V = \[1, 2, 3, 4\], gives the same value.
The division happens once, after the loop.
:::
::::

:::: practicelabel
Hand calc 3 · Tiles that a causal mask skips

A causal mask (a rule that hides every key after the current token) sets those scores to negative infinity.
For n = 1024 and square tiles of B = 128, how many tiles must the kernel compute, and what share of all tiles is that?

::: solution
**Why can the upper tiles be skipped?** The softmax gives each hidden score a probability of 0.
A tile above the diagonal holds only hidden scores, so the kernel does not need to load or compute it.

The sequence has n = 1,024 tokens.
Dividing by B = 128 gives t = 1,024 ÷ 128 = **8 tiles** along each axis.
The full grid has 8 × 8 = 64 tiles.
The tiles on and below the diagonal number 1 + 2 + … + 8 = t(t + 1) / 2 = **36 tiles**.

So the kernel computes 36 ÷ 64 = **56.25%** of the tiles.
For large t, the share (t + 1) / (2t) goes to 50%.

Check: 36 ÷ 64 = 0.5625, which is 56.25%.
:::
::::

::: callout
Coding lab · `streaming_attention(Q, K, V, block, causal)`

Implement attention that streams K and V in tiles and updates (m, l, O) at each tile.
It must match the naive result within 1e-9.
Then read three buggy variants and sort each symptom by its cause.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part2.py -k ex09
```

::: mininote
Worked example · [Finding a log-base error in split-KV attention](#ch09:p04){.withpage}
:::

The solution runs on the CPU with NumPy.

Online softmax computes a softmax in a single pass over the data, one tile at a time.
It keeps a running maximum `m` and a running sum `l`, and it fixes the old sum each time the maximum grows.
FlashAttention uses this idea to compute attention without storing the full N × N matrix.

### Problem 1 (easy) · Running maximum and sum for each tile {#problem-1-easy-hand-calculation-of-m-l-for-each-tile .unnumbered}

Stream the score vector `[2, 5, 3, 7, 1, 4]` in tiles of size 3.
After each tile, write the running max `m` and the running sum `l` (the sum of $\exp(x - m)$ scaled to the current `m`), both as formulas and as numbers.

Check that the final $(m, l)$ matches computing the maximum and $\Sigma\exp(x - \max)$ over the full vector at once.

Hint: When a new tile raises the maximum, multiply the old `l` by $\exp(m_{\text{old}} - m_{\text{new}})$.
Implementation: `online_stats(scores, tile) -> [(m, l), ...]`.
Self-check format: A list of two $(m, l)$ pairs.
The first `m` is 5.0.

### Problem 2 (medium) · Implement streaming attention {#problem-2-medium-implement-streaming-attention .unnumbered}

Stream the K and V matrices in blocks of `block` rows, updating `m`, `l`, and `O` as you go.
Check that the maximum absolute error against standard attention (which stores the full intermediate matrices S and P) is below `1e-9` in float64.

Also support a causal mask option, which hides keys that come after the current query position.

Hint: If a row has not seen any valid value yet, $m = -\infty$. Then $(-\infty) - (-\infty)$ gives NaN. Use a safe value, `m_safe`, to avoid this.
Do the final division only once, after the loop.
Implementation: `streaming_attention(Q, K, V, block=16, causal=False)`.
Reference: `naive_attention(Q, K, V, causal)`.
Self-check format: The maximum absolute error (a real number).

### Problem 3 (medium) · Hand calculation over two tiles with scalar V {#problem-3-medium-hand-calculation-over-two-tiles-with-scalar-v .unnumbered}

Take head dimension $d = 1$ and tile size 2.
The inputs are `scores = [0, 2 | 4, 4]` and `V = [1, 2 | 3, 4]`, where `|` marks the tile boundary.

Here `O` is the running output sum that you have not yet divided by `l`.
After tile 1 and after tile 2, write $(m, l, O)$ using powers of $e$. Then find the final output $O/l$ and compare it with the standard calculation.

Hint: At tile 2, the factor $\alpha = e^{2-4} = e^{-2}$ multiplies both `l` and `O`.
Implementation: `hand_two_tile_output() -> float`.
Self-check format: One real number ($\approx 3.384$).

### Problem 4 (hard) · Find the bug: three wrong versions {#problem-4-hard-find-the-bug-three-wrong-versions .unnumbered}

Read the three variants of `streaming_attention(..., bug=...)`: “no_rescale_O”, “no_rescale_l”, and “no_max”. For each one, explain (a) which line of code is missing, (b) under which conditions the error appears, and (c) the symptom in the output (wrong values, row sums not equal to 1, or inf or NaN).

Use inputs with large scores (`Q*30, K*20`).
Confirm that only the `no_max` variant blows up into infinity (inf) or NaN, and that the correct implementation keeps finite values.

Hint: If there is only one tile, the two rescale bugs do not show up.
Implementation: The bug variants use the `bug` argument of `streaming_attention`.
Write your own code that compares the error of each variant.
Self-check format: A table with, for each variant, whether the error is greater than `1e-3` and whether the output is finite.

### Problem 5 (medium) · Tiles that a causal mask skips {#problem-5-medium-tiles-that-a-causal-mask-skips .unnumbered}

For a sequence of length $n = 1024$ and square tiles of size $B = 128$, find the number of tiles that the causal mask (which hides keys after the current position) requires you to compute.
Give the result as a percent of all tiles.
Also write the closed form for $n/B = t$.

Also count the tiles for a non-square case, with $B_r = 64$ (rows per Q tile) and $B_c = 32$ (columns per K/V tile).

Hint: If the first column of a K tile comes after the last row of the Q tile, the whole K tile is masked.
Implementation: `causal_tiles(n, br, bc) -> int`.
Self-check format: An integer (36 for the square case, and 64 for the non-square case).

### Problem 6 (hard) · Memory and FLOP that the backward pass saves {#problem-6-hard-memory-and-flop-that-the-backward-pass-saves .unnumbered}

Take $n = 16384$, $\mathrm{heads} = 32$, $\mathrm{batch} = 1$, and $d = 128$, with BF16 data (2 B per element).

\(a\) Find the memory that standard attention saves for the backward pass (Q, K, V, O, and the attention probability matrix P), in B and in GiB ($2^{30}$ B). (b) Find the memory that FlashAttention saves (Q, K, V, O, and one FP32 4-B logsumexp value $L = m + \log l$ per row), in B and in GiB. (c) For one head, find the ratio of backward to forward matmul FLOP, and describe the effect of a causal mask.

Hint: FlashAttention does not store `P`.
Instead, the backward pass recomputes $QK^{\mathsf{T}}$. This trades memory for FLOP. As a result, the backward pass runs the matmul 5 times.
Implementation: `backward_saved_bytes(n, d, heads, batch, bytes_per=2, flash=True)` and `attention_flops(n, d, causal, kind)`.
Self-check format: (a) and (b) are integer byte counts (B) and their GiB ($2^{30}$ B) values. (c) is the backward/forward FLOP ratio, 2.5×.

### Problem 7 (hard) · Recompute P from the logsumexp {#problem-7-hard-recompute-p-from-the-logsumexp .unnumbered}

Show with code that if the forward pass saves only one value per row, $L = m + \log l$, the backward pass can recompute a tile of `S` and then restore the exact softmax probabilities with $P = \exp(S - L)$.

Hint: $L = \log \sum \exp(S)$, so $\exp(S - L)$ is the softmax by definition.
Implementation: `row_logsumexp(S)` and `recompute_P(S_tile, L)`.
Self-check format: The maximum absolute error against standard softmax (below `1e-12`).

### Practice problems {#practice-problems-10 .unnumbered}

These profiles and bug reports are teaching examples. You can work through them on paper.

1.  [Interpret 93% DRAM and 21% SM throughput](#ch09:p01){.withpage} ★★
2.  [Find the missing rescale on long sequences](#ch09:p02){.withpage} ★★★
3.  [Count tiles for a sliding window with a sink](#ch09:p03){.withpage} ★★★
4.  [Match the logarithm bases in split-KV](#ch09:p04){.withpage} ★★★
5.  [Estimate the cost of exponentials at head dimension 64](#ch09:p05){.withpage} ★★★★
6.  [Handle empty rows in a causal mask](#ch09:p06){.withpage} ★★★★
7.  [Budget one training layer at 32k context](#ch09:p07){.withpage} ★★★★★

## ex13 · CuTe DSL in Python: layouts, swizzle banks and SMEM budget {#ex13-cute-dsl-in-python-layouts-swizzle-banks-and-smem-budget}

::: mininote
[Chapter 12](#ch13) · `exercises/problems/ex13_cute_dsl_python.md` · `exercises/solutions/ex13_cute_dsl_python.py`
:::

:::: practicelabel
Hand calc 1 · Index to offset in a layout

A CuTe layout (a rule that maps coordinates to offsets) splits a 1-D index into coordinates in colex order, where the first coordinate changes fastest.
Then it takes the inner product of the coordinates with the strides.
A stride is the step that one coordinate adds to the offset. (a) For (4,8):(8,1), what are the coordinate and the offset of index 13? (b) For ((2,2),8):((1,16),2), what is the offset of index 5? (c) With no strides given, what are the strides of make_layout((4, 8))? (d) For (32,32):(32,1), what is the offset of index 229?

::: solution
**How do we find the coordinate?** Take the remainder of the index after division by the size of the first mode.
That remainder is the first coordinate.
Divide the index by that size, and repeat for the next mode.
For a nested mode, apply the same rule inside it.

**(a)** Index 13 in shape (4, 8): 13 mod 4 = 1 and integer quotient 13 // 4 = 3, so the coordinate is **(1, 3)**.
The offset is 1 × 8 + 3 × 1 = **11**.

**(b)** Index 5 in shape ((2, 2), 3): the outer first mode has size 4, so 5 mod 4 = 1 and 5 // 4 = 1.
Splitting 1 inside (2, 2) gives (1 mod 2, 1 // 2) = (1, 0), with inner offset 1 × 1 + 0 × 16 = 1.
Adding the second mode offset 1 × 2 = 2 gives **3**.

**(c)** With no strides given, the first mode gets stride 1.
The second mode gets the size of the first mode, 4, so the strides are **(1, 4)**.

**(d)** Index 229 in shape (32, 32): 229 mod 32 = 5 and 229 // 32 = 7, so the coordinate is (5, 7).
The offset is 5 × 32 + 7 × 1 = **167**.

Check: index 13 gives offset 11, and index 229 gives offset 167.
:::
::::

:::: practicelabel
Hand calc 2 · Swizzle and bank counts

A swizzle make_swizzle(B,M,S) maps a word address x to x XOR ((x AND mask) shifted right by S).
Here mask = ((1 \<\< B) − 1) \<\< (M + S), and XOR means bitwise exclusive or.
A bank is the word address mod 32. (a) Apply S\<5,0,5\> to word 167, which is the element at coordinate (5, 7) of a 32 × 32 FP32 tile. (b) Thread r of 32 threads reads row r of column 0 in that tile.
What is the largest number of words that land in one bank with no swizzle, with S\<5,0,5\>, and with S\<5,0,6\>?

::: solution
**(a)** In binary, word 167 is `1010 0111` (128 + 32 + 4 + 2 + 1), which sets bits 0, 1, 2, 5, and 7.
For S\<5,0,5\>, the mask covers bits 5 to 9, which hold `00101` = 5.
Shifting right by 5 gives 5, so 167 XOR 5 = **162**.

**(b)** Without a swizzle, thread r reads word 32r, which always lands in bank 0.
All 32 threads hit bank 0, so the largest count is **32 words/bank**.

With S\<5,0,5\>, bits 5 to 9 of 32r equal r and XOR into bank bits 0 to 4, so each thread lands in its own bank (**1 word/bank**).
With S\<5,0,6\>, bits 6 to 10 of 32r equal r // 2, so two threads share each bank (**2 words/bank**).

Check: the three counts 32, 1, and 2 follow from the bank rule.
Without a swizzle, all 32 threads share one bank.
:::
::::

:::: practicelabel
Hand calc 3 · GEMM SMEM budget and stage count

The official dense GEMM example sets the number of stages as (cap − (occupancy + 1) · (1,024 + c_bytes)) ÷ ab_bytes.
Here cap = 232,448 B per block, and occupancy = 1.
Kernel K2a uses a 128 × 128 × 64 FP16 tile with a C buffer of 2 × 8,192 B and a 128 B barrier region. (a) What are the bytes per stage, the number of stages, and the total SMEM? (b) How many CTAs fit on one SM with 233,472 B, when each CTA reserves 1,024 B? (c) For K4, with no C buffer and a 256 B barrier region, how many stages fit, and what is the total SMEM? (d) What is the SMEM FLOP/B per K tile?

::: solution
**(a)** Tile A uses 128 × 64 elements × 2 B/element = 16,384 B, and tile B uses the same, so one stage takes **32,768 B/stage**.
The stage count is (232,448 B/CTA − 2 × (1,024 B + 16,384 B)) ÷ 32,768 B/stage = 197,632 B/CTA ÷ 32,768 B/stage = 6.03, which rounds down to **6 stages**.
Total SMEM is 128 B + 16,384 B + 6 stages × 32,768 B/stage = **213,120 B/CTA** (208.1 KiB/CTA).

**(b)** Adding the 1,024 B/CTA reservation gives 213,120 B/CTA + 1,024 B/CTA = 214,144 B/CTA. Dividing the SM total gives 233,472 B/SM ÷ 214,144 B/CTA = 1.09, so **1 CTA/SM** fits.

**(c)** Kernel K4 has no C buffer, so the stage count is (232,448 B/CTA − 2 × 1,024 B) ÷ 32,768 B/stage = 230,400 B/CTA ÷ 32,768 B/stage = 7.03, which gives **7 stages**.
Total SMEM is 256 B + 7 stages × 32,768 B/stage = **229,632 B/CTA** (224.25 KiB/CTA).

**(d)** One K tile performs 2 × 128 × 128 × 64 = 2,097,152 FLOP and loads 32,768 B. The SMEM arithmetic intensity is 2,097,152 FLOP ÷ 32,768 B = **64 FLOP/B**.

Check: 213,120 B/CTA is less than the limit of 232,448 B/CTA.
:::
::::

::: callout
Coding lab · the CPU checks of this set

Implement the numeric rules of this set in plain Python, with no GPU. Each rule must give the same integers as the hand calculations above.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_practice_ch13.py
```

::: mininote
**Extra practice set:** problem file `exercises/problems/ex13_extra_practice.md`, worked solutions `exercises/solutions/ex13_extra_solutions.md`, and tests `python -m pytest -q exercises/test_practice_ch13_extra.py`.
:::

::: mininote
Worked example · [Counting TMEM columns](#ch13:p08){.withpage}
:::

The practice problems use `exercises/solutions/practice_ch13.py`.

This is a CPU exercise that covers only the numeric rules.
The PTX lines, ncu values, and timings in these problems come from the B300 measurement files of this chapter.

### Problem 1 (easy) · Index to offset in a layout {#problem-1-easy-index-to-offset-in-a-layout .unnumbered}

A CuTe layout splits a 1-D index into coordinates in colex order, where the first coordinate changes fastest.
Then it takes the inner product of the coordinates with the strides.

\(a\) For `(4,8):(8,1)`, find the coordinate and the offset of index 13. (b) For `((2,2),8):((1,16),2)`, find the offset of index 5. (c) If you leave out the strides, what are the strides of `cute.make_layout((4, 8))`? (d) For K7’s `(32,32):(32,1)`, find the offset of index 229.

Hint: The remainder after dividing by a mode’s size is that mode’s coordinate.
The quotient moves on to the next mode.
For a nested mode, apply the same rule again inside it.
Implementation: `idx2off(idx, shape, stride)` and `compact_colex_stride(shape)`.
Self-check format: (a) an integer, (b) an integer, (c) a tuple, (d) an integer.

### Problem 2 (easy) · make_swizzle(B,M,S) and banks {#problem-2-easy-make_swizzlebms-and-banks .unnumbered}

`make_swizzle(B,M,S)(x) = x XOR ((x & mask) >> S)`, where `mask = ((1<<B)−1) << (M+S)`. A bank is the word address modulo 32.

\(a\) Apply `S<5,0,5>` to the coordinate (5, 7) of K7, which is word 167.
What is the resulting word? (b) 32 threads read column 0 of a 32 × 32 FP32 tile, with thread r reading row r.
What is the largest number of words that land in one bank, with no swizzle, with `S<5,0,5>`, and with `S<5,0,6>`?

Hint: `S<5,0,6>` XORs bits 6 to 10 of the word into bits 0 to 4.
For row r, the word is $32r$. Its bits 6 to 10 equal $r \gg 1$.
Implementation: `swizzle(b, m, s, x)` and `column_read_ways(b, m, s)`.
Self-check format: (a) an integer, (b) three integers.

### Problem 3 (medium) · local_tile, zipped_divide, and composition {#problem-3-medium-local_tile-zipped_divide-and-composition .unnumbered}

The K7 log printed `local_tile(mIn, (16,16), (1,0))` → `(16,16):(32,1)`, and `composition(base, (8,4):(4,1))` → `(8,4):(128,32)`.

\(a\) Find the start offset of this `local_tile` and the layout of the `zipped_divide` result. (b) Compute the composition result directly as $R(c) = A(B(c))$, and check it at all 32 coordinates.

Implementation: `local_tile_2d(shape, stride, tile, coord)`, `compose_offsets(...)`, and `layout_offsets(...)`.
Self-check format: (a) a tuple with the tile layout, an integer, and the zipped layout, (b) a boolean.

### Problem 4 (medium) · GEMM SMEM budget and stage count {#problem-4-medium-gemm-smem-budget-and-stage-count .unnumbered}

The formula in the official dense_gemm.py example is `num_ab_stage = (cap − (occupancy+1)·(1,024 + c_bytes)) // ab_bytes`.
Here `cap = 232,448 B/CTA` (227 KiB/CTA), and `occupancy = 1`.

\(a\) For K2a (a 128 × 128 × 64 FP16 tile with a C buffer of 2 × 8,192 B and a 128 B barrier region), find the bytes per stage, the number of stages, and the total SMEM per CTA.

\(b\) How many CTAs fit on one SM with 233,472 B/SM (228 KiB/SM), given 1,024 B/CTA of driver reserve?

\(c\) For K4 (no TMA store, 256 B barrier region), find the number of stages and the total SMEM per CTA.

\(d\) Find the SMEM arithmetic intensity (FLOP/B) per K tile.

Implementation: `stage_bytes`, `auto_stages`, `smem_total`, `ctas_per_sm_smem`, and `smem_flop_per_byte`.
Self-check format: integers, and FLOP/B as a real number.

### Problem 5 (medium) · TMEM allocated columns {#problem-5-medium-tmem-allocated-columns .unnumbered}

Tensor Memory (TMEM) is Blackwell’s on-chip accumulator memory.
The number of TMEM columns for `tcgen05.alloc` must be a power of 2, from 32 to 512.

\(a\) Find the allocated value for each required column count: 1, 32, 33, 128, 192, 256, and 512. (b) What must happen if you request 513 columns?

Implementation: `tmem_alloc_columns(cols)`.
It raises `ValueError` for 513 or more columns.
Self-check format: seven integers and an exception.

### Problem 6 (hard) · B300 measured points on the roofline {#problem-6-hard-b300-measured-points-on-the-roofline .unnumbered}

The measured B300 (SM103) roof is 6,720.7 GB/s per GPU of bandwidth and 1,770.6 TFLOP/s per GPU of BF16 compute (chapter 1).
The official NVIDIA HGX specification lists 2,250 TFLOP/s per GPU for dense FP16/BF16 and 13,500 TFLOP/s per GPU for dense FP4 Tensor Core compute (also reported: 15,000 TFLOP/s per GPU in the Blackwell Ultra blog).

\(a\) For K1 (FP32 add on $4096^{2}$, 37.20 µs), find the arithmetic intensity (AI, in FLOP/B), the achieved bandwidth (GB/s per GPU), the percent of the measured roof, and the time lower bound.

\(b\) For K2a (a 4096 × 4096 × 4096 FP16 GEMM, 115.36 µs) and K2b (the same shape, 94.25 µs), find the AI (FLOP/B), the achieved rate (TFLOP/s per GPU), and the percent of both the measured and official roofs.

\(c\) For K5b (block-scaled FP4 with E8M0 scales, 32.80 µs, 8 + 8 + 32 + 2 MiB of traffic) and K6 (FMHA, fused multi-head attention, 67.38 µs, FLOP = $4 \cdot B \cdot H \cdot S^{2} \cdot D$, 16 MiB of traffic), find the AI (FLOP/B) and the achieved rate (TFLOP/s per GPU).

Implementation: `kernel_table()` and `pct(x, roof)`.
Self-check format: one table.

### Problem 7 (hard) · Coding: a static layout bug model and the cost of conversion {#problem-7-hard-coding-a-static-layout-bug-model-and-the-cost-of-conversion .unnumbered}

\(a\) Build the model `compile_static_add_one(3)`.
It is a function that is compiled for length 3, and it processes only the first 3 items of a length-5 input.
Compare its result on `[10, 11, 12, 13, 14]` with the dynamic version. (b) Using the cost of `from_dlpack` from the documentation (2 to 3 µs per call), find what share of the K1 kernel time of 37.20 µs the conversion of three tensors costs (%).

Implementation: `compile_static_add_one`, `compile_dynamic_add_one`, and `dlpack_overhead_pct`.
Self-check format: two lists, and two real numbers.

### Problem 8 (hard) · An ncu classification function {#problem-8-hard-an-ncu-classification-function .unnumbered}

Implement `triage(report)`, a simplified version of the four steps from chapter 5.

1.  If the duration is under 5 µs, classify the kernel as `"launch"`.

2.  If the grid has fewer than 148 CTAs (the SM count of a B300 GPU) and both SM and memory SOL (Speed of Light: the share of theoretical peak reached) are under 40%, classify it as `"underfilled"`.

3.  If memory SOL minus SM SOL exceeds 5 percentage points, classify it as `"dram"` or `"l1tex"`, whichever is higher.

4.  Otherwise, classify it as `"compute"`.

Apply it to the real ncu values of K2a, K4, and K6.

Implementation: `triage(r)`, and the constants `NCU_K2A`, `NCU_K4`, and `NCU_K6`.
Self-check format: three strings.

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
10.  [Measure the cost of converting a static layout](#ch13:p10){.withpage} ★★

**Sixteen more layout and pipeline problems**

Begin with a 2 × 4 tile. Convert a linear index to a coordinate in colex order (first coordinate fastest), then take its dot product with the stride. Later problems apply the same calculation to entire thread blocks.

The solutions follow the problems and are also in `exercises/problems/ex13_extra_solutions.md`. Check them with `python -m pytest -q exercises/test_practice_ch13_extra.py`.

### Extra 1 · ★ Drill: make_layout, size, and cosize on a 2x4 tile {#extra-1-drill-make_layout-size-and-cosize-on-a-2x4-tile .unnumbered}

Take the layout `A = cute.make_layout((2, 4), stride=(4, 1))`.
It is a row-major 2x4 tile.
Each row has 4 contiguous elements, and the next row starts 4 elements later.
Here `size` is the number of logical elements, and `cosize` is one past the largest offset.

\(a\) Find `size(A)` and `cosize(A)`.
Does A have holes?
(b) Find the offset of the coordinate (1, 2).
(c) Turn the index 3 into a coordinate in colex order, then find its offset.

### Extra 2 · ★ Drill: coalesce a 2x4 layout with a gap {#extra-2-drill-coalesce-a-2x4-layout-with-a-gap .unnumbered}

Take `B = cute.make_layout((2, 4), stride=(2, 4))`.
Mode 0 has shape 2 and stride 2.
Its span is 4, which equals the stride of mode 1.
Coalesce means: write the same function with fewer modes.

\(a\) Write `cute.coalesce(B)`.
Is it the same function as B? Check all 8 indices.
(b) Find `size` and `cosize` of the coalesced layout.
Does it still have holes?
(c) Find the offset of the index 6.

### Extra 3 · ★ Drill: composition with a tiler {#extra-3-drill-composition-with-a-tiler .unnumbered}

Take the column-major 2x4 tile `A = cute.make_layout((2, 4), stride=(1, 2))`.
Take the tiler `T = cute.make_layout(4, stride=2)`, which has shape 4 and stride 2.
The composition `R = cute.composition(A, T)` gives $R(c) = A(T(c))$ for each index c.

\(a\) Compute $T(c)$ and $A(T(c))$ for c = 0, 1, 2, 3.
List the four offsets of R.
(b) Write R as `shape:stride`.
What is `size(R)`?
(c) Index 3 of R gives an offset.
Which coordinate of A does the index 6 have in colex order?

### Extra 4 · ★ Drill: local_tile on a 4x8 row-major tensor {#extra-4-drill-local_tile-on-a-4x8-row-major-tensor .unnumbered}

A global tensor `G = cute.make_layout((4, 8), stride=(8, 1))` holds FP16 values in row-major order.
Call `cute.local_tile(G, (2, 4), (1, 1))`.
The tile coordinate (1, 1) picks the tile in row block 1 and column block 1.

\(a\) Find the start offset of the tile in G.
(b) Write the tile layout as `shape:stride`.
List its 8 offsets, in index order, relative to G.
(c) How many tiles does G hold with this tile shape?
Write the strides of the tile-count modes in `cute.zipped_divide(G, (2, 4))`.

### Extra 5 · ★ Drill: make_swizzle on eight offsets {#extra-5-drill-make_swizzle-on-eight-offsets .unnumbered}

Take `S = cute.make_swizzle(1, 0, 2)` (MLIR `S<1,0,2>`).
The mask is `((1 << 1) - 1) << (0 + 2) = 4`.
The rule is `x XOR ((x AND 4) >> 2)`.
In words, bit 2 of x flips bit 0.

Apply S to the eight offsets 0 through 7 of a 2x4 tile.

\(a\) Write the eight swizzled offsets in index order.
(b) Which offsets move, and which stay?
(c) Apply S a second time to the same eight offsets.
What do you get, and why?

### Extra 6 · ★★ Mixed: layout plus swizzle on an 8x8 FP32 tile {#extra-6-mixed-layout-plus-swizzle-on-an-8x8-fp32-tile .unnumbered}

Take the row-major layout `L = cute.make_layout((8, 8), stride=(8, 1))`.
It describes an 8x8 FP32 tile using word offsets (one word is 4 B).
Compose it with `S = cute.make_swizzle(3, 0, 3)` through `cute.make_composed_layout(S, 0, L)`.

A composed layout first computes $L(c)$, then applies S to that offset.
A bank is the word offset modulo 32.
Eight threads read column 0 together, with thread r reading row r.

\(a\) List the 8 word offsets of the column read without the swizzle.
How many wavefronts does the read need?
A wavefront count is the largest number of different words that land in one bank.
(b) List the 8 word offsets of the column read with the swizzle.
How many wavefronts does the read need now?
(c) Find the composed offset of the coordinate (3, 0).

### Extra 7 · ★★ TV layout: which thread holds a tile element {#extra-7-tv-layout-which-thread-holds-a-tile-element .unnumbered}

A 4x4 FP32 tile is stored in column-major order, so the tile index of (row r, column c) is $r + 4c$. Four threads each hold four values.

Their TV layout (thread-value layout) is `((2, 2), (2, 2)):((1, 8), (4, 2))`, where mode 0 is the thread and mode 1 is the value.
Thread t has coordinate `(t mod 2, t div 2)`, and value v has coordinate `(v mod 2, v div 2)`.
The TV layout maps each (thread, value) pair to a tile index.

\(a\) Which thread and which value hold the tile element (row 1, column 2)?
(b) Which four tile elements, as (row, column) pairs, does thread 0 hold?
List them in value order 0 to 3.
(c) Do the 16 (thread, value) pairs cover every tile element exactly once?

### Extra 8 · ★★ Budget: stages and SMEM for a 128x256x64 BF16 tile {#extra-8-budget-stages-and-smem-for-a-128x256x64-bf16-tile .unnumbered}

A B300 (SM103) CTA computes a tile with 128 rows, 256 columns, and K = 64 from BF16 inputs (2 B/element).
Each pipeline stage loads a 128x64 A tile and a 256x64 B tile.
The epilogue stages C in two 128x32 FP16 buffers (2 B/element) for a TMA (Tensor Memory Accelerator) store.

Use these B300 limits: 232,448 B/CTA (227 KiB/CTA), 233,472 B/SM (228 KiB/SM), 1,024 B/CTA (1 KiB/CTA) of driver reserve, and 512 TMEM (Tensor Memory) columns/SM. Use one accumulator buffer of 256 FP32 columns.

The stage count is `(232,448 - 2 x (1,024 + C bytes)) // bytes per stage`.
The barrier region holds 16 B per stage, 16 B per accumulator buffer, and 16 B for the TMEM handle, rounded up to a multiple of 128 B.

\(a\) Find the bytes per stage for A, for B, and in total.

\(b\) Find the number of stages and the total SMEM of the CTA.

\(c\) How many CTAs fit on one SM by SMEM? How many fit by TMEM? What is the limit on one SM?

### Extra 9 · ★★ Budget: TMEM columns for a double-buffered accumulator {#extra-9-budget-tmem-columns-for-a-double-buffered-accumulator .unnumbered}

Each accumulator buffer holds one FP32 value per row and per column of N. With 128 rows, one buffer needs N TMEM columns.
Use two accumulator buffers, so a CTA needs 2 x N columns.

The allocation rule is a power of 2 from 32 to 512.
The SM has 512 columns in total.
Take M = 128, K = 64, and N = 64, 96, 160, 224, and 320.

\(a\) For N = 64 and N = 96, find the columns needed, the columns allocated, and how many CTAs fit on one SM by TMEM alone.
(b) Do the same for N = 160 and N = 224.
(c) Explain what happens for N = 320.

### Extra 10 · ★★★ Compile-time vs runtime: which numbers are Constexpr {#extra-10-compile-time-vs-runtime-which-numbers-are-constexpr .unnumbered}

A kernel uses FP16 tiles of 128x64 for A and 128x64 for B in each stage.
The epilogue has no C staging.

The stage count sets the size of the SMEM array, so the code needs it at compile time, as a `cutlass.Constexpr` value.
The K extent is a runtime value.
Use the same budget formula as Extra 8, with C bytes equal to 0.

\(a\) Find the stage count.
Why must this value be `Constexpr`?
(b) The K loop runs `ceil_div(K, 64)` iterations.
Find this count for K = 4096, 1000, and 64.
(c) A host calls the kernel with K = 4096, 1000, 4096, and 64.
When the loop count is `Constexpr`, how many compiled variants does the host need?
How many would it need if the loop count were a runtime value?

### Extra 11 · ★★★ Repair: a wrong stride in a 64x8 tile {#extra-11-repair-a-wrong-stride-in-a-64x8-tile .unnumbered}

A kernel stages a 64x8 FP16 tile in SMEM. The intended row-major layout is `cute.make_layout((64, 8), stride=(8, 1))`.
A later edit changed it to `cute.make_layout((64, 8), stride=(64, 1))`.
The tests pass on small inputs, but the kernel writes past the SMEM allocation for the tile.

\(a\) Find `size` and `cosize` of the intended layout, in elements and in bytes.
(b) Find `size` and `cosize` of the edited layout, in elements and in bytes.
What is the offset of its last element?
(c) Write the one-line fix for the layout in the buggy sketch below.

*Buggy sketch (fragment only)*

``` text
tile = cute.make_layout((64, 8), stride=(64, 1))         # wrong row stride
sTile = smem.allocate_tensor(cutlass.Float16, tile, 128)
```

### Extra 12 · ★★★ Repair: a static tile count that drops the last tile {#extra-12-repair-a-static-tile-count-that-drops-the-last-tile .unnumbered}

A kernel is compiled for row tiles of 64 rows.
The host passes a tensor with M = 100 rows.
The code computes the number of row tiles as `M // 64`.

\(a\) How many row tiles does the code launch?
How many rows does it process?
(b) How many row tiles does the data need?
How many rows are in the last tile?
(c) Tile the shape (100, 64) with the tile (64, 64).
How many row tiles do you get, and which rows does the last tile hold?
Fix the buggy line below with `ceil_div`, and explain how to mask rows past the end.

*Buggy sketch (fragment only)*

``` text
num_row_tiles = M // 64                                   # drops the last partial tile
```

### Extra 13 · ★★★ Repair: an expect_tx byte count for an A and B stage {#extra-13-repair-an-expect_tx-byte-count-for-an-a-and-b-stage .unnumbered}

A producer loads one stage of a 128x192x64 BF16 tile with TMA. The A tile is 128x64 and the B tile is 192x64, both in BF16 (2 B per element).
The code sets the transaction byte count of the stage to the A bytes only.

\(a\) Find the bytes of the A tile, the B tile, and the whole stage.
(b) The barrier completes a phase when all expected bytes have arrived.
What happens when the expected count is smaller than the bytes that arrive?
Explain in two sentences.
(c) Fix the buggy byte count in the sketch below for one CTA (`atom_thr_size = 1`).

*Buggy sketch (fragment only)*

``` text
a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
self.num_tma_load_bytes = a_copy_size * atom_thr_size     # misses B bytes
```

### Extra 14 · ★★★ Repair: a missing fence before a TMA store {#extra-14-repair-a-missing-fence-before-a-tma-store .unnumbered}

The C epilogue writes FP16 values from registers into an SMEM staging buffer.
Then one warp starts a TMA store from that buffer.
The sketch is this:

*Illustrative sketch (fragment only)*

``` text
cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
pipeline.sync(barrier_id=1)
if warp_idx == 0:
    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
```

The output tile is 128 rows by 256 columns in FP16.
Each subtile is 32 columns wide.
The staging area has two C buffers.

\(a\) How many subtiles does one tile have?
How many bytes are in one subtile, and in the whole tile?
(b) How many bytes do the two C staging buffers hold?
(c) Name the proxy that writes the staging buffer and the proxy that reads it.
Which fence is missing, and where must it go?
Why does the bug show up only sometimes?

### Extra 15 · ★★★ Find the bank conflict in a 16x16 FP32 tile {#extra-15-find-the-bank-conflict-in-a-16x16-fp32-tile .unnumbered}

A 16x16 FP32 tile is row-major with a row pitch of 16 words: `cute.make_layout((16, 16), stride=(16, 1))`.
Sixteen threads read column 0 together, with thread r reading row r.
A bank is the word offset modulo 32.

\(a\) List the 16 word offsets and their banks.
How many wavefronts does one read need?
(b) Change the row pitch to 17: `cute.make_layout((16, 16), stride=(17, 1))`.
List the banks again.
How many wavefronts does one read need now?
(c) What does the padding cost in words and in bytes?
Use the cosize of each layout.

### Extra 16 · ★★★ Design: choose the swizzle for an 8x64 FP16 tile {#extra-16-design-choose-the-swizzle-for-an-8x64-fp16-tile .unnumbered}

An FP16 tile has 8 rows and 64 columns.
One row is 128 B, which is 8 chunks of 16 B, and each chunk holds 8 FP16 values.

Eight threads read chunk 0 from the 8 rows at once, with one 16 B chunk per thread.
The element offset of (row r, column c) is $64r + c$.

Compare three layouts: no swizzle, `cute.make_swizzle(2, 3, 3)`, and `cute.make_swizzle(3, 3, 3)`.
Each swizzle applies to the element offset, and a bank is the 4 B word offset modulo 32.

\(a\) With no swizzle, how many wavefronts does the 8-thread read need?
(b) With `make_swizzle(2,3,3)`, how many wavefronts does the read need?
(c) With `make_swizzle(3,3,3)`, how many wavefronts does the read need?
Which layout do you choose for this tile?

Each solution starts with the reason for the step.
Then it writes every intermediate value.
The problems are in `problems/ex13_extra_practice.md`.
The parts (a), (b), and (c) follow the parts of each problem.

Constants used in the budget problems:

- 232,448 B is 227 KiB. It is the largest SMEM a single CTA can request on B300 (SM103).
  The chapter’s B300 tables give this limit.

- 233,472 B is 228 KiB. It is the SMEM of one SM. The ncu report line “Shared Memory Configuration Size” shows 233.47 Kbyte for this value.

- 1,024 B (1 KiB) is the driver reserve for each CTA. The ncu report line “Driver Shared Memory Per Block” shows 1.02 Kbyte.

- 1,024 B is the size of the helper barriers in the official dense GEMM example, which the chapter cites.

- 512 TMEM columns per SM. One column holds one 32-bit value for each of the 128 lanes.
  So the TMEM is 512 x 128 x 4 B = 262,144 B (256 KiB).
  The chapter 9 TMEM section gives the column count.

### Solution 1 · make_layout, size, and cosize on a 2x4 tile {#solution-extra-1 .unnumbered}

::: solution

`size` counts the logical elements. `cosize` is the offset of the last element plus one.
If `cosize` is larger than `size`, the layout has holes.

The shape is (2, 4), so `size = 2 x 4 = 8`.
The stride is (4, 1).
The last coordinate is (1, 3), and its offset is `1 x 4 + 3 x 1 = 7`.
So `cosize = 7 + 1 = 8`.

\(a\) `size(A) = 8` and `cosize(A) = 8`.
The two numbers are equal, so there are no holes.
Each offset from 0 to 7 is used once.

\(b\) The coordinate (1, 2) gives the offset `1 x 4 + 2 x 1 = 6`.

\(c\) In colex order the first coordinate changes fastest.
For index 3, the first coordinate is `3 mod 2 = 1`, and the quotient is `3 div 2 = 1`.
So the coordinate is (1, 1).
Its offset is `1 x 4 + 1 x 1 = 5`.
:::

### Solution 2 · coalesce a 2x4 layout with a gap {#solution-extra-2 .unnumbered}

::: solution

Coalesce merges two modes when one mode’s span equals the stride of the next mode.
This keeps the same function but uses fewer modes.

Mode 0 has shape 2 and stride 2, so its span is `2 x 2 = 4`.
Mode 1 has stride 4.
Since 4 equals 4, the modes merge.
The merged mode has shape `2 x 4 = 8` and stride 2.
So `B` coalesces to `8:2`.

\(a\) `cute.coalesce(B) = 8:2`.
Check the 8 indices.
B(0) through B(7) are 0, 2, 4, 6, 8, 10, 12, 14 for the index order in colex, and the coalesced layout gives `2 x i` for i = 0 to 7, which is the same list.
So it is the same function.

\(b\) Both layouts have `size = 8`.
The coalesced `cosize` is `2 x 7 + 1 = 15`, the same as `cosize(B)`.
So the layout still has holes.
Coalesce removes modes but not gaps.

\(c\) The index 6 in the coalesced layout gives the offset `6 x 2 = 12`.
In the original layout, the colex coordinate of 6 is (0, 3), and its offset is `0 x 2 + 3 x 4 = 12`.
The two values match.
:::

### Solution 3 · composition with a tiler {#solution-extra-3 .unnumbered}

::: solution

Composition chains two functions.
The tiler T picks indices of A. Here $R(c) = A(T(c))$.

The tiler T = 4:2 gives $T(c) = 2c$. So T(0..3) = 0, 2, 4, 6.
The layout A = (2, 4):(1, 2) is column-major, so colex index i gives offset i for every i from 0 to 7.
So $A(T(c)) = T(c)$. We check each one:

- A(0): coordinate (0, 0), offset 0.

- A(2): coordinate (0, 1), offset `0 x 1 + 1 x 2 = 2`.

- A(4): coordinate (0, 2), offset `0 x 1 + 2 x 2 = 4`.

- A(6): coordinate (0, 3), offset `0 x 1 + 3 x 2 = 6`.

\(a\) The composition offsets are $A(T(c)) = 0, 2, 4, 6$ for c = 0, 1, 2, 3.

\(b\) The offsets increase by 2, so R = `4:2`.
The size is 4.

\(c\) Index 6 in colex order of A is coordinate (0, 3), which is the fourth column of the first row.
R(3) = 6, and the coordinate (0, 3) is the one that gives offset 6.
:::

### Solution 4 · local_tile on a 4x8 row-major tensor {#solution-extra-4 .unnumbered}

::: solution

`local_tile` picks one tile from a larger tensor.
The start offset of a tile is the offset of its first element.
Each tile coordinate is multiplied by the tile shape.
Here the tile shape is (2, 4).

The tile coordinate is (1, 1).
The first element of this tile is at the row `1 x 2 = 2` and the column `1 x 4 = 4`.

\(a\) The start offset is `2 x 8 + 4 x 1 = 20`.

\(b\) The tile layout is (2, 4):(8, 1).
The offsets in index order are: index 0 gives 0, index 1 gives 8, index 2 gives 1, index 3 gives 9, index 4 gives 2, index 5 gives 10, index 6 gives 3, index 7 gives 11.
Adding the start 20 gives 20, 28, 21, 29, 22, 30, 23, 31.

\(c\) The tensor has `4 / 2 = 2` row blocks and `8 / 4 = 2` column blocks, so there are `2 x 2 = 4` tiles.
The result of `zipped_divide` is `((2, 4), (2, 2)):((8, 1), (16, 4))`.
The strides of the tile-count modes are (16, 4).
:::

### Solution 5 · make_swizzle on eight offsets {#solution-extra-5 .unnumbered}

::: solution

`make_swizzle(B,M,S)` is an XOR. It takes B bits from position M + S and XORs them into position M. An XOR is its own inverse, so applying it twice gives the input back.

With B = 1, M = 0, S = 2, the mask is `((1 << 1) - 1) << (0 + 2) = 1 << 2 = 4`.
For x, the bit at position 2 is shifted down by 2 and XORed into bit 0.

\(a\) For x = 0, 1, 2, 3, bit 2 is 0, so the offset stays.
For x = 4, bit 2 is 1, so the result is `4 XOR 1 = 5`.
For x = 5, the result is `5 XOR 1 = 4`.
For x = 6, the result is `6 XOR 1 = 7`.
For x = 7, the result is `7 XOR 1 = 6`.
The list is 0, 1, 2, 3, 5, 4, 7, 6.

\(b\) The offsets 4, 5, 6, and 7 move.
The offsets 0, 1, 2, and 3 stay.
They are the first row of the 2x4 tile.

\(c\) The second application gives `5 XOR 1 = 4`, `4 XOR 1 = 5`, and so on.
The list is 0 through 7 again.
The reason is that the XOR of bit 0 with the same bit 2 cancels out.
The swizzle has no information loss.
:::

### Solution 6 · layout plus swizzle on an 8x8 fp32 tile {#solution-extra-6 .unnumbered}

::: solution

A column read has the same bank for every row when the row pitch is a multiple of 32 words.
The swizzle moves each row to a different bank group.
A wavefront count is the largest number of different words in one bank.

The layout (8, 8):(8, 1) gives the word offset `8r + c`.
For column 0, the offset is `8r`.
So the 8 offsets are 0, 8, 16, 24, 32, 40, 48, 56.

The banks are the word offset modulo 32: 0, 8, 16, 24, 0, 8, 16, 24.
Bank 0 gets the words 0 and 32, so two different words land in each of the four banks 0, 8, 16, and 24.
The maximum is 2.

With `cute.make_swizzle(3, 0, 3)` (`S<3,0,3>`), the mask is `7 << 3 = 56`.
The bits 3 to 5 of the offset are shifted down by 3 and XORed into bits 0 to 2.
The offset `8r` has bits 3 to 5 equal to r, so the result is `8r XOR r`.

\(a\) The eight word offsets are 0, 8, 16, 24, 32, 40, 48, 56.
The banks are 0, 8, 16, 24, 0, 8, 16, 24.
The largest number of different words in one bank is 2.
So the read needs 2 wavefronts.

\(b\) With the swizzle, the offsets are `8r XOR r`: 0, 9, 18, 27, 36, 45, 54, 63.
Their banks are 0, 9, 18, 27, 4, 13, 22, 31.
All 8 banks are different, so the read needs 1 wavefront.

\(c\) The coordinate (3, 0) has the layout offset `8 x 3 + 0 = 24`.
The swizzle gives `24 XOR ((24 AND 56) >> 3) = 24 XOR 3 = 27`.
The composed offset is 27.
:::

### Solution 7 · TV layout, which thread holds a tile element {#solution-extra-7 .unnumbered}

::: solution

A TV layout maps a pair (thread, value) to a tile index.
To find the owner of an element, invert the map by checking each pair.

The thread index is `t = t0 + 2 x t1`, where (t0, t1) = (t mod 2, t div 2).
The value index is `v = v0 + 2 x v1`.
The TV layout gives offset `t0 x 1 + t1 x 8 + v0 x 4 + v1 x 2`.
The tile index of (row r, column c) is `r + 4c`, so the offset is the tile index.

\(a\) The tile element (row 1, column 2) has tile index `1 + 4 x 2 = 9`.
We need `t0 + 8 t1 + 4 v0 + 2 v1 = 9`.
The term `8 t1` must be 8, so t1 = 1.
The rest is `t0 + 4 v0 + 2 v1 = 1`, so t0 = 1, v0 = 0, v1 = 0.
The thread is `t = 1 + 2 x 1 = 3`.
The value is `v = 0 + 2 x 0 = 0`.
So the owner is thread 3, value 0.

\(b\) Thread 0 has t0 = 0 and t1 = 0.
Its offsets for values 0 to 3 are: v = 0 gives 0; v = 1 gives v0 = 1, so 4; v = 2 gives v1 = 1, so 2; v = 3 gives `4 + 2 = 6`.
The offsets are 0, 4, 2, 6.
Each tile index `i` gives row `i mod 4` and column `i div 4`.
So the elements are (0, 0), (0, 1), (2, 0), and (2, 1).

\(c\) The 16 pairs give the offsets `t0 + 8 t1 + 4 v0 + 2 v1` for all bits.
Each bit pattern gives a different number from 0 to 15.
So the 16 pairs cover every tile element exactly once.
:::

### Solution 8 · stages and SMEM for a 128x256x64 bf16 tile {#solution-extra-8 .unnumbered}

::: solution

The SMEM of one stage is the sum of all the A and B tiles.
The stage count is the number of full stages that fit after the epilogue and the reserves.
TMEM is a separate budget and must also hold the accumulator.

*Work:*

- A tile: `128 x 64 x 2 B = 16,384 B`.

- B tile: `256 x 64 x 2 B = 32,768 B`.

- Stage total: `16,384 + 32,768 = 49,152 B`.

- C staging: two buffers of `128 x 32 x 2 B = 8,192 B` each, so `16,384 B` in total.

\(a\) The A tile is 16,384 B, the B tile is 32,768 B, and one stage is 49,152 B.

\(b\) The available bytes after the reserves are `232,448 - 2 x (1,024 + 16,384) = 232,448 - 34,816 = 197,632 B`.
The stage count is `197,632 // 49,152 = 4`, because `4 x 49,152 = 196,608 B` fits and `5 x 49,152 = 245,760 B` does not.

The barrier region is `16 x 4 + 16 x 1 + 16 = 96 B`.
This rounds up to 128 B. The total SMEM is `128 + 16,384 + 4 x 49,152 = 213,120 B`.
That is 208.125 KiB.

\(c\) By SMEM, one CTA needs `213,120 + 1,024 = 214,144 B`.
The SM has 233,472 B, and `233,472 // 214,144 = 1`.
So one CTA fits by SMEM.

By TMEM, one accumulator buffer of N = 256 columns already is a power of 2.
So it allocates 256 columns. `512 // 256 = 2` CTAs fit by TMEM.

The limit on one SM is the smaller number, which is 1 CTA.
:::

### Solution 9 · TMEM columns for a double-buffered accumulator {#solution-extra-9 .unnumbered}

::: solution

TMEM is a 512-column budget per SM. The allocation must be a power of 2 from 32 to 512.
So a need of 129 columns allocates 256 columns.

For each N, the columns needed are `2 x N`.
The allocated count is the next power of 2, with a floor of 32.
The CTAs by TMEM are `512 // allocated`, or 0 if the allocation is above 512.

\(a\) N = 64: needs `2 x 64 = 128` columns and allocates 128.
The count is `512 // 128 = 4` CTAs.

N = 96: needs `2 x 96 = 192` columns and allocates 256.
The count is `512 // 256 = 2` CTAs.

\(b\) N = 160: needs `2 x 160 = 320` columns and allocates 512.
The count is `512 // 512 = 1` CTA.

N = 224: needs `2 x 224 = 448` columns and allocates 512.
The count is 1 CTA.

\(c\) N = 320: needs `2 x 320 = 640` columns.
The next power of 2 is 1,024, which is more than the 512 that the SM has.
So the tile does not fit in TMEM at all, and the count is 0.
The fix is to split N, or to use one accumulator buffer.
:::

### Solution 10 · compile-time vs runtime, which numbers are Constexpr {#solution-extra-10 .unnumbered}

::: solution

A `Constexpr` value is known when the kernel is compiled.
The compiler needs the SMEM array size, so the stage count must be known then.
A loop bound can be a runtime value, because it only changes how many times the loop runs.

For one stage: A = `128 x 64 x 2 B = 16,384 B`, B = `16,384 B`, so one stage is 32,768 B. The C bytes are 0.

\(a\) The stage count is `(232,448 - 2 x (1,024 + 0)) // 32,768 = 230,400 // 32,768 = 7`.
We check: `7 x 32,768 = 229,376 B` fits, and `8 x 32,768 = 262,144 B` does not.
The count sets the size of the SMEM array, so it must be `Constexpr`.

\(b\) `ceil_div(K, 64)` rounds K up to a multiple of 64 and divides by 64.

- K = 4096: `4096 / 64 = 64`, so 64 iterations.

- K = 1000: `1000 / 64 = 15.6`, which rounds up to 16 iterations.

- K = 64: `64 / 64 = 1`, so 1 iteration.

\(c\) The calls use K = 4096, 1000, 4096, and 64.
Their loop counts are 64, 16, 64, and 1.
The distinct values are 64, 16, and 1.
If the count were `Constexpr`, the host would compile 3 variants.
If it were a runtime value, one compiled kernel would serve all four calls.
:::

### Solution 11 · a wrong stride in a 64x8 tile {#solution-extra-11 .unnumbered}

::: solution

A layout’s `cosize` tells you how far the offsets reach.
An allocation must cover the cosize, not only the size.

The intended layout is (64, 8):(8, 1).
Its size is `64 x 8 = 512` elements.
Its last coordinate is (63, 7), with offset `63 x 8 + 7 = 511`.
So `cosize = 512`.
In fp16 that is `512 x 2 B = 1,024 B`.

The edited layout is (64, 8):(64, 1).
Its last coordinate (63, 7) has offset `63 x 64 + 7 = 4,039`.
So `cosize = 4,040`.

\(a\) The intended layout has size 512 elements (1,024 B) and cosize 512 elements (1,024 B).

\(b\) The edited layout has size 512 elements (1,024 B) and cosize 4,040 elements (8,080 B).
Its last element is at offset 4,039, which is byte 8,078.
The allocation is only 1,024 B, so the writes go far past it.

\(c\) The fix is to set the row stride back to 8, which is the number of fp16 values in one row.
The sketch above shows the change.
The allocation then matches the cosize of 512 elements.
:::

### Solution 12 · a static tile count that drops the last tile {#solution-extra-12 .unnumbered}

::: solution

Integer division by 64 rounds down.
If M is not a multiple of 64, the last partial tile is lost. `local_tile` requires an exact division, so it rejects a shape that is not a multiple of the tile.

For M = 100 and a tile of 64 rows, the division gives `100 // 64 = 1`.
The tiles cover rows 0 to 63.
The data needs rows 64 to 99 too.

\(a\) The code launches 1 row tile.
It processes 64 rows.
The other `100 - 64 = 36` rows are never written.

\(b\) The data needs `ceil_div(100, 64) = 2` row tiles, because `100 / 64 = 1.56` rounds up to 2.
The last tile holds `100 - 64 = 36` rows.
The rest of the tile is past the end of the data and must be masked.

\(c\) `local_tile` with the tile (64, 64) on the shape (100, 64) fails, because 100 is not a multiple of 64.
The assertion checks `100 mod 64 = 36`, which is not 0.
The fix is to use `cute.ceil_div(M, 64)` for the tile count, and to mask the rows at or after M in the last tile.
The sketch above shows the count.
:::

### Solution 13 · an expect_tx byte count for an A and B stage {#solution-extra-13 .unnumbered}

::: solution

The barrier waits for a number of bytes.
That number must match all the bytes the TMA loads.
If it is too small, the barrier can finish before the B tile arrives.

*Work:*

- A tile: `128 x 64 x 2 B = 16,384 B`.

- B tile: `192 x 64 x 2 B = 24,576 B`.

- Stage: `16,384 + 24,576 = 40,960 B`.

\(a\) A is 16,384 B, B is 24,576 B, and the stage is 40,960 B.

\(b\) When the expected count is smaller than the bytes that arrive, the phase can complete early.
The consumers then read the B tile before it has arrived, so the results are wrong only on some runs.

\(c\) The corrected count is `(a_copy_size + b_copy_size) x atom_thr_size = (16,384 + 24,576) x 1 = 40,960 B`.
The sketch above uses these names.
With one CTA, `atom_thr_size` is 1.
:::

### Solution 14 · a missing fence before a TMA store {#solution-extra-14 .unnumbered}

::: solution

The register-to-SMEM writes go through the generic proxy.
The TMA store reads SMEM through the async proxy.
A `fence.proxy.async` makes the generic writes visible to the async proxy before the store starts.

*Work:*

- One tile is 128 x 256 fp16 values.
  Each fp16 value is 2 B. The tile is `128 x 256 x 2 = 65,536 B`.

- The subtiles are 32 columns wide.
  The count is `ceil_div(256, 32) = 8` subtiles.

- One subtile is `128 x 32 x 2 = 8,192 B`.

- The two C staging buffers hold `2 x 8,192 = 16,384 B`.

\(a\) One tile has 8 subtiles.
One subtile is 8,192 B. The whole tile is 65,536 B.

\(b\) The two staging buffers hold 16,384 B.

\(c\) The writes use the generic proxy, and the TMA store reads with the async proxy.
The missing line is `cute.arch.fence_proxy("async.shared", space="cta")`.
It goes after the register-to-SMEM copy and before `pipeline.sync(barrier_id=1)`.
Without it, the TMA store can read some SMEM values before they are visible.
The timing decides which subtile is affected, so the bug shows up only sometimes, mainly on large matrices.
:::

### Solution 15 · the bank conflict in a 16x16 fp32 tile {#solution-extra-15 .unnumbered}

::: solution

A bank is the word offset modulo 32.
Threads that hit different words in the same bank must run one after another.
The padding changes the bank of each row.

With pitch 16, row r has word offset `16r`.
Its bank is `16r mod 32`, which is 0 for even r and 16 for odd r.

\(a\) The word offsets are 0, 16, 32, 48, ..., 240.
Their banks are 0, 16, 0, 16, and so on.
Bank 0 gets the eight words 0, 32, 64, 96, 128, 160, 192, and 224.
Bank 16 gets the eight odd rows.
The largest number of different words in one bank is 8, so the read needs 8 wavefronts.

\(b\) With pitch 17, the word offset is `17r`.
The banks for r = 0 to 15 are 0, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, and 31.
All 16 banks are different.
So the read needs 1 wavefront.

\(c\) The cosize of `(16, 16):(16, 1)` is `15 x 16 + 15 + 1 = 256` words.
The cosize of `(16, 16):(17, 1)` is `15 x 17 + 15 + 1 = 271` words.
The padding adds 15 words.
Each word is 4 B, so the cost is `15 x 4 = 60 B`.
:::

### Solution 16 · choose the swizzle for an 8x64 fp16 tile {#solution-extra-16 .unnumbered}

::: solution

The 8 threads read 16 B each, so one read phase covers 128 B. The conflict count depends on the bank of each row’s chunk.
A swizzle moves the chunk of row r by an amount that depends on r.

The element offset of (row r, column 0) is `64r`.
Its byte offset is `2 x 64r = 128r`.
Its word offset is `32r`, and its bank is 0 for every row.

\(a\) With no swizzle, all 8 rows start in bank 0.
Each thread reads 4 words, so the 8 threads hit banks 0 to 3.
Each of these banks gets 8 different words, one from each row.
The read needs 8 wavefronts.

\(b\) `make_swizzle(2,3,3)` XORs the row bits 0 and 1 (bits 6 and 7 of the element offset) into the chunk bits 3 and 4.
The chunk becomes `0 XOR (r mod 4)`.
So rows r and r + 4 get the same chunk, and their banks collide.
The read needs 2 wavefronts.

\(c\) `make_swizzle(3,3,3)` XORs the three row bits into the chunk bits.
For row r the chunk becomes r.
The byte offset is `128r + 16r`, and the first bank of that row is `4r mod 32`.
For r = 0 to 7 the banks are 0, 4, 8, 12, 16, 20, 24, and 28.
Each row covers 4 banks, so all 32 banks are used once.
The read needs 1 wavefront.
Choose `make_swizzle(3,3,3)` for this tile.
:::

## ex14 · Python-native CUDA: cuTile, cuda.core, Helion and TileLang {#ex14-python-native-cuda-cutile-cuda.core-helion-and-tilelang}

::: mininote
[Chapter 13](#ch14) · `exercises/problems/ex14_python_native_cuda.md` · `exercises/solutions/ex14_python_native_cuda.py`
:::

Try the three examples below before opening their solutions. The [chapter’s practice section](#ch14:practice) has all eleven problems.

:::: {.practiceletter letter="2" stars="2"}
Two ncu reports of the same kernel: which version moves bytes faster, and what limits the slower one?

Two Nsight Compute (ncu) reports profile the same fused add and RMSNorm kernel at D = 4096.
The first report is the Triton version, and the second is the cuTile port.
The Triton report shows 67.13 MB read and 20.94 MB written from DRAM, a duration of 28.67 µs, a DRAM throughput of 40.12%, 77 registers per thread, and a theoretical occupancy of 37.50%, with 128 threads per block.
The cuTile report shows 67.15 MB read and 24.84 MB written, a duration of 112.67 µs, a DRAM throughput of 10.65%, a memory throughput of 816.49 GB/s, 255 registers per thread, and a theoretical occupancy of 12.50%, with 256 threads per block. (a) For each report, add the two DRAM byte counts, divide by the duration, and compare with the memory throughput line. (b) Compute the ratio of the two durations. (c) Compute the occupancy of each kernel from the register count and the block size, and name the difference that the reports show.

::: solution
Start with the units. ncu prints the DRAM bytes in MB, where 1 MB is $10^{6}$ B, and the duration in µs.
One MB per µs is exactly 1 TB/s, so you can divide the two numbers directly.

**(a)** Triton reads 67.13 MB (64.0 MiB) and writes 20.94 MB (20.0 MiB), totaling 88.07 MB (84.0 MiB).
Dividing 88.07 MB by 28.67 µs gives **3.07 TB/s per GPU**, matching the Triton report.

cuTile reads 67.15 MB (64.0 MiB) and writes 24.84 MB (23.7 MiB), totaling 91.99 MB (87.7 MiB).
Dividing 91.99 MB by 112.67 µs gives 0.8165 TB/s per GPU, or **816.5 GB/s per GPU**, matching the reported 816.49 GB/s per GPU.

**(b)** Dividing the durations gives 112.67 µs ÷ 28.67 µs = **3.93×**.
Under ncu, the cuTile kernel takes nearly four times as long.

**(c)** The DRAM traffic is almost the same (cuTile writes 3.90 MB, or 3.72 MiB, more), so byte volume does not explain the gap.
A B300 SM has 65,536 registers/SM and 2,048 threads/SM. Triton uses 77 registers/thread × 128 threads/block = 9,856 registers/block, so 65,536 registers/SM ÷ 9,856 registers/block = 6.6 gives 6 blocks/SM, or 768 threads/SM ÷ 2,048 threads/SM = **37.5%**.

cuTile uses 255 registers/thread × 256 threads/block = 65,280 registers/block, so only 1 block/SM fits, giving 256 threads/SM ÷ 2,048 threads/SM = **12.5%**. cuTile has one-third as many resident threads (10.65% vs 40.12% DRAM throughput), so occupancy is the first hypothesis to test rather than a proven cause.
:::
::::

:::: {.practiceletter letter="3" stars="2"}
Count the 16-byte loads: map the three Python load lines to SASS

The Triton kernel loads x, r, and w with three `tl.load` calls on lines 19 to 21 of the kernel file.
The SASS dump of the same kernel holds the load instructions.
The three Python lines are:

``` {.python title="kernels/k2p_add_rmsnorm_pair.py (lines 19 to 21)"}
x = tl.load(X + row * D + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.load(R + row * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
```

\(a\) The kernel uses BLOCK = 4,096 and 128 threads/block.
How many elements does one thread load for one tensor? (b) One 16 B global load (`LDG.E.128`) moves 8 BF16 values.
How many `LDG.E.128` instructions does one thread issue for one tensor, and for all three tensors? (c) The SASS dump below lists twelve `LDG.E.128` instructions.
Match your count from part (b) to those lines (eight belong to `x` and `r`, and four belong to `w`).

``` {.bash title="SASS dump of the Triton D = 4096 kernel: the 12 LDG.E.128 lines (dump line numbers)"}
68:         /*01c0*/              @!P1 LDG.E.128 R36, desc[UR8][R2.64] ;
71:         /*01e0*/              @!P1 LDG.E.128 R4, desc[UR8][R30.64] ;
78:         /*0220*/              @!P4 LDG.E.128 R8, desc[UR8][R2.64+0x800] ;
80:         /*0230*/              @!P4 LDG.E.128 R32, desc[UR8][R30.64+0x800] ;
87:         /*0270*/              @!P3 LDG.E.128 R12, desc[UR8][R2.64+0x1000] ;
89:         /*0280*/              @!P3 LDG.E.128 R24, desc[UR8][R30.64+0x1000] ;
96:         /*02c0*/              @!P2 LDG.E.128 R16, desc[UR8][R2.64+0x1800] ;
98:         /*02d0*/              @!P2 LDG.E.128 R20, desc[UR8][R30.64+0x1800] ;
326:         /*0b50*/              @!P1 LDG.E.128 R20, desc[UR8][R70.64] ;
341:         /*0bd0*/              @!P4 LDG.E.128 R24, desc[UR8][R70.64+0x800] ;
356:         /*0c60*/              @!P3 LDG.E.128 R28, desc[UR8][R70.64+0x1000] ;
357:         /*0c70*/              @!P2 LDG.E.128 R32, desc[UR8][R70.64+0x1800] ;
```

::: solution
Start from the data layout before you read the SASS dump.

**(a)** One block covers all 4,096 columns of a row.
Each thread loads 4,096 elements/block ÷ 128 threads/block = **32 elements/thread** per tensor.

**(b)** One `LDG.E.128` moves 16 B, and one BF16 value takes 2 B, so each instruction loads 16 B/instruction ÷ 2 B/element = 8 elements/instruction.
One tensor needs 32 elements/thread ÷ 8 elements/instruction = **4 instructions/thread**, and all three tensors need 3 × 4 = **12 instructions/thread**.

**(c)** In the SASS dump above, `x` uses lines 68, 78, 87, and 96, `r` uses lines 71, 80, 89, and 98, and `w` uses lines 326, 341, 356, and 357.
That totals 4 + 4 + 4 = **12 lines**, matching part (b).

The PTX of the same kernel shows the same loads before the SASS. It has 12 `ld.global.v4.b32` instructions, and each one moves the same 16 bytes.

Check: 4 + 4 + 4 = 12 SASS lines match the 12 loads per thread.
:::
::::

:::: {.practiceletter letter="4" stars="2"}
A register change that does not double the occupancy

A teammate says that lowering the Triton kernel from 77 to 64 registers per thread will double the occupancy at D = 4096.
The block size stays at 128 threads.
The D = 5000 Triton report uses 203 registers, and its block size is also 128 threads. (a) Compute the blocks per SM and the theoretical occupancy at 77 registers. (b) Compute the same values at 64 registers, and check the claim of the teammate. (c) Compute the blocks per SM and the occupancy at 203 registers, the D = 5000 case.

::: solution
Occupancy is the resident threads divided by 2048 threads per SM. The number of blocks that fit comes from the registers, and each block adds its threads.
The formula ignores the register allocation granularity, so it is an estimate that matches the ncu values for these cases.

The SM has 65,536 registers.
Each block needs the registers per thread times 128 threads.

**(a)** At 77 registers/thread, one block needs 77 registers/thread × 128 threads/block = 9,856 registers/block.
Dividing gives 65,536 registers/SM ÷ 9,856 registers/block = 6.65, so **6 blocks/SM** fit (768 threads/SM ÷ 2,048 threads/SM = **37.5%**), matching the Triton D = 4096 report.

**(b)** At 64 registers/thread, one block needs 64 registers/thread × 128 threads/block = 8,192 registers/block.
Dividing gives 65,536 registers/SM ÷ 8,192 registers/block = **8 blocks/SM** (1,024 threads/SM ÷ 2,048 threads/SM = **50%**).
Occupancy rises by 50% ÷ 37.5% = 1.33×, so the claim of doubling is wrong.

**(c)** At 203 registers/thread, one block needs 203 registers/thread × 128 threads/block = 25,984 registers/block.
Dividing gives 65,536 registers/SM ÷ 25,984 registers/block = 2.52, so **2 blocks/SM** fit (256 threads/SM ÷ 2,048 threads/SM = **12.5%**), matching the D = 5000 report.
:::
::::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_practice_ch14.py
```

::: mininote
Worked example · [Counting bytes per row of a fused kernel](#ch14:p01){.withpage}
:::

The practice problems use `exercises/solutions/practice_ch14.py`.

Use the B300 measurements and constants from Chapter 13. You can do the calculations on paper.
Then run the tests to compare your answer with the reference values.

Units: bytes are B, and FLOP is one floating-point operation.
Capacities use KiB, MiB, and GiB (powers of 1024).
Rates use GB/s and TFLOP/s (powers of 10).

### Problem 1 (easy) · Bytes and FLOP/B per element of fused add + RMSNorm {#problem-1-easy-bytes-and-flopb-per-element-of-fused-add-rmsnorm .unnumbered}

The fused add + RMSNorm kernel reads `x` and `r` for each element, and it writes `h` and `y` for each element.
Each BF16 value takes 2 B, and the kernel performs 6 FLOP/element.

\(a\) Find the bytes that the kernel moves per element. (b) Find the FLOP/B of the kernel.

Hint: Add the two reads and the two writes.
Then divide the FLOP per element by the bytes per element.
Implementation: `b1_fused_traffic()`.
Self-check format: (a) an integer, (b) a number.

### Problem 2 (easy) · Shared memory (SMEM) bytes of the GEMM stages {#problem-2-easy-shared-memory-smem-bytes-of-the-gemm-stages .unnumbered}

A BF16 GEMM tile has `bm = 128`, `bn = 256`, and `bk = 64`.
The kernel uses 3 stages.
Each stage holds one A tile (bm × bk) and one B tile (bk × bn).

\(a\) Find the bytes in one stage. (b) Find the bytes in the three stages, in B and in KiB. (c) The compiler reports 147,472 B. Compare your total with this value.

Hint: Count the elements in both tiles.
Then multiply by 2 B for each element.
One KiB is 1024 B.
Implementation: `b2_stage_bytes()`.
Self-check format: (a) an integer, (b) an integer and a number, (c) the difference as an integer.

### Problem 3 (medium) · A load without a mask (debugging) {#problem-3-medium-a-load-without-a-mask-debugging .unnumbered}

A Triton kernel loads one row with `tl.load(X + row * D + cols, other=0.0)`.
The mask argument is missing.
The row length is $D = 4000$, `BLOCK = 4096`, there are $M = 4096$ rows, and the data type is BF16.

\(a\) Find the number of elements per row that the load reads outside D. (b) Find the number of elements and the bytes that one call reads outside D. (c) Does this bug stop the kernel with an error, or does it give wrong values with no message?
Answer with one word: error or silent.

Hint: One row reads BLOCK columns. Only D columns are real.
Implementation: `b3_out_of_range()`.
Self-check format: (a) an integer, (b) two integers, (c) one word.

### Problem 4 (medium) · Compute the block count {#problem-4-medium-coding-the-number-of-blocks .unnumbered}

A vector add runs on $N = 50{,}000$ elements.
Each CTA (thread block) has 256 threads.
Write a function that returns the number of CTAs.
If the division leaves a remainder, the function adds one more CTA.

Hint: Use integer math for the ceiling of $N / 256$. The form `(n + block - 1) // block` gives the ceiling.
Implementation: `b4_blocks(n, block)`.
Self-check format: an integer.

### Problem 5 (medium) · Check for power-of-two tile sizes {#problem-5-medium-coding-tile-sizes-are-powers-of-2 .unnumbered}

A cuTile tile dimension must be a power of 2.
For a row length D, the tile holds the smallest power of 2 that is at least D. The tile columns past D are padding columns.

\(a\) For $D = 4000$, find the tile size and the number of padding columns. (b) For $D = 5000$, find the same two values.

Hint: Find the smallest power of 2 that is greater than or equal to D.
Implementation: `b5_next_pow2(d)` and `b5_padding(d)`.
Self-check format: (a) two integers, (b) two integers.

### Problem 6 (hard) · Arithmetic intensity of one tile {#problem-6-hard-arithmetic-intensity-of-one-tile .unnumbered}

One k step reads and computes a BF16 tile with `bm = 128`, `bn = 256`, and `bk = 64`.
The FLOP count is $2 \times bm \times bn \times bk$. The bytes read are $(bm + bn) \times bk \times 2$.

\(a\) Write the FLOP/B of one k step as a formula, and find its value. (b) Explain why bk cancels out of the formula.

Hint: bk appears in both the numerator and the denominator.
Implementation: `b6_tile_ai(bm, bn)`.
Self-check format: (a) a formula and a number, (b) one sentence.

### Practice problems {#practice-problems-12 .unnumbered}

1.  [Count bytes per fused row](#ch14:p01){.withpage} ★
2.  [Compare two profiler reports](#ch14:p02){.withpage} ★★
3.  [Find the 16 B loads in SASS](#ch14:p03){.withpage} ★★
4.  [Explain a change in occupancy after reducing registers](#ch14:p04){.withpage} ★★★
5.  [Choose between 4 B and 8 B per element](#ch14:p05){.withpage} ★★
6.  [Find a bug hidden at D = 4096](#ch14:p06){.withpage} ★★★
7.  [Choose padding for D = 5000](#ch14:p07){.withpage} ★★★
8.  [Express a copy gap in bytes and GB/s](#ch14:p08){.withpage} ★★
9.  [Check a reported GEMM rate](#ch14:p09){.withpage} ★★
10.  [Estimate the gap to SDPA](#ch14:p10){.withpage} ★★★
11.  [Count warp shuffles in PTX and SASS](#ch14:p11){.withpage} ★★
12.  [Find the wait and read for a cuTile load](#ch14:p12){.withpage} ★★★
13.  [Choose a programming model for Hopper](#ch14:p13){.withpage} ★★★

## ex12 · Memory and communication sizing for TP, PP and FSDP, and overlap {#ex12-memory-and-communication-sizing-for-tp-pp-and-fsdp-and-overlap}

::: mininote
[Chapter 14](#ch12) · `exercises/problems/ex12_parallelism_sizing.md` · `exercises/solutions/ex12_parallelism_sizing.py`
:::

:::: practicelabel
Hand calc 1 · 16 bytes per parameter, and ZeRO

A 7B model runs with data parallel size dp = 8.
DDP keeps a full copy of the training state on each GPU. ZeRO (a method that splits the training state across the GPUs) comes in stages.
Leave out the activations.
How much memory does each GPU hold for the parameters, the gradients, and the optimizer state with DDP, ZeRO-1, and ZeRO-3 (FSDP, the PyTorch form of ZeRO-3)?

::: solution
**Why 16 B/parameter?** Each parameter needs 2 B for its BF16 weight, 2 B for its BF16 gradient, and 12 B for the FP32 master weight and two Adam moments.
That totals 2 + 2 + 12 = 16 B/parameter.

For 7 × $10^{9}$ parameters, the three parts are weights at 14 × $10^{9}$ B (13.0 GiB), gradients at 14 × $10^{9}$ B (13.0 GiB), and optimizer state at 84 × $10^{9}$ B (78.2 GiB).
Together they total 112 × $10^{9}$ B ÷ $2^{30}$ B/GiB = 104.3 GiB.

- DDP: every GPU holds all three parts, giving 112 × $10^{9}$ B = **104.3 GiB/GPU**.

- ZeRO-1: only the optimizer state splits across 8 GPUs.
  Each GPU holds (14 + 14 + 84 ÷ 8) × $10^{9}$ B = 38.5 × $10^{9}$ B = **35.9 GiB/GPU**.

- ZeRO-3: all three parts split across 8 GPUs.
  Each GPU holds 112 × $10^{9}$ B ÷ 8 = 14 × $10^{9}$ B = **13.0 GiB/GPU**, and each forward and backward pass runs an all-gather to collect the shards.

A B300 has 268.6 GiB/GPU of HBM, so all three cases fit before activations are counted.
Even DDP uses only 104.3 GiB of the 268.6 GiB/GPU.
:::
::::

:::: practicelabel
Hand calc 2 · Time for a ring all-reduce

A ring all-reduce (a method where the GPUs pass pieces around a ring, sum them, and give every GPU the full sum) runs on a gradient of 2 GB (2 × $10^{9}$ B, which is 1.8626 GiB) across 8 GPUs.
NVLink is the fast link inside one node.
InfiniBand (IB) is the network between nodes.
What are the bytes that each GPU sends, and how long does the all-reduce take at 720 GB/s over NVLink and at 40 GB/s over IB?

::: solution
The ring has two phases.
Reduce-scatter sends ((N − 1) / N) × S per GPU, and all-gather sends the same volume again.
Together each GPU sends 2 × ((N − 1) / N) × S.

For B300 NVLink, the nominal rate is 900 GB/s per GPU per direction (1.8 TB/s per GPU bidirectional, chapter 14).
Multiplying by 0.8 efficiency gives 720 GB/s per GPU. For IB, the assumed nominal rate is 50 GB/s per GPU times 0.8 = 40 GB/s per GPU (not a B300 measurement).

With N = 8 GPUs and S = 2 × $10^{9}$ B (1.86 GiB), each GPU sends 2 × (7 / 8) × 2 × $10^{9}$ B = **3.5 × $10^{9}$ B/GPU (3.26 GiB/GPU)**.

- NVLink: (3.5 × $10^{9}$ B/GPU) ÷ (720 × $10^{9}$ B/s per GPU) = **4.86 ms**.

- IB: (3.5 × $10^{9}$ B/GPU) ÷ (40 × $10^{9}$ B/s per GPU) = **87.5 ms**.

As N grows, the traffic per GPU approaches 2S = 4 × $10^{9}$ B/GPU (3.73 GiB/GPU), so the run time stays nearly flat for large N.
:::
::::

:::: practicelabel
Hand calc 3 · Pipeline bubble and overlap

In 1F1B (a pipeline schedule that alternates one forward and one backward pass), a microbatch is a small part of the batch that flows through the pipeline. (a) With p = 8 stages and m = 32 microbatches, what is the bubble fraction (the idle share of the time)?
What is the smallest m that gives a bubble of 5% or less? (b) A backward pass takes 10 ms per bucket, for 4 buckets.
A bucket is a group of gradients that is sent together.
The communication of each bucket takes 12 ms, or 6 ms.
What is the total time with overlap?

::: solution
**(a)** Each stage sits idle for p − 1 slots while the pipeline fills and drains.
So the bubble fraction is (p − 1) / (m + p − 1) = 7 / 39 ≈ **0.179 (17.9%)**.
For 5% or less, 7 / (m + 7) ≤ 0.05 requires m + 7 ≥ 140.
So the smallest value is **m = 133**.

**(b)** The communication of a bucket starts when its backward pass ends and the previous communication ends.
Each bucket finishes at max(ready time, previous finish) + communication time.

- 12 ms per bucket: the buckets are ready at 10, 20, 30, and 40 ms.
  They finish at 22, 34, 46, and **58 ms**.
  Without overlap, the total is 40 ms of compute plus 48 ms of communication, which is 88 ms.
  Here the communication is slower than the compute, so the buckets wait.

- 6 ms per bucket: the buckets finish at 16, 26, 36, and **46 ms**.
  Without overlap, the total is 40 + 24 = 64 ms.
  Only the last 6 ms of communication stays exposed.

Check: 7 ÷ 39 = 0.179, which gives the bubble fraction.
:::
::::

::: callout
Coding lab · `adam_bytes_per_gpu(...), overlap_times(...), feasible_configs(...)`

Implement the memory per GPU for each ZeRO stage, the overlap time, and a search over (tp, pp, dp) settings.
Find every setting that fits a 70B model on 64 GPUs.
:::

``` {.bash title="Test run · this set only (from the book root)"}
python -m pytest -q exercises/test_part2.py -k ex12
```

::: mininote
Worked example · [Choosing a ZeRO stage for a 60B model](#ch12:p02){.withpage}
:::

**Constants and sources:** Model state takes 16 B/param.
That breaks down into 2 B/param of BF16 weights, 2 B/param of BF16 gradients, and 12 B/param of FP32 master weights plus the first and second Adam moments m and v (from the ZeRO paper).

**Link speeds and units:** Each B300 (SM103) GPU has 268.6 GiB/GPU of HBM (275,040 MiB/GPU, or 288.4 × $10^{9}$ B/GPU).
Unidirectional NVLink bandwidth is 720 GB/s per GPU, which is the nominal 900 GB/s per GPU times an achieved efficiency of 0.8.

InfiniBand (IB) bandwidth is 40 GB/s per GPU, which is an assumed value: the nominal 50 GB/s per GPU times 0.8 efficiency (not a B300 measurement).
Assume each GPU owns one IB port.
If k GPUs share one network interface card (NIC), multiply the IB time by k.

Units follow IEC for capacities and SI for rates: GiB = $2^{30}$ B, while GB = $10^{9}$ B and MB = $10^{6}$ B (1 GiB = 1.073741824 GB).
Capacities and per-GPU footprints appear in GiB, with the decimal byte count shown once in parentheses.
Traffic and rates stay in B, GB/s, and TB/s.

### Problem 1 (easy) · 16 bytes per parameter and ZeRO {#problem-1-easy-16-bytes-per-parameter-and-zero .unnumbered}

A model has 7B ($7 \times 10^{9}$) parameters, and the data parallel size is `dp = 8`.
Compare DDP (every GPU holds a full copy of the state) with ZeRO-1, ZeRO-2, and ZeRO-3 (FSDP).
These stages split the optimizer state, the gradients, and the parameters across the `dp` GPUs, one stage at a time.
For each option, find the per-GPU (param, grad, optimizer) memory (GiB/GPU) and the total (GiB/GPU).
Leave out activations.

Hint: ZeRO-1 splits only the optimizer state (12 B/param).
ZeRO-2 also splits the gradients (2 B/param).
ZeRO-3 also splits the parameters (2 B/param), which are divided by `dp`.
Implementation: `adam_bytes_per_gpu(params, dp, zero) -> (param, grad, optim)`, in bytes.
Divide by `2**30` to get GiB.
Self-check format: Four totals, in GiB/GPU: 104.3 (DDP), 35.9 (ZeRO-1), 24.4 (ZeRO-2), and 13.0 (ZeRO-3).
They are 112, 38.5, 26.25, and 14 × $10^{9}$ B. For example, ZeRO-2 has `param 13.0 GiB/GPU + grad 1.6 GiB/GPU + optim 9.8 GiB/GPU = 24.4 GiB/GPU`.

### Problem 2 (easy) · Time for a ring all-reduce {#problem-2-easy-time-for-a-ring-all-reduce .unnumbered}

The gradients of 1B ($10^{9}$) parameters in BF16 (2 B per element) are 2 GB ($2 \times 10^{9}$ B, which is 1.8626 GiB).
Sum them across N = 8 GPUs with a ring all-reduce.
In a ring all-reduce, the GPUs form a ring, and they run a reduce-scatter followed by an all-gather.
A reduce-scatter sums the data and leaves each GPU with one piece of the result.
An all-gather gives every GPU all the pieces.

\(a\) Find the traffic per GPU (B/GPU). (b) Find the time (ms) over NVLink at 720 GB/s per GPU. (c) Find the time (ms) over IB at 40 GB/s per GPU with latency $\alpha = 0$ µs. (d) As N becomes very large, what value does the traffic per GPU approach?

Hint: $2(N-1)/N \cdot S$. The reduce-scatter and the all-gather each take $(N-1)/N \cdot S$.
Implementation: `ring_allreduce_bytes(size, n)` and `ring_allreduce_time_s(size, n, bw_bps, alpha_s=0.0)`.
Self-check format: (a) 3.5e9 B/GPU, (b) 4.86 ms, (c) 87.5 ms, (d) `2S` (= 4 GB/GPU).

### Problem 3 (medium) · Why TP must stay inside one node {#problem-3-medium-why-tp-must-stay-inside-one-node .unnumbered}

Tensor parallelism (TP) splits the matrix operations of one layer across several GPUs so they run in parallel.
Use sequence length $s = 4096$ tokens, microbatch size $b = 1$, hidden size $h = 8192$, and $\mathit{tp} = 8$. Activations are BF16 (2 B/element), and each layer runs 2 all-reduces in the forward pass (attention and MLP) and 2 in the backward pass.

\(a\) Find the traffic per GPU per layer (MB/GPU/layer, decimal MB = $10^{6}$ B).
(b) Find the time (ms/layer) over NVLink at 720 GB/s per GPU and over IB at 40 GB/s per GPU.
(c) In an 80-layer model with TP over IB, find how much time each step adds (one microbatch, s/step).

Hint: One activation tensor is $s \cdot b \cdot h \cdot 2$ B. Multiply by the number of layers.
Implementation: `tp_comm_bytes_per_layer(s, b, h, tp, bpe=2)`.
Self-check format: (a) ≈ 469.8 MB/GPU/layer, (b) ≈ 0.65 ms over NVLink and 11.7 ms over IB (ms/layer), (c) 0.94 s/step over IB versus 0.052 s/step over NVLink (an extra time of about 0.89 s/step).

### Problem 4 (medium) · The pipeline bubble {#problem-4-medium-the-pipeline-bubble .unnumbered}

In 1F1B (one-forward-one-backward, a schedule that alternates the forward and backward passes of each microbatch), there are $p = 8$ stages and $m = 32$ microbatches.
Find the bubble fraction (the idle share of the total time, as a decimal).
Also find the smallest $m$ (microbatches) that makes the bubble 5% or less.

Hint: $(p-1)/(m+p-1)$. The bubble fraction is the idle time divided by the total time, which is $(p-1)/(m+p-1)$. The ratio $(p-1)/m$ shows the increase over the ideal time.
Practice 7 uses it.
Implementation: `pp_bubble_fraction(p, m)` and `pp_min_microbatches(p, target)`.
Self-check format: The bubble fraction (3 digits after the point), and the smallest $m$ (an integer): 0.179 and 133.

### Problem 5 (hard) · The gain from overlap {#problem-5-hard-the-gain-from-overlap .unnumbered}

The backward pass takes 10 ms per bucket, for 4 buckets.
Each bucket’s gradient communication takes (a) 12 ms per bucket, or (b) 6 ms per bucket.
Find the serial total time (ms), the total time with overlap (ms), the gain (ms), and the exposed communication time (ms), which is the communication time that does not hide behind compute.

Hint: The communication stream is first in, first out (FIFO): $\mathit{finish}_i = \max(\mathit{ready}_i, \mathit{finish}_{i-1}) + \mathit{comm}_i$. If communication takes longer than compute, the total is the time when the first bucket is ready, plus the sum of all communication times.
Implementation: `overlap_times(compute, comm) -> (serial, overlapped)`.
Self-check format: (a) serial 88 ms, overlap 58 ms, gain 30 ms, exposed communication 18 ms. (b) serial 64 ms, overlap 46 ms, gain 18 ms, exposed communication 6 ms.

### Problem 6 (hard) · Communication volume of EP all-to-all and CP ring {#problem-6-hard-communication-volume-of-ep-all-to-all-and-cp-ring .unnumbered}

Find the communication volume of expert parallelism (EP, which splits the experts of a mixture-of-experts (MoE) model across GPUs) and context parallelism (CP, which splits a long sequence across GPUs).
Use BF16 (2 B per element).

\(a\) An all-to-all sends each token to the GPU that owns its expert (dispatch), then returns the results (combine).
In an MoE layer with `tokens = 8192`, hidden size $h = 4096$, `top_k = 2` experts per token, and `ep = 8`, find the traffic per GPU for one all-to-all (B/GPU) and the total per layer across dispatch and combine in forward and backward (B/GPU/layer).

\(b\) In CP with sequence length $s = 32768$, microbatch size $b = 1$, key/value dimension `kv_dim = 1024`, and `cp = 4`, find the forward-pass traffic per GPU for the key (K) and value (V) tensors of one layer (B/GPU/layer).

Hint: (a) A GPU does not send the $1/\mathit{ep}$ share that stays on itself. (b) There are two tensors, K and V, and $(\mathit{cp}-1)$ steps.
Implementation: `ep_alltoall_bytes(tokens, h, top_k, ep, bpe=2)` and `cp_ring_kv_bytes_fwd(s, b, kv_dim, cp, bpe=2)`.
Self-check format: (a) 117,440,512 B/GPU for one all-to-all, and 4 times that per layer (469,762,048 B/GPU/layer). (b) 100,663,296 B/GPU.

### Problem 7 (hard) · Search the parallel configurations {#problem-7-hard-search-the-parallel-configurations .unnumbered}

A 70B-parameter model trains on 64 B300 (SM103) GPUs.
Each GPU has 268.6 GiB/GPU of HBM (288.4 × $10^{9}$ B/GPU), which is the capacity limit for every fit check below.
Assume a fixed activation budget of 18.6 GiB/GPU (20 × $10^{9}$ B/GPU).

Use the ZeRO-1 memory model, where `tp·pp` shards the parameters and gradients (4 B/param combined) and `tp·pp·dp` shards the 12 B/param optimizer state.
Consider all layouts with $\mathit{tp} \cdot \mathit{pp} \cdot \mathit{dp} = 64$, $\mathit{tp} \le 8$, and $\mathit{pp} \in \{1, 2, 4, 8\}$:

\(a\) Find all the configurations that fit. (b) Calculate by hand the memory per GPU for `(8,1,8)`. (c) Explain why `(1,1,64)` does not work.

Hint: With the parameter share per GPU $\mathit{shard} = P / (\mathit{tp} \cdot \mathit{pp})$ (parameters/GPU), the memory is $4 \text{ B/param} \times \mathit{shard} + 12 \text{ B/param} \times \mathit{shard} / \mathit{dp} + 18.6$ GiB (the activation budget, 20 × $10^{9}$ B).
Implementation: `config_memory_gib(params, tp, pp, dp, act_gib)` and `feasible_configs(params, world, mem_gib, act_gib)`, with memory in GiB.
Self-check format: (b) 63.4 GiB/GPU (68.125 × $10^{9}$ B/GPU). (a) 15 configurations fit. `(8,1,8)` is in the list, and `(1,1,64)` is not. (c) `(1,1,64)` needs 291.6 GiB (313.125 × $10^{9}$ B) per GPU, which is more than 268.6 GiB.

### Practice problems {#practice-problems-13 .unnumbered}

1.  [Explain a 12.5× slowdown in an NCCL test](#ch12:p01){.withpage} ★★
2.  [Fit a 60B model on eight B300s with ZeRO](#ch12:p02){.withpage} ★★
3.  [Find why 1 MiB DDP buckets can cost more](#ch12:p03){.withpage} ★★★
4.  [Price a cross-node expert exchange](#ch12:p04){.withpage} ★★★
5.  [Estimate the KV cache saved by GQA](#ch12:p05){.withpage} ★★★
6.  [Find where a training job stopped](#ch12:p06){.withpage} ★★★★
7.  [Budget one step of a 70B model on 64 GPUs](#ch12:p07){.withpage} ★★★★

## ex15 · Mixture-of-Experts · Dual-Level NVFP4 · SM103 Grouped GEMM {#ex15-mixture-of-experts-dual-level-nvfp4-sm103-grouped-gemm}

::: mininote
[Chapter 15](#ch15) · `exercises/problems/ex15_moe_nvfp4_grouped_gemm.md` · `exercises/solutions/ex15_moe_nvfp4_grouped_gemm.py`
:::

:::: practicelabel
Hand calc 1 · Single-B300 MoE weight footprint in BF16 vs NVFP4

A $48$-layer SwiGLU MoE model has $E = 128$ routed experts per layer, hidden size $H = 4096$, and per-expert intermediate width $I = 1536$ ($3 H I$ parameters per expert across `gate`, `up`, and `down`).
Compute total routed parameters, total weight footprint in `GiB` in BF16 ($2.0\text{ B/param}$) and dual-level NVFP4 ($0.5\text{ B}$ `E2M1` data $+ 1\text{ B}$ `UE4M3` micro-scale per 16 elements $= 0.5625\text{ B/param}$), and remaining HBM3e headroom for KV cache on one B300 ($268.6\text{ GiB}$).

::: solution
Step 1 (parameter counts).
Each expert holds $3 \times 4096 \times 1536 = 18{,}874{,}368$ parameters; each layer holds $128 \times 18{,}874{,}368 = 2{,}415{,}919{,}104$ parameters; across $L = 48$ layers the routed stack totals $48 \times 2{,}415{,}919{,}104 = \mathbf{115{,}964{,}116{,}992}$ parameters ($115.96\text{B}$).

Step 2 (BF16 vs NVFP4 GiB).
Dividing total bytes by $1024^{3} = 1{,}073{,}741{,}824$:
$$\text{BF16}: \frac{115{,}964{,}116{,}992 \times 2.0}{1024^{3}} = \mathbf{216.00\text{ GiB}} \quad (52.60\text{ GiB free HBM3e}),$$
$$\text{NVFP4}: \frac{115{,}964{,}116{,}992 \times 0.5625}{1024^{3}} = \mathbf{60.75\text{ GiB}} \quad (207.85\text{ GiB free HBM3e},\ 3.56\times\text{ smaller}).$$
Verified in `exercises/solutions/ex15_moe_nvfp4_grouped_gemm.py` (`moe_weight_footprint`).
:::
::::

:::: practicelabel
Hand calc 2 · The three MoE token counts ($R$, $M_{\text{post\_pad}}$, and $M_{\text{alloc}}$)

Given $T = 512$ tokens, Top-$K = 2$, $E = 8$ experts, and runtime expert counts $m = [310, 0, 45, 128, 19, 512, 3, 7]$, compute $R = T K$, padded counts, $M_{\text{post\_pad}}$, tile count, padding overhead (%), and static CUDA-Graph allocation $M_{\text{alloc}} = T K + E(\text{tile\_M} - 1)$ at $\text{tile\_M} = 128$ vs Swap-AB decode $\text{tile\_M} = 16$.

::: solution
Logical token-expert assignments total $R = 512 \times 2 = \mathbf{1{,}024}$.

- **Regular grouped GEMM ($\text{tile\_M} = 128$):** Rounding each nonzero $m_{e}$ up to a multiple of 128 gives $[384, 0, 128, 128, 128, 512, 128, 128]$, summing to $M_{\text{post\_pad}} = \mathbf{1{,}536}$ rows ($\mathbf{12}$ tiles, $+50.0\%$ padding overhead over $R$), while CUDA-Graph static sizing reserves $M_{\text{alloc}} = 1{,}024 + 8 \times 127 = \mathbf{2{,}040}$ rows.

- **Swap-AB decode ($\text{tile\_M} = 16$ on operand $B$):** Padded counts drop to $[320, 0, 48, 128, 32, 512, 16, 16]$, summing to $M_{\text{post\_pad}} = \mathbf{1{,}072}$ rows ($\mathbf{67}$ tiles, only $+4.69\%$ padding overhead) with $M_{\text{alloc}} = 1{,}024 + 8 \times 15 = \mathbf{1{,}144}$ rows.

Verified in `exercises/solutions/ex15_moe_nvfp4_grouped_gemm.py` (`moe_padding_bounds`).
:::
::::

:::: practicelabel
Hand calc 3 · SM103 $K = 96$ circular SMEM descriptor windows

On SM103, `UTCOMMA.BLOCK16` consumes $K_{\text{inst}} = 96$ FP4 elements ($48\text{ B}$) per MMA across three $128\text{ B}$ TMA-swizzled SMEM buffers ($\text{TileK} = 768 = 384\text{ B}$, 8 MMA steps).
Identify which MMA steps straddle a $128\text{ B}$ buffer boundary and require circular descriptor wrapping (`lbo_mode = 1`).

::: solution
Stepping $[48 i,\; 48 i + 48)$ across $i = 0\dots 7$ against buffer boundaries at $128\text{ B}$ and $256\text{ B}$:

- **`MMA0`** $[0, 48)$ and **`MMA1`** $[48, 96)$ stay inside `buf0` (`lbo_mode = 0`).

- **`MMA2`** $[96, 144)$ reads $32\text{ B}$ $[96, 128)$ from `buf0` and wraps $16\text{ B}$ $[0, 16)$ into `buf1` (**straddles**, `lbo_mode = 1`).

- **`MMA3`** $[144, 192)$ and **`MMA4`** $[192, 240)$ stay inside `buf1` (`lbo_mode = 0`).

- **`MMA5`** $[240, 288)$ reads $16\text{ B}$ $[112, 128)$ from `buf1` and wraps $32\text{ B}$ $[0, 32)$ into `buf2` (**straddles**, `lbo_mode = 1`).

- **`MMA6`** $[288, 336)$ and **`MMA7`** $[336, 384)$ finish cleanly inside `buf2` (`lbo_mode = 0`).

Exactly two instructions—**`MMA2`** and **`MMA5`**—require circular SMEM wrapping.
Verified in `exercises/solutions/ex15_moe_nvfp4_grouped_gemm.py` (`sm103_circular_smem_trace`).
:::
::::

## ex16 · Megakernels · Blackwell CLC · Stream-K · L2 Release-Acquire {#ex16-megakernels-blackwell-clc-stream-k-l2-release-acquire}

::: mininote
[Chapter 16](#ch16) · `exercises/problems/ex16_megakernels_persistent_scheduling.md` · `exercises/solutions/ex16_megakernels_persistent_scheduling.py`
:::

:::: practicelabel
Hand calc 1 · Wave quantization vs Stream-K and busy-SM skew on 148 B300 SMs

\(a\) For $T = 160$ tiles of $K_{\text{iters}} = 128$ on $N_{\text{SM}} = 148$ B300 SMs, compute whole-tile SM utilization (%) and two-phase Stream-K SM utilization (%) plus ideal speedup ceiling.
(b) For $T = 592 = 4 \times 148$ tiles when 28 SMs are held by a high-priority stream for $2.0\,t_{\text{tile}}$, compare completion time under Static Persistent, whole-tile CLC, and CLC + Stream-K.

::: solution
\(a\) Whole-tile scheduling needs $W = \lceil 160 / 148 \rceil = 2$ waves (136 idle SMs in Wave 2), giving $\eta_{\text{whole}} = 160 / 296 = \mathbf{54.05\%}$ ($256$ max $K$-iters/SM).
Two-phase Stream-K runs 148 full tiles ($128$ $K$-iters/SM) and splits $12 \times 128 = 1{,}536$ remainder slices into $\lceil 1{,}536 / 148 \rceil = 11$ extra iterations ($K_{\max} = 139$), reaching $\eta_{\text{SK}} = 20{,}480 / (148 \times 139) = \mathbf{99.55\%}$ and ideal speedup $256 / 139 = \mathbf{1.84\times}$.

\(b\) Under 28-SM skew for $2.0\,t_{\text{tile}}$: Static Persistent waits for the 28 delayed CTAs to finish all 4 static tiles ($2.0 + 4.0 = \mathbf{6.00\,t_{\text{tile}}}$); whole-tile CLC completes $2 \times 120 = 240$ tiles on free SMs and runs the remaining $352$ tiles in $\lceil 352 / 148 \rceil = 3$ waves ($2.0 + 3.0 = \mathbf{5.00\,t_{\text{tile}}}$); CLC + Stream-K splits those 352 tiles evenly in $\lceil 352 \times 128 / 148 \rceil / 128 = 2.383$ tile-equivalents ($\mathbf{4.38\,t_{\text{tile}}}$, $1.37\times$ faster than Static).
Verified in `exercises/solutions/ex16_megakernels_persistent_scheduling.py`.
:::
::::

:::: practicelabel
Hand calc 2 · Decoding a 128-bit SM103 CLC response and UB rules

In a $2 \times 2 \times 1$ cluster, the 16 B CLC response contains four words. From `R4` to `R7` they are `0x0000001c`, `0x0003000a`, `0x00000001` and `0x00000000`. Decode the response and state both PTX ISA 9.5 rules for undefined behavior.

::: solution
Bit 0 of $R_{6}$ is $\texttt{0x1} \mathbin{\&} 1 = 1$, so `is_canceled = True`.
Unpacking $R_{4}$ and $R_{5}$ gives anchor coordinate $\text{first\_ctaid} = (28,\ \texttt{0x000a} = 10,\ \texttt{0x0003} = 3)$, so the four cluster CTAs execute $(28, 10, 3)$, $(29, 10, 3)$, $(28, 11, 3)$, and $(29, 11, 3)$.
**UB Rule 1:** never execute `query_cancel.get_first_ctaid` when `is_canceled == False` (guard with `@p_ok`).
**UB Rule 2:** never issue a new `try_cancel` after observing `is_canceled == False`, and always execute `fence_view_async_shared()` (`FENCE.VIEW.ASYNC.S`) before reusing the response buffer.
Verified in `exercises/solutions/ex16_megakernels_persistent_scheduling.py` (`decode_clc_response_b128`).
:::
::::

:::: practicelabel
Hand calc 3 · Single-layer L2 residency and 227 KiB / 65,536-register megakernel budget

Compare Llama-3.2-1B ($D=2048, H_q=32, H_{kv}=8, d_h=64, I=8192$, BF16) vs Llama-3.1-8B ($D=4096, H_q=32, H_{kv}=8, d_h=128, I=14336$, BF16 and NVFP4) against B300’s $126\text{ MiB}$ L2, and verify that 13 SMEM pages of $16\text{ KiB} + 19\text{ KiB}$ static state and $(R_{\text{sys}}, R_{\text{cons}}) = (64, 104)$ fit 1 persistent 640-thread CTA/SM.

::: solution
Llama-3.2-1B has $60{,}817{,}408$ linear params $= \mathbf{116.00\text{ MiB}}$ BF16 ($92.1\%$ of L2, fits; cold floor $18.10\ \mu\text{s}$).
Llama-3.1-8B has $218{,}103{,}808$ linear params $= \mathbf{416.00\text{ MiB}}$ BF16 ($3.30\times$ L2, thrashes without `EVICT_FIRST`; cold floor $64.91\ \mu\text{s}$), whereas NVFP4 shrinks it to $\mathbf{117.00\text{ MiB}}$ ($92.9\%$ of L2, fits; cold floor $18.25\ \mu\text{s}$).
On each SM, $13 \times 16\text{ KiB} + 19\text{ KiB} = 227.0\text{ KiB} = 232{,}448\text{ B}$ hits B300’s opt-in SMEM ceiling with $0\text{ B}$ slack, and $128 \times 64 + 512 \times 104 = \mathbf{61{,}440} \le 65{,}536$ registers leaves $4{,}096$ spare registers with $0\text{ B}$ spills.
Verified in `exercises/solutions/ex16_megakernels_persistent_scheduling.py`.
:::
::::

## ex17 · GPU Compiler Internals · GF(2) Layouts · NVPTX · SASS Scoreboards {#ex17-gpu-compiler-internals-gf2-layouts-nvptx-sass-scoreboards}

::: mininote
[Chapter 17](#ch17) · `exercises/problems/ex17_gpu_compiler_internals.md` · `exercises/solutions/ex17_gpu_compiler_internals.py`
:::

:::: practicelabel
Hand calc 1 · CuTe TMEM offset folding and 2D liveness packing on B300

\(a\) Evaluate `!cute.memref<f32, tmem, "(128,256):(65536,1)">` at $(\text{lane} = 95, \text{col} = 192)$ in decimal and hex.
(b) Pack TMEM intervals `O_acc` $[0,10]$ ($256$ cols), `S_acc` $[1,4]$ ($128$ cols), and `P_tmem` $[4,7]$ ($128$ cols) against B300’s 512-column TMEM ceiling.

::: solution
\(a\) $\text{offset} = 95 \times 65{,}536 + 192 = \mathbf{6{,}226{,}112} = (\texttt{0x5f} \ll 16) \mid \texttt{0xc0} = \mathbf{\texttt{0x005f00c0}}$, which `cute-fold-static` folds into a uniform descriptor offset when `col` is compile-time constant.
(b) `O_acc` occupies $[0, 256)$ and `S_acc` occupies $[256, 384)$; because `P_tmem` $[4,7]$ is simultaneously live with `S_acc` at step 4 ($4 \le 4$), it cannot reuse $[256, 384)$ and takes $[384, 512)$, hitting $\mathbf{512 / 512}$ TMEM columns exactly.
Verified in `exercises/solutions/practice_ch17.py` (`p5_cute_tmem_address`, `p8_2d_smem_tmem_packing`).
:::
::::

:::: practicelabel
Hand calc 2 · `.reqntid` vs `-maxrregcount` and 3-CTA/SM `.maxnreg` budgeting

Explain why `ptxas -maxrregcount=48` is ignored on a PTX kernel carrying `.reqntid 256`, and compute the exact `.maxnreg` directive needed to run 3 CTAs/SM on B300 ($65{,}536$ regs/SM, 8-register/thread warp allocation step).

::: solution
Whenever a PTX entry declares `.reqntid` or `.maxntid`, `ptxas` ignores the CLI `-maxrregcount` flag unless `.maxnreg` is emitted in the PTX header.
Three 256-thread CTAs require $768$ resident threads/SM, giving $\lfloor 65{,}536 / 768 \rfloor = 85.33$ registers/thread; rounding down to B300’s 8-register warp step yields **`.maxnreg 80`** ($20{,}480$ regs/CTA $\Rightarrow 3$ CTAs/SM $= 37.5\%$ occupancy, whereas 88 regs/thread drops to 2 CTAs/SM $= 25.0\%$).
Verified in `exercises/solutions/practice_ch17.py` (`p4_maxnreg_for_3_ctas_per_sm`).
:::
::::

:::: practicelabel
Hand calc 3 · Decoding 128-bit SM103 SASS `word1[63:41]` scoreboards

Decode `stall`, `!yield`, `wrtdb`, `readb`, and `watdb` from `word1 = 0x000e6e0000002100` (`0x0010 S2R R0, SR_TID.X`) and `word1 = 0x002fda0003f26070` (`0x0050 ISETP`), and name the hardware scoreboard linking them.

::: solution
Extracting bits $[63:41]$ (`word1 >> 41`):

- **`0x0010 S2R`:** $\texttt{stall} = 7$, $\texttt{!yield} = 1$, $\texttt{wrtdb} = 1$ (**`SB1`**), $\texttt{readb} = 7$ (none), $\texttt{watdb} = \texttt{0x00}$.

- **`0x0050 ISETP`:** $\texttt{stall} = 13$, $\texttt{!yield} = 0$ (`YIELD`), $\texttt{wrtdb} = 7$ (none), $\texttt{readb} = 7$ (none), $\texttt{watdb} = \texttt{0x02}$ (bit 1 set $\Rightarrow$ waits on **`SB1`**).

Producer `0x0010` writes scoreboard `SB1` and consumer `0x0050` stalls on `SB1` (`short_scoreboard` in `ncu`).
Verified in `exercises/solutions/ex17_gpu_compiler_internals.py` (`parse_and_lint_sass_scoreboards`).
:::
::::

## Self-assessment rubric {#self-assessment-rubric .unnumbered}

After each set, pick the cell in each row that is closest to your level.
If the five rows add up to 5–9 points, or if any row has 1 point, read the chapter again and repeat the hand calculations.

::: {.tablewrap widths="19,19,19,19,19"}
| **Area** | **1 · Starting** | **2 · Understanding** | **3 · Fluent** | **4 · Expert** |
|:---|:---|:---|:---|:---|
| Hand-calculation accuracy | You often get units or formulas wrong and never check the answer. | The formula is right, but units or rounding go wrong. | Most answers are right, and you check them with code. | You see a slip from the order of magnitude of the result alone. |
| Model to hardware | You know the formulas but cannot say which resource limit applies. | You name the bottleneck, but without supporting numbers. | You link the bottleneck and the fix with numbers. | You state your assumptions and predict when the model breaks. |
| Coding labs (tests pass) | Fewer than half of the tests pass. | Most tests pass, but edge cases fail. | All tests pass, and you can explain the difference to the buggy version. | You add your own brute-force and property-based checks. |
| Debugging | You describe the symptom but not the cause. | You find the line that causes the bug. | You give the cause, the way to reproduce it, and the fix. | You predict where the same kind of bug can appear and add a check against it. |
| Communication | You list result numbers only. | You include some tables or figures. | You separate assumptions, measurement setup, and limits. | Another person can reproduce your result with one command. |
:::

::: callout
Reading your score

The five scores add up to a total. 5–9 points: review the chapter and repeat the hand calculations. 10–15 points: you are ready for a capstone. 16–20 points: you can stretch a project to a topic of your own.
:::

## Three capstone projects {#three-capstone-projects .unnumbered}

Pick one project.
Capstone 1 takes about 5 weeks, and Capstones 2 and 3 take about 3 to 4 weeks.

Every project follows one rule: **keep measured values apart from assumed values**.
Mark every unmeasured value as an assumption, and record the GPU, driver, CUDA version, and reproduction command for every measured number.
Without a GPU, finish the design, sizing, and CPU oracle, and mark the GPU part as “not done”.

### Capstone 1 · A B300 (SM103) GEMM kernel with CuTe (swizzled SMEM and a TMA pipeline) {#capstone-1-a-b300-sm103-gemm-kernel-with-cute-swizzled-smem-and-a-tma-pipeline .unnumbered}

**Goal.** Build a BF16 GEMM kernel from CuTe and CUTLASS parts on a B300 (sm_103a, with TMA, mbarrier, and tcgen05 with TMEM).
The kernel must reach at least 80% of the cuBLAS throughput on the same GPU. The project joins three earlier ideas in one kernel: the **tile and SMEM sizing of ex04**, the **layout and swizzle of ex05 and ex06**, and the **mbarrier pipeline of ex07**.

**Chapters to use:** CH07 (tile and register design) · CH02 (TiledMMA and TiledCopy layouts) · CH06 (choice of swizzle) · CH08 (TMA and the mbarrier pipeline) · CH09 (tcgen05 and TMEM on the B300) · CH05 (checks with ncu)

#### Milestones {#milestones .unnumbered}

1.  M1 (1 week) Design document: BM, BN, BK, the number of stages, the SMEM footprint (by hand, as in ex04), the register budget, the expected arithmetic intensity, and the position on the roofline.

2.  M2 (1 week) CPU oracle: use the ex05 and ex06 modules to choose the SMEM layout and swizzle of the A and B tiles.
    Write a script that proves every ldmatrix phase is 1-way.

3.  M3 (2 weeks) Working kernel: a TMA load (with a TensorMap), then the mbarrier full/empty pipeline, then tcgen05 with TMEM on a B300, then the epilogue (`fence.proxy.async`, then a TMA store).
    Compare with PyTorch `A @ B` on small sizes.

4.  M4 (1 week) Tune and profile: sweep the number of stages, try warp specialization, and optionally cluster multicast.
    Record bank conflicts, TMA waits, and tensor pipe use with ncu.

#### What to hand in {#what-to-hand-in .unnumbered}

- The CuTe Python kernel source (`.py` using `@cute.jit` / `@cute.kernel`) and one command to run and verify it

- design.md: the hand-calculation table (SMEM, intensity, wave quantization, which is the partly filled last wave when the block count is not a multiple of the SM count) and the reason for each choice

- An accuracy report: the maximum absolute and relative error over a sweep of M, N, K and data types

- A performance table: TFLOP/s against size, the percentage of cuBLAS, and the key ncu metrics as a screenshot or a CSV

- A retrospective: the three main bottlenecks you found and the ncu evidence for each

#### Pass criteria {#pass-criteria .unnumbered}

- At least 80% of the cuBLAS throughput (TFLOP/s) on the same GPU, for a BF16 GEMM with M = N = K = 8,192.
  For reference, chapter 7 measured cuBLAS at 1,524.1 TFLOP/s for M = N = K = 4,096 on a B300.
  If you miss the target, explain the largest gap with ncu evidence.

- Shared memory bank conflicts near zero after the swizzle.
  Check the sum of *L1 Wavefronts Shared Excessive* on the ncu Source page (see ch06).
  The raw metric names (for example `l1tex__data_bank_conflicts_*`) change between ncu versions, so list them first with `ncu --query-metrics`.

- **Numerical accuracy:** with BF16 inputs and FP32 accumulation, \|C − C_ref\| ≤ atol + rtol × \|C_ref\| must hold (rtol = 1e-2, atol = 1e-3, the same rule as `np.allclose`).
  When the output is near zero, the relative error divides by a tiny number, so keep the absolute tolerance atol as well.

- **Defect and reproducibility check:** a single NaN or Inf in the result is an immediate failure.
  Fix the seed of the random inputs and record it.
  Pass 8 matrix sizes, including sizes that are not a multiple of the tile size.

### Capstone 2 · A FlashAttention-style fused attention kernel and a profiling report {#capstone-2-a-flashattention-style-fused-attention-kernel-and-a-profiling-report .unnumbered}

**Goal.** Write a fused attention forward kernel (backward is optional) in Triton or CuTe DSL. Then write a profiling report that compares the speed you predicted with the speed you measured.
Use the **online softmax formula of ex09** and the **HBM traffic model of ex10** for the prediction.

**Chapters to use:** CH11 (online softmax, tiling, causal masks) · CH10 (Triton fusion) · CH05 (ncu, nsys, determinism) · CH08 (TMA and pipelines, advanced) · CH01 (roofline)

#### Milestones {#milestones-1 .unnumbered}

1.  M1 (3 days) NumPy reference: extend the `streaming_attention` function of ex09 into a reference that supports GQA (grouped-query attention), causal masks, and masks for variable lengths.
    Add tests.

2.  M2 (1 week) Triton forward kernel: tune BLOCK_M and BLOCK_N, skip tiles under the causal mask (ex09 problem 5), and store the logsumexp.

3.  M3 (1 week) Performance model: compute the theoretical lower bound of the time from the HBM bytes (Q, K, V, O, L) and the FLOP. Make a table of the gap to the measured time.

4.  M4 (1 week) Profiling report: check tensor pipe use, stall reasons, and register spills with ncu.
    Repeat the optimization at least twice and compare the numbers before and after.

5.  M5 (optional) Backward kernel: rebuild P from the logsumexp (ex09 problem 7) and check dQ, dK, and dV.

#### What to hand in {#what-to-hand-in-1 .unnumbered}

- The attention kernel source and unit tests (maximum absolute error against the naive version)

- profile_report.md: the roofline position, the stall analysis (in the table form of the ex11 triage), and the before-and-after table

- A determinism check: run the same input 100 times and test whether every bit is equal.
  If not, give the cause and a remedy.

- The command to reproduce: the environment (GPU, Triton, PyTorch versions) and a one-line run script

#### Pass criteria {#pass-criteria-1 .unnumbered}

- At least 60% of the throughput (TFLOP/s) of PyTorch SDPA (scaled dot-product attention, flash backend) for sequence lengths of 4,096–16,384 tokens, head dimension d = 128, and BF16.
  If you miss it, include a cause analysis.

- A maximum absolute error against the naive version of at most 1e-2 (BF16) and 1e-5 (against an FP32 reference).
  With a causal mask, the number of compute tiles must be about t(t+1)/2.

- Memory: measure that the extra activation memory grows as O(n) with the sequence length, so the P matrix is never stored.

### Capstone 3 · A multi-GPU training and serving study (overlap of traffic and compute) {#capstone-3-a-multi-gpu-training-and-serving-study-overlap-of-traffic-and-compute .unnumbered}

**Goal.** Write a parallelism design that fits a 70B-class model on any GPU cluster.
Build the design with the **sizing model of ex12**.
Then measure and analyze the overlap of communication and compute in a setup you can reach (2 to 8 GPUs, or a simulation).
Without hardware, do a model-based study with a small CPU experiment on gloo, and say so in the report.

**Chapters to use:** CH14 (TP, PP, FSDP, CP, EP, and overlap) · CH01 (bandwidth and roofline) · CH05 (nsys timelines, determinism) · CH10 (fusion and CUDA graphs)

#### Milestones {#milestones-2 .unnumbered}

1.  M1 (3 days) A table of memory and traffic: the memory per GPU for each ZeRO stage, the TP all-reduce bytes per layer, the PP bubble, and the EP all-to-all bytes.
    Put the assumptions (bandwidth and efficiency) at the top of the table.

2.  M2 (1 week) A configuration explorer: extend the `feasible_configs` function of ex12.
    It must filter the (tp, pp, dp, cp, ep) candidates by the memory limit and rank them with a step-time model.

3.  M3 (1 week) An overlap experiment: change the gradient bucket size of PyTorch DDP or FSDP and measure how much communication hides behind the backward pass (nsys timeline or CUDA events).
    Without a GPU, use gloo and a simulation.

4.  M4 (1 week) An inference study: show with the roofline that decode is memory-bound.
    Then describe the throughput and latency trade-off between TP serving and replicated serving.

#### What to hand in {#what-to-hand-in-2 .unnumbered}

- system_study.md: a table of configuration candidates, and the numbers behind the chosen and the rejected options

- The estimator code and unit tests (at least 3 hand calculations as assertions)

- The overlap measurement log or timeline capture, and an analysis of the exposed communication time

- A section on limits: where the model can be wrong (topology, NCCL algorithm, latency $\alpha$)

#### Pass criteria {#pass-criteria-2 .unnumbered}

- Split the difference between the model and the measured step time into its parts and explain each part.
  Aim for an error within 30%, and give the cause when you miss it.

- Check whether overlap cuts the exposed communication time by at least 30% compared with the serial run, and state the measuring environment.
  If it does not, analyze why.

- Give a source for every external specification number (NVLink and IB bandwidth and so on).
  Write each effective rate as nominal bandwidth × efficiency.

- Hand in one reproduction command that includes the environment variables.

::: callout
Which one to pick

Pick capstone 1 if kernel-level speed attracts you.
Pick capstone 2 for algorithms and profiling.
Pick capstone 3 for system design and cost estimates.
Capstones 1 and 2 both use the pipeline ideas of chapter 8, so doing both gives a large gain.
:::
