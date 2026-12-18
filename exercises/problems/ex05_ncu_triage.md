# ex05 · Chapter 5 · Profiling kernels and checking repeatability

Start with the two throughput percentages in each report. For a case where both are low, decide what you would measure next.

> [Chapter 5 · What 83% DRAM throughput can hide](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p03)

[Chapter 5](../../chapters/ch05.md) · [Lab](../../labs/ch05/) · [Core solutions](../solutions/ex05_ncu_triage.py) · [Practice solutions](../solutions/practice_ch05.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part1.py -k ex05`.

The examples use synthetic SM and DRAM throughput, duration and warp stall data. Treat the thresholds (40%, 60%, 4.5 sectors, and 10 µs) as starting heuristics.

---

## Problem 1 (easy): Classify each case in one line

Triage is a first-pass diagnosis. It uses a few key metrics to show the main direction of a kernel's bottleneck. For each pair (SM throughput as % of peak, DRAM throughput as % of peak), decide whether the kernel is memory-bound, compute-bound, latency-bound, or balanced.

(a) (12, 87) (b) (85, 30) (c) (18, 22) (d) (75, 80) (e) (50, 50)

- Hint: When both values are low, no resource is saturated. In this rule, that points to latency as the candidate. This rule uses only the DRAM and SM values.
- Implementation: `classify_bound(sm_pct, dram_pct)`.
- Self-check format: Five strings.

## Problem 2 (medium): What limits occupancy?

Occupancy is the share of warp slots on an SM that hold resident warps. A warp slot is the place on an SM for one resident warp. A warp is a group of 32 threads.

A CTA (cooperative thread array) is a group of threads that runs on one SM and shares shared memory. Each B300 (SM103) SM holds up to 65,536 registers/SM, 228 KiB/SM of shared memory (SMEM), 2,048 threads/SM (64 warp slots/SM), and 32 CTAs/SM. Each CTA reserves 1 KiB of SMEM for the driver, so a CTA can use up to 227 KiB/CTA.

A kernel uses 256 threads/CTA, 128 registers/thread, and 48 KiB/CTA of SMEM. Find (a) the number of CTAs each resource allows (CTAs/SM), (b) the limiting resource, and (c) the theoretical occupancy (%).

- Hint: For each resource, compute `total // usage per CTA`, and take the smallest value. This is a simple model that ignores register allocation granularity.
- Implementation: `occupancy_limiter(threads, regs_per_thread, smem_per_block) -> (blocks, limiter, occupancy)`. If several resources tie, join their names with `+`.
- Self-check format: `(resident CTAs (CTAs/SM), limiting resource, theoretical occupancy as a ratio)`, for example `(2, "registers", 0.25)`.

## Problem 3 (medium): From the reason for a warp stall to a fix

A warp stall is the reason a warp waits and cannot issue its next instruction. Here the stall shares (%) are `{"long_scoreboard": 55, "barrier": 20, "short_scoreboard": 10, "not_selected": 12, "wait": 3}`. The `long_scoreboard` stall means waiting for a long memory response. The `math_pipe_throttle` stall means the compute pipe is full.

Which stall is the largest **bottleneck** stall, and what fix do you make? Answer the same question for `{"math_pipe_throttle": 62, "not_selected": 25, "wait": 13}`. Also explain why `not_selected` must be removed from the list of bottleneck candidates.

- Hint: `not_selected` means that another warp was ready to issue. That is a healthy sign.
- Implementation: `top_stall_fix(stalls) -> (reason, fix_key)`.
- Self-check format: Two (reason, fix) pairs.

## Problem 4 (medium): Coalescing and bank conflict numbers

(a) When a warp reads `a[tid * stride]` (4 B elements) from global memory, find the `sectors/request` for stride = 1, 2, 4, and 32. The ideal value is 4.

(b) When a warp reads `s[tid * stride]` from shared memory, find the bank conflict degree (number of ways) for stride = 1, 2, 3, 4, and 32. The conflict degree is the largest number of distinct addresses that map to the same bank.

- Hint: (a) Count the different addresses in units of 32 B sectors. (b) Use `gcd(stride, 32)`.
- Implementation: `sectors_per_request(stride_elems, elem_bytes=4)` and `bank_conflict_ways(stride_words)`.
- Self-check format: (a) four integers `[4, 8, 16, 32]` (sectors/request). (b) five integers `[1, 2, 1, 4, 32]` (number of ways).

## Problem 5 (hard): A combined triage of five cases

Implement `triage(table)`, or read and verify it, to decide the class and the fix key of each of the five kernels below.

| Kernel | SM (% of peak) | DRAM (% of peak) | Duration (µs) | Sectors/request | Top stall |
|---|---|---|---|---|---|
| A elementwise copy | 8 | 91 | 420 | 4.0 | long_scoreboard |
| B latency-bound candidate | 35 | 30 | 900 | 4.0 | long_scoreboard |
| C very small kernel | 12 | 18 | 3.2 | 4.0 | wait |
| D uncoalesced access | 20 | 78 | 600 | 16 | long_scoreboard |
| E compute-bound candidate | 88 | 25 | 1500 | 4.0 | math_pipe_throttle |

- Hint: Check the kernels in this order. First, check for launch-bound kernels, where the CPU overhead to request a kernel launch is larger than the kernel run time. Then do the first-pass classification. If the kernel is memory-bound, check whether `sectors/request > 4.5`. If not, choose the fix that matches the top stall.
- Implementation: `triage(t) -> (class, fix_key)`. The input is `sm_pct, dram_pct, duration_us, sectors_per_request, stalls`.
- Self-check format: `(class, fix)` for each row of the table.

## Problem 6 (hard): Find the bug: a determinism audit

Find all the sources of nondeterminism risk in this training script fragment.

```python
from exercises.solutions.ex05_ncu_triage import determinism_audit

source = """
torch.backends.cudnn.benchmark = True
y = x @ w
out.index_add_(0, idx, vals)
"""
print(determinism_audit(source))
```

Also explain why `cute.arch.atomic_add(gOut.iterator, gX[i])` on FP32 values in a GPU kernel can give different bits across runs. Show this by adding the same FP32 array in random orders, and count how many different results you get.

- Hint: Floating-point addition is not associative. A pairwise tree sum with a fixed order always gives the same bits. Mitigations: `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `manual_seed`, and `cudnn.benchmark=False`.
- Implementation: `determinism_audit(source) -> [id, ...]`, `float_sum_distinct_results(n, trials, seed)`, and `fixed_tree_sum(x)`.
- Self-check format: The list of risk IDs, the number of distinct results (more than 1), and whether the tree sum is the same across two calls.

---

## Practice problems

> Work through each problem before opening its [Chapter 5 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:practice).
> Calculation functions: `exercises/solutions/practice_ch05.py`. Tests: `python3 -m pytest -q exercises/test_practice_ch05.py` from the book root.
> Use model launch costs of 5 µs/kernel, 1.5 µs/kernel, and 10 µs/graph. Assume a B300 (SM103) GPU with 148 SMs, 65,536 registers/SM, 228 KiB of SMEM/SM and 2,048 threads/SM.

### Practice 1 (★★): "Down to 0.07 ms" PR: check the measurement first

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p01)

Suppose `time.perf_counter()` reports 0.07 ms for a fused RMSNorm call without waiting for the GPU to finish. Compare that number with three synthetic samples of 20 CUDA event timings in milliseconds. Run the baseline A twice, with candidate B in between.

```python
from exercises.solutions.practice_ch05 import A1, B, A2, ab_verdict, bench_stats

for times in (A1, B, A2):
    print(bench_stats(times))
print(ab_verdict(A1, B, A2))
```

(a) What does the 0.07 ms measure, and how many times smaller is it than the real time?
(b) For each row, find the median, the p90, and the spread. The spread is (p90 − median) ÷ median, in percent. Use the rule from section 1: sort the 20 values, then take index n // 2 for the median and index int(n × 0.9) for the p90.
(c) Did B improve on A? Compare the effect with the noise floor (how much timings move when nothing changes), then give a verdict.
(d) How large would an improvement need to be to stand out in these samples?
(e) Name three actions for the review comment.

### Practice 2 (★★): 300 kernels of 3.2 µs each: choose the fix for a launch-bound step

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p02)

One step runs 300 elementwise kernels in a row. Each kernel reads its input, runs one short operation, and writes its output. One of these kernels shows SM 12%, DRAM 18%, a duration of 3.2 µs, and 4.0 sectors per request. Its top stall reason is `wait`. The timeline shows gaps between the kernels.

Sectors per request counts the 32 B memory sectors that one warp request touches. Nsight Systems (`nsys`) is the timeline profiler that shows the gaps between kernels. A CUDA Graph is a recorded set of GPU launches that replays with one call.

Assume a 5 µs/kernel launch cost in eager mode, where the CPU starts each kernel. In a graph, each kernel costs 1.5 µs/kernel, and one graph launch costs 10 µs/graph. Fusing 10 kernels makes one kernel of 4.5 µs.

(a) What does the triage say, and which fix does it point to?
(b) How long does one step take in eager mode, and what share of that time is the GPU idle?
(c) What changes if you use a CUDA Graph?
(d) What changes if you fuse the 300 kernels into 30, in eager mode and with a graph?
(e) Which option will you choose? Why is tuning the kernel body not the answer?

### Practice 3 (★★★): Can a kernel at 83% of peak DRAM throughput run twice as fast?

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p03)

The [`get_x_aos_kernel` kernel](../../labs/ch05/cute.py) reads only column 0 of an `(N, 3)` row-major FP32 particle array `(x, y, z)`. Consecutive lanes start 12 B apart.

Assume a duration of 380 µs, SM throughput of 14% and DRAM throughput of 83%. Divide the stalls among `long_scoreboard` (61%), `lg_throttle` (18%), `wait` (12%) and `not_selected` (9%).

The team lead says that DRAM throughput at 83% is near the limit, so nothing needs to change.

(a) Triage the report in the order from section 4 of Chapter 5.
(b) Count the sectors per request for the load in the code by hand, and state the sector efficiency.
(c) Compare the bytes that one warp moves per run for two layouts. The first is the struct as written (Array of Structures, AoS), and the second is a Structure of Arrays (SoA, one array per field).
(d) If DRAM stays at its bandwidth limit, what is the new duration? Where is the team lead wrong?
(e) Rewrite the load in CuTe Python. Compare with `get_x_soa_kernel` in the same file.

### Practice 4 (★★★): "Raise occupancy from 25% to 100%": do we need to?

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p04)

A CTA is a thread group on one SM. A warp is 32 threads that run together. Occupancy is the ratio of resident warps to the most an SM can hold.

A streaming CuTe Python kernel reads one 16 B vector per thread using `CopyUniversalOp`. It uses 256 threads per CTA, 128 registers per thread and 48 KiB of SMEM per CTA. A colleague proposes reducing register use to 32 registers per thread to reach 100% occupancy.

The hardware is an NVIDIA B300 (SM103) GPU with 148 SMs/GPU. Each SM holds up to 65,536 registers/SM, 2,048 threads/SM, 64 warps/SM, 32 CTAs/SM, and 228 KiB/SM of SMEM (233,472 B/SM). Each CTA reserves 1 KiB/CTA of SMEM, and this model ignores register allocation granularity.

Assume a sustained HBM rate of 6.4 TB/s (80% of the 8 TB/s peak), a 2.032 GHz SM clock and 600 cycles of memory latency.

The four candidates are:

- A: 256 threads per CTA, 128 registers per thread, 48 KiB SMEM per CTA.
- B: 256 threads per CTA, 64 registers per thread, 48 KiB SMEM per CTA.
- C: 128 threads per CTA, 64 registers per thread, 24 KiB SMEM per CTA.
- D: 256 threads per CTA, 32 registers per thread, 16 KiB SMEM per CTA.

(a) For each candidate, find the CTAs per SM, the limiter, and the theoretical occupancy. The limiter is the resource that allows the fewest CTAs.
(b) Find the threads per SM that keep enough in-flight bytes for full bandwidth. In-flight bytes are the bytes of requests that still wait for data. Do this for 16 B loads and for 4 B loads, using Little's law.
(c) Take a grid of 307,200 threads, which is 1,200 CTAs of 256 threads. Find the number of waves (one round of CTAs on the GPU) and the utilization for each candidate. Assume all CTAs take the same time. Candidate C has 2,400 CTAs of 128 threads for the same work.
(d) Which candidate do you choose?

### Practice 5 (★★★): A passing test hid a bug: the tolerance for a BF16 GEMM

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p05)

The unit test for `gemm_bias_bf16` uses BF16 input, BF16 output, K = 4096, and `rtol = 0.3`. The relative tolerance `rtol` is the allowed relative error. A pull request changes the accumulator from FP32 to BF16 to save registers. The test still passes, and a reviewer thinks the result is suspicious.

(a) Give the unit roundoff u for BF16 and for FP32. The unit roundoff u is the largest relative error of one rounding.
(b) For n = 4096 accumulations, find the worst-case, typical, and pairwise error bounds. Do this for a BF16 accumulator and for an FP32 accumulator.
(c) Explain why `rtol = 0.3` does not catch the bug.
(d) Set a tolerance from the error model with safety factor 2. Does the bug fail with the new tolerance?
(e) A ULP (unit in the last place) is the gap between neighboring floats. How many ULP apart are the FP32 values 1.0 and 1.0 + 4 × 2⁻²³? What is the relative L2 error for `actual = [1, 2, 3]` and `reference = [1, 2, 3.03]`?

### Practice 6 (★★★★): Same seed, different loss: trace the addition order

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:practice-p6)

Two training runs with the same inputs produce slightly different losses. Read `TRAIN_SCRIPT` as source text. Predict what the audit flags before checking your answer. Use a small FP32 model to isolate the effect of addition order.

```python
from exercises.solutions.practice_ch05 import (
    TRAIN_SCRIPT, arrival_order_sweep, audit_script, tree_sum_big_plus_ones,
)

print(TRAIN_SCRIPT, audit_script(TRAIN_SCRIPT))
print(arrival_order_sweep(), tree_sum_big_plus_ones())
```

(a) List five causes of nondeterminism in the script. Explain why each one is risky.
(b) Which procedure tells a bug from algorithmic nondeterminism?
(c) Model 17 FP32 values added in `cute.arch.atomic_add` arrival order. An atomic operation finishes one update without interruption. The values are one big value of 2²⁴ and sixteen 1.0 values. The index k counts the 1.0 values that arrive before the big value, from 0 to 16. For each k, find the sum. Count the distinct results, and give the exact sum.
(d) What does a fixed pairwise tree sum give for the same values?
(e) Rewrite the script to remove the risks.

### Practice 7 (★★★★): Catch an out-of-bounds access and a stale accumulator

[Worked solution in Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:p07)

A scale kernel assigns one input to each thread without checking its index. A second kernel accumulates row sums into a buffer it never clears. Model both failures using [the Python helpers](../solutions/practice_ch05.py).

(a) With 1,000 inputs and 256 threads per CTA, predict the grid size, how many threads fall outside the array, the first offending thread in the final block, its warp and the number of invalid lanes in that warp. Check with `tail_oob(1000, 256)`. Repeat for 1,024 and 1,025 inputs.

(b) A test exits successfully even when a checker finds three errors. Compare `ci_exit_code(0, 3)` and `ci_exit_code(0, 3, 1)`. Which result will fail a CI job?

(c) Construct three rows of four values from `range(12)`. Predict the result of `accumulate_no_zero(buf, rows)` for `buf = [0.0] * 3`, a second call on the same buffer and a fresh buffer filled with `float("nan")`.

(d) Write a bounds guard in CuTe Python and a Python test for repeated calls. Explain why checking addresses alone misses the accumulator bug.
