# ex10 · Chapter 10 · What fusion saves in memory traffic

Trace the residual sum from its first write through its last use. Mark every time it crosses the boundary between the kernel and global memory.

> [Chapter 10 · Counting the traffic from a single cast in RMSNorm](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p01)

[Chapter 10](../../chapters/ch10.md) · [Lab](../../labs/ch10/) · [Core solutions](../solutions/ex10_fusion_traffic.py) · [Practice solutions](../solutions/practice_ch10.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex10`.

This exercise covers fusion, which combines several operations into one kernel so intermediate results skip round trips to HBM (high-bandwidth memory, the GPU’s main memory).

Default assumptions: BF16 data (2 B per element) on the reference B300 (SM103). Its vendor HBM bandwidth is 8 TB/s per GPU (SI decimal: 1 TB/s = 10^12 B/s, 1 GB/s = 10^9 B/s).

For the sustained-rate model, assume 80% of nominal bandwidth, or 6.4 TB/s per GPU.

---

## Problem 1 (easy): Bytes moved by RMSNorm with a residual

Run `h = x + r; ms = mean(h²); n = h·rsqrt(ms+eps); y = n·w` as four separate operations, keeping `y` and `h` (for the next residual connection) as outputs. When `M = D = 8192`, find (a) the elements and bytes (B) that the unfused version reads and writes in HBM, (b) the same for the fused version, and (c) the ratio of the two byte totals (as a multiplier, such as 2.0×).

- Hint: For each operation, count both the input reads and the output writes. The fused version reads the external inputs (x, r, w) and writes only the final outputs (y, h). `ms` is a vector of M elements, and `w` is a vector of D elements.
- Implementation: `chain_elems("rmsnorm", m, d)` and `chain_bytes(chain, m, d, bpe=2)`.
- Self-check format: `(unfused_bytes, fused_bytes)`, which is about 1.00 GiB (1.074 × 10^9 B) and 0.50 GiB (0.537 × 10^9 B).

## Problem 2 (easy): Expected time and speedup

Use the byte totals from Problem 1 to estimate the memory-bound times (µs) and the speedup at 6.4 TB/s and 8 TB/s. Set `eff=1.0` for both rates. Check that `bw_tbps=8.0, eff=0.8` gives the same result as `bw_tbps=6.4, eff=1.0`.

- Hint: `time = bytes / (eff · BW)`. When the bandwidth and efficiency are the same, the speedup equals the ratio of the bytes.
- Implementation: `predicted_time_us(nbytes, bw_tbps, eff=0.8)` and `predicted_speedup(chain, m, d)`.
- Self-check at 6.4 TB/s — unfused ≈ 167.8 µs and speedup ≈ 2.0×.

## Problem 3 (medium): Three other chains

Write the element counts of the unfused and fused versions as formulas, and find the speedup (×) for these three chains:

- RoPE (rotary position embedding). It uses the Hugging Face `rotate_half` style. The cos and sin tables are expanded to M × D.
- SwiGLU, a gated activation. It has three operations, because silu is written as a sigmoid and a multiply.
- AdaLN (adaptive LayerNorm). It applies a conditional scale and shift. The steps are LayerNorm statistics, then normalization, then `·(1+scale)+shift`.

- Hint: RoPE reads `x` twice. It writes and then reads the intermediate `xr`, `a`, and `b`. Each intermediate tensor costs one write and one read.
- Implementation: `chain_elems("rope"|"swiglu"|"adaln", m, d)`.
- Self-check format: Ratios of about 2.75, 2.67, and 2.5.

## Problem 4 (medium): When fusion does not help: a compute-bound GEMM

A BF16 (2 B per element) GEMM with `M = N = K = 8,192` does `2MNK` FLOP and moves `(MK + KN + MN) × 2 B` of data. The B300 dense BF16 peak is 2250 TFLOP/s per GPU (vendor value).

(a) Find the arithmetic intensity (FLOP/B) and the ridge point (FLOP/B). Decide whether the GEMM is compute-bound or memory-bound.

(b) After the GEMM, a separate bias-add kernel reads and writes `MN` elements. Use an assumed copy rate of 6.4 TB/s per GPU for the bias add. If you fuse this bias-add into the epilogue (the final stage of the GEMM), find the percent by which the total time drops.

(c) Repeat part (a) assuming 80% of both peaks, or 1,800 TFLOP/s and 6.4 TB/s per GPU. Explain what happens to the ridge point and the GEMM bottleneck.

- Hint: Fusion removes only the time of the separate pointwise kernel. The GEMM itself is compute-bound, so its time stays the same.
- Implementation: `roofline_bound(flops, nbytes, peak_flops, bw)`, `kernel_time(...)`, and `epilogue_fusion_gain(m, n, k)`.
- Self-check — arithmetic intensity ≈ 2,731 FLOP/B, ridge ≈ 281 FLOP/B, saving ≈ 7.9%.

## Problem 5 (hard): Launch-bound: a small tensor

This is a decode step with `M = 1` and `D = 4096` for RMSNorm with a residual connection. Assume a launch overhead of 5 µs per kernel (**an assumption**). Find the expected time (µs) and the speedup (×) for the unfused version (4 kernels) and the fused version (1 kernel), and explain why this speedup differs from the 2× in Problem 2.

- Hint: The bytes are so few that `bytes/BW` is only about 0.01 µs (0.0115 µs unfused and 0.0064 µs fused at 6.4 TB/s per GPU). The total time depends on `number of kernels × launch overhead`. This is also why CUDA Graph, which records a sequence of kernel launches and replays it in one call, has a big effect in the decode step.
- Implementation: `chain_time_us(nbytes, n_kernels, bw_tbps=8.0, launch_us=5.0, eff=0.8)`.
- Self-check format: (unfused µs, fused µs, ratio) ≈ (20.01, 5.01, 4.0).

## Problem 6 (hard): Find the bug: when a row does not fit in registers

Find a counterexample to the claim that a fused version always moves 4MD + D elements (including the weights). One CTA holds one row in registers in FP32 (4 B per element), and the register budget is 64 KiB/CTA (65,536 B/CTA).

(a) Find the largest row length D (in elements) that fits this budget. (b) When D = 32768 (M = 8192), the second pass must read `h` again. Find how the element count and the speedup of the fused version change.

- Hint: The normalization cannot start until the sum reduction finishes. So if the row does not fit, you must read it one more time.
- Implementation: `row_fits_in_regs(d)` and `rmsnorm_fused_elems(m, d, row_fits)`.
- Self-check format: (the largest D = 16384), the element count `5MD + D`, and a speedup of about 1.6.

## Problem 7 (hard): Coding: count the traffic with a counter

Use only the HBM traffic counters that the solution module defines (`Hbm.load` and `Hbm.store`). Build an eager implementation, which runs one operation at a time, and a fused implementation, which combines them all. Check that (a) the numeric results match, and (b) the recorded bytes match the formulas in Problem 1 exactly. Use 4 B per element for float32.

- Hint: The fused implementation reads three inputs and stores two outputs. The intermediate values are local variables.
- Implementation: `rmsnorm_residual_eager(x, r, w)` and `rmsnorm_residual_fused(x, r, w)`, which both return `(y, h, bytes)`.
- Self-check format: Check that the two byte values equal `4·(8MD+2M+D)` and `4·(4MD+D)`.

---

## Practice problems

> Work through each problem before opening its [Chapter 10 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:practice).
> Calculation functions: `exercises/solutions/practice_ch10.py`. Tests: `python3 -m pytest -q exercises/test_practice_ch10.py` from the book root.
> These exercises assume 6.4 TB/s of effective bandwidth and 5 µs of launch overhead per kernel. The calculation functions run on the CPU.

### Practice 1 (★★): The HBM cost of an FP32 cast in RMSNorm

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p01)

Suppose an eager RMSNorm takes 130 µs for `M = D = 4096`. It first adds two BF16 inputs `x` and `r` to get `h`. It casts `h` to FP32, squares it, reduces the squares to a row mean, and computes the reciprocal square root after adding epsilon. It multiplies `h` in FP32 by that scale, applies the FP32 weight vector, then casts the result `y` back to BF16. Both `h` and `y` are outputs.

A teammate predicts 65 µs for the fused version because the BF16 chain in Problem 1 moves half as many bytes after fusion. Check this prediction with `upcast_rmsnorm_report(4096, 4096)`.

(a) Count the HBM bytes that each eager kernel reads and writes, with one kernel per operation. Skip the small vectors of M or D elements.
(b) Count the bytes of one fused kernel that does the same work. Count only its inputs and outputs, because the FP32 values stay in registers. Then find its predicted time at an achieved efficiency of 0.8.
(c) Build an unfused chain in all BF16, as in section 1.1, and compare its bytes with the reference. By what factor does the cast to FP32 raise the traffic?
(d) What efficiency would explain the assumed 130 µs time? Explain why halving that time gives a poor prediction.

### Practice 2 (★★): Fusing RoPE: expand cos and sin, or keep a table?

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p02)

Apply RoPE (rotary position embedding, which rotates pairs of values by a position-based angle) to the `q` tensor of a Llama-style model. The batch is 8, the sequence length is 2048, there are 32 heads, and the head dimension is 128. All values are BF16 (2 B per element). So M = 8 × 2048 = 16,384 tokens, and D = 32 × 128 = 4,096.

The eager code `q * cos + rotate_half(q) * sin` moves 11MD elements, as in section 1.3. This count assumes that cos and sin are expanded to M × D. Compare two fused designs.

Design A has the host expand cos and sin to M × D. Its kernel reads q, cos, and sin, and writes the output, which is 4MD elements. Design B keeps one table for cos and one for sin, each of size seq × head_dim. The kernel finds the table row with `pos = row % seq`, and it finds the column inside the head with `col % head_dim`.

(a) Find the element count and the byte count of the three versions.
(b) Find the predicted time at an achieved efficiency of 0.8, and the byte ratio, which is the speedup.
(c) For design B, write the indices that one token row needs: the table position, the partner column for `rotate_half`, and the sign.
(d) Can you trust the 5.48× value for design B as it is?

### Practice 3 (★★★): When does launch overhead stop dominating as the decode batch grows?

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p03)

You serve an 80-layer model. Each layer has two chains of residual connection plus RMSNorm, one before attention and one before the FFN (feed-forward network). The hidden size is D = 8192, and the data is BF16 (2 B per element).

Decode runs every layer once per token. Assume a launch overhead of 5 µs per kernel, an achieved efficiency of 0.8, and a B300 vendor bandwidth of 8 TB/s per GPU.

The unfused chain has 4 kernels, and the fused chain has 1 kernel. The time of one chain is the kernel count times the launch overhead, plus the bytes divided by 0.8 × 8 TB/s per GPU.

(a) Take M = 1, the batch-1 decode. Find the unfused and fused time of one chain, and the speedup.
(b) For the whole model (160 chains), find the time difference per token.
(c) Grow the batch (M) and make a table for M = 16, 64, 256, and 1024. Then find the M where the byte time of the fused kernel equals the launch overhead.
(d) Suppose the server uses a CUDA Graph, which cuts the launch overhead to 1 µs per kernel. That value is an assumption. How does (b) change?

### Practice 4 (★★★): Two bugs in a single-pass RMSNorm

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p04)

A tuner tries row widths of 1,024, 2,048 and 4,096 columns and keeps the fastest without checking the output. The only unit test uses `D = BLOCK = 1024`. Use the NumPy model in [practice_ch10.py](../solutions/practice_ch10.py) to explore two ways this test can miss a bug.

```python
import numpy as np
from exercises.solutions.practice_ch10 import rmsnorm_row_sim

h = np.arange(1.0, 9.0)
w = np.ones_like(h)
for block, denominator in [(4, 4), (4, 8), (8, 8)]:
    y, rstd = rmsnorm_row_sim(h, w, block, denom=denominator)
    print(block, denominator, rstd, y)
```

(a) A block reads at most `BLOCK` columns, zero-pads any unused lanes and writes only the columns it read. For `D = 8192`, what fraction of the row does each candidate write? The simulator marks unwritten outputs with NaN.

(b) For the eight-element row above, compare the three reciprocal standard deviations by hand. Why does correcting only the denominator leave a bug?

(c) For `D = 5000`, increasing `BLOCK` to 8192 covers the row. By what factor does dividing the sum of squares by `BLOCK` instead of `D` change the output when `eps = 0`?

(d) Write a check that rejects incomplete or numerically incorrect candidates before ranking them. Run `python3 -m pytest -q exercises/test_practice_ch10.py -k p4` from the repository root.

### Practice 5 (★★★): Designing shape buckets inside recompile_limit = 8

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p05)

Suppose `torch.compile` specializes a model for each request length from 1 to 2,048. Assume a limit of eight specializations per function.

You want fewer distinct shapes. So you round each length up to a shape bucket, which is an upper-bound length, and pad the input before the call. Assume that the byte count of a pointwise chain grows with the padded length. Define waste as (total padded length − total real length) ÷ total real length.

Guards, which are runtime checks on dtype and batch, also use slots from the limit of 8. So use at most 6 buckets. Assume that each shape compiles separately, with `dynamic=False`.

(a) Lengths are spread evenly from 1 to 2048. Find the bucket count and the waste of five candidates: powers of 2 from 16, powers of 2 from 64, and linear steps of 128, 256, and 512. Pick the candidates that follow the rule.
(b) Requests now lean toward short lengths. The length is ⌊2048 ÷ k⌋ for k = 1 to 2048, with a total of 15,937 tokens. What is the waste of the same candidates?
(c) If you know the distribution, write code that picks 6 buckets with the minimum waste. Then give the result.

### Practice 6 (★★★★): Training quietly gets worse: catch two backward bugs with gradcheck

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p06)

The forward output of a fused Add + RMSNorm passes its checks. Investigate two mistakes in `fused_add_rmsnorm_bwd` using `gradcheck_case()` in [practice_ch10.py](../solutions/practice_ch10.py). Bug A omits division by the row length (`fix_d=False`). Bug B drops the gradient from the second output `h` (`with_gh=False`).

(a) Explain how to use gradcheck with float64 NumPy and a central difference. Here gradcheck is a test that compares backward with a numerical derivative. The central difference is one way to compute that derivative, from points on both sides of the input.

Then take the fixed input M = 2, D = 4, with x = [[1, −2, 3, −4], [0.5, 1.5, −1, 2]], r = [[0.5, 0.5, −1, 1], [1, −1, 0.5, 0.5]], w = [1, 2, 0.5, 1.5], gy = [[1, 0, −1, 2], [0.5, 0.5, 0.5, −1]], and gh = [[0.1, 0.2, 0.3, 0.4], [−0.1, 0, 0.1, 0.2]]. Find the error of the correct backward.
(b) Find how much error each of bugs A and B makes. Say which bug slows training "quietly".
(c) Compute the first element `dx[0][0]` of the correct formula by hand. Match it with the code.
(d) A Python autograd function takes `x, r, w, eps` in its forward call. How many gradients must its backward call return, and what should the gradient for a non-tensor `eps` be?

### Practice 7 (★★★★): Coding: a two-pass kernel for when a row does not fit at D = 32768

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p07)

You need RMSNorm with a residual connection for M = 8192 and D = 32768 in BF16. If one CTA keeps the whole row in registers in FP32, the row takes 128 KiB per CTA, which exceeds the 64 KiB/CTA budget from section 1.4(b). Write a two-pass CuTe Python kernel where each CTA streams across the `D` columns of its row in $O(1)$ registers per thread.

(a) Find the HBM element count and the time of two strategies. In `store_h`, pass 1 writes h to HBM, and pass 2 reads h back. In `recompute`, pass 2 rereads x and r and recomputes h, while pass 1 still writes h.
(b) Which strategy is better, and what is its ratio against the unfused version?
(c) Write the complete CuTe Python (`@cute.kernel` / `@cute.jit`) two-pass `store_h` kernel for B300.
(d) Simulate the chunked two-pass structure (`BLOCK = 4096`) with NumPy, and check the values and the byte count.
