# ex10 · Chapter 10 · What fusion saves in memory traffic

Trace the residual sum from its first write through its last use. Mark every time it crosses the boundary between the kernel and global memory.

> [Chapter 10 · Counting the traffic from a single cast in RMSNorm](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p01)

[Chapter 10](../../chapters/ch10.md) · [Core solutions](../solutions/ex10_fusion_traffic.py) · [Practice solutions](../solutions/practice_ch10.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex10`.

This exercise covers fusion, which combines several operations into one kernel so intermediate results skip round trips to HBM (high-bandwidth memory, the GPU’s main memory).

Default assumptions: BF16 data (2 B per element) on the reference B300 (SM103). Its vendor HBM bandwidth is 8 TB/s per GPU (SI decimal: 1 TB/s = 10^12 B/s, 1 GB/s = 10^9 B/s).

The measured copy rate of this B300 is 6.2217 TB/s per GPU (6221.7 GB/s per GPU), which Problems 2 and 4 use for hand calculations. Problem 5 uses an achieved efficiency of 0.8, giving 6.4 TB/s per GPU (**achieved efficiency is an adjustable assumption**).

---

## Problem 1 (easy): Bytes moved by RMSNorm with a residual

Run `h = x + r; ms = mean(h²); n = h·rsqrt(ms+eps); y = n·w` as four separate operations, keeping `y` and `h` (for the next residual connection) as outputs. When `M = D = 8192`, find (a) the elements and bytes (B) that the unfused version reads and writes in HBM, (b) the same for the fused version, and (c) the ratio of the two byte totals (as a multiplier, such as 2.0×).

- Hint: For each operation, count both the input reads and the output writes. The fused version reads the external inputs (x, r, w) and writes only the final outputs (y, h). `ms` is a vector of M elements, and `w` is a vector of D elements.
- Implementation: `chain_elems("rmsnorm", m, d)` and `chain_bytes(chain, m, d, bpe=2)`.
- Self-check format: `(unfused_bytes, fused_bytes)`, which is about 1.00 GiB (1.074 × 10^9 B) and 0.50 GiB (0.537 × 10^9 B).

## Problem 2 (easy): Expected time and speedup

Use the two byte totals from Problem 1 to find the expected memory-bound time (µs) and the speedup (×) on the B300 at the measured copy rate of 6.2217 TB/s per GPU (achieved efficiency 1.0). Then find the same values at the vendor bandwidth of 8 TB/s per GPU with an achieved efficiency of 0.8.

- Hint: `time = bytes / (eff · BW)`. When the bandwidth and efficiency are the same, the speedup equals the ratio of the bytes.
- Implementation: `predicted_time_us(nbytes, bw_tbps, eff=0.8)` and `predicted_speedup(chain, m, d)`.
- Self-check format: On B300 at 6.2217 TB/s per GPU, unfused ≈ 172.6 µs and speedup ≈ 2.0×.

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

(b) After the GEMM, a separate bias-add kernel reads and writes `MN` elements. Use the measured copy rate of 6.2217 TB/s per GPU for the bias add. If you fuse this bias-add into the epilogue (the final stage of the GEMM), find the percent by which the total time drops.

(c) (measured roof) Repeat part (a) using the measured compute roof of chapter 1, 1,770.6 TFLOP/s per GPU, and the measured copy rate of 6,221.7 GB/s per GPU as the bandwidth. Using the same copy rate keeps the bandwidth basis consistent across parts (b) and (c). Find the new ridge point (in FLOP/B) and say whether the GEMM is still compute-bound.

- Hint: Fusion removes only the time of the separate pointwise kernel. The GEMM itself is compute-bound, so its time stays the same.
- Implementation: `roofline_bound(flops, nbytes, peak_flops, bw)`, `kernel_time(...)`, and `epilogue_fusion_gain(m, n, k)`.
- Self-check format: ("compute", arithmetic intensity ≈ 2731 FLOP/B, ridge ≈ 281 FLOP/B), and a saving of ≈ 8.1%. For part (c), the measured ridge is ≈ 284.6 FLOP/B, and the GEMM is still compute-bound.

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
> The constants are the chapter B300 values: HBM bandwidth 8 TB/s per GPU (vendor figure), an achieved efficiency of 0.8 (6.4 TB/s per GPU effective), and a launch overhead of 5 µs per kernel. Both the efficiency and the launch overhead are assumptions, so measure them on your own server before you rely on them.
> The logs and profile summaries are made-up teaching examples. No GPU is needed.

### Practice 1 (★★): A 130 µs "accurate" RMSNorm: the HBM cost of one `float()` line

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p01)

The training team wrote this reference function. It casts the values to FP32 with `.float()` for numerical safety. Its inputs `x`, `r`, `w` and its outputs `y`, `h` are BF16.

```python
def add_norm_ref(x, r, w, eps=1e-6):
    h = x + r                                          # bf16
    hf = h.float()                                     # fp32 copy
    n = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    y = (n * w.float()).to(x.dtype)                    # back to bf16
    return y, h
```

A profile from Nsight Systems (`nsys`, a timeline profiler) shows that this function takes 130 µs on a B300. Assume M = 4096 tokens and D = 4096, which are made-up numbers. The team lead says: "Section 1.1 says fusion gives 2×, so the fused version will take 65 µs."

(a) Count the HBM bytes that each eager kernel reads and writes, with one kernel per operation. Skip the small vectors of M or D elements.
(b) Count the bytes of one fused kernel that does the same work. Count only its inputs and outputs, because the FP32 values stay in registers. Then find its B300 time at an achieved efficiency of 0.8.
(c) Build an unfused chain in all BF16, as in section 1.1, and compare its bytes with the reference. By what factor does the cast to FP32 raise the traffic?
(d) Test whether the byte model explains the measured 130 µs. Then say why the team lead's 65 µs guess is wrong.

### Practice 2 (★★): Fusing RoPE: expand cos and sin, or keep a table?

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p02)

Apply RoPE (rotary position embedding, which rotates pairs of values by a position-based angle) to the `q` tensor of a Llama-style model. The batch is 8, the sequence length is 2048, there are 32 heads, and the head dimension is 128. All values are BF16 (2 B per element). So M = 8 × 2048 = 16,384 tokens, and D = 32 × 128 = 4,096.

The eager code `q * cos + rotate_half(q) * sin` moves 11MD elements, as in section 1.3. This count assumes that cos and sin are expanded to M × D. Compare two fused designs.

Design A has the host expand cos and sin to M × D. Its kernel reads q, cos, and sin, and writes the output, which is 4MD elements. Design B keeps one table for cos and one for sin, each of size seq × head_dim. The kernel finds the table row with `pos = row % seq`, and it finds the column inside the head with `col % head_dim`.

(a) Find the element count and the byte count of the three versions.
(b) Find the B300 time at an achieved efficiency of 0.8, and the byte ratio, which is the speedup.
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

### Practice 4 (★★★): Bug hunt: the kernel autotune called "fastest"

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p04)

A teammate added autotune to the single-pass RMSNorm kernel of section 2. Autotune is the Triton decorator that times candidate configs and keeps the fastest.

The unit test passes on a small test model with D = 1024. In production with D = 8192, the loss turns into NaN. As a quick fix, the launcher sets BLOCK = next_power_of_2(D), and the NaN is gone. But another model with D = 5000 now returns outputs that are "a bit too big".

```python
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b in (1024, 2048, 4096) for w in (4, 8)],
    key=["D"],
)
@triton.jit
def rmsnorm_kernel(X, W, Y, D, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    x = tl.load(X + row * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / BLOCK + eps)     # one suspicious line
    tl.store(Y + row * D + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=m)
```

(a) Find the two bugs. At D = 8192, what share of a row does each config handle?
(b) Take a small input that you can solve by hand, with D = 8, h = 1 to 8, w = 1, eps = 0, and BLOCK = 4. Compare the rstd of the buggy kernel with the correct rstd.
(c) After the quick fix, use D = 5000 and BLOCK = 8192. Find the scale error caused by `/ BLOCK`.
(d) Why did the D = 1024 test pass, and why does autotune pick a wrong config? Then write the fixed code and a regression test.

### Practice 5 (★★★): Designing shape buckets inside recompile_limit = 8

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p05)

You serve a model compiled with `torch.compile`. Request sequence lengths run from 1 to 2048. The log repeats lines like these. The format differs by version, so treat them as an example.

```
Recompiling function forward in model.py:41
    triggered by the following guard failure(s):
    - tensor 'x' size mismatch at index 1. expected 1537, actual 1538
...
torch._dynamo hit config.recompile_limit (8), after which this function runs in eager mode
```

You want fewer distinct shapes. So you round each length up to a shape bucket, which is an upper-bound length, and pad the input before the call. Assume that the byte count of a pointwise chain grows with the padded length. Define waste as (total padded length − total real length) ÷ total real length.

Guards, which are runtime checks on dtype and batch, also use slots from the limit of 8. So use at most 6 buckets. Assume that each shape compiles separately, with `dynamic=False`.

(a) Lengths are spread evenly from 1 to 2048. Find the bucket count and the waste of five candidates: powers of 2 from 16, powers of 2 from 64, and linear steps of 128, 256, and 512. Pick the candidates that follow the rule.
(b) Requests now lean toward short lengths. The length is ⌊2048 ÷ k⌋ for k = 1 to 2048, with a total of 15,937 tokens. What is the waste of the same candidates?
(c) If you know the distribution, write code that picks 6 buckets with the minimum waste. Then give the result.

### Practice 6 (★★★★): Training quietly gets worse: catch two backward bugs with gradcheck

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p06)

A teammate took over the `FusedAddRMSNorm` of section 4 and sent a pull request. The forward test passes, but the training curve falls more slowly than the reference. The backward code was changed to this:

```python
def backward(ctx, gy, gh):
    h, rstd, w = ctx.saved_tensors
    gw_ = gy.float() * w.float()
    dot = (gw_ * h.float()).sum(-1, keepdim=True)
    dh = rstd[:, None] * gw_ - rstd[:, None] ** 3 * h.float() * dot        # A
    dw = (gy.float() * h.float() * rstd[:, None]).sum(0)                    # B: gh is not added
    return dh.to(h.dtype), dh.to(h.dtype), dw.to(w.dtype), None
```

(a) Explain how to use gradcheck with float64 NumPy and a central difference. Here gradcheck is a test that compares backward with a numerical derivative. The central difference is one way to compute that derivative, from points on both sides of the input.

Then take the fixed input M = 2, D = 4, with x = [[1, −2, 3, −4], [0.5, 1.5, −1, 2]], r = [[0.5, 0.5, −1, 1], [1, −1, 0.5, 0.5]], w = [1, 2, 0.5, 1.5], gy = [[1, 0, −1, 2], [0.5, 0.5, 0.5, −1]], and gh = [[0.1, 0.2, 0.3, 0.4], [−0.1, 0, 0.1, 0.2]]. Find the error of the correct backward.
(b) Find how much error each of bugs A and B makes. Say which bug slows training "quietly".
(c) Compute the first element `dx[0][0]` of the correct formula by hand. Match it with the code.
(d) How does the wrong return count show up?

### Practice 7 (★★★★): Coding: a two-pass kernel for when a row does not fit at D = 32768

[Worked solution in Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:p07)

You need RMSNorm with a residual connection for M = 8192 and D = 32768 in BF16. If one CTA keeps the whole row in registers in FP32, the row takes 128 KiB per CTA, which exceeds the 64 KiB/CTA budget from section 1.4(b). Write a two-pass CuTe Python kernel where each CTA streams across the `D` columns of its row in $O(1)$ registers per thread.

(a) Find the HBM element count and the time of two strategies. In `store_h`, pass 1 writes h to HBM, and pass 2 reads h back. In `recompute`, pass 2 rereads x and r and recomputes h, while pass 1 still writes h.
(b) Which strategy is better, and what is its ratio against the unfused version?
(c) Write the complete CuTe Python (`@cute.kernel` / `@cute.jit`) two-pass `store_h` kernel for B300.
(d) Simulate the chunked two-pass structure (`BLOCK = 4096`) with NumPy, and check the values and the byte count.
