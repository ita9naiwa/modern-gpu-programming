# ex11 · Chapter 11 · Online softmax and FlashAttention

Keep a running maximum and a sum of weights for the first three scores. Before adding the next three, check whether the old weights still use the right maximum.

> [Chapter 11 · Finding a log-base error in split-KV attention](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p04)

[Chapter 11](../../chapters/ch11.md) · [Core solutions](../solutions/ex11_online_softmax.py) · [Practice solutions](../solutions/practice_ch11.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex11`.

Online softmax computes a softmax in a single pass over the data, one tile at a time. It keeps a running maximum `m` and a running sum `l`, and it fixes the old sum each time the maximum grows. FlashAttention uses this idea to compute attention without storing the full N × N matrix.

---

## Problem 1 (easy): Hand calculation of (m, l) for each tile

Stream the score vector `[2, 5, 3, 7, 1, 4]` in tiles of size 3. After each tile, write the running max `m` and the running sum `l` (the sum of `exp(x − m)` scaled to the current `m`), both as formulas and as numbers.

Check that the final `(m, l)` matches computing the maximum and `Σexp(x − max)` over the full vector at once.

- Hint: When a new tile raises the maximum, multiply the old `l` by `exp(m_old − m_new)`.
- Implementation: `online_stats(scores, tile) -> [(m, l), ...]`.
- Self-check format: A list of two `(m, l)` pairs. The first `m` is 5.0.

## Problem 2 (medium): Implement streaming attention

Stream the K and V matrices in blocks of `block` rows, updating `m`, `l`, and `O` as you go. Check that the maximum absolute error against standard attention (which stores the full intermediate matrices S and P) is below `1e-9` in float64.

Also support a causal mask option, which hides keys that come after the current query position.

- Hint: If a row has not seen any valid value yet, `m = -inf`. Then `(-inf) − (-inf)` gives NaN. Use a safe value, `m_safe`, to avoid this. Do the final division only once, after the loop.
- Implementation: `streaming_attention(Q, K, V, block=16, causal=False)`. Reference: `naive_attention(Q, K, V, causal)`.
- Self-check format: The maximum absolute error (a real number).

## Problem 3 (medium): Hand calculation over two tiles with scalar V

Take head dimension `d = 1` and tile size 2. The inputs are `scores = [0, 2 | 4, 4]` and `V = [1, 2 | 3, 4]`, where `|` marks the tile boundary.

Here `O` is the running output sum that you have not yet divided by `l`. After tile 1 and after tile 2, write `(m, l, O)` using powers of `e`. Then find the final output `O/l` and compare it with the standard calculation.

- Hint: At tile 2, the factor `α = e^(2−4) = e^-2` multiplies both `l` and `O`.
- Implementation: `hand_two_tile_output() -> float`.
- Self-check format: One real number (≈ 3.384).

## Problem 4 (hard): Find the bug: three wrong versions

Read the three variants of `streaming_attention(..., bug=...)`: `"no_rescale_O"`, `"no_rescale_l"`, and `"no_max"`. For each one, explain (a) which line of code is missing, (b) under which conditions the error appears, and (c) the symptom in the output (wrong values, row sums not equal to 1, or inf or NaN).

Use inputs with large scores (`Q*30, K*20`). Confirm that only the `no_max` variant blows up into infinity (inf) or NaN, and that the correct implementation keeps finite values.

- Hint: If there is only one tile, the two rescale bugs do not show up.
- Implementation: The bug variants use the `bug` argument of `streaming_attention`. Write your own code that compares the error of each variant.
- Self-check format: A table with, for each variant, whether the error is greater than 1e-3 and whether the output is finite.

## Problem 5 (medium): Tiles that a causal mask skips

For a sequence of length `n = 1024` and square tiles of size `B = 128`, find the number of tiles that the causal mask (which hides keys after the current position) requires you to compute. Give the result as a percent of all tiles. Also write the closed form for `n/B = t`.

Also count the tiles for a non-square case, with `Br = 64` (rows per Q tile) and `Bc = 32` (columns per K/V tile).

- Hint: If the first column of a K tile comes after the last row of the Q tile, the whole K tile is masked.
- Implementation: `causal_tiles(n, br, bc) -> int`.
- Self-check format: An integer (36 for the square case, and 272 for the non-square case, from 2 + 4 + … + 32).

## Problem 6 (hard): Memory and FLOP that the backward pass saves

Take `n = 16384`, `heads = 32`, `batch = 1`, and `d = 128`, with BF16 data (2 B per element).

(a) Find the memory that standard attention saves for the backward pass (Q, K, V, O, and the attention probability matrix P), in B and in GiB (2^30 B). (b) Find the memory that FlashAttention saves (Q, K, V, O, and one FP32 4-B logsumexp value `L = m + log l` per row), in B and in GiB. (c) For one head, find the ratio of backward to forward matmul FLOP, and describe the effect of a causal mask.

- Hint: FlashAttention does not store `P`. Instead, the backward pass recomputes `QKᵀ`. This trades memory for FLOP. As a result, the backward pass runs the matmul 5 times.
- Implementation: `backward_saved_bytes(n, d, heads, batch, bytes_per=2, flash=True)` and `attention_flops(n, d, causal, kind)`.
- Self-check format: (a) and (b) are integer byte counts (B) and their GiB (2^30 B) values. (c) is the backward/forward FLOP ratio, 2.5×.

## Problem 7 (hard): Recompute P from the logsumexp

Show with code that if the forward pass saves only one value per row, `L = m + log l`, the backward pass can recompute a tile of `S` and then restore the exact softmax probabilities with `P = exp(S − L)`.

- Hint: `L = log Σ exp(S)`, so `exp(S − L)` is the softmax by definition.
- Implementation: `row_logsumexp(S)` and `recompute_P(S_tile, L)`.
- Self-check format: The maximum absolute error against standard softmax (below 1e-12).

---

## Practice problems

> Work through each problem before opening its [Chapter 11 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:practice).
> Calculation functions: `exercises/solutions/practice_ch11.py`. Tests: `python3 -m pytest -q exercises/test_practice_ch11.py` from the book root.
> The constants are the B300 values in the chapter table: 148 SMs/GPU, a 2.032 GHz maximum SM clock, 6720.7 GB/s per GPU measured HBM peak (vendor value 8 TB/s per GPU), 1770.6 TFLOP/s per GPU measured dense BF16 rate (vendor value 2250 TFLOP/s per GPU), 16 exp results per clock per SM, and 7482 FLOP per clock per SM.
> The profiles and bug reports are made-up teaching examples. No GPU is needed.

### Practice 1 (★★): One ncu summary: DRAM at 93 %, SM at 21 %, and what it means

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p01)

A profile of a standard attention kernel group ran on one B300 SXM6. Standard attention writes the full score matrix to HBM (the main memory of the GPU). The sequence length is N = 16,384, the head dimension is d = 128, the data type is FP16 (2 B per element), and there is 1 head.

The profile shows the kernels `qk_matmul`, `softmax`, and `pv_matmul`. The DRAM throughput is 93 % of peak, and the SM throughput is 21 % of peak. The DRAM traffic for S and P is 2.0 GiB (about 2.15 × 10^9 B).

(a) Find the size of one S matrix, and the bytes moved for S and P.
(b) Find the memory time and the math time using the measured HBM peak of 6720.7 GB/s per GPU and the measured dense BF16 rate of 1770.6 TFLOP/s per GPU. Then give the ratio of the two times.
(c) Find the arithmetic intensity (AI, in FLOP/B) of the standard method. Then compare it with the case where S is never written to HBM.
(d) Check whether the two percentages in the profile agree with your numbers from (b). Then explain why a faster matmul does not help in this log.

### Practice 2 (★★★): The output is 2 times or 16 times too big on long sequences: accumulator precision

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p02)

Online softmax processes the scores in tiles. It keeps a running maximum m and a running sum l. One team stored l in FP16 to save memory, and another team stored it in BF16. Both teams pass the tests for short sequences (N ≤ 256). At N = 4096, a row where all scores are equal gives an output that is too big.

In that row, every e^(s − m) equals 1.0. So the exact value of l is 1.0 added N times. Assume that every value in V is 1 and that O accumulates exactly. Then the output is O ÷ l.

(a) Write code that adds 1.0 to a sum 4096 times in FP32, FP16, and BF16. Find the result of each.
(b) Give the value where each sum stops growing. Explain the reason in terms of the mantissa bits.
(c) Under the assumption above, how many times too big is the output?
(d) Which test catches this bug, and what is the fix?

### Practice 3 (★★★): A 32k context with a window and a sink: which tiles the block mask removes

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p03)

The sequence has N = 32768 tokens, and the tile size is 128. So the tile grid is 256 × 256 tiles. A team wants FlashAttention with a sliding window of 4096 tokens and one sink tile at the start. The window covers the 32 most recent tiles, including the current tile.

The sink is the first tile, and every query sees it. Query tile i sees the key tiles j with j ≤ i, because the mask is causal. So it sees the sink (j = 0) and the 32 most recent tiles.

(a) Find the number of tiles computed with causal masking, and the ratio to dense.
(b) Derive the number of tiles for the window plus the sink, as a sum.
(c) Find the ratio to dense and to causal, and the ideal speedup over causal.
(d) Name two reasons from section 7.1 why the ideal speedup is not reached.
(e) Use the same method to check the 21 tiles in section 7.1 (N = 1024, a window of 2 tiles, one sink tile).

### Practice 4 (★★★): Merging split-KV gives an 18 % error: the log base of LSE

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p04)

A decode kernel splits the keys and values (the KV cache) of one query into two partitions. Each partition writes its normalized output `o` and its logsumexp (`LSE`) `s`. The merge code computes `m = max(sA, sB)`, `a = exp(sA − m)`, `b = exp(sB − m)`, and `o = (a·oA + b·oB) ÷ (a + b)`.

The scores are [1, 3 | 2, 5], and the values are [2, −1 | 4, 0.5]. The new partition kernel writes LSE in base 2, so s₂ = s_e ÷ ln 2.

(a) Find (o, s) for each partition and the exact final output.
(b) If you merge the base-2 LSE values as if they were base e, what is the result, and what is the relative error (%)?
(c) Give two ways to fix the error.
(d) What must the merge do when one partition is empty (s = −∞), and why?

### Practice 5 (★★★★): Why exp becomes the bottleneck at head dimension 64: ping-pong scheduling and polynomial exp2 emulation

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p05)

FlashAttention-3 targets Hopper GPUs such as H100. Its ping-pong scheduling overlaps matrix work and softmax work between two warpgroups, and a team wants to reuse that design for head dimension 64 on B300.

Someone claims that polynomial exp2 emulation on 10 to 25 % of the softmax row is enough. Polynomial exp2 emulation computes some exponential values with fused multiply-add (FMA) instructions instead of the MUFU exp hardware.

For B300, use these constants. The exp rate is 16 operations/clock/SM × 148 SMs/GPU × 2.032 GHz (the maximum SM clock) = 4.812 × 10¹² exp/s per GPU.

The dense BF16 peak is 2250 TFLOP/s per GPU, which gives a tensor rate of 7482 FLOP/clock/SM. The FlashAttention-4 paper also reports 8192 FLOP/clock/SM and 32 exp results/clock/SM.

For a tile with M = N = 128, the cycle formulas are `T_MMA = 4·M·N·d ÷ 7482` (with 7482 FLOP/clock/SM), `T_smem = 3·M·N·d ÷ 8192`, and `T_exp = M·N ÷ 16` (with 16 exp results/clock/SM). No B300 shared-memory rate is measured, so 8192 elements/clock/SM in `T_smem` is a model estimate.

(a) For d = 64, 128, and 256, find the ratio (exp time) ÷ (matmul time).
(b) For the tile M = N = 128 with d = 64, 128, and 256, find the three cycle counts and the bottleneck.
(c) For d = 64 with 25 % of the exp work emulated, find the bottleneck. Let f be the emulated share of exp. How large must f be so that exp does not exceed MMA?
(d) For d = 128 with 25 % of the exp work emulated, what changes?
(e) Repeat (b) with the paper rates, 8192 FLOP/clock/SM and 32 exp results/clock/SM. Which d is exp-bound now?

### Practice 6 (★★★★): NaN appears only in the first three rows: empty rows in bottom-right causal

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p06)

This is KV-cache decoding with bottom-right causal masking, where n_q = 5 and n_k = 2. The mask lines up with the bottom-right corner of the score matrix, so the last query sees every key. A test reports that only the first 3 of the 5 output rows are NaN. The streaming loop below uses K tiles of size 1.

```
m = -inf
l = 0
O = 0
for each K tile:
    m_new = max(m, rowmax(S_tile))
    alpha = exp(m - m_new)        # in a row whose first tile is all -inf: (-inf) - (-inf)
    p = exp(S_tile - m_new)
    l = alpha * l + sum(p)
    O = alpha * O + p @ V_tile
    m = m_new
return O / l                      # in a row where l is 0
```

(a) Write a formula for the empty rows.
(b) Explain why only the first 3 rows are NaN and the last 2 rows are correct. Follow the values one step at a time.
(c) Write the fixed code, and define the output rule for empty rows.
(d) Which test prevents this bug for good?

### Practice 7 (★★★★★): The budget of one 32k training layer: does the memory fit, and how long does it take?

[Worked solution in Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:p07)

The team wants to train a 32-layer model with a 32k context on one B300 SXM6. The B300 has 268.6 GiB of HBM, which is its main memory. The vendor dense BF16 peak is 2250 TFLOP/s per GPU.

The settings are N = 32,768 tokens, batch 2, 32 heads, head dimension d = 128, BF16 (2 B per element), and causal masking.

Causal masking lets each query see only the keys at or before its own position. Assume that the GPU reaches 50 % of the dense BF16 peak (the MFU, the model FLOP utilization). The backward pass has 5 matmuls, so it costs 2.5 times the forward FLOP. Write memory in GiB (2^30 B).

The design meeting asks two questions. Can standard attention fit? With FlashAttention, how long does one layer take (forward and backward), and how many milliseconds of attention does one training step take?

(a) Find the size of Q, K, V, and O over the whole batch and all heads. Then find the size of the P that the standard method stores for backward.
(b) Find the storage of FlashAttention (L is FP32), and the ratio to the standard method.
(c) Find the causal forward and backward FLOP per layer.
(d) Find the time of one layer in ms, and the time of a 32-layer step in ms.
(e) Separate what the numbers can say from what they cannot say.
